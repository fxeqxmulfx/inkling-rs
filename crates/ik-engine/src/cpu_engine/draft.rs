//! The draft model of speculative decoding: DSpark, `mtp.safetensors` beside the checkpoint's weights.
//!
//! A block of 8 positions, an anchor (the last token, which the target has not processed yet) and 7 masks, goes through 3
//! layers. A layer's attention has keys and values of two kinds: of each earlier token, made from the target's features of
//! the token (the inputs of three of its layer visits and its final norm's output, 4 vectors mixed by learned weights), and
//! of the block's own positions, which attend to each other both ways. Mask i predicts the token at its own position: its
//! hidden state times the target's LM head, plus the correction of a recurrent head (the Markov head) that reads the
//! tokens drafted before it.
//!
//! The draft's numbers need not be the reference's to the last bit: what it proposes is accepted only where the target
//! gives the same token, so an error costs speed and never the answer.

use std::time::Instant;

use super::*;

/// Positions of a block: the anchor, and a mask for each token to predict.
const BLOCK: usize = 8;
/// Candidates of a step that the recurrent head scores: the largest base logits.
const CAND: usize = 256;
/// Tokens of vocabulary a thread scans at once for the candidates.
const VOCAB_CHUNK: usize = 1 << 13;

/// The draft model's shape (`mtp_config` of config.json).
#[derive(Debug, Clone)]
pub struct DraftCfg {
    layers: usize,
    local: Vec<bool>,
    window: usize,
    taps: Vec<usize>,
    rank: usize,
    rope_theta: f64,
    eps: f32,
    ff: usize,
}

impl DraftCfg {
    fn from_config(c: &serde_json::Value, hp: &Hp, visits: usize) -> Result<DraftCfg> {
        let t = &c["mtp_config"];
        let u = |k: &str| t[k].as_u64().map(|v| v as usize).ok_or_else(|| format!("config.json: mtp_config has no count {k}"));
        let f = |k: &str| t[k].as_f64().ok_or_else(|| format!("config.json: mtp_config has no number {k}"));
        let ints = |k: &str| -> Result<Vec<usize>> { Ok(t[k].as_array().ok_or_else(|| format!("config.json: mtp_config has no list {k}"))?.iter().filter_map(|v| v.as_u64()).map(|v| v as usize).collect()) };
        let layers = u("num_hidden_layers")?;
        let cfg = DraftCfg {
            layers,
            local: (0..layers).map(|i| ints("local_layer_ids").map(|v| v.contains(&i))).collect::<Result<Vec<_>>>()?,
            window: u("sliding_window_size")?,
            taps: ints("target_layer_ids")?,
            rank: u("markov_rank")?,
            rope_theta: f("rope_theta")?,
            eps: f("rms_norm_eps")? as f32,
            ff: u("intermediate_size")?,
        };
        let shape = (u("hidden_size")?, u("num_attention_heads")?, u("num_key_value_heads")?, u("head_dim")?, u("block_size")?);
        if shape != (hp.n_embd, HEADS, KV_HEADS, 128, BLOCK) {
            return Err(format!("config.json: mtp_config of an unexpected shape {shape:?}"));
        }
        if t["markov_head_type"] != "rnn_hidden" || cfg.taps.len() != 4 || cfg.taps[3] != visits || cfg.taps.windows(2).any(|w| w[0] >= w[1]) || cfg.rank != 256 {
            return Err(format!("config.json: a mtp_config that the engine does not implement: {cfg:?}"));
        }
        Ok(cfg)
    }
}

struct DLayer {
    dflare: Vec<f32>,
    in_norm: Vec<f32>,
    post_norm: Vec<f32>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    k_norm_ctx: Vec<f32>,
    /// queries [3072] | keys [1024] | values [1024]
    qkv: Dense,
    o: Dense,
    /// gate [9216] | up [9216]
    gate_up: Dense,
    down: Dense,
    /// the context's keys [1024] | values [1024]
    kv_ctx: Dense,
    local: bool,
}

/// The vectors of the block's positions.
struct Bufs {
    h: Vec<ABuf<f32>>,
    a_in: Vec<ABuf<f32>>,
    qkv: Vec<ABuf<f32>>,
    q: Vec<ABuf<f32>>,
    att: Vec<ABuf<f32>>,
    o: Vec<ABuf<f32>>,
    m_in: Vec<ABuf<f32>>,
    gu: Vec<ABuf<f32>>,
    act: Vec<ABuf<f32>>,
    d: Vec<ABuf<f32>>,
    /// hidden states after the final norm
    hid: Vec<ABuf<f32>>,
    /// the recurrent head's inputs without state and previous token [5120], and its context products [768]
    rin: Vec<ABuf<f32>>,
    rctx: Vec<ABuf<f32>>,
    /// base logits of the masks' positions
    logits: Vec<ABuf<f32>>,
    /// context vectors of the tokens being added, and their products
    ctx: Vec<ABuf<f32>>,
    ckv: Vec<ABuf<f32>>,
}

/// What the draft has done (seconds of its parts).
#[derive(Debug, Clone, Default)]
pub struct DraftStats {
    pub proposals: u64,
    pub backbone: f64,
    pub unembed: f64,
    pub chain: f64,
    pub context: f64,
}

pub struct Draft {
    cfg: DraftCfg,
    layers: Vec<DLayer>,
    /// the softmax of the mixing weights of the taps: each layer's, then the recurrent head's
    alpha: Vec<[f32; 4]>,
    mask_embed: Vec<f32>,
    norm: Vec<f32>,
    mk_norm: Vec<f32>,
    /// the head's `hidden_out`: weight [2304][256] and bias
    out_w: Vec<f32>,
    out_b: Vec<f32>,
    /// `rnn_proj` [768][5120], of which the columns 512.. are the hidden state and f_rnn, and its bias; the columns 0..512 as
    /// f32, row by row
    rnn: Dense,
    rnn_bias: Vec<f32>,
    rnn_state: Vec<f32>,
    /// the previous token's embedding [vocab][256], bf16
    w1: Vec<u16>,
    inv_freq: Vec<f64>,
    kv: KvStore,
    accs: Accs,
    zeros: Vec<f32>,
    b: Bufs,
    /// the features of the last committed token [4][n], and its position
    last: Vec<f32>,
    last_pos: Option<usize>,
    pub stats: DraftStats,
    /// of the last proposal: each step's argmax of the base logits alone, for diagnosis
    pub base_picks: Vec<u32>,
    _mem: Arc<Vec<NodeMem>>,
}

// SAFETY: KvStore's rows are written by the engine thread only, while no region reads them
unsafe impl Send for Draft {}

/// A chunk of the block's positions in parallel, on the team: `f(i)` for each.
fn par<F: Fn(usize) + Sync>(team: &Team, n: usize, f: F) {
    let next = AtomicUsize::new(0);
    team.run(|_| {
        loop {
            let i = next.fetch_add(1, Ordering::Relaxed);
            if i >= n {
                break;
            }
            f(i);
        }
    });
}

/// The cosines and sines of the 64 angles of position `p`.
fn rope_at(inv: &[f64], p: usize) -> ([f32; 64], [f32; 64]) {
    let mut c = [0f32; 64];
    let mut s = [0f32; 64];
    for (j, &f) in inv.iter().enumerate() {
        let a = p as f64 * f;
        c[j] = a.cos() as f32;
        s[j] = a.sin() as f32;
    }
    (c, s)
}

/// Rotates `x` [128] by the angles.
fn rotate(x: &mut [f32], (c, s): &([f32; 64], [f32; 64])) {
    let (a, b) = x.split_at_mut(64);
    for j in 0..64 {
        let (u, v) = (a[j], b[j]);
        a[j] = u * c[j] - v * s[j];
        b[j] = v * c[j] + u * s[j];
    }
}

/// x = x / rms(x) × w, in place, for a head of 128 values.
fn head_norm(x: &mut [f32], w: &[f32], eps: f32) {
    let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let inv = 1.0 / (ms + eps).sqrt();
    for (v, w) in x.iter_mut().zip(w) {
        *v *= inv * w;
    }
}

impl Draft {
    /// The visits whose inputs the draft reads, and the last of them the target's final norm's output.
    pub(super) fn taps(&self) -> &[usize] {
        &self.cfg.taps
    }

    /// Whether the draft can propose for the anchor at position n0: it has the features of the token before it.
    pub fn ready(&self, n0: usize) -> bool {
        n0 > 0 && self.last_pos == Some(n0 - 1)
    }

    pub(super) fn reset(&mut self) {
        self.last_pos = None;
    }

    /// What a saved state keeps of the draft: the features of the last token, and its position (the context's keys and
    /// values of the positions before stay as they are).
    pub(super) fn save(&self) -> (Vec<f32>, Option<usize>) {
        (self.last.clone(), self.last_pos)
    }

    pub(super) fn load_state(&mut self, s: &(Vec<f32>, Option<usize>)) {
        self.last.copy_from_slice(&s.0);
        self.last_pos = s.1;
    }

    /// Loads the draft of the checkpoint `ck` (mtp.safetensors) for the target `core` of `visits` layer visits, with
    /// the keys and values of up to `n_ctx` positions.
    pub(super) fn load(ck: Checkpoint, core: &Core, n_ctx: usize, visits: usize) -> Result<Draft> {
        let hp = &core.hp;
        let n = hp.n_embd;
        let cfg = DraftCfg::from_config(&core.ck.config, hp, visits)?;
        let f32v = |name: &str, shape: &[usize]| -> Result<Vec<f32>> {
            let t = ck.tensor(name)?;
            if t.dtype != Dtype::BF16 || t.shape.as_slice() != shape {
                return Err(format!("{name}: {:?} {:?}, not BF16 {shape:?}", t.dtype, t.shape));
            }
            ck.floats(name)
        };
        let nodes = core.team.nodes;
        // memory for the dense matrices: they are split over the nodes
        let per_node = (ck.total_bytes() / nodes * 5 / 4).next_multiple_of(2 << 20) + (64 << 20);
        let mem: Arc<Vec<NodeMem>> = Arc::new((0..nodes).map(|nd| NodeMem::new(nd, per_node)).collect::<Result<Vec<_>>>()?);
        let team = &core.team;
        let dense = |parts: &[(&str, usize)], k: usize| -> Result<Dense> {
            let v: Vec<(&str, usize, usize)> = parts.iter().map(|&(name, r)| (name, r, r)).collect();
            Dense::load(&ck, &mem, team, &v, k)
        };
        let (q, kv) = (3072, 1024);
        let mut layers = vec![];
        for i in 0..cfg.layers {
            let p = |s: &str| format!("layers.{i}.{s}");
            layers.push(DLayer {
                dflare: f32v(&p("dflare_norm.weight"), &[n])?,
                in_norm: f32v(&p("input_layernorm.weight"), &[n])?,
                post_norm: f32v(&p("post_attention_layernorm.weight"), &[n])?,
                q_norm: f32v(&p("self_attn.q_norm.weight"), &[128])?,
                k_norm: f32v(&p("self_attn.k_norm.weight"), &[128])?,
                k_norm_ctx: f32v(&p("self_attn.k_norm_ctx.weight"), &[128])?,
                qkv: dense(&[(&p("self_attn.q_proj.weight"), q), (&p("self_attn.k_proj.weight"), kv), (&p("self_attn.v_proj.weight"), kv)], n)?,
                o: dense(&[(&p("self_attn.o_proj.weight"), n)], q)?,
                gate_up: dense(&[(&p("mlp.gate_proj.weight"), cfg.ff), (&p("mlp.up_proj.weight"), cfg.ff)], n)?,
                down: dense(&[(&p("mlp.down_proj.weight"), n)], cfg.ff)?,
                kv_ctx: dense(&[(&p("self_attn.k_proj_ctx.weight"), kv), (&p("self_attn.v_proj_ctx.weight"), kv)], n)?,
                local: cfg.local[i],
            });
        }
        let fw = f32v("fuse_weight", &[4, 4])?;
        let alpha: Vec<[f32; 4]> = (0..4)
            .map(|r| {
                let row = &fw[r * 4..r * 4 + 4];
                let m = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let e: Vec<f32> = row.iter().map(|v| (v - m).exp()).collect();
                let s: f32 = e.iter().sum();
                std::array::from_fn(|t| e[t] / s)
            })
            .collect();
        let vocab = hp.n_vocab_padded;
        let w1 = {
            let b = ck.get("markov_head.markov_w1.weight", Dtype::BF16, &[vocab, cfg.rank])?;
            b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect()
        };
        let rnn_w = f32v("markov_head.rnn_proj.weight", &[768, 512 + 2 * n])?;
        let cols = 512 + 2 * n;
        let mut rnn_state = vec![0f32; 768 * 512];
        for r in 0..768 {
            rnn_state[r * 512..(r + 1) * 512].copy_from_slice(&rnn_w[r * cols..r * cols + 512]);
        }
        let rnn = dense(&[("markov_head.rnn_proj.weight", 768)], cols)?;
        let kvstore = KvStore::new(cfg.layers, n_ctx, nodes)?;
        let rnn_bias = f32v("markov_head.rnn_proj.bias", &[768])?;
        let inv_freq = (0..64).map(|j| 1.0 / cfg.rope_theta.powf(2.0 * j as f64 / 128.0)).collect();
        let many = |len: usize, count: usize| -> Vec<ABuf<f32>> { (0..count).map(|_| ABuf::new(len)).collect() };
        let b = Bufs {
            h: many(n, BLOCK),
            a_in: many(n, BLOCK),
            qkv: many(5120, BLOCK),
            q: many(3072, BLOCK),
            att: many(3072, BLOCK),
            o: many(n, BLOCK),
            m_in: many(n, BLOCK),
            gu: many(2 * cfg.ff, BLOCK),
            act: many(cfg.ff, BLOCK),
            d: many(n, BLOCK),
            hid: many(n, BLOCK),
            rin: many(cols, BLOCK),
            rctx: many(768, BLOCK),
            logits: many(hp.n_vocab, BLOCK),
            ctx: many(n, 0),
            ckv: many(2048, 0),
        };
        Ok(Draft {
            alpha,
            mask_embed: f32v("mask_embed", &[n])?,
            norm: f32v("norm.weight", &[n])?,
            mk_norm: f32v("markov_head.dflare_norm.weight", &[n])?,
            out_w: f32v("markov_head.hidden_out.weight", &[n, 256])?,
            out_b: f32v("markov_head.hidden_out.bias", &[n])?,
            rnn,
            rnn_bias,
            rnn_state,
            w1,
            inv_freq,
            kv: kvstore,
            accs: Accs::new(team.len()),
            zeros: vec![0f32; HEADS * N_REL],
            b,
            last: vec![0f32; 4 * n],
            last_pos: None,
            stats: DraftStats::default(),
            base_picks: vec![],
            layers,
            cfg,
            _mem: mem,
        })
    }

    /// out = the mix of the 4 features by the weights of `row`, normalized, times `w`.
    fn mix(&self, simd: Simd, feat: [&[f32]; 4], row: usize, w: &[f32], eps: f32, out: &mut [f32]) {
        let mut m = vec![0f32; out.len()];
        simd.combine(&feat, &self.alpha[row], &mut m);
        simd.rms_norm(&m, Some(w), out, eps);
    }

    /// Where IK_DRAFT_DUMP says, what the draft was given and computed is written (for checking against a reference).
    fn dump(&mut self, name: &str, v: &[f32]) {
        if let Ok(d) = std::env::var("IK_DRAFT_DUMP") {
            let b: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
            std::fs::write(format!("{d}/{name}.f32"), b).unwrap();
        }
    }

    /// Adds the keys and values of the tokens `toks`, which are at positions pos0 and on and have been committed: from their
    /// features (Tok::feat).
    pub(super) fn add_context(&mut self, core: &Core, toks: &[Tok], pos0: usize) {
        let t0 = Instant::now();
        let n = core.hp.n_embd;
        let simd = core.simd;
        let nt = toks.len();
        if nt == 0 {
            return;
        }
        if std::env::var("IK_DRAFT_DUMP").is_ok() {
            let mut all = vec![];
            for tk in toks {
                for f in 0..4 {
                    all.extend_from_slice(&tk.feat[f][..n]);
                }
            }
            self.dump(&format!("feats_{pos0}"), &all);
        }
        while self.b.ctx.len() < nt {
            self.b.ctx.push(ABuf::new(n));
            self.b.ckv.push(ABuf::new(2048));
        }
        let eps = self.cfg.eps;
        for l in 0..self.cfg.layers {
            {
                // the context vectors
                let Draft { alpha, layers, b, .. } = &mut *self;
                let alpha = &alpha[l];
                let dflare = &layers[l].dflare;
                let cs: Vec<Share<f32>> = b.ctx[..nt].iter().map(|c| Share(c.ptr())).collect();
                par(&core.team, nt, |i| {
                    let feat: [&[f32]; 4] = std::array::from_fn(|k| &toks[i].feat[k][..n]);
                    // SAFETY: token i's vector is this item's
                    let out = unsafe { std::slice::from_raw_parts_mut(cs[i].at(0), n) };
                    let mut m = vec![0f32; n];
                    simd.combine(&feat, alpha, &mut m);
                    simd.rms_norm(&m, Some(dflare), out, eps);
                });
            }
            let xs: Vec<*const f32> = self.b.ctx[..nt].iter().map(|c| c.ptr() as *const f32).collect();
            let ys: Vec<*mut f32> = self.b.ckv[..nt].iter().map(|c| c.ptr()).collect();
            run_jobs(&core.team, simd, &[Job { m: &self.layers[l].kv_ctx, xs: &xs, ys: &ys }]);
            let Draft { layers, b, kv, inv_freq, .. } = &mut *self;
            let lw = &layers[l];
            for i in 0..nt {
                let pos = pos0 + i;
                let (k, v) = b.ckv[i].split_at_mut(1024);
                let rope = rope_at(inv_freq, pos);
                for h in k[..1024].chunks_exact_mut(128) {
                    head_norm(h, &lw.k_norm_ctx, eps);
                    rotate(h, &rope);
                }
                // SAFETY: row pos is inside the cache (the caller's positions are in the context), and no region runs
                unsafe {
                    simd.to_f16(&k[..1024], std::slice::from_raw_parts_mut(kv.row(0, l, pos), 1024));
                    simd.to_f16(&v[..1024], std::slice::from_raw_parts_mut(kv.row(1, l, pos), 1024));
                }
            }
        }
        // the last token's features, for the recurrent head
        let last = &toks[nt - 1];
        for k in 0..4 {
            self.last[k * n..(k + 1) * n].copy_from_slice(&last.feat[k][..n]);
        }
        self.last_pos = Some(pos0 + nt - 1);
        self.stats.context += t0.elapsed().as_secs_f64();
    }

    /// The hidden states of the block at anchor position n0 (`b.hid`): the anchor is `anchor`, the rest masks.
    fn backbone(&mut self, core: &Core, anchor: u32, n0: usize) -> Result<()> {
        let hp = &core.hp;
        let n = hp.n_embd;
        let simd = core.simd;
        let team = &core.team;
        let Draft { cfg, layers, b, kv, accs, mask_embed, norm, inv_freq, zeros, .. } = self;
        let eps = cfg.eps;
        let ropes: Vec<([f32; 64], [f32; 64])> = (0..BLOCK).map(|i| rope_at(inv_freq, n0 + i)).collect();
        // the inputs: the anchor's normalized embedding, then masks
        let mut emb = vec![0f32; n];
        core.embed(anchor, &mut emb)?;
        simd.rms_norm(&emb, Some(&core.w.tok_norm), &mut b.h[0][..n], hp.eps);
        for i in 1..BLOCK {
            b.h[i][..n].copy_from_slice(mask_embed);
        }
        for (l, lw) in layers.iter().enumerate() {
            for i in 0..BLOCK {
                simd.rms_norm(&b.h[i][..n], Some(&lw.in_norm), &mut b.a_in[i][..n], eps);
            }
            {
                let xs: Vec<*const f32> = b.a_in.iter().map(|x| x.ptr() as *const f32).collect();
                let ys: Vec<*mut f32> = b.qkv.iter().map(|y| y.ptr()).collect();
                run_jobs(team, simd, &[Job { m: &lw.qkv, xs: &xs, ys: &ys }]);
            }
            // the heads' norms and rotations, and the block's own keys and values
            for i in 0..BLOCK {
                let (q, rest) = b.qkv[i].split_at_mut(3072);
                let (k, v) = rest.split_at_mut(1024);
                for h in q.chunks_exact_mut(128) {
                    head_norm(h, &lw.q_norm, eps);
                    rotate(h, &ropes[i]);
                }
                for h in k.chunks_exact_mut(128) {
                    head_norm(h, &lw.k_norm, eps);
                    rotate(h, &ropes[i]);
                }
                b.q[i][..3072].copy_from_slice(q);
                let pos = n0 + i;
                // SAFETY: row pos is inside the cache (see CpuEngine::spec_step), and no region runs
                unsafe {
                    simd.to_f16(&k[..1024], std::slice::from_raw_parts_mut(kv.row(0, l, pos), 1024));
                    simd.to_f16(&v[..1024], std::slice::from_raw_parts_mut(kv.row(1, l, pos), 1024));
                }
            }
            {
                // each of the block's positions attends to the rows before it (local layers: the last `window`) and to
                // all the block's
                let start = if lw.local { n0.saturating_sub(cfg.window) } else { 0 };
                let end = n0 + BLOCK - 1;
                let zr = &zeros[..HEADS * N_REL];
                let zs = &zeros[..HEADS];
                let scale = 1.0 / (128f32).sqrt();
                let ins: Vec<AttnIn> = (0..BLOCK)
                    .map(|i| {
                        let qr = &b.q[i];
                        AttnIn {
                            prep: Prep::new(&Query { q: qr, r: zr, sink: zs, proj: &[], extent: 0, scale, pos: end }),
                            pos: end,
                            hi: end + 1 - start,
                            q: qr,
                            r: zr,
                            sink: zs,
                            proj: &[],
                            extent: 0,
                            scale,
                        }
                    })
                    .collect();
                let att: Vec<Share<f32>> = b.att.iter().map(|a| Share(a.ptr())).collect();
                attend(team, &ins, &|which, chunk| kv.base(which, l, chunk), accs, &|t, h, pa: &Partial| {
                    // SAFETY: each (token, head) is one item's
                    let out = unsafe { std::slice::from_raw_parts_mut(att[t].at(h * 128), 128) };
                    finish_plain(pa, out);
                });
            }
            {
                let xs: Vec<*const f32> = b.att.iter().map(|x| x.ptr() as *const f32).collect();
                let ys: Vec<*mut f32> = b.o.iter().map(|y| y.ptr()).collect();
                run_jobs(team, simd, &[Job { m: &lw.o, xs: &xs, ys: &ys }]);
            }
            for i in 0..BLOCK {
                for (h, o) in b.h[i][..n].iter_mut().zip(b.o[i][..n].iter()) {
                    *h += *o;
                }
                simd.rms_norm(&b.h[i][..n], Some(&lw.post_norm), &mut b.m_in[i][..n], eps);
            }
            {
                let xs: Vec<*const f32> = b.m_in.iter().map(|x| x.ptr() as *const f32).collect();
                let ys: Vec<*mut f32> = b.gu.iter().map(|y| y.ptr()).collect();
                run_jobs(team, simd, &[Job { m: &lw.gate_up, xs: &xs, ys: &ys }]);
            }
            // silu(gate) × up, in the positions' parallel
            {
                let ff = cfg.ff;
                let gu: Vec<Share<f32>> = b.gu.iter().map(|g| Share(g.ptr())).collect();
                let ac: Vec<Share<f32>> = b.act.iter().map(|g| Share(g.ptr())).collect();
                par(team, BLOCK, |i| {
                    // SAFETY: the position's vectors are this item's
                    let (gate, up, out) = unsafe {
                        let g = std::slice::from_raw_parts(gu[i].at(0), 2 * ff);
                        (&g[..ff], &g[ff..], std::slice::from_raw_parts_mut(ac[i].at(0), ff))
                    };
                    simd.mul_sigmoid(gate, gate, out);
                    for (o, u) in out.iter_mut().zip(up) {
                        *o *= *u;
                    }
                });
            }
            {
                let xs: Vec<*const f32> = b.act.iter().map(|x| x.ptr() as *const f32).collect();
                let ys: Vec<*mut f32> = b.d.iter().map(|y| y.ptr()).collect();
                run_jobs(team, simd, &[Job { m: &lw.down, xs: &xs, ys: &ys }]);
            }
            for i in 0..BLOCK {
                for (h, d) in b.h[i][..n].iter_mut().zip(b.d[i][..n].iter()) {
                    *h += *d;
                }
            }
            if std::env::var("IK_DRAFT_DUMP").is_ok() {
                let mut all = vec![];
                for i in 0..BLOCK {
                    all.extend_from_slice(&b.h[i][..n]);
                }
                let d = std::env::var("IK_DRAFT_DUMP").unwrap();
                std::fs::write(format!("{d}/h_after_{l}.f32"), all.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
            }
        }
        for i in 0..BLOCK {
            simd.rms_norm(&b.h[i][..n], Some(norm), &mut b.hid[i][..n], eps);
        }
        Ok(())
    }

    /// The candidates of each of the k positions: the tokens with the CAND largest base logits (`b.logits`).
    fn candidates(&mut self, team: &Team, vocab: usize, k: usize) -> Vec<Vec<(u32, f32)>> {
        let chunks = vocab.div_ceil(VOCAB_CHUNK);
        let logits = &self.b.logits;
        let found: Vec<std::sync::Mutex<Vec<(u32, f32)>>> = (0..k).map(|_| std::sync::Mutex::new(Vec::new())).collect();
        par(team, k * chunks, |item| {
            let (s, c) = (item % k, item / k);
            let (a, e) = (c * VOCAB_CHUNK, ((c + 1) * VOCAB_CHUNK).min(vocab));
            let l = &logits[s][a..e];
            let mut idx: Vec<u32> = (0..l.len() as u32).collect();
            if idx.len() > CAND {
                idx.select_nth_unstable_by(CAND - 1, |&x, &y| l[y as usize].total_cmp(&l[x as usize]));
                idx.truncate(CAND);
            }
            let v: Vec<(u32, f32)> = idx.iter().map(|&i| (a as u32 + i, l[i as usize])).collect();
            found[s].lock().unwrap().extend(v);
        });
        found
            .into_iter()
            .map(|f| {
                let mut v = f.into_inner().unwrap();
                if v.len() > CAND {
                    v.select_nth_unstable_by(CAND - 1, |x, y| y.1.total_cmp(&x.1));
                    v.truncate(CAND);
                }
                v
            })
            .collect()
    }

    /// Proposes the tokens at positions n0 + 1 ..= n0 + k, where `anchor` is at n0 and the features of the token before it are
    /// the last added (greedy: at each step the candidate of the largest logit).
    pub(super) fn propose(&mut self, core: &Core, anchor: u32, n0: usize, k: usize) -> Result<Vec<u32>> {
        assert!((1..BLOCK).contains(&k), "{k} drafts of {}", BLOCK - 1);
        let hp = &core.hp;
        let n = hp.n_embd;
        let simd = core.simd;
        let t0 = Instant::now();
        self.backbone(core, anchor, n0)?;
        self.stats.backbone += t0.elapsed().as_secs_f64();
        if std::env::var("IK_DRAFT_DUMP").is_ok() {
            let mut all = vec![];
            for i in 0..BLOCK {
                all.extend_from_slice(&self.b.hid[i][..n]);
            }
            self.dump("hid", &all);
            self.dump("meta", &[anchor as f32, n0 as f32]);
        }
        let t1 = Instant::now();
        // the base logits of the k masks: the target's LM head
        {
            let xs: Vec<*const f32> = self.b.hid[1..=k].iter().map(|x| x.ptr() as *const f32).collect();
            let ys: Vec<*mut f32> = self.b.logits[..k].iter().map(|y| y.ptr()).collect();
            run_jobs(&core.team, simd, &[Job { m: &core.w.unembed, xs: &xs, ys: &ys }]);
        }
        let cands = self.candidates(&core.team, hp.n_vocab, k);
        self.base_picks = cands.iter().map(|c| c.iter().max_by(|a, b| a.1.total_cmp(&b.1)).map(|x| x.0).unwrap_or(0)).collect();
        self.stats.unembed += t1.elapsed().as_secs_f64();
        let t2 = Instant::now();
        // the recurrent head's context: f_rnn, the mix of the last token's features, and each mask's hidden state
        let mut f_rnn = vec![0f32; n];
        {
            let feat: [&[f32]; 4] = std::array::from_fn(|i| &self.last[i * n..(i + 1) * n]);
            let w = self.mk_norm.clone();
            self.mix(simd, feat, 3, &w, self.cfg.eps, &mut f_rnn);
        }
        for s in 0..k {
            let r = &mut self.b.rin[s];
            r[..512].fill(0.0);
            r[512..512 + n].copy_from_slice(&self.b.hid[s + 1][..n]);
            r[512 + n..512 + 2 * n].copy_from_slice(&f_rnn);
        }
        {
            let xs: Vec<*const f32> = self.b.rin[..k].iter().map(|x| x.ptr() as *const f32).collect();
            let ys: Vec<*mut f32> = self.b.rctx[..k].iter().map(|y| y.ptr()).collect();
            run_jobs(&core.team, simd, &[Job { m: &self.rnn, xs: &xs, ys: &ys }]);
        }
        let mut state = [0f32; 256];
        let mut prev = anchor;
        let mut out = vec![];
        let unembed = &core.w.unembed;
        for s in 0..k {
            let mut inp = [0f32; 512];
            inp[..256].copy_from_slice(&state);
            let e = &self.w1[prev as usize * 256..(prev as usize + 1) * 256];
            for (o, &v) in inp[256..].iter_mut().zip(e) {
                *o = f32::from_bits((v as u32) << 16);
            }
            let mut raw = [0f32; 768];
            for (r, o) in raw.iter_mut().enumerate() {
                *o = self.rnn_bias[r] + self.b.rctx[s][r] + simd.dot(&self.rnn_state[r * 512..(r + 1) * 512], &inp);
            }
            let (gate, cand) = (&raw[..256], &raw[256..512]);
            let mut latent = [0f32; 256];
            for j in 0..256 {
                let g = 1.0 / (1.0 + (-gate[j]).exp());
                state[j] = g * state[j] + (1.0 - g) * cand[j].tanh();
                latent[j] = raw[512 + j].tanh();
            }
            // the correction as a vector that joins the hidden state: hidden_out of the latent, and its bias
            let mut corr = vec![0f32; n];
            for (r, c) in corr.iter_mut().enumerate() {
                *c = self.out_b[r] + simd.dot(&self.out_w[r * 256..(r + 1) * 256], &latent);
            }
            let cand = &cands[s];
            let scores: Vec<std::sync::atomic::AtomicU32> = (0..cand.len()).map(|_| std::sync::atomic::AtomicU32::new(0)).collect();
            par(&core.team, cand.len().div_ceil(16), |c| {
                for i in c * 16..((c + 1) * 16).min(cand.len()) {
                    let (id, base) = cand[i];
                    let v = base + crate::cpu::dot_bf16(unembed.row_of(id as usize), &corr);
                    scores[i].store(v.to_bits(), Ordering::Relaxed);
                }
            });
            let (mut best, mut arg) = (f32::NEG_INFINITY, cand[0].0);
            for (i, (id, _)) in cand.iter().enumerate() {
                let v = f32::from_bits(scores[i].load(Ordering::Relaxed));
                if v > best {
                    best = v;
                    arg = *id;
                }
            }
            out.push(arg);
            prev = arg;
        }
        self.stats.chain += t2.elapsed().as_secs_f64();
        self.stats.proposals += 1;
        Ok(out)
    }
}

/// The attention output of one head from its partial, with no sink.
fn finish_plain(pa: &Partial, out: &mut [f32]) {
    let f = if pa.l > 0.0 { 1.0 / pa.l } else { 0.0 };
    for (o, a) in out.iter_mut().zip(&pa.acc) {
        *o = a * f;
    }
}
