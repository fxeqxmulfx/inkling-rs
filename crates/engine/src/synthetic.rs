//! A checkpoint of the engine's shape made from a seed, for tests: the reference's weights as a checkpoint holds them,
//! the matrices in BF16 and the experts in NVFP4 or MXFP8, and its files. The reference's weights are then those that
//! the checkpoint holds, so that the engine's logits are the reference's but for the order of the sums.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use ik_cpu::{Format, mxfp8, nvfp4};
use ik_model::config::Hp;
use ik_model::reference::{Expert, Mat, Numbers, Weights};
use ik_model::vision::{self, VisionHp, VisionWeights};
use ik_model::{DraftHp, DraftWeights};

/// The denominator of an NVFP4 matrix's factor, as ModelOpt has it: the largest E2M1 times the largest E4M3.
const DENOMINATOR: f32 = 6.0 * 448.0;

/// A model of the engine's shape at small sizes: 4 layers, the middle 2 the loop's core, which runs three times, in
/// blocks of 2; layers 0 and 2 of full attention, 1 and 3 of a sliding window; experts of 128 pairs.
pub fn hp() -> Hp {
    Hp {
        n_embd: 128,
        n_head: 24,
        n_head_kv: 8,
        head_dim: 128,
        n_ff_exp: 128,
        n_expert: 128,
        n_used: 8,
        n_phys: 4,
        loop_start: 1,
        loop_end: 3,
        n_passes: 3,
        gate_rank: 64,
        block_size: 2,
        n_rel: 16,
        rel_extent: 1024,
        n_swa: 1024,
        n_conv: 4,
        is_swa: vec![false, true, false, true],
        n_vocab_padded: 64,
        n_vocab: 50,
        ..Hp::small()
    }
}

/// The format of layer `i`'s experts: MXFP8 in the last, as in Inkling-2-Mini, NVFP4 in the others.
pub fn format(hp: &Hp, i: usize) -> Format {
    if i + 1 == hp.n_phys { Format::Mxfp8 } else { Format::Nvfp4 }
}

/// A tensor of the checkpoint: the name of its type, its shape, and its bytes.
struct Tensor {
    dtype: &'static str,
    shape: Vec<usize>,
    bytes: Vec<u8>,
}

type Tensors = BTreeMap<String, Tensor>;

/// A checkpoint made from a seed, and the reference's weights of it.
pub struct Synthetic {
    pub hp: Hp,
    pub weights: Weights,
    tensors: Tensors,
}

/// The BF16 nearest `x`, of the two the even.
fn bf16(x: f32) -> u16 {
    let b = x.to_bits();
    ((b + 0x7fff + (b >> 16 & 1)) >> 16) as u16
}

fn put(t: &mut Tensors, name: String, dtype: &'static str, shape: &[usize], bytes: Vec<u8>) {
    let size = match dtype {
        "F32" => 4,
        "BF16" => 2,
        _ => 1,
    };
    assert_eq!(bytes.len(), shape.iter().product::<usize>() * size, "{name}");
    t.insert(name, Tensor { dtype, shape: shape.to_vec(), bytes });
}

fn floats(t: &mut Tensors, name: String, shape: &[usize], x: &[f32]) {
    put(t, name, "F32", shape, x.iter().flat_map(|x| x.to_le_bytes()).collect());
}

/// `x` rounded to BF16, as tensor `name` of `shape`, whose values past `x`'s are 0.
fn bf16s(t: &mut Tensors, name: String, shape: &[usize], x: &mut [f32]) {
    let mut bytes = vec![];
    for x in x.iter_mut() {
        let h = bf16(*x);
        *x = f32::from_bits(u32::from(h) << 16);
        bytes.extend(h.to_le_bytes());
    }
    bytes.resize(shape.iter().product::<usize>() * 2, 0);
    put(t, name, "BF16", shape, bytes);
}

fn dense(t: &mut Tensors, name: String, m: &mut Mat) {
    bf16s(t, name, &[m.rows, m.cols], &mut m.w);
}

/// The weights `w` of a short convolution of `c` channels, `[4][c]` the oldest input's first: as a conv1d's,
/// `[c][1][4]` the oldest first, or as a static one's, `[4][c]` the token's own input's first.
fn conv(t: &mut Tensors, name: String, w: &[f32], c: usize, is_static: bool) {
    let mut out = vec![0.0; 4 * c];
    for j in 0..4 {
        for ch in 0..c {
            out[if is_static { (3 - j) * c + ch } else { ch * 4 + j }] = w[j * c + ch];
        }
    }
    let shape = if is_static { vec![4, c] } else { vec![c, 1, 4] };
    floats(t, name, &shape, &out);
}

/// The experts of layer `i` in `format`, from `r`, as tensors of `t`, and as the reference has them: each value the
/// checkpoint's times its expert's factor. Each row is about `1 / sqrt(k)` long.
fn experts(t: &mut Tensors, r: &mut Numbers, hp: &Hp, format: Format, i: usize) -> Vec<Expert> {
    let (n, nff, ne) = (hp.n_embd, hp.n_ff_exp, hp.n_expert);
    let name = |w: &str, part: &str| format!("model.llm.layers.{i}.mlp.experts.{w}_{part}");
    let mut mats: [Vec<Mat>; 2] = [vec![], vec![]];
    for (m, (w, rows, k)) in [("w13", 2 * nff, n), ("w2", n, nff)].into_iter().enumerate() {
        let [qw, sw] = format.row(k);
        let (mut codes, mut scales, mut amax) = (vec![], vec![], vec![]);
        for _ in 0..ne {
            let factor = match format {
                Format::Nvfp4 => {
                    let a = 0.5 / (k as f32).sqrt() * (1.0 + r.float(0.25)) * DENOMINATOR;
                    amax.push(a);
                    a / DENOMINATOR
                }
                Format::Mxfp8 => 1.0,
            };
            let mut values = Vec::with_capacity(rows * k);
            for _ in 0..rows {
                let (c, s): (Vec<u8>, Vec<u8>) = match format {
                    // Scales from 0.5 to 1.875.
                    Format::Nvfp4 => (
                        (0..qw).map(|_| r.word() as u8).collect(),
                        (0..sw).map(|_| 0x30 + (r.word() % 16) as u8).collect(),
                    ),
                    // Values of 2^-3 to 3.75, and scales of 2^-5 to 2^-3.
                    Format::Mxfp8 => (
                        (0..qw)
                            .map(|_| {
                                let w = r.word();
                                (w as u8 & 0x80) | ((4 + (w >> 8) % 5) as u8) << 3 | (w >> 16) as u8 & 7
                            })
                            .collect(),
                        (0..sw).map(|_| 122 + (r.word() % 3) as u8).collect(),
                    ),
                };
                values.extend((0..k).map(|j| match format {
                    Format::Nvfp4 => nvfp4::e2m1(c[j / 2] >> (4 * (j % 2)) & 15) * nvfp4::e4m3_abs(s[j / 16]) * factor,
                    Format::Mxfp8 => mxfp8::e4m3(c[j]) * 2f32.powi(i32::from(s[j / 32]) - 127),
                }));
                codes.extend(c);
                scales.extend(s);
            }
            mats[m].push(Mat::new(rows, k, values));
        }
        let (qt, st) = match format {
            Format::Nvfp4 => ("U8", "F8_E4M3"),
            Format::Mxfp8 => ("F8_E4M3", "U8"),
        };
        put(t, name(w, "weight"), qt, &[ne, rows, qw], codes);
        put(t, name(w, "weight_scale"), st, &[ne, rows, sw], scales);
        if format == Format::Nvfp4 {
            floats(t, name(w, "weight_amax"), &[ne], &amax);
            floats(t, name(w, "weight_outer_scale_denominator"), &[1], &[DENOMINATOR]);
        }
    }
    let [gate_up, down] = mats;
    gate_up.into_iter().zip(down).map(|(gate_up, down)| Expert { gate_up, down }).collect()
}

impl Synthetic {
    /// The checkpoint of [`hp`] from `seed`.
    pub fn new(seed: u64) -> Synthetic {
        Synthetic::of(hp(), seed, false)
    }

    /// The checkpoint of [`hp`] from `seed`, its router's bias such that each layer's tokens all take the same 8
    /// experts. A batch's products round their inputs to BF16 or F16 for the tensor cores, and a random router's near
    /// ties then take other experts than the reference's, which moves the logits by more than the rounding: the logits
    /// of batches are the reference's for a router of no near ties.
    pub fn pinned(seed: u64) -> Synthetic {
        Synthetic::of(hp(), seed, true)
    }

    /// The checkpoint of [`pinned`](Synthetic::pinned), of experts of 512 pairs: more bytes than the caches of full
    /// attention of a sequence of 2048 tokens.
    pub fn wide(seed: u64) -> Synthetic {
        Synthetic::of(Hp { n_ff_exp: 512, ..hp() }, seed, true)
    }

    fn of(hp: Hp, seed: u64, pinned: bool) -> Synthetic {
        let mut w = Weights::random(&hp, seed);
        if pinned {
            for (i, l) in w.layers.iter_mut().enumerate() {
                for (e, b) in l.router_bias.iter_mut().enumerate() {
                    *b = if (e + 5 * i) % 16 == 0 { 100.0 } else { 0.0 };
                }
            }
        }
        let (mut r, mut t) = (Numbers::new(seed + 1), Tensors::new());
        let (n, kv, core) = (hp.n_embd, hp.kv_dim(), hp.loop_end - hp.loop_start);
        let mut msg = (vec![0.0; 2 * core * n], vec![0.0; 2 * core * n]);
        for (i, l) in w.layers.iter_mut().enumerate() {
            let name = |s: &str| format!("model.llm.layers.{i}.{s}");
            let swa = hp.is_swa[i];
            match swa {
                true => floats(&mut t, name("attn_norm.weight"), &[n], &l.in_norms[0]),
                false => {
                    for (j, s) in ["q", "k", "v"].into_iter().enumerate() {
                        floats(&mut t, name(&format!("{s}_input_norm.weight")), &[n], &l.in_norms[j]);
                    }
                }
            }
            if let Some(q) = &l.attn_q {
                let shape = if swa { vec![n] } else { vec![3, n] };
                floats(&mut t, format!("model.llm.attn_res.attn_queries.{}", i - 1), &shape, q);
            }
            floats(&mut t, format!("model.llm.attn_res.mlp_queries.{i}"), &[n], &l.ffn_q);
            floats(&mut t, name("mlp_norm.weight"), &[n], &l.ffn_norm);
            let projections = [
                ("wq_du", &mut l.wq),
                ("gate_attn", &mut l.gate),
                ("wr_du", &mut l.wr),
                ("attn_sink_proj", &mut l.sink),
                ("wk_dv", &mut l.wk),
                ("wv_dv", &mut l.wv),
                ("wo_ud", &mut l.wo),
            ];
            for (s, m) in projections {
                dense(&mut t, name(&format!("attn.{s}.weight")), m);
            }
            match &mut l.taps {
                Some([tk, tv]) => {
                    dense(&mut t, name("attn.k_sconv.weight_proj"), tk);
                    dense(&mut t, name("attn.v_sconv.weight_proj"), tv);
                    conv(&mut t, name("attn.k_sconv.static_w"), &l.k_conv, kv, true);
                    conv(&mut t, name("attn.v_sconv.static_w"), &l.v_conv, kv, true);
                }
                None => {
                    conv(&mut t, name("attn.k_sconv.weight"), &l.k_conv, kv, false);
                    conv(&mut t, name("attn.v_sconv.weight"), &l.v_conv, kv, false);
                }
            }
            conv(&mut t, name("attn_sconv.weight"), &l.post_conv, n, false);
            conv(&mut t, name("mlp_sconv.weight"), &l.ffn_conv, n, false);
            dense(&mut t, name("mlp.gate.weight"), &mut l.router);
            floats(&mut t, name("mlp.gate.bias"), &[hp.n_expert], &l.router_bias);
            floats(&mut t, name("attn.q_l2_clip.scale"), &[hp.n_head, hp.head_dim], &l.q_clip);
            floats(&mut t, name("attn.rel_l2_clip.scale"), &[hp.n_head, hp.n_rel], &l.rel_clip);
            let extent = l.rel_proj.len() / hp.n_rel;
            bf16s(&mut t, name("attn.rel_logits_proj.proj"), &[hp.n_rel, extent], &mut l.rel_proj);
            if let Some(lp) = &mut l.lp {
                for (c, s) in ["attn", "k", "v", "mlp"].into_iter().enumerate() {
                    let ctl = |w: &str| name(&format!("controllers.{s}.{w}"));
                    dense(&mut t, ctl("down_weight"), &mut lp.down[c]);
                    dense(&mut t, ctl("forget_weight"), &mut lp.forget[c]);
                    dense(&mut t, ctl("gain_weight"), &mut lp.gain[c]);
                }
                let j = i - hp.loop_start;
                msg.0[2 * j * n..(2 * j + 2) * n].copy_from_slice(&lp.q_mlp);
                msg.1[2 * j * n..(2 * j + 2) * n].copy_from_slice(&lp.k_v);
            }
            l.experts = experts(&mut t, &mut r, &hp, format(&hp, i), i);
        }
        floats(&mut t, "model.llm.middle_cycle_cross_pass_queries".into(), &[2 * core, n], &msg.0);
        floats(&mut t, "model.llm.middle_cycle_cross_pass_kv_queries".into(), &[2 * core, n], &msg.1);
        floats(&mut t, "model.llm.embed_norm.weight".into(), &[n], &w.tok_norm);
        floats(&mut t, "model.llm.attn_res.output_query".into(), &[n], &w.out_q);
        floats(&mut t, "model.llm.norm.weight".into(), &[n], &w.out_norm);
        dense(&mut t, "model.llm.embed.weight".into(), &mut w.embed);
        bf16s(&mut t, "model.llm.unembed.weight".into(), &[hp.n_vocab_padded, n], &mut w.unembed.w);
        Synthetic { hp, weights: w, tensors: t }
    }

    /// Writes the checkpoint's config.json and model.safetensors to `dir`.
    pub fn write(&self, dir: &Path) -> std::io::Result<()> {
        std::fs::create_dir_all(dir)?;
        std::fs::write(dir.join("config.json"), config(&self.hp).to_string())?;
        std::fs::write(dir.join("model.safetensors"), safetensors(&self.tensors))
    }

    /// Writes a drafter of `dhp` from `seed` beside the checkpoint that [`write`](Synthetic::write) wrote to `dir`: its
    /// mtp.safetensors, and the mtp_config of config.json.
    pub fn write_draft(&self, dir: &Path, dhp: &DraftHp, seed: u64) -> std::io::Result<()> {
        let mut dw = DraftWeights::random(dhp, self.hp.n_vocab_padded, seed);
        let (mut t, hd) = (Tensors::new(), [dhp.head_dim]);
        let n = [dhp.n_embd];
        for (l, w) in dw.layers.iter_mut().enumerate() {
            let p = |s: &str| format!("layers.{l}.{s}");
            bf16s(&mut t, p("dflare_norm.weight"), &n, &mut w.mix_norm);
            bf16s(&mut t, p("input_layernorm.weight"), &n, &mut w.attn_norm);
            bf16s(&mut t, p("post_attention_layernorm.weight"), &n, &mut w.ffn_norm);
            bf16s(&mut t, p("self_attn.q_norm.weight"), &hd, &mut w.q_norm);
            bf16s(&mut t, p("self_attn.k_norm.weight"), &hd, &mut w.k_norm);
            bf16s(&mut t, p("self_attn.k_norm_ctx.weight"), &hd, &mut w.k_ctx_norm);
            let mats = [
                ("q_proj", &mut w.wq),
                ("k_proj", &mut w.wk),
                ("v_proj", &mut w.wv),
                ("k_proj_ctx", &mut w.wk_ctx),
                ("v_proj_ctx", &mut w.wv_ctx),
                ("o_proj", &mut w.wo),
            ];
            for (name, m) in mats {
                dense(&mut t, p(&format!("self_attn.{name}.weight")), m);
            }
            for (name, m) in [("gate_proj", &mut w.gate), ("up_proj", &mut w.up), ("down_proj", &mut w.down)] {
                dense(&mut t, p(&format!("mlp.{name}.weight")), m);
            }
        }
        let mut fuse: Vec<f32> = dw.fuse.iter().flatten().copied().collect();
        bf16s(&mut t, "fuse_weight".into(), &[dw.fuse.len(), dhp.targets.len()], &mut fuse);
        bf16s(&mut t, "norm.weight".into(), &n, &mut dw.norm);
        bf16s(&mut t, "mask_embed".into(), &n, &mut dw.mask);
        bf16s(&mut t, "markov_head.dflare_norm.weight".into(), &n, &mut dw.markov_norm);
        dense(&mut t, "markov_head.hidden_out.weight".into(), &mut dw.hidden_out);
        bf16s(&mut t, "markov_head.hidden_out.bias".into(), &n, &mut dw.hidden_out_b);
        dense(&mut t, "markov_head.markov_w1.weight".into(), &mut dw.w1);
        dense(&mut t, "markov_head.rnn_proj.weight".into(), &mut dw.rnn);
        bf16s(&mut t, "markov_head.rnn_proj.bias".into(), &[3 * dhp.rank], &mut dw.rnn_b);
        let mut config = config(&self.hp);
        let local: Vec<usize> = (0..dhp.local.len()).filter(|&l| dhp.local[l]).collect();
        config["mtp_config"] = serde_json::json!({
            "markov_head_type": "rnn_hidden",
            "num_hidden_layers": dhp.local.len(),
            "local_layer_ids": local,
            "hidden_size": dhp.n_embd,
            "num_attention_heads": dhp.n_head,
            "num_key_value_heads": dhp.n_head_kv,
            "head_dim": dhp.head_dim,
            "intermediate_size": dhp.n_ff,
            "rms_norm_eps": dhp.eps,
            "rope_theta": dhp.theta,
            "sliding_window_size": dhp.window,
            "block_size": dhp.block,
            "markov_rank": dhp.rank,
            "target_layer_ids": dhp.targets,
        });
        std::fs::write(dir.join("config.json"), config.to_string())?;
        std::fs::write(dir.join("mtp.safetensors"), safetensors(&t))
    }
}

impl Synthetic {
    /// Writes a vision tower of [`VisionHp::small`] from `seed` beside the checkpoint that [`write`](Synthetic::write)
    /// wrote to `dir`: its tensors in vision.safetensors, an index of both files, and the vision_config of
    /// config.json. The tower's shape and weights, as the checkpoint has them.
    pub fn write_vision(&self, dir: &Path, seed: u64) -> std::io::Result<(VisionHp, VisionWeights)> {
        let hp = VisionHp::small(self.hp.n_embd);
        let mut w = VisionWeights::random(&hp, seed);
        let (mut t, e, f) = (Tensors::new(), hp.n_embd, hp.n_ff);
        let embed = |s: &str| vision::tensor(&format!("backbone.embeddings.{s}"));
        dense(&mut t, embed("patch_embedding.weight"), &mut w.patch);
        bf16s(&mut t, embed("position_embedding"), &[hp.grid * hp.grid, e], &mut w.pos);
        bf16s(&mut t, embed("class_embedding"), &[e], &mut w.class);
        bf16s(&mut t, embed("cls_position_embedding"), &[e], &mut w.class_pos);
        let [pre_w, pre_b] = &mut w.pre;
        bf16s(&mut t, vision::tensor("backbone.ln_pre.weight"), &[e], pre_w);
        bf16s(&mut t, vision::tensor("backbone.ln_pre.bias"), &[e], pre_b);
        for (i, l) in w.layers.iter_mut().enumerate() {
            let p = |s: &str| vision::layer_tensor(i, s);
            for (name, [weight, bias]) in [("ln_1", &mut l.ln1), ("ln_2", &mut l.ln2)] {
                bf16s(&mut t, p(&format!("{name}.weight")), &[e], weight);
                bf16s(&mut t, p(&format!("{name}.bias")), &[e], bias);
            }
            bf16s(&mut t, p("ls_1.gamma"), &[e], &mut l.ls1);
            bf16s(&mut t, p("ls_2.gamma"), &[e], &mut l.ls2);
            for (j, s) in ["q", "k", "v"].iter().enumerate() {
                let mut rows = l.qkv.w[j * e * e..(j + 1) * e * e].to_vec();
                bf16s(&mut t, p(&format!("self_attn.{s}_proj.weight")), &[e, e], &mut rows);
                let mut b = l.qkv_b[j * e..(j + 1) * e].to_vec();
                bf16s(&mut t, p(&format!("self_attn.{s}_proj.bias")), &[e], &mut b);
            }
            dense(&mut t, p("self_attn.out_proj.weight"), &mut l.out);
            bf16s(&mut t, p("self_attn.out_proj.bias"), &[e], &mut l.out_b);
            dense(&mut t, p("mlp.c_fc.weight"), &mut l.fc);
            bf16s(&mut t, p("mlp.c_fc.bias"), &[f], &mut l.fc_b);
            dense(&mut t, p("mlp.c_proj.weight"), &mut l.proj);
            bf16s(&mut t, p("mlp.c_proj.bias"), &[e], &mut l.proj_b);
        }
        dense(&mut t, vision::tensor("proj_in.weight"), &mut w.proj_in);
        dense(&mut t, vision::tensor("proj_out.weight"), &mut w.proj_out);
        let mut map = serde_json::Map::new();
        for (names, file) in [(&self.tensors, "model.safetensors"), (&t, "vision.safetensors")] {
            map.extend(names.keys().map(|name| (name.clone(), file.into())));
        }
        let index = serde_json::json!({ "weight_map": map });
        std::fs::write(dir.join("model.safetensors.index.json"), index.to_string())?;
        std::fs::write(dir.join("vision.safetensors"), safetensors(&t))?;
        let mut config = config(&self.hp);
        config["vision_config"] = serde_json::json!({
            "model_type": "inkling2_vision",
            "projector_bias": false,
            "hidden_size": e,
            "num_attention_heads": hp.n_head,
            "num_hidden_layers": hp.n_layer,
            "mlp_ratio": f as f64 / e as f64,
            "native_patch_size": hp.patch,
            "adapter_merge_size": hp.merge,
            "posemb_grid_size": hp.grid,
            "layer_norm_eps": hp.eps,
            "projection_hidden_dim": hp.n_mid,
            "text_hidden_size": hp.n_out,
        });
        std::fs::write(dir.join("config.json"), config.to_string())?;
        Ok((hp, w))
    }
}

/// A drafter of a model of `hp` of the GPU's kernels' heads at small sizes: 2 kv heads of 3 queries each, of 128
/// values; a window of 6 positions, and blocks of 8.
pub fn draft_hp(hp: &Hp) -> DraftHp {
    let visits = hp.schedule().len();
    DraftHp {
        n_embd: hp.n_embd,
        n_head: 6,
        n_head_kv: 2,
        head_dim: 128,
        n_ff: 256,
        eps: 1e-6,
        theta: 10000.0,
        local: vec![true, false, true],
        window: 6,
        block: 8,
        rank: 16,
        targets: vec![1, visits / 2 + 1, visits],
    }
}

/// The bytes of a safetensors file of `tensors`.
fn safetensors(tensors: &Tensors) -> Vec<u8> {
    let (mut header, mut at) = (serde_json::Map::new(), 0);
    for (name, t) in tensors {
        let range = [at, at + t.bytes.len()];
        header.insert(name.clone(), serde_json::json!({ "dtype": t.dtype, "shape": t.shape, "data_offsets": range }));
        at += t.bytes.len();
    }
    let mut header = serde_json::Value::Object(header).to_string();
    while !header.len().is_multiple_of(8) {
        header.push(' ');
    }
    let mut file = Vec::with_capacity(8 + header.len() + at);
    file.extend((header.len() as u64).to_le_bytes());
    file.extend(header.as_bytes());
    for t in tensors.values() {
        file.extend(&t.bytes);
    }
    file
}

/// The config.json of a model of `hp`.
fn config(hp: &Hp) -> serde_json::Value {
    let local: Vec<usize> = (0..hp.n_phys).filter(|&i| hp.is_swa[i]).collect();
    serde_json::json!({
        "model_type": "inkling2_loop",
        "text_config": {
            "num_hidden_layers": hp.n_phys,
            "local_layer_ids": local,
            "hidden_size": hp.n_embd,
            "num_attention_heads": hp.n_head,
            "num_key_value_heads": hp.n_head_kv,
            "head_dim": hp.head_dim,
            "swa_head_dim": hp.head_dim,
            "swa_num_attention_heads": hp.n_head,
            "swa_num_key_value_heads": hp.n_head_kv,
            "intermediate_size": hp.n_ff_exp,
            "n_routed_experts": hp.n_expert,
            "n_shared_experts": 0,
            "num_experts_per_tok": hp.n_used,
            "loop_config": {
                "core_start": hp.loop_start,
                "core_end": hp.loop_end,
                "num_passes": hp.n_passes,
                "gate_rank": hp.gate_rank,
                "is_varloop": false,
            },
            "n_layers_per_attn_res_block": hp.block_size,
            "d_rel": hp.n_rel,
            "rel_extent": hp.rel_extent,
            "sliding_window_size": hp.n_swa,
            "sconv_kernel_size": hp.n_conv,
            "rms_norm_eps": hp.eps,
            "qk_l2_clip_threshold": hp.qk_clip,
            "rel_l2_clip_threshold": hp.rel_clip,
            "log_scaling_n_floor": hp.log_floor,
            "log_scaling_alpha": hp.log_alpha,
            "mlp_gate_softcap": hp.situ_beta,
            "mlp_up_softcap": hp.situ_lb,
            "route_scale": hp.w_scale,
            "final_logit_softcapping": hp.softcap,
            "vocab_size": hp.n_vocab_padded,
            "unpadded_vocab_size": hp.n_vocab,
            "use_value_norm_no_gamma": true,
            "use_gate_bias": true,
            "attn_res_normalize_values": true,
            "q_bias": false,
            "o_bias": false,
        }
    })
}

/// A directory for a test's files, which is removed when this is dropped.
pub struct Scratch(pub PathBuf);

impl Scratch {
    pub fn new(what: &str) -> Scratch {
        Scratch(std::env::temp_dir().join(format!("ik-engine-{what}-{}", std::process::id())))
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    use ik_model::Decoder;
    use ik_model::checkpoint::Checkpoint;
    use ik_model::decoder::Cancelled;
    use ik_model::reference::{Model, Run, situ};
    use ik_model::sampler::argmax;
    use ik_model::{Sampler, SamplingParams};

    use super::*;
    use crate::engine::{REST, SETTLE};
    use crate::shape::{self, USED};
    use crate::{Engine, Options, experts};

    /// How far from the reference's a prompt's logits are, of 1 or of the largest: the GPU takes the experts' inputs of
    /// a batch as two terms of NVFP4 where it multiplies FP4, each value to about 8 bits, a rounding that a small
    /// difference before it may move a step; else in f16.
    const PROMPT: f32 = if cfg!(feature = "blackwell") { 0.1 } else { 1e-2 };

    /// The largest difference of `got` and `want`, infinite where one is NaN, and the largest of `want`.
    fn apart(got: &[f32], want: &[f32]) -> (f32, f32) {
        assert_eq!(got.len(), want.len());
        let differ = |(a, b): (&f32, &f32)| if (a - b).is_nan() { f32::INFINITY } else { (a - b).abs() };
        let worst = got.iter().zip(want).map(differ).fold(0.0, f32::max);
        (worst, want.iter().map(|w| w.abs()).fold(0.0, f32::max))
    }

    /// A drafter's cycles decode the tokens that greedy decoding does, whether the model takes all of a cycle's
    /// guesses, some or none, and whatever calls come between them: the sequence and the rings go back to where the
    /// tokens that the calls have taken leave them, and its checkpoint is where they were. It runs where a GPU is.
    #[test]
    fn a_drafters_cycles_decode_the_tokens_of_greedy_decoding() {
        cycles_decode_greedily("draft", Sampler::greedy);
    }

    /// A draw of a temperature of `1e-4`, which the GPU makes, of steps and of a drafter's cycles, decodes the tokens
    /// that greedy decoding does: the weight of each token but the most likely is below the least share, `e^-30`,
    /// where the most likely's logit is `0.003` or more past its, as of a model of random weights, which gives none
    /// that near. Of a cycle, the draw takes each guess that is the most likely, and of each that is not, it draws
    /// the most likely of the others. It runs where a GPU is.
    #[test]
    fn a_draw_near_a_temperature_of_0_decodes_the_tokens_of_greedy_decoding_by_steps_and_by_cycles() {
        let params =
            SamplingParams { temperature: 1e-4, top_k: 0, top_p: 1.0, min_p: 0.0, seed: 3, ..Default::default() };
        cycles_decode_greedily("drawn", || Sampler::new(params.clone()));
    }

    /// Greedy decoding of plain steps, and then of a `sampler`'s of plain steps and of a drafter's cycles, as
    /// [`a_drafters_cycles_decode_the_tokens_of_greedy_decoding`] says, of a checkpoint in a scratch directory `name`d.
    fn cycles_decode_greedily(name: &str, sampler: impl Fn() -> Sampler) {
        if kernite_cuda::Cuda::new().is_err() {
            eprintln!("no GPU: the engine is not run");
            return;
        }
        let s = Synthetic::new(11);
        let dir = Scratch::new(name);
        s.write(&dir.0).unwrap();
        let dhp = draft_hp(&s.hp);
        s.write_draft(&dir.0, &dhp, 5).unwrap();
        let (prompt, count, guesses) = ([3, 17, 42, 3, 9, 49, 0, 21, 5, 5, 8], 64, 3);
        let plain = Options { ctx: 128, nodes: Some(1), ..Options::default() };
        let mut d = Engine::load(&dir.0, &plain).unwrap();
        let mut want = vec![argmax(&d.feed(&prompt, &mut |_, _| {}).unwrap().0)];
        for _ in 0..count {
            want.push(d.decode_sampled(*want.last().unwrap(), &mut Sampler::greedy()).unwrap());
        }
        let mut s = sampler();
        let mut stepped = vec![argmax(&d.feed(&prompt, &mut |_, _| {}).unwrap().0)];
        for _ in 0..count {
            stepped.push(d.decode_sampled(*stepped.last().unwrap(), &mut s).unwrap());
        }
        assert_eq!(stepped, want);
        drop(d);
        let sequence = [&prompt[..], &want].concat();
        let mut d = Engine::load(&dir.0, &Options { draft: guesses, ..plain }).unwrap();
        d.unpaced();
        d.feed(&prompt, &mut |_, _| {}).unwrap();
        let (mut got, mut cycle, mut s) = (vec![want[0]], 0, sampler());
        while got.len() <= count {
            // Of each cycle, the drafter's guesses, all the model's, or all but one; of which it checks all, or the
            // first alone, of which the drafter is sure and of the others not.
            if let Some((at, picks, sure)) = d.guesses() {
                for (j, (pick, sure)) in picks.iter_mut().zip(sure).enumerate() {
                    let right = *sequence.get(at + 1 + j).unwrap_or(&0);
                    *pick = match cycle % 3 {
                        0 => *pick,
                        2 if j == cycle / 3 % guesses => (right + 1) % 50,
                        _ => right,
                    };
                    *sure = if cycle / 3 % 2 == 1 && j > 0 { 0.5 } else { 1.0 };
                }
                cycle += 1;
            }
            if got.len() == 30 {
                d.checkpoint().unwrap();
            }
            got.push(d.decode_sampled(*got.last().unwrap(), &mut s).unwrap());
        }
        assert_eq!(got, want);
        assert_eq!(d.tokens(), &sequence[..prompt.len() + count]);
        let (cycles, kept) = d.cycles();
        assert!(kept > cycles + count / 4, "{cycles} cycles kept {kept} tokens");
        // Back at the checkpoint, the same tokens again, each in a cycle of the drafter's guesses.
        d.back_to_checkpoint().unwrap();
        let at = d.tokens().len() - prompt.len();
        let mut again = vec![want[at]];
        while again.len() < count - at {
            again.push(d.decode_sampled(*again.last().unwrap(), &mut s).unwrap());
        }
        assert_eq!(again, want[at..count]);
    }

    #[test]
    fn the_checkpoint_has_what_the_engine_reads_and_its_nodes_give_the_references_experts() {
        let s = Synthetic::new(5);
        let dir = Scratch::new("experts");
        s.write(&dir.0).unwrap();
        let ck = Checkpoint::open(&dir.0).unwrap();
        let hp = Hp::from_config(&ck.config).unwrap();
        shape::check(&hp).unwrap();
        assert_eq!(hp.is_swa, s.hp.is_swa);
        let nodes = kernite_graph_engine::nodes::<2>().unwrap();
        let mut r = Numbers::new(9);
        let x = r.floats(hp.n_embd, 1.0);
        let mut ordered = vec![0.0; hp.n_embd];
        ik_cpu::order(&[&x], &mut ordered);
        let chosen = [(5, 0.25), (17, 0.5), (127, 0.125)];
        for (i, l) in s.weights.layers.iter().enumerate() {
            let layer = experts::read(&ck, &hp, i).unwrap();
            assert_eq!(layer.format, format(&hp, i));
            let mut got = vec![0.0; hp.n_embd];
            for node in experts::at_nodes(&hp, &layer, &nodes, None).unwrap() {
                let (picks, mut out) = (chosen.map(|(e, wt)| (0, e, wt)), vec![0.0; hp.n_embd]);
                node.step(kernite_cpu::Grid::new(1, 4), &ordered, &picks, &mut ik_cpu::Room::default(), &mut out)
                    .unwrap();
                got.iter_mut().zip(&out).for_each(|(g, o)| *g += o);
            }
            let mut want = vec![0.0; hp.n_embd];
            for &(e, wt) in &chosen {
                let ex = &l.experts[e];
                let gu = ex.gate_up.times(&x);
                let act: Vec<f32> =
                    gu.as_chunks().0.iter().map(|&[g, u]| situ(g, u, hp.situ_beta, hp.situ_lb)).collect();
                want.iter_mut().zip(ex.down.times(&act)).for_each(|(w, y)| *w += wt * y);
            }
            let (worst, most) = apart(&got, &want);
            assert!(worst <= 1e-4 * most, "layer {i}: {worst} apart of {most}");
        }
    }

    /// The logits of a server's operations on a sequence of `d`: prompts that go on from the sequence, or from the end
    /// of the last prompt, or start again; a branch and the checkpoint it comes back to; a rollback; a reset.
    fn script(d: &mut dyn Decoder) -> Vec<Vec<f32>> {
        let mut out = vec![];
        let feed = |d: &mut dyn Decoder, prompt: &[u32], reuse: usize| {
            let (logits, reused) = d.feed(prompt, &mut |_, _| {}).unwrap();
            assert_eq!(reused, reuse, "{prompt:?}");
            logits
        };
        out.push(feed(d, &[3, 17, 42, 3], 0));
        out.extend([9, 49].map(|t| d.decode(t).unwrap()));
        out.push(feed(d, &[3, 17, 42, 3, 9, 49, 0, 21], 6));
        out.push(d.decode(5).unwrap());
        out.push(feed(d, &[3, 17, 42, 3, 9, 49, 0, 21, 8, 8], 8));
        d.checkpoint().unwrap();
        out.push(d.extend(&[1, 2, 3], &mut |_| {}).unwrap());
        d.back_to_checkpoint().unwrap();
        // The most likely token after 7 is the greatest of the logits after it.
        d.checkpoint().unwrap();
        let best = d.decode_sampled(7, &mut Sampler::greedy()).unwrap();
        d.back_to_checkpoint().unwrap();
        out.push(d.decode(7).unwrap());
        assert_eq!(best, argmax(out.last().unwrap()), "the most likely token after 7");
        assert_eq!(d.rollback(0).unwrap(), 10);
        out.push(d.decode(6).unwrap());
        d.reset().unwrap();
        out.push(feed(d, &[21, 3], 0));
        assert_eq!(d.tokens(), [21, 3]);
        out
    }

    /// The logits of single tokens fed and decoded, after a reset too.
    fn tokens(d: &mut dyn Decoder) -> Vec<Vec<f32>> {
        let mut out = vec![d.feed(&[3], &mut |_, _| {}).unwrap().0];
        out.extend([17, 42, 3, 9, 49].map(|t| d.decode(t).unwrap()));
        d.reset().unwrap();
        out.push(d.feed(&[21], &mut |_, _| {}).unwrap().0);
        out
    }

    /// The engine's logits are the reference's: of single tokens with a random router, close to the sums' order; of a
    /// server's operations, batches among them, with a router of no near ties, as close as [`PROMPT`] says. With the
    /// experts on the GPU, on the nodes, and on both, and the attention's output projections and the vocabulary head's
    /// rows likewise. It runs where a GPU is.
    #[test]
    fn the_engine_gives_the_references_logits() {
        if kernite_cuda::Cuda::new().is_err() {
            eprintln!("no GPU: the engine is not run");
            return;
        }
        type Script = fn(&mut dyn Decoder) -> Vec<Vec<f32>>;
        let cases: [(_, Script, f32); 2] =
            [(Synthetic::new(11), tokens, 2e-3), (Synthetic::pinned(11), script, PROMPT)];
        for (s, script, close) in cases {
            let dir = Scratch::new("engine");
            s.write(&dir.0).unwrap();
            let want = script(&mut Run::new(Model { hp: s.hp.clone(), w: &s.weights }, 64));
            let cases = [
                (1, None, [None, None, None]),
                (2, Some(0), [Some(0), Some(0), Some(0)]),
                (2, Some(40), [Some(1), Some(2), Some(32)]),
            ];
            for (nodes, slots, [outputs, qkv, head]) in cases {
                let options = Options { ctx: 64, nodes: Some(nodes), slots, outputs, qkv, head, ..Options::default() };
                let got = script(&mut Engine::load(&dir.0, &options).unwrap());
                for (k, (got, want)) in got.iter().zip(&want).enumerate() {
                    let (worst, most) = apart(got, want);
                    assert!(
                        worst <= close * most.max(1.0),
                        "{nodes} nodes, {slots:?} slots, {outputs:?} output and {qkv:?} q, k and v projections, \
                         {head:?} rows of the head, logits {k}: {worst} apart"
                    );
                }
            }
        }
    }

    /// A PNG of `w` by `h` pixels of a pattern of `seed`'s.
    fn png(w: u32, h: u32, seed: u32) -> Vec<u8> {
        let picture = image::RgbImage::from_fn(w, h, |x, y| {
            image::Rgb([(x * 7 + seed * 31) as u8, (y * 5 + x * seed) as u8, (x ^ y ^ seed) as u8])
        });
        let mut bytes = std::io::Cursor::new(vec![]);
        picture.write_to(&mut bytes, image::ImageFormat::Png).unwrap();
        bytes.into_inner()
    }

    /// A prompt that has pictures between its tokens gives the reference's logits, of the GPU's tower's rows, which
    /// are the reference's to some 0.3%: two pictures of 2 by 2 cells and 1 by 3, and a token after them. A picture
    /// sent again keeps its ids, and another in its place moves the logits, as the reference's: by 0.59 of 1.4. It
    /// runs where a GPU is.
    #[test]
    fn a_prompt_with_pictures_gives_the_references_logits() {
        if kernite_cuda::Cuda::new().is_err() {
            eprintln!("no GPU: the engine is not run");
            return;
        }
        let s = Synthetic::pinned(5);
        let dir = Scratch::new("vision");
        s.write(&dir.0).unwrap();
        let (vhp, vw) = s.write_vision(&dir.0, 9).unwrap();
        let mut reference = Run::new(Model { hp: s.hp.clone(), w: &s.weights }, 128).seeing(vhp, &vw);
        let mut engine = Engine::load(&dir.0, &Options { ctx: 128, ..Options::default() }).unwrap();
        let (a, b, c) = (png(70, 50, 1), png(30, 90, 2), png(70, 50, 3));
        let mut prompt = vec![3, 17];
        for (picture, cells) in [(&a, 4), (&b, 3)] {
            let ids = engine.picture(picture).unwrap();
            assert_eq!((ids.clone(), ids.len()), (reference.picture(picture).unwrap(), cells));
            prompt.extend(ids);
            prompt.extend([9, 42]);
        }
        assert_eq!(engine.picture(&a).unwrap(), prompt[2]..prompt[2] + 4);
        let want = [reference.feed(&prompt, &mut |_, _| {}).unwrap().0, reference.decode(5).unwrap()];
        let got = [engine.feed(&prompt, &mut |_, _| {}).unwrap().0, engine.decode(5).unwrap()];
        for (k, (got, want)) in got.iter().zip(&want).enumerate() {
            let (worst, most) = apart(got, want);
            assert!(worst <= PROMPT * most.max(1.0), "logits {k}: {worst} apart");
        }
        let other = engine.picture(&c).unwrap();
        assert_eq!(reference.picture(&c).unwrap(), other);
        let swapped: Vec<u32> = [&prompt[..2], &other.collect::<Vec<_>>(), &prompt[6..]].concat();
        let want_moved = reference.feed(&swapped, &mut |_, _| {}).unwrap().0;
        let moved = engine.feed(&swapped, &mut |_, _| {}).unwrap().0;
        let ((worst, most), (by, _)) = (apart(&moved, &want_moved), apart(&want_moved, &want[0]));
        assert!(worst <= PROMPT * most.max(1.0), "logits of another picture: {worst} apart");
        assert!(by > 2.0 * PROMPT * most.max(1.0), "another picture moves the logits by {by} alone");
    }

    /// Tokens each alone, in one step, give the logits that each gives decoded alone, bit for bit: after a prompt, of
    /// 8 tokens and of 3, with the experts on the GPU, and on the nodes too, of one engine, whose nodes' threads sum
    /// as they sum each time, and whose batch is the least, 16. It runs where a GPU is.
    #[test]
    fn tokens_each_alone_give_the_logits_of_each_decoded() {
        if kernite_cuda::Cuda::new().is_err() {
            eprintln!("no GPU: the engine is not run");
            return;
        }
        let s = Synthetic::new(11);
        let dir = Scratch::new("alone");
        s.write(&dir.0).unwrap();
        let (prompt, tokens) = ([3, 17, 42, 3, 9, 49, 0, 21], [8, 8, 1, 2, 30, 5, 6, 7]);
        for (nodes, slots, batch) in [(1, None, None), (2, Some(40), Some(16))] {
            let options = Options { ctx: 64, nodes: Some(nodes), slots, batch, ..Options::default() };
            let mut d = Engine::load(&dir.0, &options).unwrap();
            d.feed(&prompt, &mut |_, _| {}).unwrap();
            d.checkpoint().unwrap();
            let want: Vec<Vec<f32>> = tokens.iter().chain(&[4, 4, 4]).map(|&t| d.decode(t).unwrap()).collect();
            let decoded = d.tokens().to_vec();
            d.back_to_checkpoint().unwrap();
            let got = [d.alone(&tokens).unwrap(), d.alone(&[4, 4, 4]).unwrap()].concat();
            for (k, (got, want)) in got.iter().zip(&want).enumerate() {
                let same = got.iter().zip(want).all(|(g, w)| g.to_bits() == w.to_bits());
                assert!(same, "{nodes} nodes, {slots:?} slots, token {k}: {:?} apart", apart(got, want));
            }
            assert_eq!(d.tokens(), decoded);
        }
    }

    /// A decoding past [`SETTLE`] tokens has its steps take [`REST`] at most, and gives the memory of its batch's to
    /// the cache of experts, which the next prompt's steps take back: the logits are the reference's all the while, as
    /// close as [`PROMPT`] says, and a drafter's cycles decode the tokens of greedy decoding across both. It runs where
    /// a GPU is.
    #[test]
    fn a_long_decoding_gives_its_batch_to_the_cache_and_a_prompt_takes_it_back() {
        if kernite_cuda::Cuda::new().is_err() {
            eprintln!("no GPU: the engine is not run");
            return;
        }
        let s = Synthetic::pinned(11);
        let dir = Scratch::new("settle");
        s.write(&dir.0).unwrap();
        s.write_draft(&dir.0, &draft_hp(&s.hp), 5).unwrap();
        let count = SETTLE + 44;
        let prompt: Vec<u32> = (0..40).map(|i| (i * 7 % 50) as u32).collect();
        let decoded: Vec<u32> = (0..count).map(|i| (i * 11 % 50) as u32).collect();
        let more: Vec<u32> = (0..30).map(|i| (i * 13 % 50) as u32).collect();
        let sequence = [&prompt[..], &decoded, &more].concat();
        // The logits of the prompt and of each token decoded; then of the prompt after them, and of some tokens after
        // it; and of the engine, the batch of its steps after each.
        let first = |d: &mut dyn Decoder| -> Vec<Vec<f32>> {
            let mut logits = vec![d.feed(&prompt, &mut |_, _| {}).unwrap().0];
            logits.extend(decoded.iter().map(|&t| d.decode(t).unwrap()));
            logits
        };
        let then = |d: &mut dyn Decoder| -> Vec<Vec<f32>> {
            let mut logits = vec![d.feed(&sequence, &mut |_, _| {}).unwrap().0];
            logits.extend(more.iter().take(3).map(|&t| d.decode(t).unwrap()));
            logits
        };
        let mut reference = Run::new(Model { hp: s.hp.clone(), w: &s.weights }, 512);
        let want = [first(&mut reference), then(&mut reference)].concat();
        let options = Options { ctx: 512, nodes: Some(1), batch: Some(64), ..Options::default() };
        let mut engine = Engine::load(&dir.0, &options).unwrap();
        let mut got = first(&mut engine);
        let rested = engine.steps_batch();
        got.extend(then(&mut engine));
        assert_eq!((rested, engine.steps_batch()), (REST, 64));
        drop(engine);
        for (k, (got, want)) in got.iter().zip(&want).enumerate() {
            let (worst, most) = apart(got, want);
            assert!(worst <= PROMPT * most.max(1.0), "logits {k}: {worst} apart");
        }
        // Greedy decoding across both, of plain steps and of a drafter's cycles.
        let greedy = |options: &Options| {
            let mut d = Engine::load(&dir.0, options).unwrap();
            d.unpaced();
            let mut tokens = vec![argmax(&d.feed(&prompt, &mut |_, _| {}).unwrap().0)];
            while tokens.len() <= count {
                tokens.push(d.decode_sampled(*tokens.last().unwrap(), &mut Sampler::greedy()).unwrap());
            }
            let after = [&prompt[..], &tokens[..count], &more].concat();
            tokens.push(argmax(&d.feed(&after, &mut |_, _| {}).unwrap().0));
            for _ in 0..8 {
                tokens.push(d.decode_sampled(*tokens.last().unwrap(), &mut Sampler::greedy()).unwrap());
            }
            tokens
        };
        assert_eq!(greedy(&Options { draft: 3, ..options }), greedy(&options));
    }

    /// A sequence goes back to the end of its last prompt past steps that wrote over the rows of the sliding windows of
    /// it, which the engine copies to the host before: past a batch's step that wrote over the first of them, and past
    /// a rebatch that kept the window of the sequence's end alone. The logits of the tokens after are those after the
    /// prompt fed again, of the same steps: 1e-4 apart at most of the largest, where the rows lost moved them 2e-3
    /// at least. It runs where a GPU is.
    #[test]
    fn a_sequence_goes_back_to_its_prompt_past_steps_that_wrote_over_the_windows_rows() {
        if kernite_cuda::Cuda::new().is_err() {
            eprintln!("no GPU: the engine is not run");
            return;
        }
        let s = Synthetic::pinned(11);
        let dir = Scratch::new("windows");
        s.write(&dir.0).unwrap();
        let tokens = |n: usize, k: usize| -> Vec<u32> { (0..n).map(|i| (i * k % 50) as u32).collect() };
        let (first, more, decoded) = (tokens(1024, 7), tokens(1024, 13), tokens(SETTLE + 8, 11));
        let second = [&first[..], &[33]].concat();
        let after = [5, 21, 8];
        let options = Options { ctx: 4096, nodes: Some(1), batch: Some(512), ..Options::default() };
        // Of steps of 512 tokens, a window's cache has 1024 + 512 rows: the steps of `more`, to position 2050, write
        // over the first 514 rows of the first prompt's window. Past `SETTLE`, at position 1281, the rebatch to `REST`
        // keeps the window of the sequence's end in rows of 1024 + 256, past the second prompt's first 256.
        let mut d = Engine::load(&dir.0, &options).unwrap();
        d.feed(&first, &mut |_, _| {}).unwrap();
        for t in [9, 49] {
            d.decode(t).unwrap();
        }
        d.extend(&more, &mut |_| {}).unwrap();
        assert_eq!(d.rollback(0).unwrap(), first.len());
        let mut got = after.map(|t| d.decode(t).unwrap()).to_vec();
        assert_eq!(d.feed(&second, &mut |_, _| {}).unwrap().1, first.len());
        for &t in &decoded {
            d.decode(t).unwrap();
        }
        assert_eq!(d.rollback(0).unwrap(), second.len());
        got.extend(after.map(|t| d.decode(t).unwrap()));
        drop(d);
        let mut d = Engine::load(&dir.0, &options).unwrap();
        let mut want = vec![];
        for prompt in [&first, &second] {
            d.reset().unwrap();
            d.feed(prompt, &mut |_, _| {}).unwrap();
            want.extend(after.map(|t| d.decode(t).unwrap()));
        }
        for (k, (got, want)) in got.iter().zip(&want).enumerate() {
            let (worst, most) = apart(got, want);
            assert!(worst <= 1e-4 * most.max(1.0), "logits {k}: {worst} apart");
        }
    }

    /// The caches of full attention grow as a sequence does, past their first granule, with its rows where they were,
    /// and give the memory back to the cache of experts as a shorter one starts, which reads the experts it takes again
    /// from the checkpoint: the logits are the reference's all the while, as close as [`PROMPT`] says. The cache of
    /// experts holds all the experts at first, and leaves free less than the growth takes, so that the growth takes
    /// some of its slots: the experts are wide, so that the sequence that the memory holds without them is long enough
    /// to grow past twice its first rows. Then the memory holds half of them at first: the GPU streams the others and
    /// copies those that the cache takes back from the nodes, and the caches of full attention are rings, past which
    /// the nodes hold the positions. It runs where a GPU is.
    #[test]
    fn the_caches_grow_with_the_sequence_and_give_back_what_a_shorter_one_does_not_need() {
        let Ok(cuda) = kernite_cuda::Cuda::new() else {
            eprintln!("no GPU: the engine is not run");
            return;
        };
        let s = Synthetic::wide(5);
        let dir = Scratch::new("growth");
        s.write(&dir.0).unwrap();
        let prompt: Vec<u32> = (0..1100).map(|i| (i * 7 % 50) as u32).collect();
        let mut reference = Run::new(Model { hp: s.hp.clone(), w: &s.weights }, 4096);
        let mut want = vec![reference.feed(&prompt, &mut |_, _| {}).unwrap().0, reference.decode(9).unwrap()];
        want.push(reference.feed(&[21, 3], &mut |_, _| {}).unwrap().0);
        // What the engine leaves free with no experts, and with all of them.
        let options = |slots, reserve| Options {
            ctx: 4096,
            nodes: Some(1),
            reserve: Some(reserve),
            slots,
            batch: Some(512),
            long: None,
            outputs: None,
            qkv: None,
            head: None,
            ring: None,
            draft: 0,
        };
        let free = || cuda.memory().unwrap().0;
        let left = Engine::load(&dir.0, &options(Some(0), 0)).map(|_engine| free()).unwrap();
        let all = Engine::load(&dir.0, &options(None, 0)).map(|engine| (left - free(), engine.slots())).unwrap();
        assert_eq!(all.1, s.hp.n_phys * s.hp.n_expert);
        for (reserve, holds_all) in [(left - all.0 - (8 << 20), true), (left - all.0 / 2, false)] {
            let mut engine = Engine::load(&dir.0, &options(None, reserve)).unwrap();
            let at_load = engine.slots();
            let mut got = vec![engine.feed(&prompt, &mut |_, _| {}).unwrap().0];
            let grown = engine.slots();
            got.push(engine.decode(9).unwrap());
            got.push(engine.feed(&[21, 3], &mut |_, _| {}).unwrap().0);
            let (shorter, _) = (engine.slots(), drop(engine));
            let says = format!("expert slots: {at_load} at load, {grown} as the caches grew, {shorter} after");
            assert!((at_load == all.1) == holds_all && grown < at_load && shorter > grown, "{says}");
            for (k, (got, want)) in got.iter().zip(&want).enumerate() {
                let (worst, most) = apart(got, want);
                assert!(worst <= PROMPT * most.max(1.0), "logits {k}: {worst} apart; {says}");
            }
        }
    }

    /// A sequence longer than the rings of full attention, whose positions before a token's window the nodes hold:
    /// the logits are those of the engine whose caches hold all the positions, which the reference's are in tests
    /// above, of tokens decoded past the window and of a prompt gone back to, whose window the rings have moved past,
    /// which the nodes give back. Of prompts whose batches' queries take positions before their windows, of the blocks
    /// of both nodes, and of tokens after them, they are as close as [`PROMPT`] says of the reference's: the softmax of
    /// those positions and that of the window, merged, round to F16 apart from the softmax of all, and both engines'
    /// logits are as far from the reference's, 8e-3 of a prompt of 1800 positions with the experts' inputs in f16.
    /// Without the nodes' they are 2e-2 apart of that one, whose last token takes 8 of theirs. It runs where a GPU is.
    #[test]
    fn the_nodes_hold_the_positions_past_the_rings_and_the_logits_stay_those_of_caches_of_all() {
        if kernite_cuda::Cuda::new().is_err() {
            eprintln!("no GPU: the engine is not run");
            return;
        }
        let s = Synthetic::pinned(7);
        let dir = Scratch::new("ring");
        s.write(&dir.0).unwrap();
        let prompt: Vec<u32> = (0..1700).map(|i| (i * 7 % 50) as u32).collect();
        let tail: Vec<u32> = (0..1500).map(|i| (i * 11 % 50) as u32).collect();
        // Rings of 2048 rows, whose windows are 1792 positions, past a batch's 256 after them.
        let options = |ring| Options { ctx: 4096, nodes: Some(2), batch: Some(128), ring, ..Options::default() };
        let (mut all, mut ring) = (Engine::load(&dir.0, &options(None)), Engine::load(&dir.0, &options(Some(2048))));
        let (all, ring) = (all.as_mut().unwrap(), ring.as_mut().unwrap());
        let within = |part: f32| {
            move |k: usize, got: &[f32], want: &[f32]| {
                let (worst, most) = apart(got, want);
                assert!(worst <= part * most.max(1.0), "logits {k}: {worst} apart");
            }
        };
        let (close, near) = (within(1e-3), within(PROMPT));
        let feed = |d: &mut Engine, prompt: &[u32]| d.feed(prompt, &mut |_, _| {}).unwrap().0;
        close(0, &feed(ring, &prompt), &feed(all, &prompt));
        for (k, &t) in tail.iter().enumerate() {
            close(1 + k, &ring.decode(t).unwrap(), &all.decode(t).unwrap());
        }
        // The window of position 1700 is from 0; the rings hold 1152 on.
        let again: Vec<u32> = prompt.iter().copied().chain([9]).collect();
        close(1501, &feed(ring, &again), &feed(all, &again));
        for (k, t) in [5, 6, 7].into_iter().enumerate() {
            close(1502 + k, &ring.decode(t).unwrap(), &all.decode(t).unwrap());
        }
        let long: Vec<u32> = (0..1800).map(|i| (i * 13 % 47) as u32).collect();
        near(1505, &feed(ring, &long), &feed(all, &long));
        let long: Vec<u32> = (0..3300).map(|i| (i * 13 % 47) as u32).collect();
        near(1506, &feed(ring, &long), &feed(all, &long));
        let longer: Vec<u32> = long.iter().copied().chain((0..400).map(|i| (i * 3 % 50) as u32)).collect();
        near(1507, &feed(ring, &longer), &feed(all, &longer));
        for (k, t) in [1, 2, 3].into_iter().enumerate() {
            near(1508 + k, &ring.decode(t).unwrap(), &all.decode(t).unwrap());
        }
    }

    /// The experts of a batch that the GPU streams give the reference's logits, as close as [`PROMPT`] says: of a cache
    /// of none, with every expert that a batch picks streamed, of NVFP4 and of MXFP8, in rounds of 4, which the copies
    /// beside lay in a stage by the layer's format while the GPU works out the round before. The router of each layer
    /// chooses the same 8 experts for every token. It runs where a GPU is.
    #[test]
    fn the_experts_that_the_gpu_streams_give_the_references_logits() {
        if kernite_cuda::Cuda::new().is_err() {
            eprintln!("no GPU: the engine is not run");
            return;
        }
        let s = Synthetic::pinned(3);
        let dir = Scratch::new("stream");
        s.write(&dir.0).unwrap();
        let prompt: Vec<u32> = (0..300).map(|i| (i * 13 % 50) as u32).collect();
        let mut reference = Run::new(Model { hp: s.hp.clone(), w: &s.weights }, 512);
        let want =
            [reference.feed(&prompt, &mut |_, _| {}).unwrap().0, reference.feed(&[21, 3], &mut |_, _| {}).unwrap().0];
        let options = Options { ctx: 512, nodes: Some(2), slots: Some(0), batch: Some(128), ..Options::default() };
        let mut engine = Engine::load(&dir.0, &options).unwrap();
        let stream = engine.stream_all().expect("a cache of no slots streams");
        let got = [engine.feed(&prompt, &mut |_, _| {}).unwrap().0, engine.feed(&[21, 3], &mut |_, _| {}).unwrap().0];
        for (k, (got, want)) in got.iter().zip(&want).enumerate() {
            let (worst, most) = apart(got, want);
            assert!(worst <= PROMPT * most.max(1.0), "logits {k}: {worst} apart");
        }
        // 3 batches of the prompt, and one of 2 tokens, each of 8 experts of each layer the tokens visit.
        let streamed = stream.borrow().streamed;
        assert!(streamed >= 4 * 8 * s.hp.n_phys, "{streamed} experts streamed");
    }

    /// A prompt of more than [`LONG`](crate::engine::LONG) batches is taken in steps of the most tokens of a long one,
    /// with memory that the cache of experts gives back, and the sliding windows' rings made again for them, of more
    /// rows, and back, with the window's positions where they go: the logits are the reference's, as close as
    /// [`PROMPT`] says, of the prompt, of a token decoded after it, of a few tokens more in steps of a batch, and of a
    /// long run of them after those, in steps of fewer. It runs where a GPU is.
    #[test]
    fn a_long_prompt_in_steps_of_more_tokens_gives_the_references_logits() {
        if kernite_cuda::Cuda::new().is_err() {
            eprintln!("no GPU: the engine is not run");
            return;
        }
        let s = Synthetic::pinned(5);
        let dir = Scratch::new("long");
        s.write(&dir.0).unwrap();
        let tokens: Vec<u32> = (0..1000).map(|i| (i * 11 % 50) as u32).collect();
        let fed = |d: &mut dyn Decoder, n: usize| d.feed(&tokens[..n], &mut |_, _| {}).unwrap().0;
        let script = |d: &mut dyn Decoder| [fed(d, 600), d.decode(7).unwrap(), fed(d, 700), fed(d, 1000)];
        let want = script(&mut Run::new(Model { hp: s.hp.clone(), w: &s.weights }, 1024));
        let options = Options { ctx: 1024, nodes: Some(2), batch: Some(64), long: Some(512), ..Options::default() };
        let mut engine = Engine::load(&dir.0, &options).unwrap();
        let steps = [600, 100, 300].map(|len| engine.long(len).unwrap());
        assert_eq!(steps, [512, 64, 304], "the most tokens of a step");
        let got = script(&mut engine);
        for (k, (got, want)) in got.iter().zip(&want).enumerate() {
            let (worst, most) = apart(got, want);
            assert!(worst <= PROMPT * most.max(1.0), "logits {k}: {worst} apart");
        }
    }

    /// A prompt of more than 4 steps of more tokens than a batch's, of an engine that streams experts, lends its steps
    /// the GPU's vocabulary head, which the nodes hold all of: the logits of its last step, which the nodes work out,
    /// are the reference's, as close as [`PROMPT`] says, and so are those of the tokens decoded after it, of the head
    /// that the GPU copied back beside that step, and those of a second prompt that lends it. It runs where a GPU is.
    #[test]
    fn a_prompt_that_lends_its_steps_the_vocabulary_head_gives_the_references_logits() {
        if kernite_cuda::Cuda::new().is_err() {
            eprintln!("no GPU: the engine is not run");
            return;
        }
        let s = Synthetic::pinned(5);
        let dir = Scratch::new("lend");
        s.write(&dir.0).unwrap();
        let tokens: Vec<u32> = (0..700).map(|i| (i * 7 % 50) as u32).collect();
        let fed = |d: &mut dyn Decoder, n: usize| d.feed(&tokens[..n], &mut |_, _| {}).unwrap().0;
        let script = |d: &mut dyn Decoder| [fed(d, 400), d.decode(7).unwrap(), fed(d, 700), d.decode(3).unwrap()];
        let want = script(&mut Run::new(Model { hp: s.hp.clone(), w: &s.weights }, 1024));
        let options = Options {
            ctx: 1024,
            nodes: Some(2),
            slots: Some(USED),
            batch: Some(32),
            long: Some(64),
            ..Options::default()
        };
        let mut engine = Engine::load(&dir.0, &options).unwrap();
        assert!(engine.lends(), "the nodes hold all of the head");
        assert_eq!([400, 300].map(|len| engine.long(len).unwrap()), [64, 64], "the most tokens of a step");
        let got = script(&mut engine);
        for (k, (got, want)) in got.iter().zip(&want).enumerate() {
            let (worst, most) = apart(got, want);
            assert!(worst <= PROMPT * most.max(1.0), "logits {k}: {worst} apart");
        }
    }

    /// A feed whose flag is set stops at the end of the step it is in, with [`Cancelled`], and the sequence keeps the
    /// tokens of its steps: of a long prompt, a step of more tokens than a batch, whose memory goes back to the cache
    /// of experts. The prompt fed again goes on from them, and its logits are the reference's, as close as [`PROMPT`]
    /// says, and those of a token decoded after it. It runs where a GPU is.
    #[test]
    fn a_cancelled_feed_keeps_the_tokens_of_its_steps_and_the_prompt_goes_on_from_them() {
        if kernite_cuda::Cuda::new().is_err() {
            eprintln!("no GPU: the engine is not run");
            return;
        }
        let s = Synthetic::pinned(5);
        let dir = Scratch::new("cancel");
        s.write(&dir.0).unwrap();
        let tokens: Vec<u32> = (0..600).map(|i| (i * 11 % 50) as u32).collect();
        let mut reference = Run::new(Model { hp: s.hp.clone(), w: &s.weights }, 1024);
        let want = [reference.feed(&tokens, &mut |_, _| {}).unwrap().0, reference.decode(7).unwrap()];
        let options = Options { ctx: 1024, nodes: Some(2), batch: Some(64), long: Some(512), ..Options::default() };
        let mut engine = Engine::load(&dir.0, &options).unwrap();
        let cancel = Arc::new(AtomicBool::new(false));
        engine.cancel_on(Some(cancel.clone()));
        let stopped = engine.feed(&tokens, &mut |_, _| cancel.store(true, Ordering::Relaxed));
        assert!(stopped.is_err_and(|e| e.is::<Cancelled>()), "the feed stops with `Cancelled`");
        assert_eq!(engine.tokens(), &tokens[..512], "the tokens of the first step");
        cancel.store(false, Ordering::Relaxed);
        let (logits, reused) = engine.feed(&tokens, &mut |_, _| {}).unwrap();
        assert_eq!(reused, 512, "the prompt goes on from the tokens of the first step");
        let got = [logits, engine.decode(7).unwrap()];
        for (k, (got, want)) in got.iter().zip(&want).enumerate() {
            let (worst, most) = apart(got, want);
            assert!(worst <= PROMPT * most.max(1.0), "logits {k}: {worst} apart");
        }
    }

    /// The taps that the steps write for a drafter are the reference's: the inputs of a visit of the prelude, of one of
    /// the loop's second pass, and the output normed, of the first tokens decoded as close as their logits, and of a
    /// batch after them, and a token after it, as close as [`PROMPT`] says. It runs where a GPU is.
    #[test]
    fn the_taps_of_the_steps_are_the_references() {
        if kernite_cuda::Cuda::new().is_err() {
            eprintln!("no GPU: the engine is not run");
            return;
        }
        let s = Synthetic::pinned(7);
        let dir = Scratch::new("taps");
        s.write(&dir.0).unwrap();
        let count = s.hp.schedule().len();
        let targets = [1, count / 2 + 1, count];
        let model = Model { hp: s.hp.clone(), w: &s.weights };
        let mut seq = ik_model::reference::Sequence::new(&s.hp);
        let tokens: Vec<u32> = (0..21).map(|i| (i * 13 % 50) as u32).collect();
        let want: Vec<Vec<Vec<f32>>> = tokens.iter().map(|&t| model.tapped(&mut seq, t, &targets).1).collect();
        let options = Options { ctx: 64, nodes: Some(2), ..Options::default() };
        let mut engine = Engine::load(&dir.0, &options).unwrap();
        engine.tap(&targets).unwrap();
        let n = s.hp.n_embd;
        for (from, to, close) in [(0, 1, 2e-3), (1, 2, 2e-3), (2, 3, 2e-3), (3, 20, PROMPT), (20, 21, PROMPT)] {
            engine.extend(&tokens[from..to], &mut |_| {}).unwrap();
            let (t, got) = (to - from, engine.taps(to - from).unwrap());
            for (k, tap) in got.chunks_exact(t * n).enumerate() {
                for (i, got) in tap.chunks_exact(n).enumerate() {
                    let (worst, most) = apart(got, &want[from + i][k]);
                    assert!(worst <= close * most.max(1.0), "tap {k} of token {}: {worst} apart", from + i);
                }
            }
        }
    }

    /// The experts that the routing chooses come into the cache, which holds others at first, in rounds as tokens are
    /// decoded, copied from the nodes beside the steps into the slots of those it does not choose: the logits are the
    /// reference's all the while. The router of each layer chooses the same experts for every token. It runs where a
    /// GPU is.
    #[test]
    fn the_experts_chosen_come_into_the_cache_and_the_logits_stay_the_references() {
        if kernite_cuda::Cuda::new().is_err() {
            eprintln!("no GPU: the engine is not run");
            return;
        }
        let s = Synthetic::pinned(3);
        let dir = Scratch::new("swaps");
        s.write(&dir.0).unwrap();
        let tokens: Vec<u32> = (0..80).map(|i| (i * 13 % 50) as u32).collect();
        let mut reference = Run::new(Model { hp: s.hp.clone(), w: &s.weights }, 128);
        let options = Options { ctx: 128, nodes: Some(2), slots: Some(USED), ..Options::default() };
        let mut engine = Engine::load(&dir.0, &options).unwrap();
        let chosen = |i: usize, e: usize| (e + 5 * i).is_multiple_of(16);
        assert!(engine.held().iter().all(|held| held.iter().filter(|&&h| h).count() == USED));
        for (k, &t) in tokens.iter().enumerate() {
            let (got, want) = match k {
                0 => (engine.feed(&[t], &mut |_, _| {}).unwrap().0, reference.feed(&[t], &mut |_, _| {}).unwrap().0),
                _ => (engine.decode(t).unwrap(), reference.decode(t).unwrap()),
            };
            let (worst, most) = apart(&got, &want);
            assert!(worst <= 1e-2 * most.max(1.0), "logits {k}: {worst} apart");
        }
        for (i, held) in engine.held().iter().enumerate() {
            let wanted: Vec<bool> = (0..held.len()).map(|e| chosen(i, e)).collect();
            assert_eq!(held, &wanted, "the experts of layer {i} that the cache holds");
        }
    }

    /// Where the GPU streams a batch's experts, the cache's swaps after a batch's step take the spare stage beside
    /// the next, which puts them in their slots at visits' starts as their copies end: the experts chosen come into
    /// the cache as a prompt of 5 steps is fed, and the logits of the prompt and of a token decoded after are the
    /// reference's, as close as [`PROMPT`] says. The router of each layer chooses the same experts for every token.
    /// It runs where a GPU is.
    #[test]
    fn swaps_beside_a_prompts_steps_give_the_references_logits() {
        if kernite_cuda::Cuda::new().is_err() {
            eprintln!("no GPU: the engine is not run");
            return;
        }
        let s = Synthetic::pinned(4);
        let dir = Scratch::new("swaps_beside");
        s.write(&dir.0).unwrap();
        let prompt: Vec<u32> = (0..320).map(|i| (i * 7 % 50) as u32).collect();
        let mut reference = Run::new(Model { hp: s.hp.clone(), w: &s.weights }, 512);
        let want =
            [reference.feed(&prompt, &mut |_, _| {}).unwrap().0, reference.feed(&[21, 3], &mut |_, _| {}).unwrap().0];
        let options = Options { ctx: 512, nodes: Some(2), slots: Some(USED), batch: Some(64), ..Options::default() };
        let mut engine = Engine::load(&dir.0, &options).unwrap();
        let got = [engine.feed(&prompt, &mut |_, _| {}).unwrap().0, engine.feed(&[21, 3], &mut |_, _| {}).unwrap().0];
        for (k, (got, want)) in got.iter().zip(&want).enumerate() {
            let (worst, most) = apart(got, want);
            assert!(worst <= PROMPT * most.max(1.0), "logits {k}: {worst} apart");
        }
        let chosen = |i: usize, e: usize| (e + 5 * i).is_multiple_of(16);
        for (i, held) in engine.held().iter().enumerate() {
            let wanted: Vec<bool> = (0..held.len()).map(|e| chosen(i, e)).collect();
            assert_eq!(held, &wanted, "the experts of layer {i} that the cache holds");
        }
    }

    /// The reference's decoder goes back as it starts again: its script's logits are those of the same tokens fed
    /// to a new sequence.
    #[test]
    fn the_references_saves_are_its_sequence_again() {
        let s = Synthetic::new(3);
        let model = || Model { hp: s.hp.clone(), w: &s.weights };
        let got = script(&mut Run::new(model(), 64));
        let fresh = |tokens: &[u32]| Run::new(model(), 64).extend(tokens, &mut |_| {}).unwrap();
        assert_eq!(got[5], fresh(&[3, 17, 42, 3, 9, 49, 0, 21, 8, 8]));
        assert_eq!(got[7], fresh(&[3, 17, 42, 3, 9, 49, 0, 21, 8, 8, 7]));
        assert_eq!(got[8], fresh(&[3, 17, 42, 3, 9, 49, 0, 21, 8, 8, 6]));
        assert_eq!(got[9], fresh(&[21, 3]));
    }
}
