//! The CPU kernels, in kernite's x86: AVX2, FMA and F16C, as their listings say. Each is written as LLVM compiled the
//! `std::arch` code it replaces, instruction for instruction, and its listing is held to that code's. The attention
//! kernels do that code's float operations in its order, bit for bit, but without its call of memset, its checks of
//! bounds and its spills, each row.

/// The kernels.
#[kernite_macros::kernels]
pub mod kernels {
    /// An NVFP4 scale byte's magnitude, as `e4m3_abs` gives it (the sign ignored): normal ones the f32 of exponent
    /// e - 7 over their 3 mantissa bits, subnormal ones m 2^-9.
    pub const E4M3_ABS: [f32; 128] = [
        f32::from_bits(0x00000000), f32::from_bits(0x3b000000), f32::from_bits(0x3b800000), f32::from_bits(0x3bc00000),
        f32::from_bits(0x3c000000), f32::from_bits(0x3c200000), f32::from_bits(0x3c400000), f32::from_bits(0x3c600000),
        f32::from_bits(0x3c800000), f32::from_bits(0x3c900000), f32::from_bits(0x3ca00000), f32::from_bits(0x3cb00000),
        f32::from_bits(0x3cc00000), f32::from_bits(0x3cd00000), f32::from_bits(0x3ce00000), f32::from_bits(0x3cf00000),
        f32::from_bits(0x3d000000), f32::from_bits(0x3d100000), f32::from_bits(0x3d200000), f32::from_bits(0x3d300000),
        f32::from_bits(0x3d400000), f32::from_bits(0x3d500000), f32::from_bits(0x3d600000), f32::from_bits(0x3d700000),
        f32::from_bits(0x3d800000), f32::from_bits(0x3d900000), f32::from_bits(0x3da00000), f32::from_bits(0x3db00000),
        f32::from_bits(0x3dc00000), f32::from_bits(0x3dd00000), f32::from_bits(0x3de00000), f32::from_bits(0x3df00000),
        f32::from_bits(0x3e000000), f32::from_bits(0x3e100000), f32::from_bits(0x3e200000), f32::from_bits(0x3e300000),
        f32::from_bits(0x3e400000), f32::from_bits(0x3e500000), f32::from_bits(0x3e600000), f32::from_bits(0x3e700000),
        f32::from_bits(0x3e800000), f32::from_bits(0x3e900000), f32::from_bits(0x3ea00000), f32::from_bits(0x3eb00000),
        f32::from_bits(0x3ec00000), f32::from_bits(0x3ed00000), f32::from_bits(0x3ee00000), f32::from_bits(0x3ef00000),
        f32::from_bits(0x3f000000), f32::from_bits(0x3f100000), f32::from_bits(0x3f200000), f32::from_bits(0x3f300000),
        f32::from_bits(0x3f400000), f32::from_bits(0x3f500000), f32::from_bits(0x3f600000), f32::from_bits(0x3f700000),
        f32::from_bits(0x3f800000), f32::from_bits(0x3f900000), f32::from_bits(0x3fa00000), f32::from_bits(0x3fb00000),
        f32::from_bits(0x3fc00000), f32::from_bits(0x3fd00000), f32::from_bits(0x3fe00000), f32::from_bits(0x3ff00000),
        f32::from_bits(0x40000000), f32::from_bits(0x40100000), f32::from_bits(0x40200000), f32::from_bits(0x40300000),
        f32::from_bits(0x40400000), f32::from_bits(0x40500000), f32::from_bits(0x40600000), f32::from_bits(0x40700000),
        f32::from_bits(0x40800000), f32::from_bits(0x40900000), f32::from_bits(0x40a00000), f32::from_bits(0x40b00000),
        f32::from_bits(0x40c00000), f32::from_bits(0x40d00000), f32::from_bits(0x40e00000), f32::from_bits(0x40f00000),
        f32::from_bits(0x41000000), f32::from_bits(0x41100000), f32::from_bits(0x41200000), f32::from_bits(0x41300000),
        f32::from_bits(0x41400000), f32::from_bits(0x41500000), f32::from_bits(0x41600000), f32::from_bits(0x41700000),
        f32::from_bits(0x41800000), f32::from_bits(0x41900000), f32::from_bits(0x41a00000), f32::from_bits(0x41b00000),
        f32::from_bits(0x41c00000), f32::from_bits(0x41d00000), f32::from_bits(0x41e00000), f32::from_bits(0x41f00000),
        f32::from_bits(0x42000000), f32::from_bits(0x42100000), f32::from_bits(0x42200000), f32::from_bits(0x42300000),
        f32::from_bits(0x42400000), f32::from_bits(0x42500000), f32::from_bits(0x42600000), f32::from_bits(0x42700000),
        f32::from_bits(0x42800000), f32::from_bits(0x42900000), f32::from_bits(0x42a00000), f32::from_bits(0x42b00000),
        f32::from_bits(0x42c00000), f32::from_bits(0x42d00000), f32::from_bits(0x42e00000), f32::from_bits(0x42f00000),
        f32::from_bits(0x43000000), f32::from_bits(0x43100000), f32::from_bits(0x43200000), f32::from_bits(0x43300000),
        f32::from_bits(0x43400000), f32::from_bits(0x43500000), f32::from_bits(0x43600000), f32::from_bits(0x43700000),
        f32::from_bits(0x43800000), f32::from_bits(0x43900000), f32::from_bits(0x43a00000), f32::from_bits(0x43b00000),
        f32::from_bits(0x43c00000), f32::from_bits(0x43d00000), f32::from_bits(0x43e00000), f32::from_bits(0x43f00000),
    ];

    /// For `vpshufb`, in both lanes: the high byte of the bf16 of each E2M1 code (sign c & 8, magnitude c & 7), which
    /// is its value exactly: 0, 0.5, 1, 1.5, 2, 3, 4, 6.
    pub const E2M1_HI: [u8; 32] = [
        0x00, 0x3f, 0x3f, 0x3f, 0x40, 0x40, 0x40, 0x40, 0x80, 0xbf, 0xbf, 0xbf, 0xc0, 0xc0, 0xc0, 0xc0, 0x00, 0x3f, 0x3f,
        0x3f, 0x40, 0x40, 0x40, 0x40, 0x80, 0xbf, 0xbf, 0xbf, 0xc0, 0xc0, 0xc0, 0xc0,
    ];

    /// The low bytes of the same bf16s: those of codes 0-7 are those of 8-15, so 8 bytes, which `vpbroadcastq` puts in
    /// both halves of both lanes.
    pub const E2M1_LO: u64 = 0xc080_4000_c080_0000;

    /// The sum of the 8 floats of `sum`, into its float; `high` is scratch.
    fn hsum(sum: ymm, high: ymm) {
        vextractf128(high.xmm, sum, 1);
        vaddps(sum.xmm, sum.xmm, high.xmm);
        vshufpd(high.xmm, sum.xmm, sum.xmm, 1);
        vaddps(sum.xmm, sum.xmm, high.xmm);
        vmovshdup(high.xmm, sum.xmm);
        vaddss(sum.xmm, sum.xmm, high.xmm);
    }

    /// A BF16 row at `w` . the `n` floats at `x`, summed in f32 by 32 values: each BF16 widened to the f32 of the same
    /// bits, four sums. `n` is a multiple of 32.
    pub unsafe extern "sysv64" fn dot_bf16(w: *const u16, n: usize, x: *const f32) -> f32 {
        let (i, b, sum, high): (gpr, ymm, ymm, ymm);
        let acc: [ymm; 4];
        add(n, 31);
        shr(n, 5);
        je(empty);
        note("the bytes of w");
        shl(n, 6);
        zero(acc[3]);
        zero(i);
        zero(acc[2]);
        zero(acc[1]);
        zero(acc[0]);
        label(step);
        for j in 0..4 {
            vpmovzxwd(b, [w + i + 16 * j]);
            vpslld(b, b, 16);
            vfmadd231ps(acc[j], b, [x + i * 2 + 32 * j]);
        }
        add(i, 64);
        cmp(n, i);
        jne(step);
        vaddps(acc[1], acc[0], acc[1]);
        vaddps(acc[3], acc[2], acc[3]);
        vaddps(sum, acc[1], acc[3]);
        jmp(done);
        label(empty);
        zero(sum);
        label(done);
        hsum(sum, high);
        ret(sum.xmm);
    }

    /// An NVFP4 row . x: `n` bytes of E2M1 codes at `q`, two a byte, the low nibble first; E4M3 scales at `s`, one per
    /// 16 values; `x` in the order of `x_pos`. 64 values a step, each block of 16 summed before its scale, the 4 blocks
    /// of a step in sums of their own. The codes go to the bf16 of their values by two table lookups and to f32 by
    /// putting the bf16 in the high half of a lane; the step's dwords are first permuted, [0 2 4 6 | 1 3 5 7], so that
    /// each vector of 8 holds the even or the odd elements of one block. `n` is a multiple of 32.
    pub unsafe extern "sysv64" fn dot_nvfp4(q: *const u8, n: usize, s: *const u8, x: *const f32) -> f32 {
        let (i, tab, sc): (gpr, gpr, gpr);
        let (z, m4, lo, hi, sum, high): (ymm, ymm, ymm, ymm, ymm, ymm);
        let acc: [ymm; 4];
        shr(n, 5);
        je(empty);
        shl(n, 5);
        note("each step's scales at s - 3 to s");
        add(s, 3);
        vpxor(z.xmm, z.xmm, z.xmm);
        zero(i);
        vpbroadcastb(m4, [15u8]);
        vpbroadcastq(lo, [E2M1_LO]);
        vmovdqa(hi, [E2M1_HI]);
        lea(tab, [E4M3_ABS]);
        zero(acc[3]);
        zero(acc[2]);
        zero(acc[1]);
        zero(acc[0]);
        label(step);
        note("the high and low bytes of the bf16s of the even elements, and of the odd ones");
        let (r, od, el, eh, ol, oh): (ymm, ymm, ymm, ymm, ymm, ymm);
        vpshufd(r, [q + i], 0xd8);
        vpermq(r, r, 0xd8);
        vpsrlw(od, r, 4);
        vpand(r, r, m4);
        vpshufb(el, lo, r);
        vpshufb(eh, hi, r);
        vpand(od, od, m4);
        vpshufb(ol, lo, od);
        vpshufb(oh, hi, od);
        note("the bf16s: e01 holds blocks 0 and 1 of the even elements, e23 blocks 2 and 3");
        let (e01, e23, o01, o23): (ymm, ymm, ymm, ymm);
        vpunpcklbw(e01, el, eh);
        vpunpckhbw(e23, el, eh);
        vpunpcklbw(o01, ol, oh);
        vpunpckhbw(o23, ol, oh);
        note("each block's values as f32, even and odd, times x, times its scale");
        let (w00, w01, w10, w11, w20, w21, w30, w31): (ymm, ymm, ymm, ymm, ymm, ymm, ymm, ymm);
        let (p0, p1, p2, p3, s0, s1, s2, s3): (ymm, ymm, ymm, ymm, ymm, ymm, ymm, ymm);
        vpunpcklwd(w00, z, e01);
        vpunpcklwd(w01, z, o01);
        vpunpckhwd(w10, z, e01);
        vpunpckhwd(w11, z, o01);
        vpunpcklwd(w20, z, e23);
        vmulps(p0, w00, [x + i * 8]);
        vpunpcklwd(w21, z, o23);
        vfmadd231ps(p0, w01, [x + i * 8 + 32]);
        movzx(sc.r32, byte[s - 3]);
        and(sc.r32, 0x7f);
        vbroadcastss(s0, [tab + sc * 4]);
        vfmadd231ps(acc[0], p0, s0);
        vmulps(p1, w10, [x + i * 8 + 64]);
        vfmadd231ps(p1, w11, [x + i * 8 + 96]);
        movzx(sc.r32, byte[s - 2]);
        and(sc.r32, 0x7f);
        vbroadcastss(s1, [tab + sc * 4]);
        vmulps(p2, w20, [x + i * 8 + 128]);
        vfmadd231ps(p2, w21, [x + i * 8 + 160]);
        movzx(sc.r32, byte[s - 1]);
        and(sc.r32, 0x7f);
        vbroadcastss(s2, [tab + sc * 4]);
        vfmadd231ps(acc[1], p1, s1);
        vfmadd231ps(acc[2], p2, s2);
        vpunpckhwd(w31, z, o23);
        vpunpckhwd(w30, z, e23);
        vmulps(p3, w30, [x + i * 8 + 192]);
        vfmadd231ps(p3, w31, [x + i * 8 + 224]);
        movzx(sc.r32, byte[s]);
        and(sc.r32, 0x7f);
        vbroadcastss(s3, [tab + sc * 4]);
        vfmadd231ps(acc[3], p3, s3);
        add(i, 32);
        add(s, 4);
        cmp(n, i);
        jne(step);
        let s23: ymm;
        vaddps(sum, acc[0], acc[1]);
        vaddps(s23, acc[2], acc[3]);
        vaddps(sum, sum, s23);
        jmp(done);
        label(empty);
        zero(sum);
        label(done);
        hsum(sum, high);
        ret(sum.xmm);
    }

    /// An MXFP8 row . x: E4M3 values at `q`, `n` UE8M0 scales at `s`, one per 32 values; two blocks a step, each in
    /// its own sum. A value is an E4M3 byte in the high byte of an f16, shifted right by one with its sign, which is
    /// the value times 2^-8, exactly; its scale is the f32 of exponent s + 8, which gives the 2^8 back. `n` is even.
    pub unsafe extern "sysv64" fn dot_mxfp8(q: *const u8, s: *const u8, n: usize, x: *const f32) -> f32 {
        let (i, b, sc): (gpr, gpr, gpr);
        let (z, mask, sum, high): (ymm, ymm, ymm, ymm);
        let acc: [ymm; 2];
        shr(n, 1);
        je(empty);
        add(n, n);
        vpxor(z.xmm, z.xmm, z.xmm);
        note("the bytes of q past the first block of the step");
        mov(i.r32, 32);
        zero(b);
        vpbroadcastw(mask, [0xbf80u16]);
        zero(acc[1]);
        zero(acc[0]);
        label(step);
        let (raw0, lo0, hi0, w00, w01, w02, w03, p0, c0): (ymm, ymm, ymm, ymm, ymm, ymm, ymm, ymm, ymm);
        let (raw1, lo1, hi1, w10, w11, w12, w13, p1, c1): (ymm, ymm, ymm, ymm, ymm, ymm, ymm, ymm, ymm);
        vmovdqu(raw0, [q + i - 32]);
        vpunpcklbw(lo0, z, raw0);
        vpsraw(lo0, lo0, 1);
        vpand(lo0, lo0, mask);
        vpunpckhbw(hi0, z, raw0);
        vpsraw(hi0, hi0, 1);
        vpand(hi0, hi0, mask);
        vcvtph2ps(w00, lo0.xmm);
        vcvtph2ps(w01, hi0.xmm);
        vextracti128(lo0.xmm, lo0, 1);
        vcvtph2ps(w02, lo0.xmm);
        vextracti128(hi0.xmm, hi0, 1);
        vcvtph2ps(w03, hi0.xmm);
        vmulps(p0, w00, [x + i * 4 - 128]);
        vfmadd231ps(p0, w01, [x + i * 4 - 96]);
        vfmadd231ps(p0, w02, [x + i * 4 - 64]);
        vfmadd231ps(p0, w03, [x + i * 4 - 32]);
        vmovdqu(raw1, [q + i]);
        movzx(sc.r32, byte[s + b]);
        shl(sc.r32, 23);
        add(sc.r32, 0x4000000);
        vpunpcklbw(lo1, z, raw1);
        vpsraw(lo1, lo1, 1);
        vpand(lo1, lo1, mask);
        vpunpckhbw(hi1, z, raw1);
        vpsraw(hi1, hi1, 1);
        vpand(hi1, hi1, mask);
        vcvtph2ps(w10, lo1.xmm);
        vcvtph2ps(w11, hi1.xmm);
        vmulps(p1, w10, [x + i * 4]);
        vfmadd231ps(p1, w11, [x + i * 4 + 32]);
        vmovd(c0.xmm, sc.r32);
        vpbroadcastd(c0, c0.xmm);
        vextracti128(lo1.xmm, lo1, 1);
        vcvtph2ps(w12, lo1.xmm);
        vextracti128(hi1.xmm, hi1, 1);
        vcvtph2ps(w13, hi1.xmm);
        vfmadd231ps(p1, w12, [x + i * 4 + 64]);
        vfmadd231ps(acc[0], p0, c0);
        vfmadd231ps(p1, w13, [x + i * 4 + 96]);
        movzx(sc.r32, byte[s + b + 1]);
        shl(sc.r32, 23);
        add(sc.r32, 0x4000000);
        vmovd(c1.xmm, sc.r32);
        vpbroadcastd(c1, c1.xmm);
        vfmadd231ps(acc[1], p1, c1);
        add(b, 2);
        add(i, 64);
        cmp(n, b);
        jne(step);
        vaddps(sum, acc[0], acc[1]);
        jmp(done);
        label(empty);
        zero(sum);
        label(done);
        hsum(sum, high);
        ret(sum.xmm);
    }

    /// dst = src for the `n` bytes at each, `n` a multiple of 128, by non-temporal stores, 128 bytes a step: 4 loads,
    /// then 4 streaming stores. `dst` is at a multiple of 32.
    pub unsafe extern "sysv64" fn copy_nt(dst: *mut u8, n: usize, src: *const u8) {
        let i: gpr;
        let (a, b, c, d): (ymm, ymm, ymm, ymm);
        test(n, n);
        je(done);
        zero(i);
        label(step);
        vmovups(a, [src + i]);
        vmovups(b, [src + i + 32]);
        vmovups(c, [src + i + 64]);
        vmovups(d, [src + i + 96]);
        vmovntdq([dst + i], a);
        vmovntdq([dst + i + 32], b);
        vmovntdq([dst + i + 64], c);
        vmovntdq([dst + i + 96], d);
        add(i, 128);
        cmp(n, i);
        jne(step);
        label(done);
        ret();
    }

    /// Orders the stores of `copy_nt` before the stores after it.
    pub extern "sysv64" fn store_fence() {
        sfence();
        ret();
    }

    /// For `vpshufb`, in both lanes: the high byte of the f16 of each E2M1 code times 2^-14, which is exact. The code
    /// s e1 e0 m goes to s 0 0 0 e1 e0 m 0: the exponent e1 e0 over f16's bias of 15 against E2M1's 1, and with
    /// e1 e0 = 0 the subnormals of both, m/2 against m/2 2^-14.
    pub const E2M1_F16: [u8; 32] = [
        0x00, 0x02, 0x04, 0x06, 0x08, 0x0a, 0x0c, 0x0e, 0x80, 0x82, 0x84, 0x86, 0x88, 0x8a, 0x8c, 0x8e, 0x00, 0x02,
        0x04, 0x06, 0x08, 0x0a, 0x0c, 0x0e, 0x80, 0x82, 0x84, 0x86, 0x88, 0x8a, 0x8c, 0x8e,
    ];

    /// An NVFP4 scale byte's magnitude, the sign ignored, times the 2^14 that `E2M1_F16` takes off the values: normal
    /// ones the f32 of exponent e - 7 + 14 over their 3 mantissa bits, subnormal ones m 2^-9 2^14.
    pub const E4M3_X2_14: [f32; 128] = [
        f32::from_bits(0x00000000), f32::from_bits(0x42000000), f32::from_bits(0x42800000), f32::from_bits(0x42c00000),
        f32::from_bits(0x43000000), f32::from_bits(0x43200000), f32::from_bits(0x43400000), f32::from_bits(0x43600000),
        f32::from_bits(0x43800000), f32::from_bits(0x43900000), f32::from_bits(0x43a00000), f32::from_bits(0x43b00000),
        f32::from_bits(0x43c00000), f32::from_bits(0x43d00000), f32::from_bits(0x43e00000), f32::from_bits(0x43f00000),
        f32::from_bits(0x44000000), f32::from_bits(0x44100000), f32::from_bits(0x44200000), f32::from_bits(0x44300000),
        f32::from_bits(0x44400000), f32::from_bits(0x44500000), f32::from_bits(0x44600000), f32::from_bits(0x44700000),
        f32::from_bits(0x44800000), f32::from_bits(0x44900000), f32::from_bits(0x44a00000), f32::from_bits(0x44b00000),
        f32::from_bits(0x44c00000), f32::from_bits(0x44d00000), f32::from_bits(0x44e00000), f32::from_bits(0x44f00000),
        f32::from_bits(0x45000000), f32::from_bits(0x45100000), f32::from_bits(0x45200000), f32::from_bits(0x45300000),
        f32::from_bits(0x45400000), f32::from_bits(0x45500000), f32::from_bits(0x45600000), f32::from_bits(0x45700000),
        f32::from_bits(0x45800000), f32::from_bits(0x45900000), f32::from_bits(0x45a00000), f32::from_bits(0x45b00000),
        f32::from_bits(0x45c00000), f32::from_bits(0x45d00000), f32::from_bits(0x45e00000), f32::from_bits(0x45f00000),
        f32::from_bits(0x46000000), f32::from_bits(0x46100000), f32::from_bits(0x46200000), f32::from_bits(0x46300000),
        f32::from_bits(0x46400000), f32::from_bits(0x46500000), f32::from_bits(0x46600000), f32::from_bits(0x46700000),
        f32::from_bits(0x46800000), f32::from_bits(0x46900000), f32::from_bits(0x46a00000), f32::from_bits(0x46b00000),
        f32::from_bits(0x46c00000), f32::from_bits(0x46d00000), f32::from_bits(0x46e00000), f32::from_bits(0x46f00000),
        f32::from_bits(0x47000000), f32::from_bits(0x47100000), f32::from_bits(0x47200000), f32::from_bits(0x47300000),
        f32::from_bits(0x47400000), f32::from_bits(0x47500000), f32::from_bits(0x47600000), f32::from_bits(0x47700000),
        f32::from_bits(0x47800000), f32::from_bits(0x47900000), f32::from_bits(0x47a00000), f32::from_bits(0x47b00000),
        f32::from_bits(0x47c00000), f32::from_bits(0x47d00000), f32::from_bits(0x47e00000), f32::from_bits(0x47f00000),
        f32::from_bits(0x48000000), f32::from_bits(0x48100000), f32::from_bits(0x48200000), f32::from_bits(0x48300000),
        f32::from_bits(0x48400000), f32::from_bits(0x48500000), f32::from_bits(0x48600000), f32::from_bits(0x48700000),
        f32::from_bits(0x48800000), f32::from_bits(0x48900000), f32::from_bits(0x48a00000), f32::from_bits(0x48b00000),
        f32::from_bits(0x48c00000), f32::from_bits(0x48d00000), f32::from_bits(0x48e00000), f32::from_bits(0x48f00000),
        f32::from_bits(0x49000000), f32::from_bits(0x49100000), f32::from_bits(0x49200000), f32::from_bits(0x49300000),
        f32::from_bits(0x49400000), f32::from_bits(0x49500000), f32::from_bits(0x49600000), f32::from_bits(0x49700000),
        f32::from_bits(0x49800000), f32::from_bits(0x49900000), f32::from_bits(0x49a00000), f32::from_bits(0x49b00000),
        f32::from_bits(0x49c00000), f32::from_bits(0x49d00000), f32::from_bits(0x49e00000), f32::from_bits(0x49f00000),
        f32::from_bits(0x4a000000), f32::from_bits(0x4a100000), f32::from_bits(0x4a200000), f32::from_bits(0x4a300000),
        f32::from_bits(0x4a400000), f32::from_bits(0x4a500000), f32::from_bits(0x4a600000), f32::from_bits(0x4a700000),
        f32::from_bits(0x4a800000), f32::from_bits(0x4a900000), f32::from_bits(0x4aa00000), f32::from_bits(0x4ab00000),
        f32::from_bits(0x4ac00000), f32::from_bits(0x4ad00000), f32::from_bits(0x4ae00000), f32::from_bits(0x4af00000),
    ];

    /// An NVFP4 row as f32 at `w`, in the order of its elements: `n` bytes of E2M1 codes at `q`, two a byte, the low
    /// nibble first, each value times its block's E4M3 scale at `s`, one per 16 values, which is exact (2 significant
    /// bits times 4). 64 values a step, from 32 bytes: the high bytes of the f16s of the even elements and of the odd
    /// ones by two table lookups, put in order by unpacking. `n` is a multiple of 32, and `w` is at a multiple of 32.
    pub unsafe extern "sysv64" fn row_nvfp4(q: *const u8, n: usize, s: *const u8, w: *mut f32) {
        let (i, tab, sc): (gpr, gpr, gpr);
        let (m4, lut, z): (ymm, ymm, ymm);
        shr(n, 5);
        je(done);
        note("each step's stores at w - 224 to w");
        add(w, 224);
        note("the scales of the row");
        shl(n, 2);
        zero(i);
        vpbroadcastb(m4, [15u8]);
        vmovdqa(lut, [E2M1_F16]);
        vpxor(z.xmm, z.xmm, z.xmm);
        lea(tab, [E4M3_X2_14]);
        label(step);
        note("the high bytes of the f16s of the even elements, ev, and of the odd ones, od");
        let (r, low, ev, od): (ymm, ymm, ymm, ymm);
        vmovdqu(r, [q + i * 8]);
        vpand(low, r, m4);
        vpshufb(ev, lut, low);
        vpsrlw(r, r, 4);
        vpand(r, r, m4);
        vpshufb(od, lut, r);
        note("elements [0..16 | 32..48] in a, [16..32 | 48..64] in b; the f16s of [0..8 | 32..40] in h0, and so on");
        let (a, b, h0, h1, h2, h3): (ymm, ymm, ymm, ymm, ymm, ymm);
        let (v0, v1, v2, v3, v4, v5, v6, v7): (ymm, ymm, ymm, ymm, ymm, ymm, ymm, ymm);
        let (f0, f1, f2, f3, p0, p1, p2, p3): (ymm, ymm, ymm, ymm, ymm, ymm, ymm, ymm);
        let (p4, p5, p6, p7): (ymm, ymm, ymm, ymm);
        vpunpcklbw(a, ev, od);
        vpunpckhbw(h1, z, a);
        vcvtph2ps(v1, h1.xmm);
        vpunpcklbw(h0, z, a);
        vcvtph2ps(v0, h0.xmm);
        movzx(sc.r32, byte[s + i]);
        and(sc.r32, 0x7f);
        vbroadcastss(f0, [tab + sc * 4]);
        vmulps(p0, f0, v0);
        vmovaps([w - 224], p0);
        vmulps(p1, f0, v1);
        vmovaps([w - 192], p1);
        vpunpckhbw(b, ev, od);
        vpunpcklbw(h2, z, b);
        vcvtph2ps(v2, h2.xmm);
        vpunpckhbw(h3, z, b);
        vcvtph2ps(v3, h3.xmm);
        movzx(sc.r32, byte[s + i + 1]);
        and(sc.r32, 0x7f);
        vbroadcastss(f1, [tab + sc * 4]);
        vmulps(p2, f1, v2);
        vmovaps([w - 160], p2);
        vmulps(p3, f1, v3);
        vmovaps([w - 128], p3);
        vextracti128(h0.xmm, h0, 1);
        vcvtph2ps(v4, h0.xmm);
        vextracti128(h1.xmm, h1, 1);
        vcvtph2ps(v5, h1.xmm);
        movzx(sc.r32, byte[s + i + 2]);
        and(sc.r32, 0x7f);
        vbroadcastss(f2, [tab + sc * 4]);
        vmulps(p4, f2, v4);
        vmovaps([w - 96], p4);
        vmulps(p5, f2, v5);
        vmovaps([w - 64], p5);
        vextracti128(h2.xmm, h2, 1);
        vcvtph2ps(v6, h2.xmm);
        vextracti128(h3.xmm, h3, 1);
        vcvtph2ps(v7, h3.xmm);
        movzx(sc.r32, byte[s + i + 3]);
        and(sc.r32, 0x7f);
        vbroadcastss(f3, [tab + sc * 4]);
        vmulps(p6, f3, v6);
        vmovaps([w - 32], p6);
        vmulps(p7, f3, v7);
        vmovaps([w], p7);
        add(i, 4);
        add(w, 256);
        cmp(n, i);
        jne(step);
        label(done);
        ret();
    }

    /// An MXFP8 row as f32 at `w`: `n` blocks of 32 E4M3 values at `q`, each value times its block's UE8M0 scale at
    /// `s`, exactly, as `dot_mxfp8` takes them: an E4M3 byte in the high byte of an f16, shifted right by one with its
    /// sign, times the f32 of exponent s + 8. `w` is at a multiple of 32.
    pub unsafe extern "sysv64" fn row_mxfp8(q: *const u8, s: *const u8, n: usize, w: *mut f32) {
        let (i, b, sc): (gpr, gpr, gpr);
        let (z, mask): (ymm, ymm);
        test(n, n);
        je(done);
        zero(i);
        vpxor(z.xmm, z.xmm, z.xmm);
        vpbroadcastw(mask, [0xbf80u16]);
        zero(b);
        label(step);
        let (raw, lo, hi, w0, w1, w2, w3, f): (ymm, ymm, ymm, ymm, ymm, ymm, ymm, ymm);
        let (p0, p1, p2, p3): (ymm, ymm, ymm, ymm);
        vmovdqu(raw, [q + i]);
        vpunpcklbw(lo, z, raw);
        vpsraw(lo, lo, 1);
        vpand(lo, lo, mask);
        vpunpckhbw(hi, z, raw);
        vpsraw(hi, hi, 1);
        vpand(hi, hi, mask);
        vcvtph2ps(w0, lo.xmm);
        vcvtph2ps(w1, hi.xmm);
        vextracti128(lo.xmm, lo, 1);
        vcvtph2ps(w2, lo.xmm);
        vextracti128(hi.xmm, hi, 1);
        vcvtph2ps(w3, hi.xmm);
        movzx(sc.r32, byte[s + b]);
        shl(sc.r32, 23);
        add(sc.r32, 0x4000000);
        vmovd(f.xmm, sc.r32);
        vpbroadcastd(f, f.xmm);
        vmulps(p0, f, w0);
        vmovaps([w + i * 4], p0);
        vmulps(p1, f, w1);
        vmovaps([w + i * 4 + 32], p1);
        vmulps(p2, f, w2);
        vmovaps([w + i * 4 + 64], p2);
        vmulps(p3, f, w3);
        vmovaps([w + i * 4 + 96], p3);
        inc(b);
        add(i, 32);
        cmp(n, b);
        jne(step);
        label(done);
        ret();
    }

    /// a[j][i] += row j . token i over `n` vectors from byte `off` of each, for the rows j < R at `w`, 512 vectors
    /// apart, and the tokens i < T at the addresses at `x`, the R T sums in registers: a step loads each row's vector
    /// and each token's once, and makes the R T FMAs. Where R or T is 1, each vector of the other side is used by one
    /// FMA alone, which reads it from memory. `a` is a tile of [3][4] vectors, and it and the rows are at multiples of
    /// 32. A tile of fewer than 8 sums waits on the latency of its FMAs, which unrolling would not shorten.
    #[instances((1, 1), (1, 2), (1, 3), (1, 4), (2, 1), (2, 2), (2, 3), (2, 4), (3, 1), (3, 2), (3, 3), (3, 4))]
    pub unsafe extern "sysv64" fn tile<const R: usize, const T: usize>(
        w: *const f32,
        x: *const *const f32,
        off: usize,
        n: usize,
        a: *mut f32,
    ) {
        let s: [ymm; R * T];
        for j in 0..R {
            for i in 0..T {
                vmovaps(s[j * T + i], [a + 128 * j + 32 * i]);
            }
        }
        test(n, n);
        je(done);
        let xp: [gpr; T];
        for i in 0..T {
            mov(xp[i], [x + 8 * i]);
            add(xp[i], off);
        }
        add(w, off);
        let k: gpr;
        zero(k);
        label(step);
        if R == 1 {
            let wv: ymm;
            vmovaps(wv, [w + k]);
            for i in 0..T {
                vfmadd231ps(s[i], wv, [xp[i] + k]);
            }
        } else if T == 1 {
            let xv: ymm;
            vmovups(xv, [xp[0] + k]);
            for j in 0..R {
                vfmadd231ps(s[j], xv, [w + k + 0x4000 * j]);
            }
        } else {
            let wv: [ymm; R];
            for j in 0..R {
                vmovaps(wv[j], [w + k + 0x4000 * j]);
            }
            for i in 0..T {
                let xv: ymm;
                vmovups(xv, [xp[i] + k]);
                for j in 0..R {
                    vfmadd231ps(s[j * T + i], wv[j], xv);
                }
            }
        }
        add(k, 32);
        dec(n);
        jne(step);
        label(done);
        for j in 0..R {
            for i in 0..T {
                vmovaps([a + 128 * j + 32 * i], s[j * T + i]);
            }
        }
        ret();
    }

    /// The sum of the 8 floats at `v`, which is at a multiple of 32, as the dots sum theirs.
    pub unsafe extern "sysv64" fn sum8(v: *const f32) -> f32 {
        let (sum, high): (ymm, ymm);
        vmovaps(sum, [v]);
        hsum(sum, high);
        ret(sum.xmm);
    }

    /// e^x in each lane of `x`, into `x`, by Cephes' expf: x = n ln 2 + r, e^r by its polynomial, within 2 ulp for x
    /// up to 0, and x below -87.3 as -87.3 (1.2e-38); `n`, `r` and `y` are scratch.
    fn exp8(x: ymm, n: ymm, r: ymm, y: ymm) {
        vmaxps(x, x, [[-87.3f32; 8]]);
        vmulps(n, x, [[std::f32::consts::LOG2_E; 8]]);
        vroundps(n, n, 8);
        vmovaps(r, x);
        vfnmadd231ps(r, n, [[0.693_359_4f32; 8]]);
        vfnmadd231ps(r, n, [[-2.121_944_4e-4f32; 8]]);
        vmovaps(y, [[1.987_569_1e-4f32; 8]]);
        for c in [1.398_2e-3f32, 8.333_452e-3, 4.166_579_6e-2, 0.166_666_65, 0.5] {
            vfmadd213ps(y, r, [[c; 8]]);
        }
        vmulps(x, r, r);
        vfmadd213ps(y, x, r);
        vaddps(y, y, [[1.0f32; 8]]);
        vcvtps2dq(n, n);
        vpaddd(n, n, [[127i32; 8]]);
        vpslld(n, n, 23);
        vmulps(x, y, n);
    }

    /// Fetches the `n` K or V rows from `p` on, 2048 bytes each, into each level of the cache.
    pub unsafe extern "sysv64" fn fetch(p: *const u16, n: usize) {
        test(n, n);
        je(done);
        label(row);
        for c in 0..32 {
            prefetcht0([p + 64 * c]);
        }
        add(p, 2048);
        dec(n);
        jne(row);
        label(done);
        ret();
    }

    /// The scores of the `nb` rows of a block, 1 to 32, into `s`, 24 floats a row: row b is at distance `d` - b, its K
    /// row at `k` + 2048 b bytes and its V row at `v` + 2048 b. `a` holds a word each: the queries [24][128] times the
    /// scale, the relative weights by profile [16][24], the sinks [24], the bias profiles [16][extent] in bf16, the
    /// extent, and lo + 2. A row fetches its V row, and the K row 2 rows on where that is at lo or more. Its 24 dots go
    /// a KV head at a time: two sums of 8 dims for each of its 3 query heads, added, and the 24 vectors kept at `s` +
    /// 3072, a multiple of 32, then summed 8 heads to a vector. The bias is added where d is under the extent, and the
    /// sink taken off.
    pub unsafe extern "sysv64" fn scores(
        a: *const usize,
        k: *const u16,
        v: *const u16,
        nb: usize,
        d: usize,
        s: *mut f32,
    ) {
        let (sb, qs, kp, hp, g, sk): (gpr, gpr, gpr, gpr, gpr, gpr);
        let x: [ymm; 3];
        mov(sb, s);
        label(row);
        cmp(d, [a + 40]);
        jb(near);
        for c in 0..32 {
            prefetcht0([k + 4096 + 64 * c]);
        }
        label(near);
        for c in 0..32 {
            prefetcht0([v + 64 * c]);
        }
        mov(qs, [a]);
        mov(kp, k);
        lea(hp, [s + 3072]);
        mov(g, 8);
        label(head);
        note("query head j of the KV head: dims 16 i to 16 i + 7 into acc[2 j], 16 i + 8 on into acc[2 j + 1]");
        let acc: [ymm; 6];
        let kv: [ymm; 2];
        for j in 0..6 {
            zero(acc[j]);
        }
        for i in 0..8 {
            vcvtph2ps(kv[0], [kp + 32 * i]);
            vcvtph2ps(kv[1], [kp + 32 * i + 16]);
            for j in 0..3 {
                vfmadd231ps(acc[2 * j], kv[0], [qs + 512 * j + 64 * i]);
                vfmadd231ps(acc[2 * j + 1], kv[1], [qs + 512 * j + 64 * i + 32]);
            }
        }
        for j in 0..3 {
            vaddps(acc[2 * j], acc[2 * j], acc[2 * j + 1]);
            vmovaps([hp + 32 * j], acc[2 * j]);
        }
        add(kp, 256);
        add(qs, 1536);
        add(hp, 96);
        dec(g);
        jne(head);
        note("lane i of x[c]: the sum of the lanes of head 8 c + i's vector");
        for c in 0..3 {
            let (t0, t1, t2, t3): (ymm, ymm, ymm, ymm);
            vmovaps(t0, [s + 3072 + 256 * c]);
            vhaddps(t0, t0, [s + 3072 + 256 * c + 32]);
            vmovaps(t1, [s + 3072 + 256 * c + 64]);
            vhaddps(t1, t1, [s + 3072 + 256 * c + 96]);
            vmovaps(t2, [s + 3072 + 256 * c + 128]);
            vhaddps(t2, t2, [s + 3072 + 256 * c + 160]);
            vmovaps(t3, [s + 3072 + 256 * c + 192]);
            vhaddps(t3, t3, [s + 3072 + 256 * c + 224]);
            vhaddps(t0, t0, t1);
            vhaddps(t2, t2, t3);
            vperm2f128(t1, t0, t2, 0x20);
            vperm2f128(t3, t0, t2, 0x31);
            vaddps(x[c], t1, t3);
        }
        cmp(d, [a + 32]);
        jae(far);
        note("the bias: each profile's value at d times its weights, profile by profile");
        let (pd, step, rt): (gpr, gpr, gpr);
        let p: ymm;
        mov(pd, [a + 24]);
        lea(pd, [pd + d * 2]);
        mov(step, [a + 32]);
        add(step, step);
        mov(rt, [a + 8]);
        for rr in 0..16 {
            note("the f32 of the bf16: its bits in the high half of each lane");
            vpbroadcastw(p, [pd]);
            vpslld(p, p, 16);
            for c in 0..3 {
                vfmadd231ps(x[c], p, [rt + 96 * rr + 32 * c]);
            }
            if rr < 15 {
                add(pd, step);
            }
        }
        label(far);
        mov(sk, [a + 16]);
        for c in 0..3 {
            vsubps(x[c], x[c], [sk + 32 * c]);
            vmovups([sb + 32 * c], x[c]);
        }
        add(k, 2048);
        add(v, 2048);
        add(sb, 96);
        dec(d);
        dec(nb);
        jne(row);
        ret();
    }

    /// A block's softmax over its `nb` rows of scores at `s`, 1 or more, 24 floats a row, for the 24 heads whose maxes
    /// and sums are at `ml`, the 24 maxes then the 24 sums. Each head's max takes in the block's; its sum is times
    /// e^(max - the new max); `f`, 24 floats, gets that factor where the max grew, else 1; and each score s becomes
    /// e^(s - the new max), added to the sum.
    pub unsafe extern "sysv64" fn softmax(ml: *mut f32, s: *mut f32, nb: usize, f: *mut f32) {
        let (sb, b): (gpr, gpr);
        let (m, l): ([ymm; 3], [ymm; 3]);
        let (x, n, r, y): (ymm, ymm, ymm, ymm);
        for c in 0..3 {
            let (mn, grew, one): (ymm, ymm, ymm);
            vmovups(m[c], [ml + 32 * c]);
            vmovups(l[c], [ml + 96 + 32 * c]);
            vmovaps(mn, m[c]);
            mov(sb, s);
            mov(b, nb);
            label(max);
            vmaxps(mn, mn, [sb + 32 * c]);
            add(sb, 96);
            dec(b);
            jne(max);
            vcmpgt_oqps(grew, mn, m[c]);
            vsubps(x, m[c], mn);
            exp8(x, n, r, y);
            vmulps(l[c], l[c], x);
            vmovaps(one, [[1.0f32; 8]]);
            vblendvps(x, one, x, grew);
            vmovups([f + 32 * c], x);
            vmovaps(m[c], mn);
        }
        mov(sb, s);
        mov(b, nb);
        label(exps);
        for c in 0..3 {
            vmovups(x, [sb + 32 * c]);
            vsubps(x, x, m[c]);
            exp8(x, n, r, y);
            vmovups([sb + 32 * c], x);
            vaddps(l[c], l[c], x);
        }
        add(sb, 96);
        dec(b);
        jne(exps);
        for c in 0..3 {
            vmovups([ml + 32 * c], m[c]);
            vmovups([ml + 96 + 32 * c], l[c]);
        }
        ret();
    }

    /// A block's values into the 24 heads' sums: head h's 128, at `out` + 520 h + 8 bytes as the partials hold them,
    /// become f[h] times what they were, plus each row's weight s[b][h] times the dims of h's KV head in the row's V
    /// row, at `v` + 2048 b; the weights of the `nb` rows, 1 or more, are at `s`, 24 floats a row. Tiles of 3 heads by
    /// 32 dims, whose 12 sums stay in registers over the rows.
    pub unsafe extern "sysv64" fn values(s: *const f32, v: *const u16, nb: usize, f: *const f32, out: *mut f32) {
        let (g, t, b, sb, vb, vt, o): (gpr, gpr, gpr, gpr, gpr, gpr, gpr);
        add(out, 8);
        mov(g, 8);
        label(kv);
        mov(vt, v);
        mov(o, out);
        mov(t, 4);
        label(tile);
        note("acc[3 i + j]: dims 32 t + 8 i on of head 3 g + j");
        let acc: [ymm; 12];
        for j in 0..12 {
            zero(acc[j]);
        }
        mov(sb, s);
        mov(vb, vt);
        mov(b, nb);
        label(rows);
        let p: [ymm; 3];
        for j in 0..3 {
            vbroadcastss(p[j], [sb + 4 * j]);
        }
        for i in 0..4 {
            let x: ymm;
            vcvtph2ps(x, [vb + 16 * i]);
            for j in 0..3 {
                vfmadd231ps(acc[3 * i + j], p[j], x);
            }
        }
        add(sb, 96);
        add(vb, 2048);
        dec(b);
        jne(rows);
        let fs: [ymm; 3];
        for j in 0..3 {
            vbroadcastss(fs[j], [f + 4 * j]);
        }
        for i in 0..4 {
            for j in 0..3 {
                let y: ymm;
                vmulps(y, fs[j], [o + 520 * j + 32 * i]);
                vaddps(y, y, acc[3 * i + j]);
                vmovups([o + 520 * j + 32 * i], y);
            }
        }
        add(vt, 64);
        add(o, 128);
        dec(t);
        jne(tile);
        add(v, 256);
        add(s, 12);
        add(f, 12);
        add(out, 1560);
        dec(g);
        jne(kv);
        ret();
    }
}
