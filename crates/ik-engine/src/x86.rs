//! The CPU kernels, in kernite's x86: AVX2, FMA and F16C, as their listings say. Each is written as LLVM compiled the
//! `std::arch` code it replaces, instruction for instruction, and its listing is held to that code's.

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
}
