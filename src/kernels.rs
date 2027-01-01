//! Integer matrix kernels. SIMD versions must match the portable loops exactly.

use crate::model::D;

/// Multiplies packed rows by the quantized input, one i32 per output.
pub type Mat = fn(&[i16], &[u8], &mut [i32]);

fn scalar(x: &[i16], w: &[u8], out: &mut [i32]) {
    for (y, row) in out.iter_mut().zip(w.chunks_exact(x.len())) {
        *y = x
            .iter()
            .zip(row)
            .map(|(&a, &b)| i32::from(a) * i32::from(b as i8))
            .sum();
    }
}

/// INT4 rows hold two signed weights per byte, low nibble first.
fn scalar4(x: &[i16], w: &[u8], out: &mut [i32]) {
    // Split even and odd inputs once so the row loop vectorizes.
    let (mut even, mut odd) = ([0i16; D / 2], [0i16; D / 2]);
    for (i, a) in x.chunks_exact(2).enumerate() {
        (even[i], odd[i]) = (a[0], a[1]);
    }
    let n = x.len() / 2;
    for (y, row) in out.iter_mut().zip(w.chunks_exact(n)) {
        *y = even[..n]
            .iter()
            .zip(&odd[..n])
            .zip(row)
            .map(|((&a, &b), &w)| {
                i32::from(a) * i32::from((w << 4) as i8 >> 4)
                    + i32::from(b) * i32::from(w as i8 >> 4)
            })
            .sum();
    }
}

/// 1-bit rows hold eight weights per byte, lowest bit first: 1 is +1, 0 is -1.
/// The dot product is twice the sum of inputs whose bit is set, minus all inputs.
/// For each byte, eight lanes of 0 (bit clear) or -1 (bit set), lowest bit first.
static MASKS: [[i16; 8]; 256] = {
    let mut t = [[0; 8]; 256];
    let mut b = 0;
    while b < 256 {
        let mut k = 0;
        while k < 8 {
            t[b][k] = -((b as i16 >> k) & 1);
            k += 1;
        }
        b += 1;
    }
    t
};
fn scalar1(x: &[i16], w: &[u8], out: &mut [i32]) {
    let total: i32 = x.iter().map(|&a| i32::from(a)).sum();
    let mut mask = [0i16; D];
    let mask = &mut mask[..x.len()];
    for (y, row) in out.iter_mut().zip(w.chunks_exact(x.len() / 8)) {
        // Expand the bits to 0 or -1 first so the sum vectorizes.
        for (m, &bits) in mask.chunks_exact_mut(8).zip(row) {
            m.copy_from_slice(&MASKS[usize::from(bits)]);
        }
        let set: i32 = x.iter().zip(&*mask).map(|(&a, &m)| i32::from(a & m)).sum();
        *y = 2 * set - total;
    }
}

// Every SIMD kernel handles complete chunks only: 32 inputs, or 16 in AVX2 and
// WebAssembly. Both input widths (160 and 512) are multiples of 32.
#[cfg(target_arch = "x86_64")]
mod avx2 {
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx2")]
    unsafe fn sum(acc: __m256i) -> i32 {
        let mut lanes = [0i32; 8];
        _mm256_storeu_si256(lanes.as_mut_ptr().cast(), acc);
        lanes.iter().sum()
    }
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn row8(x: &[i16], w: &[u8]) -> i32 {
        let mut acc = _mm256_setzero_si256();
        for (a, b) in x.chunks_exact(16).zip(w.chunks_exact(16)) {
            let v = _mm256_loadu_si256(a.as_ptr().cast());
            let weights = _mm256_cvtepi8_epi16(_mm_loadu_si128(b.as_ptr().cast()));
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(v, weights));
        }
        sum(acc)
    }
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn row4(x: &[i16], w: &[u8]) -> i32 {
        let mask = _mm_set1_epi8(15);
        let sign = _mm_set1_epi8(8);
        let mut acc = _mm256_setzero_si256();
        for (a, b) in x.chunks_exact(16).zip(w.chunks_exact(8)) {
            let v = _mm256_loadu_si256(a.as_ptr().cast());
            let b = _mm_loadl_epi64(b.as_ptr().cast());
            let high = _mm_and_si128(_mm_srli_epi16::<4>(b), mask);
            let n = _mm_unpacklo_epi8(_mm_and_si128(b, mask), high);
            let weights = _mm256_cvtepi8_epi16(_mm_sub_epi8(_mm_xor_si128(n, sign), sign));
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(v, weights));
        }
        sum(acc)
    }
    /// 16 inputs per step. Set bits become -1 and clear bits +1, so the sum is negated.
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn row1(x: &[i16], w: &[u8]) -> i32 {
        let lanes = _mm256_setr_epi16(
            1,
            2,
            4,
            8,
            16,
            32,
            64,
            128,
            256,
            512,
            1024,
            2048,
            4096,
            8192,
            16384,
            i16::MIN,
        );
        let one = _mm256_set1_epi16(1);
        let mut acc = _mm256_setzero_si256();
        for (a, b) in x.chunks_exact(16).zip(w.chunks_exact(2)) {
            let v = _mm256_loadu_si256(a.as_ptr().cast());
            let bits = _mm256_set1_epi16(i16::from_le_bytes([b[0], b[1]]));
            let set = _mm256_cmpeq_epi16(_mm256_and_si256(bits, lanes), lanes);
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(v, _mm256_or_si256(set, one)));
        }
        -sum(acc)
    }
    #[target_feature(enable = "avx2")]
    pub unsafe fn int8(x: &[i16], w: &[u8], out: &mut [i32]) {
        for (y, row) in out.iter_mut().zip(w.chunks_exact(x.len())) {
            *y = row8(x, row);
        }
    }
    #[target_feature(enable = "avx2")]
    pub unsafe fn int4(x: &[i16], w: &[u8], out: &mut [i32]) {
        for (y, row) in out.iter_mut().zip(w.chunks_exact(x.len() / 2)) {
            *y = row4(x, row);
        }
    }
    #[target_feature(enable = "avx2")]
    pub unsafe fn int1(x: &[i16], w: &[u8], out: &mut [i32]) {
        for (y, row) in out.iter_mut().zip(w.chunks_exact(x.len() / 8)) {
            *y = row1(x, row);
        }
    }
}

/// Without dotprod the compiler already vectorizes the portable loops with NEON.
#[cfg(target_arch = "aarch64")]
mod dotprod {
    use crate::model::D;
    use std::arch::{aarch64::*, asm};

    // The intrinsic is newer than our minimum Rust version.
    #[inline]
    #[target_feature(enable = "neon,dotprod")]
    unsafe fn sdot(mut acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
        asm!("sdot {0:v}.4s, {1:v}.16b, {2:v}.16b", inout(vreg) acc, in(vreg) a, in(vreg) b,
             options(pure, nomem, nostack, preserves_flags));
        acc
    }
    /// Inputs lie in +-2047, so x = 64 * high + low fits two i8 values exactly.
    fn split(x: i16) -> (i8, i8) {
        ((x >> 6) as i8, (x & 63) as i8)
    }
    #[target_feature(enable = "neon,dotprod")]
    pub unsafe fn int8(x: &[i16], w: &[u8], out: &mut [i32]) {
        let (mut high, mut low) = ([0i8; D], [0i8; D]);
        for (i, &a) in x.iter().enumerate() {
            (high[i], low[i]) = split(a);
        }
        let n = x.len();
        for (y, row) in out.iter_mut().zip(w.chunks_exact(n)) {
            let mut h = [vdupq_n_s32(0); 2];
            let mut l = h;
            for ((r, a), b) in row
                .chunks_exact(32)
                .zip(high[..n].chunks_exact(32))
                .zip(low[..n].chunks_exact(32))
            {
                for k in 0..2 {
                    let r = vld1q_s8(r.as_ptr().add(16 * k).cast());
                    h[k] = sdot(h[k], vld1q_s8(a.as_ptr().add(16 * k)), r);
                    l[k] = sdot(l[k], vld1q_s8(b.as_ptr().add(16 * k)), r);
                }
            }
            *y = 64 * vaddvq_s32(vaddq_s32(h[0], h[1])) + vaddvq_s32(vaddq_s32(l[0], l[1]));
        }
    }
    #[target_feature(enable = "neon,dotprod")]
    pub unsafe fn int4(x: &[i16], w: &[u8], out: &mut [i32]) {
        // Index 0 holds even inputs (low nibbles), 1 holds odd inputs.
        let (mut high, mut low) = ([[0i8; D / 2]; 2], [[0i8; D / 2]; 2]);
        for (i, &a) in x.iter().enumerate() {
            (high[i % 2][i / 2], low[i % 2][i / 2]) = split(a);
        }
        let n = x.len() / 2;
        for (y, row) in out.iter_mut().zip(w.chunks_exact(n)) {
            let mut h = [vdupq_n_s32(0); 2];
            let mut l = h;
            for (i, r) in row.chunks_exact(16).enumerate() {
                let r = vld1q_s8(r.as_ptr().cast());
                let r = [vshrq_n_s8::<4>(vshlq_n_s8::<4>(r)), vshrq_n_s8::<4>(r)];
                for k in 0..2 {
                    h[k] = sdot(h[k], vld1q_s8(high[k][16 * i..][..16].as_ptr()), r[k]);
                    l[k] = sdot(l[k], vld1q_s8(low[k][16 * i..][..16].as_ptr()), r[k]);
                }
            }
            *y = 64 * vaddvq_s32(vaddq_s32(h[0], h[1])) + vaddvq_s32(vaddq_s32(l[0], l[1]));
        }
    }
    /// 32 inputs per step. Table lookups copy each weight byte to eight lanes,
    /// and set bits become -1, so sdot sums the inputs whose bit is set, negated.
    #[target_feature(enable = "neon,dotprod")]
    pub unsafe fn int1(x: &[i16], w: &[u8], out: &mut [i32]) {
        let (mut high, mut low) = ([0i8; D], [0i8; D]);
        for (i, &a) in x.iter().enumerate() {
            (high[i], low[i]) = split(a);
        }
        let total: i32 = x.iter().map(|&a| i32::from(a)).sum();
        let n = x.len();
        let lanes = vld1q_u8([1u8, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128].as_ptr());
        let spread = [
            vld1q_u8([0u8, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1].as_ptr()),
            vld1q_u8([2u8, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3].as_ptr()),
        ];
        for (y, row) in out.iter_mut().zip(w.chunks_exact(n / 8)) {
            let mut h = [vdupq_n_s32(0); 2];
            let mut l = h;
            for (i, b) in row.chunks_exact(4).enumerate() {
                let word =
                    vreinterpretq_u8_u32(vdupq_n_u32(u32::from_le_bytes([b[0], b[1], b[2], b[3]])));
                for k in 0..2 {
                    let m = vreinterpretq_s8_u8(vtstq_u8(vqtbl1q_u8(word, spread[k]), lanes));
                    h[k] = sdot(h[k], vld1q_s8(high[32 * i + 16 * k..].as_ptr()), m);
                    l[k] = sdot(l[k], vld1q_s8(low[32 * i + 16 * k..].as_ptr()), m);
                }
            }
            let set = -(64 * vaddvq_s32(vaddq_s32(h[0], h[1])) + vaddvq_s32(vaddq_s32(l[0], l[1])));
            *y = 2 * set - total;
        }
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod simd128 {
    use std::arch::wasm32::*;

    fn sum(acc: v128) -> i32 {
        i32x4_extract_lane::<0>(acc)
            + i32x4_extract_lane::<1>(acc)
            + i32x4_extract_lane::<2>(acc)
            + i32x4_extract_lane::<3>(acc)
    }
    fn add(acc: v128, x: &[i16], w: v128) -> v128 {
        // Callers pass complete 16-element chunks.
        assert!(x.len() == 16);
        let (a, b) = unsafe {
            (
                v128_load(x.as_ptr().cast()),
                v128_load(x.as_ptr().add(8).cast()),
            )
        };
        let low = i32x4_dot_i16x8(a, i16x8_extend_low_i8x16(w));
        let high = i32x4_dot_i16x8(b, i16x8_extend_high_i8x16(w));
        i32x4_add(acc, i32x4_add(low, high))
    }
    #[inline]
    fn row8(x: &[i16], w: &[u8]) -> i32 {
        let mut acc = i32x4_splat(0);
        for (a, b) in x.chunks_exact(16).zip(w.chunks_exact(16)) {
            acc = add(acc, a, unsafe { v128_load(b.as_ptr().cast()) });
        }
        sum(acc)
    }
    #[inline]
    fn row4(x: &[i16], w: &[u8]) -> i32 {
        let mut acc = i32x4_splat(0);
        for (a, b) in x.chunks_exact(16).zip(w.chunks_exact(8)) {
            let b = i16x8_extend_low_u8x16(unsafe { v128_load64_zero(b.as_ptr().cast()) });
            // Each 16-bit lane becomes low nibble, then high nibble.
            let n = v128_and(v128_or(b, i16x8_shl(b, 4)), u16x8_splat(0x0f0f));
            let sign = i8x16_splat(8);
            acc = add(acc, a, i8x16_sub(v128_xor(n, sign), sign));
        }
        sum(acc)
    }
    pub fn int8(x: &[i16], w: &[u8], out: &mut [i32]) {
        for (y, row) in out.iter_mut().zip(w.chunks_exact(x.len())) {
            *y = row8(x, row);
        }
    }
    pub fn int4(x: &[i16], w: &[u8], out: &mut [i32]) {
        for (y, row) in out.iter_mut().zip(w.chunks_exact(x.len() / 2)) {
            *y = row4(x, row);
        }
    }
    /// Set bits become -1 and clear bits +1, so the sum is negated.
    #[inline]
    fn row1(x: &[i16], w: &[u8]) -> i32 {
        let lanes = i16x8(1, 2, 4, 8, 16, 32, 64, 128);
        let one = i16x8_splat(1);
        let mut acc = i32x4_splat(0);
        for (a, &b) in x.chunks_exact(8).zip(w) {
            let v = unsafe { v128_load(a.as_ptr().cast()) };
            let set = i16x8_eq(v128_and(i16x8_splat(b.into()), lanes), lanes);
            acc = i32x4_add(acc, i32x4_dot_i16x8(v, v128_or(set, one)));
        }
        -sum(acc)
    }
    pub fn int1(x: &[i16], w: &[u8], out: &mut [i32]) {
        for (y, row) in out.iter_mut().zip(w.chunks_exact(x.len() / 8)) {
            *y = row1(x, row);
        }
    }
}

#[derive(Clone, Copy)]
pub struct Kernel {
    pub int8: Mat,
    pub int4: Mat,
    pub int1: Mat,
    pub name: &'static str,
}
pub fn choose(force_scalar: bool) -> Kernel {
    if !force_scalar {
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") {
            return Kernel {
                int8: |x, w, y| unsafe { avx2::int8(x, w, y) },
                int4: |x, w, y| unsafe { avx2::int4(x, w, y) },
                int1: |x, w, y| unsafe { avx2::int1(x, w, y) },
                name: "avx2",
            };
        }
        #[cfg(target_arch = "aarch64")]
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            return Kernel {
                int8: |x, w, y| unsafe { dotprod::int8(x, w, y) },
                int4: |x, w, y| unsafe { dotprod::int4(x, w, y) },
                int1: |x, w, y| unsafe { dotprod::int1(x, w, y) },
                name: "dotprod",
            };
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        return Kernel {
            int8: simd128::int8,
            int4: simd128::int4,
            int1: simd128::int1,
            name: "simd128",
        };
    }
    #[allow(unreachable_code)]
    Kernel {
        int8: scalar,
        int4: scalar4,
        int1: scalar1,
        name: "portable",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Xorshift generator, so tests need no external crate.
    fn random(seed: &mut u32) -> u32 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 17;
        *seed ^= *seed << 5;
        *seed
    }

    fn agree(x: &[i16], w: &[u8]) {
        let k = choose(false);
        let rows = 3;
        for (simd, portable, bytes) in [
            (k.int8, scalar as Mat, x.len()),
            (k.int4, scalar4, x.len() / 2),
            (k.int1, scalar1, x.len() / 8),
        ] {
            let (mut a, mut b) = ([0; 3], [0; 3]);
            simd(x, &w[..rows * bytes], &mut a);
            portable(x, &w[..rows * bytes], &mut b);
            assert_eq!(a, b, "{}", k.name);
        }
    }

    #[test]
    fn simd_matches_portable() {
        println!("kernel {}", choose(false).name);
        let mut seed = 1;
        for n in [32, 160, 512] {
            for _ in 0..500 {
                let x: Vec<_> = (0..n)
                    .map(|_| (random(&mut seed) % 4095) as i16 - 2047)
                    .collect();
                let w: Vec<_> = (0..3 * n).map(|_| random(&mut seed) as u8).collect();
                agree(&x, &w);
            }
        }
    }

    #[test]
    fn extremes_do_not_overflow() {
        for a in [-2047, 2047] {
            for b in [0x80, 0x81, 0x7f, 0x77, 0x88, 0xf0, 0x0f, 0x00, 0xff] {
                agree(&[a; 512], &[b; 3 * 512]);
            }
        }
    }

    #[test]
    fn int4_nibble_order_and_sign() {
        let mut x = [0; 32];
        (x[0], x[1], x[2], x[3]) = (1, 10, 100, 1000);
        let mut w = [0; 16];
        (w[0], w[1]) = (0x7f, 0x81); // -1, 7, 1, -8
        for mat in [scalar4, choose(false).int4] {
            let mut y = [0];
            mat(&x, &w, &mut y);
            assert_eq!(y, [-1 + 70 + 100 - 8000]);
        }
    }

    #[test]
    fn int1_bit_order_and_sign() {
        let mut x = [0; 32];
        (x[0], x[1], x[8], x[9]) = (1, 10, 100, 1000);
        let mut w = [0; 4];
        (w[0], w[1]) = (0b01, 0b10); // +1, -1, then -1, +1
        for mat in [scalar1, choose(false).int1] {
            let mut y = [0];
            mat(&x, &w, &mut y);
            assert_eq!(y, [1 - 10 - 100 + 1000]);
        }
    }
}
