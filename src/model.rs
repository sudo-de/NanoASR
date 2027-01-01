//! Weight layout and the temporal-shift network.

use crate::kernels::{Kernel, Mat};

pub const D: usize = 512;
pub const L: usize = 19;
/// Most output tokens a language pack may have.
pub const MAX_VOCAB: usize = D;

/// Weight precision of the 19 residual layers. The first and last stay INT8.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Bits {
    /// NANO0001: one signed byte per weight.
    Int8,
    /// NANO0002: two signed 4-bit weights per byte, low nibble first.
    Int4,
    /// NANO0003: eight weights per byte, lowest bit first. 1 means +1, 0 means -1.
    Int1,
}
impl Bits {
    pub fn from_magic(magic: &[u8; 8]) -> Option<Self> {
        match magic {
            b"NANO0001" => Some(Self::Int8),
            b"NANO0002" => Some(Self::Int4),
            b"NANO0003" => Some(Self::Int1),
            _ => None,
        }
    }
    /// Weight bytes per residual row.
    const fn row(self) -> usize {
        match self {
            Self::Int8 => D,
            Self::Int4 => D / 2,
            Self::Int1 => D / 8,
        }
    }
}

/// File length for a model with `vocab` output tokens.
pub const fn size(bits: Bits, vocab: usize) -> usize {
    8 + D * (160 + 8) + L * D * (bits.row() + 8) + vocab * (D + 8)
}
/// Output tokens implied by a file length, if it is a valid one.
pub fn vocab(bits: Bits, len: u64) -> Option<usize> {
    let fixed = size(bits, 0) as u64;
    let rest = len.checked_sub(fixed)?;
    let v = (rest / (D as u64 + 8)) as usize;
    (rest % (D as u64 + 8) == 0 && (2..=MAX_VOCAB).contains(&v)).then_some(v)
}

fn float(p: &[u8]) -> f32 {
    f32::from_le_bytes(p[..4].try_into().unwrap())
}
/// Reads one matrix. `row` is the number of weight bytes per output.
fn dense<'a>(p: &'a [u8], x: &[f32], y: &mut [f32], row: usize, mat: Mat) -> &'a [u8] {
    assert!(x.len() % 32 == 0, "SIMD kernels need complete chunks");
    let mut q = [0i16; D];
    let step = x.iter().fold(1e-6f32, |v, a| v.max(a.abs())) / 2047.;
    for (dst, a) in q.iter_mut().zip(x) {
        *dst = (a / step).round_ties_even().clamp(-2047., 2047.) as i16;
    }
    let (scales, p) = p.split_at(y.len() * 4);
    let (bias, p) = p.split_at(y.len() * 4);
    let (weights, next) = p.split_at(y.len() * row);
    let mut sums = [0i32; D];
    let sums = &mut sums[..y.len()];
    mat(&q[..x.len()], weights, sums);
    for (j, (out, &sum)) in y.iter_mut().zip(sums.iter()).enumerate() {
        *out = sum as f32 * (float(&scales[4 * j..]) * step) + float(&bias[4 * j..]);
    }
    next
}

/// Temporal history carried between 40 ms blocks.
pub struct Model {
    history: [[f32; 128]; L],
    logits: [f32; MAX_VOCAB],
}
impl Model {
    pub fn new() -> Self {
        Self {
            history: [[0.; 128]; L],
            logits: [0.; MAX_VOCAB],
        }
    }
    pub fn reset(&mut self) {
        self.history.fill([0.; 128]);
    }
    /// Scores for one 40 ms block, one per output token.
    pub fn predict(
        &mut self,
        weights: &[u8],
        f: &[f32],
        bits: Bits,
        vocab: usize,
        kernel: Kernel,
    ) -> &[f32] {
        let mut x = [0.; D];
        let mut y = [0.; D];
        let mat = match bits {
            Bits::Int8 => kernel.int8,
            Bits::Int4 => kernel.int4,
            Bits::Int1 => kernel.int1,
        };
        let mut p = dense(weights, f, &mut x, f.len(), kernel.int8);
        for h in &mut self.history {
            let mut z = x;
            z[..128].swap_with_slice(h);
            p = dense(p, &z, &mut y, bits.row(), mat);
            for (a, b) in x.iter_mut().zip(&y) {
                *a += 0.25 * b.tanh();
            }
        }
        let logits = &mut self.logits[..vocab];
        dense(p, &x, logits, D, kernel.int8);
        logits
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_sizes() {
        assert_eq!(
            (
                size(Bits::Int8, 29),
                size(Bits::Int4, 29),
                size(Bits::Int1, 29)
            ),
            (5_159_664, 2_669_296, 801_520)
        );
        for bits in [Bits::Int8, Bits::Int4, Bits::Int1] {
            for v in [2, 29, 80, MAX_VOCAB] {
                assert_eq!(vocab(bits, size(bits, v) as u64), Some(v));
            }
            assert_eq!(vocab(bits, size(bits, 29) as u64 + 1), None);
            assert_eq!(vocab(bits, size(bits, MAX_VOCAB + 1) as u64), None);
            assert_eq!(vocab(bits, 100), None);
        }
    }
}
