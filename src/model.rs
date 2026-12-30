//! Weight layout and the temporal-shift network.

use crate::kernels::{Kernel, Mat};

pub const D: usize = 512;
pub const L: usize = 19;
/// File length for NANO0001 (INT8) and NANO0002 (INT4 residual layers).
pub const fn size(int4: bool) -> usize {
    let row = if int4 { D / 2 } else { D };
    8 + D * (160 + 8) + L * D * (row + 8) + 29 * (D + 8)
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
}
impl Model {
    pub fn new() -> Self {
        Self {
            history: [[0.; 128]; L],
        }
    }
    pub fn reset(&mut self) {
        self.history.fill([0.; 128]);
    }
    pub fn predict(&mut self, weights: &[u8], f: &[f32], int4: bool, kernel: Kernel) -> [f32; 29] {
        let mut x = [0.; D];
        let mut y = [0.; D];
        let (row, mat) = if int4 {
            (D / 2, kernel.int4)
        } else {
            (D, kernel.int8)
        };
        let mut p = dense(weights, f, &mut x, f.len(), kernel.int8);
        for h in &mut self.history {
            let mut z = x;
            z[..128].swap_with_slice(h);
            p = dense(p, &z, &mut y, row, mat);
            for (a, b) in x.iter_mut().zip(&y) {
                *a += 0.25 * b.tanh();
            }
        }
        let mut logits = [0.; 29];
        dense(p, &x, &mut logits, D, kernel.int8);
        logits
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_sizes() {
        assert_eq!((size(false), size(true)), (5_159_664, 2_669_296));
    }
}
