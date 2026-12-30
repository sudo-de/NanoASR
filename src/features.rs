//! Streaming spectral features.

/// Sliding window and band coefficients.
pub struct Features {
    wave: [f32; 400],
    window: [f32; 400],
    coef: [f32; 40],
}
impl Features {
    pub fn new() -> Self {
        let tau = std::f32::consts::TAU;
        Self {
            wave: [0.; 400],
            window: std::array::from_fn(|i| 0.5 - 0.5 * (tau * i as f32 / 399.).cos()),
            coef: std::array::from_fn(|i| {
                2. * (tau * (700. * (11f32.powf((i + 1) as f32 / 41.) - 1.)) / 16000.).cos()
            }),
        }
    }
    pub fn reset(&mut self) {
        self.wave.fill(0.);
    }
    /// Turns 40 ms of audio into four frames of 40 log spectral energies.
    pub fn compute(&mut self, s: &[i16; 640]) -> [f32; 160] {
        let mut out = [0.; 160];
        for (samples, group) in s.chunks_exact(160).zip(out.chunks_exact_mut(40)) {
            self.wave.copy_within(160.., 0);
            for (v, a) in self.wave[240..].iter_mut().zip(samples) {
                *v = *a as f32 / 32768.;
            }
            let frame: [f32; 400] = std::array::from_fn(|i| self.wave[i] * self.window[i]);
            // Advance all bands together. Each band keeps its operation order.
            let (mut a, mut b) = ([0f32; 40], [0f32; 40]);
            for &v in &frame {
                for i in 0..40 {
                    let next = v + self.coef[i] * a[i] - b[i];
                    b[i] = a[i];
                    a[i] = next;
                }
            }
            for (i, dst) in group.iter_mut().enumerate() {
                let (a, b, c) = (a[i], b[i], self.coef[i]);
                *dst = (1000. * (a * a + b * b - c * a * b).max(0.)).ln_1p() * 0.2 - 1.;
            }
        }
        out
    }
}
