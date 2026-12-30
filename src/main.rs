use std::{
    env,
    fs::{self, File},
    io::{self, Error, ErrorKind, Read, Write},
};

const D: usize = 512;
const L: usize = 19;
const VOCAB: &[u8; 29] = b"_ abcdefghijklmnopqrstuvwxyz'";
const SIZE: usize = 8 + D * (160 + 8) + L * D * (D + 8) + 29 * (D + 8);
type Dot = fn(&[i16], &[u8]) -> i32;

fn scalar(x: &[i16], w: &[u8]) -> i32 {
    x.iter()
        .zip(w)
        .map(|(&a, &b)| i32::from(a) * i32::from(b as i8))
        .sum()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avx2(x: &[i16], w: &[u8]) -> i32 {
    use std::arch::x86_64::*;
    let mut acc = _mm256_setzero_si256();
    // Each unaligned load is confined to a complete 16-element chunk.
    for (a, b) in x.chunks_exact(16).zip(w.chunks_exact(16)) {
        let v = _mm256_loadu_si256(a.as_ptr().cast());
        let weights = _mm256_cvtepi8_epi16(_mm_loadu_si128(b.as_ptr().cast()));
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(v, weights));
    }
    let mut lanes = [0i32; 8];
    _mm256_storeu_si256(lanes.as_mut_ptr().cast(), acc);
    lanes.iter().sum()
}
fn choose(force_scalar: bool) -> (Dot, &'static str) {
    #[cfg(target_arch = "x86_64")]
    if !force_scalar && is_x86_feature_detected!("avx2") {
        // Both input dimensions (160 and 512) are multiples of 16.
        return (|a, b| unsafe { avx2(a, b) }, "avx2");
    }
    let _ = force_scalar;
    (scalar, "portable")
}

fn float(p: &[u8]) -> f32 {
    f32::from_le_bytes(p[..4].try_into().unwrap())
}
fn dense<'a>(p: &'a [u8], x: &[f32], y: &mut [f32], dot: Dot) -> &'a [u8] {
    let mut q = [0i16; D];
    let step = x.iter().fold(1e-6f32, |v, a| v.max(a.abs())) / 2047.;
    for (dst, a) in q.iter_mut().zip(x) {
        *dst = (a / step).round_ties_even().clamp(-2047., 2047.) as i16;
    }
    let (scales, p) = p.split_at(y.len() * 4);
    let (bias, p) = p.split_at(y.len() * 4);
    let (weights, next) = p.split_at(y.len() * x.len());
    for (j, (out, w)) in y.iter_mut().zip(weights.chunks_exact(x.len())).enumerate() {
        *out =
            dot(&q[..x.len()], w) as f32 * (float(&scales[4 * j..]) * step) + float(&bias[4 * j..]);
    }
    next
}

struct State {
    history: [[f32; 128]; L],
    wave: [f32; 400],
    window: [f32; 400],
    coef: [f32; 40],
}
impl State {
    fn new() -> Self {
        let tau = std::f32::consts::TAU;
        Self {
            history: [[0.; 128]; L],
            wave: [0.; 400],
            window: std::array::from_fn(|i| 0.5 - 0.5 * (tau * i as f32 / 399.).cos()),
            coef: std::array::from_fn(|i| {
                2. * (tau * (700. * (11f32.powf((i + 1) as f32 / 41.) - 1.)) / 16000.).cos()
            }),
        }
    }
    fn features(&mut self, s: &[i16; 640]) -> [f32; 160] {
        let mut out = [0.; 160];
        for (samples, group) in s.chunks_exact(160).zip(out.chunks_exact_mut(40)) {
            self.wave.copy_within(160.., 0);
            for (v, a) in self.wave[240..].iter_mut().zip(samples) {
                *v = *a as f32 / 32768.;
            }
            let frame: [f32; 400] = std::array::from_fn(|i| self.wave[i] * self.window[i]);
            for (dst, &c) in group.iter_mut().zip(&self.coef) {
                let (mut a, mut b) = (0f32, 0f32);
                for &v in &frame {
                    (a, b) = (v + c * a - b, a);
                }
                *dst = (1000. * (a * a + b * b - c * a * b).max(0.)).ln_1p() * 0.2 - 1.;
            }
        }
        out
    }
    fn predict(&mut self, weights: &[u8], f: &[f32], dot: Dot) -> [f32; 29] {
        let mut x = [0.; D];
        let mut y = [0.; D];
        let mut p = dense(weights, f, &mut x, dot);
        for h in &mut self.history {
            let mut z = x;
            z[..128].swap_with_slice(h);
            p = dense(p, &z, &mut y, dot);
            for (a, b) in x.iter_mut().zip(&y) {
                *a += 0.25 * b.tanh();
            }
        }
        let mut logits = [0.; 29];
        dense(p, &x, &mut logits, dot);
        logits
    }
}

fn invalid(msg: &str) -> Error {
    Error::new(ErrorKind::InvalidData, msg)
}
fn emit(out: &mut impl Write, values: &[f32]) -> io::Result<()> {
    for a in values {
        out.write_all(&a.to_le_bytes())?;
    }
    Ok(())
}
fn main() -> io::Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    let mut gate = false;
    let mut raw = false;
    let mut portable = false;
    for arg in args.iter().skip(1) {
        match arg.as_str() {
            "--gate" => gate = true,
            "--logits" => raw = true,
            "--scalar" => portable = true,
            _ => return Err(invalid("unknown flag")),
        }
    }
    let feat = args.first().is_some_and(|s| s == "--features");
    if args.is_empty() || gate && raw || feat && args.len() != 1 {
        return Err(invalid(
            "nanoasr --features | nanoasr MODEL [--gate | --logits] [--scalar]",
        ));
    }
    let mut file = if feat {
        None
    } else {
        let mut f = File::open(&args[0])?;
        let mut magic = [0; 8];
        f.read_exact(&mut magic)?;
        if &magic != b"NANO0001" || f.metadata()?.len() != SIZE as u64 {
            return Err(invalid("wrong model format or length"));
        }
        Some(f)
    };
    let (dot, kernel) = choose(portable);
    let mut input = io::stdin().lock();
    let mut out = io::BufWriter::new(io::stdout().lock());
    let mut state = State::new();
    let mut weights = Vec::new();
    let (mut total, mut active, mut hang, mut last) = (0u64, 0u64, 0u8, 0usize);
    loop {
        let mut buf = [0u8; 1280];
        let mut n = 0;
        while n < buf.len() {
            match input.read(&mut buf[n..]) {
                Ok(0) => break,
                Ok(k) => n += k,
                Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                Err(e) => return Err(e),
            }
        }
        if n == 0 {
            break;
        }
        if n % 2 != 0 {
            return Err(invalid("incomplete PCM sample"));
        }
        total += (n / 2) as u64;
        let samples: [i16; 640] =
            std::array::from_fn(|i| i16::from_le_bytes([buf[2 * i], buf[2 * i + 1]]));
        if gate {
            if samples.iter().any(|a| a.unsigned_abs() >= 120) {
                hang = 6
            } else if hang > 0 {
                hang -= 1
            } else {
                if last != usize::MAX {
                    state.wave.fill(0.);
                    state.history.fill([0.; 128]);
                }
                last = usize::MAX;
                continue;
            }
        }
        active += 1;
        let f = state.features(&samples);
        if feat {
            emit(&mut out, &f)?;
            continue;
        }
        // Read once, on the first active block. No allocations per prediction.
        if let Some(mut model) = file.take() {
            weights.resize(SIZE - 8, 0u8);
            model.read_exact(&mut weights)?;
        }
        let logits = state.predict(&weights, &f, dot);
        if raw {
            emit(&mut out, &logits)?;
            continue;
        }
        let mut best = 0;
        for i in 1..29 {
            if logits[i] > logits[best] {
                best = i;
            }
        }
        if best != 0 && best != last {
            out.write_all(&[VOCAB[best]])?;
            out.flush()?;
        }
        last = best;
    }
    if total == 0 {
        return Err(invalid("empty audio"));
    }
    if !feat && !raw {
        out.write_all(b"\n")?;
    }
    out.flush()?;
    eprintln!("samples={total} active_blocks={active} kernel={kernel}");
    if let Ok(status) = fs::read_to_string("/proc/self/status") {
        if let Some(line) = status.lines().find(|s| s.starts_with("VmHWM:")) {
            eprintln!("{line}");
        }
    }
    Ok(())
}
