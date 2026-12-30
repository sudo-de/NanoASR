//! Command line: raw PCM on stdin, text on stdout, diagnostics on stderr.

mod features;
mod kernels;
mod model;

use features::Features;
use kernels::choose;
use model::{size, Model};
use std::{
    env,
    fs::{self, File},
    io::{self, Error, ErrorKind, Read, Write},
};

const VOCAB: &[u8; 29] = b"_ abcdefghijklmnopqrstuvwxyz'";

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
    let mut int4 = false;
    let mut file = if feat {
        None
    } else {
        let mut f = File::open(&args[0])?;
        let mut magic = [0; 8];
        f.read_exact(&mut magic)?;
        int4 = &magic == b"NANO0002";
        if !int4 && &magic != b"NANO0001" || f.metadata()?.len() != size(int4) as u64 {
            return Err(invalid("wrong model format or length"));
        }
        Some(f)
    };
    let kernel = choose(portable);
    let mut input = io::stdin().lock();
    let mut out = io::BufWriter::new(io::stdout().lock());
    let mut features = Features::new();
    let mut net = Model::new();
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
                    features.reset();
                    net.reset();
                }
                last = usize::MAX;
                continue;
            }
        }
        active += 1;
        let f = features.compute(&samples);
        if feat {
            emit(&mut out, &f)?;
            continue;
        }
        // Read once, on the first active block. No allocations per prediction.
        if let Some(mut model) = file.take() {
            weights.resize(size(int4) - 8, 0u8);
            model.read_exact(&mut weights)?;
        }
        let logits = net.predict(&weights, &f, int4, kernel);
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
    eprintln!(
        "samples={total} active_blocks={active} kernel={}",
        kernel.name
    );
    if let Ok(status) = fs::read_to_string("/proc/self/status") {
        if let Some(line) = status.lines().find(|s| s.starts_with("VmHWM:")) {
            eprintln!("{line}");
        }
    }
    Ok(())
}
