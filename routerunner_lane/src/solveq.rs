use std::collections::HashMap;
use std::io::Write;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;

use serde::Deserialize;
use serde_json::json;

#[derive(Deserialize)]
pub struct Model {
    pub key: String,
    pub chests: usize,
    pub lambda: f64,
    pub hop: f64,
    pub y: Vec<f64>,
    pub t: Vec<f64>,
    pub cleared: Vec<Vec<u32>>,
}

pub struct Q {
    pub n: usize,
    pub w: Vec<f64>,
    pub off: Vec<usize>,
    pub nb: Vec<u32>,
    pub ov: Vec<f64>,
}

impl Q {
    pub fn value(&self, x: &[bool]) -> f64 {
        let mut f = 0.0;
        for i in 0..self.n {
            if !x[i] {
                continue;
            }
            f += self.w[i];
            for e in self.off[i]..self.off[i + 1] {
                let k = self.nb[e] as usize;
                if k > i && x[k] {
                    f -= self.ov[e];
                }
            }
        }
        f
    }

    pub fn from_pairs(w: Vec<f64>, pairs: &HashMap<u64, f64>) -> Q {
        let n = w.len();
        let mut deg = vec![0usize; n];
        for k in pairs.keys() {
            deg[(k >> 32) as usize] += 1;
            deg[(k & 0xFFFF_FFFF) as usize] += 1;
        }
        let mut off = vec![0usize; n + 1];
        for i in 0..n {
            off[i + 1] = off[i] + deg[i];
        }
        let mut fill = off.clone();
        let mut nb = vec![0u32; off[n]];
        let mut ov = vec![0f64; off[n]];
        let mut keys: Vec<(&u64, &f64)> = pairs.iter().collect();
        keys.sort_by(|a, b| a.0.cmp(b.0));
        for (k, v) in keys {
            let (a, b) = ((k >> 32) as usize, (k & 0xFFFF_FFFF) as usize);
            nb[fill[a]] = b as u32;
            ov[fill[a]] = *v;
            fill[a] += 1;
            nb[fill[b]] = a as u32;
            ov[fill[b]] = *v;
            fill[b] += 1;
        }
        Q { n, w, off, nb, ov }
    }
}

pub fn build(m: &Model, scale: f64) -> Q {
    let keep: Vec<usize> = (0..m.y.len()).filter(|&i| m.y[i] - m.lambda * (m.t[i] + scale * m.hop) > 0.0).collect();
    let w: Vec<f64> = keep.iter().map(|&i| m.y[i] - m.lambda * (m.t[i] + scale * m.hop)).collect();
    let mut by_chest: Vec<Vec<u32>> = vec![Vec::new(); m.chests];
    for (s, &i) in keep.iter().enumerate() {
        for &c in &m.cleared[i] {
            by_chest[c as usize].push(s as u32);
        }
    }
    let mut pairs: HashMap<u64, f64> = HashMap::new();
    for list in &by_chest {
        for a in 0..list.len() {
            for b in (a + 1)..list.len() {
                let (lo, hi) = if list[a] < list[b] { (list[a], list[b]) } else { (list[b], list[a]) };
                *pairs.entry(((lo as u64) << 32) | hi as u64).or_insert(0.0) += 1.0;
            }
        }
    }
    Q::from_pairs(w, &pairs)
}

pub struct Rng(pub u64);

impl Rng {
    pub fn new(key: &str, salt: u64) -> Rng {
        let mut h: u64 = 0xcbf29ce484222325 ^ salt.wrapping_mul(0x9E3779B97F4A7C15);
        for b in key.bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
        let mut r = Rng(h | 1);
        for _ in 0..8 {
            r.next();
        }
        r
    }
    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545F4914F6CDD1D)
    }
    pub fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
    pub fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
}

pub fn polish(q: &Q, x: &mut [bool]) -> usize {
    let n = q.n;
    let mut g: Vec<f64> = q.w.clone();
    for i in 0..n {
        if x[i] {
            for e in q.off[i]..q.off[i + 1] {
                g[q.nb[e] as usize] -= q.ov[e];
            }
        }
    }
    let mut flips = 0;
    loop {
        let mut any = false;
        for i in 0..n {
            let d = if x[i] { -g[i] } else { g[i] };
            if d > 1e-9 {
                let sign = if x[i] { 1.0 } else { -1.0 };
                x[i] = !x[i];
                for e in q.off[i]..q.off[i + 1] {
                    g[q.nb[e] as usize] += sign * q.ov[e];
                }
                flips += 1;
                any = true;
            }
        }
        if !any {
            break;
        }
    }
    flips
}

pub fn anneal(q: &Q, sweeps: usize, t0_scale: f64, start: Option<&[bool]>, rng: &mut Rng) -> (Vec<bool>, f64) {
    let n = q.n;
    let t0 = (t0_scale * q.w.iter().map(|w| w.abs()).sum::<f64>() / n.max(1) as f64).max(1e-6);
    let t1 = 0.01 * t0 / t0_scale.max(1e-9);
    let total = sweeps * n;
    let mut x = vec![false; n];
    let mut g: Vec<f64> = q.w.clone();
    let mut f = 0.0;
    if let Some(s0) = start {
        x.copy_from_slice(s0);
        f = q.value(&x);
        for i in 0..n {
            if x[i] {
                for e in q.off[i]..q.off[i + 1] {
                    g[q.nb[e] as usize] -= q.ov[e];
                }
            }
        }
    }
    let mut seen = f;
    for it in 0..total {
        let t = t0 * (t1 / t0).powf(it as f64 / total.max(1) as f64);
        let i = rng.below(n);
        let d = if x[i] { -g[i] } else { g[i] };
        if d >= 0.0 || rng.unit() < (d / t).exp() {
            let sign = if x[i] { 1.0 } else { -1.0 };
            x[i] = !x[i];
            f += d;
            for e in q.off[i]..q.off[i + 1] {
                g[q.nb[e] as usize] += sign * q.ov[e];
            }
            if f > seen {
                seen = f;
            }
        }
    }
    polish(q, &mut x);
    (x, seen)
}

pub fn greedy(q: &Q) -> Vec<bool> {
    let n = q.n;
    let mut x = vec![false; n];
    let mut g: Vec<f64> = q.w.clone();
    loop {
        let mut bi = usize::MAX;
        let mut bv = 1e-9;
        for i in 0..n {
            if !x[i] && g[i] > bv {
                bv = g[i];
                bi = i;
            }
        }
        if bi == usize::MAX {
            break;
        }
        x[bi] = true;
        for e in q.off[bi]..q.off[bi + 1] {
            g[q.nb[e] as usize] -= q.ov[e];
        }
    }
    x
}

pub struct Ising {
    pub j: Vec<f32>,
    pub h: Vec<f32>,
    pub c0_dense: f32,
    pub c0_lambda: f32,
    pub lam_max: f64,
}

pub fn ising(q: &Q) -> Ising {
    let n = q.n;
    let m = n + 1;
    let j: Vec<f32> = q.ov.iter().map(|o| (-o / 4.0) as f32).collect();
    let mut h = vec![0f32; n];
    for i in 0..n {
        let mut v = q.w[i] / 2.0;
        for e in q.off[i]..q.off[i + 1] {
            v -= q.ov[e] / 4.0;
        }
        h[i] = v as f32;
    }
    let mut ss = 0f64;
    for v in &j {
        ss += (*v as f64) * (*v as f64);
    }
    for v in &h {
        ss += 2.0 * (*v as f64) * (*v as f64);
    }
    let sigma = (ss / (m as f64 * (m as f64 - 1.0).max(1.0))).sqrt();
    let c0_dense = if sigma > 0.0 { (0.5 / (sigma * (m as f64).sqrt())) as f32 } else { 0.0 };
    let mut shift = 0f64;
    let mut anc_row = 0f64;
    for i in 0..n {
        let mut row = (h[i] as f64).abs();
        for e in q.off[i]..q.off[i + 1] {
            row += (j[e] as f64).abs();
        }
        shift = shift.max(row);
        anc_row += (h[i] as f64).abs();
    }
    shift = shift.max(anc_row);
    let mut v = vec![1.0f64 / (m as f64).sqrt(); m];
    let mut jv = vec![0f64; m];
    let apply = |v: &[f64], out: &mut [f64]| {
        let mut anc = 0.0;
        for i in 0..n {
            let mut acc = h[i] as f64 * v[n];
            for e in q.off[i]..q.off[i + 1] {
                acc += j[e] as f64 * v[q.nb[e] as usize];
            }
            out[i] = acc;
            anc += h[i] as f64 * v[i];
        }
        out[n] = anc;
    };
    let mut lam_max = 0.0;
    for _ in 0..300 {
        apply(&v, &mut jv);
        lam_max = (0..m).map(|i| v[i] * jv[i]).sum::<f64>();
        let mut norm = 0.0;
        for i in 0..m {
            jv[i] += shift * v[i];
            norm += jv[i] * jv[i];
        }
        let norm = norm.sqrt().max(1e-300);
        for i in 0..m {
            v[i] = jv[i] / norm;
        }
    }
    let c0_lambda = if lam_max > 0.0 { (1.0 / lam_max) as f32 } else { 0.0 };
    Ising { j, h, c0_dense, c0_lambda, lam_max }
}

pub fn bifurcate(q: &Q, is: &Ising, steps: usize, dt: f32, discrete: bool, c0: f32, a_start: f32, direct: bool, rng: &mut Rng) -> Vec<bool> {
    let n = q.n;
    let m = n + 1;
    let a0 = 1.0f32;
    let mut x = vec![0f32; m];
    let mut y = vec![0f32; m];
    let mut sx = vec![0f32; m];
    let mut force = vec![0f32; m];
    for i in 0..m {
        x[i] = (rng.unit() as f32 - 0.5) * 0.2;
        y[i] = (rng.unit() as f32 - 0.5) * 0.2;
    }
    if direct {
        x[n] = 1.0;
        y[n] = 0.0;
    }
    for step in 0..steps {
        let a = a_start + (a0 - a_start) * step as f32 / steps as f32;
        let src: &[f32] = if discrete {
            for i in 0..m {
                sx[i] = if x[i] >= 0.0 { 1.0 } else { -1.0 };
            }
            &sx
        } else {
            &x
        };
        let anc_src = src[n];
        let mut anc = 0f32;
        for i in 0..n {
            let mut acc = is.h[i] * anc_src;
            for e in q.off[i]..q.off[i + 1] {
                acc += is.j[e] * src[q.nb[e] as usize];
            }
            force[i] = acc;
            anc += is.h[i] * src[i];
        }
        force[n] = anc;
        let moving = if direct { n } else { m };
        for i in 0..moving {
            y[i] += dt * (-(a0 - a) * x[i] + c0 * force[i]);
            x[i] += dt * a0 * y[i];
            if x[i] > 1.0 {
                x[i] = 1.0;
                y[i] = 0.0;
            } else if x[i] < -1.0 {
                x[i] = -1.0;
                y[i] = 0.0;
            }
        }
    }
    let anc = if x[n] >= 0.0 { 1.0 } else { -1.0 };
    (0..n).map(|i| x[i] * anc >= 0.0).collect()
}

pub fn coupling_spectrum(q: &Q, j: &[f32]) -> (f64, f64) {
    let n = q.n;
    let mut shift = 0f64;
    for i in 0..n {
        let mut row = 0f64;
        for e in q.off[i]..q.off[i + 1] {
            row += (j[e] as f64).abs();
        }
        shift = shift.max(row);
    }
    let run = |sign: f64| -> f64 {
        let mut v: Vec<f64> = (0..n).map(|i| if (i.wrapping_mul(2654435761) >> 7) & 1 == 0 { 1.0 } else { -0.7 }).collect();
        let mut jv = vec![0f64; n];
        let mut lam = 0.0;
        for _ in 0..800 {
            let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-300);
            for x in v.iter_mut() {
                *x /= norm;
            }
            for i in 0..n {
                let mut acc = 0f64;
                for e in q.off[i]..q.off[i + 1] {
                    acc += j[e] as f64 * v[q.nb[e] as usize];
                }
                jv[i] = acc;
            }
            lam = (0..n).map(|i| v[i] * jv[i]).sum::<f64>();
            for i in 0..n {
                v[i] = sign * jv[i] + shift * v[i];
            }
        }
        lam
    };
    (run(1.0), run(-1.0))
}

pub fn env_list<T: std::str::FromStr>(name: &str, default: &str) -> Vec<T> {
    std::env::var(name).unwrap_or_else(|_| default.to_string()).split(',').filter_map(|s| s.trim().parse().ok()).collect()
}

pub fn run(m: &Model, scale: f64) -> serde_json::Value {
    let t_b = Instant::now();
    let q = build(m, scale);
    let build_secs = t_b.elapsed().as_secs_f64();
    let n = q.n;
    if n < 2 {
        eprintln!("[solveq] {} scale {}: {} spins, nothing to solve", m.key, scale, n);
        return json!({"key": m.key, "scale": scale, "n": n, "runs": []});
    }
    let reps: usize = env_list::<usize>("REPS", "8").first().cloned().unwrap_or(8);
    let t_i = Instant::now();
    let is = ising(&q);
    let ising_secs = t_i.elapsed().as_secs_f64();
    if is.c0_lambda <= 0.0 {
        eprintln!("[solveq] {} scale {}: largest eigenvalue {} is not positive; the eigenvalue-scaled runs are skipped", m.key, scale, is.lam_max);
    }
    let mut gx = greedy(&q);
    let greedy_flips = polish(&q, &mut gx);
    let mut runs: Vec<serde_json::Value> = Vec::new();
    for (name, warm) in [("sa", false), ("sa_warm", true)] {
        for t0s in env_list::<f64>("SA_T0", "0.3,1.0,3.0") {
            for sweeps in env_list::<usize>("SA_SWEEPS", "30,100,300,1000,3000,10000") {
                let salt = ((scale * 1000.0) as u64) ^ ((sweeps as u64) << 8) ^ (((t0s * 100.0) as u64) << 40) ^ if warm { 0xA12 } else { 0xA11 };
                let mut rng = Rng::new(&m.key, salt);
                let mut vals = Vec::new();
                let mut above = 0usize;
                let t = Instant::now();
                for _ in 0..reps {
                    let (x, seen) = anneal(&q, sweeps, t0s, if warm { Some(&gx) } else { None }, &mut rng);
                    let v = q.value(&x);
                    if seen > v + 1e-6 {
                        above += 1;
                    }
                    vals.push(v);
                }
                runs.push(json!({"solver": name, "t0": t0s, "sweeps": sweeps, "vals": vals, "secs": t.elapsed().as_secs_f64() / reps as f64, "bestSeenAboveFinal": above}));
            }
        }
    }
    for (name, discrete) in [("bsb", false), ("dsb", true)] {
        for (rule, c0) in [("dense", is.c0_dense), ("lambda", is.c0_lambda)] {
            if c0 <= 0.0 {
                continue;
            }
            for dt in env_list::<f32>("SB_DT", "0.5,1.0") {
                for steps in env_list::<usize>("SB_STEPS", "1000,3000,10000,30000") {
                    let variant: u64 = if discrete { 0xD5B } else { 0xB5B };
                    let ruled: u64 = if rule == "dense" { 0 } else { 1 << 60 };
                    let salt = ((scale * 1000.0) as u64) ^ ((steps as u64) << 8) ^ (((dt * 100.0) as u64) << 40) ^ variant ^ ruled;
                    let mut rng = Rng::new(&m.key, salt);
                    let mut raw = Vec::new();
                    let mut vals = Vec::new();
                    let mut secs = 0.0;
                    for _ in 0..reps {
                        let t = Instant::now();
                        let mut x = bifurcate(&q, &is, steps, dt, discrete, c0, 0.0, false, &mut rng);
                        secs += t.elapsed().as_secs_f64();
                        raw.push(q.value(&x));
                        polish(&q, &mut x);
                        vals.push(q.value(&x));
                    }
                    runs.push(json!({"solver": name, "c0": rule, "dt": dt, "steps": steps, "raw": raw, "vals": vals, "secs": secs / reps as f64}));
                }
            }
        }
    }
    let (lam_j, lam_min) = coupling_spectrum(&q, &is.j);
    if lam_j <= 0.0 {
        eprintln!("[solveq] {} scale {}: the couplings have no positive eigenvalue ({}); pump-window settings are skipped", m.key, scale, lam_j);
    }
    let fields = std::env::var("SB2_FIELD").unwrap_or_else(|_| "direct".to_string());
    for (base, discrete) in [("bsb", false), ("dsb", true)] {
      for field in fields.split(',') {
        let direct = field == "direct";
        let name = format!("{}{}", base, if direct { "2" } else { "2s" });
        for c0x in env_list::<f32>("SB2_C0X", "1,4,16") {
            for win in env_list::<f64>("SB2_WIN", "0,0.5,1.0") {
                if win > 0.0 && lam_j <= 0.0 {
                    continue;
                }
                let c0 = is.c0_dense * c0x;
                let a_start = if win <= 0.0 { 0.0 } else { (1.0 - c0 as f64 * lam_j / win).max(0.0) };
                let omega = (c0 as f64 * lam_min.abs() + (1.0 - a_start)).sqrt();
                let dt = (1.2 / omega).min(1.0) as f32;
                for steps in env_list::<usize>("SB2_STEPS", "300,1000,3000,10000") {
                    let variant: u64 = (if discrete { 0xD5C } else { 0xB5C }) ^ if direct { 0 } else { 1 << 62 };
                    let salt = ((scale * 1000.0) as u64) ^ ((steps as u64) << 8) ^ (((c0x * 10.0) as u64) << 40) ^ (((win * 100.0) as u64) << 52) ^ variant;
                    let mut rng = Rng::new(&m.key, salt);
                    let mut raw = Vec::new();
                    let mut vals = Vec::new();
                    let mut secs = 0.0;
                    for _ in 0..reps {
                        let t = Instant::now();
                        let mut x = bifurcate(&q, &is, steps, dt, discrete, c0, a_start as f32, direct, &mut rng);
                        secs += t.elapsed().as_secs_f64();
                        raw.push(q.value(&x));
                        polish(&q, &mut x);
                        vals.push(q.value(&x));
                    }
                    runs.push(json!({"solver": name, "c0x": c0x, "win": win, "aStart": a_start, "dt": dt, "steps": steps, "raw": raw, "vals": vals, "secs": secs / reps as f64}));
                }
            }
        }
      }
    }
    json!({
        "key": m.key, "scale": scale, "n": n, "couplings": q.nb.len() / 2, "lamJ": lam_j, "lamMinJ": lam_min, "degMean": q.nb.len() as f64 / n as f64,
        "lamMax": is.lam_max, "c0Dense": is.c0_dense, "c0Lambda": is.c0_lambda,
        "buildSecs": build_secs, "isingSecs": ising_secs, "greedy": q.value(&gx), "greedyPolishFlips": greedy_flips, "reps": reps, "runs": runs,
    })
}

pub fn selftest() {
    let mut rng = Rng::new("selftest", 7);
    let trials = 40;
    let mut hits = [0usize; 4];
    for _ in 0..trials {
        let n = 16;
        let w: Vec<f64> = (0..n).map(|_| -5.0 + 40.0 * rng.unit()).collect();
        let mut pairs: HashMap<u64, f64> = HashMap::new();
        for a in 0..n as u64 {
            for b in (a + 1)..n as u64 {
                if rng.unit() < 0.4 {
                    pairs.insert((a << 32) | b, (1.0 + 59.0 * rng.unit()).floor());
                }
            }
        }
        let q = Q::from_pairs(w, &pairs);
        let mut opt = f64::MIN;
        for bits in 0u32..(1 << n) {
            let x: Vec<bool> = (0..n).map(|i| (bits >> i) & 1 == 1).collect();
            opt = opt.max(q.value(&x));
        }
        let is = ising(&q);
        let mut best = [f64::MIN; 4];
        for _ in 0..8 {
            let (x, _) = anneal(&q, 300, 1.0, None, &mut rng);
            best[0] = best[0].max(q.value(&x));
            for (slot, discrete, c0) in [(1, true, is.c0_dense), (2, true, is.c0_lambda), (3, false, is.c0_dense)] {
                let mut x = bifurcate(&q, &is, 3000, 1.0, discrete, c0, 0.0, false, &mut rng);
                polish(&q, &mut x);
                best[slot] = best[slot].max(q.value(&x));
            }
        }
        for s in 0..4 {
            if (opt - best[s]).abs() < 1e-6 {
                hits[s] += 1;
            }
            if best[s] > opt + 1e-6 {
                println!("ERROR: solver {} reports {} above the brute-force optimum {}", s, best[s], opt);
            }
        }
    }
    for (s, name) in ["annealing", "discrete, dense scaling", "discrete, eigenvalue scaling", "ballistic, dense scaling"].iter().enumerate() {
        println!("{:30} exact optimum in {}/{} random sparse 16-spin problems", name, hits[s], trials);
    }
}

pub fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    if !a.is_empty() && a[0] == "selftest" {
        selftest();
        return;
    }
    if a.len() < 4 {
        eprintln!("usage: solveq modeldir out.jsonl threads scale,scale,... [name filter]");
        std::process::exit(2);
    }
    let threads: usize = a[2].parse().expect("threads");
    let scales: Vec<f64> = a[3].split(',').map(|s| s.parse().expect("scale")).collect();
    let filter = a.get(4).cloned().unwrap_or_default();
    let mut files: Vec<(u64, String)> = Vec::new();
    for e in std::fs::read_dir(&a[0]).expect("modeldir") {
        let e = e.expect("dir entry");
        let p = e.path().to_string_lossy().to_string();
        if p.ends_with(".json") && p.contains(&filter) {
            files.push((e.metadata().map(|m| m.len()).unwrap_or(0), p));
        }
    }
    let mut jobs: Vec<(f64, String, f64)> = Vec::new();
    for (size, p) in &files {
        for &s in &scales {
            jobs.push((*size as f64 / s, p.clone(), s));
        }
    }
    jobs.sort_by(|x, y| y.0.partial_cmp(&x.0).unwrap());
    let results: Mutex<Vec<Option<String>>> = Mutex::new(vec![None; jobs.len()]);
    let next = AtomicUsize::new(0);
    let t0 = Instant::now();
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| loop {
                let k = next.fetch_add(1, Ordering::SeqCst);
                if k >= jobs.len() {
                    break;
                }
                let (_, path, scale) = &jobs[k];
                let line = match std::fs::read_to_string(path).map_err(|e| e.to_string()).and_then(|t| serde_json::from_str::<Model>(&t).map_err(|e| e.to_string())) {
                    Ok(m) => {
                        let v = run(&m, *scale);
                        eprintln!("[solveq] {} scale {} done at {:.1} s ({} spins)", m.key, scale, t0.elapsed().as_secs_f64(), v["n"]);
                        v.to_string()
                    }
                    Err(e) => {
                        eprintln!("[solveq] {} failed to load: {}", path, e);
                        json!({"error": e, "path": path}).to_string()
                    }
                };
                results.lock().expect("mutex")[k] = Some(line);
            });
        }
    });
    let mut f = std::fs::File::create(&a[1]).expect("out file");
    for r in results.into_inner().expect("mutex").into_iter().flatten() {
        let _ = writeln!(f, "{}", r);
    }
}
