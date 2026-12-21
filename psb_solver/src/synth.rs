use crate::rng::Rng;

pub struct SynthInst {
    pub n: usize,
    pub lam: f64,
    pub y: Vec<f64>,
    pub clk: Vec<f64>,
    pub w: Vec<f64>,
    pub o: Vec<f64>,
    pub tau: Vec<f64>,
    pub tau_in: Vec<f64>,
    pub tau_out: Vec<f64>,
    pub tau_ee: f64,
}

pub fn synth(n: usize, seed: u64) -> SynthInst {
    let mut rng = Rng::new("psb_synth", seed);
    let lam = 30.0 + 30.0 * rng.unit();
    let side = (n as f64).sqrt() * 4.0;
    let pts: Vec<(f64, f64, f64)> = (0..n).map(|_| (side * rng.unit(), side * rng.unit(), 6.0 * rng.unit())).collect();
    let dmax = side * std::f64::consts::SQRT_2;
    let v = dmax / 18.0;
    let travel = |a: (f64, f64, f64), b: (f64, f64, f64), noise: f64| -> f64 {
        let d = ((a.0 - b.0).powi(2) + (a.1 - b.1).powi(2)).sqrt();
        (1.0 + d / v + 0.3 * (b.2 - a.2).max(0.0) + noise).clamp(1.0, 20.0)
    };
    let w: Vec<f64> = (0..n).map(|_| 20.0 + 130.0 * rng.unit()).collect();
    let clk: Vec<f64> = (0..n).map(|_| 0.05 + 0.25 * rng.unit()).collect();
    let y: Vec<f64> = (0..n).map(|i| w[i] + lam * clk[i]).collect();
    let r_ov = 2.5 * side / (n as f64).sqrt();
    let mut o = vec![0f64; n * n];
    for i in 0..n {
        for j in (i + 1)..n {
            let d = ((pts[i].0 - pts[j].0).powi(2) + (pts[i].1 - pts[j].1).powi(2)).sqrt();
            if d < r_ov {
                let v = (60.0 * (1.0 - d / r_ov).powf(1.5) * (0.5 + 0.5 * rng.unit())).floor();
                o[i * n + j] = v;
                o[j * n + i] = v;
            }
        }
    }
    let mut tau = vec![0f64; n * n];
    for i in 0..n {
        for j in 0..n {
            if i != j {
                let noise = 0.2 * rng.unit();
                tau[i * n + j] = travel(pts[i], pts[j], noise);
            }
        }
    }
    let ent = (0.0, 0.0, 0.0);
    let ext = (side, side, 0.0);
    let tau_in: Vec<f64> = (0..n).map(|i| travel(ent, pts[i], 0.0)).collect();
    let tau_out: Vec<f64> = (0..n).map(|i| travel(pts[i], ext, 0.0)).collect();
    let tau_ee = travel(ent, ext, 0.0);
    SynthInst { n, lam, y, clk, w, o, tau, tau_in, tau_out, tau_ee }
}

impl SynthInst {
    pub fn problem(&self, p: usize, a_scale: f64, r_scale: f64) -> Result<crate::problem::Problem, String> {
        crate::problem::Problem::new(self.lam, &self.y, &self.clk, &self.w, &self.o, &self.tau, &self.tau_in, &self.tau_out, self.tau_ee, p, a_scale, r_scale)
    }
}
