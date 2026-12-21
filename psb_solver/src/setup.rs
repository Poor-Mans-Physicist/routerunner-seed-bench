use std::time::Instant;

use crate::exec::Exec;
use crate::problem::{Problem, Work};
use crate::real::Real;

#[derive(Clone, Debug)]
pub struct SetupOpts {
    pub iters: usize,
    pub early_tol: Option<f64>,
    pub c0_scale: f32,
    pub dt_scale: f64,
    pub power_f32: bool,
}

impl Default for SetupOpts {
    fn default() -> Self {
        SetupOpts { iters: 800, early_tol: None, c0_scale: 4.0, dt_scale: 1.2, power_f32: false }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Eig {
    pub lam: f64,
    pub iters: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct Spectrum {
    pub max: Eig,
    pub min: Eig,
    pub shift: f64,
    pub macs: u64,
}

#[derive(Clone, Debug)]
pub struct Setup {
    pub c0_dense: f32,
    pub ss: f64,
    pub spec: Spectrum,
    pub lam_max: f64,
    pub lam_min: f64,
    pub c0: f32,
    pub a_start: f64,
    pub omega: f64,
    pub dt: f32,
    pub c0_secs: f64,
    pub spectrum_secs: f64,
}

fn start_vec(ns: usize) -> Vec<f64> {
    (0..ns).map(|i| if (i.wrapping_mul(2654435761) >> 7) & 1 == 0 { 1.0 } else { -0.7 }).collect()
}

fn power<T: Real>(prob: &Problem, exec: &Exec, sign: f64, shift: f64, iters: usize, early_tol: Option<f64>, macs: &mut u64) -> Eig {
    let ns = prob.nspins;
    let mut v = start_vec(ns);
    let mut vt = vec![T::ZERO; ns];
    let mut ov = vec![T::ZERO; ns];
    let mut jv = vec![0f64; ns];
    let mut wk = Work::<T>::new(prob);
    let mut lam = 0.0;
    let mut prev: Option<f64> = None;
    let mut prev_d: Option<f64> = None;
    let mut calm = 0usize;
    let mut done = 0usize;
    for _ in 0..iters {
        let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-300);
        for x in v.iter_mut() {
            *x /= norm;
        }
        for (a, b) in vt.iter_mut().zip(&v) {
            *a = T::of(*b);
        }
        prob.ov_mul_with(exec, &vt, &mut ov, &mut wk);
        for (a, b) in jv.iter_mut().zip(&ov) {
            *a = -b.f64() / 4.0;
        }
        lam = (0..ns).map(|i| v[i] * jv[i]).sum::<f64>();
        for i in 0..ns {
            v[i] = sign * jv[i] + shift * v[i];
        }
        done += 1;
        if let Some(tol) = early_tol {
            if let Some(pl) = prev {
                let d = (lam - pl).abs();
                let est = match prev_d {
                    Some(pd) if pd > 0.0 && d < pd => d * (d / pd) / (1.0 - d / pd),
                    Some(_) => f64::INFINITY,
                    None => f64::INFINITY,
                };
                if d == 0.0 || est <= tol * lam.abs() {
                    calm += 1;
                } else {
                    calm = 0;
                }
                prev_d = Some(d);
                if calm >= 3 {
                    break;
                }
            }
            prev = Some(lam);
        }
    }
    *macs += wk.macs;
    Eig { lam, iters: done }
}

pub fn spectrum(prob: &Problem, exec: &Exec, iters: usize, early_tol: Option<f64>, power_f32: bool) -> Spectrum {
    let shift = prob.j_row_abs_max();
    let mut macs = 0u64;
    let run = |sign: f64, macs: &mut u64| {
        if power_f32 {
            power::<f32>(prob, exec, sign, shift, iters, early_tol, macs)
        } else {
            power::<f64>(prob, exec, sign, shift, iters, early_tol, macs)
        }
    };
    let max = run(1.0, &mut macs);
    let min = run(-1.0, &mut macs);
    Spectrum { max, min, shift, macs }
}

pub fn setup(prob: &Problem, exec: &Exec, opts: &SetupOpts) -> Result<Setup, String> {
    let t = Instant::now();
    let (c0_dense, ss) = prob.c0_dense(exec);
    let c0_secs = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let spec = spectrum(prob, exec, opts.iters, opts.early_tol, opts.power_f32);
    let spectrum_secs = t.elapsed().as_secs_f64();
    finish(c0_dense, ss, spec, opts, c0_secs, spectrum_secs)
}

pub fn finish(c0_dense: f32, ss: f64, spec: Spectrum, opts: &SetupOpts, c0_secs: f64, spectrum_secs: f64) -> Result<Setup, String> {
    let (lam_j, lam_min) = (spec.max.lam, spec.min.lam);
    if lam_j <= 0.0 || c0_dense <= 0.0 {
        let msg = format!("largest coupling eigenvalue {} and dense c0 {}; bifurcation needs both positive", lam_j, c0_dense);
        eprintln!("[psb_solver] ERROR setup: {}", msg);
        return Err(msg);
    }
    let c0 = c0_dense * opts.c0_scale;
    let a_start = (1.0 - c0 as f64 * lam_j).max(0.0);
    let omega = (c0 as f64 * lam_min.abs() + (1.0 - a_start)).sqrt();
    let dt = (opts.dt_scale / omega).min(1.0) as f32;
    Ok(Setup { c0_dense, ss, spec, lam_max: lam_j, lam_min, c0, a_start, omega, dt, c0_secs, spectrum_secs })
}
