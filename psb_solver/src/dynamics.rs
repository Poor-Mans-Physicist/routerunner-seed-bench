use std::time::Instant;

use rayon::prelude::*;

use crate::exec::Exec;
use crate::problem::{Problem, Work};
use crate::rng::{Rng, UnitRng};

#[derive(Clone, Copy, Debug)]
pub struct DynOpts {
    pub steps: usize,
    pub c0: f32,
    pub dt: f32,
    pub a_start: f32,
    pub discrete: bool,
}

pub struct DynOut {
    pub x: Vec<f32>,
    pub y: Vec<f32>,
    pub bits: Vec<bool>,
    pub active: Vec<u32>,
    pub one_hot: usize,
    pub macs: u64,
    pub product_secs: f64,
    pub secs: f64,
}

pub fn initial_state<R: UnitRng + ?Sized>(ns: usize, rng: &mut R) -> (Vec<f32>, Vec<f32>) {
    let mut x = vec![0f32; ns];
    let mut y = vec![0f32; ns];
    for i in 0..ns + 1 {
        let xv = (rng.unit() as f32 - 0.5) * 0.2;
        let yv = (rng.unit() as f32 - 0.5) * 0.2;
        if i < ns {
            x[i] = xv;
            y[i] = yv;
        }
    }
    (x, y)
}

pub fn replica_salt(seed: u64, r: usize) -> u64 {
    seed.wrapping_add((r as u64).wrapping_mul(0xD1B5_4A32_D192_ED03))
}

pub fn batch_initial(ns: usize, key: &str, seed: u64, replicas: usize) -> (Vec<f32>, Vec<f32>) {
    let mut xs = Vec::with_capacity(replicas * ns);
    let mut ys = Vec::with_capacity(replicas * ns);
    for r in 0..replicas {
        let mut rng = Rng::new(key, replica_salt(seed, r));
        let (x, y) = initial_state(ns, &mut rng);
        xs.extend_from_slice(&x);
        ys.extend_from_slice(&y);
    }
    (xs, ys)
}

pub fn one_hot_positions(prob: &Problem, bits: &[bool]) -> usize {
    let m = prob.m;
    (0..prob.p).filter(|&q| bits[q * m..(q + 1) * m].iter().filter(|&&b| b).count() == 1).count()
}

#[inline(always)]
fn b_of(x: f32, discrete: bool) -> f32 {
    if discrete {
        if x >= 0.0 {
            1.0
        } else {
            0.0
        }
    } else {
        (1.0 + x) * 0.5
    }
}

pub fn bifurcate_from(prob: &Problem, exec: &Exec, mut x: Vec<f32>, mut y: Vec<f32>, opts: &DynOpts,
    mut trace: Option<&mut (dyn FnMut(usize, &[f32]) + Send)>) -> DynOut {
    let t_all = Instant::now();
    let ns = prob.nspins;
    assert!(x.len() == ns && y.len() == ns, "bifurcate_from: state length");
    let DynOpts { steps, c0, dt, a_start, discrete } = *opts;
    let a0 = 1.0f32;
    let wlin = &prob.m32.wlin;
    let mut b = vec![0f32; ns];
    let mut ovb = vec![0f32; ns];
    let mut wk = Work::<f32>::new(prob);
    let mut active: Vec<u32> = Vec::with_capacity(steps);
    let mut product_secs = 0.0;
    let split = exec.split(ns);
    const CH: usize = 4096;
    let mut on: u32 = 0;
    for (bb, xx) in b.iter_mut().zip(&x) {
        *bb = b_of(*xx, discrete);
        on += (*xx >= 0.0) as u32;
    }
    let mut body = || {
        for step in 0..steps {
            let a = a_start + (a0 - a_start) * step as f32 / steps as f32;
            active.push(on);
            let t = Instant::now();
            prob.ov_mul_with::<f32>(exec, &b, &mut ovb, &mut wk);
            product_secs += t.elapsed().as_secs_f64();
            let upd = |xc: &mut [f32], yc: &mut [f32], bc: &mut [f32], oc: &[f32], wc: &[f32]| -> u32 {
                let mut k = 0u32;
                for i in 0..xc.len() {
                    let force = 0.5 * (wc[i] - oc[i]);
                    yc[i] += dt * (-(a0 - a) * xc[i] + c0 * force);
                    xc[i] += dt * a0 * yc[i];
                    if xc[i] > 1.0 {
                        xc[i] = 1.0;
                        yc[i] = 0.0;
                    } else if xc[i] < -1.0 {
                        xc[i] = -1.0;
                        yc[i] = 0.0;
                    }
                    bc[i] = b_of(xc[i], discrete);
                    k += (xc[i] >= 0.0) as u32;
                }
                k
            };
            on = if split {
                x.par_chunks_mut(CH)
                    .zip(y.par_chunks_mut(CH))
                    .zip(b.par_chunks_mut(CH))
                    .zip(ovb.par_chunks(CH))
                    .zip(wlin.par_chunks(CH))
                    .map(|((((xc, yc), bc), oc), wc)| upd(xc, yc, bc, oc, wc))
                    .sum()
            } else {
                upd(&mut x, &mut y, &mut b, &ovb, wlin)
            };
            if let Some(tr) = trace.as_mut() {
                tr(step + 1, &x);
            }
        }
    };
    if exec.threads > 1 {
        exec.install(|| body());
    } else {
        body();
    }
    let bits: Vec<bool> = x.iter().map(|&v| v >= 0.0).collect();
    let one_hot = one_hot_positions(prob, &bits);
    DynOut { x, y, bits, active, one_hot, macs: wk.macs, product_secs, secs: t_all.elapsed().as_secs_f64() }
}

#[allow(clippy::too_many_arguments)]
pub fn bifurcate<R: UnitRng + ?Sized>(prob: &Problem, exec: &Exec, steps: usize, c0: f32, dt: f32, a_start: f32, rng: &mut R,
    trace: Option<&mut (dyn FnMut(usize, &[f32]) + Send)>) -> DynOut {
    bifurcate_mode(prob, exec, &DynOpts { steps, c0, dt, a_start, discrete: true }, rng, trace)
}

pub fn bifurcate_mode<R: UnitRng + ?Sized>(prob: &Problem, exec: &Exec, opts: &DynOpts, rng: &mut R,
    trace: Option<&mut (dyn FnMut(usize, &[f32]) + Send)>) -> DynOut {
    let (x, y) = initial_state(prob.nspins, rng);
    bifurcate_from(prob, exec, x, y, opts, trace)
}

pub fn bifurcate_batch(prob: &Problem, exec: &Exec, opts: &DynOpts, key: &str, seed: u64, replicas: usize) -> Vec<DynOut> {
    let run = |r: usize, ex: &Exec| {
        let mut rng = Rng::new(key, replica_salt(seed, r));
        let (x, y) = initial_state(prob.nspins, &mut rng);
        bifurcate_from(prob, ex, x, y, opts, None)
    };
    if replicas >= 2 && exec.threads > 1 {
        exec.install(|| {
            (0..replicas)
                .into_par_iter()
                .map(|r| {
                    let ex = Exec::serial(exec.sparse);
                    run(r, &ex)
                })
                .collect()
        })
    } else {
        (0..replicas).map(|r| run(r, exec)).collect()
    }
}
