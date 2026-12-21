use rayon::prelude::*;

use crate::exec::Exec;
use crate::kernel::{Job, RowBits};
use crate::real::Real;

pub struct Mats<T: Real> {
    pub ld: usize,
    pub ltau: Vec<T>,
    pub ltau_t: Vec<T>,
    pub o_off: Vec<u32>,
    pub o_idx: Vec<u32>,
    pub o_val: Vec<T>,
    pub wlin: Vec<T>,
    pub ya: Vec<T>,
    pub ltau_out: Vec<T>,
    pub a2: T,
    pub rr: T,
}

pub struct Problem {
    pub n: usize,
    pub p: usize,
    pub m: usize,
    pub nspins: usize,
    pub lam: f64,
    pub a_scale: f64,
    pub r_scale: f64,
    pub a: f64,
    pub r: f64,
    pub y: Vec<f64>,
    pub clk: Vec<f64>,
    pub w: Vec<f64>,
    pub o: Vec<f64>,
    pub tau: Vec<f64>,
    pub tau_in: Vec<f64>,
    pub tau_out: Vec<f64>,
    pub tau_ee: f64,
    pub m64: Mats<f64>,
    pub m32: Mats<f32>,
}

pub struct Work<T: Real> {
    pub cnt: Vec<T>,
    pub s: Vec<T>,
    pub os: Vec<T>,
    pub f: Vec<T>,
    pub g: Vec<T>,
    pub rb: RowBits,
    pub macs: u64,
}

impl<T: Real> Work<T> {
    pub fn new(prob: &Problem) -> Work<T> {
        let ld = prob.m64.ld;
        Work {
            cnt: vec![T::ZERO; 3 * prob.p],
            s: vec![T::ZERO; prob.n],
            os: vec![T::ZERO; prob.n],
            f: vec![T::ZERO; prob.p * ld],
            g: vec![T::ZERO; prob.p * ld],
            rb: RowBits { words: prob.n.div_ceil(64).max(1), bits: vec![0u64; prob.p * prob.n.div_ceil(64).max(1)] },
            macs: 0,
        }
    }
}

fn mats_of<T: Real>(n: usize, ld: usize, ltau: &[f64], ltau_t: &[f64], o: &[f64], wlin: &[f64], ya: &[f64], ltau_out: &[f64], a2: f64, rr: f64) -> Mats<T> {
    let cv = |v: &[f64]| -> Vec<T> { v.iter().map(|&x| T::of(x)).collect() };
    let mut o_off = vec![0u32; n + 1];
    let mut o_idx = Vec::new();
    let mut o_val = Vec::new();
    for r in 0..n {
        for s in 0..n {
            let v = o[r * n + s];
            if v != 0.0 {
                o_idx.push(s as u32);
                o_val.push(T::of(v));
            }
        }
        o_off[r + 1] = o_idx.len() as u32;
    }
    Mats { ld, ltau: cv(ltau), ltau_t: cv(ltau_t), o_off, o_idx, o_val, wlin: cv(wlin), ya: cv(ya), ltau_out: cv(ltau_out), a2: T::of(a2), rr: T::of(rr) }
}

impl Problem {
    #[allow(clippy::too_many_arguments)]
    pub fn new(lam: f64, y: &[f64], clk: &[f64], w: &[f64], o: &[f64], tau: &[f64], tau_in: &[f64], tau_out: &[f64], tau_ee: f64,
        p: usize, a_scale: f64, r_scale: f64) -> Result<Problem, String> {
        let n = y.len();
        if n == 0 || p == 0 {
            return Err(format!("Problem: needs at least one cell and one position (n {}, p {})", n, p));
        }
        if clk.len() != n || w.len() != n || tau_in.len() != n || tau_out.len() != n || o.len() != n * n || tau.len() != n * n {
            return Err("Problem: table lengths do not match the cell count".to_string());
        }
        let m = n + 1;
        let nspins = p * m;
        let ld = n.div_ceil(16) * 16;
        let wmax = w.iter().cloned().fold(f64::MIN, f64::max);
        let a = a_scale * wmax;
        let rr = r_scale * a;
        let mut osym = vec![0f64; n * n];
        let mut asym = 0usize;
        for r in 0..n {
            for s in (r + 1)..n {
                let v = o[r * n + s];
                if o[s * n + r] != v {
                    asym += 1;
                }
                osym[r * n + s] = v;
                osym[s * n + r] = v;
            }
        }
        if asym > 0 {
            eprintln!("[psb_solver] ERROR Problem: overlap table is not symmetric at {} pairs; used the upper triangle (as Inst::build does)", asym);
        }
        let mut tz = tau.to_vec();
        for r in 0..n {
            tz[r * n + r] = 0.0;
        }
        let mut wlin = vec![0f64; nspins];
        for pos in 0..p {
            wlin[pos * m] = a;
            if pos == 0 {
                wlin[pos * m] -= lam * tau_ee;
            }
            for r in 0..n {
                let mut v = a + w[r];
                if pos == 0 {
                    v -= lam * tau_in[r];
                }
                if pos == p - 1 {
                    v -= lam * tau_out[r];
                }
                wlin[pos * m + r + 1] = v;
            }
        }
        let mut ltau = vec![0f64; n * ld];
        let mut ltau_t = vec![0f64; n * ld];
        for r in 0..n {
            for s in 0..n {
                if r != s {
                    let v = lam * tz[r * n + s];
                    ltau[r * ld + s] = v;
                    ltau_t[s * ld + r] = v;
                }
            }
        }
        let ya: Vec<f64> = (0..n).map(|r| y[r] + a).collect();
        let ltau_out: Vec<f64> = (0..n).map(|r| lam * tau_out[r]).collect();
        let m64 = mats_of::<f64>(n, ld, &ltau, &ltau_t, &osym, &wlin, &ya, &ltau_out, 2.0 * a, rr);
        let m32 = mats_of::<f32>(n, ld, &ltau, &ltau_t, &osym, &wlin, &ya, &ltau_out, 2.0 * a, rr);
        Ok(Problem {
            n,
            p,
            m,
            nspins,
            lam,
            a_scale,
            r_scale,
            a,
            r: rr,
            y: y.to_vec(),
            clk: clk.to_vec(),
            w: w.to_vec(),
            o: osym,
            tau: tz,
            tau_in: tau_in.to_vec(),
            tau_out: tau_out.to_vec(),
            tau_ee,
            m64,
            m32,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_cleared(lam: f64, y: &[f64], clk: &[f64], cleared: &[Vec<u32>], n_chests: usize, tau: &[f64], tau_in: &[f64], tau_out: &[f64],
        tau_ee: f64, p: usize, a_scale: f64, r_scale: f64) -> Result<Problem, String> {
        let n = y.len();
        if clk.len() != n || cleared.len() != n {
            return Err("Problem: table lengths do not match the cell count".to_string());
        }
        let w: Vec<f64> = (0..n).map(|i| y[i] - lam * clk[i]).collect();
        let mut by_chest: Vec<Vec<u32>> = vec![Vec::new(); n_chests];
        for (i, cl) in cleared.iter().enumerate() {
            for &c in cl {
                if c as usize >= n_chests {
                    return Err(format!("Problem: chest {} out of range {}", c, n_chests));
                }
                by_chest[c as usize].push(i as u32);
            }
        }
        let mut o = vec![0f64; n * n];
        for list in &by_chest {
            for a in 0..list.len() {
                for b in (a + 1)..list.len() {
                    let (i, j) = (list[a] as usize, list[b] as usize);
                    o[i * n + j] += 1.0;
                    o[j * n + i] += 1.0;
                }
            }
        }
        Problem::new(lam, y, clk, &w, &o, tau, tau_in, tau_out, tau_ee, p, a_scale, r_scale)
    }

    pub fn w_lin(&self) -> &[f64] {
        &self.m64.wlin
    }

    pub fn ov_mul_with<T: Real>(&self, exec: &Exec, v: &[T], out: &mut [T], wk: &mut Work<T>) {
        let (n, p, m) = (self.n, self.p, self.m);
        let mt = T::mats(self);
        let ld = mt.ld;
        assert!(v.len() == self.nspins && out.len() == self.nspins, "ov_mul: vector length");
        let sparse = exec.sparse && p > 1;
        let words = wk.rb.words;
        let count_pos = |q: usize, c: &mut [T], bw: &mut [u64]| {
            let row = &v[q * m..(q + 1) * m];
            let mut nr = T::ZERO;
            let mut to = T::ZERO;
            for r in 0..n {
                nr += row[1 + r];
                to = to + mt.ltau_out[r] * row[1 + r];
            }
            c[0] = row[0] + nr;
            c[1] = nr;
            c[2] = to;
            if sparse {
                for w in bw.iter_mut() {
                    *w = 0;
                }
                for (sc, &x) in row[1..].iter().enumerate() {
                    bw[sc >> 6] |= ((x != T::ZERO) as u64) << (sc & 63);
                }
            }
        };
        let big = exec.split(self.nspins);
        if big {
            exec.install(|| wk.cnt.par_chunks_mut(3).zip(wk.rb.bits.par_chunks_mut(words)).enumerate().for_each(|(q, (c, bw))| count_pos(q, c, bw)));
        } else {
            wk.cnt.chunks_mut(3).zip(wk.rb.bits.chunks_mut(words)).enumerate().for_each(|(q, (c, bw))| count_pos(q, c, bw));
        }
        const SC: usize = 256;
        let col_sum = |(ci, sc): (usize, &mut [T])| {
            for x in sc.iter_mut() {
                *x = T::ZERO;
            }
            let len = sc.len();
            for q in 0..p {
                let st = q * m + 1 + ci * SC;
                for (a, b) in sc.iter_mut().zip(&v[st..st + len]) {
                    *a += *b;
                }
            }
        };
        if big {
            exec.install(|| wk.s.par_chunks_mut(SC).enumerate().for_each(col_sum));
        } else {
            wk.s.chunks_mut(SC).enumerate().for_each(col_sum);
        }
        for r in 0..n {
            let mut acc = T::ZERO;
            for e in mt.o_off[r] as usize..mt.o_off[r + 1] as usize {
                acc = acc + mt.o_val[e] * wk.s[mt.o_idx[e] as usize];
            }
            wk.os[r] = acc;
        }
        if p > 1 {
            let mut jobs = [
                Job { mat: &mt.ltau_t, in_row0: 1, out: &mut wk.f, out_row0: 0, count: p - 1 },
                Job { mat: &mt.ltau, in_row0: 0, out: &mut wk.g, out_row0: 1, count: p - 1 },
            ];
            wk.macs += T::rows_products(exec, ld, n, v, m, 1, &mut jobs, sparse, if sparse { Some(&wk.rb) } else { None });
        }
        let (cnt, s, os, f, g) = (&wk.cnt, &wk.s, &wk.os, &wk.f, &wk.g);
        let assemble = |q: usize, o: &mut [T]| {
            let row = &v[q * m..(q + 1) * m];
            let cq = cnt[3 * q];
            let mut e = mt.a2 * (cq - row[0]);
            if q >= 1 {
                e = e + cnt[3 * (q - 1) + 2];
            }
            if q + 1 < p {
                e = e + mt.rr * cnt[3 * (q + 1) + 1];
            }
            o[0] = e;
            let fr = &f[q * ld..q * ld + n];
            let gr = &g[q * ld..q * ld + n];
            let e_next = if q + 1 < p { v[(q + 1) * m] } else { T::ZERO };
            let e_prev = if q >= 1 { v[(q - 1) * m] } else { T::ZERO };
            for r in 0..n {
                let vv = row[1 + r];
                let mut acc = mt.a2 * (cq - vv);
                acc = acc + os[r];
                acc = acc + mt.ya[r] * (s[r] - vv);
                if q + 1 < p {
                    acc = acc + fr[r];
                    acc = acc + mt.ltau_out[r] * e_next;
                }
                if q >= 1 {
                    acc = acc + gr[r];
                    acc = acc + mt.rr * e_prev;
                }
                o[1 + r] = acc;
            }
        };
        if exec.split(self.nspins) {
            exec.install(|| out.par_chunks_mut(m).enumerate().for_each(|(q, o)| assemble(q, o)));
        } else {
            out.chunks_mut(m).enumerate().for_each(|(q, o)| assemble(q, o));
        }
    }

    pub fn ov_mul(&self, exec: &Exec, v: &[f64]) -> Vec<f64> {
        let mut out = vec![0f64; self.nspins];
        let mut wk = Work::<f64>::new(self);
        self.ov_mul_with(exec, v, &mut out, &mut wk);
        out
    }

    pub fn ov_mul32(&self, exec: &Exec, v: &[f32]) -> Vec<f32> {
        let mut out = vec![0f32; self.nspins];
        let mut wk = Work::<f32>::new(self);
        self.ov_mul_with(exec, v, &mut out, &mut wk);
        out
    }

    pub fn value(&self, x: &[bool]) -> f64 {
        let (n, p, m) = (self.n, self.p, self.m);
        let mt = &self.m64;
        let ld = mt.ld;
        assert!(x.len() == self.nspins, "value: state length");
        let mut lin = 0f64;
        for k in 0..self.nspins {
            if x[k] {
                lin += mt.wlin[k];
            }
        }
        let mut s = vec![0f64; n];
        let mut act: Vec<Vec<usize>> = vec![Vec::new(); p];
        let mut c = vec![0f64; p];
        for q in 0..p {
            for i in 0..m {
                if x[q * m + i] {
                    c[q] += 1.0;
                    if i > 0 {
                        s[i - 1] += 1.0;
                        act[q].push(i - 1);
                    }
                }
            }
        }
        let mut pen = 0f64;
        for q in 0..p {
            pen += mt.a2 * c[q] * (c[q] - 1.0) / 2.0;
        }
        for r in 0..n {
            pen += mt.ya[r] * s[r] * (s[r] - 1.0) / 2.0;
            for e in mt.o_off[r] as usize..mt.o_off[r + 1] as usize {
                let sc = mt.o_idx[e] as usize;
                if sc > r {
                    pen += mt.o_val[e] * s[r] * s[sc];
                }
            }
        }
        for q in 0..p.saturating_sub(1) {
            for &r in &act[q] {
                for &sc in &act[q + 1] {
                    if sc != r {
                        pen += mt.ltau[r * ld + sc];
                    }
                }
                if x[(q + 1) * m] {
                    pen += mt.ltau_out[r];
                }
            }
            if x[q * m] {
                pen += mt.rr * act[q + 1].len() as f64;
            }
        }
        lin - pen
    }

    pub fn ising_h(&self, exec: &Exec) -> Vec<f64> {
        let ones = vec![1f64; self.nspins];
        let ov1 = self.ov_mul(exec, &ones);
        (0..self.nspins).map(|k| self.m64.wlin[k] / 2.0 - ov1[k] / 4.0).collect()
    }

    pub fn j_mul(&self, exec: &Exec, v: &[f64]) -> Vec<f64> {
        self.ov_mul(exec, v).into_iter().map(|x| -x / 4.0).collect()
    }

    pub fn pair_sq_sum(&self) -> f64 {
        let (n, pf) = (self.n, self.p as f64);
        let mt = &self.m64;
        let ld = mt.ld;
        let (a2, rr) = (mt.a2, mt.rr);
        let mut same_rs = 0f64;
        let mut far = 0f64;
        let mut adj = 0f64;
        for r in 0..n {
            for s in 0..n {
                if r == s {
                    continue;
                }
                let o = self.o[r * n + s];
                if s > r {
                    same_rs += (a2 + o) * (a2 + o);
                }
                far += o * o;
                let v = o + mt.ltau[r * ld + s];
                adj += v * v;
            }
        }
        let cell: f64 = mt.ya.iter().map(|v| v * v).sum();
        let out: f64 = mt.ltau_out.iter().map(|v| v * v).sum();
        let pairs_pos = pf * (pf - 1.0) / 2.0;
        let nonadj = (pf - 1.0) * (pf - 2.0) / 2.0;
        pf * n as f64 * a2 * a2 + pf * same_rs + pairs_pos * cell + nonadj * far + (pf - 1.0) * adj + (pf - 1.0) * n as f64 * rr * rr + (pf - 1.0) * out
    }

    pub fn c0_dense(&self, exec: &Exec) -> (f32, f64) {
        let h = self.ising_h(exec);
        let ss = 2.0 * self.pair_sq_sum() / 16.0 + 2.0 * h.iter().map(|v| v * v).sum::<f64>();
        let mm = (self.nspins + 1) as f64;
        let sigma = (ss / (mm * (mm - 1.0).max(1.0))).sqrt();
        let c0 = if sigma > 0.0 { (0.5 / (sigma * mm.sqrt())) as f32 } else { 0.0 };
        (c0, ss)
    }

    pub fn j_row_abs_max(&self) -> f64 {
        let (n, p) = (self.n, self.p);
        let mt = &self.m64;
        let ld = mt.ld;
        let (a2, rr) = (mt.a2.abs(), mt.rr.abs());
        let mut best = 0f64;
        let out_abs: f64 = mt.ltau_out.iter().map(|v| v.abs()).sum();
        for q in 0..p {
            let mut e = n as f64 * a2;
            if q >= 1 {
                e += out_abs;
            }
            if q + 1 < p {
                e += n as f64 * rr;
            }
            best = best.max(e);
        }
        for r in 0..n {
            let (mut sa, mut sf, mut sb, mut so) = (0f64, 0f64, 0f64, 0f64);
            for s in 0..n {
                if s == r {
                    continue;
                }
                let o = self.o[r * n + s];
                sa += (mt.a2 + o).abs();
                sf += (o + mt.ltau[r * ld + s]).abs();
                sb += (o + mt.ltau[s * ld + r]).abs();
                so += o.abs();
            }
            for q in 0..p {
                let nx = q + 1 < p;
                let pv = q >= 1;
                let nfar = (p - 1) - nx as usize - pv as usize;
                let mut v = a2 + sa + (p - 1) as f64 * mt.ya[r].abs() + nfar as f64 * so;
                if nx {
                    v += sf + mt.ltau_out[r].abs();
                }
                if pv {
                    v += sb + rr;
                }
                best = best.max(v);
            }
        }
        best / 4.0
    }
}
