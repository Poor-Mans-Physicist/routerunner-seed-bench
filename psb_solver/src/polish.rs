use crate::exec::Exec;
use crate::problem::Problem;

fn apply_row(prob: &Problem, k: usize, sign: f64, g: &mut [f64]) {
    let (n, p, m) = (prob.n, prob.p, prob.m);
    let mt = &prob.m64;
    let ld = mt.ld;
    let q = k / m;
    let i = k % m;
    if i == 0 {
        let d = sign * mt.a2;
        for gv in &mut g[q * m + 1..q * m + 1 + n] {
            *gv += d;
        }
        if q >= 1 {
            for (gv, t) in g[(q - 1) * m + 1..(q - 1) * m + 1 + n].iter_mut().zip(&mt.ltau_out) {
                *gv += sign * t;
            }
        }
        if q + 1 < p {
            let d = sign * mt.rr;
            for gv in &mut g[(q + 1) * m + 1..(q + 1) * m + 1 + n] {
                *gv += d;
            }
        }
        return;
    }
    let r = i - 1;
    let d = sign * mt.a2;
    g[q * m] += d;
    for s in 0..n {
        if s != r {
            g[q * m + 1 + s] += d;
        }
    }
    for e in mt.o_off[r] as usize..mt.o_off[r + 1] as usize {
        let s = mt.o_idx[e] as usize;
        let d = sign * mt.o_val[e];
        for qq in 0..p {
            g[qq * m + 1 + s] += d;
        }
    }
    let d = sign * mt.ya[r];
    for qq in 0..p {
        if qq != q {
            g[qq * m + 1 + r] += d;
        }
    }
    if q + 1 < p {
        let row = &mt.ltau[r * ld..r * ld + n];
        for (s, gv) in g[(q + 1) * m + 1..(q + 1) * m + 1 + n].iter_mut().enumerate() {
            if s != r {
                *gv += sign * row[s];
            }
        }
        g[(q + 1) * m] += sign * mt.ltau_out[r];
    }
    if q >= 1 {
        let col = &mt.ltau_t[r * ld..r * ld + n];
        for (s, gv) in g[(q - 1) * m + 1..(q - 1) * m + 1 + n].iter_mut().enumerate() {
            if s != r {
                *gv += sign * col[s];
            }
        }
        g[(q - 1) * m] += sign * mt.rr;
    }
}

pub fn polish(prob: &Problem, exec: &Exec, x: &mut [bool]) -> usize {
    let ns = prob.nspins;
    assert!(x.len() == ns, "polish: state length");
    let xv: Vec<f64> = x.iter().map(|&b| if b { 1.0 } else { 0.0 }).collect();
    let ovx = prob.ov_mul(exec, &xv);
    let mut g: Vec<f64> = (0..ns).map(|k| prob.m64.wlin[k] - ovx[k]).collect();
    let mut flips = 0;
    loop {
        let mut any = false;
        for k in 0..ns {
            let d = if x[k] { -g[k] } else { g[k] };
            if d > 1e-9 {
                let sign = if x[k] { 1.0 } else { -1.0 };
                x[k] = !x[k];
                apply_row(prob, k, sign, &mut g);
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
