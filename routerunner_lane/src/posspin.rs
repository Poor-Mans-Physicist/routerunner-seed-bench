use std::collections::HashMap;

use crate::sq;

pub struct Inst {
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

#[derive(Clone, Copy, Debug, Default)]
pub struct EncStats {
    pub zero: usize,
    pub multi: usize,
    pub repeats: usize,
    pub after_end: usize,
    pub valid: bool,
}

impl EncStats {
    pub fn json(&self) -> serde_json::Value {
        serde_json::json!({"valid": self.valid, "zeroPos": self.zero, "multiPos": self.multi, "repeats": self.repeats, "afterEnd": self.after_end})
    }
}

pub struct Built {
    pub q: sq::Q,
    pub p: usize,
    pub a: f64,
    pub r: f64,
    pub pairs: usize,
}

pub struct Ls {
    pub route: Vec<usize>,
    pub v: f64,
    pub moves: usize,
    pub evals: u64,
}

impl Inst {
    pub fn new(lam: f64, y: Vec<f64>, clk: Vec<f64>, cleared: &[Vec<u32>], n_chests: usize, tau: Vec<f64>, tau_in: Vec<f64>, tau_out: Vec<f64>, tau_ee: f64) -> Inst {
        let n = y.len();
        let w: Vec<f64> = (0..n).map(|i| y[i] - lam * clk[i]).collect();
        let mut by_chest: Vec<Vec<u32>> = vec![Vec::new(); n_chests];
        for (i, cl) in cleared.iter().enumerate() {
            for &c in cl {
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
        Inst { n, lam, y, clk, w, o, tau, tau_in, tau_out, tau_ee }
    }

    pub fn model_value(&self, route: &[usize]) -> (f64, f64, f64) {
        let n = self.n;
        if route.is_empty() {
            return (-self.lam * self.tau_ee, 0.0, self.tau_ee);
        }
        let mut v = 0.0;
        let mut y = 0.0;
        let mut clicks = 0.0;
        for (a, &i) in route.iter().enumerate() {
            v += self.w[i];
            y += self.y[i];
            clicks += self.clk[i];
            for &j in &route[..a] {
                v -= self.o[i * n + j];
                y -= self.o[i * n + j];
            }
        }
        let mut travel = self.tau_in[route[0]];
        for k in 1..route.len() {
            travel += self.tau[route[k - 1] * n + route[k]];
        }
        travel += self.tau_out[route[route.len() - 1]];
        v -= self.lam * travel;
        (v, y, clicks + travel)
    }

    pub fn build(&self, p: usize, a_scale: f64, r_scale: f64) -> Built {
        let n = self.n;
        let m = n + 1;
        let wmax = self.w.iter().cloned().fold(f64::MIN, f64::max);
        let a = a_scale * wmax;
        let rr = r_scale * a;
        let lam = self.lam;
        let spin = |pos: usize, i: usize| pos * m + i;
        let mut w = vec![0f64; p * m];
        for pos in 0..p {
            w[spin(pos, 0)] = a;
            if pos == 0 {
                w[spin(pos, 0)] -= lam * self.tau_ee;
            }
            for r in 0..n {
                let mut v = a + self.w[r];
                if pos == 0 {
                    v -= lam * self.tau_in[r];
                }
                if pos == p - 1 {
                    v -= lam * self.tau_out[r];
                }
                w[spin(pos, r + 1)] = v;
            }
        }
        let mut pairs: HashMap<u64, f64> = HashMap::new();
        let mut add = |k1: usize, k2: usize, v: f64| {
            let (lo, hi) = if k1 < k2 { (k1, k2) } else { (k2, k1) };
            *pairs.entry(((lo as u64) << 32) | hi as u64).or_insert(0.0) += v;
        };
        for pos in 0..p {
            for i in 0..m {
                for j in (i + 1)..m {
                    add(spin(pos, i), spin(pos, j), 2.0 * a);
                }
            }
        }
        for r in 0..n {
            for s in (r + 1)..n {
                let ov = self.o[r * n + s];
                if ov != 0.0 {
                    for p1 in 0..p {
                        for p2 in 0..p {
                            add(spin(p1, r + 1), spin(p2, s + 1), ov);
                        }
                    }
                }
            }
        }
        for r in 0..n {
            for p1 in 0..p {
                for p2 in (p1 + 1)..p {
                    add(spin(p1, r + 1), spin(p2, r + 1), self.y[r] + a);
                }
            }
        }
        for pos in 0..p.saturating_sub(1) {
            for r in 0..n {
                for s in 0..n {
                    if r != s {
                        add(spin(pos, r + 1), spin(pos + 1, s + 1), lam * self.tau[r * n + s]);
                    }
                }
                add(spin(pos, r + 1), spin(pos + 1, 0), lam * self.tau_out[r]);
                add(spin(pos, 0), spin(pos + 1, r + 1), rr);
            }
        }
        pairs.retain(|_, v| *v != 0.0);
        let np = pairs.len();
        Built { q: sq::Q::from_pairs(w, &pairs), p, a, r: rr, pairs: np }
    }

    pub fn encode(&self, route: &[usize], p: usize) -> Vec<bool> {
        let m = self.n + 1;
        let mut x = vec![false; p * m];
        for pos in 0..p {
            match route.get(pos) {
                Some(&r) => x[pos * m + r + 1] = true,
                None => x[pos * m] = true,
            }
        }
        x
    }

    pub fn decode(&self, x: &[bool], p: usize) -> Vec<usize> {
        let n = self.n;
        let m = n + 1;
        let mut used = vec![false; n];
        let mut route: Vec<usize> = Vec::new();
        for pos in 0..p {
            let mut best: Option<(usize, f64)> = None;
            for r in 0..n {
                if !x[pos * m + r + 1] || used[r] {
                    continue;
                }
                let tr = match route.last() {
                    None => self.tau_in[r],
                    Some(&q) => self.tau[q * n + r],
                };
                let sc = self.w[r] - self.lam * tr;
                if best.map_or(true, |(_, b)| sc > b) {
                    best = Some((r, sc));
                }
            }
            if let Some((r, _)) = best {
                used[r] = true;
                route.push(r);
            }
        }
        route
    }

    pub fn stats(&self, x: &[bool], p: usize) -> EncStats {
        let n = self.n;
        let m = n + 1;
        let mut s = EncStats::default();
        let mut seen = vec![0usize; n];
        let mut first_end: Option<usize> = None;
        for pos in 0..p {
            let on = (0..m).filter(|&i| x[pos * m + i]).count();
            if on == 0 {
                s.zero += 1;
            } else if on > 1 {
                s.multi += 1;
            }
            if x[pos * m] && first_end.is_none() {
                first_end = Some(pos);
            }
            for r in 0..n {
                if x[pos * m + r + 1] {
                    seen[r] += 1;
                    if first_end.map_or(false, |e| pos > e) {
                        s.after_end += 1;
                    }
                }
            }
        }
        s.repeats = seen.iter().map(|&c| c.saturating_sub(1)).sum();
        s.valid = s.zero == 0 && s.multi == 0 && s.repeats == 0 && s.after_end == 0;
        s
    }

    pub fn local_search(&self, start: &[usize], p: usize) -> Ls {
        let n = self.n;
        let mut cur: Vec<usize> = start.to_vec();
        if cur.len() > p {
            eprintln!("[pointbench] ERROR position-spin local search: start route has {} stops, more than {}; cut to {}", cur.len(), p, p);
            cur.truncate(p);
        }
        let mut v = self.model_value(&cur).0;
        let mut moves = 0usize;
        let mut evals = 0u64;
        let mut cand: Vec<usize> = Vec::with_capacity(p + 1);
        loop {
            let mut best: Option<(Vec<usize>, f64)> = None;
            let mut bv = v + 1e-9;
            let len = cur.len();
            let mut used = vec![false; n];
            for &c in &cur {
                used[c] = true;
            }
            let consider = |cand: &Vec<usize>, best: &mut Option<(Vec<usize>, f64)>, bv: &mut f64, evals: &mut u64| {
                let cv = self.model_value(cand).0;
                *evals += 1;
                if cv > *bv {
                    *bv = cv;
                    *best = Some((cand.clone(), cv));
                }
            };
            if len < p {
                for k in 0..n {
                    if used[k] {
                        continue;
                    }
                    for at in 0..=len {
                        cand.clear();
                        cand.extend_from_slice(&cur[..at]);
                        cand.push(k);
                        cand.extend_from_slice(&cur[at..]);
                        consider(&cand, &mut best, &mut bv, &mut evals);
                    }
                }
            }
            for j in 0..len {
                cand.clear();
                cand.extend_from_slice(&cur[..j]);
                cand.extend_from_slice(&cur[j + 1..]);
                consider(&cand, &mut best, &mut bv, &mut evals);
            }
            for j in 0..len {
                for to in 0..len {
                    if to == j {
                        continue;
                    }
                    cand.clear();
                    cand.extend_from_slice(&cur[..j]);
                    cand.extend_from_slice(&cur[j + 1..]);
                    cand.insert(to, cur[j]);
                    consider(&cand, &mut best, &mut bv, &mut evals);
                }
            }
            for j in 0..len {
                for k in (j + 1)..len {
                    cand.clear();
                    cand.extend_from_slice(&cur);
                    cand.swap(j, k);
                    consider(&cand, &mut best, &mut bv, &mut evals);
                }
            }
            for j in 0..len {
                for k in (j + 2)..len {
                    cand.clear();
                    cand.extend_from_slice(&cur);
                    cand[j..=k].reverse();
                    consider(&cand, &mut best, &mut bv, &mut evals);
                }
            }
            match best {
                None => break,
                Some((route, cv)) => {
                    cur = route;
                    v = cv;
                    moves += 1;
                }
            }
        }
        Ls { route: cur, v, moves, evals }
    }

    #[inline]
    fn leg(&self, a: usize, b: usize) -> f64 {
        match (a == END, b == END) {
            (true, true) => self.tau_ee,
            (true, false) => self.tau_in[b],
            (false, true) => self.tau_out[a],
            (false, false) => self.tau[a * self.n + b],
        }
    }

    pub fn local_search_fast(&self, start: &[usize], p: usize) -> Ls {
        self.local_search_fast_stats(start, p).0
    }

    pub fn local_search_fast_stats(&self, start: &[usize], p: usize) -> (Ls, LsStats) {
        let n = self.n;
        let lam = self.lam;
        let mut cur: Vec<usize> = start.to_vec();
        if cur.len() > p {
            eprintln!("[pointbench] ERROR position-spin local search: start route has {} stops, more than {}; cut to {}", cur.len(), p, p);
            cur.truncate(p);
        }
        let mut v = self.model_value(&cur).0;
        let mut moves = 0usize;
        let mut evals = 0u64;
        let mut stats = LsStats::default();
        let wabs = self.w.iter().fold(0f64, |m, x| m.max(x.abs()));
        let tmax = self.tau.iter().chain(self.tau_in.iter()).chain(self.tau_out.iter()).fold(self.tau_ee.abs(), |m, x| m.max(x.abs()));
        let mut ov = vec![0f64; n];
        let mut used = vec![false; n];
        let mut fw: Vec<f64> = Vec::new();
        let mut bw: Vec<f64> = Vec::new();
        let mut cands: Vec<(f64, Mv)> = Vec::new();
        let mut cand: Vec<usize> = Vec::with_capacity(p + 1);
        loop {
            let len = cur.len();
            for x in ov.iter_mut() {
                *x = 0.0;
            }
            for u in used.iter_mut() {
                *u = false;
            }
            for &c in &cur {
                used[c] = true;
                let row = &self.o[c * n..(c + 1) * n];
                for x in 0..n {
                    ov[x] += row[x];
                }
            }
            fw.clear();
            bw.clear();
            fw.push(0.0);
            bw.push(0.0);
            for k in 1..len {
                fw.push(fw[k - 1] + self.tau[cur[k - 1] * n + cur[k]]);
                bw.push(bw[k - 1] + self.tau[cur[k] * n + cur[k - 1]]);
            }
            let left = |i: usize| if i == 0 { END } else { cur[i - 1] };
            let right = |i: usize| if i + 1 >= len { END } else { cur[i + 1] };
            cands.clear();
            let mut best_d = f64::NEG_INFINITY;
            let mut push = |d: f64, m: Mv, cands: &mut Vec<(f64, Mv)>| {
                if d > best_d {
                    best_d = d;
                }
                cands.push((d, m));
            };
            if len < p {
                for k in 0..n {
                    if used[k] {
                        continue;
                    }
                    let base = self.w[k] - ov[k];
                    for at in 0..=len {
                        let l = if at == 0 { END } else { cur[at - 1] };
                        let r = if at == len { END } else { cur[at] };
                        let d = base - lam * (self.leg(l, k) + self.leg(k, r) - self.leg(l, r));
                        push(d, Mv::Ins(k as u32, at as u32), &mut cands);
                    }
                }
            }
            for j in 0..len {
                let c = cur[j];
                let (l, r) = (left(j), right(j));
                let d = -self.w[c] + ov[c] - lam * (self.leg(l, r) - self.leg(l, c) - self.leg(c, r));
                push(d, Mv::Rem(j as u32), &mut cands);
            }
            for j in 0..len {
                let c = cur[j];
                let (lj, rj) = (left(j), right(j));
                let rem = self.leg(lj, rj) - self.leg(lj, c) - self.leg(c, rj);
                let red = |i: usize| if i < j { cur[i] } else { cur[i + 1] };
                for to in 0..len {
                    if to == j {
                        continue;
                    }
                    let l = if to == 0 { END } else { red(to - 1) };
                    let r = if to == len - 1 { END } else { red(to) };
                    let ins = self.leg(l, c) + self.leg(c, r) - self.leg(l, r);
                    push(-lam * (rem + ins), Mv::Mov(j as u32, to as u32), &mut cands);
                }
            }
            for j in 0..len {
                for k in (j + 1)..len {
                    let (a, b) = (cur[j], cur[k]);
                    let (lj, rk) = (left(j), right(k));
                    let dt = if k == j + 1 {
                        (self.leg(lj, b) + self.leg(b, a) + self.leg(a, rk)) - (self.leg(lj, a) + self.leg(a, b) + self.leg(b, rk))
                    } else {
                        let (rj, lk) = (cur[j + 1], cur[k - 1]);
                        (self.leg(lj, b) + self.leg(b, rj) + self.leg(lk, a) + self.leg(a, rk)) - (self.leg(lj, a) + self.leg(a, rj) + self.leg(lk, b) + self.leg(b, rk))
                    };
                    push(-lam * dt, Mv::Swp(j as u32, k as u32), &mut cands);
                }
            }
            for j in 0..len {
                for k in (j + 2)..len {
                    let (lj, rk) = (left(j), right(k));
                    let old = self.leg(lj, cur[j]) + (fw[k] - fw[j]) + self.leg(cur[k], rk);
                    let new = self.leg(lj, cur[k]) + (bw[k] - bw[j]) + self.leg(cur[j], rk);
                    push(-lam * (new - old), Mv::Rev(j as u32, k as u32), &mut cands);
                }
            }
            evals += cands.len() as u64;
            if cands.is_empty() {
                break;
            }
            let route_w: f64 = cur.iter().map(|&c| self.w[c].abs()).sum();
            let route_o: f64 = cur.iter().map(|&c| ov[c]).sum();
            let ovmax = ov.iter().fold(0f64, |m, x| m.max(*x));
            let scale = 1.0 + v.abs() + route_w + route_o + wabs + ovmax + lam * (len as f64 + 2.0) * tmax;
            let tol = 1e-13 * ((len + 4) * (len + 4)) as f64 * scale;
            if best_d < 1e-9 - tol {
                break;
            }
            let mut best: Option<(Vec<usize>, f64)> = None;
            let mut bv = v + 1e-9;
            let mut near = 0usize;
            for &(d, m) in cands.iter() {
                if d < best_d - tol {
                    continue;
                }
                near += 1;
                cand.clear();
                match m {
                    Mv::Ins(k, at) => {
                        let at = at as usize;
                        cand.extend_from_slice(&cur[..at]);
                        cand.push(k as usize);
                        cand.extend_from_slice(&cur[at..]);
                    }
                    Mv::Rem(j) => {
                        let j = j as usize;
                        cand.extend_from_slice(&cur[..j]);
                        cand.extend_from_slice(&cur[j + 1..]);
                    }
                    Mv::Mov(j, to) => {
                        let (j, to) = (j as usize, to as usize);
                        cand.extend_from_slice(&cur[..j]);
                        cand.extend_from_slice(&cur[j + 1..]);
                        cand.insert(to, cur[j]);
                    }
                    Mv::Swp(j, k) => {
                        cand.extend_from_slice(&cur);
                        cand.swap(j as usize, k as usize);
                    }
                    Mv::Rev(j, k) => {
                        cand.extend_from_slice(&cur);
                        cand[j as usize..=k as usize].reverse();
                    }
                }
                let cv = self.model_value(&cand).0;
                stats.exact += 1;
                if cv > bv {
                    bv = cv;
                    best = Some((cand.clone(), cv));
                }
            }
            stats.near_max = stats.near_max.max(near);
            match best {
                None => break,
                Some((route, cv)) => {
                    cur = route;
                    v = cv;
                    moves += 1;
                }
            }
        }
        (Ls { route: cur, v, moves, evals }, stats)
    }
}

impl Inst {
    pub fn anneal(&self, start: &[usize], p: usize, steps: usize, t0: f64, t1: f64, rng: &mut sq::Rng) -> Ls {
        self.anneal_stats(start, p, steps, t0, t1, rng, false).0
    }

    #[allow(clippy::too_many_arguments)]
    pub fn anneal_stats(&self, start: &[usize], p: usize, steps: usize, t0: f64, t1: f64, rng: &mut sq::Rng, check: bool) -> (Ls, AnnealStats) {
        let clock = std::time::Instant::now();
        let n = self.n;
        let lam = self.lam;
        let mut st = AnnealStats { steps: steps as u64, ..Default::default() };
        let mut cur: Vec<usize> = start.to_vec();
        if cur.len() > p {
            eprintln!("[pointbench] ERROR position-spin anneal: start route has {} stops, more than {}; cut to {}", cur.len(), p, p);
            cur.truncate(p);
        }
        let zero_t = !(t0 > 0.0 && t1 > 0.0 && t0.is_finite() && t1.is_finite());
        if zero_t {
            eprintln!("[pointbench] ERROR position-spin anneal: temperatures {} and {} are not both positive and finite; only moves with dV >= 0 are accepted", t0, t1);
        }
        let ln_ratio = if zero_t { 0.0 } else { (t1 / t0).ln() };
        let mut used = vec![false; n];
        for &c in &cur {
            used[c] = true;
        }
        let mut unused: Vec<usize> = (0..n).filter(|&k| !used[k]).collect();
        let mut upos = vec![usize::MAX; n];
        for (i, &k) in unused.iter().enumerate() {
            upos[k] = i;
        }
        let mut ov = vec![0f64; n];
        for &c in &cur {
            let row = &self.o[c * n..(c + 1) * n];
            for x in 0..n {
                ov[x] += row[x];
            }
        }
        let v0 = self.model_value(&cur).0;
        let mut cur_v = v0;
        let mut best = cur.clone();
        let mut best_v = v0;
        let mut exact_cur = v0;
        let mut trial: Vec<usize> = Vec::with_capacity(p + 1);
        for i in 0..steps {
            let len = cur.len();
            let u = rng.unit();
            let ty = if u < 0.30 {
                0
            } else if u < 0.45 {
                1
            } else if u < 0.65 {
                2
            } else if u < 0.85 {
                3
            } else {
                4
            };
            st.tried[ty] += 1;
            let left = |j: usize| if j == 0 { END } else { cur[j - 1] };
            let right = |j: usize| if j + 1 >= len { END } else { cur[j + 1] };
            let prop: Option<(Mv, f64)> = match ty {
                0 if len < p && !unused.is_empty() => {
                    let k = unused[rng.below(unused.len())];
                    let at = rng.below(len + 1);
                    let l = if at == 0 { END } else { cur[at - 1] };
                    let r = if at == len { END } else { cur[at] };
                    Some((Mv::Ins(k as u32, at as u32), self.w[k] - ov[k] - lam * (self.leg(l, k) + self.leg(k, r) - self.leg(l, r))))
                }
                1 if len >= 1 => {
                    let j = rng.below(len);
                    let c = cur[j];
                    let (l, r) = (left(j), right(j));
                    Some((Mv::Rem(j as u32), -self.w[c] + ov[c] - lam * (self.leg(l, r) - self.leg(l, c) - self.leg(c, r))))
                }
                2 if len >= 2 => {
                    let j = rng.below(len);
                    let mut to = rng.below(len - 1);
                    if to >= j {
                        to += 1;
                    }
                    let c = cur[j];
                    let (lj, rj) = (left(j), right(j));
                    let rem = self.leg(lj, rj) - self.leg(lj, c) - self.leg(c, rj);
                    let red = |q: usize| if q < j { cur[q] } else { cur[q + 1] };
                    let l = if to == 0 { END } else { red(to - 1) };
                    let r = if to == len - 1 { END } else { red(to) };
                    let ins = self.leg(l, c) + self.leg(c, r) - self.leg(l, r);
                    Some((Mv::Mov(j as u32, to as u32), -lam * (rem + ins)))
                }
                3 | 4 if len >= 2 => {
                    let a = rng.below(len);
                    let mut b = rng.below(len - 1);
                    if b >= a {
                        b += 1;
                    }
                    let (j, k) = (a.min(b), a.max(b));
                    let (lj, rk) = (left(j), right(k));
                    let (cj, ck) = (cur[j], cur[k]);
                    if ty == 3 {
                        let dt = if k == j + 1 {
                            (self.leg(lj, ck) + self.leg(ck, cj) + self.leg(cj, rk)) - (self.leg(lj, cj) + self.leg(cj, ck) + self.leg(ck, rk))
                        } else {
                            let (rj, lk) = (cur[j + 1], cur[k - 1]);
                            (self.leg(lj, ck) + self.leg(ck, rj) + self.leg(lk, cj) + self.leg(cj, rk)) - (self.leg(lj, cj) + self.leg(cj, rj) + self.leg(lk, ck) + self.leg(ck, rk))
                        };
                        Some((Mv::Swp(j as u32, k as u32), -lam * dt))
                    } else {
                        let mut fwd = 0.0;
                        let mut bwd = 0.0;
                        for m in j..k {
                            fwd += self.tau[cur[m] * n + cur[m + 1]];
                            bwd += self.tau[cur[m + 1] * n + cur[m]];
                        }
                        let old = self.leg(lj, cj) + fwd + self.leg(ck, rk);
                        let new = self.leg(lj, ck) + bwd + self.leg(cj, rk);
                        Some((Mv::Rev(j as u32, k as u32), -lam * (new - old)))
                    }
                }
                _ => None,
            };
            let (m, dv) = match prop {
                Some(x) => x,
                None => {
                    st.impossible += 1;
                    continue;
                }
            };
            let mut exact_new = 0.0;
            if check {
                trial.clear();
                trial.extend_from_slice(&cur);
                apply_move(&mut trial, m);
                exact_new = self.model_value(&trial).0;
                st.checked[ty] += 1;
                st.max_err = st.max_err.max((dv - (exact_new - exact_cur)).abs());
            }
            let accept = dv >= 0.0 || (!zero_t && rng.unit() < (dv / (t0 * (i as f64 * ln_ratio / steps as f64).exp())).exp());
            if !accept {
                continue;
            }
            match m {
                Mv::Ins(k, _) => {
                    let k = k as usize;
                    used[k] = true;
                    let at = upos[k];
                    unused.swap_remove(at);
                    if at < unused.len() {
                        upos[unused[at]] = at;
                    }
                    upos[k] = usize::MAX;
                    let row = &self.o[k * n..(k + 1) * n];
                    for x in 0..n {
                        ov[x] += row[x];
                    }
                }
                Mv::Rem(j) => {
                    let c = cur[j as usize];
                    used[c] = false;
                    upos[c] = unused.len();
                    unused.push(c);
                    let row = &self.o[c * n..(c + 1) * n];
                    for x in 0..n {
                        ov[x] -= row[x];
                    }
                }
                _ => {}
            }
            apply_move(&mut cur, m);
            cur_v += dv;
            st.accepted += 1;
            st.acc[ty] += 1;
            if check {
                if exact_new - exact_cur < -1e-9 {
                    st.worse_accepted += 1;
                }
                exact_cur = exact_new;
            }
            if st.accepted % 1024 == 0 {
                cur_v = self.model_value(&cur).0;
            }
            if cur_v > best_v {
                let e = self.model_value(&cur).0;
                cur_v = e;
                if e > best_v {
                    best_v = e;
                    best.clear();
                    best.extend_from_slice(&cur);
                    st.best_step = i as u64;
                }
            }
        }
        let v = self.model_value(&best).0;
        st.secs = clock.elapsed().as_secs_f64();
        (Ls { route: best, v, moves: st.accepted as usize, evals: steps as u64 }, st)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn anneal_batch(&self, p: usize, steps: usize, t0: f64, t1: f64, key: &str, seed: u64, replicas: usize, threads: usize) -> Vec<Ls> {
        self.anneal_batch_stats(p, steps, t0, t1, key, seed, replicas, threads).into_iter().map(|(l, _)| l).collect()
    }

    #[allow(clippy::too_many_arguments)]
    pub fn anneal_batch_stats(&self, p: usize, steps: usize, t0: f64, t1: f64, key: &str, seed: u64, replicas: usize, threads: usize) -> Vec<(Ls, AnnealStats)> {
        let next = std::sync::atomic::AtomicUsize::new(0);
        let out: std::sync::Mutex<Vec<Option<(Ls, AnnealStats)>>> = std::sync::Mutex::new((0..replicas).map(|_| None).collect());
        let nthreads = threads.max(1).min(replicas.max(1));
        let full_start = std::env::var("PSA_START").map(|v| v == "full").unwrap_or(false);
        std::thread::scope(|s| {
            for _ in 0..nthreads {
                s.spawn(|| loop {
                    let r = next.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    if r >= replicas {
                        break;
                    }
                    let mut rng = sq::Rng::new(key, psb_solver::replica_salt(seed, r));
                    let start: Vec<usize> = if full_start {
                        let mut idx: Vec<usize> = (0..self.n).collect();
                        for i in (1..idx.len()).rev() {
                            let j = rng.below(i + 1);
                            idx.swap(i, j);
                        }
                        idx.truncate(p.min(self.n));
                        idx
                    } else {
                        Vec::new()
                    };
                    let res = self.anneal_stats(&start, p, steps, t0, t1, &mut rng, false);
                    out.lock().expect("anneal mutex")[r] = Some(res);
                });
            }
        });
        out.into_inner().expect("anneal mutex").into_iter().map(|x| x.expect("every chain ran")).collect()
    }
}

fn apply_move(route: &mut Vec<usize>, m: Mv) {
    match m {
        Mv::Ins(k, at) => route.insert(at as usize, k as usize),
        Mv::Rem(j) => {
            route.remove(j as usize);
        }
        Mv::Mov(j, to) => {
            let c = route.remove(j as usize);
            route.insert(to as usize, c);
        }
        Mv::Swp(j, k) => route.swap(j as usize, k as usize),
        Mv::Rev(j, k) => route[j as usize..=k as usize].reverse(),
    }
}

#[derive(Default, Clone, Debug)]
pub struct AnnealStats {
    pub steps: u64,
    pub accepted: u64,
    pub impossible: u64,
    pub tried: [u64; 5],
    pub acc: [u64; 5],
    pub best_step: u64,
    pub secs: f64,
    pub checked: [u64; 5],
    pub max_err: f64,
    pub worse_accepted: u64,
}

const END: usize = usize::MAX;

#[derive(Clone, Copy)]
enum Mv {
    Ins(u32, u32),
    Rem(u32),
    Mov(u32, u32),
    Swp(u32, u32),
    Rev(u32, u32),
}

#[derive(Default, Clone, Copy, Debug)]
pub struct LsStats {
    pub exact: u64,
    pub near_max: usize,
}

pub fn random_inst(rng: &mut sq::Rng, n: usize, lam: f64, tau_lo: f64, tau_hi: f64) -> Inst {
    let y: Vec<f64> = (0..n).map(|_| (5.0 + 25.0 * rng.unit()).floor()).collect();
    let clk: Vec<f64> = (0..n).map(|_| 0.05 + 0.25 * rng.unit()).collect();
    let n_chests = 40;
    let cleared: Vec<Vec<u32>> = (0..n)
        .map(|_| {
            let mut v: Vec<u32> = (0..n_chests as u32).filter(|_| rng.unit() < 0.15).collect();
            v.sort_unstable();
            v
        })
        .collect();
    let mut tr = |_: usize| tau_lo + (tau_hi - tau_lo) * rng.unit();
    let tau: Vec<f64> = (0..n * n).map(|k| if k / n == k % n { 0.0 } else { tr(k) }).collect();
    let tau_in: Vec<f64> = (0..n).map(&mut tr).collect();
    let tau_out: Vec<f64> = (0..n).map(&mut tr).collect();
    let tau_ee = tr(0);
    Inst::new(lam, y, clk, &cleared, n_chests, tau, tau_in, tau_out, tau_ee)
}

pub fn random_route(rng: &mut sq::Rng, n: usize, p: usize) -> Vec<usize> {
    let cap = p.min(n);
    let len = match rng.below(4) {
        0 => 0,
        1 => cap,
        _ => rng.below(cap + 1),
    };
    let mut pool: Vec<usize> = (0..n).collect();
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        let k = rng.below(pool.len());
        out.push(pool.swap_remove(k));
    }
    out
}

pub fn all_routes(n: usize, p: usize) -> Vec<Vec<usize>> {
    let mut out: Vec<Vec<usize>> = vec![Vec::new()];
    let mut frontier: Vec<Vec<usize>> = vec![Vec::new()];
    for _ in 0..p {
        let mut next = Vec::new();
        for r in &frontier {
            for k in 0..n {
                if !r.contains(&k) {
                    let mut e = r.clone();
                    e.push(k);
                    next.push(e);
                }
            }
        }
        out.extend(next.iter().cloned());
        frontier = next;
    }
    out
}

pub fn check_identity(inst: &Inst, b: &Built, rng: &mut sq::Rng, trials: usize) -> (f64, usize, usize) {
    let mut worst = 0f64;
    let mut decode_bad = 0usize;
    let mut routes: Vec<Vec<usize>> = vec![Vec::new(), (0..b.p.min(inst.n)).collect()];
    for _ in 0..trials {
        routes.push(random_route(rng, inst.n, b.p));
    }
    for r in &routes {
        let x = inst.encode(r, b.p);
        let qv = b.q.value(&x);
        let (v, _, _) = inst.model_value(r);
        worst = worst.max((qv - (v + b.p as f64 * b.a)).abs());
        if inst.decode(&x, b.p) != *r || !inst.stats(&x, b.p).valid {
            decode_bad += 1;
        }
    }
    (worst, decode_bad, routes.len())
}

pub fn exhaustive(inst: &Inst, b: &Built) -> (f64, bool, f64, f64, usize) {
    let ns = b.q.n;
    assert!(ns <= 24, "exhaustive check needs at most 24 spins");
    let mut best = f64::MIN;
    let mut best_invalid = f64::MIN;
    let mut x = vec![false; ns];
    let mut vals: Vec<(f64, bool)> = Vec::with_capacity(1 << ns);
    for bits in 0u32..(1u32 << ns) {
        for (i, xi) in x.iter_mut().enumerate() {
            *xi = (bits >> i) & 1 == 1;
        }
        let v = b.q.value(&x);
        let valid = inst.stats(&x, b.p).valid;
        vals.push((v, valid));
        best = best.max(v);
        if !valid {
            best_invalid = best_invalid.max(v);
        }
    }
    let all_valid = vals.iter().filter(|(v, _)| *v >= best - 1e-9).all(|(_, ok)| *ok);
    let route_best = all_routes(inst.n, b.p).iter().map(|r| inst.model_value(r).0).fold(f64::MIN, f64::max) + b.p as f64 * b.a;
    (best, all_valid, best_invalid, route_best, vals.len())
}
