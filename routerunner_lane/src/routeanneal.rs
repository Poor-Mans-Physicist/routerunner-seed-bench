use std::rc::Rc;
use std::time::Instant;

use serde_json::json;

use crate::grid::P;
use crate::planner::route::{Route, Step};
use crate::planner::Planner;

pub const MOVE_NAMES: [&str; 6] = ["drop", "insert", "move", "swap", "reverse", "change"];
const DROP: usize = 0;
const INSERT: usize = 1;
const MOVE: usize = 2;
const SWAP: usize = 3;
const REVERSE: usize = 4;
const CHANGE: usize = 5;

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

#[derive(Clone)]
pub struct AnnealCfg {
    pub t1: f64,
    pub weights: [f64; 6],
    pub ins_mean: f64,
    pub ckpts: usize,
    pub point: bool,
    pub nudge: i32,
    pub max_lanes: usize,
    pub marks: Vec<f64>,
    pub timebox: bool,
}

#[derive(Default, Clone)]
pub struct Counts {
    pub tried: [u64; 6],
    pub accepted: [u64; 6],
    pub void: [u64; 6],
    pub evals: u64,
    pub probes: u64,
    pub scans: u64,
    pub dead: u64,
    pub checks: u64,
    pub mismatch: u64,
}

pub struct Mark {
    pub at: f64,
    pub secs: f64,
    pub moves: usize,
    pub evals: u64,
    pub s: f64,
    pub y: i32,
    pub t: f64,
    pub reached: bool,
}

pub struct AnnealOut {
    pub seed_s: f64,
    pub seed_k: usize,
    pub best_s: f64,
    pub best_k: usize,
    pub best_y: i32,
    pub best_t: f64,
    pub best_len: usize,
    pub best_route: Vec<Step>,
    pub cnt: Counts,
    pub ckpts: Vec<(usize, u64, f64, f64)>,
    pub marks: Vec<Mark>,
    pub secs: f64,
    pub moves_done: usize,
}

pub struct Ctx<'a> {
    pub pl: &'a mut Planner,
    pub chk: Option<&'a mut Planner>,
    pub entrance: P,
    pub exit: P,
    pub lam: f64,
}

pub fn best_stop(prefix: &[(i32, f64)], lam: f64) -> (f64, usize) {
    let mut best = (f64::MIN, 0usize);
    for (k, (y, t)) in prefix.iter().enumerate() {
        let s = *y as f64 - lam * *t;
        if s > best.0 {
            best = (s, k);
        }
    }
    best
}

pub fn stop_json(prefix: &[(i32, f64)], lam: f64, lanes: usize) -> serde_json::Value {
    let (s, k) = best_stop(prefix, lam);
    let (y, t) = prefix[k];
    json!({"s": s, "y": y, "t": t, "k": k, "lanes": lanes})
}

pub fn step_json(s: &Step) -> serde_json::Value {
    match s {
        Step::Lane { cor, dir, entry } => json!([cor, dir, entry]),
        Step::Point { cell } => json!([cell.x, cell.y, cell.z]),
    }
}

pub fn prefix_diff(a: &[(i32, f64)], b: &[(i32, f64)]) -> usize {
    let mut n = a.len().abs_diff(b.len());
    for (x, y) in a.iter().zip(b.iter()) {
        if x.0 != y.0 || x.1.to_bits() != y.1.to_bits() {
            n += 1;
        }
    }
    n
}

pub fn per_json(a: &[u64; 6]) -> serde_json::Value {
    let mut m = serde_json::Map::new();
    for (i, nm) in MOVE_NAMES.iter().enumerate() {
        m.insert(nm.to_string(), json!(a[i]));
    }
    serde_json::Value::Object(m)
}

pub fn diag(pl: &mut Planner, entrance: P, exit: P, steps: &[Step], cap: bool) -> serde_json::Value {
    let limit = pl.room.p.max_trans_len;
    let (d, exits) = pl.route_detail(entrance, exit, steps, cap);
    json!({"steps": d.len(), "far": d.iter().filter(|x| x.far).count(), "flights": d.iter().filter(|x| x.flight).count(),
        "longTrans": d.iter().filter(|x| x.trans_len > limit).count(), "maxTrans": d.iter().map(|x| x.trans_len).fold(0.0, f64::max),
        "transSecs": d.iter().map(|x| x.t_trans).sum::<f64>(), "laneSecs": d.iter().map(|x| x.t_lane).sum::<f64>(),
        "exit": exits.last().copied().unwrap_or("none")})
}

pub fn trim(pl: &mut Planner, entrance: P, seed: &Route, lam: f64, what: &str) -> (Route, usize) {
    let (_, k) = seed.best(lam);
    let (cut, work) = pl.route_price(entrance, seed.exit, &seed.steps[..k], seed.cap);
    let pd = prefix_diff(&cut.prefix, &seed.prefix[..=k]) + work.dead;
    if pd > 0 {
        eprintln!("[routeanneal] ERROR {}: the seed cut at its stop (k {}) prices differently: {} prefix entries differ, {} dead steps", what, k, pd, work.dead);
    }
    (cut, pd)
}

fn rank_draw(rng: &mut Rng, n: usize, mean: f64) -> usize {
    let u = rng.unit();
    let r = (-(1.0 - u).ln() * mean).floor();
    if r < n as f64 {
        r as usize
    } else {
        rng.below(n)
    }
}

fn two(rng: &mut Rng, n: usize) -> (usize, usize) {
    let i = rng.below(n);
    let mut j = rng.below(n - 1);
    if j >= i {
        j += 1;
    }
    (i.min(j), i.max(j))
}

type Cands = Rc<Vec<(f64, Step)>>;

#[allow(clippy::too_many_arguments)]
fn propose(ctx: &mut Ctx, cfg: &AnnealCfg, cur: &Route, cache: &mut Vec<Option<Cands>>, pool: &[u32], mt: usize, rng: &mut Rng, cnt: &mut Counts) -> Option<(Vec<Step>, usize)> {
    let n = cur.len();
    let mut v = cur.steps.clone();
    let first;
    match mt {
        DROP => {
            if n == 0 {
                return None;
            }
            let i = rng.below(n);
            v.remove(i);
            first = i;
        }
        INSERT => {
            if n >= cfg.max_lanes {
                return None;
            }
            let p = rng.below(n + 1);
            if cache.len() <= p {
                cache.resize(p + 1, None);
            }
            if cache[p].is_none() {
                cnt.scans += 1;
                cache[p] = Some(Rc::new(ctx.pl.route_cands(&cur.snaps[p], pool)));
            }
            let cands = cache[p].clone().expect("filled above");
            if cands.is_empty() {
                return None;
            }
            let r = rank_draw(rng, cands.len(), cfg.ins_mean);
            v.insert(p, cands[r].1);
            first = p;
        }
        MOVE => {
            if n < 2 {
                return None;
            }
            let i = rng.below(n);
            let mut j = rng.below(n - 1);
            if j >= i {
                j += 1;
            }
            let s = v.remove(i);
            v.insert(j, s);
            first = i.min(j);
        }
        SWAP => {
            if n < 2 {
                return None;
            }
            let (a, b) = two(rng, n);
            v.swap(a, b);
            first = a;
        }
        REVERSE => {
            if n < 2 {
                return None;
            }
            let (a, b) = two(rng, n);
            for k in 0..=(b - a) {
                v[a + k] = ctx.pl.route_flip(cur.steps[b - k], cur.ends[b - k]);
            }
            first = a;
        }
        CHANGE if cfg.point => {
            if n == 0 {
                return None;
            }
            let i = rng.below(n);
            let cell = match v[i] {
                Step::Point { cell } => cell,
                Step::Lane { .. } => {
                    eprintln!("[routeanneal] ERROR point mode route holds a corridor step; change move skipped");
                    return None;
                }
            };
            let near = ctx.pl.route_nudges(&cur.snaps[i], cell, cfg.nudge);
            if near.is_empty() {
                return None;
            }
            v[i] = Step::Point { cell: near[rng.below(near.len())] };
            first = i;
        }
        CHANGE => {
            if n == 0 {
                return None;
            }
            let i = rng.below(n);
            let flip_first = rng.unit() < 0.5;
            let up = rng.unit() < 0.5;
            let old = v[i];
            let flipped = Some(ctx.pl.route_flip(old, cur.ends[i])).filter(|s| *s != old);
            let shifted = ctx.pl.route_shift(old, up).or_else(|| ctx.pl.route_shift(old, !up));
            let new = if flip_first { flipped.or(shifted) } else { shifted.or(flipped) };
            v[i] = new?;
            first = i;
        }
        _ => unreachable!("move type {}", mt),
    }
    if v == cur.steps {
        return None;
    }
    Some((v, first))
}

#[allow(clippy::too_many_arguments)]
pub fn anneal(ctx: &mut Ctx, cfg: &AnnealCfg, key: &str, label: &str, seed: &Route, pool: &[u32], t0: f64, moves: usize, rng: &mut Rng) -> AnnealOut {
    let lam = ctx.lam;
    let mut cur = seed.clone();
    let (mut cur_s, _) = cur.best(lam);
    let (seed_s, seed_k) = cur.best(lam);
    let mut best_s = seed_s;
    let mut best_k = seed_k;
    let mut best_yt = cur.prefix[seed_k];
    let mut best_len = cur.len();
    let mut best_route: Vec<Step> = cur.steps[..seed_k].to_vec();
    let mut cnt = Counts::default();
    let mut cache: Vec<Option<Cands>> = Vec::new();
    let wsum: f64 = cfg.weights.iter().sum();
    let mut ck_at: Vec<usize> = (1..=cfg.ckpts).map(|i| (moves * i + cfg.ckpts / 2) / cfg.ckpts).filter(|m| *m > 0).collect();
    ck_at.dedup();
    let mut ck_next = 0usize;
    let mut ckpts: Vec<(usize, u64, f64, f64)> = vec![(0, 0, 0.0, best_s)];
    let mut marks: Vec<Mark> = Vec::new();
    let timebox = if cfg.timebox && (t0 > 0.0 || cfg.marks.is_empty()) {
        eprintln!("[routeanneal] ERROR room {} start {}: the time box needs T0 = 0 and at least one mark (T0 {}, {} marks); this run stops at the move budget",
            key, label, t0, cfg.marks.len());
        false
    } else {
        cfg.timebox
    };
    let mut moves_done = moves;
    let t_run = Instant::now();
    for it in 0..moves {
        let temp = if t0 > 0.0 { t0 * (cfg.t1 / t0).powf(it as f64 / moves.max(1) as f64) } else { 0.0 };
        let mut u = rng.unit() * wsum;
        let mut mt = 0usize;
        while mt < 5 && u >= cfg.weights[mt] {
            u -= cfg.weights[mt];
            mt += 1;
        }
        cnt.tried[mt] += 1;
        match propose(ctx, cfg, &cur, &mut cache, pool, mt, rng, &mut cnt) {
            None => cnt.void[mt] += 1,
            Some((v, first)) => {
                let tail = ctx.pl.route_tail(&cur, first, &v[first..]);
                cnt.evals += tail.evals;
                cnt.probes += tail.probes;
                let (s_new, k_new) = cur.best_with(&tail, lam);
                if let Some(chk) = ctx.chk.as_deref_mut() {
                    cnt.checks += 1;
                    let (full, _) = chk.route_price(ctx.entrance, ctx.exit, &v, cur.cap);
                    let (s_full, _) = full.best(lam);
                    let inc_steps: Vec<Step> = cur.steps[..first].iter().chain(tail.steps.iter()).cloned().collect();
                    let inc_prefix: Vec<(i32, f64)> = cur.prefix[..=first].iter().chain(tail.prefix.iter()).cloned().collect();
                    let pd = prefix_diff(&full.prefix, &inc_prefix);
                    if full.steps != inc_steps || pd > 0 || s_full.to_bits() != s_new.to_bits() {
                        cnt.mismatch += 1;
                        if cnt.mismatch <= 5 {
                            eprintln!("[routeanneal] ERROR room {} start {} T0 {} move {} ({}): incremental pricing differs from a fresh pricing: steps {} vs {}, {} prefix entries differ, S {} vs {}",
                                key, label, t0, it, MOVE_NAMES[mt], inc_steps.len(), full.steps.len(), pd, s_new, s_full);
                        }
                    }
                }
                let d = s_new - cur_s;
                let accept = d >= 0.0 || (temp > 0.0 && rng.unit() < (d / temp).exp());
                if accept {
                    cnt.accepted[mt] += 1;
                    cnt.dead += tail.dead as u64;
                    cur.splice(tail);
                    cache.truncate(first + 1);
                    cur_s = s_new;
                    if cur_s > best_s {
                        best_s = cur_s;
                        best_k = k_new;
                        best_yt = cur.prefix[k_new];
                        best_len = cur.len();
                        best_route = cur.steps[..k_new].to_vec();
                    }
                }
            }
        }
        while ck_next < ck_at.len() && ck_at[ck_next] == it + 1 {
            ckpts.push((it + 1, cnt.evals, t_run.elapsed().as_secs_f64(), best_s));
            ck_next += 1;
        }
        if marks.len() < cfg.marks.len() {
            let now = t_run.elapsed().as_secs_f64();
            while marks.len() < cfg.marks.len() && now >= cfg.marks[marks.len()] {
                marks.push(Mark { at: cfg.marks[marks.len()], secs: now, moves: it + 1, evals: cnt.evals, s: best_s, y: best_yt.0, t: best_yt.1, reached: true });
            }
        }
        if timebox && marks.len() == cfg.marks.len() {
            moves_done = it + 1;
            break;
        }
    }
    let secs = t_run.elapsed().as_secs_f64();
    while marks.len() < cfg.marks.len() {
        marks.push(Mark { at: cfg.marks[marks.len()], secs, moves, evals: cnt.evals, s: best_s, y: best_yt.0, t: best_yt.1, reached: false });
    }
    AnnealOut { seed_s, seed_k, best_s, best_k, best_y: best_yt.0, best_t: best_yt.1, best_len, best_route, cnt, ckpts, marks, secs, moves_done }
}
