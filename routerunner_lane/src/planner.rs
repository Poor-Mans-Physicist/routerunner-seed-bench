use std::collections::HashMap;
use std::sync::Arc as Rc;

use crate::chain::{floor_div, Buckets, ChainModel, ChainScratch};
use crate::grid::{
    self, astar, bit, dist, flight, hdist, hypot2, los_clear, search, standable, standable_p, walk_length,
    FlightScratch, Scratch, SolidGrid, DISCOUNT_FLOOR, P,
};
use crate::jcompat::{dcmp, java_hashmap_order, jround};
use crate::model::{
    LegTimeModel, S_ABOVE, S_BEHIND, S_BELOW, S_BURST, S_CLICK, S_DROP_BIG, S_DROP_SMALL, S_REACH, S_ROOM_FIXED,
    S_RUN_MID, S_RUN_OPEN, S_RUN_TIGHT, S_SIDE, S_SIZE, S_T120, S_T20, S_T60, S_TA, S_TA_CLR, S_TURN_CLR, S_UP1,
    S_UP_SHAFT, S_WIDE,
};

pub mod prof {
    pub const NAMES: [&str; 20] = [
        "cand_scan", "cand_sort", "cand_rescore", "cand_far", "evaluate", "eval_astar", "eval_flight", "eval_sweep_shape",
        "exit_probe", "heat", "eval_trunc", "opportunity", "plan_total", "reach_comp", "final_exit", "astar_expansions", "astar_toolong", "astar_ok", "exit_flight", "exit_takeoff",
    ];
    #[cfg(feature = "prof")]
    thread_local! {
        pub static ACC: std::cell::RefCell<[(f64, u64); 20]> = std::cell::RefCell::new([(0.0, 0); 20]);
    }
    #[cfg(feature = "prof")]
    #[inline]
    pub fn add(slot: usize, secs: f64) {
        ACC.with(|a| {
            let mut a = a.borrow_mut();
            a[slot].0 += secs;
            a[slot].1 += 1;
        });
    }
    #[cfg(feature = "prof")]
    pub fn take() -> [(f64, u64); 20] {
        let mut v = ACC.with(|a| std::mem::replace(&mut *a.borrow_mut(), [(0.0, 0); 20]));
        v[15] = (0.0, crate::grid::ASTAR_EXP.with(|c| c.replace(0)));
        v
    }
    #[cfg(not(feature = "prof"))]
    pub fn take() -> [(f64, u64); 20] {
        [(0.0, 0); 20]
    }
}

macro_rules! timed {
    ($slot:expr, $e:expr) => {{
        #[cfg(feature = "prof")]
        let __t = std::time::Instant::now();
        let __r = $e;
        #[cfg(feature = "prof")]
        prof::add($slot, __t.elapsed().as_secs_f64());
        __r
    }};
}

pub const SHAPE_NO_TRIG: f64 = 1e9;

#[derive(Clone)]
pub struct Params {
    pub break_reach: f64,
    pub headings: i32,
    pub seed_spacing: i32,
    pub min_lane_len: i32,
    pub min_lane_clr: i32,
    pub max_step_up: i32,
    pub max_drop: i32,
    pub entry_spacing: i32,
    pub proxy_top_k: i32,
    pub beam_width: i32,
    pub lookahead: bool,
    pub turn_cap: f64,
    pub merge_trans: f64,
    pub max_run_len: f64,
    pub strand_penalty_s: f64,
    pub opportunity_floor: f64,
    pub exit_weight: f64,
    pub max_trans_len: f64,
    pub bail_floor: f64,
    pub far_tries: i32,
    pub far_ok: i32,
    pub bail_aggression: f64,
    pub turnaround_deg: f64,
    pub turnaround_penalty_s: f64,
    pub allow_fly: bool,
    pub fly_penalty_s: f64,
    pub sweep_gain: f64,
    pub time_scale: f64,
    pub point_mode: bool,
    pub ghost_noise: f64,
    pub seed: i64,
    pub max_lanes: i32,
    pub trigger_s: f64,
}

impl Default for Params {
    fn default() -> Params {
        Params {
            break_reach: 4.5,
            headings: 16,
            seed_spacing: 2,
            min_lane_len: 8,
            min_lane_clr: 2,
            max_step_up: 1,
            max_drop: 3,
            entry_spacing: 3,
            proxy_top_k: 12,
            beam_width: 4,
            lookahead: true,
            turn_cap: 80.0,
            merge_trans: 4.0,
            max_run_len: 40.0,
            strand_penalty_s: 1.5,
            opportunity_floor: 0.0,
            exit_weight: 1.0,
            max_trans_len: 60.0,
            bail_floor: 0.0,
            far_tries: 4,
            far_ok: 2,
            bail_aggression: 0.12,
            turnaround_deg: 120.0,
            turnaround_penalty_s: 0.4,
            allow_fly: true,
            fly_penalty_s: 1.0,
            sweep_gain: 0.4,
            time_scale: 1.39,
            point_mode: false,
            ghost_noise: 0.0,
            seed: 0,
            max_lanes: 60,
            trigger_s: 0.3,
        }
    }
}

#[derive(Clone)]
pub struct Trigger {
    pub cell: P,
    pub chest: u32,
    pub cleared: Vec<u32>,
}

#[derive(Clone)]
pub struct Lane {
    pub cells: Vec<P>,
    pub dir: [f64; 2],
    pub trans: Vec<P>,
    pub yield_: i32,
    pub yield_trans: i32,
    pub t_trans: f64,
    pub t_lane: f64,
    pub rate: f64,
    pub align: f64,
    pub rate_x: f64,
    pub d_exit: f64,
    pub end: P,
    pub remaining: Vec<bool>,
    pub triggers: Vec<Trigger>,
    pub trans_triggers: Vec<Trigger>,
    pub end_heading: [f64; 2],
    pub end_burst: i32,
    pub t_start: f64,
    pub run: usize,
    pub t_pen: f64,
    pub end_back: Vec<P>,
    pub end_since_trig: f64,
    pub cor: i32,
    pub cand_dir: u8,
    pub cand_entry: u32,
}

#[derive(Default)]
pub struct Plan {
    pub lanes: Vec<Lane>,
    pub runs: Vec<Vec<usize>>,
    pub heat: Vec<Vec<(u32, usize)>>,
    pub t_total: f64,
    pub t_exit: f64,
    pub bail: f64,
    pub opportunity: f64,
    pub yield_total: i32,
    pub cover: f64,
    pub exit_path: Option<Vec<P>>,
    pub exit_straight: bool,
    pub exit_hop: bool,
    pub exit_triggers: Vec<Trigger>,
    pub ghost: Vec<[f64; 6]>,
    pub clears: Vec<(f64, u32, Vec<u32>)>,
    pub lane_t: Vec<f64>,
    pub n_corridors: usize,
    pub prefix: Vec<(i32, f64)>,
}

struct State {
    pos: P,
    heading: Option<[f64; 2]>,
    prev_burst: i32,
    back: Vec<P>,
    since_trig: f64,
}

#[derive(Clone)]
struct Cand {
    seq: Vec<P>,
    entry: usize,
    score: f64,
    far: bool,
    cor: i32,
    dir: u8,
}

#[derive(Clone)]
struct Corridor {
    axis_idx: usize,
    cells: Vec<P>,
    rev: Vec<P>,
    fi: u32,
}

pub struct LaneStat {
    pub y: i32,
    pub t: f64,
    pub cleared: Vec<u32>,
    pub a: P,
    pub b: P,
}

pub struct ReachCache {
    off: Vec<u32>,
    len: Vec<u32>,
    arena: Vec<u32>,
}

pub struct Room {
    pub g: SolidGrid,
    pub chests: Vec<P>,
    pub chain: ChainModel,
    pub model: LegTimeModel,
    pub p: Params,
    corridors: Vec<Corridor>,
    chest_buckets: Buckets,
    succ: grid::SuccTable,
    cc_off: Vec<u32>,
    cc_list: Vec<u32>,
    full_to_masked: Vec<u32>,
}

pub struct Cache {
    rc: ReachCache,
    sc: Scratch,
    fsc: FlightScratch,
    cs: ChainScratch,
    disc_gen: u32,
    cand_stamp: Vec<u32>,
    cand_gen: u32,
    chest_stamp: Vec<u32>,
    chest_gen: u32,
    component: HashMap<u32, Rc<Vec<u64>>>,
    landing: HashMap<u32, Rc<Vec<P>>>,
    exit_time: Vec<f64>,
    exit_field: Option<Rc<Vec<f64>>>,
    exit_field_key: i64,
    exit_cell: P,
    exit_memo: HashMap<i64, (Option<Rc<Vec<P>>>, ExitHow)>,
    exit_memo_for: Option<(i64, i64, bool)>,
    takeoff_cand: HashMap<u64, Rc<Vec<P>>>,
    takeoff_lands: HashMap<u32, Rc<Vec<P>>>,
    takeoff_for: Option<(i64, i64)>,
    record_prefix: bool,
    scc: Option<Vec<u32>>,
    comp_scc: HashMap<u32, (Rc<Vec<u64>>, u32)>,
    scan_stamp: Vec<u32>,
    scan_gen: u32,
    cor_stamp: Vec<u32>,
    cor_gen: u32,
    suf: Vec<i32>,
    pre: Vec<i32>,
    ball: grid::BallScratch,
    ball_src: usize,
    ball_lim: f64,
    pub ball_unproven: u64,
    pub skipped_tri: u64,
    pub skipped_ball: u64,
}

impl Cache {
    fn new(room: &Room) -> Cache {
        let n = room.g.len();
        let nc = room.chests.len();
            Cache {
                rc: ReachCache {
                    off: vec![0; n],
                    len: vec![u32::MAX; n],
                    arena: Vec::new(),
                },
                sc: Scratch::new(room.succ.ncomp()),
                fsc: FlightScratch::new(n),
                cs: ChainScratch::new(nc),
                disc_gen: 0,
                cand_stamp: vec![0; n],
                cand_gen: 0,
                chest_stamp: vec![0; nc],
                chest_gen: 0,
                component: HashMap::new(),
                landing: HashMap::new(),
                exit_time: vec![f64::NAN; n],
                exit_field: None,
                exit_field_key: i64::MIN,
                exit_cell: P::new(0, 0, 0),
                exit_memo: HashMap::new(),
                exit_memo_for: None,
                takeoff_cand: HashMap::new(),
                takeoff_lands: HashMap::new(),
                takeoff_for: None,
                record_prefix: false,
                scc: None,
                comp_scc: HashMap::new(),
                scan_stamp: vec![0; nc],
                scan_gen: 0,
                cor_stamp: Vec::new(),
                cor_gen: 0,
                suf: Vec::new(),
                pre: Vec::new(),
                ball: grid::BallScratch::new(n),
                ball_src: usize::MAX,
                ball_lim: f64::NAN,
                ball_unproven: 0,
                skipped_tri: 0,
                skipped_ball: 0,
            }
    }
}

pub struct Planner {
    pub room: Room,
    pub cache: Cache,
    corridor_mode: Option<bool>,
    full: Option<Vec<Corridor>>,
    on_index: Vec<usize>,
    cur_mask: Option<Vec<bool>>,
    delta: Option<DeltaState>,
    pub delta_stats: DeltaStats,
    workers: Vec<Cache>,
}

#[derive(Default, Clone, Debug)]
pub struct DeltaStats {
    pub plans: u64,
    pub from_scratch: u64,
    pub steps_reused: u64,
    pub steps_total: u64,
}

struct DeltaState {
    mask: Vec<bool>,
    entrance: P,
    exit: P,
    record_prefix: bool,
    remaining_in: Vec<bool>,
    lanes: Vec<Lane>,
    heat: Vec<Vec<(u32, usize)>>,
    prefix: Vec<(i32, f64)>,
    opportunity: f64,
    bail: f64,
    trace: Trace,
}

#[inline]
fn ckey(p: P) -> i64 {
    ((p.x as i64) << 40) | (((p.y + 512) as i64) << 20) | (p.z + 512) as i64
}

#[inline]
fn reversal_penalty(p: &Params, turn_deg: f64) -> f64 {
    let onset = 60.0;
    let span = (p.turnaround_deg - onset).max(1.0);
    let f = 0.0f64.max(1.0f64.min((turn_deg - onset) / span));
    p.turnaround_penalty_s * f
}

fn angle2(u: [f64; 2], v: [f64; 2]) -> f64 {
    let nu = hypot2(u[0], u[1]);
    let nv = hypot2(v[0], v[1]);
    if nu < 1e-9 || nv < 1e-9 {
        return 0.0;
    }
    let c = (u[0] * v[0] + u[1] * v[1]) / (nu * nv);
    (-1.0f64).max(1.0f64.min(c)).acos().to_degrees()
}

#[inline]
fn hdir(a: P, b: P) -> [f64; 2] {
    [(b.x - a.x) as f64, (b.z - a.z) as f64]
}

fn seg_dist(p: P, a: P, b: P) -> f64 {
    let vx = (b.x - a.x) as f64;
    let vy = (b.y - a.y) as f64;
    let vz = (b.z - a.z) as f64;
    let l2 = vx * vx + vy * vy + vz * vz;
    let t = if l2 < 1e-9 {
        0.0
    } else {
        ((p.x - a.x) as f64 * vx + (p.y - a.y) as f64 * vy + (p.z - a.z) as f64 * vz) / l2
    };
    let t = t.max(0.0).min(1.0);
    let qx = a.x as f64 + t * vx - p.x as f64;
    let qy = a.y as f64 + t * vy - p.y as f64;
    let qz = a.z as f64 + t * vz - p.z as f64;
    (qx * qx + qy * qy + qz * qz).sqrt()
}

impl Planner {
    pub fn new(
        g: SolidGrid,
        chests: Vec<P>,
        chain_range: i32,
        chain_limit: i32,
        p: Params,
        model: LegTimeModel,
    ) -> Planner {
        Planner::new_solo(g, chests, Vec::new(), chain_range, chain_limit, p, model)
    }

    pub fn new_solo(
        g: SolidGrid,
        chests: Vec<P>,
        solo: Vec<i32>,
        chain_range: i32,
        chain_limit: i32,
        p: Params,
        model: LegTimeModel,
    ) -> Planner {
        let chain = ChainModel::new_solo(chain_range, chain_limit, &chests, solo);
        let chest_buckets = Buckets::build(&chests, 5, true);
        let succ = grid::SuccTable::build(&g);
        let mut room = Room {
            g,
            chests,
            chain,
            model,
            p,
            corridors: Vec::new(),
            chest_buckets,
            succ,
            cc_off: Vec::new(),
            cc_list: Vec::new(),
            full_to_masked: Vec::new(),
        };
        let cache = Cache::new(&room);
        let point = room.p.point_mode;
        if !point {
            let cors = corridors(&room);
            room.corridors = cors;
        }
        Planner {
            room,
            cache,
            corridor_mode: Some(point),
            full: None,
            on_index: Vec::new(),
            cur_mask: None,
            delta: None,
            delta_stats: DeltaStats::default(),
            workers: Vec::new(),
        }
    }

    pub fn ensure_corridors(&mut self) {
        if self.corridor_mode == Some(self.room.p.point_mode) {
            return;
        }
        if self.room.p.point_mode {
            self.room.corridors.clear();
        } else {
            let cors = corridors(&self.room);
            self.room.corridors = cors;
        }
        self.corridor_mode = Some(self.room.p.point_mode);
    }

    pub fn corridor_count(&mut self) -> usize {
        if self.full.is_none() {
            self.full = Some(self.room.corridors.clone());
        }
        self.full.as_ref().map(|f| f.len()).unwrap_or(0)
    }

    pub fn set_mask(&mut self, mask: &[bool]) {
        let n = self.corridor_count();
        assert_eq!(mask.len(), n, "mask length");
        let full = self.full.as_ref().expect("full list");
        self.room.corridors = full.iter().zip(mask.iter()).filter(|(_, m)| **m).map(|(c, _)| c.clone()).collect();
        self.on_index = (0..n).filter(|&i| mask[i]).collect();
        self.cur_mask = Some(mask.to_vec());
    }

    pub fn set_threads(&mut self, threads: usize) {
        let want = threads.max(1) - 1;
        while self.workers.len() > want {
            self.workers.pop();
        }
        while self.workers.len() < want {
            self.workers.push(Cache::new(&self.room));
        }
    }

    pub fn set_record_prefix(&mut self, on: bool) {
        self.cache.record_prefix = on;
    }

    pub fn full_index(&self, cor: i32) -> i32 {
        if cor < 0 {
            -1
        } else if self.on_index.is_empty() {
            cor
        } else {
            self.on_index[cor as usize] as i32
        }
    }

    pub fn corridor_stats(&mut self) -> Vec<Option<LaneStat>> {
        self.corridor_count();
        let full = self.full.clone().expect("full list");
        let r = &self.room;
        let c = &mut self.cache;
        let all = vec![true; r.chests.len()];
        c.disc_gen = c.disc_gen.wrapping_add(1);
        let mut out: Vec<Option<LaneStat>> = Vec::with_capacity(full.len());
        for cor in &full {
            let mut first = None;
            for (k, cell) in cor.cells.iter().enumerate() {
                if live_reach(r, &mut c.rc, *cell, &all) > 0 {
                    first = Some(k);
                    break;
                }
            }
            let f = match first {
                None => {
                    out.push(None);
                    continue;
                }
                Some(f) => f,
            };
            let seq = &cor.cells[f..];
            let st = State { pos: seq[0], heading: None, prev_burst: 0, back: Vec::new(), since_trig: SHAPE_NO_TRIG };
            match evaluate(r, c, &st, seq, 0, &all, false, true) {
                None => out.push(None),
                Some(l) => {
                    let cleared: Vec<u32> = (0..all.len()).filter(|&i| !l.remaining[i]).map(|i| i as u32).collect();
                    out.push(Some(LaneStat { y: l.yield_, t: l.t_trans + l.t_lane, cleared, a: seq[0], b: l.end }));
                }
            }
        }
        out
    }

    pub fn prepare_exit(&mut self, exit: P) {
        let ek = ckey(exit);
        let c = &mut self.cache;
        if c.exit_field.is_none() || c.exit_field_key != ek {
            c.exit_field = Some(Rc::new(grid::exit_field(&self.room.g, &self.room.succ, exit)));
            c.exit_field_key = ek;
            c.exit_cell = exit;
            for v in c.exit_time.iter_mut() {
                *v = f64::NAN;
            }
        }
    }

    pub fn clear_exit_memo(&mut self) {
        self.cache.exit_memo.clear();
    }

    pub fn plan_all(&mut self, entrance: P, exit: P) -> Plan {
        self.prepare_derive();
        let all = vec![true; self.room.chests.len()];
        self.plan(entrance, exit, all)
    }

    pub fn plan_all_delta(&mut self, entrance: P, exit: P) -> Plan {
        let n_full = self.corridor_count();
        let mask = self.cur_mask.clone().unwrap_or_else(|| vec![true; n_full]);
        let remaining_in = vec![true; self.room.chests.len()];
        self.delta_stats.plans += 1;
        if self.room.p.point_mode {
            self.delta_stats.from_scratch += 1;
            eprintln!("[lane_fast] ERROR plan_all_delta: point mode has no corridors to resume over; full plan");
            return self.plan_all(entrance, exit);
        }
        let mut prev = self.delta.take();
        let start = match &mut prev {
            None => {
                eprintln!("[lane_fast] ERROR plan_all_delta: no earlier delta plan on this planner; planning from scratch");
                0
            }
            Some(d) => {
                if d.entrance != entrance || d.exit != exit || d.record_prefix != self.cache.record_prefix
                    || d.mask.len() != n_full || d.remaining_in != remaining_in
                {
                    eprintln!("[lane_fast] ERROR plan_all_delta: the earlier plan had other inputs; planning from scratch");
                    0
                } else {
                    let full = self.full.as_ref().expect("full list");
                    let s = first_affected(&self.room, &mut self.cache, full, d, &mask);
                    if s == 0 {
                        eprintln!("[lane_fast] ERROR plan_all_delta: the mask change affects step 0; planning from scratch");
                    }
                    s
                }
            }
        };
        self.prepare_derive();
        let mut trace = Trace::default();
        let plan = if start == 0 {
            self.delta_stats.from_scratch += 1;
            timed!(12, plan_impl(&self.room, &mut self.cache, &mut self.workers, entrance, exit, remaining_in.clone(), None, Some(&mut trace)))
        } else {
            let d = prev.expect("checked above");
            trace = d.trace;
            let keep = start.min(d.lanes.len());
            let mut masked = vec![-1i32; n_full];
            let mut k = 0i32;
            for (i, m) in mask.iter().enumerate() {
                if *m {
                    masked[i] = k;
                    k += 1;
                }
            }
            let lanes: Vec<Lane> = d.lanes[..keep]
                .iter()
                .map(|l| {
                    let mut l = l.clone();
                    if l.cor >= 0 {
                        l.cor = masked[l.cor as usize];
                    }
                    l
                })
                .collect();
            self.delta_stats.steps_reused += keep as u64;
            let rs = Resume {
                lanes,
                heat: d.heat[..keep].to_vec(),
                prefix: d.prefix[..d.prefix.len().min(keep + 1)].to_vec(),
                opportunity: d.opportunity,
                bail: d.bail,
            };
            timed!(12, plan_impl(&self.room, &mut self.cache, &mut self.workers, entrance, exit, remaining_in.clone(), Some(rs), Some(&mut trace)))
        };
        self.delta_stats.steps_total += plan.lanes.len() as u64;
        let lanes_full: Vec<Lane> = plan
            .lanes
            .iter()
            .map(|l| {
                let mut l = l.clone();
                l.cor = self.full_index(l.cor);
                l
            })
            .collect();
        self.delta = Some(DeltaState {
            mask,
            entrance,
            exit,
            record_prefix: self.cache.record_prefix,
            remaining_in,
            lanes: lanes_full,
            heat: plan.heat.clone(),
            prefix: plan.prefix.clone(),
            opportunity: plan.opportunity,
            bail: plan.bail,
            trace,
        });
        plan
    }

    pub fn plan(&mut self, entrance: P, exit: P, remaining_in: Vec<bool>) -> Plan {
        self.prepare_derive();
        timed!(12, plan_impl(&self.room, &mut self.cache, &mut self.workers, entrance, exit, remaining_in, None, None))
    }

    fn prepare_derive(&mut self) {
        if self.room.p.point_mode {
            return;
        }
        let n = self.corridor_count();
        let full = self.full.as_ref().expect("full list");
        let consistent = self.room.corridors.iter().all(|c| (c.fi as usize) < n && full[c.fi as usize].cells == c.cells);
        if !consistent {
            eprintln!("[lane_fast] ERROR corridor list does not match the unmasked list; candidate derivation off (full scans)");
            self.room.full_to_masked.clear();
            return;
        }
        if self.room.cc_off.is_empty() {
            let nc = self.room.chests.len();
            let mut per: Vec<Vec<u32>> = vec![Vec::new(); nc];
            let mut stamp = vec![u32::MAX; nc];
            for (fi, cor) in full.iter().enumerate() {
                for cell in &cor.cells {
                    let (o, l) = ensure_reach(&self.room, &mut self.cache.rc, *cell);
                    for j in o..o + l {
                        let i = self.cache.rc.arena[j as usize] as usize;
                        if stamp[i] != fi as u32 {
                            stamp[i] = fi as u32;
                            per[i].push(fi as u32);
                        }
                    }
                }
            }
            let mut off = vec![0u32; nc + 1];
            let mut list: Vec<u32> = Vec::new();
            for i in 0..nc {
                off[i] = list.len() as u32;
                list.extend_from_slice(&per[i]);
            }
            off[nc] = list.len() as u32;
            self.room.cc_off = off;
            self.room.cc_list = list;
        }
        let mut map = vec![u32::MAX; n];
        for (ci, c) in self.room.corridors.iter().enumerate() {
            map[c.fi as usize] = ci as u32;
        }
        self.room.full_to_masked = map;
    }

    pub fn path(&mut self, a: P, b: P) -> Option<Vec<P>> {
        let r = &self.room;
        let c = &mut self.cache;
        if let Some(p) = astar_plain(r, c, a, b) {
            return Some(p);
        }
        flight_from(r, c, a, b, 2)
    }
}

#[inline]
fn reach_buckets(reach: f64) -> i32 {
    ((reach / 5.0).ceil() as i32).max(1)
}

#[inline]
fn cand_span(reach: f64) -> i32 {
    (reach.floor() as i32).max(4)
}

fn ensure_reach(r: &Room, rc: &mut ReachCache, cell: P) -> (u32, u32) {
    let g = &r.g;
    let k = g.idx(cell.x, cell.y, cell.z);
    if rc.len[k] != u32::MAX {
        return (rc.off[k], rc.len[k]);
    }
    let head = P::new(cell.x, cell.y + 1, cell.z);
    let rr = r.p.break_reach;
    let mut out: Vec<(f64, u32)> = Vec::new();
    let bx = floor_div(cell.x, 5);
    let by = floor_div(cell.y, 5);
    let bz = floor_div(cell.z, 5);
    let br = reach_buckets(rr);
    for dx in -br..=br {
        for dy in -br..=br {
            for dz in -br..=br {
                for &i in r.chest_buckets.at(bx + dx, by + dy, bz + dz) {
                    let c = r.chests[i as usize];
                    let d = dist(cell, c);
                    if d <= rr && los_clear(g, head, c) {
                        out.push((d, i));
                    }
                }
            }
        }
    }
    out.sort_by(|a, b| dcmp(a.0, b.0));
    let off = rc.arena.len() as u32;
    for (_, i) in &out {
        rc.arena.push(*i);
    }
    rc.off[k] = off;
    rc.len[k] = out.len() as u32;
    (off, out.len() as u32)
}

#[inline]
fn live_reach(r: &Room, rc: &mut ReachCache, cell: P, remaining: &[bool]) -> i32 {
    let (o, l) = ensure_reach(r, rc, cell);
    let mut n = 0;
    for k in o..o + l {
        let i = rc.arena[k as usize] as usize;
        if remaining[i] {
            n += r.chain.value(i);
        }
    }
    n
}

#[inline]
fn live_reach_capped(r: &Room, rc: &mut ReachCache, cell: P, remaining: &[bool], cap: i32) -> i32 {
    let (o, l) = ensure_reach(r, rc, cell);
    let mut n = 0;
    for k in o..o + l {
        let i = rc.arena[k as usize] as usize;
        if remaining[i] {
            n += r.chain.value(i);
            if n >= cap {
                return cap;
            }
        }
    }
    n
}

fn sweep(r: &Room, c: &mut Cache, cells: &[P], remaining: &mut [bool], triggers: &mut Vec<Trigger>) -> i32 {
    let Cache { rc, cs, .. } = c;
    let mut total = 0;
    for &cell in cells {
        loop {
            let (o, l) = ensure_reach(r, rc, cell);
            let mut best: i64 = -1;
            for k in o..o + l {
                let i = rc.arena[k as usize];
                if remaining[i as usize] {
                    best = i as i64;
                    break;
                }
            }
            if best < 0 {
                break;
            }
            let cl = r.chain.clear_from(best as u32, remaining, cs);
            for &j in &cl {
                remaining[j as usize] = false;
                total += r.chain.value(j as usize);
            }
            triggers.push(Trigger { cell, chest: best as u32, cleared: cl });
        }
    }
    total
}

fn leg_time(
    r: &Room,
    a: P,
    b: P,
    path: Option<&[P]>,
    remaining: &[bool],
    prev_burst: i32,
    turn: f64,
) -> f64 {
    let g = &r.g;
    let straight = dist(a, b).max(0.5);
    let (mut walk, climb, drop, clr_min, clr_mean, tight);
    let usable = match path {
        Some(p) if p.len() >= 2 => Some(p),
        _ => None,
    };
    match usable {
        None => {
            walk = straight;
            climb = std::cmp::max(0, b.y - a.y) as f64;
            drop = std::cmp::max(0, a.y - b.y) as f64;
            let ca = g.clearance_fly_at(a.x, a.y, a.z);
            let cb = g.clearance_fly_at(b.x, b.y, b.z);
            clr_min = std::cmp::min(ca, cb) as f64;
            clr_mean = (ca + cb) as f64 / 2.0;
            tight = ((if ca <= 1 { 1 } else { 0 }) + (if cb <= 1 { 1 } else { 0 })) as f64 / 2.0;
        }
        Some(p) => {
            walk = walk_length(p);
            let mut cl_ = 0.0f64;
            let mut dr = 0.0f64;
            for i in 1..p.len() {
                let dy = p[i].y - p[i - 1].y;
                if dy > 0 {
                    cl_ += dy as f64;
                } else {
                    dr -= dy as f64;
                }
            }
            climb = cl_;
            drop = dr;
            let mut mn = i32::MAX;
            let mut sum = 0i32;
            let mut nt = 0i32;
            for c in p {
                let cl = g.clearance_fly_at(c.x, c.y, c.z);
                mn = mn.min(cl);
                sum += cl;
                if cl <= 1 {
                    nt += 1;
                }
            }
            clr_min = mn as f64;
            clr_mean = sum as f64 / p.len() as f64;
            tight = nt as f64 / p.len() as f64;
        }
    }
    walk = walk.max(straight);
    let mut n_line = 0i32;
    let mut n_dst = 0i32;
    for i in 0..r.chests.len() {
        if !remaining[i] {
            continue;
        }
        let c = r.chests[i];
        if seg_dist(c, a, b) <= 6.0 {
            n_line += 1;
        }
        if dist(c, b) <= 8.0 {
            n_dst += 1;
        }
    }
    r.model.seconds(
        straight,
        walk / straight,
        climb,
        drop,
        clr_min,
        clr_mean,
        tight,
        turn,
        n_line as f64 / straight,
        n_dst as f64,
        prev_burst as f64,
        0.0,
    )
}

fn corridors(r: &Room) -> Vec<Corridor> {
    let g = &r.g;
    let n_ax = r.p.headings / 2;
    let mut axes: Vec<[f64; 2]> = Vec::new();
    for k in 0..n_ax {
        let a = k as f64 * std::f64::consts::PI / n_ax as f64;
        axes.push([a.cos(), a.sin()]);
    }
    let mut out: Vec<Corridor> = Vec::new();
    let mut seen: std::collections::HashSet<(i64, i64, i32, i32, i32, i32, i32, i32)> =
        std::collections::HashSet::new();
    let mut x = 0;
    while x < g.sx {
        let mut z = 0;
        while z < g.sz {
            for y in 1..g.sy - 1 {
                if !standable(g, x, y, z) || g.clearance_fly_at(x, y, z) < r.p.min_lane_clr {
                    continue;
                }
                let seed = P::new(x, y, z);
                for (ai, ax) in axes.iter().enumerate() {
                    let mut back = march(r, seed, -ax[0], -ax[1]);
                    back.reverse();
                    let fwd = march(r, seed, ax[0], ax[1]);
                    let mut cells = back;
                    cells.push(seed);
                    cells.extend_from_slice(&fwd);
                    if (cells.len() as i32) < r.p.min_lane_len {
                        continue;
                    }
                    let f = cells[0];
                    let l = cells[cells.len() - 1];
                    let key = (
                        jround(ax[0] * 1000.0),
                        jround(ax[1] * 1000.0),
                        f.x,
                        f.y,
                        f.z,
                        l.x,
                        l.y,
                        l.z,
                    );
                    if !seen.insert(key) {
                        continue;
                    }
                    out.push(Corridor { axis_idx: ai, cells, rev: Vec::new(), fi: 0 });
                }
            }
            z += r.p.seed_spacing;
        }
        x += r.p.seed_spacing;
    }
    out.sort_by(|u, v| v.cells.len().cmp(&u.cells.len()));
    let mut kept: Vec<Corridor> = Vec::new();
    let mut kept_sets: Vec<std::collections::HashSet<i64>> = Vec::new();
    for c in out {
        let mut cs: std::collections::HashSet<i64> = std::collections::HashSet::new();
        for p in &c.cells {
            cs.insert(((p.x as i64) << 20) | p.z as i64);
        }
        let mut contained = false;
        for i in 0..kept.len() {
            if kept[i].axis_idx == c.axis_idx && cs.iter().all(|k| kept_sets[i].contains(k)) {
                contained = true;
                break;
            }
        }
        if !contained {
            kept.push(c);
            kept_sets.push(cs);
        }
    }
    for (i, c) in kept.iter_mut().enumerate() {
        c.fi = i as u32;
        c.rev = c.cells.iter().rev().cloned().collect();
    }
    kept
}

fn march(r: &Room, seed: P, dx: f64, dz: f64) -> Vec<P> {
    let g = &r.g;
    let mut cells: Vec<P> = Vec::new();
    let mut y = seed.y;
    let mut last = seed;
    let mut s = 0.5f64;
    loop {
        let cx = (seed.x as f64 + dx * s + 0.5).floor() as i32;
        let cz = (seed.z as f64 + dz * s + 0.5).floor() as i32;
        s += 0.5;
        if cx == last.x && cz == last.z {
            continue;
        }
        if cx < 0 || cz < 0 || cx >= g.sx || cz >= g.sz {
            break;
        }
        let ny = match grid::floor_at(g, cx, y, cz, r.p.max_step_up, r.p.max_drop) {
            Some(v) => v,
            None => break,
        };
        if g.clearance_fly_at(cx, ny, cz) < r.p.min_lane_clr {
            break;
        }
        if cx != last.x
            && cz != last.z
            && g.is_solid_fly(last.x, ny, cz)
            && g.is_solid_fly(cx, ny, last.z)
        {
            break;
        }
        y = ny;
        last = P::new(cx, y, cz);
        cells.push(last);
        if cells.len() > 60 {
            break;
        }
    }
    cells
}

fn astar_plain(r: &Room, c: &mut Cache, a: P, b: P) -> Option<Vec<P>> {
    astar(&r.g, &r.succ, &mut c.sc, a, b, None::<grid::SweepDisc<fn(P) -> usize>>)
}

fn astar_sweep(r: &Room, c: &mut Cache, a: P, b: P, remaining: &[bool]) -> Option<Vec<P>> {
    if r.p.sweep_gain <= 0.0 {
        return astar_plain(r, c, a, b);
    }
    let Cache { sc, rc, disc_gen, .. } = c;
    let gen = *disc_gen;
    let g = &r.g;
    let gain = r.p.sweep_gain;
    let a2 = grid::snap_near(g, a)?;
    let mut vals = [0f64; 7];
    for (n, v) in vals.iter_mut().enumerate() {
        *v = DISCOUNT_FLOOR.max(1.0 - gain * n as f64 / 6.0);
    }
    let mut level = |q: P| -> usize { live_reach_capped(r, rc, q, remaining, 6) as usize };
    let d = grid::SweepDisc { gen, vals, level: &mut level };
    search(g, &r.succ, sc, &[a2], None, b, Some(d))
}

fn flight_from(r: &Room, c: &mut Cache, a: P, b: P, max_hops: i32) -> Option<Vec<P>> {
    let Cache { sc, fsc, landing, .. } = c;
    let g = &r.g;
    let mut lof = |p: P| -> Rc<Vec<P>> {
        let k = g.idx(p.x, p.y, p.z) as u32;
        landing
            .entry(k)
            .or_insert_with(|| Rc::new(grid::landings(g, p)))
            .clone()
    };
    flight(g, &r.succ, sc, fsc, &mut lof, a, b, max_hops)
}

const EXIT_TAKEOFFS: usize = 48;
const EXIT_WIDE_TAKEOFFS: usize = 1024;
const EXIT_WIDE_HOPS: i32 = 5;

fn take_off_exit(r: &Room, c: &mut Cache, a: P, b: P) -> Option<Vec<P>> {
    let want = (ckey(b), c.exit_field_key);
    if c.takeoff_for != Some(want) {
        c.takeoff_cand.clear();
        c.takeoff_lands.clear();
        c.takeoff_for = Some(want);
    }
    let (comp_key, reach, _) = reach_comp_keyed(r, c, a);
    let g = &r.g;
    let cand: Rc<Vec<P>> = match c.takeoff_cand.get(&comp_key) {
        Some(v) => v.clone(),
        None => {
            let mut cand: Vec<P> = Vec::new();
            for x in 0..g.sx {
                for y in 0..g.sy {
                    for z in 0..g.sz {
                        if bit(&reach, g.idx(x, y, z)) {
                            cand.push(P::new(x, y, z));
                        }
                    }
                }
            }
            cand.sort_by(|u, v| {
                dcmp(dist(*u, b), dist(*v, b))
                    .then(v.y.cmp(&u.y))
                    .then(u.x.cmp(&v.x))
                    .then(u.z.cmp(&v.z))
            });
            let v = Rc::new(cand);
            c.takeoff_cand.insert(comp_key, v.clone());
            v
        }
    };
    let mut best: Option<(f64, P, P)> = None;
    {
        let Cache { exit_field, takeoff_lands, .. } = &mut *c;
        let field = exit_field.as_ref()?;
        let near = EXIT_TAKEOFFS.min(cand.len());
        let rest = cand.len() - near;
        let stride = ((rest + EXIT_WIDE_TAKEOFFS - 1) / EXIT_WIDE_TAKEOFFS).max(1);
        for pass in 0..2 {
            if best.is_some() {
                break;
            }
            let (from, to, step) = if pass == 0 { (0, near, 1) } else { (near, cand.len(), stride) };
            for t in cand[from..to].iter().step_by(step) {
                let k = g.idx(t.x, t.y, t.z) as u32;
                let lands = match takeoff_lands.get(&k) {
                    Some(v) => v.clone(),
                    None => {
                        let v = Rc::new(grid::landings_where(g, *t, |l| !field[g.idx(l.x, l.y, l.z)].is_nan()));
                        takeoff_lands.insert(k, v.clone());
                        v
                    }
                };
                let base = dist(a, *t) + grid::HOP_COST;
                for l in lands.iter() {
                    let w = field[g.idx(l.x, l.y, l.z)];
                    let cost = base + grid::FLIGHT_COST_PER_BLOCK * dist(*t, *l) + w;
                    if best.map_or(true, |(bc, _, _)| cost < bc) {
                        best = Some((cost, *t, *l));
                    }
                }
            }
        }
    }
    let (_, t, l) = best?;
    let mut out = astar_plain(r, c, a, t)?;
    let rest = astar_plain(r, c, l, b)?;
    out.extend(rest);
    Some(out)
}

fn reachable_from(r: &Room, c: &mut Cache, pos: P) -> Rc<Vec<u64>> {
    reach_comp(r, c, pos).0
}

fn reach_comp(r: &Room, c: &mut Cache, pos: P) -> (Rc<Vec<u64>>, u32) {
    let (_, v, n) = reach_comp_keyed(r, c, pos);
    (v, n)
}

fn reach_comp_keyed(r: &Room, c: &mut Cache, pos: P) -> (u64, Rc<Vec<u64>>, u32) {
    let s = match grid::snap_near(&r.g, pos) {
        Some(s) => s,
        None => {
            let k = r.g.idx(pos.x, pos.y, pos.z) as u32;
            let v = c.component.entry(k).or_insert_with(|| Rc::new(grid::reachable(&r.g, &r.succ, pos))).clone();
            return ((1u64 << 32) | k as u64, v, 0);
        }
    };
    if c.scc.is_none() {
        c.scc = Some(grid::scc_ids(&r.g, &r.succ));
    }
    let id = c.scc.as_ref().expect("scc built")[r.g.idx(s.x, s.y, s.z)];
    let (v, n) = c
        .comp_scc
        .entry(id)
        .or_insert_with(|| {
            let v = grid::reachable(&r.g, &r.succ, s);
            let n: u32 = v.iter().map(|w| w.count_ones()).sum();
            (Rc::new(v), n)
        })
        .clone();
    (id as u64, v, n)
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum ExitHow {
    Walk,
    Flight3,
    TakeOff,
    Flight5,
    Straight,
    None,
}

impl ExitHow {
    fn name(self) -> &'static str {
        match self {
            ExitHow::Walk => "walk",
            ExitHow::Flight3 => "flight3",
            ExitHow::TakeOff => "takeoff",
            ExitHow::Flight5 => "flight5",
            ExitHow::Straight => "straight",
            ExitHow::None => "none",
        }
    }
}

fn exit_field_for(c: &Cache, exit: P) -> Option<&Rc<Vec<f64>>> {
    if c.exit_field_key == ckey(exit) {
        if let Some(f) = &c.exit_field {
            return Some(f);
        }
    }
    static ONCE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if !ONCE.swap(true, std::sync::atomic::Ordering::Relaxed) {
        eprintln!("[lane_fast] ERROR exit leg to {},{},{}: the cache's exit field is not built for this exit; searches run unpruned (logged once)", exit.x, exit.y, exit.z);
    }
    None
}

fn exit_walk(r: &Room, c: &mut Cache, pos: P, exit: P) -> Option<Vec<P>> {
    if let Some(f) = exit_field_for(c, exit) {
        let s = grid::snap_near(&r.g, pos)?;
        if f[r.g.idx(s.x, s.y, s.z)].is_nan() {
            return None;
        }
    }
    astar_plain(r, c, pos, exit)
}

fn exit_flight(r: &Room, c: &mut Cache, a: P, exit: P, max_hops: i32) -> Option<Vec<P>> {
    let field = match exit_field_for(c, exit) {
        Some(f) => f.clone(),
        None => return flight_from(r, c, a, exit, max_hops),
    };
    let Cache { sc, fsc, landing, .. } = c;
    let g = &r.g;
    let mut lof = |p: P| -> Rc<Vec<P>> {
        let k = g.idx(p.x, p.y, p.z) as u32;
        landing
            .entry(k)
            .or_insert_with(|| Rc::new(grid::landings(g, p)))
            .clone()
    };
    let mut can_reach = |front: &[P], _b: P| -> bool { front.iter().any(|f| !field[g.idx(f.x, f.y, f.z)].is_nan()) };
    let mut can_land = |_l: P, _b: P| -> bool { true };
    grid::flight_gated(g, &r.succ, sc, fsc, &mut lof, &mut can_reach, &mut can_land, a, exit, max_hops)
}

fn exit_leg(r: &Room, c: &mut Cache, pos: P, exit: P) -> (Option<Rc<Vec<P>>>, ExitHow) {
    let want = (ckey(exit), c.exit_field_key, r.p.allow_fly);
    if c.exit_memo_for != Some(want) {
        c.exit_memo.clear();
        c.exit_memo_for = Some(want);
    }
    let k = ckey(pos);
    if let Some(v) = c.exit_memo.get(&k) {
        return v.clone();
    }
    let v = exit_leg_search(r, c, pos, exit);
    c.exit_memo.insert(k, v.clone());
    v
}

fn exit_leg_search(r: &Room, c: &mut Cache, pos: P, exit: P) -> (Option<Rc<Vec<P>>>, ExitHow) {
    if let Some(p) = exit_walk(r, c, pos, exit) {
        return (Some(Rc::new(p)), ExitHow::Walk);
    }
    if !r.p.allow_fly {
        return (None, ExitHow::None);
    }
    if let Some(p) = timed!(18, exit_flight(r, c, pos, exit, 3)) {
        return (Some(Rc::new(p)), ExitHow::Flight3);
    }
    if let Some(p) = timed!(19, take_off_exit(r, c, pos, exit)) {
        return (Some(Rc::new(p)), ExitHow::TakeOff);
    }
    if let Some(p) = timed!(18, exit_flight(r, c, pos, exit, EXIT_WIDE_HOPS)) {
        return (Some(Rc::new(p)), ExitHow::Flight5);
    }
    (Some(Rc::new(vec![pos, exit])), ExitHow::Straight)
}

fn too_long(r: &Room, c: &mut Cache, pos: P, start: P) -> bool {
    let lim = r.p.max_trans_len + 1e-6;
    let a2 = match grid::snap_near(&r.g, pos) {
        Some(v) => v,
        None => return false,
    };
    let b2 = match grid::snap_near(&r.g, start) {
        Some(v) => v,
        None => return false,
    };
    let tri = hdist(pos, start).min(hdist(a2, start)).min(hdist(pos, b2)).min(hdist(a2, b2));
    if tri > lim {
        c.skipped_tri += 1;
        return true;
    }
    let (comp, n) = reach_comp(r, c, pos);
    let kb = r.g.idx(b2.x, b2.y, b2.z);
    if !bit(&comp, kb) {
        return false;
    }
    if n as i64 > grid::ASTAR_CAP as i64 {
        c.ball_unproven += 1;
        return false;
    }
    let ka = r.g.idx(a2.x, a2.y, a2.z);
    if c.ball_src != ka || c.ball_lim != lim {
        grid::walk_ball(&r.g, &r.succ, &mut c.ball, a2, lim);
        c.ball_src = ka;
        c.ball_lim = lim;
    }
    if c.ball.inside(kb) {
        return false;
    }
    c.skipped_ball += 1;
    true
}

fn trans_estimate(r: &Room, c: &mut Cache, pos: P, cell: P, remaining: &[bool]) -> i32 {
    let l = dist(pos, cell);
    let n = std::cmp::max(1, (l / 3.0) as i32);
    c.chest_gen = c.chest_gen.wrapping_add(1);
    let gen = c.chest_gen;
    let mut count = 0;
    for k in 1..n {
        let t = k as f64 / n as f64;
        let q = P::new(
            jround(pos.x as f64 + (cell.x - pos.x) as f64 * t) as i32,
            jround(pos.y as f64 + (cell.y - pos.y) as f64 * t) as i32,
            jround(pos.z as f64 + (cell.z - pos.z) as f64 * t) as i32,
        );
        if !standable_p(&r.g, q) {
            continue;
        }
        let (o, ln) = ensure_reach(r, &mut c.rc, q);
        for j in o..o + ln {
            let i = c.rc.arena[j as usize] as usize;
            if remaining[i] {
                let (key, v) = r.chain.pre_key(i);
                if c.chest_stamp[key] != gen {
                    c.chest_stamp[key] = gen;
                    count += v;
                }
            }
        }
    }
    count
}

fn live_reach_pre(r: &Room, c: &mut Cache, cell: P, remaining: &[bool]) -> i32 {
    if r.chain.comp.is_empty() {
        return live_reach(r, &mut c.rc, cell, remaining);
    }
    c.chest_gen = c.chest_gen.wrapping_add(1);
    let gen = c.chest_gen;
    let (o, l) = ensure_reach(r, &mut c.rc, cell);
    let mut n = 0;
    for k in o..o + l {
        let i = c.rc.arena[k as usize] as usize;
        if remaining[i] {
            let (key, v) = r.chain.pre_key(i);
            if c.chest_stamp[key] != gen {
                c.chest_stamp[key] = gen;
                n += v;
            }
        }
    }
    n
}

fn live_set_size(r: &Room, c: &mut Cache, cells: &[P], remaining: &[bool]) -> i32 {
    c.chest_gen = c.chest_gen.wrapping_add(1);
    let gen = c.chest_gen;
    let mut count = 0;
    for &cell in cells {
        let (o, ln) = ensure_reach(r, &mut c.rc, cell);
        for j in o..o + ln {
            let i = c.rc.arena[j as usize] as usize;
            if remaining[i] {
                let (key, v) = r.chain.pre_key(i);
                if c.chest_stamp[key] != gen {
                    c.chest_stamp[key] = gen;
                    count += v;
                }
            }
        }
    }
    count
}

fn candidates_legacy(r: &Room, c: &mut Cache, st: &State, remaining: &[bool]) -> Vec<Cand> {
    let pos = st.pos;
    let g = &r.g;
    let mut scored: Vec<Cand> = Vec::new();
    if r.p.point_mode {
        c.cand_gen = c.cand_gen.wrapping_add(1);
        let gen = c.cand_gen;
        let dys = [-1i32, 0, 1, 2, -2, 3, -3];
        let span = cand_span(r.p.break_reach);
        let mut keys: Vec<i64> = Vec::new();
        let mut cellv: Vec<P> = Vec::new();
        let mut livev: Vec<i32> = Vec::new();
        for i in 0..r.chests.len() {
            if !remaining[i] {
                continue;
            }
            let ch = r.chests[i];
            for dx in -span..=span {
                let qx = ch.x + dx;
                if qx < 0 || qx >= g.sx {
                    continue;
                }
                for dz in -span..=span {
                    let qz = ch.z + dz;
                    if qz < 0 || qz >= g.sz {
                        continue;
                    }
                    let kcol = (qx * g.sy) * g.sz + qz;
                    for dy in dys {
                        let qy = ch.y + dy;
                        if qy < 1 || qy >= g.sy - 1 {
                            continue;
                        }
                        let k = (kcol + qy * g.sz) as usize;
                        if !g.stand_bit(k) || c.cand_stamp[k] == gen {
                            continue;
                        }
                        let q = P::new(qx, qy, qz);
                        let live = live_reach_pre(r, c, q, remaining);
                        if live > 0 {
                            c.cand_stamp[k] = gen;
                            keys.push(ckey(q));
                            cellv.push(q);
                            livev.push(live);
                        }
                    }
                }
            }
        }
        for oi in java_hashmap_order(&keys) {
            let q = cellv[oi as usize];
            let d = dist(pos, q);
            scored.push(Cand {
                seq: vec![q],
                entry: 0,
                score: livev[oi as usize] as f64 / (1.0 + d / 15.0),
                far: false,
                cor: -1,
                dir: 0,
            });
        }
    } else {
        #[cfg(feature = "prof")]
        let __t = std::time::Instant::now();
        for ci in 0..r.corridors.len() {
            for direction in 0..2 {
                let mut seq = r.corridors[ci].cells.clone();
                if direction == 1 {
                    seq.reverse();
                }
                let span = std::cmp::max(1, seq.len() as i32 - r.p.min_lane_len + 1);
                let mut entry = 0i32;
                while entry < span {
                    let live = live_set_size(r, c, &seq[entry as usize..], remaining);
                    if live == 0 {
                        entry += r.p.entry_spacing;
                        continue;
                    }
                    let d = dist(pos, seq[entry as usize]);
                    scored.push(Cand {
                        seq: seq.clone(),
                        entry: entry as usize,
                        score: live as f64 / (1.0 + d / 15.0),
                        far: false,
                        cor: ci as i32,
                        dir: direction as u8,
                    });
                    entry += r.p.entry_spacing;
                }
            }
        }
        #[cfg(feature = "prof")]
        prof::add(0, __t.elapsed().as_secs_f64());
    }
    timed!(1, scored.sort_by(|u, v| dcmp(v.score, u.score)));
    let comp = timed!(13, reachable_from(r, c, pos));
    timed!(3, for cd in scored.iter_mut() {
        let s = cd.seq[cd.entry];
        cd.far = !bit(&comp, g.idx(s.x, s.y, s.z));
    });
    let k = r.p.proxy_top_k;
    let ntop = std::cmp::min(scored.len(), (3 * k).max(0) as usize);
    #[cfg(feature = "prof")]
    let __t = std::time::Instant::now();
    for i in 0..ntop {
        let start = scored[i].seq[scored[i].entry];
        let d = dist(pos, start);
        let live = {
            let seq: Vec<P> = scored[i].seq[scored[i].entry..].to_vec();
            live_set_size(r, c, &seq, remaining)
        };
        let te = trans_estimate(r, c, pos, start, remaining);
        scored[i].score = (live + te) as f64 / (1.0 + d / 15.0);
    }
    #[cfg(feature = "prof")]
    prof::add(2, __t.elapsed().as_secs_f64());
    let tail = scored.split_off(ntop);
    scored.sort_by(|u, v| dcmp(v.score, u.score));
    scored.extend(tail);
    scored
}

fn exit_time(r: &Room, c: &mut Cache, cell: P) -> f64 {
    let k = r.g.idx(cell.x, cell.y, cell.z);
    if !c.exit_time[k].is_nan() {
        return c.exit_time[k];
    }
    let w = match &c.exit_field {
        None => f64::NAN,
        Some(f) => f[k],
    };
    let straight = dist(cell, c.exit_cell).max(0.5);
    let climb = std::cmp::max(0, c.exit_cell.y - cell.y) as f64;
    let drop = std::cmp::max(0, cell.y - c.exit_cell.y) as f64;
    let cl = r.g.clearance_fly_at(cell.x, cell.y, cell.z) as f64;
    let secs = if w.is_nan() {
        r.model.seconds(
            straight,
            1.0,
            climb,
            drop,
            cl,
            cl,
            if cl <= 1.0 { 1.0 } else { 0.0 },
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
        ) + r.p.fly_penalty_s
            + r.p.strand_penalty_s
    } else {
        r.model.seconds(
            straight,
            w.max(straight) / straight,
            climb,
            drop,
            cl,
            cl,
            if cl <= 1.0 { 1.0 } else { 0.0 },
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
        )
    };
    c.exit_time[k] = secs;
    secs
}

#[inline]
fn exit_aware_rate(yield_: i32, leg_time: f64, d_exit: f64) -> f64 {
    yield_ as f64 / (leg_time + d_exit).max(0.3 * leg_time).max(0.05)
}

#[allow(clippy::too_many_arguments)]
fn evaluate(
    r: &Room,
    c: &mut Cache,
    st: &State,
    seq: &[P],
    entry: usize,
    remaining_in: &[bool],
    far: bool,
    allow_long: bool,
) -> Option<Lane> {
    let mut cells: Vec<P> = seq[entry..].to_vec();
    let mut last: i64 = -1;
    timed!(10, for k in 0..cells.len() {
        if live_reach(r, &mut c.rc, cells[k], remaining_in) > 0 {
            last = k as i64;
        }
    });
    if last < 0 {
        return None;
    }
    cells.truncate(last as usize + 1);
    if cells.len() < 2 && !r.p.point_mode {
        return None;
    }
    let start = cells[0];
    let pos = st.pos;
    if !allow_long && !far && too_long(r, c, pos, start) {
        return None;
    }
    let mut remaining: Vec<bool> = remaining_in.to_vec();
    let mut path = if far {
        None
    } else {
        {
            #[cfg(feature = "prof")]
            let __t = std::time::Instant::now();
            let p = timed!(5, astar_sweep(r, c, pos, start, remaining_in));
            #[cfg(feature = "prof")]
            {
                let long = p.as_ref().map(|p| walk_length(p) > r.p.max_trans_len).unwrap_or(false);
                prof::add(if long && !allow_long { 16 } else { 17 }, __t.elapsed().as_secs_f64());
            }
            p
        }
    };
    let mut fly_penalty = 0.0;
    if path.is_none() {
        if !r.p.allow_fly {
            return None;
        }
        path = timed!(6, flight_from(r, c, pos, start, 2));
        path.as_ref()?;
        fly_penalty = r.p.fly_penalty_s;
    }
    let path = path.expect("checked above");
    if !allow_long && !far && walk_length(&path) > r.p.max_trans_len {
        return None;
    }
    let d0 = if cells.len() == 1 {
        hdir(pos, start)
    } else {
        hdir(cells[0], cells[cells.len() - 1])
    };
    let out = if path.len() >= 2 {
        hdir(path[0], path[3.min(path.len() - 1)])
    } else {
        hdir(pos, start)
    };
    let turn_in = match st.heading {
        None => 0.0,
        Some(h) => angle2(h, out),
    };
    let tail = if path.len() >= 2 {
        hdir(path[path.len() - 2], path[path.len() - 1])
    } else {
        hdir(pos, start)
    };
    let align = angle2(tail, d0);
    if r.model.shape.is_some() {
        return timed!(7, evaluate_shape(r, c, st, cells, path, remaining, fly_penalty, d0, tail, align));
    }
    let mut t_trans = if dist(pos, start) > 0.75 {
        leg_time(r, pos, start, Some(&path), &remaining, st.prev_burst, turn_in)
    } else {
        0.0
    };
    let penalty = (if align > r.p.turnaround_deg {
        r.p.turnaround_penalty_s
    } else {
        0.0
    }) + reversal_penalty(&r.p, turn_in)
        + fly_penalty;
    let mut trans_triggers: Vec<Trigger> = Vec::new();
    let y_trans = if path.len() > 1 {
        sweep(r, c, &path[..path.len() - 1], &mut remaining, &mut trans_triggers)
    } else {
        0
    };
    t_trans += r.p.trigger_s * trans_triggers.len() as f64;
    let mut triggers: Vec<Trigger> = Vec::new();
    let y_lane = sweep(r, c, &cells, &mut remaining, &mut triggers);
    let y_total = y_trans + y_lane;
    if y_total == 0 {
        return None;
    }
    let mut t_lane = 0.0;
    let mut cur = start;
    let mut pb = st.prev_burst;
    for t in &triggers {
        if dist(cur, t.cell) > 0.5 {
            t_lane += leg_time(r, cur, t.cell, None, &remaining, pb, 0.0);
        }
        t_lane += r.p.trigger_s;
        pb = t.cleared.len() as i32;
        cur = t.cell;
    }
    let end = cells[cells.len() - 1];
    if dist(cur, end) > 0.5 {
        t_lane += leg_time(r, cur, end, None, &remaining, pb, 0.0);
    }
    let t_trans_final = t_trans + penalty;
    let rate = y_total as f64 / (t_trans_final + t_lane).max(0.05);
    let d_exit = r.p.exit_weight * (exit_time(r, c, end) - exit_time(r, c, pos));
    let rate_x = exit_aware_rate(y_total, t_trans_final + t_lane, d_exit);
    let single = cells.len() == 1;
    Some(Lane {
        cells,
        dir: d0,
        trans: path,
        yield_: y_total,
        yield_trans: y_trans,
        t_trans: t_trans_final,
        t_lane,
        rate,
        align,
        rate_x,
        d_exit,
        end,
        remaining,
        triggers,
        trans_triggers,
        end_heading: if single { tail } else { d0 },
        end_burst: pb,
        t_start: 0.0,
        run: 0,
        t_pen: penalty,
        end_back: Vec::new(),
        end_since_trig: SHAPE_NO_TRIG,
        cor: -1,
        cand_dir: u8::MAX,
        cand_entry: u32::MAX,
    })
}

fn eval_top_legacy(r: &Room, c: &mut Cache, st: &State, remaining: &[bool], bail: f64, k: i32) -> Vec<Lane> {
    c.disc_gen = c.disc_gen.wrapping_add(1);
    let cands = candidates_legacy(r, c, st, remaining);
    let mut evals: Vec<Lane> = Vec::new();
    for allow_long in [false, true] {
        let mut ok = 0;
        let mut tried = 0;
        for cd in &cands {
            if cd.far {
                continue;
            }
            if ok >= k || tried >= 4 * k {
                break;
            }
            tried += 1;
            if let Some(mut e) = timed!(4, evaluate(r, c, st, &cd.seq, cd.entry, remaining, false, allow_long)) {
                e.cor = cd.cor;
                e.cand_dir = cd.dir;
                e.cand_entry = cd.entry as u32;
                evals.push(e);
                ok += 1;
            }
        }
        if !evals.is_empty() {
            break;
        }
    }
    let mut best_near = 0.0f64;
    for e in &evals {
        best_near = best_near.max(e.rate_x);
    }
    if (evals.is_empty() || best_near < bail) && r.p.allow_fly {
        let mut ok = 0;
        let mut tried = 0;
        for cd in &cands {
            if !cd.far {
                continue;
            }
            if ok >= r.p.far_ok || tried >= r.p.far_tries {
                break;
            }
            tried += 1;
            if let Some(mut e) = timed!(4, evaluate(r, c, st, &cd.seq, cd.entry, remaining, true, true)) {
                e.cor = cd.cor;
                e.cand_dir = cd.dir;
                e.cand_entry = cd.entry as u32;
                evals.push(e);
                ok += 1;
            }
        }
    }
    evals
}

#[allow(clippy::too_many_arguments)]
fn evaluate_shape(
    r: &Room,
    c: &mut Cache,
    st: &State,
    cells: Vec<P>,
    path: Vec<P>,
    mut remaining: Vec<bool>,
    fly_penalty: f64,
    d0: [f64; 2],
    tail: [f64; 2],
    align: f64,
) -> Option<Lane> {
    let mut trans_triggers: Vec<Trigger> = Vec::new();
    let y_trans = if path.len() > 1 {
        sweep(r, c, &path[..path.len() - 1], &mut remaining, &mut trans_triggers)
    } else {
        0
    };
    let mut triggers: Vec<Trigger> = Vec::new();
    let y_lane = sweep(r, c, &cells, &mut remaining, &mut triggers);
    let y_total = y_trans + y_lane;
    if y_total == 0 {
        return None;
    }
    let mut seq: Vec<P> = Vec::with_capacity(st.back.len() + path.len() + cells.len());
    seq.extend_from_slice(&st.back);
    let i0 = seq.len();
    seq.extend_from_slice(&path);
    let split = seq.len() - 1;
    seq.extend_from_slice(&cells[1..]);
    let mut all: Vec<Trigger> = Vec::with_capacity(trans_triggers.len() + triggers.len());
    all.extend(trans_triggers.iter().cloned());
    all.extend(triggers.iter().cloned());
    let mut idx = vec![0usize; all.len()];
    let mut in_a = vec![false; all.len()];
    let mut ptr = i0;
    for i in 0..trans_triggers.len() {
        idx[i] = seq_index(&seq, ptr, trans_triggers[i].cell);
        ptr = idx[i];
        in_a[i] = true;
    }
    ptr = split;
    for i in trans_triggers.len()..all.len() {
        idx[i] = seq_index(&seq, ptr, all[i].cell);
        ptr = idx[i];
    }
    let sc = shape_cost(r, &seq, i0, split, &all, &idx, &in_a, st.since_trig);
    let mut pb = st.prev_burst;
    for t in &triggers {
        pb = t.cleared.len() as i32;
    }
    let end = cells[cells.len() - 1];
    let t_trans = sc[0] + fly_penalty;
    let t_lane = sc[1];
    let rate = y_total as f64 / (t_trans + t_lane).max(0.05);
    let d_exit = r.p.exit_weight * (exit_time(r, c, end) - exit_time(r, c, st.pos));
    let rate_x = exit_aware_rate(y_total, t_trans + t_lane, d_exit);
    let single = cells.len() == 1;
    let end_back: Vec<P> = seq[seq.len().saturating_sub(6)..seq.len() - 1].to_vec();
    Some(Lane {
        cells,
        dir: d0,
        trans: path,
        yield_: y_total,
        yield_trans: y_trans,
        t_trans,
        t_lane,
        rate,
        align,
        rate_x,
        d_exit,
        end,
        remaining,
        triggers,
        trans_triggers,
        end_heading: if single { tail } else { d0 },
        end_burst: pb,
        t_start: 0.0,
        run: 0,
        t_pen: fly_penalty,
        end_back,
        end_since_trig: sc[2],
        cor: -1,
        cand_dir: u8::MAX,
        cand_entry: u32::MAX,
    })
}

fn seq_index(seq: &[P], from: usize, cell: P) -> usize {
    for (j, q) in seq.iter().enumerate().skip(from) {
        if *q == cell {
            return j;
        }
    }
    eprintln!(
        "[Routerunner] shape model: planned click cell {},{},{} is not on its leg; pricing it at leg index {}.",
        cell.x, cell.y, cell.z, from
    );
    from
}

#[inline]
fn round_deg(deg: f64) -> f64 {
    jround(deg * 1e6) as f64 / 1e6
}

#[inline]
pub fn log1p_round(n: usize) -> f64 {
    jround((n as f64).ln_1p() * 1e9) as f64 / 1e9
}

fn h_angle(ax: f64, az: f64, bx: f64, bz: f64, min_len: f64) -> f64 {
    let la = (ax * ax + az * az).sqrt();
    let lb = (bx * bx + bz * bz).sqrt();
    if la < min_len || lb < min_len || la < 1e-9 || lb < 1e-9 {
        return 0.0;
    }
    let cc = (ax * bx + az * bz) / (la * lb);
    round_deg((-1.0f64).max(1.0f64.min(cc)).acos().to_degrees())
}

#[allow(clippy::too_many_arguments)]
fn shape_cost(r: &Room, seq: &[P], i0: usize, split: usize, trig: &[Trigger], idx: &[usize], in_a: &[bool], since0: f64) -> [f64; 3] {
    let c = r.model.shape.as_ref().expect("shape_cost needs the shape model");
    let g = &r.g;
    let k_n = seq.len();
    let mut harc = vec![0.0f64; k_n];
    for j in 1..k_n {
        harc[j] = harc[j - 1] + hdist(seq[j - 1], seq[j]);
    }
    let mut a = 0.0f64;
    let mut b = 0.0f64;
    let mut j = i0;
    while j + 1 < k_n {
        let p = seq[j];
        let q = seq[j + 1];
        let h = harc[j + 1] - harc[j];
        let cl = std::cmp::min(g.clearance_fly_at(p.x, p.y, p.z), g.clearance_fly_at(q.x, q.y, q.z));
        let mut s = (if cl >= 3 {
            c[S_RUN_OPEN]
        } else if cl == 2 {
            c[S_RUN_MID]
        } else {
            c[S_RUN_TIGHT]
        }) * h;
        let dy = q.y - p.y;
        if dy == 1 {
            s += c[S_UP1];
        } else if dy >= 2 {
            s += c[S_UP_SHAFT] * dy as f64;
        } else if (-3..=-1).contains(&dy) {
            s += c[S_DROP_SMALL];
        } else if dy < -3 {
            s += c[S_DROP_BIG] * (-dy) as f64;
        }
        if j + 1 <= split {
            a += s;
        } else {
            b += s;
        }
        j += 1;
    }
    let mut cand: Vec<(f64, usize)> = Vec::new();
    if k_n >= 3 {
        let from = std::cmp::max(2, i0 as i64 - 1) as usize;
        let mut k = from;
        while k + 3 <= k_n {
            let wi = std::cmp::min(3, k);
            let wo = std::cmp::min(3, k_n - 1 - k);
            let pk = seq[k];
            let pa = seq[k - wi];
            let pb = seq[k + wo];
            let ang = h_angle(
                (pk.x - pa.x) as f64,
                (pk.z - pa.z) as f64,
                (pb.x - pk.x) as f64,
                (pb.z - pk.z) as f64,
                1.0,
            );
            if ang >= 20.0 {
                cand.push((ang, k));
            }
            k += 1;
        }
    }
    cand.sort_by(|u, v| if u.0 != v.0 { dcmp(v.0, u.0) } else { v.1.cmp(&u.1) });
    let mut taken = vec![false; k_n];
    let mut turns: Vec<(f64, usize)> = Vec::new();
    for &(ang, k) in &cand {
        let lo = k.saturating_sub(3);
        let hi = std::cmp::min(k_n - 1, k + 3);
        if (lo..=hi).any(|q| taken[q]) {
            continue;
        }
        taken[k] = true;
        turns.push((ang, k));
    }
    turns.sort_by(|u, v| u.1.cmp(&v.1));
    for &(ang, k) in &turns {
        let pk = seq[k];
        let cl = g.clearance_fly_at(pk.x, pk.y, pk.z);
        let tt = if cl <= 1 {
            1.0
        } else if cl == 2 {
            0.5
        } else {
            0.0
        };
        let mut retrace = false;
        if ang >= 135.0 {
            let b0 = k.saturating_sub(4);
            let f1 = std::cmp::min(k_n, k + 4);
            retrace = k > b0 && f1 > k + 1;
            let mut f = k + 1;
            while f < f1 && retrace {
                let mut close = false;
                for gi in b0..k {
                    if hdist(seq[f], seq[gi]) <= 1.5 {
                        close = true;
                        break;
                    }
                }
                retrace = close;
                f += 1;
            }
        }
        let s = if retrace {
            c[S_TA] + c[S_TA_CLR] * tt
        } else {
            (if ang < 60.0 {
                c[S_T20]
            } else if ang < 120.0 {
                c[S_T60]
            } else {
                c[S_T120]
            }) + c[S_TURN_CLR] * (tt * ang / 90.0)
        };
        if k <= split {
            a += s;
        } else {
            b += s;
        }
    }
    let mut has_prev = false;
    let mut prev_arc = 0.0f64;
    for (i, t) in trig.iter().enumerate() {
        let k = idx[i];
        let gap = if has_prev { harc[k] - prev_arc } else { since0 + (harc[k] - harc[i0]) };
        let cell = seq[k];
        let back2 = seq[k.saturating_sub(2)];
        let mut hx = (cell.x - back2.x) as f64;
        let mut hz = (cell.z - back2.z) as f64;
        if (hx * hx + hz * hz).sqrt() < 0.5 {
            let fwd = seq[std::cmp::min(k_n - 1, k + 2)];
            hx = (fwd.x - cell.x) as f64;
            hz = (fwd.z - cell.z) as f64;
        }
        let ch = r.chests[t.chest as usize];
        let vx = (ch.x - cell.x) as f64;
        let vy = (ch.y as f64 + 0.5) - (cell.y as f64 + 1.62);
        let vz = (ch.z - cell.z) as f64;
        let ang = h_angle(hx, hz, vx, vz, 0.5);
        let mut s = c[S_CLICK];
        if (30.0..75.0).contains(&ang) {
            s += c[S_SIDE];
        } else if (75.0..120.0).contains(&ang) {
            s += c[S_WIDE];
        } else if ang >= 120.0 {
            s += c[S_BEHIND];
        }
        if vy > 0.5 {
            s += c[S_ABOVE];
        } else if vy < -2.5 {
            s += c[S_BELOW];
        }
        s += c[S_REACH] * 0.0f64.max((vx * vx + vy * vy + vz * vz).sqrt() - 3.0);
        if gap <= 3.0 {
            s += c[S_BURST];
        }
        s += c[S_SIZE] * log1p_round(t.cleared.len());
        s = 0.0f64.max(s);
        if in_a[i] {
            a += s;
        } else {
            b += s;
        }
        has_prev = true;
        prev_arc = harc[k];
    }
    let since = if has_prev {
        harc[k_n - 1] - prev_arc
    } else {
        since0 + (harc[k_n - 1] - harc[std::cmp::min(i0, k_n - 1)])
    };
    [a, b, since]
}

fn best_lane_legacy(r: &Room, c: &mut Cache, st: &State, remaining: &[bool], depth: i32, bail: f64) -> Option<Lane> {
    let k = if depth > 0 {
        r.p.proxy_top_k
    } else {
        std::cmp::max(3, r.p.proxy_top_k / 2)
    };
    let mut evals = eval_top_legacy(r, c, st, remaining, bail, k);
    if evals.is_empty() {
        return None;
    }
    evals.sort_by(|u, v| dcmp(v.rate_x, u.rate_x));
    if depth <= 0 || !r.p.lookahead {
        return Some(evals.swap_remove(0));
    }
    let mut best: i64 = -1;
    let mut best_score = -1.0f64;
    let n = std::cmp::min(evals.len(), r.p.beam_width.max(0) as usize);
    for i in 0..n {
        let st2 = State {
            pos: evals[i].end,
            heading: Some(evals[i].end_heading),
            prev_burst: evals[i].end_burst,
            back: evals[i].end_back.clone(),
            since_trig: evals[i].end_since_trig,
        };
        let f = {
            let rem = evals[i].remaining.clone();
            best_lane_legacy(r, c, &st2, &rem, depth - 1, bail)
        };
        let score = match f {
            None => evals[i].rate_x,
            Some(f) => {
                let tt = evals[i].t_trans + evals[i].t_lane + f.t_trans + f.t_lane;
                let de = r.p.exit_weight * (exit_time(r, c, f.end) - exit_time(r, c, st.pos));
                exit_aware_rate(evals[i].yield_ + f.yield_, tt, de)
            }
        };
        if score > best_score {
            best_score = score;
            best = i as i64;
        }
    }
    if best < 0 {
        return None;
    }
    Some(evals.swap_remove(best as usize))
}

#[derive(Clone, Copy)]
struct CItem {
    key: f64,
    score: f64,
    ord: u64,
    live: i32,
    ci: u32,
    dir: u8,
    entry: u16,
}

#[inline]
fn item_cmp(a: &CItem, b: &CItem) -> std::cmp::Ordering {
    dcmp(b.key, a.key).then(a.ord.cmp(&b.ord))
}

#[inline]
fn key_before(a_key: f64, a_ord: u64, t: (f64, u64)) -> bool {
    dcmp(t.0, a_key).then(a_ord.cmp(&t.1)) == std::cmp::Ordering::Less
}

#[inline]
fn item_ord(fi: u32, dir: usize, entry: usize) -> u64 {
    ((fi as u64) << 20) | ((dir as u64) << 19) | entry as u64
}

fn corridor_counts(r: &Room, c: &mut Cache, cells: &[P], remaining: &[bool]) {
    let len = cells.len();
    let Cache { rc, scan_stamp, scan_gen, suf, pre, .. } = c;
    if suf.len() < len + 1 {
        suf.resize(len + 1, 0);
        pre.resize(len + 1, 0);
    }
    for pass in 0..2 {
        *scan_gen = scan_gen.wrapping_add(1);
        if *scan_gen == 0 {
            for v in scan_stamp.iter_mut() {
                *v = 0;
            }
            *scan_gen = 1;
        }
        let gen = *scan_gen;
        let mut acc = 0i32;
        for step in 0..len {
            let idx = if pass == 0 { len - 1 - step } else { step };
            let (o, ln) = ensure_reach(r, rc, cells[idx]);
            for j in o..o + ln {
                let i = rc.arena[j as usize] as usize;
                if remaining[i] {
                    let (key, v) = r.chain.pre_key(i);
                    if scan_stamp[key] != gen {
                        scan_stamp[key] = gen;
                        acc += v;
                    }
                }
            }
            if pass == 0 {
                suf[idx] = acc;
            } else {
                pre[idx + 1] = acc;
            }
        }
        if pass == 0 {
            suf[len] = 0;
        } else {
            pre[0] = 0;
        }
    }
}

fn corridor_items(r: &Room, c: &mut Cache, cor: &Corridor, ci: u32, pos: P, remaining: &[bool], out: &mut Vec<CItem>) {
    let len = cor.cells.len();
    corridor_counts(r, c, &cor.cells, remaining);
    let span = std::cmp::max(1, len as i32 - r.p.min_lane_len + 1);
    for dir in 0..2usize {
        let seq: &[P] = if dir == 0 { &cor.cells } else { &cor.rev };
        let mut entry = 0i32;
        while entry < span {
            let e = entry as usize;
            let live = if dir == 0 { c.suf[e] } else { c.pre[len - e] };
            if live != 0 {
                let d = dist(pos, seq[e]);
                let sc = live as f64 / (1.0 + d / 15.0);
                out.push(CItem { key: sc, score: sc, ord: item_ord(cor.fi, dir, e), live, ci, dir: dir as u8, entry: e as u16 });
            }
            entry += r.p.entry_spacing;
        }
    }
}

fn derive_pool(r: &Room, c: &mut Cache, parent: &[CItem], prem: &[bool], rem: &[bool], pos: P) -> Option<Vec<CItem>> {
    if r.full_to_masked.is_empty() {
        return None;
    }
    c.scan_gen = c.scan_gen.wrapping_add(1);
    if c.scan_gen == 0 {
        for v in c.scan_stamp.iter_mut() {
            *v = 0;
        }
        c.scan_gen = 1;
    }
    if c.cor_stamp.len() < r.corridors.len() {
        c.cor_stamp.resize(r.corridors.len(), 0);
    }
    c.cor_gen = c.cor_gen.wrapping_add(1);
    if c.cor_gen == 0 {
        for v in c.cor_stamp.iter_mut() {
            *v = 0;
        }
        c.cor_gen = 1;
    }
    let cg = c.cor_gen;
    for j in 0..rem.len() {
        if rem[j] && !prem[j] {
            eprintln!("[lane_fast] ERROR derive_pool: a chest is live in the child but not in the parent; full scan");
            return None;
        }
        if prem[j] && !rem[j] {
            for k in r.cc_off[j]..r.cc_off[j + 1] {
                let ci = r.full_to_masked[r.cc_list[k as usize] as usize];
                if ci != u32::MAX {
                    c.cor_stamp[ci as usize] = cg;
                }
            }
        }
    }
    let mut out: Vec<CItem> = Vec::with_capacity(parent.len());
    let mut p = 0usize;
    while p < parent.len() {
        let ci = parent[p].ci;
        let mut q = p;
        while q < parent.len() && parent[q].ci == ci {
            q += 1;
        }
        if c.cor_stamp[ci as usize] == cg {
            corridor_items(r, c, &r.corridors[ci as usize], ci, pos, rem, &mut out);
        } else {
            for it in &parent[p..q] {
                let seq = item_seq(r, it);
                let d = dist(pos, seq[it.entry as usize]);
                let sc = it.live as f64 / (1.0 + d / 15.0);
                out.push(CItem { key: sc, score: sc, ..*it });
            }
        }
        p = q;
    }
    Some(out)
}

fn cand_pool(r: &Room, c: &mut Cache, pos: P, remaining: &[bool]) -> Vec<CItem> {
    let mut out: Vec<CItem> = Vec::new();
    for ci in 0..r.corridors.len() {
        corridor_items(r, c, &r.corridors[ci], ci as u32, pos, remaining, &mut out);
    }
    out
}

#[inline]
fn item_seq<'a>(r: &'a Room, it: &CItem) -> &'a [P] {
    let cor = &r.corridors[it.ci as usize];
    if it.dir == 0 {
        &cor.cells
    } else {
        &cor.rev
    }
}

struct CandList {
    items: Vec<CItem>,
    ntop: usize,
    sorted: usize,
    far: Vec<u8>,
    comp: Rc<Vec<u64>>,
    reach: usize,
}

impl CandList {
    fn build(r: &Room, c: &mut Cache, pos: P, remaining: &[bool], mut items: Vec<CItem>) -> CandList {
        let ntop = std::cmp::min(items.len(), (3 * r.p.proxy_top_k).max(0) as usize);
        if ntop > 0 {
            if items.len() > ntop {
                timed!(1, items.select_nth_unstable_by(ntop - 1, item_cmp));
            }
            timed!(1, items[..ntop].sort_unstable_by(item_cmp));
            #[cfg(feature = "prof")]
            let __t = std::time::Instant::now();
            for i in 0..ntop {
                let it = items[i];
                let start = item_seq(r, &it)[it.entry as usize];
                let d = dist(pos, start);
                let te = trans_estimate(r, c, pos, start, remaining);
                items[i].score = (it.live + te) as f64 / (1.0 + d / 15.0);
            }
            #[cfg(feature = "prof")]
            prof::add(2, __t.elapsed().as_secs_f64());
            items[..ntop].sort_by(|u, v| dcmp(v.score, u.score));
        }
        let comp = timed!(13, reachable_from(r, c, pos));
        let n = items.len();
        CandList { items, ntop, sorted: ntop, far: vec![0u8; n], comp, reach: 0 }
    }

    #[inline]
    fn len(&self) -> usize {
        self.items.len()
    }

    fn get(&mut self, r: &Room, j: usize) -> (CItem, bool) {
        while self.sorted <= j {
            let rest = self.items.len() - self.sorted;
            let chunk = std::cmp::max(64, self.sorted).min(rest);
            let tail = &mut self.items[self.sorted..];
            if chunk < rest {
                timed!(1, tail.select_nth_unstable_by(chunk - 1, item_cmp));
            }
            timed!(1, tail[..chunk].sort_unstable_by(item_cmp));
            self.sorted += chunk;
        }
        if j + 1 > self.reach {
            self.reach = j + 1;
        }
        let it = self.items[j];
        if self.far[j] == 0 {
            let s = item_seq(r, &it)[it.entry as usize];
            self.far[j] = if bit(&self.comp, r.g.idx(s.x, s.y, s.z)) { 1 } else { 2 };
        }
        (it, self.far[j] == 2)
    }
}

#[derive(Default)]
struct StateMemo {
    list: Option<CandList>,
    base: Option<Rc<Vec<CItem>>>,
    evals: HashMap<(u64, bool, bool), Option<Lane>>,
}

#[derive(Clone, Copy)]
struct RItem {
    key: f64,
    ord: u64,
    score: f64,
    far: bool,
}

const REC_EXTRA: usize = 16;

pub struct CallRec {
    pos: P,
    rem: Vec<u64>,
    k: i32,
    bail: f64,
    items: Vec<RItem>,
    complete: bool,
    tried: Vec<(u64, bool, bool, Option<f64>)>,
}

fn pack_bits(v: &[bool]) -> Vec<u64> {
    let mut out = vec![0u64; (v.len() + 63) / 64];
    for (i, b) in v.iter().enumerate() {
        if *b {
            out[i >> 6] |= 1u64 << (i & 63);
        }
    }
    out
}

fn unpack_bits(v: &[u64], n: usize, out: &mut Vec<bool>) {
    out.clear();
    out.extend((0..n).map(|i| v[i >> 6] & (1u64 << (i & 63)) != 0));
}

#[allow(clippy::too_many_arguments)]
fn eval_memo(
    r: &Room,
    c: &mut Cache,
    st: &State,
    it: &CItem,
    remaining: &[bool],
    far: bool,
    allow_long: bool,
    memo: &mut StateMemo,
) -> Option<Lane> {
    let key = (it.ord, far, allow_long);
    if let Some(v) = memo.evals.get(&key) {
        return v.clone();
    }
    let seq = item_seq(r, it);
    let res = timed!(4, evaluate(r, c, st, seq, it.entry as usize, remaining, far, allow_long)).map(|mut e| {
        e.cor = it.ci as i32;
        e.cand_dir = it.dir;
        e.cand_entry = it.entry as u32;
        e
    });
    memo.evals.insert(key, res.clone());
    res
}

#[allow(clippy::too_many_arguments)]
fn eval_top_fast(
    r: &Room,
    c: &mut Cache,
    st: &State,
    remaining: &[bool],
    bail: f64,
    k: i32,
    memo: &mut StateMemo,
    rec: &mut Option<&mut Vec<CallRec>>,
) -> Vec<Lane> {
    c.disc_gen = c.disc_gen.wrapping_add(1);
    let mut tried_log: Vec<(u64, bool, bool, Option<f64>)> = Vec::new();
    let logging = rec.is_some();
    let mut list = match memo.list.take() {
        Some(l) => l,
        None => {
            let base = match &memo.base {
                Some(b) => b.clone(),
                None => {
                    let b = Rc::new(timed!(0, cand_pool(r, c, st.pos, remaining)));
                    memo.base = Some(b.clone());
                    b
                }
            };
            CandList::build(r, c, st.pos, remaining, base.to_vec())
        }
    };
    let mut evals: Vec<Lane> = Vec::new();
    for allow_long in [false, true] {
        let mut ok = 0;
        let mut tried = 0;
        for j in 0..list.len() {
            let (it, far) = list.get(r, j);
            if far {
                continue;
            }
            if ok >= k || tried >= 4 * k {
                break;
            }
            tried += 1;
            let res = eval_memo(r, c, st, &it, remaining, false, allow_long, memo);
            if logging {
                tried_log.push((it.ord, false, allow_long, res.as_ref().map(|e| e.rate_x)));
            }
            if let Some(e) = res {
                evals.push(e);
                ok += 1;
            }
        }
        if !evals.is_empty() {
            break;
        }
    }
    let mut best_near = 0.0f64;
    for e in &evals {
        best_near = best_near.max(e.rate_x);
    }
    if (evals.is_empty() || best_near < bail) && r.p.allow_fly {
        let mut ok = 0;
        let mut tried = 0;
        for j in 0..list.len() {
            let (it, far) = list.get(r, j);
            if !far {
                continue;
            }
            if ok >= r.p.far_ok || tried >= r.p.far_tries {
                break;
            }
            tried += 1;
            let res = eval_memo(r, c, st, &it, remaining, true, true, memo);
            if logging {
                tried_log.push((it.ord, true, true, res.as_ref().map(|e| e.rate_x)));
            }
            if let Some(e) = res {
                evals.push(e);
                ok += 1;
            }
        }
    }
    if let Some(rv) = rec.as_mut() {
        let m = (std::cmp::max(list.ntop, list.reach) + REC_EXTRA).min(list.len());
        let reach = list.reach;
        if m > 0 {
            list.get(r, m - 1);
        }
        list.reach = reach;
        let mut items: Vec<RItem> = Vec::with_capacity(m);
        for j in 0..m {
            let (it, far) = list.get(r, j);
            let score = if j < list.ntop {
                it.score
            } else if j < list.ntop + REC_EXTRA {
                let start = item_seq(r, &it)[it.entry as usize];
                let d = dist(st.pos, start);
                let te = trans_estimate(r, c, st.pos, start, remaining);
                (it.live + te) as f64 / (1.0 + d / 15.0)
            } else {
                f64::NAN
            };
            items.push(RItem { key: it.key, ord: it.ord, score, far });
        }
        list.reach = reach;
        let nt = list.ntop.min(m);
        items[..nt].sort_by(|a, b| dcmp(b.key, a.key).then(a.ord.cmp(&b.ord)));
        rv.push(CallRec {
            pos: st.pos,
            rem: pack_bits(remaining),
            k,
            bail,
            items,
            complete: m >= list.len(),
            tried: tried_log,
        });
    }
    memo.list = Some(list);
    evals
}

#[allow(clippy::too_many_arguments)]
fn best_lane_fast(
    r: &Room,
    c: &mut Cache,
    workers: &mut [Cache],
    st: &State,
    remaining: &[bool],
    depth: i32,
    bail: f64,
    memo: &mut StateMemo,
    rec: &mut Option<&mut Vec<CallRec>>,
) -> (Option<Lane>, Option<StateMemo>) {
    let k = if depth > 0 {
        r.p.proxy_top_k
    } else {
        std::cmp::max(3, r.p.proxy_top_k / 2)
    };
    let mut evals = eval_top_fast(r, c, st, remaining, bail, k, memo, rec);
    if evals.is_empty() {
        return (None, None);
    }
    evals.sort_by(|u, v| dcmp(v.rate_x, u.rate_x));
    if depth <= 0 || !r.p.lookahead {
        return (Some(evals.swap_remove(0)), None);
    }
    let mut best: i64 = -1;
    let mut best_score = -1.0f64;
    let n = std::cmp::min(evals.len(), r.p.beam_width.max(0) as usize);
    let mut memos: Vec<StateMemo> = Vec::with_capacity(n);
    let mut follow: Vec<Option<Lane>> = Vec::with_capacity(n);
    let look = |r: &Room, c: &mut Cache, ev: &Lane, base: &Option<Rc<Vec<CItem>>>, rec: &mut Option<&mut Vec<CallRec>>| {
        let st2 = State {
            pos: ev.end,
            heading: Some(ev.end_heading),
            prev_burst: ev.end_burst,
            back: ev.end_back.clone(),
            since_trig: ev.end_since_trig,
        };
        let mut m2 = StateMemo::default();
        if let Some(b) = base {
            m2.base = timed!(0, derive_pool(r, c, b, remaining, &ev.remaining, st2.pos)).map(Rc::new);
        }
        let (f, _) = best_lane_fast(r, c, &mut [], &st2, &ev.remaining, depth - 1, bail, &mut m2, rec);
        (f, m2)
    };
    if workers.is_empty() || n < 2 {
        for ev in evals.iter().take(n) {
            let (f, m2) = look(r, c, ev, &memo.base, rec);
            follow.push(f);
            memos.push(m2);
        }
    } else {
        let logging = rec.is_some();
        let base = &memo.base;
        let look = &look;
        let evs = &evals;
        let mut out: Vec<(Option<Lane>, StateMemo, Vec<CallRec>)> = Vec::with_capacity(n);
        let mut i0 = 0usize;
        while i0 < n {
            let batch = std::cmp::min(n - i0, workers.len() + 1);
            let res: Vec<(Option<Lane>, StateMemo, Vec<CallRec>)> = std::thread::scope(|sc| {
                let mut hs = Vec::new();
                for (w, wc) in workers.iter_mut().take(batch - 1).enumerate() {
                    let ev = &evs[i0 + 1 + w];
                    hs.push(sc.spawn(move || {
                        let mut recs: Vec<CallRec> = Vec::new();
                        let (f, m2) = {
                            let mut rr: Option<&mut Vec<CallRec>> = if logging { Some(&mut recs) } else { None };
                            look(r, wc, ev, base, &mut rr)
                        };
                        (f, m2, recs)
                    }));
                }
                let mut recs: Vec<CallRec> = Vec::new();
                let (f, m2) = {
                    let mut rr: Option<&mut Vec<CallRec>> = if logging { Some(&mut recs) } else { None };
                    look(r, c, &evs[i0], base, &mut rr)
                };
                let mut v = vec![(f, m2, recs)];
                for h in hs {
                    v.push(h.join().expect("lookahead worker"));
                }
                v
            });
            out.extend(res);
            i0 += batch;
        }
        for (f, m2, recs) in out {
            if let Some(rv) = rec.as_mut() {
                rv.extend(recs);
            }
            follow.push(f);
            memos.push(m2);
        }
    }
    for i in 0..n {
        let f = follow[i].take();
        let score = match f {
            None => evals[i].rate_x,
            Some(f) => {
                let tt = evals[i].t_trans + evals[i].t_lane + f.t_trans + f.t_lane;
                let de = r.p.exit_weight * (exit_time(r, c, f.end) - exit_time(r, c, st.pos));
                exit_aware_rate(evals[i].yield_ + f.yield_, tt, de)
            }
        };
        if score > best_score {
            best_score = score;
            best = i as i64;
        }
    }
    if best < 0 {
        return (None, None);
    }
    let m = memos.swap_remove(best as usize);
    (Some(evals.swap_remove(best as usize)), Some(m))
}

struct Resume {
    lanes: Vec<Lane>,
    heat: Vec<Vec<(u32, usize)>>,
    prefix: Vec<(i32, f64)>,
    opportunity: f64,
    bail: f64,
}

#[derive(Default)]
struct Trace {
    steps: Vec<Vec<CallRec>>,
}

fn first_affected(r: &Room, c: &mut Cache, full: &[Corridor], d: &mut DeltaState, mask: &[bool]) -> usize {
    let removed: Vec<bool> = (0..mask.len()).map(|i| d.mask[i] && !mask[i]).collect();
    let added: Vec<usize> = (0..mask.len()).filter(|&i| !d.mask[i] && mask[i]).collect();
    let mut updates: Vec<(usize, usize, Vec<RItem>)> = Vec::new();
    let mut first = d.trace.steps.len();
    'steps: for (s, recs) in d.trace.steps.iter().enumerate() {
        for (ri, rec) in recs.iter().enumerate() {
            match replay_same(r, c, full, rec, &removed, &added) {
                None => {
                    first = s;
                    break 'steps;
                }
                Some(None) => {}
                Some(Some(items)) => updates.push((s, ri, items)),
            }
        }
    }
    for (s, ri, items) in updates {
        if s < first {
            d.trace.steps[s][ri].items = items;
        }
    }
    first
}

fn replay_same(
    r: &Room,
    c: &mut Cache,
    full: &[Corridor],
    rec: &CallRec,
    removed: &[bool],
    added: &[usize],
) -> Option<Option<Vec<RItem>>> {
    let fi_of = |ord: u64| (ord >> 20) as usize;
    let mut changed = rec.items.iter().any(|it| removed[fi_of(it.ord)]);
    let mut its: Vec<RItem> = rec.items.iter().filter(|it| !removed[fi_of(it.ord)]).cloned().collect();
    let last = rec.items.last().map(|it| (it.key, it.ord));
    if !added.is_empty() {
        let mut rem: Vec<bool> = Vec::new();
        unpack_bits(&rec.rem, r.chests.len(), &mut rem);
        let mut cand: Vec<CItem> = Vec::new();
        let mut comp: Option<Rc<Vec<u64>>> = None;
        for &fi in added {
            cand.clear();
            corridor_items(r, c, &full[fi], u32::MAX, rec.pos, &rem, &mut cand);
            for it in &cand {
                let inside = rec.complete || last.map_or(true, |t| key_before(it.key, it.ord, t));
                if !inside {
                    continue;
                }
                changed = true;
                let cor = &full[fi];
                let seq: &[P] = if it.dir == 0 { &cor.cells } else { &cor.rev };
                let start = seq[it.entry as usize];
                if comp.is_none() {
                    comp = Some(reachable_from(r, c, rec.pos));
                }
                let far = !bit(comp.as_ref().expect("set"), r.g.idx(start.x, start.y, start.z));
                let d = dist(rec.pos, start);
                let te = trans_estimate(r, c, rec.pos, start, &rem);
                let score = (it.live + te) as f64 / (1.0 + d / 15.0);
                its.push(RItem { key: it.key, ord: it.ord, score, far });
            }
        }
    }
    if !changed {
        return Some(None);
    }
    its.sort_by(|a, b| dcmp(b.key, a.key).then(a.ord.cmp(&b.ord)));
    let prefix = its.clone();
    let block = (3 * r.p.proxy_top_k).max(0) as usize;
    let ntop = if its.len() >= block {
        block
    } else if rec.complete {
        its.len()
    } else {
        return None;
    };
    if its[..ntop].iter().any(|it| it.score.is_nan()) {
        return None;
    }
    its[..ntop].sort_by(|u, v| dcmp(v.score, u.score));
    let k = rec.k;
    let mut pos = 0usize;
    let mut n_evals = 0usize;
    let mut best_near = 0.0f64;
    for allow_long in [false, true] {
        let mut ok = 0;
        let mut tried = 0;
        let mut j = 0usize;
        loop {
            if j >= its.len() {
                if rec.complete {
                    break;
                }
                return None;
            }
            let it = its[j];
            j += 1;
            if it.far {
                continue;
            }
            if ok >= k || tried >= 4 * k {
                break;
            }
            tried += 1;
            match rec.tried.get(pos) {
                Some(&(o, f, l, res)) if o == it.ord && !f && l == allow_long => {
                    pos += 1;
                    if let Some(rx) = res {
                        ok += 1;
                        n_evals += 1;
                        best_near = best_near.max(rx);
                    }
                }
                _ => return None,
            }
        }
        if n_evals > 0 {
            break;
        }
    }
    if (n_evals == 0 || best_near < rec.bail) && r.p.allow_fly {
        let mut ok = 0;
        let mut tried = 0;
        let mut j = 0usize;
        loop {
            if j >= its.len() {
                if rec.complete {
                    break;
                }
                return None;
            }
            let it = its[j];
            j += 1;
            if !it.far {
                continue;
            }
            if ok >= r.p.far_ok || tried >= r.p.far_tries {
                break;
            }
            tried += 1;
            match rec.tried.get(pos) {
                Some(&(o, f, l, res)) if o == it.ord && f && l => {
                    pos += 1;
                    if res.is_some() {
                        ok += 1;
                    }
                }
                _ => return None,
            }
        }
    }
    if pos == rec.tried.len() {
        Some(Some(prefix))
    } else {
        None
    }
}

fn heat(r: &Room, c: &mut Cache, remaining: &[bool], cells: &[P]) -> Vec<(u32, usize)> {
    let mut out: Vec<(u32, usize)> = Vec::new();
    c.chest_gen = c.chest_gen.wrapping_add(1);
    let gen = c.chest_gen;
    for &cell in cells {
        let (o, ln) = ensure_reach(r, &mut c.rc, cell);
        for j in o..o + ln {
            let i = c.rc.arena[j as usize];
            if remaining[i as usize] && c.chest_stamp[i as usize] != gen {
                c.chest_stamp[i as usize] = gen;
                let n = r.chain.clear_from(i, remaining, &mut c.cs).len();
                out.push((i, n));
            }
        }
    }
    out
}

fn merge_runs(r: &Room, plan: &mut Plan) {
    let mut tmp: Vec<Vec<usize>> = Vec::new();
    let mut run_len = 0.0f64;
    for k in 0..plan.lanes.len() {
        let trans_len = walk_length(&plan.lanes[k].trans);
        let lane_len = trans_len + walk_length(&plan.lanes[k].cells);
        let same = k > 0
            && (r.p.point_mode || trans_len <= r.p.merge_trans)
            && angle2(plan.lanes[k - 1].dir, plan.lanes[k].dir) <= r.p.turn_cap
            && run_len + lane_len <= r.p.max_run_len;
        if !tmp.is_empty() && same {
            tmp.last_mut().expect("non-empty").push(k);
            run_len += lane_len;
        } else {
            tmp.push(vec![k]);
            run_len = lane_len;
        }
    }
    for (ri, arr) in tmp.iter().enumerate() {
        for &k in arr {
            plan.lanes[k].run = ri;
        }
    }
    plan.runs = tmp;
}

fn exit_probe(r: &Room, c: &mut Cache, st: &State, exit: P, remaining_in: &[bool]) -> (f64, i32) {
    let mut remaining = remaining_in.to_vec();
    let (exit_path, _) = exit_leg(r, c, st.pos, exit);
    let mut y_exit = 0;
    let mut t_exit;
    if r.model.shape.is_none() {
        t_exit = match &exit_path {
            Some(p) => leg_time(r, st.pos, exit, Some(p), &remaining, st.prev_burst, 0.0),
            None => 0.0,
        };
        if let Some(p) = &exit_path {
            if p.len() > 1 {
                let tailcells: Vec<P> = p[1..].to_vec();
                let mut trg: Vec<Trigger> = Vec::new();
                let y = sweep(r, c, &tailcells, &mut remaining, &mut trg);
                t_exit += r.p.trigger_s * trg.len() as f64;
                y_exit += y;
            }
        }
    } else {
        t_exit = 0.0;
        if let Some(p) = &exit_path {
            let mut trg: Vec<Trigger> = Vec::new();
            if p.len() > 1 {
                let tailcells: Vec<P> = p[1..].to_vec();
                let y = sweep(r, c, &tailcells, &mut remaining, &mut trg);
                y_exit += y;
            }
            let mut seq: Vec<P> = Vec::with_capacity(st.back.len() + p.len());
            seq.extend_from_slice(&st.back);
            let i0 = seq.len();
            seq.extend_from_slice(p);
            let n = trg.len();
            let mut idx = vec![0usize; n];
            let in_a = vec![true; n];
            let mut ptr = std::cmp::min(i0 + 1, seq.len() - 1);
            for i in 0..n {
                idx[i] = seq_index(&seq, ptr, trg[i].cell);
                ptr = idx[i];
            }
            let split = seq.len() - 1;
            let sc = shape_cost(r, &seq, i0, split, &trg, &idx, &in_a, st.since_trig);
            t_exit = sc[0] + sc[1];
        }
    }
    (t_exit, y_exit)
}

#[allow(clippy::too_many_arguments)]
fn plan_impl(
    r: &Room,
    c: &mut Cache,
    workers: &mut [Cache],
    entrance: P,
    exit: P,
    remaining_in: Vec<bool>,
    resume: Option<Resume>,
    mut trace: Option<&mut Trace>,
) -> Plan {
    let ek = ckey(exit);
    if c.exit_field.is_none() || c.exit_field_key != ek {
        c.exit_field = Some(Rc::new(grid::exit_field(&r.g, &r.succ, exit)));
        c.exit_field_key = ek;
        c.exit_cell = exit;
        for v in c.exit_time.iter_mut() {
            *v = f64::NAN;
        }
    }
    for w in workers.iter_mut() {
        if w.exit_field_key != ek {
            w.exit_field = c.exit_field.clone();
            w.exit_field_key = ek;
            w.exit_cell = exit;
            for v in w.exit_time.iter_mut() {
                *v = f64::NAN;
            }
        }
    }
    let live: i32 = (0..remaining_in.len()).filter(|&i| remaining_in[i]).map(|i| r.chain.value(i)).sum();
    let mut remaining = remaining_in.clone();
    let mut st = State { pos: entrance, heading: None, prev_burst: 0, back: Vec::new(), since_trig: SHAPE_NO_TRIG };
    let mut plan = Plan { n_corridors: r.corridors.len(), ..Default::default() };
    let legacy = r.p.point_mode || std::env::var("LF_LEGACY").is_ok();
    let mut memo = StateMemo::default();
    let mut t = 0.0f64;
    let fixed0 = match &r.model.shape {
        Some(cf) => cf[S_ROOM_FIXED],
        None => 0.0,
    };
    if let Some(rs) = resume {
        plan.opportunity = rs.opportunity;
        plan.bail = rs.bail;
        plan.heat = rs.heat;
        plan.prefix = rs.prefix;
        for e in rs.lanes {
            t += e.t_trans + e.t_lane;
            plan.yield_total += e.yield_;
            remaining.clear();
            remaining.extend_from_slice(&e.remaining);
            st = State {
                pos: e.end,
                heading: Some(e.end_heading),
                prev_burst: e.end_burst,
                back: e.end_back.clone(),
                since_trig: e.end_since_trig,
            };
            plan.lanes.push(e);
        }
        if let Some(tr) = trace.as_mut() {
            tr.steps.truncate(plan.lanes.len());
        }
    } else {
        if let Some(tr) = trace.as_mut() {
            tr.steps.clear();
            tr.steps.push(Vec::new());
        }
        let evs = if legacy {
            timed!(11, eval_top_legacy(r, c, &st, &remaining, 0.0, r.p.proxy_top_k))
        } else {
            let mut rec: Option<&mut Vec<CallRec>> = trace.as_mut().map(|tr| tr.steps.last_mut().expect("step 0"));
            timed!(11, eval_top_fast(r, c, &st, &remaining, 0.0, r.p.proxy_top_k, &mut memo, &mut rec))
        };
        let mut first: Vec<f64> = evs.iter().map(|e| e.rate).collect();
        if !first.is_empty() {
            first.sort_by(|a, b| dcmp(*a, *b));
            plan.opportunity = first[(0.75 * (first.len() - 1) as f64).floor() as usize];
        }
        plan.opportunity = plan.opportunity.max(r.p.opportunity_floor);
        plan.bail = (r.p.bail_aggression * plan.opportunity).max(r.p.bail_floor);
        if c.record_prefix {
            let (te, ye) = timed!(8, exit_probe(r, c, &st, exit, &remaining));
            plan.prefix.push((ye, te + fixed0));
        }
    }
    while (plan.lanes.len() as i32) < r.p.max_lanes {
        let e = if legacy {
            best_lane_legacy(r, c, &st, &remaining, 1, plan.bail)
        } else {
            if let Some(tr) = trace.as_mut() {
                if tr.steps.len() <= plan.lanes.len() {
                    tr.steps.push(Vec::new());
                }
            }
            let mut rec: Option<&mut Vec<CallRec>> = trace.as_mut().map(|tr| tr.steps.last_mut().expect("step"));
            let (e, m) = best_lane_fast(r, c, workers, &st, &remaining, 1, plan.bail, &mut memo, &mut rec);
            memo = m.unwrap_or_default();
            e
        };
        let first_exempt = plan.lanes.is_empty() && r.p.opportunity_floor <= 0.0;
        let mut e = match e {
            None => break,
            Some(e) => e,
        };
        if !first_exempt && e.rate_x < plan.bail {
            break;
        }
        let mut heat_cells = e.trans.clone();
        heat_cells.extend_from_slice(&e.cells);
        let h = timed!(9, heat(r, c, &remaining, &heat_cells));
        plan.heat.push(h);
        e.t_start = t;
        t += e.t_trans + e.t_lane;
        plan.yield_total += e.yield_;
        remaining = e.remaining.clone();
        st = State {
            pos: e.end,
            heading: Some(e.end_heading),
            prev_burst: e.end_burst,
            back: e.end_back.clone(),
            since_trig: e.end_since_trig,
        };
        plan.lanes.push(e);
        if c.record_prefix {
            let (te, ye) = timed!(8, exit_probe(r, c, &st, exit, &remaining));
            plan.prefix.push((plan.yield_total + ye, t + te + fixed0));
        }
    }
    let (exit_leg_path, how) = timed!(14, exit_leg(r, c, st.pos, exit));
    let exit_path: Option<Vec<P>> = exit_leg_path.map(|p| p.as_ref().clone());
    plan.exit_hop = how == ExitHow::TakeOff || how == ExitHow::Flight5;
    plan.exit_straight = how == ExitHow::Straight;
    let mut t_exit;
    if r.model.shape.is_none() {
        t_exit = match &exit_path {
            Some(p) => leg_time(r, st.pos, exit, Some(p), &remaining, st.prev_burst, 0.0),
            None => 0.0,
        };
        if let Some(p) = &exit_path {
            if p.len() > 1 {
                let tailcells: Vec<P> = p[1..].to_vec();
                let mut trg: Vec<Trigger> = Vec::new();
                let y = sweep(r, c, &tailcells, &mut remaining, &mut trg);
                t_exit += r.p.trigger_s * trg.len() as f64;
                plan.yield_total += y;
                plan.exit_triggers = trg;
            }
        }
    } else {
        t_exit = 0.0;
        if let Some(p) = &exit_path {
            if p.len() > 1 {
                let tailcells: Vec<P> = p[1..].to_vec();
                let mut trg: Vec<Trigger> = Vec::new();
                let y = sweep(r, c, &tailcells, &mut remaining, &mut trg);
                plan.yield_total += y;
                plan.exit_triggers = trg;
            }
            let mut seq: Vec<P> = Vec::with_capacity(st.back.len() + p.len());
            seq.extend_from_slice(&st.back);
            let i0 = seq.len();
            seq.extend_from_slice(p);
            let n = plan.exit_triggers.len();
            let mut idx = vec![0usize; n];
            let in_a = vec![true; n];
            let mut ptr = std::cmp::min(i0 + 1, seq.len() - 1);
            for i in 0..n {
                idx[i] = seq_index(&seq, ptr, plan.exit_triggers[i].cell);
                ptr = idx[i];
            }
            let split = seq.len() - 1;
            let sc = shape_cost(r, &seq, i0, split, &plan.exit_triggers, &idx, &in_a, st.since_trig);
            t_exit = sc[0] + sc[1];
        }
    }
    plan.exit_path = exit_path;
    plan.t_exit = t_exit;
    let fixed = match &r.model.shape {
        Some(cf) => cf[S_ROOM_FIXED],
        None => 0.0,
    };
    plan.t_total = t + t_exit + fixed;
    plan.cover = if live == 0 {
        0.0
    } else {
        plan.yield_total as f64 / live as f64
    };
    merge_runs(r, &mut plan);
    ghost(r, &mut plan, entrance);
    plan
}

struct Ghost {
    t: f64,
    pos: P,
    yaw: f64,
    rnd: JavaRandom,
}

fn ghost(r: &Room, plan: &mut Plan, entrance: P) {
    let mut gh = Ghost {
        t: 0.0,
        pos: entrance,
        yaw: 0.0,
        rnd: JavaRandom::new(r.p.seed),
    };
    for li in 0..plan.lanes.len() {
        plan.lane_t.push(gh.t * 1000.0);
        let mut pts = vec![gh.pos];
        pts.extend_from_slice(&plan.lanes[li].trans);
        let secs = plan.lanes[li].t_trans;
        let trans_triggers = plan.lanes[li].trans_triggers.clone();
        walk(r, plan, &mut gh, &pts, secs, &trans_triggers);
        let cells = plan.lanes[li].cells.clone();
        let mut cur = cells[0];
        let mut pb = 0;
        let mut idx: HashMap<i64, usize> = HashMap::new();
        for (k, cell) in cells.iter().enumerate() {
            idx.insert(ckey(*cell), k);
        }
        let triggers = plan.lanes[li].triggers.clone();
        let rem = plan.lanes[li].remaining.clone();
        for tr in &triggers {
            let i0 = *idx.get(&ckey(cur)).unwrap_or(&0);
            let i1 = *idx.get(&ckey(tr.cell)).unwrap_or(&0);
            let seg: Vec<P> = cells[std::cmp::min(i0, i1)..i1 + 1].to_vec();
            if seg.len() >= 2 {
                let s = leg_time(r, cur, tr.cell, None, &rem, pb, 0.0);
                walk(r, plan, &mut gh, &seg, s, &[]);
            }
            fire(r, plan, &mut gh, tr.cell, tr.chest, &tr.cleared);
            pb = tr.cleared.len() as i32;
            cur = tr.cell;
            gh.pos = cur;
        }
        let start = *idx.get(&ckey(cur)).unwrap_or(&0);
        let tail: Vec<P> = cells[start..].to_vec();
        if tail.len() >= 2 {
            let s = leg_time(r, cur, cells[cells.len() - 1], None, &rem, pb, 0.0);
            walk(r, plan, &mut gh, &tail, s, &[]);
        }
    }
    if let Some(ep) = plan.exit_path.clone() {
        let mut pts = vec![gh.pos];
        pts.extend_from_slice(&ep);
        let secs = plan.t_exit;
        let trg = plan.exit_triggers.clone();
        walk(r, plan, &mut gh, &pts, secs, &trg);
    }
}

fn fire(r: &Room, plan: &mut Plan, gh: &mut Ghost, cell: P, chest: u32, cleared: &[u32]) {
    let c = r.chests[chest as usize];
    let yw = ((-(c.x - cell.x)) as f64)
        .atan2((c.z - cell.z) as f64)
        .to_degrees();
    let h = hypot2((c.x - cell.x) as f64, (c.z - cell.z) as f64);
    let pitch = -((c.y as f64 - (cell.y as f64 + 1.62))
        .atan2(if h == 0.0 { 0.1 } else { h })
        .to_degrees());
    plan.ghost.push([
        gh.t * 1000.0,
        cell.x as f64 + 0.5,
        cell.y as f64,
        cell.z as f64 + 0.5,
        yw,
        pitch,
    ]);
    plan.clears.push((gh.t * 1000.0, chest, cleared.to_vec()));
    gh.t += r.p.trigger_s * r.p.time_scale;
}

fn walk(r: &Room, plan: &mut Plan, gh: &mut Ghost, pts: &[P], secs: f64, triggers: &[Trigger]) {
    let mut keys: Vec<i64> = Vec::new();
    let mut groups: Vec<Vec<Trigger>> = Vec::new();
    let mut alive: Vec<bool> = Vec::new();
    for tr in triggers {
        let k = ckey(tr.cell);
        match keys.iter().position(|x| *x == k) {
            Some(i) => groups[i].push(tr.clone()),
            None => {
                keys.push(k);
                groups.push(vec![tr.clone()]);
                alive.push(true);
            }
        }
    }
    if pts.len() < 2 {
        for oi in java_hashmap_order(&keys) {
            for tr in groups[oi as usize].clone() {
                fire(r, plan, gh, tr.cell, tr.chest, &tr.cleared);
            }
        }
        return;
    }
    let mut l = 0.0f64;
    for i in 1..pts.len() {
        l += dist(pts[i - 1], pts[i]);
    }
    let noise = if r.p.ghost_noise > 0.0 {
        (gh.rnd.next_gaussian() * r.p.ghost_noise * r.model.sigma).exp()
    } else {
        1.0
    };
    let secs = secs * r.p.time_scale * noise;
    let v = if l > 0.0 { l / secs.max(0.05) } else { 1.0 };
    for i in 1..pts.len() {
        let a = pts[i - 1];
        let b = pts[i];
        let d = dist(a, b);
        gh.yaw = ((-(b.x - a.x)) as f64)
            .atan2((b.z - a.z) as f64)
            .to_degrees();
        plan.ghost.push([
            gh.t * 1000.0,
            a.x as f64 + 0.5,
            a.y as f64,
            a.z as f64 + 0.5,
            gh.yaw,
            0.0,
        ]);
        let ka = ckey(a);
        if let Some(gi) = keys.iter().position(|x| *x == ka) {
            if alive[gi] {
                alive[gi] = false;
                for tr in groups[gi].clone() {
                    fire(r, plan, gh, a, tr.chest, &tr.cleared);
                }
            }
        }
        gh.t += d / v;
        gh.pos = b;
    }
    for oi in java_hashmap_order(&keys) {
        if alive[oi as usize] {
            let pos = gh.pos;
            for tr in groups[oi as usize].clone() {
                fire(r, plan, gh, pos, tr.chest, &tr.cleared);
            }
        }
    }
    let gp = gh.pos;
    plan.ghost.push([
        gh.t * 1000.0,
        gp.x as f64 + 0.5,
        gp.y as f64,
        gp.z as f64 + 0.5,
        gh.yaw,
        0.0,
    ]);
}

pub mod route;

struct JavaRandom {
    seed: i64,
    next_gaussian: Option<f64>,
}

impl JavaRandom {
    fn new(seed: i64) -> JavaRandom {
        JavaRandom {
            seed: (seed ^ 0x5DEECE66D) & ((1i64 << 48) - 1),
            next_gaussian: None,
        }
    }

    fn next(&mut self, bits: i32) -> i32 {
        self.seed = self
            .seed
            .wrapping_mul(0x5DEECE66D)
            .wrapping_add(0xB)
            & ((1i64 << 48) - 1);
        (self.seed >> (48 - bits)) as i32
    }

    fn next_double(&mut self) -> f64 {
        let hi = (self.next(26) as i64) << 27;
        let lo = self.next(27) as i64;
        (hi + lo) as f64 * (1.0 / (1i64 << 53) as f64)
    }

    fn next_gaussian(&mut self) -> f64 {
        if let Some(g) = self.next_gaussian.take() {
            return g;
        }
        loop {
            let v1 = 2.0 * self.next_double() - 1.0;
            let v2 = 2.0 * self.next_double() - 1.0;
            let s = v1 * v1 + v2 * v2;
            if s < 1.0 && s != 0.0 {
                let multiplier = (-2.0 * s.ln() / s).sqrt();
                self.next_gaussian = Some(v2 * multiplier);
                return v1 * multiplier;
            }
        }
    }
}
