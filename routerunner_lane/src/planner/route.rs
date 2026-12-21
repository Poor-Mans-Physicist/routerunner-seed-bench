use super::*;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Step {
    Lane { cor: u32, dir: u8, entry: u16 },
    Point { cell: P },
}

impl Clone for State {
    fn clone(&self) -> State {
        State { pos: self.pos, heading: self.heading, prev_burst: self.prev_burst, back: self.back.clone(), since_trig: self.since_trig }
    }
}

#[derive(Clone)]
pub struct Snap {
    st: State,
    pub rem: Vec<bool>,
    pub y: i32,
    pub t: f64,
}

impl Snap {
    pub fn pos(&self) -> P {
        self.st.pos
    }
}

#[derive(Clone)]
pub struct Route {
    pub steps: Vec<Step>,
    pub snaps: Vec<Snap>,
    pub prefix: Vec<(i32, f64)>,
    pub ends: Vec<P>,
    pub exit: P,
    pub cap: bool,
}

pub struct Tail {
    pub from: usize,
    pub steps: Vec<Step>,
    pub snaps: Vec<Snap>,
    pub prefix: Vec<(i32, f64)>,
    pub ends: Vec<P>,
    pub dead: usize,
    pub evals: u64,
    pub probes: u64,
}

pub struct StepDetail {
    pub step: Step,
    pub far: bool,
    pub flight: bool,
    pub trans_len: f64,
    pub yield_: i32,
    pub yield_trans: i32,
    pub t_trans: f64,
    pub t_lane: f64,
}

pub struct Solo {
    pub yield_: i32,
    pub clicks: usize,
    pub cleared: Vec<u32>,
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum StepRate {
    Dead,
    NoLane,
    Rate(f64),
}

pub struct Work {
    pub dead: usize,
    pub evals: u64,
    pub probes: u64,
}

fn best_of<'a, I: Iterator<Item = &'a (i32, f64)>>(it: I, lam: f64) -> (f64, usize) {
    let mut best = (f64::MIN, 0usize);
    for (k, (y, t)) in it.enumerate() {
        let s = *y as f64 - lam * *t;
        if s > best.0 {
            best = (s, k);
        }
    }
    best
}

impl Route {
    pub fn len(&self) -> usize {
        self.steps.len()
    }

    pub fn is_empty(&self) -> bool {
        self.steps.is_empty()
    }

    pub fn best(&self, lam: f64) -> (f64, usize) {
        best_of(self.prefix.iter(), lam)
    }

    pub fn best_with(&self, tail: &Tail, lam: f64) -> (f64, usize) {
        best_of(self.prefix[..=tail.from].iter().chain(tail.prefix.iter()), lam)
    }

    pub fn splice(&mut self, tail: Tail) {
        let p = tail.from;
        self.steps.truncate(p);
        self.steps.extend(tail.steps);
        self.snaps.truncate(p + 1);
        self.snaps.extend(tail.snaps);
        self.prefix.truncate(p + 1);
        self.prefix.extend(tail.prefix);
        self.ends.truncate(p);
        self.ends.extend(tail.ends);
    }
}

fn price_step(r: &Room, c: &mut Cache, full: &[Corridor], st: &State, rem: &[bool], s: Step, cap: bool) -> Option<Lane> {
    let one: [P; 1];
    let (seq, entry): (&[P], usize) = match s {
        Step::Lane { cor, dir, entry } => {
            let co = match full.get(cor as usize) {
                Some(co) => co,
                None => {
                    eprintln!("[route] ERROR step names corridor {} of {}; priced as dead", cor, full.len());
                    return None;
                }
            };
            let seq: &[P] = match dir {
                0 => &co.cells,
                1 => &co.rev,
                _ => {
                    eprintln!("[route] ERROR step has direction {}; priced as dead", dir);
                    return None;
                }
            };
            if entry as usize >= seq.len() {
                eprintln!("[route] ERROR step entry {} is past corridor {} ({} cells); priced as dead", entry, cor, seq.len());
                return None;
            }
            (seq, entry as usize)
        }
        Step::Point { cell } => {
            one = [cell];
            (&one[..], 0)
        }
    };
    let start = seq[entry];
    let comp = reachable_from(r, c, st.pos);
    let far = !bit(&comp, r.g.idx(start.x, start.y, start.z));
    c.disc_gen = c.disc_gen.wrapping_add(1);
    evaluate(r, c, st, seq, entry, rem, far, !cap)
}

impl Planner {
    pub fn plan_steps(&self, plan: &Plan) -> Result<Vec<Step>, String> {
        let mut out = Vec::with_capacity(plan.lanes.len());
        for (i, l) in plan.lanes.iter().enumerate() {
            if self.room.p.point_mode {
                match l.cells.first() {
                    Some(c) => out.push(Step::Point { cell: *c }),
                    None => return Err(format!("lane {} has no cells", i)),
                }
            } else {
                let fi = self.full_index(l.cor);
                if fi < 0 || l.cand_dir > 1 || l.cand_entry > u16::MAX as u32 {
                    return Err(format!("lane {} carries no candidate (corridor {}, direction {}, entry {})", i, fi, l.cand_dir, l.cand_entry));
                }
                out.push(Step::Lane { cor: fi as u32, dir: l.cand_dir, entry: l.cand_entry as u16 });
            }
        }
        Ok(out)
    }

    fn route_fixed(&self) -> f64 {
        match &self.room.model.shape {
            Some(cf) => cf[S_ROOM_FIXED],
            None => 0.0,
        }
    }

    pub fn route_price(&mut self, entrance: P, exit: P, steps: &[Step], cap: bool) -> (Route, Work) {
        self.corridor_count();
        self.prepare_exit(exit);
        let fixed0 = self.route_fixed();
        let all = vec![true; self.room.chests.len()];
        let st = State { pos: entrance, heading: None, prev_burst: 0, back: Vec::new(), since_trig: SHAPE_NO_TRIG };
        let (te, ye) = exit_probe(&self.room, &mut self.cache, &st, exit, &all);
        let mut route = Route { steps: Vec::new(), snaps: vec![Snap { st, rem: all, y: 0, t: 0.0 }], prefix: vec![(ye, te + fixed0)], ends: Vec::new(), exit, cap };
        let tail = self.route_tail(&route, 0, steps);
        let work = Work { dead: tail.dead, evals: tail.evals, probes: tail.probes + 1 };
        route.splice(tail);
        (route, work)
    }

    pub fn route_tail(&mut self, base: &Route, from: usize, steps: &[Step]) -> Tail {
        self.corridor_count();
        self.prepare_exit(base.exit);
        let fixed0 = self.route_fixed();
        let exit = base.exit;
        let r = &self.room;
        let c = &mut self.cache;
        let full: &[Corridor] = self.full.as_deref().unwrap_or(&[]);
        let mut out = Tail { from, steps: Vec::new(), snaps: Vec::new(), prefix: Vec::new(), ends: Vec::new(), dead: 0, evals: 0, probes: 0 };
        let start = &base.snaps[from];
        for &s in steps {
            let prev: &Snap = out.snaps.last().unwrap_or(start);
            out.evals += 1;
            let l = match price_step(r, c, full, &prev.st, &prev.rem, s, base.cap) {
                None => {
                    out.dead += 1;
                    continue;
                }
                Some(l) => l,
            };
            let t = prev.t + (l.t_trans + l.t_lane);
            let y = prev.y + l.yield_;
            let st = State { pos: l.end, heading: Some(l.end_heading), prev_burst: l.end_burst, back: l.end_back, since_trig: l.end_since_trig };
            let rem = l.remaining;
            let (te, ye) = exit_probe(r, c, &st, exit, &rem);
            out.probes += 1;
            out.prefix.push((y + ye, t + te + fixed0));
            out.steps.push(s);
            out.ends.push(l.end);
            out.snaps.push(Snap { st, rem, y, t });
        }
        out
    }

    pub fn route_detail(&mut self, entrance: P, exit: P, steps: &[Step], cap: bool) -> (Vec<StepDetail>, Vec<&'static str>) {
        let (route, _) = self.route_price(entrance, exit, steps, cap);
        let full_steps = route.steps.clone();
        let r = &self.room;
        let c = &mut self.cache;
        let full: &[Corridor] = self.full.as_deref().unwrap_or(&[]);
        let mut out = Vec::new();
        let mut exits = Vec::new();
        for (i, snap) in route.snaps.iter().enumerate() {
            exits.push(exit_leg(r, c, snap.st.pos, exit).1.name());
            if i >= full_steps.len() {
                break;
            }
            let s = full_steps[i];
            let start = match s {
                Step::Lane { cor, dir, entry } => {
                    let co = &full[cor as usize];
                    if dir == 0 {
                        co.cells[entry as usize]
                    } else {
                        co.rev[entry as usize]
                    }
                }
                Step::Point { cell } => cell,
            };
            let comp = reachable_from(r, c, snap.st.pos);
            let far = !bit(&comp, r.g.idx(start.x, start.y, start.z));
            match price_step(r, c, full, &snap.st, &snap.rem, s, cap) {
                None => eprintln!("[route] ERROR route_detail: step {} is dead on a re-price of a priced route", i),
                Some(l) => out.push(StepDetail {
                    step: s,
                    far,
                    flight: l.t_pen > 0.0,
                    trans_len: walk_length(&l.trans),
                    yield_: l.yield_,
                    yield_trans: l.yield_trans,
                    t_trans: l.t_trans,
                    t_lane: l.t_lane,
                }),
            }
        }
        (out, exits)
    }

    pub fn route_cands(&mut self, snap: &Snap, pool: &[u32]) -> Vec<(f64, Step)> {
        self.corridor_count();
        let r = &self.room;
        let c = &mut self.cache;
        let pos = snap.st.pos;
        let rem = &snap.rem;
        if r.p.point_mode {
            let g = &r.g;
            c.cand_gen = c.cand_gen.wrapping_add(1);
            let gen = c.cand_gen;
            let dys = [-1i32, 0, 1, 2, -2, 3, -3];
            let span = cand_span(r.p.break_reach);
            let mut out: Vec<(f64, i64, P)> = Vec::new();
            for i in 0..r.chests.len() {
                if !rem[i] {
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
                            let live = live_reach_pre(r, c, q, rem);
                            if live > 0 {
                                c.cand_stamp[k] = gen;
                                out.push((live as f64 / (1.0 + dist(pos, q) / 15.0), ckey(q), q));
                            }
                        }
                    }
                }
            }
            out.sort_by(|a, b| dcmp(b.0, a.0).then(a.1.cmp(&b.1)));
            return out.into_iter().map(|(s, _, q)| (s, Step::Point { cell: q })).collect();
        }
        let full: &[Corridor] = self.full.as_deref().unwrap_or(&[]);
        let mut items: Vec<CItem> = Vec::new();
        for &fi in pool {
            match full.get(fi as usize) {
                Some(co) => corridor_items(r, c, co, fi, pos, rem, &mut items),
                None => eprintln!("[route] ERROR insert pool names corridor {} of {}; skipped", fi, full.len()),
            }
        }
        items.sort_by(item_cmp);
        items.into_iter().map(|it| (it.key, Step::Lane { cor: it.ci, dir: it.dir, entry: it.entry })).collect()
    }

    fn route_grid(&self, len: usize) -> (usize, usize) {
        let span = std::cmp::max(1, len as i32 - self.room.p.min_lane_len + 1) as usize;
        let sp = std::cmp::max(1, self.room.p.entry_spacing) as usize;
        (((span - 1) / sp) * sp, sp)
    }

    pub fn route_flip(&self, s: Step, end: P) -> Step {
        match s {
            Step::Point { .. } => s,
            Step::Lane { cor, dir, entry: _ } => {
                let full: &[Corridor] = self.full.as_deref().unwrap_or(&[]);
                let co = match full.get(cor as usize) {
                    Some(co) => co,
                    None => {
                        eprintln!("[route] ERROR flip of corridor {} of {}; step kept", cor, full.len());
                        return s;
                    }
                };
                let len = co.cells.len();
                let nd = 1 - dir.min(1);
                let (last, sp) = self.route_grid(len);
                let x = match co.cells.iter().position(|q| *q == end) {
                    Some(m) => {
                        if nd == 1 {
                            len - 1 - m
                        } else {
                            m
                        }
                    }
                    None => {
                        eprintln!("[route] ERROR end cell {},{},{} is not on corridor {}; flipped step enters at 0", end.x, end.y, end.z, cor);
                        0
                    }
                };
                Step::Lane { cor, dir: nd, entry: ((x / sp) * sp).min(last) as u16 }
            }
        }
    }

    pub fn route_solo(&mut self, cells: &[P]) -> Vec<Solo> {
        let r = &self.room;
        let c = &mut self.cache;
        let mut rem = vec![true; r.chests.len()];
        let mut trig: Vec<Trigger> = Vec::new();
        let mut out = Vec::with_capacity(cells.len());
        for &cell in cells {
            trig.clear();
            let y = sweep(r, c, &[cell], &mut rem, &mut trig);
            let mut cleared: Vec<u32> = trig.iter().flat_map(|t| t.cleared.iter().cloned()).collect();
            for &j in &cleared {
                rem[j as usize] = true;
            }
            cleared.sort_unstable();
            out.push(Solo { yield_: y, clicks: trig.len(), cleared });
        }
        out
    }

    pub fn route_rates(&mut self, snap: &Snap, steps: &[Step], cap: bool) -> Vec<StepRate> {
        self.corridor_count();
        let r = &self.room;
        let c = &mut self.cache;
        let full: &[Corridor] = self.full.as_deref().unwrap_or(&[]);
        let mut out = Vec::with_capacity(steps.len());
        for &s in steps {
            let live = match s {
                Step::Point { cell } => live_reach(r, &mut c.rc, cell, &snap.rem) > 0,
                Step::Lane { cor, dir, entry } => match full.get(cor as usize) {
                    Some(co) => {
                        let seq: &[P] = if dir == 0 { &co.cells } else { &co.rev };
                        seq.iter().skip(entry as usize).any(|q| live_reach(r, &mut c.rc, *q, &snap.rem) > 0)
                    }
                    None => false,
                },
            };
            if !live {
                out.push(StepRate::Dead);
                continue;
            }
            out.push(match price_step(r, c, full, &snap.st, &snap.rem, s, cap) {
                Some(l) => StepRate::Rate(l.rate_x),
                None => StepRate::NoLane,
            });
        }
        out
    }

    pub fn route_nudges(&mut self, snap: &Snap, cell: P, radius: i32) -> Vec<P> {
        let r = &self.room;
        let c = &mut self.cache;
        let g = &r.g;
        let mut out = Vec::new();
        for dx in -radius..=radius {
            for dy in -1..=1 {
                for dz in -radius..=radius {
                    if dx == 0 && dy == 0 && dz == 0 {
                        continue;
                    }
                    let q = P::new(cell.x + dx, cell.y + dy, cell.z + dz);
                    if q.x < 0 || q.z < 0 || q.x >= g.sx || q.z >= g.sz || q.y < 1 || q.y >= g.sy - 1 {
                        continue;
                    }
                    if !g.stand_bit(g.idx(q.x, q.y, q.z)) {
                        continue;
                    }
                    if live_reach(r, &mut c.rc, q, &snap.rem) > 0 {
                        out.push(q);
                    }
                }
            }
        }
        out
    }

    pub fn route_shift(&self, s: Step, up: bool) -> Option<Step> {
        match s {
            Step::Point { .. } => None,
            Step::Lane { cor, dir, entry } => {
                let full: &[Corridor] = self.full.as_deref().unwrap_or(&[]);
                let co = full.get(cor as usize)?;
                let (last, sp) = self.route_grid(co.cells.len());
                let e = entry as usize;
                let ne = if up { e + sp } else { e.checked_sub(sp)? };
                if ne > last {
                    return None;
                }
                Some(Step::Lane { cor, dir, entry: ne as u16 })
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Travel {
    pub secs: f64,
    pub flight: bool,
}

impl Planner {
    pub fn route_travel(&mut self, from: P, to: &[P], cap: bool) -> Vec<Option<Travel>> {
        let r = &self.room;
        let c = &mut self.cache;
        let allow_long = !cap;
        let comp = reachable_from(r, c, from);
        let mut out = Vec::with_capacity(to.len());
        for &start in to {
            let far = !bit(&comp, r.g.idx(start.x, start.y, start.z));
            if !allow_long && !far && too_long(r, c, from, start) {
                out.push(None);
                continue;
            }
            let mut path = if far { None } else { astar_plain(r, c, from, start) };
            let mut fly_penalty = 0.0;
            if path.is_none() {
                if !r.p.allow_fly {
                    out.push(None);
                    continue;
                }
                path = flight_from(r, c, from, start, 2);
                fly_penalty = r.p.fly_penalty_s;
            }
            let path = match path {
                None => {
                    out.push(None);
                    continue;
                }
                Some(p) => p,
            };
            if path.is_empty() {
                eprintln!("[route] ERROR route_travel: empty path from {},{},{} to {},{},{}; priced as refused", from.x, from.y, from.z, start.x, start.y, start.z);
                out.push(None);
                continue;
            }
            if !allow_long && !far && walk_length(&path) > r.p.max_trans_len {
                out.push(None);
                continue;
            }
            let secs = if r.model.shape.is_some() {
                shape_cost(r, &path, 0, path.len() - 1, &[], &[], &[], SHAPE_NO_TRIG)[0] + fly_penalty
            } else {
                let none = vec![false; r.chests.len()];
                let t = if dist(from, start) > 0.75 { leg_time(r, from, start, Some(&path), &none, 0, 0.0) } else { 0.0 };
                let tail = if path.len() >= 2 { hdir(path[path.len() - 2], path[path.len() - 1]) } else { hdir(from, start) };
                let align = angle2(tail, hdir(from, start));
                t + (if align > r.p.turnaround_deg { r.p.turnaround_penalty_s } else { 0.0 }) + reversal_penalty(&r.p, 0.0) + fly_penalty
            };
            out.push(Some(Travel { secs, flight: fly_penalty > 0.0 }));
        }
        out
    }

    pub fn route_travel_exit(&mut self, from: &[P], exit: P) -> Vec<f64> {
        self.prepare_exit(exit);
        let r = &self.room;
        let c = &mut self.cache;
        let none = vec![false; r.chests.len()];
        from.iter()
            .map(|&cell| {
                let st = State { pos: cell, heading: None, prev_burst: 0, back: Vec::new(), since_trig: SHAPE_NO_TRIG };
                exit_probe(r, c, &st, exit, &none).0
            })
            .collect()
    }

    pub fn route_fixed_secs(&self) -> f64 {
        self.route_fixed()
    }

    pub fn route_travel_exit_par(&mut self, from: &[P], exit: P, threads: usize) -> Vec<f64> {
        let nthreads = threads.max(1).min(from.len());
        if nthreads <= 1 {
            return self.route_travel_exit(from, exit);
        }
        self.prepare_exit(exit);
        if self.cache.scc.is_none() {
            self.cache.scc = Some(grid::scc_ids(&self.room.g, &self.room.succ));
        }
        let r = &self.room;
        let field = self.cache.exit_field.clone();
        let key = self.cache.exit_field_key;
        let cell = self.cache.exit_cell;
        let scc = &self.cache.scc;
        let none = vec![false; r.chests.len()];
        let next = std::sync::atomic::AtomicUsize::new(0);
        let out: std::sync::Mutex<Vec<f64>> = std::sync::Mutex::new(vec![f64::NAN; from.len()]);
        let chunk = 4usize;
        std::thread::scope(|s| {
            for _ in 0..nthreads {
                s.spawn(|| {
                    let mut c = Cache::new(r);
                    c.exit_field = field.clone();
                    c.exit_field_key = key;
                    c.exit_cell = cell;
                    c.scc = scc.clone();
                    let mut local: Vec<(usize, f64)> = Vec::new();
                    loop {
                        let k = next.fetch_add(chunk, std::sync::atomic::Ordering::SeqCst);
                        if k >= from.len() {
                            break;
                        }
                        for (i, &p) in from.iter().enumerate().take((k + chunk).min(from.len())).skip(k) {
                            let st = State { pos: p, heading: None, prev_burst: 0, back: Vec::new(), since_trig: SHAPE_NO_TRIG };
                            local.push((i, exit_probe(r, &mut c, &st, exit, &none).0));
                        }
                    }
                    let mut o = out.lock().expect("exit mutex");
                    for (i, v) in local {
                        o[i] = v;
                    }
                });
            }
        });
        out.into_inner().expect("exit mutex")
    }

    pub fn route_travel_tree(&mut self, sources: &[P], to: &[P], cap: bool, threads: usize) -> (Vec<Vec<Option<Travel>>>, TreeStats) {
        let (rows, _, st) = self.route_travel_tree_legs(sources, to, cap, threads, None);
        (rows, st)
    }

    pub fn route_travel_tree_legs(&mut self, sources: &[P], to: &[P], cap: bool, threads: usize, legs: Option<LegSpec>)
        -> (Vec<Vec<Option<Travel>>>, Option<Vec<Vec<Option<LegGain>>>>, TreeStats) {
        if let Some(ls) = &legs {
            if ls.src_excl.len() != sources.len() || ls.to_excl.len() != to.len() {
                eprintln!("[route] ERROR route_travel_tree_legs: {} source and {} target exclusion lists for {} sources and {} targets; no legs swept",
                    ls.src_excl.len(), ls.to_excl.len(), sources.len(), to.len());
                let (rows, _, st) = self.route_travel_tree_legs(sources, to, cap, threads, None);
                return (rows, None, st);
            }
        }
        let t_prep = std::time::Instant::now();
        let comps: Vec<Rc<Vec<u64>>> = sources.iter().map(|&s| reachable_from(&self.room, &mut self.cache, s)).collect();
        if self.cache.scc.is_none() {
            self.cache.scc = Some(grid::scc_ids(&self.room.g, &self.room.succ));
        }
        let scc: &[u32] = self.cache.scc.as_deref().expect("scc built");
        let r = &self.room;
        let dag = SccDag::build(r, scc);
        let dag = &dag;
        let shared: SharedLandings = std::sync::RwLock::new(HashMap::new());
        let shared = &shared;
        let base_rc = &self.cache.rc;
        let legs = legs.as_ref();
        let prep_secs = t_prep.elapsed().as_secs_f64();
        let lim = if cap { Some(r.p.max_trans_len + 1e-6) } else { None };
        let next = std::sync::atomic::AtomicUsize::new(0);
        let rows: std::sync::Mutex<Vec<Option<Vec<Option<Travel>>>>> = std::sync::Mutex::new(vec![None; sources.len()]);
        let leg_rows: std::sync::Mutex<Vec<Vec<Option<LegGain>>>> = std::sync::Mutex::new(vec![Vec::new(); sources.len()]);
        let fars: std::sync::Mutex<Vec<Vec<u32>>> = std::sync::Mutex::new(vec![Vec::new(); sources.len()]);
        let total: std::sync::Mutex<TreeStats> = std::sync::Mutex::new(TreeStats::default());
        let nthreads = threads.max(1).min(sources.len().max(1));
        std::thread::scope(|s| {
            for _ in 0..nthreads {
                s.spawn(|| {
                    let mut w = TreeWorker { ts: grid::TreeScratch::new(r.succ.ncomp()), fl: None, leg: legs.map(|_| LegScratch::new(r, base_rc)) };
                    let mut st = TreeStats::default();
                    let mut local: Vec<(usize, Vec<Option<Travel>>, Vec<Option<LegGain>>, Vec<u32>)> = Vec::new();
                    loop {
                        let i = next.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                        if i >= sources.len() {
                            break;
                        }
                        let src_excl: &[u32] = legs.map_or(&[], |l| &l.src_excl[i]);
                        let (row, lrow, far) = tree_row(r, dag, shared, &mut w, sources[i], &comps[i], to, cap, lim, src_excl, legs.map(|l| l.to_excl), &mut st);
                        local.push((i, row, lrow, far));
                    }
                    let mut g = rows.lock().expect("rows mutex");
                    let mut lg = leg_rows.lock().expect("leg rows mutex");
                    let mut f = fars.lock().expect("far mutex");
                    for (i, row, lrow, far) in local {
                        g[i] = Some(row);
                        lg[i] = lrow;
                        f[i] = far;
                    }
                    total.lock().expect("stats mutex").add(&st);
                });
            }
        });
        let mut out: Vec<Vec<Option<Travel>>> = rows
            .into_inner()
            .expect("rows mutex")
            .into_iter()
            .map(|r| r.expect("every source row is filled"))
            .collect();
        let fars = fars.into_inner().expect("far mutex");
        let tasks: Vec<(u32, u32)> = fars.iter().enumerate().flat_map(|(i, f)| f.iter().map(move |&j| (i as u32, j))).collect();
        let next = std::sync::atomic::AtomicUsize::new(0);
        let done: std::sync::Mutex<Vec<(u32, u32, Option<Travel>, Option<LegGain>)>> = std::sync::Mutex::new(Vec::with_capacity(tasks.len()));
        let chunk = 8usize;
        let nthreads = threads.max(1).min(tasks.len().div_ceil(chunk).max(1));
        std::thread::scope(|s| {
            for _ in 0..nthreads {
                s.spawn(|| {
                    let mut fl: Option<FlightCtx> = None;
                    let mut lsc: Option<LegScratch> = None;
                    let mut st = TreeStats::default();
                    let mut local: Vec<(u32, u32, Option<Travel>, Option<LegGain>)> = Vec::new();
                    loop {
                        let k = next.fetch_add(chunk, std::sync::atomic::Ordering::SeqCst);
                        if k >= tasks.len() {
                            break;
                        }
                        for &(i, j) in &tasks[k..(k + chunk).min(tasks.len())] {
                            let t = std::time::Instant::now();
                            let fl = fl.get_or_insert_with(|| FlightCtx::new(r));
                            let leg = far_leg(r, dag, shared, fl, &mut st, sources[i as usize], to[j as usize]);
                            st.far_secs += t.elapsed().as_secs_f64();
                            let gain = match (legs, &leg) {
                                (Some(l), Some((_, path))) => {
                                    let ls = lsc.get_or_insert_with(|| LegScratch::new(r, base_rc));
                                    let t = std::time::Instant::now();
                                    let gn = leg_sweep(r, ls, path, &l.src_excl[i as usize], &l.to_excl[j as usize]);
                                    st.leg_secs += t.elapsed().as_secs_f64();
                                    Some(gn)
                                }
                                _ => None,
                            };
                            local.push((i, j, leg.map(|x| x.0), gain));
                        }
                    }
                    done.lock().expect("far legs mutex").extend(local);
                    total.lock().expect("stats mutex").add(&st);
                });
            }
        });
        let mut leg_out: Option<Vec<Vec<Option<LegGain>>>> = legs.map(|_| leg_rows.into_inner().expect("leg rows mutex"));
        for (i, j, tr, gain) in done.into_inner().expect("far legs mutex") {
            out[i as usize][j as usize] = tr;
            if let Some(lo) = leg_out.as_mut() {
                lo[i as usize][j as usize] = gain;
            }
        }
        let mut st = total.into_inner().expect("stats mutex");
        st.sccs = dag.n as u64;
        st.prep_secs = prep_secs;
        (out, leg_out, st)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct TieCheck {
    pub astar_cost: f64,
    pub tree_cost: f64,
    pub astar_secs: f64,
    pub tree_secs: f64,
    pub same_path: bool,
}

impl Planner {
    pub fn route_travel_tie_check(&mut self, from: P, to: &[P]) -> Vec<Option<TieCheck>> {
        let comp = reachable_from(&self.room, &mut self.cache, from);
        let r = &self.room;
        let c = &mut self.cache;
        let mut ts = grid::TreeScratch::new(r.succ.ncomp());
        let labelled = grid::search_tree(&r.g, &r.succ, &mut ts, from, None);
        let mut out = Vec::with_capacity(to.len());
        for &start in to {
            if !labelled || !bit(&comp, r.g.idx(start.x, start.y, start.z)) {
                out.push(None);
                continue;
            }
            let a = grid::astar_plain_cost(&r.g, &r.succ, &mut c.sc, from, start);
            let tp = match grid::tree_path(&r.g, &r.succ, &ts, start) {
                grid::TreeHit::Path(p) => Some(p),
                _ => None,
            };
            let tc = grid::tree_cost(&r.g, &r.succ, &ts, start);
            match (a, tp, tc) {
                (Some((ap, ac)), Some(tp), Some(tc)) if !ap.is_empty() && !tp.is_empty() => out.push(Some(TieCheck {
                    astar_cost: ac,
                    tree_cost: tc,
                    astar_secs: travel_secs(r, from, start, &ap, 0.0),
                    tree_secs: travel_secs(r, from, start, &tp, 0.0),
                    same_path: ap == tp,
                })),
                _ => out.push(None),
            }
        }
        out
    }
}

#[derive(Default, Clone, Debug)]
pub struct TreeStats {
    pub closed: u64,
    pub far: u64,
    pub flights: u64,
    pub hop_searches: u64,
    pub hop_skipped: u64,
    pub reach_sets: u64,
    pub missing: u64,
    pub sccs: u64,
    pub search_secs: f64,
    pub walk_secs: f64,
    pub far_secs: f64,
    pub landings: u64,
    pub landing_secs: f64,
    pub prep_secs: f64,
    pub max_row_secs: f64,
    pub max_row_far: u64,
    pub leg_secs: f64,
}

impl TreeStats {
    fn add(&mut self, o: &TreeStats) {
        self.closed += o.closed;
        self.far += o.far;
        self.flights += o.flights;
        self.hop_searches += o.hop_searches;
        self.hop_skipped += o.hop_skipped;
        self.reach_sets += o.reach_sets;
        self.missing += o.missing;
        self.search_secs += o.search_secs;
        self.walk_secs += o.walk_secs;
        self.far_secs += o.far_secs;
        self.landings += o.landings;
        self.landing_secs += o.landing_secs;
        self.leg_secs += o.leg_secs;
        if o.max_row_secs > self.max_row_secs {
            self.max_row_secs = o.max_row_secs;
            self.max_row_far = o.max_row_far;
        }
    }
}

struct TreeWorker {
    ts: grid::TreeScratch,
    fl: Option<FlightCtx>,
    leg: Option<LegScratch>,
}

pub struct LegSpec<'a> {
    pub src_excl: &'a [Vec<u32>],
    pub to_excl: &'a [Vec<u32>],
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LegGain {
    pub g: i32,
    pub n: u32,
}

struct LegScratch {
    rc: ReachCache,
    cs: ChainScratch,
    rem: Vec<bool>,
    trig: Vec<Trigger>,
}

impl LegScratch {
    fn new(r: &Room, base: &ReachCache) -> LegScratch {
        LegScratch {
            rc: ReachCache { off: base.off.clone(), len: base.len.clone(), arena: base.arena.clone() },
            cs: ChainScratch::new(r.chests.len()),
            rem: vec![true; r.chests.len()],
            trig: Vec::new(),
        }
    }
}

fn sweep_lean(r: &Room, rc: &mut ReachCache, cs: &mut ChainScratch, cells: &[P], remaining: &mut [bool], triggers: &mut Vec<Trigger>) -> i32 {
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

fn leg_sweep(r: &Room, ls: &mut LegScratch, path: &[P], ex1: &[u32], ex2: &[u32]) -> LegGain {
    for &j in ex1.iter().chain(ex2.iter()) {
        ls.rem[j as usize] = false;
    }
    ls.trig.clear();
    let g = if path.len() > 1 { sweep_lean(r, &mut ls.rc, &mut ls.cs, &path[..path.len() - 1], &mut ls.rem, &mut ls.trig) } else { 0 };
    for t in &ls.trig {
        for &j in &t.cleared {
            ls.rem[j as usize] = true;
        }
    }
    for &j in ex1.iter().chain(ex2.iter()) {
        ls.rem[j as usize] = true;
    }
    LegGain { g, n: ls.trig.len() as u32 }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct ExitLeg {
    pub secs: f64,
    pub g: i32,
    pub n: u32,
}

fn exit_probe_clicks(r: &Room, c: &mut Cache, st: &State, exit: P, remaining_in: &[bool]) -> (f64, i32, usize) {
    let mut remaining = remaining_in.to_vec();
    let (exit_path, _) = exit_leg(r, c, st.pos, exit);
    let mut y_exit = 0;
    let mut clicks = 0usize;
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
                clicks = trg.len();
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
            clicks = trg.len();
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
    (t_exit, y_exit, clicks)
}

impl Planner {
    pub fn route_exit_legs(&mut self, from: &[P], excl: &[Vec<u32>], exit: P, threads: usize, check: bool) -> (Vec<ExitLeg>, usize) {
        if excl.len() != from.len() {
            eprintln!("[route] ERROR route_exit_legs: {} exclusion lists for {} cells; every chest kept for the missing ones", excl.len(), from.len());
        }
        self.prepare_exit(exit);
        if self.cache.scc.is_none() {
            self.cache.scc = Some(grid::scc_ids(&self.room.g, &self.room.succ));
        }
        let r = &self.room;
        let field = self.cache.exit_field.clone();
        let key = self.cache.exit_field_key;
        let cell = self.cache.exit_cell;
        let scc = &self.cache.scc;
        let next = std::sync::atomic::AtomicUsize::new(0);
        let out: std::sync::Mutex<Vec<ExitLeg>> = std::sync::Mutex::new(vec![ExitLeg::default(); from.len()]);
        let bad = std::sync::atomic::AtomicUsize::new(0);
        let nthreads = threads.max(1).min(from.len().max(1));
        std::thread::scope(|s| {
            for _ in 0..nthreads {
                s.spawn(|| {
                    let mut c = Cache::new(r);
                    c.exit_field = field.clone();
                    c.exit_field_key = key;
                    c.exit_cell = cell;
                    c.scc = scc.clone();
                    let mut rem = vec![true; r.chests.len()];
                    let mut local: Vec<(usize, ExitLeg)> = Vec::new();
                    loop {
                        let i = next.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                        if i >= from.len() {
                            break;
                        }
                        let ex: &[u32] = excl.get(i).map_or(&[], |v| v.as_slice());
                        for &j in ex {
                            rem[j as usize] = false;
                        }
                        let st = State { pos: from[i], heading: None, prev_burst: 0, back: Vec::new(), since_trig: SHAPE_NO_TRIG };
                        let (secs, g, n) = exit_probe_clicks(r, &mut c, &st, exit, &rem);
                        if check {
                            let (t2, y2) = exit_probe(r, &mut c, &st, exit, &rem);
                            if t2.to_bits() != secs.to_bits() || y2 != g {
                                bad.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                            }
                        }
                        for &j in ex {
                            rem[j as usize] = true;
                        }
                        local.push((i, ExitLeg { secs, g, n: n as u32 }));
                    }
                    let mut o = out.lock().expect("exit legs mutex");
                    for (i, v) in local {
                        o[i] = v;
                    }
                });
            }
        });
        let bad = bad.into_inner();
        if bad > 0 {
            eprintln!("[route] ERROR route_exit_legs: {} cells where the counted exit probe differs from exit_probe", bad);
        }
        (out.into_inner().expect("exit legs mutex"), bad)
    }
}

struct SccDag<'a> {
    scc: &'a [u32],
    n: usize,
    off: Vec<u32>,
    adj: Vec<u32>,
    roff: Vec<u32>,
    radj: Vec<u32>,
    bbox: Vec<[i32; 6]>,
}

impl<'a> SccDag<'a> {
    fn build(r: &Room, scc: &'a [u32]) -> SccDag<'a> {
        let n = scc.iter().filter(|&&v| v != u32::MAX).map(|&v| v as usize + 1).max().unwrap_or(0);
        let mut edges: Vec<(u32, u32)> = Vec::new();
        for i in 0..r.g.len() {
            let a = scc[i];
            if a == u32::MAX {
                continue;
            }
            for e in r.succ.at(i) {
                let b = scc[r.g.idx(e.x as i32, e.y as i32, e.z as i32)];
                if b != a && b != u32::MAX {
                    edges.push((a, b));
                }
            }
        }
        edges.sort_unstable();
        edges.dedup();
        let mut off = vec![0u32; n + 1];
        for &(a, _) in &edges {
            off[a as usize + 1] += 1;
        }
        for k in 0..n {
            off[k + 1] += off[k];
        }
        let adj: Vec<u32> = edges.iter().map(|&(_, b)| b).collect();
        let mut rev: Vec<(u32, u32)> = edges.iter().map(|&(a, b)| (b, a)).collect();
        rev.sort_unstable();
        let mut roff = vec![0u32; n + 1];
        for &(b, _) in &rev {
            roff[b as usize + 1] += 1;
        }
        for k in 0..n {
            roff[k + 1] += roff[k];
        }
        let radj: Vec<u32> = rev.iter().map(|&(_, a)| a).collect();
        let mut bbox = vec![[i32::MAX, i32::MAX, i32::MAX, i32::MIN, i32::MIN, i32::MIN]; n];
        let g = &r.g;
        for x in 0..g.sx {
            for y in 0..g.sy {
                for z in 0..g.sz {
                    let id = scc[g.idx(x, y, z)];
                    if id == u32::MAX {
                        continue;
                    }
                    let b = &mut bbox[id as usize];
                    b[0] = b[0].min(x);
                    b[1] = b[1].min(y);
                    b[2] = b[2].min(z);
                    b[3] = b[3].max(x);
                    b[4] = b[4].max(y);
                    b[5] = b[5].max(z);
                }
            }
        }
        SccDag { scc, n, off, adj, roff, radj, bbox }
    }

    fn backward(&self, x: u32) -> Vec<u32> {
        let mut seen = vec![0u64; (self.n + 63) / 64];
        let mut out = vec![x];
        seen[x as usize >> 6] |= 1u64 << (x & 63);
        let mut k = 0;
        while k < out.len() {
            let u = out[k] as usize;
            k += 1;
            for &v in &self.radj[self.roff[u] as usize..self.roff[u + 1] as usize] {
                let (w, b) = (v as usize >> 6, 1u64 << (v & 63));
                if seen[w] & b == 0 {
                    seen[w] |= b;
                    out.push(v);
                }
            }
        }
        out
    }

    fn forward(&self, x: u32) -> Vec<u64> {
        let mut seen = vec![0u64; (self.n + 63) / 64];
        let mut stack = vec![x];
        seen[x as usize >> 6] |= 1u64 << (x & 63);
        while let Some(u) = stack.pop() {
            for &v in &self.adj[self.off[u as usize] as usize..self.off[u as usize + 1] as usize] {
                let (w, b) = (v as usize >> 6, 1u64 << (v & 63));
                if seen[w] & b == 0 {
                    seen[w] |= b;
                    stack.push(v);
                }
            }
        }
        seen
    }
}

type SharedLandings = std::sync::RwLock<HashMap<u32, Rc<Vec<P>>>>;

struct FlightCtx {
    sc: Scratch,
    fsc: FlightScratch,
    landing: HashMap<u32, Rc<Vec<P>>>,
    reach: HashMap<u32, Vec<u64>>,
    back: HashMap<u32, Vec<u32>>,
}

impl FlightCtx {
    fn new(r: &Room) -> FlightCtx {
        FlightCtx { sc: Scratch::new(r.succ.ncomp()), fsc: FlightScratch::new(r.g.len()), landing: HashMap::new(), reach: HashMap::new(), back: HashMap::new() }
    }
}

fn flight_worker(r: &Room, dag: &SccDag, shared: &SharedLandings, fl: &mut FlightCtx, st: &mut TreeStats, a: P, b: P, max_hops: i32) -> Option<Vec<P>> {
    let FlightCtx { sc, fsc, landing, reach, back } = fl;
    let scc = dag.scc;
    let g = &r.g;
    let tab = &r.succ;
    let mut lcount = 0u64;
    let mut lsecs = 0f64;
    let mut lof = |p: P| -> Rc<Vec<P>> {
        let k = g.idx(p.x, p.y, p.z) as u32;
        if let Some(v) = landing.get(&k) {
            return v.clone();
        }
        let hit = shared.read().expect("landings lock").get(&k).cloned();
        let v = match hit {
            Some(v) => v,
            None => {
                let t = std::time::Instant::now();
                let v = Rc::new(grid::landings(g, p));
                lcount += 1;
                lsecs += t.elapsed().as_secs_f64();
                shared.write().expect("landings lock").entry(k).or_insert(v).clone()
            }
        };
        landing.insert(k, v.clone());
        v
    };
    let mut ids: std::collections::HashSet<u32> = std::collections::HashSet::new();
    let mut can = |front: &[P], b: P| -> bool {
        let bs = match grid::snap_near(g, b) {
            Some(s) => s,
            None => {
                st.hop_skipped += 1;
                return false;
            }
        };
        let tb = scc[g.idx(bs.x, bs.y, bs.z)];
        if tb == u32::MAX {
            st.hop_searches += 1;
            return true;
        }
        ids.clear();
        for &c in front {
            let id = scc[g.idx(c.x, c.y, c.z)];
            if id == u32::MAX || id == tb {
                st.hop_searches += 1;
                return true;
            }
            if !ids.insert(id) {
                continue;
            }
            let set = reach.entry(id).or_insert_with(|| {
                st.reach_sets += 1;
                dag.forward(id)
            });
            if set[tb as usize >> 6] & (1u64 << (tb & 63)) != 0 {
                st.hop_searches += 1;
                return true;
            }
        }
        st.hop_skipped += 1;
        false
    };
    let mut land = |l: P, b: P| -> bool {
        let bs = match grid::snap_near(g, b) {
            Some(s) => s,
            None => return false,
        };
        let tb = scc[g.idx(bs.x, bs.y, bs.z)];
        if tb == u32::MAX {
            return true;
        }
        let x0 = l.x - grid::FLIGHT_RADIUS;
        let x1 = l.x + grid::FLIGHT_RADIUS;
        let z0 = l.z - grid::FLIGHT_RADIUS;
        let z1 = l.z + grid::FLIGHT_RADIUS;
        let y0 = std::cmp::max(1, l.y - grid::FLIGHT_RADIUS);
        let y1 = std::cmp::min(g.sy - 1, l.y + grid::FLIGHT_ABOVE) - 1;
        let rs = back.entry(tb).or_insert_with(|| dag.backward(tb));
        rs.iter().any(|&x| {
            let bb = &dag.bbox[x as usize];
            bb[0] <= x1 && bb[3] >= x0 && bb[2] <= z1 && bb[5] >= z0 && bb[1] <= y1 && bb[4] >= y0
        })
    };
    let out = grid::flight_gated(g, tab, sc, fsc, &mut lof, &mut can, &mut land, a, b, max_hops);
    st.landings += lcount;
    st.landing_secs += lsecs;
    out
}

fn travel_secs(r: &Room, from: P, start: P, path: &[P], fly_penalty: f64) -> f64 {
    if r.model.shape.is_some() {
        shape_cost(r, path, 0, path.len() - 1, &[], &[], &[], SHAPE_NO_TRIG)[0] + fly_penalty
    } else {
        let none = vec![false; r.chests.len()];
        let t = if dist(from, start) > 0.75 { leg_time(r, from, start, Some(path), &none, 0, 0.0) } else { 0.0 };
        let tail = if path.len() >= 2 { hdir(path[path.len() - 2], path[path.len() - 1]) } else { hdir(from, start) };
        let align = angle2(tail, hdir(from, start));
        t + (if align > r.p.turnaround_deg { r.p.turnaround_penalty_s } else { 0.0 }) + reversal_penalty(&r.p, 0.0) + fly_penalty
    }
}

#[allow(clippy::too_many_arguments)]
#[allow(clippy::too_many_arguments)]
fn tree_row(r: &Room, dag: &SccDag, shared: &SharedLandings, w: &mut TreeWorker, from: P, comp: &[u64], to: &[P], cap: bool, lim: Option<f64>,
    src_excl: &[u32], to_excl: Option<&[Vec<u32>]>, st: &mut TreeStats) -> (Vec<Option<Travel>>, Vec<Option<LegGain>>, Vec<u32>) {
    let t0 = std::time::Instant::now();
    let far_before = st.far;
    let labelled = grid::search_tree(&r.g, &r.succ, &mut w.ts, from, lim);
    st.closed += w.ts.closed as u64;
    st.search_secs += t0.elapsed().as_secs_f64();
    let mut out = Vec::with_capacity(to.len());
    let mut lout: Vec<Option<LegGain>> = Vec::with_capacity(if to_excl.is_some() { to.len() } else { 0 });
    let mut far: Vec<u32> = Vec::new();
    let t1 = std::time::Instant::now();
    let mut leg_secs = 0f64;
    for (j, &start) in to.iter().enumerate() {
        if !bit(comp, r.g.idx(start.x, start.y, start.z)) {
            st.far += 1;
            far.push(j as u32);
            out.push(None);
            if to_excl.is_some() {
                lout.push(None);
            }
            continue;
        }
        let leg = tree_leg(r, dag, shared, w, from, start, cap, labelled, st);
        if let Some(tx) = to_excl {
            lout.push(match (&leg, w.leg.as_mut()) {
                (Some((_, path)), Some(ls)) => {
                    let t = std::time::Instant::now();
                    let gn = leg_sweep(r, ls, path, src_excl, &tx[j]);
                    leg_secs += t.elapsed().as_secs_f64();
                    Some(gn)
                }
                _ => None,
            });
        }
        out.push(leg.map(|x| x.0));
    }
    st.leg_secs += leg_secs;
    st.walk_secs += t1.elapsed().as_secs_f64() - leg_secs;
    let row = t0.elapsed().as_secs_f64();
    if row > st.max_row_secs {
        st.max_row_secs = row;
        st.max_row_far = st.far - far_before;
    }
    (out, lout, far)
}

fn far_leg(r: &Room, dag: &SccDag, shared: &SharedLandings, fl: &mut FlightCtx, st: &mut TreeStats, from: P, start: P) -> Option<(Travel, Vec<P>)> {
    if !r.p.allow_fly {
        return None;
    }
    let path = flight_worker(r, dag, shared, fl, st, from, start, 2)?;
    if path.is_empty() {
        eprintln!("[route] ERROR route_travel_tree: empty path from {},{},{} to {},{},{}; priced as refused", from.x, from.y, from.z, start.x, start.y, start.z);
        return None;
    }
    st.flights += 1;
    Some((Travel { secs: travel_secs(r, from, start, &path, r.p.fly_penalty_s), flight: true }, path))
}

#[allow(clippy::too_many_arguments)]
#[allow(clippy::too_many_arguments)]
fn tree_leg(r: &Room, dag: &SccDag, shared: &SharedLandings, w: &mut TreeWorker, from: P, start: P, cap: bool, labelled: bool, st: &mut TreeStats) -> Option<(Travel, Vec<P>)> {
    let mut path: Option<Vec<P>> = None;
    if labelled {
        match grid::tree_path(&r.g, &r.succ, &w.ts, start) {
            grid::TreeHit::Path(p) => path = Some(p),
            grid::TreeHit::NoSnap => {}
            grid::TreeHit::Beyond | grid::TreeHit::NotReached if cap => return None,
            grid::TreeHit::Beyond | grid::TreeHit::NotReached => {
                st.missing += 1;
                eprintln!("[route] ERROR route_travel_tree: {},{},{} is in the walk component of {},{},{} but the search did not close it; priced by flight",
                    start.x, start.y, start.z, from.x, from.y, from.z);
            }
        }
    }
    let mut fly_penalty = 0.0;
    if path.is_none() {
        if !r.p.allow_fly {
            return None;
        }
        let fl = w.fl.get_or_insert_with(|| FlightCtx::new(r));
        path = flight_worker(r, dag, shared, fl, st, from, start, 2);
        fly_penalty = r.p.fly_penalty_s;
    }
    let path = path?;
    if path.is_empty() {
        eprintln!("[route] ERROR route_travel_tree: empty path from {},{},{} to {},{},{}; priced as refused", from.x, from.y, from.z, start.x, start.y, start.z);
        return None;
    }
    if cap && walk_length(&path) > r.p.max_trans_len {
        return None;
    }
    if fly_penalty > 0.0 {
        st.flights += 1;
    }
    Some((Travel { secs: travel_secs(r, from, start, &path, fly_penalty), flight: fly_penalty > 0.0 }, path))
}

pub struct StepProf {
    pub far: bool,
    pub flight: bool,
    pub dead: bool,
    pub trans_len: f64,
    pub comp_cells: u32,
    pub t_reach: f64,
    pub t_eval: f64,
    pub t_probe: f64,
    pub exit_how: &'static str,
    pub t_exit: [f64; 4],
}

impl Planner {
    pub fn route_profile(&mut self, entrance: P, exit: P, steps: &[Step], cap: bool) -> Vec<StepProf> {
        use std::time::Instant;
        self.corridor_count();
        self.prepare_exit(exit);
        let r = &self.room;
        let c = &mut self.cache;
        let full: &[Corridor] = self.full.as_deref().unwrap_or(&[]);
        let mut st = State { pos: entrance, heading: None, prev_burst: 0, back: Vec::new(), since_trig: SHAPE_NO_TRIG };
        let mut rem = vec![true; r.chests.len()];
        let mut out = Vec::new();
        for &s in steps {
            let start = match s {
                Step::Point { cell } => cell,
                Step::Lane { .. } => {
                    eprintln!("[route] ERROR route_profile handles point steps only; step skipped");
                    continue;
                }
            };
            let t = Instant::now();
            let (comp, comp_cells) = reach_comp(r, c, st.pos);
            let t_reach = t.elapsed().as_secs_f64();
            let far = !bit(&comp, r.g.idx(start.x, start.y, start.z));
            let t = Instant::now();
            let l = price_step(r, c, full, &st, &rem, s, cap);
            let t_eval = t.elapsed().as_secs_f64();
            let l = match l {
                None => {
                    out.push(StepProf { far, flight: false, dead: true, trans_len: 0.0, comp_cells, t_reach, t_eval, t_probe: 0.0, exit_how: "-", t_exit: [0.0; 4] });
                    continue;
                }
                Some(l) => l,
            };
            let flight = l.t_pen > 0.0;
            let trans_len = walk_length(&l.trans);
            st = State { pos: l.end, heading: Some(l.end_heading), prev_burst: l.end_burst, back: l.end_back, since_trig: l.end_since_trig };
            rem = l.remaining;
            let t = Instant::now();
            let _ = exit_probe(r, c, &st, exit, &rem);
            let t_probe = t.elapsed().as_secs_f64();
            let mut t_exit = [0.0f64; 4];
            let t = Instant::now();
            let walk = astar_plain(r, c, st.pos, exit).is_some();
            t_exit[0] = t.elapsed().as_secs_f64();
            let mut exit_how = "walk";
            if !walk {
                let t = Instant::now();
                let f3 = flight_from(r, c, st.pos, exit, 3).is_some();
                t_exit[1] = t.elapsed().as_secs_f64();
                exit_how = "flight3";
                if !f3 {
                    let t = Instant::now();
                    let to = take_off_exit(r, c, st.pos, exit).is_some();
                    t_exit[2] = t.elapsed().as_secs_f64();
                    exit_how = "takeoff";
                    if !to {
                        let t = Instant::now();
                        let f5 = flight_from(r, c, st.pos, exit, EXIT_WIDE_HOPS).is_some();
                        t_exit[3] = t.elapsed().as_secs_f64();
                        exit_how = if f5 { "flight5" } else { "straight" };
                    }
                }
            }
            out.push(StepProf { far, flight, dead: false, trans_len, comp_cells, t_reach, t_eval, t_probe, exit_how, t_exit });
        }
        out
    }
}
