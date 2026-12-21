use std::collections::HashMap;
use std::io::Write;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;

use base64::Engine;
use serde::Deserialize;
use serde_json::json;

use routerunner_lane::grid::{snap_inside, SolidGrid, P};
use routerunner_lane::model;
use routerunner_lane::model::LegTimeModel;
use routerunner_lane::planner::route::{ExitLeg, LegGain, LegSpec, Route, Solo, Step, StepRate, Travel, TreeStats};
use routerunner_lane::planner::{Params, Plan, Planner};
use routerunner_lane::prune::{self, SparseTap};
use routerunner_lane::routeanneal::{self as ra, best_stop, diag, per_json, prefix_diff, step_json, AnnealCfg, Ctx};

#[derive(Deserialize)]
struct GridIn {
    sx: i32,
    sy: i32,
    sz: i32,
    #[serde(rename = "solidZ")]
    solid_z: String,
}

#[derive(Deserialize)]
struct RoomIn {
    key: String,
    grid: GridIn,
    chests: Vec<[i32; 3]>,
    entrance: [i32; 3],
    exit: [i32; 3],
    #[serde(rename = "chainRange", default)]
    chain_range: i32,
    #[serde(rename = "chainLimit", default)]
    chain_limit: i32,
}

#[derive(Deserialize, Clone)]
struct RawShape {
    #[serde(rename = "move")]
    moves: HashMap<String, f64>,
    miners: HashMap<String, HashMap<String, f64>>,
}

const SHAPE_MOVE: [&str; 13] =
    ["run_open", "run_mid", "run_tight", "up1", "up_shaft", "drop_small", "drop_big", "t20", "t60", "t120", "ta", "turn_clr", "ta_clr"];
const SHAPE_CLICK: [&str; 9] = ["click", "side", "wide", "behind", "above", "below", "reach", "burst", "size"];

fn shape_for(raw: &RawShape, vein: bool) -> Result<(LegTimeModel, f64), String> {
    let b = raw.miners.get(if vein { "vein" } else { "chain" }).ok_or("shape model lacks a chain/vein block")?;
    let scale = *b.get("moveScale").unwrap_or(&1.0);
    let mut c = vec![0f64; model::SHAPE_N];
    for (i, k) in SHAPE_MOVE.iter().enumerate() {
        c[i] = *raw.moves.get(*k).ok_or(format!("shape model lacks move cost {}", k))? * scale;
    }
    for (i, k) in SHAPE_CLICK.iter().enumerate() {
        c[model::S_CLICK + i] = *b.get(*k).ok_or(format!("shape model lacks click cost {}", k))? * scale;
    }
    c[model::S_ROOM_FIXED] = *b.get("roomEntryS").unwrap_or(&0.0) + *b.get("roomExitS").unwrap_or(&0.0);
    let click_s = 0.0f64.max(scale * (b["click"] + b["size"] * routerunner_lane::planner::log1p_round(8)));
    let mut m = LegTimeModel::ridge([0.0; 12], [1.0; 12], [0.0; 12], 0.0, 0.0);
    m.shape = Some(c);
    Ok((m, click_s))
}

fn sparse_tap(raw: &RawShape) -> SparseTap {
    let b = raw.miners.get("vein");
    SparseTap {
        tap_s: b.and_then(|b| b.get("sparseTapS")).copied().unwrap_or(0.0),
        clump_below: b.and_then(|b| b.get("sparseClumpBelow")).copied().unwrap_or(0.0),
    }
}

fn decode_grid(g: &GridIn) -> Result<SolidGrid, String> {
    let packed = base64::engine::general_purpose::STANDARD
        .decode(g.solid_z.as_bytes())
        .map_err(|e| format!("grid base64: {}", e))?;
    let mut raw = Vec::new();
    {
        use std::io::Read;
        let mut gz = flate2::read::GzDecoder::new(&packed[..]);
        gz.read_to_end(&mut raw).map_err(|e| format!("grid gzip: {}", e))?;
    }
    let mut grid = SolidGrid::new(g.sx, g.sy, g.sz);
    let n = (g.sx as i64 * g.sy as i64 * g.sz as i64) as usize;
    for i in 0..n {
        if (i >> 3) >= raw.len() {
            break;
        }
        if (raw[i >> 3] >> (i & 7)) & 1 != 0 {
            grid.solid[i] = true;
        }
    }
    grid.bake_clearance();
    Ok(grid)
}

#[allow(dead_code)]
#[path = "solveq.rs"]
mod sq;

#[path = "posspin.rs"]
mod posspin;

const TABLE_ARMS: [&str; 4] = ["sb", "sb_prior", "tsa", "pick"];

struct PsbCfg {
    on: bool,
    n: Vec<usize>,
    p: Vec<usize>,
    a: Vec<f64>,
    steps: Vec<usize>,
    r: f64,
    reps: usize,
    greedy: bool,
    travel: TravelOpts,
    ls_fast: bool,
    fast: bool,
    solver_threads: usize,
    setup_fast: bool,
    c0_scale: f32,
    discrete: bool,
    replicas: usize,
    gpu: bool,
    pick: String,
    pick_top: usize,
    skip_sb: bool,
    leg: Option<LegOpts>,
    sa: PsaCfg,
}

struct PsaCfg {
    on: bool,
    steps: Vec<usize>,
    t0: Vec<f64>,
    t1: f64,
    replicas: usize,
    threads: usize,
}

struct Cfg {
    prune: bool,
    t0s: Vec<f64>,
    check: bool,
    grid: i32,
    tau: f64,
    sb_steps: usize,
    reps: usize,
    prior: f64,
    sa_sweeps: usize,
    trim: bool,
    greedy_shipped: bool,
    skip_stop: bool,
    cap: bool,
    anneal: AnnealCfg,
    arms: Vec<String>,
    seed_prefixes: Option<Vec<String>>,
    psb: PsbCfg,
}

impl Cfg {
    fn arm_on(&self, name: &str) -> bool {
        self.arms.iter().any(|a| a == name)
    }

    fn anneal_seed(&self, name: &str) -> bool {
        self.seed_prefixes.as_ref().map_or(true, |ps| ps.iter().any(|p| name.starts_with(p.as_str())))
    }
}

fn env_or(name: &str, default: &str) -> String {
    std::env::var(name).unwrap_or_else(|_| default.to_string())
}

fn env_num<T: std::str::FromStr>(name: &str, default: &str) -> Result<T, String> {
    env_or(name, default).trim().parse::<T>().map_err(|_| format!("{} is not a valid number: {}", name, env_or(name, default)))
}

fn env_list(name: &str, default: &str) -> Result<Vec<f64>, String> {
    env_or(name, default).split(',').map(|s| s.trim().parse::<f64>().map_err(|_| format!("{}: bad entry {}", name, s))).collect()
}

fn env_ulist(name: &str, default: &str) -> Result<Vec<usize>, String> {
    env_or(name, default).split(',').map(|s| s.trim().parse::<usize>().map_err(|_| format!("{}: bad entry {}", name, s))).collect()
}

fn env_names(name: &str, default: &str) -> Vec<String> {
    env_or(name, default).split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect()
}

fn env_flag(name: &str, default: bool) -> Result<bool, String> {
    match std::env::var(name) {
        Err(_) => Ok(default),
        Ok(v) if v == "1" => Ok(true),
        Ok(v) if v == "0" => Ok(false),
        Ok(v) => Err(format!("{} must be 0 or 1, not {}", name, v)),
    }
}

fn env_cfg(max_lanes: i32) -> Result<Cfg, String> {
    let w = env_list("RS_P", "15,25,15,15,10,20")?;
    if w.len() != 6 || w.iter().any(|x| *x < 0.0) || w.iter().sum::<f64>() <= 0.0 {
        return Err("RS_P needs six non-negative weights with a positive sum".to_string());
    }
    let mut marks = env_list("PB_CK", "0.1,0.2,0.35,0.7,1.5")?;
    marks.sort_by(|a, b| a.partial_cmp(b).expect("finite marks"));
    let greedy_shipped = match env_or("PB_GREEDY", "shipped").as_str() {
        "shipped" => true,
        "stop" => false,
        other => return Err(format!("PB_GREEDY must be shipped or stop, not {}", other)),
    };
    let c = Cfg {
        prune: env_flag("PB_PRUNE", true)?,
        t0s: env_list("PB_T0", "0,40")?,
        check: env_flag("PB_CHECK", false)?,
        grid: env_num("PB_GRID", "2")?,
        tau: env_num("PB_TAU", "1.0")?,
        sb_steps: env_num("PB_SB_STEPS", "1000")?,
        reps: env_num("PB_REPS", "1")?,
        prior: env_num("PB_PRIOR", "0.5")?,
        sa_sweeps: env_num("PB_SA_SWEEPS", "300")?,
        trim: env_flag("PB_TRIM", true)?,
        greedy_shipped,
        skip_stop: env_flag("PB_SKIP_STOP", false)?,
        cap: env_flag("RS_CAP", false)?,
        anneal: AnnealCfg {
            t1: env_num("RS_T1", "0.5")?,
            weights: [w[0], w[1], w[2], w[3], w[4], w[5]],
            ins_mean: env_num("RS_INS_MEAN", "8")?,
            ckpts: env_num("RS_CKPTS", "20")?,
            point: true,
            nudge: env_num("RS_NUDGE", "2")?,
            max_lanes: max_lanes.max(0) as usize,
            marks,
            timebox: env_flag("PB_TIMEBOX", false)?,
        },
        arms: env_names("PB_ARMS", "sb,sb_prior,tsa,pick"),
        seed_prefixes: std::env::var("PB_SEEDS").ok().map(|_| env_names("PB_SEEDS", "")),
        psb: PsbCfg {
            on: env_flag("PSB", false)?,
            n: env_ulist("PSB_N", "96")?,
            p: env_ulist("PSB_P", "12")?,
            a: env_list("PSB_A", "1")?,
            steps: env_ulist("PSB_STEPS", "1000")?,
            r: env_num("PSB_R", "2")?,
            reps: env_num("PSB_REPS", "1")?,
            greedy: env_flag("PSB_GREEDY", true)?,
            travel: travel_opts()?,
            ls_fast: match env_or("PSB_LS", "slow").as_str() {
                "slow" => false,
                "fast" => true,
                other => return Err(format!("PSB_LS must be slow or fast, not {}", other)),
            },
            fast: match env_or("PSB_SOLVER", "explicit").as_str() {
                "explicit" => false,
                "fast" => true,
                other => return Err(format!("PSB_SOLVER must be explicit or fast, not {}", other)),
            },
            solver_threads: env_num("PSB_SOLVER_THREADS", "1")?,
            setup_fast: env_flag("PSB_SETUP_FAST", false)?,
            c0_scale: env_num("PSB_C0", "4")?,
            discrete: match env_or("PSB_MODE", "discrete").as_str() {
                "discrete" => true,
                "continuous" => false,
                other => return Err(format!("PSB_MODE must be discrete or continuous, not {}", other)),
            },
            replicas: env_num("PSB_REPLICAS", "1")?,
            gpu: env_flag("PSB_GPU", false)?,
            pick: match env_or("PSB_PICK", "q").as_str() {
                v @ ("q" | "v" | "real") => v.to_string(),
                other => return Err(format!("PSB_PICK must be q, v or real, not {}", other)),
            },
            pick_top: env_num("PSB_PICK_TOP", "0")?,
            skip_sb: env_flag("PSB_SKIP_SB", false)?,
            leg: leg_opts()?,
            sa: PsaCfg {
                on: env_flag("PSA", false)?,
                steps: env_ulist("PSA_STEPS", "20000")?,
                t0: env_list("PSA_T0", "1")?,
                t1: env_num("PSA_T1", "0.01")?,
                replicas: env_num("PSA_REPLICAS", &env_or("PSB_REPLICAS", "1"))?,
                threads: env_num("PSA_THREADS", "1")?,
            },
        },
    };
    if c.grid < 1 || c.reps < 1 || c.anneal.t1 <= 0.0 || c.anneal.ins_mean <= 0.0 || c.anneal.ckpts == 0 || c.anneal.nudge < 1 || c.t0s.iter().any(|t| *t < 0.0) {
        return Err("PB_GRID, PB_REPS, RS_CKPTS, RS_NUDGE must be at least 1; RS_T1, RS_INS_MEAN positive; PB_T0 non-negative".to_string());
    }
    if let Some(bad) = c.arms.iter().find(|a| !TABLE_ARMS.contains(&a.as_str())) {
        return Err(format!("PB_ARMS: unknown arm {} (known: {})", bad, TABLE_ARMS.join(",")));
    }
    if c.anneal.timebox && (c.t0s.iter().any(|t| *t > 0.0) || c.anneal.marks.is_empty()) {
        return Err(format!("ERROR PB_TIMEBOX=1 needs PB_T0=0 (the temperature schedule runs over the move budget) and at least one PB_CK mark; PB_T0 is {:?}, {} marks; refused",
            c.t0s, c.anneal.marks.len()));
    }
    if c.skip_stop && !c.greedy_shipped {
        return Err("ERROR PB_SKIP_STOP=1 leaves out the stop plan, which PB_GREEDY=stop needs; refused".to_string());
    }
    let ps = &c.psb;
    if ps.n.iter().any(|v| *v < 1) || ps.p.iter().any(|v| *v < 1) || ps.steps.iter().any(|v| *v < 1) || ps.a.iter().any(|v| !(*v > 0.0)) || !(ps.r > 0.0) || ps.reps < 1 {
        return Err("PSB_N, PSB_P, PSB_STEPS, PSB_REPS must be at least 1; PSB_A, PSB_R positive".to_string());
    }
    let sa = &ps.sa;
    if sa.steps.iter().any(|v| *v < 1) || sa.t0.iter().any(|v| !(*v > 0.0 && v.is_finite())) || !(sa.t1 > 0.0 && sa.t1.is_finite()) || sa.replicas < 1 || sa.threads < 1 {
        return Err("PSA_STEPS, PSA_REPLICAS, PSA_THREADS must be at least 1; PSA_T0, PSA_T1 positive and finite".to_string());
    }
    Ok(c)
}

fn stop_of(prefix: &[(i32, f64)], lam: f64) -> serde_json::Value {
    let (s, k) = best_stop(prefix, lam);
    json!({"y": prefix[k].0, "t": prefix[k].1, "s": s, "k": k})
}

fn price_plan(pl: &mut Planner, entrance: P, exit: P, plan: &Plan, cap: bool, what: &str) -> Result<(Route, usize), String> {
    let steps = pl.plan_steps(plan).map_err(|e| format!("{}: {}", what, e))?;
    let (route, work) = pl.route_price(entrance, exit, &steps, cap);
    let pd = prefix_diff(&route.prefix, &plan.prefix) + work.dead;
    if pd > 0 {
        eprintln!("[pointbench] ERROR {}: the plan priced as a route differs from the plan: {} prefix entries, {} dead steps", what, pd, work.dead);
    }
    Ok((route, pd))
}

fn set_route(pl: &mut Planner, entrance: P, exit: P, cells: &[P], cap: bool, what: &str) -> (Route, u64, usize, usize) {
    let (mut route, _) = pl.route_price(entrance, exit, &[], cap);
    let mut unused: Vec<Step> = cells.iter().map(|c| Step::Point { cell: *c }).collect();
    let mut evals = 0u64;
    let mut dead_appended = 0usize;
    loop {
        let rates = pl.route_rates(&route.snaps[route.len()], &unused, cap);
        evals += rates.iter().filter(|r| **r != StepRate::Dead).count() as u64;
        let mut best: Option<(usize, f64)> = None;
        for (i, r) in rates.iter().enumerate() {
            if let StepRate::Rate(x) = r {
                if best.map_or(true, |(_, b)| *x > b) {
                    best = Some((i, *x));
                }
            }
        }
        let (bi, _) = match best {
            None => break,
            Some(b) => b,
        };
        let step = unused[bi];
        let tail = pl.route_tail(&route, route.len(), &[step]);
        evals += 1;
        if tail.dead > 0 {
            dead_appended += 1;
            eprintln!("[pointbench] ERROR {}: a set-route step priced live came out dead when appended", what);
        }
        route.splice(tail);
        let mut keep: Vec<Step> = Vec::with_capacity(unused.len());
        for (i, s) in unused.iter().enumerate() {
            if i != bi && rates[i] != StepRate::Dead {
                keep.push(*s);
            }
        }
        unused = keep;
    }
    let (fresh, work) = pl.route_price(entrance, exit, &route.steps, cap);
    let pd = prefix_diff(&fresh.prefix, &route.prefix) + work.dead;
    if pd > 0 {
        eprintln!("[pointbench] ERROR {}: the set route priced from scratch differs: {} prefix entries, {} dead steps", what, pd, work.dead);
    }
    (route, evals, dead_appended, pd)
}

fn cells_of(x: &[bool], keep: &[usize], cells: &[P]) -> Vec<P> {
    (0..x.len()).filter(|&k| x[k]).map(|k| cells[keep[k]]).collect()
}

struct SbSetup {
    is: sq::Ising,
    lam_j: f64,
    lam_min: f64,
    c0: f32,
    a_start: f64,
    dt: f32,
}

fn sb_setup(q_dyn: &sq::Q, what: &str) -> Option<SbSetup> {
    let is = sq::ising(q_dyn);
    let (lam_j, lam_min) = sq::coupling_spectrum(q_dyn, &is.j);
    if lam_j <= 0.0 || is.c0_dense <= 0.0 {
        eprintln!("[pointbench] ERROR {}: largest coupling eigenvalue {} and dense c0 {}; bifurcation needs both positive, arm left out", what, lam_j, is.c0_dense);
        return None;
    }
    let c0 = is.c0_dense * 4.0;
    let a_start = (1.0 - c0 as f64 * lam_j).max(0.0);
    let omega = (c0 as f64 * lam_min.abs() + (1.0 - a_start)).sqrt();
    let dt = (1.2 / omega).min(1.0) as f32;
    Some(SbSetup { is, lam_j, lam_min, c0, a_start, dt })
}

fn sb_run(q_dyn: &sq::Q, q_true: &sq::Q, s: &SbSetup, steps: usize, reps: usize, rng: &mut sq::Rng) -> (Vec<bool>, f64, Vec<bool>) {
    let mut best: Option<(Vec<bool>, f64, Vec<bool>)> = None;
    for _ in 0..reps.max(1) {
        let mut x = sq::bifurcate(q_dyn, &s.is, steps, s.dt, true, s.c0, s.a_start as f32, true, rng);
        let raw = x.clone();
        sq::polish(q_true, &mut x);
        let v = q_true.value(&x);
        if best.as_ref().map_or(true, |b| v > b.1) {
            best = Some((x, v, raw));
        }
    }
    best.expect("at least one pass")
}

fn sb_solve(q_dyn: &sq::Q, q_true: &sq::Q, steps: usize, reps: usize, rng: &mut sq::Rng, what: &str) -> Option<(Vec<bool>, f64)> {
    let s = sb_setup(q_dyn, what)?;
    let (x, v, _) = sb_run(q_dyn, q_true, &s, steps, reps, rng);
    Some((x, v))
}

fn name_salt(s: &str) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in s.bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

struct PsbTable {
    cells: Vec<P>,
    inst: posspin::Inst,
    json: serde_json::Value,
    select_secs: f64,
    travel_secs: f64,
    legs: Option<LegTables>,
}

#[derive(Clone, Copy)]
struct LegOpts {
    scale: f64,
    check: bool,
}

fn leg_opts() -> Result<Option<LegOpts>, String> {
    if !env_flag("PSB_LEG", false)? {
        return Ok(None);
    }
    let scale: f64 = env_num("PSB_LEG_SCALE", "1")?;
    if !scale.is_finite() || scale < 0.0 {
        return Err("PSB_LEG_SCALE must be finite and not negative".to_string());
    }
    Ok(Some(LegOpts { scale, check: env_flag("PSB_LEG_CHECK", false)? }))
}

struct RawLegs {
    pair: Vec<Option<LegGain>>,
    row_in: Vec<Option<LegGain>>,
    out: Vec<ExitLeg>,
    ee: ExitLeg,
    secs: f64,
    worker_secs: f64,
    exit_secs: f64,
    check_bad: usize,
}

struct LegTables {
    scale: f64,
    click_s: f64,
    tau: Vec<f64>,
    tau_in: Vec<f64>,
    tau_out: Vec<f64>,
    tau_ee: f64,
    g: Vec<i32>,
    n: Vec<u32>,
    g_in: Vec<i32>,
    n_in: Vec<u32>,
    out: Vec<ExitLeg>,
    ee: ExitLeg,
    secs: f64,
}

fn model_parts(tab: &PsbTable, route: &[usize]) -> Option<serde_json::Value> {
    let lt = tab.legs.as_ref()?;
    let inst = &tab.inst;
    let n = inst.n;
    let solo: f64 = route.iter().map(|&c| inst.y[c]).sum();
    let stop_clk: f64 = route.iter().map(|&c| inst.clk[c]).sum();
    let mut overlap = 0.0;
    for (a, &i) in route.iter().enumerate() {
        for &j in &route[..a] {
            overlap += inst.o[i * n + j];
        }
    }
    let (mv, lg, lc, lsecs) = if route.is_empty() {
        (lt.tau_ee, lt.ee.g as f64, lt.ee.n as f64, lt.ee.secs - lt.tau_ee)
    } else {
        let (f, l) = (route[0], route[route.len() - 1]);
        let mut mv = lt.tau_in[f] + lt.tau_out[l];
        let mut lg = (lt.g_in[f] + lt.out[l].g) as f64;
        let mut walk_clicks = lt.n_in[f] as f64;
        for k in 1..route.len() {
            let (a, b) = (route[k - 1], route[k]);
            mv += lt.tau[a * n + b];
            lg += lt.g[a * n + b] as f64;
            walk_clicks += lt.n[a * n + b] as f64;
        }
        (mv, lg, walk_clicks + lt.out[l].n as f64, lt.click_s * walk_clicks + (lt.out[l].secs - lt.tau_out[l]))
    };
    let yield_ = solo - overlap + lt.scale * lg;
    let secs = mv + stop_clk + lt.scale * lsecs;
    let v = yield_ - inst.lam * secs;
    Some(json!({"soloChests": solo, "overlap": overlap, "legChests": lg, "legClicks": lc, "moveSecs": mv, "stopClickSecs": stop_clk,
        "legClickSecs": lsecs, "scale": lt.scale, "yield": yield_, "secs": secs, "v": v, "vDiff": v - inst.model_value(route).0}))
}

#[derive(Clone, Copy)]
struct TravelOpts {
    tree: bool,
    threads: usize,
    refused: f64,
}

fn travel_opts() -> Result<TravelOpts, String> {
    let tree = match env_or("PSB_TRAVEL", "pair").as_str() {
        "pair" => false,
        "tree" => true,
        other => return Err(format!("PSB_TRAVEL must be pair or tree, not {}", other)),
    };
    let threads: usize = env_num("PSB_TABLE_THREADS", "1")?;
    let refused: f64 = env_num("PSB_REFUSED", "2")?;
    if threads < 1 || !(refused > 0.0) || !refused.is_finite() {
        return Err("PSB_TABLE_THREADS must be at least 1 and PSB_REFUSED positive".to_string());
    }
    Ok(TravelOpts { tree, threads, refused })
}

const PSB_BUCKETS: [i32; 14] = [2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 32, 40, 48];

struct CellSel {
    cells: Vec<P>,
    y: Vec<f64>,
    clk: Vec<f64>,
    cleared: Vec<Vec<u32>>,
    positive: usize,
    thinned: usize,
    g_used: Option<i32>,
    top_cut: bool,
    extra: usize,
    non_positive: usize,
    select_secs: f64,
}

#[allow(clippy::too_many_arguments)]
fn psb_cells(pl: &mut Planner, cand_cells: &[P], solos: &[Solo], greedy_cells: &[P], lam: f64, click_s: f64, n_max: usize, greedy_on: bool,
    what: &str) -> Option<CellSel> {
    let t = Instant::now();
    let key3 = |c: &P| (c.x, c.y, c.z);
    let positive: Vec<usize> = (0..cand_cells.len()).filter(|&i| solos[i].yield_ as f64 - lam * (solos[i].clicks as f64 * click_s) > 0.0).collect();
    let thin = |g: i32| -> Vec<usize> {
        let mut bucket: HashMap<(i32, i32, i32), usize> = HashMap::new();
        for &i in &positive {
            let c = &cand_cells[i];
            let b = (c.x.div_euclid(g), c.y.div_euclid(g), c.z.div_euclid(g));
            let e = bucket.entry(b).or_insert(i);
            let cur = *e;
            if solos[i].yield_ > solos[cur].yield_ || (solos[i].yield_ == solos[cur].yield_ && key3(c) < key3(&cand_cells[cur])) {
                *e = i;
            }
        }
        let mut v: Vec<usize> = bucket.into_values().collect();
        v.sort_unstable();
        v
    };
    let mut g_used: Option<i32> = None;
    let mut idx: Vec<usize> = Vec::new();
    for g in PSB_BUCKETS {
        let v = thin(g);
        if v.len() <= n_max {
            idx = v;
            g_used = Some(g);
            break;
        }
    }
    let mut top_cut = false;
    if g_used.is_none() {
        let g_last = PSB_BUCKETS[PSB_BUCKETS.len() - 1];
        let mut v = thin(g_last);
        eprintln!("[pointbench] ERROR {}: {} buckets at g = {} is over PSB_N = {}; kept the {} highest-yield bucket winners", what, v.len(), g_last, n_max, n_max);
        v.sort_by(|&a, &b| solos[b].yield_.cmp(&solos[a].yield_).then(key3(&cand_cells[a]).cmp(&key3(&cand_cells[b]))));
        v.truncate(n_max);
        v.sort_unstable();
        idx = v;
        top_cut = true;
    }
    let thinned = idx.len();
    let index_of: HashMap<(i32, i32, i32), usize> = cand_cells.iter().enumerate().map(|(i, c)| (key3(c), i)).collect();
    let mut extra: Vec<P> = Vec::new();
    if greedy_on {
        for c in greedy_cells {
            match index_of.get(&key3(c)) {
                Some(&i) => idx.push(i),
                None => extra.push(*c),
            }
        }
        idx.sort_unstable();
        idx.dedup();
    }
    let mut cells: Vec<P> = idx.iter().map(|&i| cand_cells[i]).collect();
    let mut y: Vec<f64> = idx.iter().map(|&i| solos[i].yield_ as f64).collect();
    let mut clk: Vec<f64> = idx.iter().map(|&i| solos[i].clicks as f64 * click_s).collect();
    let mut cleared: Vec<Vec<u32>> = idx.iter().map(|&i| solos[i].cleared.clone()).collect();
    if !extra.is_empty() {
        eprintln!("[pointbench] ERROR {}: {} stand cells of the greedy plan are not among the entrance candidates; added with their solo sweeps", what, extra.len());
        extra.sort_by_key(key3);
        extra.dedup();
        for (c, s) in extra.iter().zip(pl.route_solo(&extra)) {
            cells.push(*c);
            y.push(s.yield_ as f64);
            clk.push(s.clicks as f64 * click_s);
            cleared.push(s.cleared);
        }
    }
    let n = cells.len();
    let non_positive = (0..n).filter(|&i| y[i] - lam * clk[i] <= 0.0).count();
    let select_secs = t.elapsed().as_secs_f64();
    if n == 0 {
        eprintln!("[pointbench] ERROR {}: no cell with positive worth and no greedy cell; position-spin arms left out", what);
        return None;
    }
    Some(CellSel { cells, y, clk, cleared, positive: positive.len(), thinned, g_used, top_cut, extra: extra.len(), non_positive, select_secs })
}

struct RawTravel {
    pair: Vec<Option<Travel>>,
    row_in: Vec<Option<Travel>>,
    tau_out: Vec<f64>,
    tau_ee: f64,
    rows_secs: f64,
    exit_secs: f64,
    tree: Option<TreeStats>,
    legs: Option<RawLegs>,
}

#[allow(clippy::too_many_arguments)]
fn psb_travel(pl: &mut Planner, cells: &[P], entrance: P, exit: P, cap: bool, tree: bool, threads: usize, legs: Option<(&[Vec<u32>], bool)>) -> RawTravel {
    let n = cells.len();
    let t = Instant::now();
    let mut pair: Vec<Option<Travel>> = vec![None; n * n];
    let row_in: Vec<Option<Travel>>;
    let mut stats: Option<TreeStats> = None;
    let mut pair_legs: Option<(Vec<Option<LegGain>>, Vec<Option<LegGain>>)> = None;
    if legs.is_some() && !tree {
        eprintln!("[pointbench] ERROR psb_travel: the leg term needs the tree travel builder; no legs swept");
    }
    if tree {
        let mut sources: Vec<P> = cells.to_vec();
        sources.push(entrance);
        let src_excl: Vec<Vec<u32>> = match legs {
            Some((ex, _)) => ex.iter().cloned().chain(std::iter::once(Vec::new())).collect(),
            None => Vec::new(),
        };
        let spec = legs.map(|(ex, _)| LegSpec { src_excl: &src_excl, to_excl: ex });
        let (rows, lrows, st) = pl.route_travel_tree_legs(&sources, cells, cap, threads, spec);
        for (a, row) in rows.iter().take(n).enumerate() {
            for (b, tr) in row.iter().enumerate() {
                if a != b {
                    pair[a * n + b] = *tr;
                }
            }
        }
        row_in = rows[n].clone();
        if let Some(lr) = lrows {
            let mut pl_legs: Vec<Option<LegGain>> = vec![None; n * n];
            for (a, row) in lr.iter().take(n).enumerate() {
                for (b, g) in row.iter().enumerate() {
                    if a != b {
                        pl_legs[a * n + b] = *g;
                    }
                }
            }
            pair_legs = Some((pl_legs, lr[n].clone()));
        }
        stats = Some(st);
    } else {
        for a in 0..n {
            let row = pl.route_travel(cells[a], cells, cap);
            for (b, tr) in row.iter().enumerate() {
                if a != b {
                    pair[a * n + b] = *tr;
                }
            }
        }
        row_in = pl.route_travel(entrance, cells, cap);
    }
    let rows_secs = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let tau_out = if tree { pl.route_travel_exit_par(cells, exit, threads) } else { pl.route_travel_exit(cells, exit) };
    let tau_ee = pl.route_travel_exit(&[entrance], exit)[0];
    let exit_secs = t.elapsed().as_secs_f64();
    let mut raw_legs: Option<RawLegs> = None;
    if let (Some((ex, check)), Some((pl_legs, in_legs))) = (legs, pair_legs) {
        let t = Instant::now();
        let (out, bad) = pl.route_exit_legs(cells, ex, exit, threads, check);
        let (ee, bad_ee) = pl.route_exit_legs(&[entrance], &[Vec::new()], exit, 1, check);
        let leg_exit_secs = t.elapsed().as_secs_f64();
        let worker = stats.as_ref().map_or(0.0, |s| s.leg_secs);
        let used = threads.max(1).min(n + 1) as f64;
        raw_legs = Some(RawLegs { pair: pl_legs, row_in: in_legs, out, ee: ee[0], secs: worker / used + leg_exit_secs, worker_secs: worker,
            exit_secs: leg_exit_secs, check_bad: bad + bad_ee });
    }
    RawTravel { pair, row_in, tau_out, tau_ee, rows_secs, exit_secs, tree: stats, legs: raw_legs }
}

#[allow(clippy::too_many_arguments)]
fn psb_finish(sel: &CellSel, raw: &RawTravel, lam: f64, n_chests: usize, cap: bool, opts: &TravelOpts, n_max: usize, greedy_on: bool,
    greedy_cells: usize, t_travel: Instant, leg: Option<(LegOpts, f64)>, what: &str) -> PsbTable {
    let n = sel.cells.len();
    let mut tau = vec![0f64; n * n];
    let mut missing: Vec<usize> = Vec::new();
    let mut flights = 0usize;
    for a in 0..n {
        for b in 0..n {
            if a == b {
                continue;
            }
            match raw.pair[a * n + b] {
                Some(tr) => {
                    tau[a * n + b] = tr.secs;
                    if tr.flight {
                        flights += 1;
                    }
                }
                None => missing.push(a * n + b),
            }
        }
    }
    let mut tau_in = vec![0f64; n];
    let mut missing_in: Vec<usize> = Vec::new();
    let mut flights_in = 0usize;
    for (b, tr) in raw.row_in.iter().enumerate() {
        match tr {
            Some(tr) => {
                tau_in[b] = tr.secs;
                if tr.flight {
                    flights_in += 1;
                }
            }
            None => missing_in.push(b),
        }
    }
    let tau_out = raw.tau_out.clone();
    let tau_ee = raw.tau_ee;
    let mut refused = vec![false; n * n];
    for &k in &missing {
        refused[k] = true;
    }
    let mut refused_in = vec![false; n];
    for &k in &missing_in {
        refused_in[k] = true;
    }
    let mut max_finite = tau_ee.max(0.0);
    for a in 0..n {
        for b in 0..n {
            if a != b && !refused[a * n + b] {
                max_finite = max_finite.max(tau[a * n + b]);
            }
        }
        if !refused_in[a] {
            max_finite = max_finite.max(tau_in[a]);
        }
        max_finite = max_finite.max(tau_out[a]);
    }
    let refused_tau = opts.refused * max_finite;
    if !missing.is_empty() || !missing_in.is_empty() {
        eprintln!("[pointbench] ERROR {}: {} of {} cell pairs and {} of {} entrance legs have no transition the planner would price{}; charged {:.3} s ({} x the largest finite)",
            what, missing.len(), n * (n - 1), missing_in.len(), n, if cap { " under the cap" } else { "" }, refused_tau, opts.refused);
    }
    for &k in &missing {
        tau[k] = refused_tau;
    }
    for &k in &missing_in {
        tau_in[k] = refused_tau;
    }
    let off: Vec<f64> = (0..n * n).filter(|&k| k / n != k % n && !refused[k]).map(|k| tau[k]).collect();
    let mean_tau = if off.is_empty() { 0.0 } else { off.iter().sum::<f64>() / off.len() as f64 };
    let mut travel_secs = t_travel.elapsed().as_secs_f64();
    let mut leg_tables: Option<LegTables> = None;
    let mut leg_json = serde_json::Value::Null;
    let (tau, tau_in, tau_out, tau_ee) = match (leg, raw.legs.as_ref()) {
        (Some((lo, click_s)), Some(rl)) => {
            let (te, te_in, te_out, te_ee, lt, lj) = leg_effective(&tau, &tau_in, &tau_out, tau_ee, &refused, &refused_in, raw, rl, lam, lo.scale, click_s, what);
            travel_secs -= rl.secs;
            leg_tables = Some(LegTables { tau, tau_in, tau_out, tau_ee, ..lt });
            leg_json = lj;
            (te, te_in, te_out, te_ee)
        }
        (Some(_), None) => {
            eprintln!("[pointbench] ERROR {}: the leg term is on but no legs were swept; the model has no walking yield", what);
            (tau, tau_in, tau_out, tau_ee)
        }
        _ => (tau, tau_in, tau_out, tau_ee),
    };
    let mut inst = posspin::Inst::new(lam, sel.y.clone(), sel.clk.clone(), &sel.cleared, n_chests, tau, tau_in, tau_out, tau_ee);
    let bonus = match env_num::<f64>("PSB_BONUS", "0") {
        Ok(b) => b,
        Err(e) => {
            eprintln!("[pointbench] ERROR {}: {}; per-stop bonus left at 0", what, e);
            0.0
        }
    };
    if bonus != 0.0 {
        for w in inst.w.iter_mut() {
            *w += bonus;
        }
    }
    let wmax = inst.w.iter().cloned().fold(f64::MIN, f64::max);
    let mut json = json!({"nMax": n_max, "cells": n, "positive": sel.positive, "thinned": sel.thinned, "g": sel.g_used, "topCut": sel.top_cut,
        "greedyOn": greedy_on, "greedyCells": greedy_cells, "greedyExtra": sel.extra, "nonPositive": sel.non_positive, "wMax": wmax,
        "travel": {"pairs": n * (n - 1), "refused": missing.len(), "flights": flights, "entranceRefused": missing_in.len(), "entranceFlights": flights_in,
            "maxFinite": max_finite, "refusedTau": refused_tau, "meanPairTau": mean_tau, "tauEntranceExit": tau_ee, "cap": cap},
        "selectSecs": sel.select_secs, "buildSecs": travel_secs});
    if let Some(st) = &raw.tree {
        json["travel"]["mode"] = json!("tree");
        json["travel"]["tableThreads"] = json!(opts.threads);
        json["travel"]["treeClosed"] = json!(st.closed);
        json["travel"]["treeMissing"] = json!(st.missing);
        json["travel"]["rowsSecs"] = json!(raw.rows_secs);
        json["travel"]["exitSecs"] = json!(raw.exit_secs);
    }
    if opts.refused != 2.0 {
        json["travel"]["refusedMult"] = json!(opts.refused);
    }
    if !leg_json.is_null() {
        json["leg"] = leg_json;
    }
    PsbTable { cells: sel.cells.clone(), inst, json, select_secs: sel.select_secs, travel_secs, legs: leg_tables }
}

#[allow(clippy::too_many_arguments)]
fn leg_effective(tau: &[f64], tau_in: &[f64], tau_out: &[f64], tau_ee: f64, refused: &[bool], refused_in: &[bool], raw: &RawTravel, rl: &RawLegs,
    lam: f64, scale: f64, click_s: f64, what: &str) -> (Vec<f64>, Vec<f64>, Vec<f64>, f64, LegTables, serde_json::Value) {
    let n = tau_in.len();
    let mut te = tau.to_vec();
    let mut te_in = tau_in.to_vec();
    let mut te_out = tau_out.to_vec();
    let mut g = vec![0i32; n * n];
    let mut nn = vec![0u32; n * n];
    let mut g_in = vec![0i32; n];
    let mut n_in = vec![0u32; n];
    let mut lost = 0usize;
    let (mut walk_g, mut walk_cnt, mut walk_max, mut walk_chests, mut walk_clicks) = (0f64, 0usize, f64::MIN, 0f64, 0f64);
    let (mut fly_g, mut fly_cnt) = (0f64, 0usize);
    let mut negative = 0usize;
    let mut priced = 0usize;
    let mut min_eff = f64::INFINITY;
    for k in 0..n * n {
        if k / n == k % n || refused[k] {
            continue;
        }
        priced += 1;
        match rl.pair[k] {
            Some(lg) => {
                let gain = lg.g as f64 - lam * lg.n as f64 * click_s;
                g[k] = lg.g;
                nn[k] = lg.n;
                te[k] = tau[k] - scale * gain / lam;
                if raw.pair[k].map_or(false, |t| t.flight) {
                    fly_g += gain;
                    fly_cnt += 1;
                } else {
                    walk_g += gain;
                    walk_cnt += 1;
                    walk_max = walk_max.max(gain);
                    walk_chests += lg.g as f64;
                    walk_clicks += lg.n as f64;
                }
            }
            None => lost += 1,
        }
        if te[k] < 0.0 {
            negative += 1;
        }
        min_eff = min_eff.min(te[k]);
    }
    let mut in_g = 0f64;
    for b in 0..n {
        if refused_in[b] {
            continue;
        }
        match rl.row_in[b] {
            Some(lg) => {
                let gain = lg.g as f64 - lam * lg.n as f64 * click_s;
                g_in[b] = lg.g;
                n_in[b] = lg.n;
                te_in[b] = tau_in[b] - scale * gain / lam;
                in_g += gain;
            }
            None => lost += 1,
        }
    }
    if lost > 0 {
        eprintln!("[pointbench] ERROR {}: {} priced legs have no swept leg; they get no walking yield", what, lost);
    }
    let mut out_g = 0f64;
    let (mut out_clk_secs, mut out_clicks) = (0f64, 0f64);
    for a in 0..n {
        let ol = rl.out[a];
        let gain = ol.g as f64 - lam * (ol.secs - tau_out[a]);
        te_out[a] = tau_out[a] - scale * gain / lam;
        out_g += gain;
        out_clk_secs += ol.secs - tau_out[a];
        out_clicks += ol.n as f64;
    }
    let ee_gain = rl.ee.g as f64 - lam * (rl.ee.secs - tau_ee);
    let te_ee = tau_ee - scale * ee_gain / lam;
    let mean = |s: f64, c: usize| if c > 0 { s / c as f64 } else { 0.0 };
    let lj = json!({"scale": scale, "clickS": click_s, "secs": rl.secs, "workerSecs": rl.worker_secs, "exitSecs": rl.exit_secs, "exitCheckMismatch": rl.check_bad,
        "walkPairs": walk_cnt, "meanWalkG": mean(walk_g, walk_cnt), "maxWalkG": if walk_cnt > 0 { walk_max } else { 0.0 },
        "meanWalkChests": mean(walk_chests, walk_cnt), "meanWalkClicks": mean(walk_clicks, walk_cnt), "flightPairs": fly_cnt, "meanFlightG": mean(fly_g, fly_cnt),
        "negativeEffective": mean(negative as f64, priced), "minEffectiveLamTau": lam * min_eff, "meanEntranceG": mean(in_g, n - refused_in.iter().filter(|r| **r).count()),
        "meanExitG": mean(out_g, n), "exitClickSecsPerClick": if out_clicks > 0.0 { out_clk_secs / out_clicks } else { 0.0 },
        "emptyRoute": {"g": rl.ee.g, "n": rl.ee.n, "secs": rl.ee.secs, "moveSecs": tau_ee, "G": ee_gain}, "lost": lost});
    let lt = LegTables { scale, click_s, tau: Vec::new(), tau_in: Vec::new(), tau_out: Vec::new(), tau_ee, g, n: nn, g_in, n_in, out: rl.out.clone(), ee: rl.ee, secs: rl.secs };
    (te, te_in, te_out, te_ee, lt, lj)
}

#[allow(clippy::too_many_arguments)]
fn psb_table(pl: &mut Planner, cand_cells: &[P], solos: &[Solo], greedy_cells: &[P], entrance: P, exit: P, lam: f64, click_s: f64,
    n_max: usize, greedy_on: bool, cap: bool, n_chests: usize, opts: &TravelOpts, leg: Option<LegOpts>, what: &str) -> Option<PsbTable> {
    let sel = psb_cells(pl, cand_cells, solos, greedy_cells, lam, click_s, n_max, greedy_on, what)?;
    let t = Instant::now();
    let raw = psb_travel(pl, &sel.cells, entrance, exit, cap, opts.tree, opts.threads, leg.map(|l| (sel.cleared.as_slice(), l.check)));
    Some(psb_finish(&sel, &raw, lam, n_chests, cap, opts, n_max, greedy_on, greedy_cells.len(), t, leg.map(|l| (l, click_s)), what))
}

fn psb_price(pl: &mut Planner, entrance: P, exit: P, cells: &[P], route: &[usize], cap: bool) -> (Route, usize, f64) {
    let t = Instant::now();
    let steps: Vec<Step> = route.iter().map(|&i| Step::Point { cell: cells[i] }).collect();
    let (rt, work) = pl.route_price(entrance, exit, &steps, cap);
    (rt, work.dead, t.elapsed().as_secs_f64())
}

fn psb_record(tab: &PsbTable, route: &[usize], rt: &Route, dead: usize, lam: f64) -> serde_json::Value {
    let (inst, cells) = (&tab.inst, &tab.cells);
    let (v, y, t) = inst.model_value(route);
    let last = rt.prefix[rt.prefix.len() - 1];
    let mut rec = json!({"model": {"v": v, "y": y, "t": t, "len": route.len()},
        "real": {"y": last.0, "t": last.1, "s": last.0 as f64 - lam * last.1, "len": rt.len(), "dead": dead},
        "stop": stop_of(&rt.prefix, lam),
        "cells": route.iter().map(|&i| json!([cells[i].x, cells[i].y, cells[i].z])).collect::<Vec<_>>()});
    if let Some(mp) = model_parts(tab, route) {
        rec["modelParts"] = mp;
    }
    rec
}

enum PsbQ {
    Explicit { b: posspin::Built, setup: SbSetup },
    Fast { prob: psb_solver::Problem, exec: psb_solver::Exec, setup: psb_solver::Setup, a: f64, r: f64, gpu: Option<psb_solver::GpuCtx<'static>>, discrete: bool },
}

thread_local! {
    static GPU_LIB: std::cell::Cell<Option<Option<&'static psb_solver::GpuLib>>> = const { std::cell::Cell::new(None) };
}

thread_local! {
    static GPU_START_SECS: std::cell::Cell<f64> = std::cell::Cell::new(0.0);
}

fn gpu_lib() -> Option<&'static psb_solver::GpuLib> {
    GPU_LIB.with(|c| {
        if let Some(v) = c.get() {
            return v;
        }
        let t = Instant::now();
        let loaded = psb_solver::GpuLib::load(None);
        if let Ok(lib) = &loaded {
            match psb_solver::Problem::new(1.0, &[1.0, 1.0], &[0.0, 0.0], &[1.0, 1.0], &[0.0; 4], &[0.0, 1.0, 1.0, 0.0], &[1.0, 1.0], &[1.0, 1.0], 1.0, 2, 1.0, 2.0) {
                Ok(pr) => {
                    if let Err(e) = lib.context(&pr) {
                        eprintln!("[pointbench] ERROR GPU warm-up context failed ({}); the first room's qBuild stage will include the CUDA start", e);
                    }
                }
                Err(e) => eprintln!("[pointbench] ERROR GPU warm-up problem refused ({}); the first room's qBuild stage will include the CUDA start", e),
            }
        }
        let secs = t.elapsed().as_secs_f64();
        GPU_START_SECS.with(|g| g.set(g.get() + secs));
        eprintln!("[pointbench] GPU library loaded and CUDA started in {:.3} s (once per thread; kept out of the qBuild stage)", secs);
        let v: Option<&'static psb_solver::GpuLib> = match loaded {
            Ok(l) => Some(Box::leak(Box::new(l))),
            Err(e) => {
                eprintln!("[pointbench] ERROR PSB_GPU=1 but the GPU library did not load ({}); the CPU solver is used", e);
                None
            }
        };
        c.set(Some(v));
        v
    })
}

impl PsbQ {
    fn new(inst: &posspin::Inst, p: usize, a_scale: f64, ps: &PsbCfg, what: &str) -> Option<(PsbQ, f64, f64)> {
        if !ps.fast {
            let t = Instant::now();
            let b = inst.build(p, a_scale, ps.r);
            let q_secs = t.elapsed().as_secs_f64();
            let t = Instant::now();
            let setup = sb_setup(&b.q, what)?;
            return Some((PsbQ::Explicit { b, setup }, q_secs, t.elapsed().as_secs_f64()));
        }
        let gpu_start0 = GPU_START_SECS.with(|g| g.get());
        let t = Instant::now();
        let prob = match psb_solver::Problem::new(inst.lam, &inst.y, &inst.clk, &inst.w, &inst.o, &inst.tau, &inst.tau_in, &inst.tau_out, inst.tau_ee, p, a_scale, ps.r) {
            Ok(pr) => pr,
            Err(e) => {
                eprintln!("[pointbench] ERROR {}: structured problem refused ({}); psb arms left out", what, e);
                return None;
            }
        };
        let exec = match psb_solver::Exec::new(ps.solver_threads, true) {
            Ok(e) => e,
            Err(e) => {
                eprintln!("[pointbench] ERROR {}: no thread pool for the structured solver ({}); psb arms left out", what, e);
                return None;
            }
        };
        let gpu = if ps.gpu {
            gpu_lib().and_then(|lib| match lib.context(&prob) {
                Ok(c) => Some(c),
                Err(e) => {
                    eprintln!("[pointbench] ERROR {}: no GPU context ({}); the CPU solver is used", what, e);
                    None
                }
            })
        } else {
            None
        };
        let q_secs = (t.elapsed().as_secs_f64() - (GPU_START_SECS.with(|g| g.get()) - gpu_start0)).max(0.0);
        let t = Instant::now();
        let opts = psb_solver::SetupOpts { early_tol: if ps.setup_fast { Some(1e-5) } else { None }, power_f32: ps.setup_fast, c0_scale: ps.c0_scale, ..Default::default() };
        let set = match &gpu {
            Some(g) => psb_solver::setup_gpu(&prob, &exec, g, &opts),
            None => psb_solver::setup(&prob, &exec, &opts),
        };
        let setup = match set {
            Ok(s) => s,
            Err(e) => {
                eprintln!("[pointbench] ERROR {}: structured setup failed ({}); psb arms left out", what, e);
                return None;
            }
        };
        let wmax = inst.w.iter().cloned().fold(f64::MIN, f64::max);
        let setup_secs = t.elapsed().as_secs_f64();
        Some((PsbQ::Fast { prob, exec, setup, a: a_scale * wmax, r: ps.r * a_scale * wmax, gpu, discrete: ps.discrete }, q_secs, setup_secs))
    }

    fn value(&self, x: &[bool]) -> f64 {
        match self {
            PsbQ::Explicit { b, .. } => b.q.value(x),
            PsbQ::Fast { prob, .. } => prob.value(x),
        }
    }

    fn run(&self, steps: usize, reps: usize, replicas: usize, key: &str, seed: u64) -> (Vec<(Vec<bool>, f64, Vec<bool>)>, serde_json::Value) {
        match self {
            PsbQ::Explicit { b, setup } => {
                let mut rng = sq::Rng::new(key, seed);
                let (x, v, raw) = sb_run(&b.q, &b.q, setup, steps, reps, &mut rng);
                (vec![(x, v, raw)], json!(null))
            }
            PsbQ::Fast { prob, exec, setup, gpu, discrete, .. } => {
                let r = replicas.max(reps).max(1);
                let opts = psb_solver::DynOpts { steps, c0: setup.c0, dt: setup.dt, a_start: setup.a_start as f32, discrete: *discrete };
                let ns = prob.nspins;
                let t = Instant::now();
                let (xs, on_gpu) = match gpu {
                    Some(g) => psb_solver::batch_or_cpu(prob, exec, Some(g), &opts, key, seed, r),
                    None => {
                        let mut x = Vec::with_capacity(r * ns);
                        for o in psb_solver::bifurcate_batch(prob, exec, &opts, key, seed, r) {
                            x.extend_from_slice(&o.x);
                        }
                        (x, false)
                    }
                };
                let dyn_secs = t.elapsed().as_secs_f64();
                let t = Instant::now();
                let mut flips = 0usize;
                let mut one_hot = 0usize;
                let mut out = Vec::with_capacity(r);
                for k in 0..r {
                    let raw: Vec<bool> = xs[k * ns..(k + 1) * ns].iter().map(|v| *v >= 0.0).collect();
                    one_hot += psb_solver::one_hot_positions(prob, &raw);
                    let mut x = raw.clone();
                    flips += psb_solver::polish(prob, exec, &mut x);
                    let v = prob.value(&x);
                    out.push((x, v, raw));
                }
                let diag = json!({"replicas": r, "gpu": on_gpu, "discrete": discrete, "dynamicsSecs": dyn_secs, "polishSecs": t.elapsed().as_secs_f64(),
                    "polishFlips": flips, "oneHotRaw": one_hot as f64 / (r * prob.p) as f64});
                (out, diag)
            }
        }
    }

    fn info(&self) -> serde_json::Value {
        match self {
            PsbQ::Explicit { b, setup } => json!({"spins": b.q.n, "pairs": b.pairs, "A": b.a, "R": b.r, "PA": b.p as f64 * b.a, "lamJ": setup.lam_j,
                "lamMin": setup.lam_min, "c0": setup.c0, "aStart": setup.a_start, "dt": setup.dt}),
            PsbQ::Fast { prob, setup, a, r, .. } => json!({"spins": prob.nspins, "pairs": 0, "A": a, "R": r, "PA": prob.p as f64 * a, "lamJ": setup.lam_max,
                "lamMin": setup.lam_min, "c0": setup.c0, "aStart": setup.a_start, "dt": setup.dt, "solver": "fast",
                "powerIters": [setup.spec.max.iters, setup.spec.min.iters], "c0Secs": setup.c0_secs, "spectrumSecs": setup.spectrum_secs}),
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn ls_pick(pl: &mut Planner, inst: &posspin::Inst, cells: &[P], entrance: P, exit: P, lam: f64, p: usize, ps: &PsbCfg, cap: bool,
    starts: &[Vec<usize>]) -> (posspin::Ls, Route, usize, f64, f64, serde_json::Value) {
    let t = Instant::now();
    let mut ls_all: Vec<posspin::Ls> = Vec::with_capacity(starts.len());
    for start in starts {
        ls_all.push(if ps.ls_fast { inst.local_search_fast(start, p) } else { inst.local_search(start, p) });
    }
    let ls_secs = t.elapsed().as_secs_f64();
    let mut pick_json = json!({"rule": ps.pick, "candidates": starts.len()});
    let (ls, rt, dead, price_secs) = if ps.pick == "real" {
        if ps.pick_top > 0 && ps.pick_top < ls_all.len() {
            ls_all.sort_by(|a, b| b.v.partial_cmp(&a.v).expect("finite model value"));
            ls_all.truncate(ps.pick_top);
            pick_json["priced"] = json!(ps.pick_top);
        }
        let mut priced: Vec<(Route, usize, f64)> = ls_all.iter().map(|l| psb_price(pl, entrance, exit, cells, &l.route, cap)).collect();
        let total: f64 = priced.iter().map(|x| x.2).sum();
        let ss: Vec<f64> = priced.iter().map(|x| x.0.best(lam).0).collect();
        let mut bi = 0usize;
        for k in 0..ss.len() {
            if ss[k] > ss[bi] {
                bi = k;
            }
        }
        let mut sorted = ss.clone();
        sorted.sort_by(|a, b| a.partial_cmp(b).expect("finite surplus"));
        pick_json["realS"] = json!({"min": sorted[0], "median": sorted[sorted.len() / 2], "max": sorted[sorted.len() - 1], "first": ss[0]});
        if ps.pick_top == 0 {
            pick_json["pairs"] = json!(ls_all.iter().zip(ss.iter()).map(|(l, s)| json!([l.v, s])).collect::<Vec<_>>());
        }
        let (rt, dead, _) = priced.swap_remove(bi);
        (ls_all.swap_remove(bi), rt, dead, total)
    } else {
        let mut bi = 0usize;
        for k in 0..ls_all.len() {
            if ls_all[k].v > ls_all[bi].v {
                bi = k;
            }
        }
        let l = ls_all.swap_remove(bi);
        let (rt, dead, secs) = psb_price(pl, entrance, exit, cells, &l.route, cap);
        (l, rt, dead, secs)
    };
    (ls, rt, dead, ls_secs, price_secs, pick_json)
}

struct PsbSeed {
    name: String,
    route: Route,
    stages: serde_json::Value,
    extra: serde_json::Value,
}

#[allow(clippy::too_many_arguments)]
fn run_psb(pl: &mut Planner, key: &str, cand_cells: &[P], solos: &[Solo], greedy_cells: &[P], entrance: P, exit: P, lam: f64, click_s: f64,
    n_chests: usize, base: &serde_json::Value, salt: u64, cfg: &Cfg) -> (Vec<PsbSeed>, serde_json::Value) {
    let ps = &cfg.psb;
    let mut seeds: Vec<PsbSeed> = Vec::new();
    let mut tables: Vec<serde_json::Value> = Vec::new();
    let mut arms: Vec<serde_json::Value> = Vec::new();
    let stages = |extra: serde_json::Value| -> serde_json::Value {
        let mut s = base.clone();
        if let (Some(o), Some(e)) = (s.as_object_mut(), extra.as_object()) {
            for (k, v) in e {
                o.insert(k.clone(), v.clone());
            }
        }
        s
    };
    if ps.leg.is_some() && !ps.travel.tree {
        eprintln!("[pointbench] ERROR room {}: PSB_LEG=1 needs PSB_TRAVEL=tree; position-spin arms left out", key);
        return (seeds, json!({"error": "PSB_LEG=1 needs PSB_TRAVEL=tree", "lambda": lam}));
    }
    for &n_max in &ps.n {
        let what = format!("room {} psb n{}", key, n_max);
        let tab = match psb_table(pl, cand_cells, solos, greedy_cells, entrance, exit, lam, click_s, n_max, ps.greedy, cfg.cap, n_chests, &ps.travel, ps.leg, &what) {
            Some(t) => t,
            None => {
                tables.push(json!({"nMax": n_max, "cells": 0}));
                continue;
            }
        };
        tables.push(tab.json.clone());
        let leg_secs = tab.legs.as_ref().map(|l| l.secs);
        let stages = |extra: serde_json::Value| -> serde_json::Value {
            let mut s = stages(extra);
            if let Some(l) = leg_secs {
                s["leg"] = json!(l);
            }
            s
        };
        let inst = &tab.inst;
        let cells = &tab.cells;
        for &p in &ps.p {
            let name = format!("pmodel/n{}/p{}", n_max, p);
            let t = Instant::now();
            let ls = if ps.ls_fast { inst.local_search_fast(&[], p) } else { inst.local_search(&[], p) };
            let ls_secs = t.elapsed().as_secs_f64();
            let (rt, dead, price_secs) = psb_price(pl, entrance, exit, cells, &ls.route, cfg.cap);
            let st = stages(json!({"select": tab.select_secs, "travel": tab.travel_secs, "localSearch": ls_secs, "price": price_secs}));
            let mut rec = psb_record(&tab, &ls.route, &rt, dead, lam);
            rec["arm"] = json!(name);
            rec["n"] = json!(n_max);
            rec["p"] = json!(p);
            rec["lsMoves"] = json!(ls.moves);
            rec["lsEvals"] = json!(ls.evals);
            rec["stages"] = st.clone();
            arms.push(rec);
            seeds.push(PsbSeed { name, route: rt, stages: st, extra: json!({"deadDropped": dead}) });
            let a_list: &[f64] = if ps.skip_sb { &[] } else { &ps.a };
            for &a_scale in a_list {
                let wmax = inst.w.iter().cloned().fold(f64::MIN, f64::max);
                if !(wmax > 0.0) {
                    eprintln!("[pointbench] ERROR {} p{} a{}: the largest cell worth is {}; the penalty scale A needs it positive, psb arms left out", what, p, a_scale, wmax);
                    continue;
                }
                let (pq, q_secs, setup_secs) = match PsbQ::new(inst, p, a_scale, ps, &format!("{} p{} a{}", what, p, a_scale)) {
                    Some(v) => v,
                    None => continue,
                };
                for &steps in &ps.steps {
                    let name = format!("psb/n{}/p{}/a{}/s{}", n_max, p, a_scale, steps);
                    let t = Instant::now();
                    let (cands, diag) = pq.run(steps, ps.reps, ps.replicas, key, salt ^ 0x5b10 ^ name_salt(&name));
                    let dyn_secs = t.elapsed().as_secs_f64();
                    let mut best_c = 0usize;
                    for (k, c) in cands.iter().enumerate() {
                        if c.1 > cands[best_c].1 {
                            best_c = k;
                        }
                    }
                    let (x, qv, raw) = (cands[best_c].0.clone(), cands[best_c].1, cands[best_c].2.clone());
                    let t = Instant::now();
                    let route = inst.decode(&x, p);
                    let dec_secs = t.elapsed().as_secs_f64();
                    let raw_stats = inst.stats(&raw, p);
                    let pol_stats = inst.stats(&x, p);
                    let (rt, dead, price_secs) = psb_price(pl, entrance, exit, cells, &route, cfg.cap);
                    let st = stages(json!({"select": tab.select_secs, "travel": tab.travel_secs, "qBuild": q_secs, "sbSetup": setup_secs, "sbDynamics": dyn_secs, "decode": dec_secs, "price": price_secs}));
                    let mut rec = psb_record(&tab, &route, &rt, dead, lam);
                    let mut rj = raw_stats.json();
                    rj["qValue"] = json!(pq.value(&raw));
                    let mut pj = pol_stats.json();
                    pj["qValue"] = json!(qv);
                    rec["arm"] = json!(name);
                    rec["n"] = json!(n_max);
                    rec["p"] = json!(p);
                    let mut qj = pq.info();
                    qj["steps"] = json!(steps);
                    qj["reps"] = json!(ps.reps);
                    qj["decodedQ"] = json!(pq.value(&inst.encode(&route, p)));
                    if !diag.is_null() {
                        qj["run"] = diag;
                    }
                    rec["qubo"] = qj;
                    rec["raw"] = rj;
                    rec["polished"] = pj;
                    rec["stages"] = st.clone();
                    arms.push(rec);
                    seeds.push(PsbSeed { name: name.clone(), route: rt, stages: st.clone(), extra: json!({"deadDropped": dead}) });

                    let ls_name = format!("psb_ls/n{}/p{}/a{}/s{}", n_max, p, a_scale, steps);
                    let cand_idx: Vec<usize> = if ps.pick == "q" { vec![best_c] } else { (0..cands.len()).collect() };
                    let starts: Vec<Vec<usize>> = cand_idx.iter().map(|&ci| if ci == best_c { route.clone() } else { inst.decode(&cands[ci].0, p) }).collect();
                    let (ls, rt, dead, ls_secs, price_secs, pick_json) = ls_pick(pl, inst, cells, entrance, exit, lam, p, ps, cfg.cap, &starts);
                    let mut st2 = st.clone();
                    st2["localSearch"] = json!(ls_secs);
                    st2["price"] = json!(price_secs);
                    let mut rec = psb_record(&tab, &ls.route, &rt, dead, lam);
                    rec["arm"] = json!(ls_name);
                    rec["n"] = json!(n_max);
                    rec["p"] = json!(p);
                    rec["lsMoves"] = json!(ls.moves);
                    rec["lsEvals"] = json!(ls.evals);
                    if ps.pick != "q" || cands.len() > 1 {
                        rec["pick"] = pick_json;
                    }
                    rec["stages"] = st2.clone();
                    arms.push(rec);
                    seeds.push(PsbSeed { name: ls_name, route: rt, stages: st2, extra: json!({"deadDropped": dead}) });
                }
            }
            if ps.sa.on {
                run_psa(pl, key, &tab, entrance, exit, lam, n_max, p, salt, cfg, &stages, &mut arms, &mut seeds);
            }
        }
    }
    let fixed = pl.route_fixed_secs();
    (seeds, json!({"fixedS": fixed, "lambda": lam, "r": ps.r, "reps": ps.reps, "greedy": ps.greedy, "tables": tables, "arms": arms}))
}

#[allow(clippy::too_many_arguments)]
fn run_psa(pl: &mut Planner, key: &str, tab: &PsbTable, entrance: P, exit: P, lam: f64, n_max: usize, p: usize, salt: u64, cfg: &Cfg,
    stages: &dyn Fn(serde_json::Value) -> serde_json::Value, arms: &mut Vec<serde_json::Value>, seeds: &mut Vec<PsbSeed>) {
    let ps = &cfg.psb;
    let sa = &ps.sa;
    let inst = &tab.inst;
    let cells = &tab.cells;
    let mean_w = inst.w.iter().sum::<f64>() / inst.n as f64;
    if !(mean_w > 0.0) {
        eprintln!("[pointbench] ERROR room {} psa n{} p{}: the mean cell worth is {}; the temperatures need it positive, psa arms left out", key, n_max, p, mean_w);
        return;
    }
    for &t0s in &sa.t0 {
        for &steps in &sa.steps {
            let name = format!("psa/n{}/p{}/t{}/s{}", n_max, p, t0s, steps);
            let (t0, t1) = (t0s * mean_w, sa.t1 * mean_w);
            let t = Instant::now();
            let chains = inst.anneal_batch_stats(p, steps, t0, t1, key, salt ^ 0x5a17 ^ name_salt(&name), sa.replicas, sa.threads);
            let batch_secs = t.elapsed().as_secs_f64();
            let mut best = 0usize;
            for k in 0..chains.len() {
                if chains[k].0.v > chains[best].0.v {
                    best = k;
                }
            }
            let mut vs: Vec<f64> = chains.iter().map(|c| c.0.v).collect();
            vs.sort_by(|a, b| a.partial_cmp(b).expect("finite model value"));
            let steps_all: u64 = chains.iter().map(|c| c.1.steps).sum();
            let acc_all: u64 = chains.iter().map(|c| c.1.accepted).sum();
            let imp_all: u64 = chains.iter().map(|c| c.1.impossible).sum();
            let chain_secs: f64 = chains.iter().map(|c| c.1.secs).sum();
            let mut tried = [0u64; 5];
            let mut acc = [0u64; 5];
            for c in &chains {
                for k in 0..5 {
                    tried[k] += c.1.tried[k];
                    acc[k] += c.1.acc[k];
                }
            }
            let anneal_json = json!({"replicas": sa.replicas, "threads": sa.threads, "steps": steps, "t0Scale": t0s, "t1Scale": sa.t1, "meanW": mean_w,
                "t0": t0, "t1": t1, "batchSecs": batch_secs, "accepted": acc_all as f64 / steps_all as f64, "impossible": imp_all as f64 / steps_all as f64,
                "triesPerSecPerChain": if chain_secs > 0.0 { steps_all as f64 / chain_secs } else { 0.0 },
                "moveAccepted": (0..5).map(|k| if tried[k] > 0 { acc[k] as f64 / tried[k] as f64 } else { 0.0 }).collect::<Vec<_>>(),
                "chainV": {"min": vs[0], "median": vs[vs.len() / 2], "max": vs[vs.len() - 1]}, "bestChain": best,
                "bestStep": chains[best].1.best_step});
            let route = chains[best].0.route.clone();
            let (rt, dead, price_secs) = psb_price(pl, entrance, exit, cells, &route, cfg.cap);
            let st = stages(json!({"select": tab.select_secs, "travel": tab.travel_secs, "anneal": batch_secs, "price": price_secs}));
            let mut rec = psb_record(tab, &route, &rt, dead, lam);
            rec["arm"] = json!(name);
            rec["n"] = json!(n_max);
            rec["p"] = json!(p);
            rec["anneal"] = anneal_json.clone();
            rec["stages"] = st.clone();
            arms.push(rec);
            seeds.push(PsbSeed { name, route: rt, stages: st.clone(), extra: json!({"deadDropped": dead}) });

            let ls_name = format!("psa_ls/n{}/p{}/t{}/s{}", n_max, p, t0s, steps);
            let starts: Vec<Vec<usize>> = if ps.pick == "q" { vec![route] } else { chains.iter().map(|c| c.0.route.clone()).collect() };
            let (ls, rt, dead, ls_secs, price_secs, pick_json) = ls_pick(pl, inst, cells, entrance, exit, lam, p, ps, cfg.cap, &starts);
            let mut st2 = st.clone();
            st2["localSearch"] = json!(ls_secs);
            st2["price"] = json!(price_secs);
            let mut rec = psb_record(tab, &ls.route, &rt, dead, lam);
            rec["arm"] = json!(ls_name);
            rec["n"] = json!(n_max);
            rec["p"] = json!(p);
            rec["lsMoves"] = json!(ls.moves);
            rec["lsEvals"] = json!(ls.evals);
            if ps.pick != "q" || chains.len() > 1 {
                rec["pick"] = pick_json;
            }
            rec["anneal"] = anneal_json;
            rec["stages"] = st2.clone();
            arms.push(rec);
            seeds.push(PsbSeed { name: ls_name, route: rt, stages: st2, extra: json!({"deadDropped": dead}) });
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_room(r: &RoomIn, shape: &RawShape, lam: f64, max_lanes: i32, salt: u64, moves: usize, cfg: &Cfg) -> Result<serde_json::Value, String> {
    let t_room = Instant::now();
    let vein = r.chain_range == 1;
    let (m, click_s) = shape_for(shape, vein)?;
    let grid = decode_grid(&r.grid)?;
    let all: Vec<P> = r.chests.iter().map(|c| P::new(c[0], c[1], c[2])).collect();
    let cr = if r.chain_range > 0 { r.chain_range } else { 6 };
    let cl = if r.chain_limit > 0 { r.chain_limit } else { 32 };
    let tp = Instant::now();
    let (chests, prune_json) = if cfg.prune {
        let pr = prune::prune(&all, cr, lam, click_s, if vein { Some(sparse_tap(shape)) } else { None });
        let kept: Vec<P> = pr.kept.iter().map(|&i| all[i]).collect();
        (kept, json!({"threshold": pr.threshold, "tHit": pr.t_hit, "clump": pr.clump, "groupsDropped": pr.groups_dropped,
            "chestsDropped": pr.chests_dropped, "secs": tp.elapsed().as_secs_f64()}))
    } else {
        (all.clone(), json!(null))
    };
    let prune_secs = tp.elapsed().as_secs_f64();
    if chests.is_empty() {
        eprintln!("[pointbench] ERROR room {}: every chest is in a group under the prune threshold; nothing to route (the mod shows no route)", r.key);
        return Ok(json!({"key": r.key, "chests": all.len(), "kept": 0, "prune": prune_json, "empty": true}));
    }
    let entrance = snap_inside(&grid, P::new(r.entrance[0], r.entrance[1], r.entrance[2]));
    let exit = snap_inside(&grid, P::new(r.exit[0], r.exit[1], r.exit[2]));
    let p = Params { point_mode: true, trigger_s: click_s, turnaround_penalty_s: 0.0, bail_floor: 0.0, bail_aggression: 0.0, max_lanes, ..Default::default() };
    let mut chk = if cfg.check {
        let (m2, _) = shape_for(shape, vein)?;
        Some(Planner::new_solo(decode_grid(&r.grid)?, chests.clone(), Vec::new(), cr, cl, p.clone(), m2))
    } else {
        None
    };
    let mut pl = Planner::new_solo(grid, chests.clone(), Vec::new(), cr, cl, p, m);
    pl.set_record_prefix(true);
    pl.set_threads(env_num::<usize>("PB_PLAN_THREADS", "1")?);
    pl.room.p.bail_aggression = 0.12;
    pl.room.p.bail_floor = 0.6 * lam;
    let t = Instant::now();
    let shipped = pl.plan_all(entrance, exit);
    let shipped_secs = t.elapsed().as_secs_f64();
    pl.room.p.bail_aggression = 0.0;
    pl.room.p.bail_floor = 0.0;
    let stop_part: Option<(Plan, f64, Route, usize)> = if cfg.skip_stop {
        None
    } else {
        let t = Instant::now();
        let stop = pl.plan_all(entrance, exit);
        let stop_secs = t.elapsed().as_secs_f64();
        let (stop_route, stop_pd) = price_plan(&mut pl, entrance, exit, &stop, cfg.cap, &format!("room {} stop plan", r.key))?;
        Some((stop, stop_secs, stop_route, stop_pd))
    };
    let (ship_route, ship_pd) = price_plan(&mut pl, entrance, exit, &shipped, cfg.cap, &format!("room {} shipped plan", r.key))?;

    let t = Instant::now();
    let cands = pl.route_cands(match &stop_part {
        Some((_, _, stop_route, _)) => &stop_route.snaps[0],
        None => &ship_route.snaps[0],
    }, &[]);
    let cand_cells: Vec<P> = cands.iter().map(|(_, s)| match s {
        Step::Point { cell } => *cell,
        Step::Lane { .. } => unreachable!("point mode candidates are cells"),
    }).collect();
    let solos = pl.route_solo(&cand_cells);
    let solo_secs = t.elapsed().as_secs_f64();
    let greedy_plan = match (&stop_part, cfg.greedy_shipped) {
        (Some((_, _, stop_route, _)), false) => stop_route,
        (None, false) => return Err("PB_GREEDY=stop with PB_SKIP_STOP=1: no stop plan".to_string()),
        (_, true) => &ship_route,
    };
    let greedy_cells: Vec<P> = greedy_plan.steps.iter().map(|s| match s {
        Step::Point { cell } => *cell,
        Step::Lane { .. } => unreachable!("point mode steps are cells"),
    }).collect();
    let key3 = |c: &P| (c.x, c.y, c.z);
    let mut bucket: HashMap<(i32, i32, i32), usize> = HashMap::new();
    for (i, c) in cand_cells.iter().enumerate() {
        let b = (c.x.div_euclid(cfg.grid), c.y, c.z.div_euclid(cfg.grid));
        let e = bucket.entry(b).or_insert(i);
        let cur = *e;
        if solos[i].yield_ > solos[cur].yield_ || (solos[i].yield_ == solos[cur].yield_ && key3(c) < key3(&cand_cells[cur])) {
            *e = i;
        }
    }
    let mut table_idx: Vec<usize> = bucket.into_values().collect();
    let index_of: HashMap<(i32, i32, i32), usize> = cand_cells.iter().enumerate().map(|(i, c)| (key3(c), i)).collect();
    let mut extra_cells: Vec<P> = Vec::new();
    for c in &greedy_cells {
        match index_of.get(&key3(c)) {
            Some(&i) => table_idx.push(i),
            None => extra_cells.push(*c),
        }
    }
    table_idx.sort_unstable();
    table_idx.dedup();
    let mut cells: Vec<P> = table_idx.iter().map(|&i| cand_cells[i]).collect();
    let mut solo_rows: Vec<(f64, f64, Vec<u32>)> = table_idx.iter().map(|&i| (solos[i].yield_ as f64, solos[i].clicks as f64 * click_s, solos[i].cleared.clone())).collect();
    if !extra_cells.is_empty() {
        eprintln!("[pointbench] ERROR room {}: {} stand cells of the greedy plan are not among the entrance candidates; added to the table with their solo sweeps", r.key, extra_cells.len());
        extra_cells.sort_by_key(key3);
        extra_cells.dedup();
        for (c, s) in extra_cells.iter().zip(pl.route_solo(&extra_cells)) {
            cells.push(*c);
            solo_rows.push((s.yield_ as f64, s.clicks as f64 * click_s, s.cleared));
        }
    }
    let hop = if shipped.lanes.is_empty() {
        eprintln!("[pointbench] ERROR room {}: the shipped plan has no lanes; hop falls back to 1.0 s", r.key);
        1.0
    } else {
        shipped.lanes.iter().map(|l| l.t_trans).sum::<f64>() / shipped.lanes.len() as f64
    };
    let model = sq::Model {
        key: r.key.clone(),
        chests: chests.len(),
        lambda: lam,
        hop,
        y: solo_rows.iter().map(|s| s.0).collect(),
        t: solo_rows.iter().map(|s| s.1).collect(),
        cleared: solo_rows.iter().map(|s| s.2.clone()).collect(),
    };
    let keep: Vec<usize> = (0..model.y.len()).filter(|&i| model.y[i] - lam * (model.t[i] + cfg.tau * hop) > 0.0).collect();
    let q = sq::build(&model, cfg.tau);
    if q.n != keep.len() {
        return Err(format!("room {}: the table has {} spins but the worth filter keeps {}", r.key, q.n, keep.len()));
    }
    let table_secs = t.elapsed().as_secs_f64();
    let cell_row: HashMap<(i32, i32, i32), usize> = cells.iter().enumerate().map(|(i, c)| (key3(c), i)).collect();
    let mut row_spin = vec![usize::MAX; cells.len()];
    for (k, &i) in keep.iter().enumerate() {
        row_spin[i] = k;
    }
    let mut gmask = vec![false; q.n];
    let mut greedy_in = 0usize;
    for c in &greedy_cells {
        if let Some(&i) = cell_row.get(&key3(c)) {
            if row_spin[i] != usize::MAX {
                gmask[row_spin[i]] = true;
                greedy_in += 1;
            }
        }
    }
    let pairs = q.nb.len() / 2;
    let mut arms: Vec<(&str, Vec<bool>, f64, f64)> = Vec::new();
    if q.n == 0 {
        eprintln!("[pointbench] ERROR room {}: no table cell has positive worth; solver arms left out", r.key);
    } else {
        if cfg.arm_on("sb") {
            let t = Instant::now();
            let mut rng = sq::Rng::new(&r.key, salt ^ 0x5b01);
            if let Some((x, v)) = sb_solve(&q, &q, cfg.sb_steps, cfg.reps, &mut rng, &format!("room {} sb", r.key)) {
                arms.push(("sb", x, v, t.elapsed().as_secs_f64()));
            }
        }
        if cfg.arm_on("sb_prior") {
            let t = Instant::now();
            let mean_w = q.w.iter().sum::<f64>() / q.n as f64;
            let mut w2 = q.w.clone();
            for k in 0..q.n {
                if gmask[k] {
                    w2[k] += cfg.prior * mean_w;
                }
            }
            let q2 = sq::Q { n: q.n, w: w2, off: q.off.clone(), nb: q.nb.clone(), ov: q.ov.clone() };
            let mut rng = sq::Rng::new(&r.key, salt ^ 0x5b02);
            if let Some((x, v)) = sb_solve(&q2, &q, cfg.sb_steps, cfg.reps, &mut rng, &format!("room {} sb_prior", r.key)) {
                arms.push(("sb_prior", x, v, t.elapsed().as_secs_f64()));
            }
        }
        if cfg.arm_on("tsa") {
            let t = Instant::now();
            let mut rng = sq::Rng::new(&r.key, salt ^ 0x5b03);
            let (x, _) = sq::anneal(&q, cfg.sa_sweeps, 0.3, Some(&gmask), &mut rng);
            let v = q.value(&x);
            arms.push(("tsa", x, v, t.elapsed().as_secs_f64()));
        }
        if cfg.arm_on("pick") {
            let t = Instant::now();
            let mut x = sq::greedy(&q);
            sq::polish(&q, &mut x);
            let v = q.value(&x);
            arms.push(("pick", x, v, t.elapsed().as_secs_f64()));
        }
    }

    struct SeedIn {
        name: String,
        route: Route,
        stages: serde_json::Value,
        extra: serde_json::Value,
    }
    let (stop_json, stop_secs) = match &stop_part {
        Some((stop, stop_secs, _, _)) => (json!({"lanes": stop.lanes.len(), "secs": stop_secs, "best": stop_of(&stop.prefix, lam)}), *stop_secs),
        None => (json!(null), 0.0),
    };
    let slot_base: usize = if stop_part.is_some() { 0 } else { 1 };
    let mut seeds: Vec<SeedIn> = Vec::new();
    if let Some((_, stop_secs, stop_route, stop_pd)) = stop_part {
        seeds.push(SeedIn { name: "stop".into(), route: stop_route, stages: json!({"prune": prune_secs, "plan": stop_secs}), extra: json!({"priceMismatch": stop_pd}) });
    }
    seeds.push(SeedIn { name: "shipped".into(), route: ship_route, stages: json!({"prune": prune_secs, "plan": shipped_secs}), extra: json!({"priceMismatch": ship_pd}) });
    let mut arm_json: Vec<serde_json::Value> = Vec::new();
    for (name, x, value, solve_secs) in &arms {
        let set_cells = cells_of(x, &keep, &cells);
        let t = Instant::now();
        let (route, evals, dead_app, pd) = set_route(&mut pl, entrance, exit, &set_cells, cfg.cap, &format!("room {} arm {}", r.key, name));
        let sr_secs = t.elapsed().as_secs_f64();
        arm_json.push(json!({"arm": name, "value": value, "selected": set_cells.len(), "solveSecs": solve_secs, "setRouteSecs": sr_secs,
            "setRouteEvals": evals, "setRouteLen": route.len(), "deadAppended": dead_app, "rescoreMismatch": pd, "own": stop_of(&route.prefix, lam)}));
        seeds.push(SeedIn {
            name: name.to_string(),
            route,
            stages: json!({"prune": prune_secs, "plan": shipped_secs, "table": table_secs, "solve": solve_secs, "setRoute": sr_secs}),
            extra: json!({"rescoreMismatch": pd, "deadAppended": dead_app}),
        });
    }
    let psb_json = if cfg.psb.on {
        let mut base = json!({"prune": prune_secs, "solo": solo_secs});
        if cfg.psb.greedy {
            base["plan"] = json!(if cfg.greedy_shipped { shipped_secs } else { stop_secs });
        }
        let (ps, pj) = run_psb(&mut pl, &r.key, &cand_cells, &solos, &greedy_cells, entrance, exit, lam, click_s, chests.len(), &base, salt, cfg);
        for s in ps {
            seeds.push(SeedIn { name: s.name, route: s.route, stages: s.stages, extra: s.extra });
        }
        Some(pj)
    } else {
        None
    };

    let mut seed_json: Vec<serde_json::Value> = Vec::new();
    for (si, sd) in seeds.iter().enumerate() {
        let own = stop_of(&sd.route.prefix, lam);
        let (start, trim_pd) = if cfg.trim {
            let (cut, pd) = ra::trim(&mut pl, entrance, &sd.route, lam, &format!("room {} seed {}", r.key, sd.name));
            (cut, pd)
        } else {
            (sd.route.clone(), 0)
        };
        let (s_start, _) = start.best(lam);
        let (s_own, _) = sd.route.best(lam);
        let trim_s_same = s_start.to_bits() == s_own.to_bits();
        if !trim_s_same {
            eprintln!("[pointbench] ERROR room {} seed {}: trimming changed S from {} to {}", r.key, sd.name, s_own, s_start);
        }
        let mut runs: Vec<serde_json::Value> = Vec::new();
        let anneal_on = cfg.anneal_seed(&sd.name);
        for (ti, &t0) in cfg.t0s.iter().enumerate() {
            if !anneal_on {
                break;
            }
            let slot = si + slot_base;
            let mut rng = ra::Rng::new(&r.key, salt ^ ((slot as u64) << 32) ^ ((ti as u64) << 16) ^ 0x9b17);
            let mut ctx = Ctx { pl: &mut pl, chk: chk.as_mut(), entrance, exit, lam };
            let o = ra::anneal(&mut ctx, &cfg.anneal, &r.key, &sd.name, &start, &[], t0, moves, &mut rng);
            if cfg.anneal.timebox && o.marks.last().map_or(false, |m| !m.reached) {
                eprintln!("[pointbench] ERROR room {} seed {} T0 {}: PB_TIMEBOX run hit the move ceiling {} at {:.3} s, before the last mark ({} s); the marks not reached hold the final values",
                    r.key, sd.name, t0, moves, o.secs, cfg.anneal.marks.last().copied().unwrap_or(f64::NAN));
            }
            let d = diag(&mut pl, entrance, exit, &o.best_route, start.cap);
            let marks: Vec<serde_json::Value> = o.marks.iter().map(|mk| json!([mk.at, mk.secs, mk.moves, mk.evals, mk.s, mk.y, mk.t, mk.reached])).collect();
            let ckpts: Vec<serde_json::Value> = o.ckpts.iter().map(|c| json!([c.0, c.1, c.2, c.3])).collect();
            let mut run = json!({"t0": t0, "best": {"s": o.best_s, "y": o.best_y, "t": o.best_t, "k": o.best_k, "lanes": o.best_len,
                    "route": o.best_route.iter().map(step_json).collect::<Vec<_>>()},
                "moves": moves, "accepted": o.cnt.accepted.iter().sum::<u64>(), "tried": per_json(&o.cnt.tried), "acc": per_json(&o.cnt.accepted),
                "void": per_json(&o.cnt.void), "evals": o.cnt.evals, "probes": o.cnt.probes, "scans": o.cnt.scans, "deadDropped": o.cnt.dead,
                "checks": o.cnt.checks, "mismatch": o.cnt.mismatch, "secs": o.secs, "marks": marks, "checkpoints": ckpts, "diagBest": d});
            if cfg.anneal.timebox {
                run["timebox"] = json!(true);
                run["movesDone"] = json!(o.moves_done);
            }
            runs.push(run);
        }
        let mut sj = json!({"seed": sd.name, "own": own, "len": sd.route.len(), "trimmedLen": start.len(), "trimMismatch": trim_pd,
            "trimSSame": trim_s_same, "stages": sd.stages, "check": sd.extra, "runs": runs});
        if !anneal_on {
            sj["annealed"] = json!(false);
        }
        seed_json.push(sj);
    }
    let shipped_y = shipped.yield_total;
    let shipped_t = shipped.t_total;
    let mut out = json!({"key": r.key, "chests": all.len(), "kept": chests.len(), "vein": vein, "clickS": click_s, "prune": prune_json,
        "shipped": {"y": shipped_y, "t": shipped_t, "s": shipped_y as f64 - lam * shipped_t, "lanes": shipped.lanes.len(), "secs": shipped_secs,
            "yieldTrans": shipped.lanes.iter().map(|l| l.yield_trans as i64).sum::<i64>(), "yieldStops": shipped.lanes.iter().map(|l| (l.yield_ - l.yield_trans) as i64).sum::<i64>(),
            "stop": stop_of(&shipped.prefix, lam)},
        "stop": stop_json,
        "table": {"candidates": cand_cells.len(), "thinned": cells.len(), "greedyCells": greedy_cells.len(), "greedyInTable": greedy_in,
            "spins": q.n, "pairs": pairs, "hop": hop, "tau": cfg.tau, "grid": cfg.grid, "soloSecs": solo_secs, "buildSecs": table_secs},
        "arms": arm_json, "seeds": seed_json, "secs": t_room.elapsed().as_secs_f64()});
    if let Some(pj) = psb_json {
        out["psb"] = pj;
    }
    Ok(out)
}

fn selftest(a: &[String]) {
    let shape: RawShape = serde_json::from_str(&std::fs::read_to_string(&a[1]).expect("shape file")).expect("shape json");
    let lam: f64 = a[3].parse().expect("lambda");
    let text = std::fs::read_to_string(&a[0]).expect("rooms file");
    let lines: Vec<&str> = text.lines().filter(|l| !l.trim().is_empty()).collect();
    let mut bad = 0usize;
    for idx in a[2].split(',').map(|s| s.parse::<usize>().expect("index")) {
        let r: RoomIn = serde_json::from_str(lines[idx]).expect("room json");
        let vein = r.chain_range == 1;
        let (_, click_s) = shape_for(&shape, vein).expect("shape");
        let pts: Vec<P> = r.chests.iter().map(|c| P::new(c[0], c[1], c[2])).collect();
        let cr = if r.chain_range > 0 { r.chain_range } else { 6 };
        let pr = prune::prune(&pts, cr, lam, click_s, if vein { Some(sparse_tap(&shape)) } else { None });
        let roots: Vec<usize> = (0..pts.len()).filter(|&i| pr.comp[i] as usize == i).collect();
        let total: u32 = roots.iter().map(|&i| pr.size[i]).sum();
        let mut hist: std::collections::BTreeMap<u32, usize> = std::collections::BTreeMap::new();
        for &i in &roots {
            *hist.entry(pr.size[i]).or_insert(0) += 1;
        }
        let kept: std::collections::HashSet<usize> = pr.kept.iter().cloned().collect();
        let mut wrong = 0usize;
        for i in 0..pts.len() {
            let sz = pr.size[pr.comp[i] as usize] as f64;
            let should_keep = !(pr.threshold >= 2.0) || sz >= pr.threshold;
            if kept.contains(&i) != should_keep {
                wrong += 1;
            }
        }
        if total as usize != pts.len() || wrong > 0 {
            bad += 1;
        }
        println!("room {} {} range {} vein {}: {} chests, {} groups, sizes sum {}, clump {:.1}, click {:.4} s, threshold {:.3}, dropped {} groups / {} chests, kept {}, misclassified {}",
            idx, r.key, cr, vein, pts.len(), roots.len(), total, pr.clump, pr.t_hit, pr.threshold, pr.groups_dropped, pr.chests_dropped, pr.kept.len(), wrong);
        println!("  size histogram (size: groups): {:?}", hist);
    }
    let (_, chain_click) = shape_for(&shape, false).expect("shape");
    let mut pts: Vec<P> = (0..3).map(|i| P::new(10 + i, 20, 10)).collect();
    pts.extend((0..10).map(|i| P::new(100, 20, 10 + i)));
    let pr = prune::prune(&pts, 6, lam, chain_click, None);
    let ok1 = pr.kept == (3..13).collect::<Vec<usize>>() && pr.groups_dropped == 1 && pr.chests_dropped == 3;
    println!("hand case 1 (chain range 6, clusters of 3 and 10 far apart): threshold {:.3}, kept {:?}, dropped {} groups / {} chests: {}",
        pr.threshold, pr.kept, pr.groups_dropped, pr.chests_dropped, if ok1 { "as expected" } else { "WRONG" });
    let mut pts: Vec<P> = (0..3).map(|i| P::new(10 + i, 20, 10)).collect();
    pts.extend((0..4).map(|i| P::new(18 + i, 20, 10)));
    let pr6 = prune::prune(&pts, 6, lam, chain_click, None);
    let pr1 = prune::prune(&pts, 1, lam, chain_click, None);
    let ok2 = pr6.kept.len() == 7 && pr6.chests_dropped == 0 && pr1.kept.is_empty() && pr1.groups_dropped == 2 && pr1.chests_dropped == 7;
    println!("hand case 2 (3 + 4 chests 6 blocks apart): range 6 keeps {} (one group of 7), range 1 keeps {} and drops {} groups / {} chests: {}",
        pr6.kept.len(), pr1.kept.len(), pr1.groups_dropped, pr1.chests_dropped, if ok2 { "as expected" } else { "WRONG" });
    let pr_low = prune::prune(&pts, 1, 10.0, chain_click, None);
    let ok3 = pr_low.kept.len() == 7;
    println!("hand case 3 (lambda 10: threshold {:.3} under 2): kept {} of 7: {}", pr_low.threshold, pr_low.kept.len(), if ok3 { "as expected" } else { "WRONG" });
    println!("rooms with a failed check: {}", bad);
}

struct RoomSetup {
    key: String,
    pl: Planner,
    entrance: P,
    exit: P,
    click_s: f64,
    n_chests: usize,
    ship_route: Route,
    greedy_cells: Vec<P>,
    cand_cells: Vec<P>,
    solos: Vec<Solo>,
}

fn room_setup(r: &RoomIn, shape: &RawShape, lam: f64, cap: bool) -> Result<RoomSetup, String> {
    let vein = r.chain_range == 1;
    let (m, click_s) = shape_for(shape, vein)?;
    let grid = decode_grid(&r.grid)?;
    let all: Vec<P> = r.chests.iter().map(|c| P::new(c[0], c[1], c[2])).collect();
    let cr = if r.chain_range > 0 { r.chain_range } else { 6 };
    let cl = if r.chain_limit > 0 { r.chain_limit } else { 32 };
    let pr = prune::prune(&all, cr, lam, click_s, if vein { Some(sparse_tap(shape)) } else { None });
    let chests: Vec<P> = pr.kept.iter().map(|&i| all[i]).collect();
    if chests.is_empty() {
        return Err(format!("room {}: the prune keeps no chest", r.key));
    }
    let entrance = snap_inside(&grid, P::new(r.entrance[0], r.entrance[1], r.entrance[2]));
    let exit = snap_inside(&grid, P::new(r.exit[0], r.exit[1], r.exit[2]));
    let p = Params { point_mode: true, trigger_s: click_s, turnaround_penalty_s: 0.0, bail_floor: 0.0, bail_aggression: 0.0, max_lanes: 1000, ..Default::default() };
    let n_chests = chests.len();
    let mut pl = Planner::new_solo(grid, chests, Vec::new(), cr, cl, p, m);
    pl.set_record_prefix(true);
    pl.room.p.bail_aggression = 0.12;
    pl.room.p.bail_floor = 0.6 * lam;
    let shipped = pl.plan_all(entrance, exit);
    pl.room.p.bail_aggression = 0.0;
    pl.room.p.bail_floor = 0.0;
    let (ship_route, _) = price_plan(&mut pl, entrance, exit, &shipped, cap, &format!("room {} shipped plan", r.key))?;
    let greedy_cells: Vec<P> = ship_route.steps.iter().map(|s| match s {
        Step::Point { cell } => *cell,
        Step::Lane { .. } => unreachable!("point mode steps are cells"),
    }).collect();
    let cands = pl.route_cands(&ship_route.snaps[0], &[]);
    let cand_cells: Vec<P> = cands.iter().map(|(_, s)| match s {
        Step::Point { cell } => *cell,
        Step::Lane { .. } => unreachable!("point mode candidates are cells"),
    }).collect();
    let solos = pl.route_solo(&cand_cells);
    Ok(RoomSetup { key: r.key.clone(), pl, entrance, exit, click_s, n_chests, ship_route, greedy_cells, cand_cells, solos })
}

fn load_room(rooms: &str, idx: usize) -> RoomIn {
    let text = std::fs::read_to_string(rooms).expect("rooms file");
    let lines: Vec<&str> = text.lines().filter(|l| !l.trim().is_empty()).collect();
    serde_json::from_str(lines[idx]).expect("room json")
}

fn psbtest(a: &[String]) {
    let shape: RawShape = serde_json::from_str(&std::fs::read_to_string(&a[1]).expect("shape file")).expect("shape json");
    let idx: usize = a[2].parse().expect("index");
    let lam: f64 = a[3].parse().expect("lambda");
    let cap = env_flag("RS_CAP", false).expect("RS_CAP");
    let opts = travel_opts().expect("travel options");
    let ls_rooms: Vec<usize> = a.get(4).map(|s| s.as_str()).unwrap_or("15,150").split(',').filter(|s| !s.is_empty()).map(|s| s.parse().expect("ls room index")).collect();
    let mut fails = 0usize;
    let mut rng = sq::Rng::new("psbtest", 11);

    let mut worst = 0f64;
    let mut dec_bad = 0usize;
    let mut routes = 0usize;
    for _ in 0..40 {
        let n = 2 + rng.below(9);
        let p = 1 + rng.below(8);
        let a_scale = [0.5, 1.0, 2.0][rng.below(3)];
        let lam_r = 10.0 + 30.0 * rng.unit();
        let inst = posspin::random_inst(&mut rng, n, lam_r, 0.2, 6.0);
        let b = inst.build(p, a_scale, 2.0);
        let (w, d, k) = posspin::check_identity(&inst, &b, &mut rng, 200);
        worst = worst.max(w);
        dec_bad += d;
        routes += k;
    }
    let ok = worst < 1e-6 && dec_bad == 0;
    fails += !ok as usize;
    println!("(a) random instances: 40 instances (N 2-10, P 1-8, A 0.5-2 x max w), {} routes: max |Q - (V + P*A)| = {:.3e}, decode(encode) mismatches {}: {}",
        routes, worst, dec_bad, if ok { "ok" } else { "FAIL" });

    let r = load_room(&a[0], idx);
    let mut rs = match room_setup(&r, &shape, lam, cap) {
        Ok(v) => v,
        Err(e) => {
            println!("room {} setup failed: {}", idx, e);
            std::process::exit(1);
        }
    };
    let t = Instant::now();
    let tab = psb_table(&mut rs.pl, &rs.cand_cells, &rs.solos, &rs.greedy_cells, rs.entrance, rs.exit, lam, rs.click_s, 48, true, cap, rs.n_chests,
        &opts, None, &format!("psbtest room {}", rs.key)).expect("a table");
    println!("    room {} ({}): table {} cells in {:.2} s, {}", idx, rs.key, tab.inst.n, t.elapsed().as_secs_f64(), tab.json["travel"]);
    for (p, a_scale) in [(1usize, 1.0f64), (8, 1.0), (12, 2.0), (16, 0.5)] {
        let b = tab.inst.build(p, a_scale, 2.0);
        let (w, d, k) = posspin::check_identity(&tab.inst, &b, &mut rng, 2000);
        let ok = w < 1e-6 && d == 0;
        fails += !ok as usize;
        println!("(a) real table P {} A {} x max w: {} spins, {} pairs, {} routes: max |Q - (V + P*A)| = {:.3e} (P*A = {:.1}), decode(encode) mismatches {}: {}",
            p, a_scale, b.q.n, b.pairs, k, w, b.p as f64 * b.a, d, if ok { "ok" } else { "FAIL" });
    }

    let mut held = 0usize;
    let trials = 30;
    for _ in 0..trials {
        let inst = posspin::random_inst(&mut rng, 4, 10.0, 0.2, 2.0);
        let b = inst.build(3, 2.0, 2.0);
        let (qmax, all_valid, best_invalid, route_best, states) = posspin::exhaustive(&inst, &b);
        let lam_tau_max = inst.lam * inst.tau.iter().chain(inst.tau_in.iter()).chain(inst.tau_out.iter()).cloned().fold(inst.tau_ee, f64::max);
        let ok = all_valid && (qmax - route_best).abs() < 1e-6 && states == 32768;
        if ok {
            held += 1;
        } else {
            println!("    exhaustive FAIL: Q max {:.4}, every maximiser valid {}, best invalid {:.4}, best route + P*A {:.4}, A {:.2}, lambda*max tau {:.2}",
                qmax, all_valid, best_invalid, route_best, b.a, lam_tau_max);
        }
    }
    fails += (held != trials) as usize;
    println!("(b) exhaustive N 4, P 3, A 2 x max w, lambda 10, tau 0.2-2 s (lambda*tau below A): {}/{} instances have their Q maximum valid and equal to the best route + P*A (32768 states each): {}",
        held, trials, if held == trials { "ok" } else { "FAIL" });
    let mut held_hi = 0usize;
    for _ in 0..trials {
        let inst = posspin::random_inst(&mut rng, 4, 31.203, 1.0, 8.0);
        let b = inst.build(3, 2.0, 2.0);
        let (qmax, all_valid, _, route_best, _) = posspin::exhaustive(&inst, &b);
        if all_valid && (qmax - route_best).abs() < 1e-6 {
            held_hi += 1;
        }
    }
    println!("    for contrast, lambda 31.203, tau 1-8 s (lambda*tau mostly above A): {}/{} instances hold (no pass criterion)", held_hi, trials);
    let mut order: Vec<usize> = (0..tab.inst.n).collect();
    order.sort_by(|&x, &y| tab.inst.w[y].partial_cmp(&tab.inst.w[x]).expect("finite worth").then(x.cmp(&y)));
    let pick: Vec<usize> = order[..4.min(order.len())].to_vec();
    if pick.len() == 4 {
        let sub = |v: &[f64]| -> Vec<f64> { pick.iter().map(|&i| v[i]).collect() };
        let n0 = tab.inst.n;
        let tau4: Vec<f64> = (0..16).map(|k| tab.inst.tau[pick[k / 4] * n0 + pick[k % 4]]).collect();
        let o4: Vec<f64> = (0..16).map(|k| tab.inst.o[pick[k / 4] * n0 + pick[k % 4]]).collect();
        let inst4 = posspin::Inst { n: 4, lam, y: sub(&tab.inst.y), clk: sub(&tab.inst.clk), w: sub(&tab.inst.w), o: o4, tau: tau4,
            tau_in: sub(&tab.inst.tau_in), tau_out: sub(&tab.inst.tau_out), tau_ee: tab.inst.tau_ee };
        let b = inst4.build(3, 2.0, 2.0);
        let (qmax, all_valid, best_invalid, route_best, _) = posspin::exhaustive(&inst4, &b);
        let lam_tau_max = lam * inst4.tau.iter().chain(inst4.tau_in.iter()).chain(inst4.tau_out.iter()).cloned().fold(inst4.tau_ee, f64::max);
        println!("    real room, its 4 highest-worth cells, P 3, A 2 x max w = {:.2}, lambda*max tau {:.2}: Q max {:.4}, maximisers valid {}, best invalid {:.4}, best route + P*A {:.4} (no pass criterion)",
            b.a, lam_tau_max, qmax, all_valid, best_invalid, route_best);
    }

    let mut ls_bad = 0usize;
    let mut ls_runs = 0usize;
    let mut ls_global = 0usize;
    let mut ls_small = 0usize;
    for _ in 0..60 {
        let n = 2 + rng.below(9);
        let p = 1 + rng.below(6);
        let lam_r = 10.0 + 30.0 * rng.unit();
        let inst = posspin::random_inst(&mut rng, n, lam_r, 0.2, 6.0);
        let best = if n <= 6 && p <= 4 { Some(posspin::all_routes(n, p).iter().map(|r| inst.model_value(r).0).fold(f64::MIN, f64::max)) } else { None };
        for k in 0..4 {
            let start = if k == 0 { Vec::new() } else { posspin::random_route(&mut rng, n, p) };
            let v0 = inst.model_value(&start).0;
            let ls = inst.local_search(&start, p);
            let mut distinct = ls.route.clone();
            distinct.sort_unstable();
            distinct.dedup();
            let ok = ls.v >= v0 - 1e-12 && (ls.v - inst.model_value(&ls.route).0).abs() <= 1e-9 && ls.route.len() <= p && distinct.len() == ls.route.len();
            ls_bad += !ok as usize;
            ls_runs += 1;
            if let Some(bv) = best {
                ls_small += 1;
                if (ls.v - bv).abs() < 1e-9 {
                    ls_global += 1;
                }
            }
        }
    }
    for p in [8usize, 12] {
        for k in 0..20 {
            let start = if k == 0 { Vec::new() } else { posspin::random_route(&mut rng, tab.inst.n, p) };
            let v0 = tab.inst.model_value(&start).0;
            let ls = tab.inst.local_search(&start, p);
            let ok = ls.v >= v0 - 1e-12 && (ls.v - tab.inst.model_value(&ls.route).0).abs() <= 1e-9 && ls.route.len() <= p;
            ls_bad += !ok as usize;
            ls_runs += 1;
        }
    }
    fails += (ls_bad > 0) as usize;
    println!("(c) local search: {} runs (random instances and the real table, from empty and random routes): {} ended below the start or misreported V: {}; on the {} small runs it reached the enumerated optimum {} times (no pass criterion)",
        ls_runs, ls_bad, if ls_bad == 0 { "ok" } else { "FAIL" }, ls_small, ls_global);

    let mut sa_real = SaCheck::default();
    let mut threads_runs = 0usize;
    let mut threads_bad = 0usize;
    let mut cmp = LsCmp::default();
    for i in 0..300 {
        let n = 5 + rng.below(56);
        let p = 3 + rng.below(22);
        let lam_r = [0.5, 2.0, 5.0, 10.0, 25.0][rng.below(5)] * (0.5 + rng.unit());
        let inst = if i % 3 == 2 { int_inst(&mut rng, n) } else { posspin::random_inst(&mut rng, n, lam_r, 0.2, 6.0) };
        for k in 0..2 {
            let start = if k == 0 { Vec::new() } else { posspin::random_route(&mut rng, n, p) };
            cmp.run(&inst, &start, p, &format!("random instance {} (N {}, P {})", i, n, p));
        }
    }
    let ok = cmp.bad == 0;
    fails += !ok as usize;
    println!("(d) fast local search, 300 random instances (N 5-60, P 3-24, lambda 0.25-37.5; every third integer-valued), {} runs from empty and random routes: {} differ in route or V (max |dV| {:.3e}), {} bit-identical V; mean final length {:.1} (mean P {:.1}), {} moves; slow {:.2} s, fast {:.3} s; {} candidates valued exactly, at most {} in one step: {}",
        cmp.runs, cmp.bad, cmp.max_dv, cmp.same_bits, cmp.len_sum as f64 / cmp.runs as f64, cmp.p_sum as f64 / cmp.runs as f64, cmp.moves, cmp.slow_secs, cmp.fast_secs, cmp.exact, cmp.near_max, if ok { "ok" } else { "FAIL" });
    for &ri in &ls_rooms {
        let text = std::fs::read_to_string(&a[0]).expect("rooms file");
        if text.lines().filter(|l| !l.trim().is_empty()).count() <= ri {
            println!("(d) room {} is not in the rooms file; skipped", ri);
            continue;
        }
        let r = load_room(&a[0], ri);
        let mut rs = match room_setup(&r, &shape, lam, cap) {
            Ok(v) => v,
            Err(e) => {
                println!("(d) room {} setup failed: {}", ri, e);
                fails += 1;
                continue;
            }
        };
        let tab = match psb_table(&mut rs.pl, &rs.cand_cells, &rs.solos, &rs.greedy_cells, rs.entrance, rs.exit, lam, rs.click_s, 96, true, cap, rs.n_chests,
            &opts, None, &format!("psbtest room {}", rs.key)) {
            Some(t) => t,
            None => {
                println!("(d) room {}: no table", ri);
                fails += 1;
                continue;
            }
        };
        let mut c2 = LsCmp::default();
        for p in [12usize, 24] {
            for k in 0..8 {
                let start = if k == 0 { Vec::new() } else { posspin::random_route(&mut rng, tab.inst.n, p) };
                c2.run(&tab.inst, &start, p, &format!("room {} P {} start {}", ri, p, k));
            }
        }
        let ok = c2.bad == 0;
        fails += !ok as usize;
        println!("(d) room {} ({}) real table {} cells, P 12 and 24, {} runs from empty and random routes: {} differ (max |dV| {:.3e}), {} bit-identical V; mean final length {:.1}, {} moves; slow {:.2} s, fast {:.3} s; {} valued exactly, at most {} in one step: {}",
            ri, rs.key, tab.inst.n, c2.runs, c2.bad, c2.max_dv, c2.same_bits, c2.len_sum as f64 / c2.runs as f64, c2.moves, c2.slow_secs, c2.fast_secs, c2.exact, c2.near_max, if ok { "ok" } else { "FAIL" });
        let scale = temp_scale(&tab.inst);
        for p in [12usize, 24] {
            for k in 0..4 {
                let start = if k == 0 { Vec::new() } else { posspin::random_route(&mut rng, tab.inst.n, p) };
                sa_real.run(&tab.inst, &start, p, 20000, scale, 0.01 * scale, &mut rng, &format!("room {} P {} start {}", ri, p, k));
            }
        }
        for (what, inst, p) in [("real table", &tab.inst, 24usize), ("integer instance", &int_inst(&mut rng, 40), 12usize)] {
            let sc = temp_scale(inst);
            let one = inst.anneal_batch_stats(p, 5000, sc, 0.01 * sc, &rs.key, 99, 16, 1);
            let eight = inst.anneal_batch_stats(p, 5000, sc, 0.01 * sc, &rs.key, 99, 16, 8);
            let same = one.iter().zip(eight.iter()).all(|(x, y)| x.0.route == y.0.route && x.0.v.to_bits() == y.0.v.to_bits() && x.1.accepted == y.1.accepted);
            threads_runs += 1;
            threads_bad += !same as usize;
            println!("(sa-e) room {} {}, P {}, 16 chains of 5000 steps: 1 and 8 threads give identical chains: {} (best V {:.4})",
                ri, what, p, same, one.iter().map(|c| c.0.v).fold(f64::MIN, f64::max));
        }
    }
    let ok = sa_real.bad == 0 && sa_real.runs > 0;
    fails += !ok as usize;
    println!("(sa-a) anneal on the real tables, P 12 and 24, 20000 steps, from empty and random routes: {} runs, {} failed (V = model_value of the route to 1e-9, valid route, not below the start): {}",
        sa_real.runs, sa_real.bad, if ok { "ok" } else { "FAIL" });
    let ok = threads_bad == 0 && threads_runs > 0;
    fails += !ok as usize;
    println!("(sa-e) anneal_batch on 1 and 8 threads: {} comparisons, {} differ: {}", threads_runs, threads_bad, if ok { "ok" } else { "FAIL" });

    let mut sa_rand = SaCheck::default();
    for i in 0..300 {
        let n = 5 + rng.below(56);
        let p = 3 + rng.below(22);
        let lam_r = [0.5, 2.0, 5.0, 10.0, 25.0][rng.below(5)] * (0.5 + rng.unit());
        let inst = if i % 3 == 2 { int_inst(&mut rng, n) } else { posspin::random_inst(&mut rng, n, lam_r, 0.2, 6.0) };
        let scale = temp_scale(&inst);
        for k in 0..2 {
            let start = if k == 0 { Vec::new() } else { posspin::random_route(&mut rng, n, p) };
            sa_rand.run(&inst, &start, p, 3000, scale, 0.01 * scale, &mut rng, &format!("random instance {} (N {}, P {})", i, n, p));
        }
    }
    let ok = sa_rand.bad == 0;
    fails += !ok as usize;
    println!("(sa-a) anneal on 300 random instances (as in (d)), 3000 steps, t0 = mean worth, t1 = t0 / 100, {} runs from empty and random routes: {} failed; mean final length {:.1}, it beat the start on {} runs: {}",
        sa_rand.runs, sa_rand.bad, sa_rand.len_sum as f64 / sa_rand.runs as f64, sa_rand.improved, if ok { "ok" } else { "FAIL" });

    let mut checked = [0u64; 5];
    let mut max_err = 0f64;
    let mut runs = 0usize;
    let mut k = 0usize;
    while checked.iter().sum::<u64>() < 200_000 || checked.iter().any(|c| *c < 20_000) {
        let n = 3 + rng.below(18);
        let p = 2 + rng.below(9);
        let lam_r = [0.5, 2.0, 5.0, 10.0, 25.0][rng.below(5)] * (0.5 + rng.unit());
        let inst = if k % 3 == 2 { int_inst(&mut rng, n) } else { posspin::random_inst(&mut rng, n, lam_r, 0.2, 6.0) };
        let scale = temp_scale(&inst);
        let start = if k % 2 == 0 { Vec::new() } else { posspin::random_route(&mut rng, n, p) };
        let (_, st) = inst.anneal_stats(&start, p, 2000, scale, 0.01 * scale, &mut rng, true);
        for t in 0..5 {
            checked[t] += st.checked[t];
        }
        max_err = max_err.max(st.max_err);
        runs += 1;
        k += 1;
    }
    let ok = max_err <= 1e-9;
    fails += !ok as usize;
    println!("(sa-b) dV against model_value(new) - model_value(old) on {} small chains (N 3-20, P 2-10): {} proposals checked (insert {}, remove {}, move {}, swap {}, reverse {}), largest error {:.3e}: {}",
        runs, checked.iter().sum::<u64>(), checked[0], checked[1], checked[2], checked[3], checked[4], max_err, if ok { "ok" } else { "FAIL" });

    let mut worse = 0u64;
    let mut accepted = 0u64;
    let mut steps_all = 0u64;
    for i in 0..100 {
        let n = 3 + rng.below(30);
        let p = 2 + rng.below(12);
        let lam_r = [0.5, 2.0, 5.0, 10.0, 25.0][rng.below(5)] * (0.5 + rng.unit());
        let inst = if i % 3 == 2 { int_inst(&mut rng, n) } else { posspin::random_inst(&mut rng, n, lam_r, 0.2, 6.0) };
        let start = if i % 2 == 0 { Vec::new() } else { posspin::random_route(&mut rng, n, p) };
        let (_, st) = inst.anneal_stats(&start, p, 3000, 1e-12, 1e-12, &mut rng, true);
        worse += st.worse_accepted;
        accepted += st.accepted;
        steps_all += st.steps;
    }
    let ok = worse == 0;
    fails += !ok as usize;
    println!("(sa-c) zero-temperature limit (t0 = t1 = 1e-12), 100 chains of 3000 steps: {} moves accepted of {} steps, {} of them lowered the exact V by more than 1e-9: {}",
        accepted, steps_all, worse, if ok { "ok" } else { "FAIL" });

    let mut hit_sa = 0usize;
    let mut hit_ls = 0usize;
    for i in 0..80 {
        let n = 2 + rng.below(5);
        let p = 1 + rng.below(4);
        let lam_r = 10.0 + 30.0 * rng.unit();
        let inst = posspin::random_inst(&mut rng, n, lam_r, 0.2, 6.0);
        let opt = posspin::all_routes(n, p).iter().map(|r| inst.model_value(r).0).fold(f64::MIN, f64::max);
        let scale = temp_scale(&inst);
        let best = inst.anneal_batch(p, 2000, scale, 0.01 * scale, "psbtest-sa-d", i as u64, 8, 1).iter().map(|l| l.v).fold(f64::MIN, f64::max);
        hit_sa += ((best - opt).abs() < 1e-9) as usize;
        hit_ls += ((inst.local_search_fast(&[], p).v - opt).abs() < 1e-9) as usize;
    }
    println!("(sa-d) 80 small enumerable instances (N 2-6, P 1-4, as in (c)): the best of 8 chains (2000 steps, t0 = mean worth, t1 = t0 / 100) reaches the optimum on {}; the local search from the empty route on {} (no pass criterion)",
        hit_sa, hit_ls);

    let mut worst = 0f64;
    let mut dec_bad = 0usize;
    let mut routes = 0usize;
    let mut neg_entries = 0usize;
    for _ in 0..40 {
        let n = 2 + rng.below(9);
        let p = 1 + rng.below(8);
        let a_scale = [0.5, 1.0, 2.0][rng.below(3)];
        let lam_r = 10.0 + 30.0 * rng.unit();
        let inst = posspin::random_inst(&mut rng, n, lam_r, -3.0, 6.0);
        neg_entries += inst.tau.iter().chain(inst.tau_in.iter()).chain(inst.tau_out.iter()).filter(|t| **t < 0.0).count();
        let b = inst.build(p, a_scale, 2.0);
        let (w, d, k) = posspin::check_identity(&inst, &b, &mut rng, 200);
        worst = worst.max(w);
        dec_bad += d;
        routes += k;
    }
    let ok = worst < 1e-6 && dec_bad == 0;
    fails += !ok as usize;
    println!("(neg-a) travel seconds in [-3, 6) ({} negative entries): 40 instances, {} routes: max |Q - (V + P*A)| = {:.3e}, decode(encode) mismatches {}: {}",
        neg_entries, routes, worst, dec_bad, if ok { "ok" } else { "FAIL" });
    let mut cmp = LsCmp::default();
    let mut sa_neg = SaCheck::default();
    let mut checked = 0u64;
    let mut max_err = 0f64;
    for i in 0..150 {
        let n = 5 + rng.below(36);
        let p = 3 + rng.below(14);
        let lam_r = [0.5, 2.0, 5.0, 10.0, 25.0][rng.below(5)] * (0.5 + rng.unit());
        let inst = posspin::random_inst(&mut rng, n, lam_r, -3.0, 6.0);
        let scale = temp_scale(&inst);
        for k in 0..2 {
            let start = if k == 0 { Vec::new() } else { posspin::random_route(&mut rng, n, p) };
            cmp.run(&inst, &start, p, &format!("negative-travel instance {} (N {}, P {})", i, n, p));
            sa_neg.run(&inst, &start, p, 3000, scale, 0.01 * scale, &mut rng, &format!("negative-travel instance {} (N {}, P {})", i, n, p));
        }
        let (_, st) = inst.anneal_stats(&[], p, 1000, scale, 0.01 * scale, &mut rng, true);
        checked += st.checked.iter().sum::<u64>();
        max_err = max_err.max(st.max_err);
    }
    let ok = cmp.bad == 0 && sa_neg.bad == 0 && max_err <= 1e-9;
    fails += !ok as usize;
    println!("(neg-b) travel seconds in [-3, 6), 150 instances (N 5-40, P 3-16), 300 runs from empty and random routes: fast local search differs from slow on {} (max |dV| {:.3e}, mean final length {:.1}); anneal checks failed on {} (mean final length {:.1}); {} annealer proposals checked against model_value, largest error {:.3e}: {}",
        cmp.bad, cmp.max_dv, cmp.len_sum as f64 / cmp.runs.max(1) as f64, sa_neg.bad, sa_neg.len_sum as f64 / sa_neg.runs.max(1) as f64, checked, max_err, if ok { "ok" } else { "FAIL" });
    println!("failed checks: {}", fails);
}

fn temp_scale(inst: &posspin::Inst) -> f64 {
    let n = inst.n.max(1) as f64;
    let mean = inst.w.iter().sum::<f64>() / n;
    let mean_abs = inst.w.iter().map(|w| w.abs()).sum::<f64>() / n;
    if mean > 0.0 {
        mean
    } else if mean_abs > 0.0 {
        mean_abs
    } else {
        1.0
    }
}

#[derive(Default)]
struct SaCheck {
    runs: usize,
    bad: usize,
    improved: usize,
    len_sum: usize,
}

impl SaCheck {
    #[allow(clippy::too_many_arguments)]
    fn run(&mut self, inst: &posspin::Inst, start: &[usize], p: usize, steps: usize, t0: f64, t1: f64, rng: &mut sq::Rng, what: &str) {
        let v0 = inst.model_value(start).0;
        let ls = inst.anneal(start, p, steps, t0, t1, rng);
        let mut distinct = ls.route.clone();
        distinct.sort_unstable();
        distinct.dedup();
        let exact = inst.model_value(&ls.route).0;
        let ok = (ls.v - exact).abs() <= 1e-9 && distinct.len() == ls.route.len() && ls.route.len() <= p && ls.route.iter().all(|&c| c < inst.n) && ls.v >= v0;
        self.runs += 1;
        self.len_sum += ls.route.len();
        self.improved += (ls.v > v0) as usize;
        if !ok {
            self.bad += 1;
            println!("    anneal check failed on {}: route {:?}, V {} (model_value {}), start V {}", what, ls.route, ls.v, exact, v0);
        }
    }
}

#[derive(Default)]
struct LsCmp {
    runs: usize,
    bad: usize,
    max_dv: f64,
    same_bits: usize,
    slow_secs: f64,
    fast_secs: f64,
    exact: u64,
    near_max: usize,
    len_sum: usize,
    p_sum: usize,
    moves: usize,
}

impl LsCmp {
    fn run(&mut self, inst: &posspin::Inst, start: &[usize], p: usize, what: &str) {
        let t = Instant::now();
        let slow = inst.local_search(start, p);
        self.slow_secs += t.elapsed().as_secs_f64();
        let t = Instant::now();
        let (fast, st) = inst.local_search_fast_stats(start, p);
        self.fast_secs += t.elapsed().as_secs_f64();
        self.runs += 1;
        self.len_sum += slow.route.len();
        self.p_sum += p;
        self.moves += slow.moves;
        self.exact += st.exact;
        self.near_max = self.near_max.max(st.near_max);
        let dv = (slow.v - fast.v).abs();
        self.max_dv = self.max_dv.max(dv);
        if slow.v.to_bits() == fast.v.to_bits() {
            self.same_bits += 1;
        }
        if slow.route != fast.route || dv > 1e-9 || slow.moves != fast.moves || slow.evals != fast.evals {
            self.bad += 1;
            println!("    fast local search differs on {}: slow {:?} V {} ({} moves, {} evals), fast {:?} V {} ({} moves, {} evals)",
                what, slow.route, slow.v, slow.moves, slow.evals, fast.route, fast.v, fast.moves, fast.evals);
        }
    }
}

fn int_inst(rng: &mut sq::Rng, n: usize) -> posspin::Inst {
    let y: Vec<f64> = (0..n).map(|_| (1 + rng.below(6)) as f64).collect();
    let clk = vec![0.0; n];
    let n_chests = 12;
    let cleared: Vec<Vec<u32>> = (0..n).map(|_| (0..n_chests as u32).filter(|_| rng.unit() < 0.1).collect()).collect();
    let mut tr = |_: usize| (1 + rng.below(3)) as f64;
    let tau: Vec<f64> = (0..n * n).map(|k| if k / n == k % n { 0.0 } else { tr(k) }).collect();
    let tau_in: Vec<f64> = (0..n).map(&mut tr).collect();
    let tau_out: Vec<f64> = (0..n).map(&mut tr).collect();
    let tau_ee = tr(0);
    let lam = (1 + rng.below(3)) as f64;
    posspin::Inst::new(lam, y, clk, &cleared, n_chests, tau, tau_in, tau_out, tau_ee)
}

fn psbfid(a: &[String]) {
    let shape: RawShape = serde_json::from_str(&std::fs::read_to_string(&a[1]).expect("shape file")).expect("shape json");
    let lam: f64 = a[3].parse().expect("lambda");
    let cap = env_flag("RS_CAP", false).expect("RS_CAP");
    let opts = travel_opts().expect("travel options");
    let mut ratios: Vec<f64> = Vec::new();
    let mut ratios_clean: Vec<f64> = Vec::new();
    for idx in a[2].split(',').map(|s| s.parse::<usize>().expect("index")) {
        let r = load_room(&a[0], idx);
        let mut rs = match room_setup(&r, &shape, lam, cap) {
            Ok(v) => v,
            Err(e) => {
                println!("room {}: setup failed: {}", idx, e);
                continue;
            }
        };
        for n_max in [96usize, 128] {
            if let Some(tab) = psb_table(&mut rs.pl, &rs.cand_cells, &rs.solos, &rs.greedy_cells, rs.entrance, rs.exit, lam, rs.click_s, n_max, true, cap,
                rs.n_chests, &opts, None, &format!("psbfid room {} n{}", rs.key, n_max)) {
                println!("room {} table PSB_N {}: {} cells (g {}), travel table {:.3} s, {}", idx, n_max, tab.inst.n, tab.json["g"], tab.travel_secs, tab.json["travel"]);
            }
        }
        let steps = rs.ship_route.steps.clone();
        let (det, _) = rs.pl.route_detail(rs.entrance, rs.exit, &steps, cap);
        let mut prev = rs.entrance;
        println!("room {} ({}): {} steps", idx, rs.key, det.len());
        for (k, d) in det.iter().enumerate() {
            let cell = match d.step {
                Step::Point { cell } => cell,
                Step::Lane { .. } => unreachable!("point mode steps are cells"),
            };
            let tr = rs.pl.route_travel(prev, &[cell], cap)[0];
            match tr {
                Some(tr) => {
                    let ratio = if tr.secs > 1e-9 { d.t_trans / tr.secs } else { f64::NAN };
                    println!("  step {:2}: t_trans {:6.3} s, tau {:6.3} s, ratio {:5.3}, transit chests {:2}, walk {:5.1}, far {}, flight real {} tau {}",
                        k, d.t_trans, tr.secs, ratio, d.yield_trans, d.trans_len, d.far, d.flight, tr.flight);
                    if ratio.is_finite() {
                        ratios.push(ratio);
                        if d.yield_trans == 0 {
                            ratios_clean.push(ratio);
                        }
                    }
                }
                None => println!("  step {:2}: t_trans {:6.3} s, tau refused", k, d.t_trans),
            }
            prev = cell;
        }
    }
    let med = |v: &mut Vec<f64>| -> (f64, f64, f64, f64) {
        if v.is_empty() {
            return (f64::NAN, f64::NAN, f64::NAN, f64::NAN);
        }
        v.sort_by(|x, y| x.partial_cmp(y).expect("finite"));
        let q = |f: f64| v[((v.len() - 1) as f64 * f).round() as usize];
        (q(0.25), q(0.5), q(0.75), v.iter().sum::<f64>() / v.len() as f64)
    };
    let (q1, md, q3, mean) = med(&mut ratios);
    println!("t_trans / tau over {} steps: quartiles {:.3} / {:.3} / {:.3}, mean {:.3}", ratios.len(), q1, md, q3, mean);
    let (q1, md, q3, mean) = med(&mut ratios_clean);
    println!("steps with no transit chest ({}): quartiles {:.3} / {:.3} / {:.3}, mean {:.3}", ratios_clean.len(), q1, md, q3, mean);
}

fn room_setup_opt(r: &RoomIn, shape: &RawShape, lam: f64, cap: bool, plan: bool) -> Result<RoomSetup, String> {
    if plan {
        return room_setup(r, shape, lam, cap);
    }
    let vein = r.chain_range == 1;
    let (m, click_s) = shape_for(shape, vein)?;
    let grid = decode_grid(&r.grid)?;
    let all: Vec<P> = r.chests.iter().map(|c| P::new(c[0], c[1], c[2])).collect();
    let cr = if r.chain_range > 0 { r.chain_range } else { 6 };
    let cl = if r.chain_limit > 0 { r.chain_limit } else { 32 };
    let pr = prune::prune(&all, cr, lam, click_s, if vein { Some(sparse_tap(shape)) } else { None });
    let chests: Vec<P> = pr.kept.iter().map(|&i| all[i]).collect();
    if chests.is_empty() {
        return Err(format!("room {}: the prune keeps no chest", r.key));
    }
    let entrance = snap_inside(&grid, P::new(r.entrance[0], r.entrance[1], r.entrance[2]));
    let exit = snap_inside(&grid, P::new(r.exit[0], r.exit[1], r.exit[2]));
    let p = Params { point_mode: true, trigger_s: click_s, turnaround_penalty_s: 0.0, bail_floor: 0.0, bail_aggression: 0.0, max_lanes: 1000, ..Default::default() };
    let n_chests = chests.len();
    let mut pl = Planner::new_solo(grid, chests, Vec::new(), cr, cl, p, m);
    pl.set_record_prefix(true);
    let (ship_route, _) = pl.route_price(entrance, exit, &[], cap);
    let cands = pl.route_cands(&ship_route.snaps[0], &[]);
    let cand_cells: Vec<P> = cands.iter().map(|(_, s)| match s {
        Step::Point { cell } => *cell,
        Step::Lane { .. } => unreachable!("point mode candidates are cells"),
    }).collect();
    let solos = pl.route_solo(&cand_cells);
    Ok(RoomSetup { key: r.key.clone(), pl, entrance, exit, click_s, n_chests, ship_route, greedy_cells: Vec::new(), cand_cells, solos })
}

fn leg_status(t: &Option<Travel>) -> usize {
    match t {
        None => 0,
        Some(t) if t.flight => 1,
        Some(_) => 2,
    }
}

fn quant(v: &[f64], q: f64) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    v[((v.len() - 1) as f64 * q).round() as usize]
}

fn leg_cmp(old: &[Option<Travel>], new: &[Option<Travel>], label: &str) {
    let mut conf = [[0usize; 3]; 3];
    let mut ratios: Vec<f64> = Vec::new();
    let mut walk_ratios: Vec<f64> = Vec::new();
    let mut max_abs = 0f64;
    let mut sum_abs = 0f64;
    let mut same = 0usize;
    let mut within = 0usize;
    let mut fly_both = 0usize;
    let mut fly_same = 0usize;
    for (o, nw) in old.iter().zip(new.iter()) {
        let (so, sn) = (leg_status(o), leg_status(nw));
        conf[so][sn] += 1;
        if let (Some(o), Some(nw)) = (o, nw) {
            if so == 1 && sn == 1 {
                fly_both += 1;
                if o.secs.to_bits() == nw.secs.to_bits() {
                    fly_same += 1;
                }
            }
            let d = (nw.secs - o.secs).abs();
            max_abs = max_abs.max(d);
            sum_abs += d;
            if nw.secs.to_bits() == o.secs.to_bits() {
                same += 1;
            }
            if d <= 1e-9 {
                within += 1;
            }
            if o.secs > 1e-12 {
                ratios.push(nw.secs / o.secs);
                if so == 2 && sn == 2 {
                    walk_ratios.push(nw.secs / o.secs);
                }
            }
        }
    }
    let total = old.len();
    let agree = conf[0][0] + conf[1][1] + conf[2][2];
    let both = conf[1][1] + conf[1][2] + conf[2][1] + conf[2][2];
    ratios.sort_by(|a, b| a.partial_cmp(b).expect("finite ratio"));
    walk_ratios.sort_by(|a, b| a.partial_cmp(b).expect("finite ratio"));
    let off = |v: &[f64], tol: f64| v.iter().filter(|r| (**r - 1.0).abs() > tol).count();
    println!("  {}: {} legs, status agrees on {} ({:.4}); confusion old->new [refused, flight, walk]: refused {:?}, flight {:?}, walk {:?}",
        label, total, agree, agree as f64 / total.max(1) as f64, conf[0], conf[1], conf[2]);
    println!("    both priced {}: bit-identical {} ({:.4}), |d| <= 1e-9 {} ({:.4}); new/old p1 {:.4} p50 {:.4} p99 {:.4} min {:.4} max {:.4}; off by >1% {} >5% {}; max |d| {:.3} s, mean |d| {:.4} s",
        both, same, same as f64 / both.max(1) as f64, within, within as f64 / both.max(1) as f64, quant(&ratios, 0.01), quant(&ratios, 0.5), quant(&ratios, 0.99),
        quant(&ratios, 0.0), quant(&ratios, 1.0), off(&ratios, 0.01), off(&ratios, 0.05), max_abs, sum_abs / both.max(1) as f64);
    println!("    walk in both {}: new/old p1 {:.4} p50 {:.4} p99 {:.4}; flight in both {}: bit-identical {}",
        walk_ratios.len(), quant(&walk_ratios, 0.01), quant(&walk_ratios, 0.5), quant(&walk_ratios, 0.99), fly_both, fly_same);
}

fn tie_report(pl: &mut Planner, cells: &[P], k: usize, pair: Option<&RawTravel>) {
    let n = cells.len();
    let k = k.min(n);
    let mut legs = 0usize;
    let mut same_path = 0usize;
    let mut cost_eq = 0usize;
    let mut cost_close = 0usize;
    let mut max_cost_d = 0f64;
    let mut max_rel_cost_d = 0f64;
    let mut secs_diff = 0usize;
    let mut secs_diff_cost_eq = 0usize;
    let mut tree_cheaper = 0usize;
    let mut astar_cheaper = 0usize;
    let mut pair_bits = 0usize;
    let mut pair_checked = 0usize;
    for s in 0..k {
        let a = s * n / k;
        let row = pl.route_travel_tie_check(cells[a], cells);
        for (b, tc) in row.iter().enumerate() {
            let tc = match (a != b, tc) {
                (true, Some(t)) => t,
                _ => continue,
            };
            legs += 1;
            if tc.same_path {
                same_path += 1;
            }
            let d = (tc.astar_cost - tc.tree_cost).abs();
            let rel = d / tc.astar_cost.abs().max(1.0);
            max_cost_d = max_cost_d.max(d);
            max_rel_cost_d = max_rel_cost_d.max(rel);
            if d == 0.0 {
                cost_eq += 1;
            }
            if rel <= 1e-12 {
                cost_close += 1;
            }
            if tc.tree_cost < tc.astar_cost && rel > 1e-12 {
                tree_cheaper += 1;
            }
            if tc.astar_cost < tc.tree_cost && rel > 1e-12 {
                astar_cheaper += 1;
            }
            if tc.astar_secs.to_bits() != tc.tree_secs.to_bits() {
                secs_diff += 1;
                if rel <= 1e-12 {
                    secs_diff_cost_eq += 1;
                }
            }
            if let Some(pr) = pair {
                if let Some(t) = pr.pair[a * n + b] {
                    if !t.flight {
                        pair_checked += 1;
                        if t.secs.to_bits() == tc.astar_secs.to_bits() {
                            pair_bits += 1;
                        }
                    }
                }
            }
        }
    }
    println!("  ties ({} sources, {} walkable legs, no cap): same path {} ({:.4}); search cost equal {} ({:.4}), within 1e-12 relative {} ({:.4}); tree cheaper {} / A* cheaper {} (beyond 1e-12); max cost difference {:.3e} ({:.3e} relative)",
        k, legs, same_path, same_path as f64 / legs.max(1) as f64, cost_eq, cost_eq as f64 / legs.max(1) as f64, cost_close, cost_close as f64 / legs.max(1) as f64,
        tree_cheaper, astar_cheaper, max_cost_d, max_rel_cost_d);
    println!("    seconds differ on {} legs, {} of them at equal search cost (within 1e-12); diagnostic A* seconds equal the pair table on {} of {} walk legs",
        secs_diff, secs_diff_cost_eq, pair_bits, pair_checked);
}

fn leg_fidelity(rs: &mut RoomSetup, file: &str, cap: bool, lam: f64, threads: usize) {
    let mut routes: Vec<(String, Vec<P>)> = vec![("shipped".to_string(), rs.ship_route.steps.iter().map(|s| match s {
        Step::Point { cell } => *cell,
        Step::Lane { .. } => unreachable!("point mode steps are cells"),
    }).collect())];
    match std::fs::read_to_string(file) {
        Err(e) => eprintln!("[pointbench] ERROR leg fidelity: cannot read {} ({}); shipped route only", file, e),
        Ok(text) => {
            for line in text.lines().filter(|l| !l.trim().is_empty()) {
                let v: serde_json::Value = match serde_json::from_str(line) {
                    Ok(v) => v,
                    Err(e) => {
                        eprintln!("[pointbench] ERROR leg fidelity: bad line in {} ({}); skipped", file, e);
                        continue;
                    }
                };
                if v["key"] != json!(rs.key) {
                    continue;
                }
                for arm in v["psb"]["arms"].as_array().cloned().unwrap_or_default() {
                    let name = arm["arm"].as_str().unwrap_or("").to_string();
                    if name.starts_with("psb/") || name.starts_with("psb_ls/") {
                        let cells: Vec<P> = arm["cells"].as_array().cloned().unwrap_or_default().iter()
                            .map(|c| P::new(c[0].as_i64().unwrap_or(0) as i32, c[1].as_i64().unwrap_or(0) as i32, c[2].as_i64().unwrap_or(0) as i32)).collect();
                        routes.push((name, cells));
                    }
                }
            }
        }
    }
    let mut g_ratio: Vec<f64> = Vec::new();
    let mut t_ratio: Vec<f64> = Vec::new();
    let mut ga_ratio: Vec<f64> = Vec::new();
    let mut tot_ratio: Vec<f64> = Vec::new();
    for (name, cells) in &routes {
        let steps: Vec<Step> = cells.iter().map(|c| Step::Point { cell: *c }).collect();
        let (det, _) = rs.pl.route_detail(rs.entrance, rs.exit, &steps, cap);
        let live: Vec<P> = det.iter().map(|d| match d.step {
            Step::Point { cell } => cell,
            Step::Lane { .. } => unreachable!("point mode steps are cells"),
        }).collect();
        if live.is_empty() {
            println!("  fidelity {}: no live step", name);
            continue;
        }
        let solo = rs.pl.route_solo(&live);
        let solo_y: Vec<f64> = solo.iter().map(|s| s.yield_ as f64).collect();
        let cleared: Vec<Vec<u32>> = solo.into_iter().map(|s| s.cleared).collect();
        let mut sources = vec![rs.entrance];
        sources.extend_from_slice(&live[..live.len() - 1]);
        let mut src_excl: Vec<Vec<u32>> = vec![Vec::new()];
        src_excl.extend(cleared[..live.len() - 1].iter().cloned());
        let spec = LegSpec { src_excl: &src_excl, to_excl: &cleared };
        let (rows, lrows, _) = rs.pl.route_travel_tree_legs(&sources, &live, cap, threads, Some(spec));
        let lrows = match lrows {
            Some(l) => l,
            None => continue,
        };
        let none: Vec<Vec<u32>> = vec![Vec::new(); live.len()];
        let (_, lrows_a, _) = rs.pl.route_travel_tree_legs(&sources, &live, cap, threads, Some(LegSpec { src_excl: &src_excl, to_excl: &none }));
        let lrows_a = lrows_a.unwrap_or_default();
        let (mut sg_a, mut tot_tab, mut tot_real) = (0f64, 0f64, 0f64);
        let (mut sg, mut sy, mut st_tab, mut st_real, mut refused, mut zero_real) = (0f64, 0f64, 0f64, 0f64, 0usize, 0usize);
        let (mut walk_tab_g, mut walk_n) = (0f64, 0usize);
        for (k, d) in det.iter().enumerate() {
            let (tr, lg) = match (rows[k][k], lrows[k][k]) {
                (Some(t), Some(l)) => (t, l),
                _ => {
                    refused += 1;
                    continue;
                }
            };
            let secs = tr.secs + lg.n as f64 * rs.click_s;
            if let Some(Some(la)) = lrows_a.get(k).map(|r| r[k]) {
                sg_a += la.g as f64;
                if d.yield_trans > 0 {
                    ga_ratio.push(la.g as f64 / d.yield_trans as f64);
                }
            }
            tot_tab += lg.g as f64 + solo_y[k];
            tot_real += d.yield_ as f64;
            if d.yield_ > 0 {
                tot_ratio.push((lg.g as f64 + solo_y[k]) / d.yield_ as f64);
            }
            sg += lg.g as f64;
            sy += d.yield_trans as f64;
            st_tab += secs;
            st_real += d.t_trans;
            walk_tab_g += lg.g as f64;
            walk_n += 1;
            if d.yield_trans > 0 {
                g_ratio.push(lg.g as f64 / d.yield_trans as f64);
            } else if lg.g > 0 {
                zero_real += 1;
            }
            if d.t_trans > 1e-9 {
                t_ratio.push(secs / d.t_trans);
            }
        }
        println!("  fidelity {}: {} live steps ({} refused in the table); transit chests table {:.0} / real {:.0}; transit seconds table {:.1} / real {:.1}; steps with no real transit chest but table chests {}; mean table chests per step {:.1}; lambda * table seconds {:.0}",
            name, det.len(), refused, sg, sy, st_tab, st_real, zero_real, walk_tab_g / walk_n.max(1) as f64, lam * st_tab);
        println!("    the same legs keeping the target's solo chests: transit chests {:.0}; table leg + target solo yield {:.0} / real step yield (transit + stop) {:.0}",
            sg_a, tot_tab, tot_real);
    }
    g_ratio.sort_by(|a, b| a.partial_cmp(b).expect("finite ratio"));
    t_ratio.sort_by(|a, b| a.partial_cmp(b).expect("finite ratio"));
    println!("  fidelity over {} routes: table / real transit chests on {} steps: p10 {:.3} p25 {:.3} p50 {:.3} p75 {:.3} p90 {:.3}; table / real transit seconds on {} steps: p10 {:.3} p25 {:.3} p50 {:.3} p75 {:.3} p90 {:.3}",
        routes.len(), g_ratio.len(), quant(&g_ratio, 0.1), quant(&g_ratio, 0.25), quant(&g_ratio, 0.5), quant(&g_ratio, 0.75), quant(&g_ratio, 0.9),
        t_ratio.len(), quant(&t_ratio, 0.1), quant(&t_ratio, 0.25), quant(&t_ratio, 0.5), quant(&t_ratio, 0.75), quant(&t_ratio, 0.9));
    ga_ratio.sort_by(|a, b| a.partial_cmp(b).expect("finite ratio"));
    tot_ratio.sort_by(|a, b| a.partial_cmp(b).expect("finite ratio"));
    println!("  keeping the target's solo chests, table / real transit chests: p10 {:.3} p25 {:.3} p50 {:.3} p75 {:.3} p90 {:.3}; (table leg + target solo yield) / real step yield: p10 {:.3} p25 {:.3} p50 {:.3} p75 {:.3} p90 {:.3}",
        quant(&ga_ratio, 0.1), quant(&ga_ratio, 0.25), quant(&ga_ratio, 0.5), quant(&ga_ratio, 0.75), quant(&ga_ratio, 0.9),
        quant(&tot_ratio, 0.1), quant(&tot_ratio, 0.25), quant(&tot_ratio, 0.5), quant(&tot_ratio, 0.75), quant(&tot_ratio, 0.9));
}

fn random_k(rng: &mut sq::Rng, n: usize, k: usize) -> Vec<usize> {
    let mut pool: Vec<usize> = (0..n).collect();
    let mut out = Vec::with_capacity(k.min(n));
    for _ in 0..k.min(n) {
        let i = rng.below(pool.len());
        out.push(pool.swap_remove(i));
    }
    out
}

fn psbtab(a: &[String]) {
    let shape: RawShape = serde_json::from_str(&std::fs::read_to_string(&a[1]).expect("shape file")).expect("shape json");
    let lam: f64 = a[3].parse().expect("lambda");
    let cap = env_flag("RS_CAP", false).expect("RS_CAP");
    let greedy = env_flag("PSB_GREEDY", true).expect("PSB_GREEDY");
    let opts = travel_opts().expect("travel options");
    let ns = env_ulist("PSB_N", "96").expect("PSB_N");
    let modes = env_names("PSB_TAB_MODES", "pair,tree");
    if let Some(bad) = modes.iter().find(|m| *m != "pair" && *m != "tree") {
        eprintln!("[pointbench] PSB_TAB_MODES: unknown mode {}", bad);
        std::process::exit(2);
    }
    let threads = env_ulist("PSB_TAB_THREADS", "1").expect("PSB_TAB_THREADS");
    let ls_ps: Vec<usize> = env_names("PSB_TAB_LS", "").iter().map(|s| s.parse().expect("PSB_TAB_LS entry")).collect();
    let ls_slow = env_flag("PSB_TAB_LS_SLOW", true).expect("PSB_TAB_LS_SLOW");
    let ties: usize = env_num("PSB_TAB_TIES", "0").expect("PSB_TAB_TIES");
    let leg = leg_opts().expect("leg options");
    let fid: Option<String> = std::env::var("PSB_TAB_FID").ok();
    for idx in a[2].split(',').map(|s| s.parse::<usize>().expect("index")) {
        let r = load_room(&a[0], idx);
        let t = Instant::now();
        let mut rs = match room_setup_opt(&r, &shape, lam, cap, greedy || fid.is_some()) {
            Ok(v) => v,
            Err(e) => {
                println!("room {}: setup failed: {}", idx, e);
                continue;
            }
        };
        println!("room {} ({}): setup {:.2} s (plan {}), {} chests kept, {} candidates, {} greedy cells, cap {}, lambda {}",
            idx, rs.key, t.elapsed().as_secs_f64(), greedy, rs.n_chests, rs.cand_cells.len(), rs.greedy_cells.len(), cap, lam);
        for &n_max in &ns {
            let what = format!("psbtab room {} n{}", rs.key, n_max);
            let sel = match psb_cells(&mut rs.pl, &rs.cand_cells, &rs.solos, &rs.greedy_cells, lam, rs.click_s, n_max, greedy, &what) {
                Some(s) => s,
                None => continue,
            };
            let n = sel.cells.len();
            println!(" PSB_N {}: {} cells (g {:?}, top cut {}), select {:.2} s", n_max, n, sel.g_used, sel.top_cut, sel.select_secs);
            if let Some(f) = &fid {
                leg_fidelity(&mut rs, f, cap, lam, *threads.first().unwrap_or(&1));
            }
            let mut pair: Option<RawTravel> = None;
            let mut tree: Option<RawTravel> = None;
            if modes.iter().any(|m| m == "pair") {
                let raw = psb_travel(&mut rs.pl, &sel.cells, rs.entrance, rs.exit, cap, false, 1, None);
                println!("  pair: legs {:.3} s ({:.1} us per leg), exit column {:.3} s", raw.rows_secs, 1e6 * raw.rows_secs / (n * n) as f64, raw.exit_secs);
                pair = Some(raw);
            }
            if modes.iter().any(|m| m == "tree") {
                for (k, &th) in threads.iter().enumerate() {
                    let raw = psb_travel(&mut rs.pl, &sel.cells, rs.entrance, rs.exit, cap, true, th, leg.map(|l| (sel.cleared.as_slice(), l.check)));
                    let st = raw.tree.clone().unwrap_or_default();
                    if let Some(rl) = &raw.legs {
                        let tab = psb_finish(&sel, &raw, lam, rs.n_chests, cap, &opts, n_max, greedy, rs.greedy_cells.len(), Instant::now(), leg.map(|l| (l, rs.click_s)), &what);
                        println!("  legs, {} threads: stage {:.3} s (worker sweep seconds {:.3}, exit legs {:.3} s), exit-probe check mismatches {}; {}",
                            th, rl.secs, rl.worker_secs, rl.exit_secs, rl.check_bad, tab.json["leg"]);
                    }
                    println!("  tree, {} threads: legs {:.3} s ({:.1} us per leg), exit column {:.3} s; {} cells closed over {} searches ({:.0} per search), {} far legs, {} flights, hop searches {} run / {} skipped, {} forward sets over {} components, {} missing",
                        th, raw.rows_secs, 1e6 * raw.rows_secs / (n * n) as f64, raw.exit_secs, st.closed, n + 1, st.closed as f64 / (n + 1) as f64, st.far, st.flights,
                        st.hop_searches, st.hop_skipped, st.reach_sets, st.sccs, st.missing);
                    println!("    worker seconds: searches {:.3}, walkable legs {:.3}, far legs {:.3} (landing sets {} in {:.3}); before the workers {:.3}; slowest row {:.3} s ({} far legs)",
                        st.search_secs, st.walk_secs, st.far_secs, st.landings, st.landing_secs, st.prep_secs, st.max_row_secs, st.max_row_far);
                    if k == 0 {
                        tree = Some(raw);
                    }
                }
            }
            if let (Some(o), Some(nw)) = (&pair, &tree) {
                let off: Vec<usize> = (0..n * n).filter(|k| k / n != k % n).collect();
                let po: Vec<Option<Travel>> = off.iter().map(|&k| o.pair[k]).collect();
                let pn: Vec<Option<Travel>> = off.iter().map(|&k| nw.pair[k]).collect();
                leg_cmp(&po, &pn, "cell pairs");
                leg_cmp(&o.row_in, &nw.row_in, "entrance row");
                let exit_same = o.tau_out.iter().zip(nw.tau_out.iter()).all(|(x, y)| x.to_bits() == y.to_bits()) && o.tau_ee.to_bits() == nw.tau_ee.to_bits();
                println!("  exit column identical: {}", exit_same);
            }
            if ties > 0 {
                tie_report(&mut rs.pl, &sel.cells, ties, pair.as_ref());
            }
            if ls_ps.is_empty() {
                continue;
            }
            let raw = match tree.as_ref().or(pair.as_ref()) {
                Some(r) => r,
                None => continue,
            };
            let tab = psb_finish(&sel, raw, lam, rs.n_chests, cap, &opts, n_max, greedy, rs.greedy_cells.len(), Instant::now(), leg.map(|l| (l, rs.click_s)), &what);
            let mut rng = sq::Rng::new(&rs.key, 0x15f);
            for &p in &ls_ps {
                for k in 0..2 {
                    let start = if k == 0 { Vec::new() } else { random_k(&mut rng, n, p.min(40)) };
                    let t = Instant::now();
                    let (fast, st) = tab.inst.local_search_fast_stats(&start, p);
                    let fast_secs = t.elapsed().as_secs_f64();
                    let mut line = format!("  local search {} cells P {} from {} stops: fast {:.4} s ({} moves, {} candidates, {} valued exactly, at most {} in a step), V {:.4}, length {}",
                        n, p, start.len(), fast_secs, fast.moves, fast.evals, st.exact, st.near_max, fast.v, fast.route.len());
                    if ls_slow {
                        let t = Instant::now();
                        let slow = tab.inst.local_search(&start, p);
                        let slow_secs = t.elapsed().as_secs_f64();
                        let same = slow.route == fast.route && slow.v.to_bits() == fast.v.to_bits() && slow.moves == fast.moves && slow.evals == fast.evals;
                        line.push_str(&format!("; slow {:.4} s ({} moves), same route and V: {}", slow_secs, slow.moves, same));
                        if !same {
                            eprintln!("[pointbench] ERROR {} P {}: fast local search differs from slow: V {} vs {}", what, p, fast.v, slow.v);
                        }
                    }
                    println!("{}", line);
                }
            }
        }
    }
}

fn slowprof(a: &[String]) {
    let shape: RawShape = serde_json::from_str(&std::fs::read_to_string(&a[1]).expect("shape file")).expect("shape json");
    let lam: f64 = a[3].parse().expect("lambda");
    let cap = env_flag("RS_CAP", false).expect("RS_CAP");
    let detail = env_flag("SP_DETAIL", false).expect("SP_DETAIL");
    let slots = |tag: &str| {
        let acc = routerunner_lane::planner::prof::take();
        let mut line = format!("  [{}]", tag);
        for (i, (t, n)) in acc.iter().enumerate() {
            if *n > 0 {
                line.push_str(&format!(" {}={:.3}s/{}", routerunner_lane::planner::prof::NAMES[i], t, n));
            }
        }
        println!("{}", line);
    };
    for idx in a[2].split(',').map(|s| s.parse::<usize>().expect("index")) {
        let r = load_room(&a[0], idx);
        let _ = routerunner_lane::planner::prof::take();
        let t0 = Instant::now();
        let mut rs = match room_setup(&r, &shape, lam, cap) {
            Ok(v) => v,
            Err(e) => {
                println!("room {}: setup failed: {}", idx, e);
                continue;
            }
        };
        println!("room {} ({}): {} chests kept, {} candidate cells, setup (plan + price + candidates + solo) {:.3} s, shipped route {} steps",
            idx, rs.key, rs.n_chests, rs.cand_cells.len(), t0.elapsed().as_secs_f64(), rs.ship_route.steps.len());
        slots("setup slots");
        let steps = rs.ship_route.steps.clone();
        let t1 = Instant::now();
        let (rt, _) = rs.pl.route_price(rs.entrance, rs.exit, &steps, cap);
        let full_secs = t1.elapsed().as_secs_f64();
        slots("price slots");
        rs.pl.clear_exit_memo();
        let prof = rs.pl.route_profile(rs.entrance, rs.exit, &steps, cap);
        slots("profile slots");
        let n = prof.len().max(1) as f64;
        let sum = |f: &dyn Fn(&routerunner_lane::planner::route::StepProf) -> f64| prof.iter().map(|p| f(p)).sum::<f64>();
        let mut hows: std::collections::BTreeMap<&str, (usize, f64)> = std::collections::BTreeMap::new();
        for p in &prof {
            let e = hows.entry(p.exit_how).or_insert((0, 0.0));
            e.0 += 1;
            e.1 += p.t_probe;
        }
        println!("  full pricing (exit legs memoized from setup) {:.4} s for {} live steps = {:.2} ms per step; reach {:.2} ms, evaluate {:.2} ms, exit probe (memo cleared) {:.2} ms per step",
            full_secs, rt.steps.len(), 1e3 * full_secs / rt.steps.len().max(1) as f64, 1e3 * sum(&|p| p.t_reach) / n, 1e3 * sum(&|p| p.t_eval) / n, 1e3 * sum(&|p| p.t_probe) / n);
        println!("  exit searches per step (ms): walk {:.2}, flight3 {:.2}, take-off {:.2}, flight5 {:.2}",
            1e3 * sum(&|p| p.t_exit[0]) / n, 1e3 * sum(&|p| p.t_exit[1]) / n, 1e3 * sum(&|p| p.t_exit[2]) / n, 1e3 * sum(&|p| p.t_exit[3]) / n);
        println!("  exit found by: {}", hows.iter().map(|(k, (c, t))| format!("{} x{} ({:.1} ms each)", k, c, 1e3 * t / *c as f64)).collect::<Vec<_>>().join(", "));
        println!("  steps far {} / flight {} / dead {}; component cells min {} max {}; mean transition {:.1} blocks",
            prof.iter().filter(|p| p.far).count(), prof.iter().filter(|p| p.flight).count(), prof.iter().filter(|p| p.dead).count(),
            prof.iter().map(|p| p.comp_cells).min().unwrap_or(0), prof.iter().map(|p| p.comp_cells).max().unwrap_or(0), sum(&|p| p.trans_len) / n);
        if detail {
            for (k, p) in prof.iter().enumerate() {
                println!("    step {:2}: far {} flight {} comp {:6} trans {:5.1}  reach {:7.2} eval {:7.2} probe {:7.2} ms  exit {} [{:.2} {:.2} {:.2} {:.2}]",
                    k, p.far as u8, p.flight as u8, p.comp_cells, p.trans_len, 1e3 * p.t_reach, 1e3 * p.t_eval, 1e3 * p.t_probe, p.exit_how,
                    1e3 * p.t_exit[0], 1e3 * p.t_exit[1], 1e3 * p.t_exit[2], 1e3 * p.t_exit[3]);
            }
        }
    }
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    if a.first().map(|s| s.as_str()) == Some("selftest") {
        if a.len() < 5 {
            eprintln!("usage: pointbench selftest rooms.jsonl timemodel_shape.json idx,... lambda");
            std::process::exit(2);
        }
        selftest(&a[1..]);
        return;
    }
    if a.first().map(|s| s.as_str()) == Some("psbtest") {
        if a.len() < 5 {
            eprintln!("usage: pointbench psbtest rooms.jsonl timemodel_shape.json idx lambda");
            std::process::exit(2);
        }
        psbtest(&a[1..]);
        return;
    }
    if a.first().map(|s| s.as_str()) == Some("psbfid") {
        if a.len() < 5 {
            eprintln!("usage: pointbench psbfid rooms.jsonl timemodel_shape.json idx,... lambda");
            std::process::exit(2);
        }
        psbfid(&a[1..]);
        return;
    }
    if a.first().map(|s| s.as_str()) == Some("slowprof") {
        if a.len() < 5 {
            eprintln!("usage: pointbench slowprof rooms.jsonl timemodel_shape.json idx,... lambda");
            std::process::exit(2);
        }
        slowprof(&a[1..]);
        return;
    }
    if a.first().map(|s| s.as_str()) == Some("psbtab") {
        if a.len() < 5 {
            eprintln!("usage: pointbench psbtab rooms.jsonl timemodel_shape.json idx,... lambda");
            std::process::exit(2);
        }
        psbtab(&a[1..]);
        return;
    }
    if a.len() < 9 {
        eprintln!("usage: pointbench rooms.jsonl timemodel_shape.json out.jsonl lambda threads idx,...|all max_lanes salt moves");
        std::process::exit(2);
    }
    let max_lanes: i32 = a[6].parse().expect("max_lanes");
    let cfg = match env_cfg(max_lanes) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("[pointbench] {}", e);
            std::process::exit(2);
        }
    };
    let shape: RawShape = serde_json::from_str(&std::fs::read_to_string(&a[1]).expect("shape file")).expect("shape json");
    let lam: f64 = a[3].parse().expect("lambda");
    let threads: usize = a[4].parse().expect("threads");
    let salt: u64 = a[7].parse().expect("salt");
    let moves: usize = a[8].parse().expect("moves");
    let text = std::fs::read_to_string(&a[0]).expect("rooms file");
    let lines: Vec<&str> = text.lines().filter(|l| !l.trim().is_empty()).collect();
    let mut want: Vec<usize> = if a[5] == "all" { (0..lines.len()).collect() } else { a[5].split(',').map(|s| s.parse().expect("index")).collect() };
    want.sort_by_key(|i| std::cmp::Reverse(lines[*i].len()));
    let results: Mutex<Vec<Option<String>>> = Mutex::new(vec![None; want.len()]);
    let next = AtomicUsize::new(0);
    let t0 = Instant::now();
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| loop {
                let k = next.fetch_add(1, Ordering::SeqCst);
                if k >= want.len() {
                    break;
                }
                let res = serde_json::from_str::<RoomIn>(lines[want[k]])
                    .map_err(|e| e.to_string())
                    .and_then(|r| run_room(&r, &shape, lam, max_lanes, salt, moves, &cfg));
                let line = match res {
                    Ok(v) => v.to_string(),
                    Err(e) => {
                        eprintln!("[pointbench] ERROR room {} failed: {}", want[k], e);
                        json!({"error": e, "index": want[k]}).to_string()
                    }
                };
                eprintln!("[pointbench] room {} done at {:.1} s", want[k], t0.elapsed().as_secs_f64());
                results.lock().expect("mutex")[k] = Some(line);
            });
        }
    });
    let mut f = std::fs::File::create(&a[2]).expect("out file");
    for r in results.into_inner().expect("mutex").into_iter().flatten() {
        let _ = writeln!(f, "{}", r);
    }
}
