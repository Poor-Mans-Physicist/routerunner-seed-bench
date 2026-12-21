use crate::chain::ChainModel;
use crate::grid::P;

pub fn components(range: i32, pts: &[P]) -> (Vec<u32>, Vec<u32>) {
    let m = ChainModel::new(range, i32::MAX, pts);
    let n = pts.len();
    let all = vec![true; n];
    let mut comp = vec![u32::MAX; n];
    let mut size = vec![0u32; n];
    let mut stack: Vec<u32> = Vec::new();
    let mut nb: Vec<u32> = Vec::new();
    for s0 in 0..n {
        if comp[s0] != u32::MAX {
            continue;
        }
        comp[s0] = s0 as u32;
        stack.push(s0 as u32);
        let mut k = 0u32;
        while let Some(h) = stack.pop() {
            k += 1;
            m.neighbors(h, &all, &mut nb);
            for &j in nb.iter() {
                if comp[j as usize] == u32::MAX {
                    comp[j as usize] = s0 as u32;
                    stack.push(j);
                }
            }
        }
        size[s0] = k;
    }
    (comp, size)
}

#[derive(Clone, Copy)]
pub struct SparseTap {
    pub tap_s: f64,
    pub clump_below: f64,
}

pub struct PruneOut {
    pub kept: Vec<usize>,
    pub threshold: f64,
    pub t_hit: f64,
    pub clump: f64,
    pub groups_dropped: usize,
    pub chests_dropped: usize,
    pub comp: Vec<u32>,
    pub size: Vec<u32>,
}

pub fn prune(pts: &[P], range: i32, lambda: f64, click_s: f64, vein_tap: Option<SparseTap>) -> PruneOut {
    let (comp, size) = components(range.max(1), pts);
    let n = pts.len();
    let clump = if n == 0 { 0.0 } else { (0..n).map(|i| size[comp[i] as usize] as f64).sum::<f64>() / n as f64 };
    let mut t_hit = click_s;
    if let Some(v) = vein_tap {
        if v.tap_s > 0.0 && clump < v.clump_below {
            t_hit = t_hit.max(v.tap_s);
        }
    }
    let threshold = lambda * t_hit;
    let mut out = PruneOut { kept: (0..n).collect(), threshold, t_hit, clump, groups_dropped: 0, chests_dropped: 0, comp, size };
    if !(threshold >= 2.0) {
        return out;
    }
    let mut kept = Vec::with_capacity(n);
    for i in 0..n {
        let root = out.comp[i] as usize;
        if out.size[root] as f64 >= threshold {
            kept.push(i);
        } else {
            out.chests_dropped += 1;
            if root == i {
                out.groups_dropped += 1;
            }
        }
    }
    out.kept = kept;
    out
}
