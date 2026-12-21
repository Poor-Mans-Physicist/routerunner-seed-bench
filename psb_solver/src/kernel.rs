use rayon::prelude::*;

use crate::exec::Exec;
use crate::real::Real;

const BLOCK_BYTES: usize = 1 << 20;

#[derive(Clone, Copy)]
struct OutPtr<T>(*mut T);

unsafe impl<T> Send for OutPtr<T> {}
unsafe impl<T> Sync for OutPtr<T> {}

impl<T> OutPtr<T> {
    fn get(self) -> *mut T {
        self.0
    }
}

#[inline(always)]
unsafe fn tile_chunk<T: Real, const TP: usize, const W: usize>(mat: &[T], ld: usize, ins: &[&[T]; TP], list: &[u32], c0: usize) -> [[T; W]; TP] {
    let mut acc = [[T::ZERO; W]; TP];
    let mp = mat.as_ptr();
    let ip: [*const T; TP] = std::array::from_fn(|t| ins[t].as_ptr());
    for &s in list {
        let s = s as usize;
        let row = mp.add(s * ld + c0);
        let mut vs = [T::ZERO; TP];
        for t in 0..TP {
            vs[t] = *ip[t].add(s);
        }
        for t in 0..TP {
            for j in 0..W {
                acc[t][j] = T::madd(*row.add(j), vs[t], acc[t][j]);
            }
        }
    }
    acc
}

#[inline(always)]
unsafe fn row_chunk<T: Real, const W: usize>(mat: &[T], ld: usize, inp: &[T], list: &[u32], c0: usize) -> [T; W] {
    let mut acc = [T::ZERO; W];
    let mp = mat.as_ptr();
    let ip = inp.as_ptr();
    for &s in list {
        let s = s as usize;
        let row = mp.add(s * ld + c0);
        let v = *ip.add(s);
        for j in 0..W {
            acc[j] = T::madd(*row.add(j), v, acc[j]);
        }
    }
    acc
}

pub struct RowBits {
    pub words: usize,
    pub bits: Vec<u64>,
}

impl RowBits {
    pub fn build<T: Real>(exec: &Exec, inp: &[T], in_stride: usize, in_off: usize, rows: usize, n: usize) -> RowBits {
        let words = n.div_ceil(64).max(1);
        let mut bits = vec![0u64; rows * words];
        let fill = |(q, wds): (usize, &mut [u64])| {
            let r = &inp[q * in_stride + in_off..q * in_stride + in_off + n];
            for (s, &v) in r.iter().enumerate() {
                wds[s >> 6] |= ((v != T::ZERO) as u64) << (s & 63);
            }
        };
        if exec.split(rows * n) {
            exec.install(|| bits.par_chunks_mut(words).enumerate().for_each(fill));
        } else {
            bits.chunks_mut(words).enumerate().for_each(fill);
        }
        RowBits { words, bits }
    }

    fn row(&self, q: usize) -> &[u64] {
        &self.bits[q * self.words..(q + 1) * self.words]
    }
}

fn extract(words: &[u64]) -> Vec<u32> {
    let mut out = Vec::with_capacity(words.iter().map(|w| w.count_ones() as usize).sum());
    for (i, &w) in words.iter().enumerate() {
        let mut x = w;
        while x != 0 {
            out.push((i * 64) as u32 + x.trailing_zeros());
            x &= x - 1;
        }
    }
    out
}

enum TileList {
    Union(Vec<u32>),
    Rows(Vec<Vec<u32>>),
}

pub const ROW_COST: usize = 11;
pub const TILE_COST: usize = 4;

pub struct Job<'a, T> {
    pub mat: &'a [T],
    pub in_row0: usize,
    pub out: &'a mut [T],
    pub out_row0: usize,
    pub count: usize,
}

#[allow(clippy::too_many_arguments)]
pub fn rows_product_impl<T: Real, const TP: usize, const W: usize, const WR: usize>(
    exec: &Exec,
    mat: &[T],
    ld: usize,
    n: usize,
    inp: &[T],
    in_stride: usize,
    in_off: usize,
    in_row0: usize,
    out: &mut [T],
    out_row0: usize,
    count: usize,
    sparse: bool,
    bits: Option<&RowBits>,
) -> u64 {
    let mut jobs = [Job { mat, in_row0, out, out_row0, count }];
    rows_products_impl::<T, TP, W, WR>(exec, ld, n, inp, in_stride, in_off, &mut jobs, sparse, bits)
}

#[allow(clippy::too_many_arguments)]
pub fn rows_products_impl<T: Real, const TP: usize, const W: usize, const WR: usize>(
    exec: &Exec,
    ld: usize,
    n: usize,
    inp: &[T],
    in_stride: usize,
    in_off: usize,
    jobs: &mut [Job<T>],
    sparse: bool,
    bits: Option<&RowBits>,
) -> u64 {
    if n == 0 || jobs.iter().all(|j| j.count == 0) {
        return 0;
    }
    assert!(ld % W == 0 && WR % W == 0 && ld >= n, "row stride {} must be a multiple of {} and at least {}", ld, W, n);
    let mut rows_needed = 0usize;
    for j in jobs.iter() {
        if j.count == 0 {
            continue;
        }
        assert!(j.mat.len() >= n * ld, "matrix too short");
        assert!(j.out.len() >= (j.out_row0 + j.count) * ld, "output too short");
        assert!(inp.len() >= (j.in_row0 + j.count - 1) * in_stride + in_off + n, "input too short");
        rows_needed = rows_needed.max(j.in_row0 + j.count);
    }
    let tile_start: Vec<usize> = jobs
        .iter()
        .scan(0usize, |acc, j| {
            let s = *acc;
            *acc += j.count.div_ceil(TP);
            Some(s)
        })
        .collect();
    let ntiles: usize = jobs.iter().map(|j| j.count.div_ceil(TP)).sum();
    let job_of = |g: usize| -> (usize, usize) {
        let j = tile_start.iter().rposition(|&s| s <= g).expect("tile in a job");
        (j, g - tile_start[j])
    };
    let counts: Vec<usize> = jobs.iter().map(|j| j.count).collect();
    let in_row0s: Vec<usize> = jobs.iter().map(|j| j.in_row0).collect();
    let nchunks = ld / W;
    let chunk_bytes = W * std::mem::size_of::<T>() * n;
    let mut cpb = nchunks.min((BLOCK_BYTES / chunk_bytes).max(1));
    let mut blocks = nchunks.div_ceil(cpb);
    let want = 4 * exec.threads;
    if exec.threads > 1 && ntiles * blocks < want {
        blocks = nchunks.min(want.div_ceil(ntiles));
        cpb = nchunks.div_ceil(blocks);
        blocks = nchunks.div_ceil(cpb);
    }
    let zero = vec![T::ZERO; n];
    let row_of = |r: usize| -> &[T] {
        let st = r * in_stride + in_off;
        &inp[st..st + n]
    };
    let dense: Vec<u32> = if sparse { Vec::new() } else { (0..n as u32).collect() };
    let own_bits;
    let rb: Option<&RowBits> = if !sparse {
        None
    } else if let Some(b) = bits {
        assert!(b.words == n.div_ceil(64).max(1) && b.bits.len() >= rows_needed * b.words, "row bits do not match the input");
        Some(b)
    } else {
        own_bits = RowBits::build(exec, inp, in_stride, in_off, rows_needed, n);
        Some(&own_bits)
    };
    let make_list = |g: usize| -> TileList {
        let rb = rb.expect("sparse mode has row bits");
        let (j, tile) = job_of(g);
        let k0 = tile * TP;
        let live = TP.min(counts[j] - k0);
        let r0 = in_row0s[j] + k0;
        let mut uni = vec![0u64; rb.words];
        let mut row_terms = 0usize;
        for t in 0..live {
            for (u, w) in uni.iter_mut().zip(rb.row(r0 + t)) {
                *u |= *w;
                row_terms += w.count_ones() as usize;
            }
        }
        let ulen: usize = uni.iter().map(|w| w.count_ones() as usize).sum();
        let rows = exec.force_rows.unwrap_or(row_terms * ROW_COST < ulen * TP * TILE_COST);
        if rows {
            TileList::Rows((0..live).map(|t| extract(rb.row(r0 + t))).collect())
        } else {
            TileList::Union(extract(&uni))
        }
    };
    let lists: Vec<TileList> = if !sparse {
        Vec::new()
    } else if exec.split(ntiles * TP * n) {
        exec.install(|| (0..ntiles).into_par_iter().map(make_list).collect())
    } else {
        (0..ntiles).map(make_list).collect()
    };
    let outs: Vec<(OutPtr<T>, usize)> = jobs.iter_mut().map(|j| (OutPtr(j.out.as_mut_ptr()), j.out.len())).collect();
    let mats: Vec<&[T]> = jobs.iter().map(|j| j.mat).collect();
    let out_row0s: Vec<usize> = jobs.iter().map(|j| j.out_row0).collect();
    let task = |task: usize| {
        let blk = task / ntiles;
        let g = task % ntiles;
        let (j, tile) = job_of(g);
        let mat = mats[j];
        let (optr, out_len) = outs[j];
        let k0 = tile * TP;
        let live = TP.min(counts[j] - k0);
        let r0 = in_row0s[j] + k0;
        let c_beg = blk * cpb * W;
        let c_end = ((blk + 1) * cpb).min(nchunks) * W;
        let store = |t: usize, c0: usize, a: &[T]| {
            let off = (out_row0s[j] + k0 + t) * ld + c0;
            assert!(off + a.len() <= out_len);
            unsafe { std::ptr::copy_nonoverlapping(a.as_ptr(), optr.get().add(off), a.len()) };
        };
        let union: &[u32] = match (sparse, lists.get(g)) {
            (false, _) => &dense,
            (true, Some(TileList::Union(u))) => u,
            (true, Some(TileList::Rows(per))) => {
                for (t, list) in per.iter().enumerate() {
                    let inp_t = row_of(r0 + t);
                    let mut c0 = c_beg;
                    while c0 + WR <= c_end {
                        let acc = unsafe { row_chunk::<T, WR>(mat, ld, inp_t, list, c0) };
                        store(t, c0, &acc);
                        c0 += WR;
                    }
                    while c0 < c_end {
                        let acc = unsafe { row_chunk::<T, W>(mat, ld, inp_t, list, c0) };
                        store(t, c0, &acc);
                        c0 += W;
                    }
                }
                return;
            }
            (true, None) => unreachable!("one list per tile"),
        };
        let ins: [&[T]; TP] = std::array::from_fn(|t| if t < live { row_of(r0 + t) } else { &zero[..] });
        let mut c0 = c_beg;
        while c0 < c_end {
            let acc = unsafe { tile_chunk::<T, TP, W>(mat, ld, &ins, union, c0) };
            for (t, a) in acc.iter().enumerate().take(live) {
                store(t, c0, a);
            }
            c0 += W;
        }
    };
    let ntasks = ntiles * blocks;
    if exec.threads > 1 && ntasks > 1 {
        exec.install(|| (0..ntasks).into_par_iter().for_each(task));
    } else {
        (0..ntasks).for_each(task);
    }
    if !sparse {
        return (ntiles * n * TP * ld) as u64;
    }
    lists
        .iter()
        .map(|l| match l {
            TileList::Union(u) => (u.len() * TP * ld) as u64,
            TileList::Rows(per) => per.iter().map(|r| (r.len() * ld) as u64).sum(),
        })
        .sum()
}
