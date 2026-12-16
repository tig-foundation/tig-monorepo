use anyhow::Result;
use rand::{rngs::SmallRng, Rng, SeedableRng};
use tig_challenges::job_scheduling::*;

use crate::{seeded_hasher, HashMap};

#[path = "ember_gate_floor.rs"]
mod gate_floor;
#[path = "ember_hfs_construct.rs"]
mod hfs_construct;
#[path = "ember_fjsp_engine.rs"]
mod hybrid_engine;

const INF: u32 = u32::MAX / 4;
const FUEL_STOP: u64 = 100_000_000;

#[inline(always)]
fn choose_usize(take: bool, yes: usize, no: usize) -> usize {
    let mask = 0usize.wrapping_sub(take as usize);
    (yes & mask) | (no & !mask)
}

#[inline(always)]
fn choose_u32(take: bool, yes: u32, no: u32) -> u32 {
    let mask = 0u32.wrapping_sub(take as u32);
    (yes & mask) | (no & !mask)
}

extern "C" {
    #[allow(non_upper_case_globals)]
    static __fuel_remaining: u64;
}
#[inline]
fn fuel_left() -> u64 {
    unsafe { core::ptr::read_volatile(&__fuel_remaining) }
}

struct Pre {
    sparse_timing: bool,
    desired_span: u32,
    num_jobs: usize,
    num_machines: usize,
    job_ops: Vec<Vec<Vec<(usize, u32)>>>,
    job_nops: Vec<usize>,
    n_ops: usize,
    job_off: Vec<usize>,
    op_job: Vec<usize>,
    op_idx: Vec<usize>,
    n_products: usize,
    max_flex: usize,
    op_w: Vec<f64>,
    dur_pos: bool,
    dur_tab: Vec<u32>,
    elig_off: Vec<usize>,
    elig_flat: Vec<(usize, u32)>,
    common_route: bool,
}

impl Pre {
    fn build(challenge: &Challenge) -> Self {
        let num_jobs = challenge.num_jobs;
        let mut job_ops: Vec<Vec<Vec<(usize, u32)>>> = Vec::with_capacity(num_jobs);
        for (product, &count) in challenge.jobs_per_product.iter().enumerate() {
            let ops = &challenge.product_processing_times[product];
            for _ in 0..count {
                let mut this_job = Vec::with_capacity(ops.len());
                for op in ops.iter() {
                    let mut row = vec![u32::MAX; challenge.num_machines];
                    for (&m, &t) in op.iter() {
                        if m < challenge.num_machines { row[m] = t; }
                    }
                    let mut cands: Vec<(usize, u32)> = Vec::with_capacity(op.len());
                    for (m, &t) in row.iter().enumerate() {
                        if t != u32::MAX { cands.push((m, t)); }
                    }
                    this_job.push(cands);
                }
                job_ops.push(this_job);
            }
        }
        let job_nops: Vec<usize> = job_ops.iter().map(|j| j.len()).collect();
        let mut job_off = Vec::with_capacity(num_jobs);
        let mut op_job = Vec::new();
        let mut op_idx = Vec::new();
        let mut off = 0;
        for (j, &k) in job_nops.iter().enumerate() {
            job_off.push(off);
            for o in 0..k {
                op_job.push(j);
                op_idx.push(o);
            }
            off += k;
        }
        let max_flex = job_ops.iter().flat_map(|j| j.iter()).map(|o| o.len()).max().unwrap_or(1);
        let dur_pos = job_ops.iter().flat_map(|j| j.iter()).flat_map(|o| o.iter()).all(|&(_, t)| t >= 1);
        let mut op_w = Vec::with_capacity(off);
        for ops in job_ops.iter() {
            for op in ops.iter() {
                let s: u32 = op.iter().map(|&(_, t)| t).sum();
                let avg = s as f64 / op.len() as f64;
                let mn = op.iter().map(|&(_, t)| t).min().unwrap_or(0) as f64;
                op_w.push(avg * 0.7 + mn * 0.3);
            }
        }
        let nm = challenge.num_machines;
        let mut dur_tab = vec![u32::MAX; off * nm];
        for (j, ops) in job_ops.iter().enumerate() {
            for (oi, cands) in ops.iter().enumerate() {
                let oid = job_off[j] + oi;
                for &(m, t) in cands { dur_tab[oid * nm + m] = t; }
            }
        }
        let mut elig_off = Vec::with_capacity(off + 1);
        let mut elig_flat = Vec::new();
        for ops in &job_ops {
            for op in ops {
                elig_off.push(elig_flat.len());
                elig_flat.extend_from_slice(op);
            }
        }
        elig_off.push(elig_flat.len());
        let common_route = job_ops.iter().all(|jo| {
            jo.len() == job_ops[0].len()
                && jo.iter().zip(job_ops[0].iter()).all(|(a, b)| {
                    a.len() == b.len() && a.iter().zip(b.iter()).all(|(x, y)| x.0 == y.0)
                })
        });
        Pre {
            sparse_timing: false,
            desired_span: 0,
            num_jobs, num_machines: nm, job_ops, job_nops, elig_off, elig_flat, common_route,
            n_ops: off, job_off, op_job, op_idx, n_products: challenge.jobs_per_product.len(), max_flex,
            op_w, dur_pos, dur_tab,
        }
    }
    #[inline]
    fn op_id(&self, job: usize, oi: usize) -> usize { self.job_off[job] + oi }
    #[inline(always)]
    fn eligible(&self, o: usize) -> &[(usize, u32)] {
        unsafe {
            let a = *self.elig_off.get_unchecked(o);
            let b = *self.elig_off.get_unchecked(o + 1);
            self.elig_flat.get_unchecked(a..b)
        }
    }
    #[inline(always)]
    fn dur_on(&self, o: usize, m: usize) -> u32 {
        unsafe { *self.dur_tab.get_unchecked(o * self.num_machines + m) }
    }
}

#[inline]
fn earliest_end(time: u32, mach_avail: &[u32], op_times: &[(usize, u32)]) -> u32 {
    let mut e = u32::MAX;
    for &(m, pt) in op_times {
        let end = time.max(mach_avail[m]) + pt;
        if end < e { e = end; }
    }
    e
}

fn dispatch_construct(pre: &Pre, rule: u8, rng: Option<&mut SmallRng>, top_k: usize)
    -> (Vec<usize>, Vec<Vec<usize>>) {
    use rand::seq::SliceRandom;
    let n = pre.num_jobs;
    let nm = pre.num_machines;
    let mut job_next = vec![0usize; n];
    let mut job_ready = vec![0u32; n];
    let mut mach_avail = vec![0u32; nm];
    let mut op_machine = vec![0usize; pre.n_ops];
    let mut machine_seq: Vec<Vec<usize>> = vec![Vec::new(); nm];
    let mut rem_work = vec![0f64; n];
    for j in 0..n {
        for oi in 0..pre.job_nops[j] {
            rem_work[j] += pre.op_w[pre.op_id(j, oi)];
        }
    }
    let mut remaining: usize = pre.job_nops.iter().sum();
    let mut time = 0u32;
    let use_random = top_k > 1 && rng.is_some();
    let mut rng = rng;
    let flat = pre.max_flex == 1 && pre.dur_pos;
    let mut bucket: Vec<Vec<usize>> = if flat { vec![Vec::new(); nm] } else { Vec::new() };

    while remaining > 0 {
        let mut avail: Vec<usize> = (0..nm).filter(|&m| mach_avail[m] <= time).collect();
        if use_random { avail.shuffle(rng.as_mut().unwrap()); }
        if flat {
            for b in bucket.iter_mut() { b.clear(); }
            for j in 0..n {
                let oi = job_next[j];
                if oi < pre.job_nops[j] && job_ready[j] <= time {
                    let m = pre.job_ops[j][oi][0].0;
                    if m < nm { bucket[m].push(j); }
                }
            }
        }
        for &machine in &avail {
            let mut cands: Vec<(f64, usize, u32)> = Vec::new();
            if flat {
                for &j in bucket[machine].iter() {
                    let oi = job_next[j];
                    let pt = pre.job_ops[j][oi][0].1;
                    let rem_ops = pre.job_nops[j] - oi;
                    let pr = match rule {
                        0 => rem_work[j],
                        1 => rem_ops as f64,
                        2 => -1.0,
                        3 => -(pt as f64),
                        _ => pt as f64,
                    };
                    cands.push((pr, j, pt));
                }
            }
            for j in 0..(if flat { 0 } else { n }) {
                let oi = job_next[j];
                if oi >= pre.job_nops[j] { continue; }
                if job_ready[j] > time { continue; }
                let op = &pre.job_ops[j][oi];
                let Some(&(_, pt)) = op.iter().find(|&&(m, _)| m == machine) else { continue };
                let machine_end = time.max(mach_avail[machine]) + pt;
                if machine_end != earliest_end(time, &mach_avail, op) { continue; }
                let flex = op.len();
                let rem_ops = pre.job_nops[j] - oi;
                let pr = match rule {
                    0 => rem_work[j],
                    1 => rem_ops as f64,
                    2 => -(flex as f64),
                    3 => -(pt as f64),
                    _ => pt as f64,
                };
                cands.push((pr, j, pt));
            }
            if cands.is_empty() { continue; }
            let spt = pre.max_flex == 1;
            let (_, j, pt) = if use_random {
                if spt {
                    cands.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap()
                        .then(a.2.cmp(&b.2)).then(a.1.cmp(&b.1)));
                } else {
                    cands.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap().then(a.1.cmp(&b.1)));
                }
                let k = top_k.min(cands.len());
                cands[rng.as_mut().unwrap().gen_range(0..k)]
            } else if spt {
                *cands.iter().max_by(|a, b| a.0.partial_cmp(&b.0).unwrap()
                    .then(b.2.cmp(&a.2)).then(b.1.cmp(&a.1))).unwrap()
            } else {
                *cands.iter().max_by(|a, b| a.0.partial_cmp(&b.0).unwrap()
                    .then(b.1.cmp(&a.1))).unwrap()
            };
            let oi = job_next[j];
            let start = time.max(mach_avail[machine]);
            let end = start + pt;
            let oid = pre.op_id(j, oi);
            op_machine[oid] = machine;
            machine_seq[machine].push(oid);
            job_next[j] += 1;
            job_ready[j] = end;
            mach_avail[machine] = end;
            rem_work[j] -= pre.op_w[oid];
            if rem_work[j] < 0.0 { rem_work[j] = 0.0; }
            remaining -= 1;
        }
        if remaining == 0 { break; }
        let mut next: Option<u32> = None;
        for &t in mach_avail.iter() { if t > time { next = Some(next.map_or(t, |b| b.min(t))); } }
        for j in 0..n {
            if job_next[j] < pre.job_nops[j] && job_ready[j] > time {
                let t = job_ready[j]; next = Some(next.map_or(t, |b| b.min(t)));
            }
        }
        match next { Some(t) => time = t, None => break }
    }
    (op_machine, machine_seq)
}

fn kacem_construct(pre: &Pre, rng: Option<&mut SmallRng>) -> (Vec<usize>, Vec<Vec<usize>>) {
    let n = pre.num_jobs;
    let nm = pre.num_machines;
    let mut charge = vec![0u64; nm];
    let mut op_machine = vec![0usize; pre.n_ops];
    let mut order: Vec<(u32, usize)> = (0..pre.n_ops).map(|o| {
        let j = pre.op_job[o]; let oi = pre.op_idx[o];
        let mn = pre.job_ops[j][oi].iter().map(|&(_, t)| t).min().unwrap_or(0);
        (mn, o)
    }).collect();
    order.sort_unstable();
    let jitter = rng.is_some();
    let mut rng = rng;
    for &(_, o) in &order {
        let j = pre.op_job[o]; let oi = pre.op_idx[o];
        let mut best_k = pre.job_ops[j][oi][0].0;
        let mut best_p = pre.job_ops[j][oi][0].1;
        let mut best_c = u64::MAX;
        for &(k, p) in &pre.job_ops[j][oi] {
            let mut c = charge[k] + p as u64;
            if jitter { c += (rng.as_mut().unwrap().gen::<u8>() as u64) & 3; }
            if c < best_c { best_c = c; best_k = k; best_p = p; }
        }
        op_machine[o] = best_k;
        charge[best_k] += best_p as u64;
    }
    let mut job_next = vec![0usize; n];
    let mut job_ready = vec![0u32; n];
    let mut mach_avail = vec![0u32; nm];
    let mut machine_seq: Vec<Vec<usize>> = vec![Vec::new(); nm];
    let mut remaining: usize = pre.job_nops.iter().sum();
    let mut op_dur = vec![0u32; pre.n_ops];
    for o in 0..pre.n_ops {
        let j = pre.op_job[o]; let oi = pre.op_idx[o];
        let m = op_machine[o];
        op_dur[o] = pre.job_ops[j][oi].iter().find(|&&(mm, _)| mm == m).map(|&(_, t)| t).unwrap();
    }
    while remaining > 0 {
        let mut best_end = u32::MAX;
        let mut best_j = usize::MAX;
        for j in 0..n {
            let oi = job_next[j];
            if oi >= pre.job_nops[j] { continue; }
            let o = pre.op_id(j, oi);
            let m = op_machine[o];
            let end = job_ready[j].max(mach_avail[m]) + op_dur[o];
            if end < best_end || (end == best_end && j < best_j) { best_end = end; best_j = j; }
        }
        let j = best_j;
        let oi = job_next[j];
        let o = pre.op_id(j, oi);
        let m = op_machine[o];
        let start = job_ready[j].max(mach_avail[m]);
        let e = start + op_dur[o];
        machine_seq[m].push(o);
        job_next[j] += 1;
        job_ready[j] = e;
        mach_avail[m] = e;
        remaining -= 1;
    }
    (op_machine, machine_seq)
}

struct Graph<'a> {
    pre: &'a Pre,
    op_machine: Vec<usize>,
    op_dur: Vec<u32>,
    machine_seq: Vec<Vec<usize>>,
    heads: Vec<u32>,
    hend: Vec<u32>,
    qend: Vec<u32>,
    topo: Vec<usize>,
    mp: Vec<usize>,
    ms: Vec<usize>,
    mpos: Vec<usize>,
    indeg0: Vec<u8>,
    dur_pos: bool,
    js: Vec<u32>,
    nd: Vec<[u32; 8]>,
}

impl<'a> Graph<'a> {
    fn new(pre: &'a Pre, op_machine: Vec<usize>, machine_seq: Vec<Vec<usize>>) -> Self {
        let n = pre.n_ops;
        let mut op_dur = vec![0u32; n];
        for oid in 0..n {
            let j = pre.op_job[oid];
            let o = pre.op_idx[oid];
            let m = op_machine[oid];
            op_dur[oid] = pre.job_ops[j][o].iter().find(|&&(mm, _)| mm == m).map(|&(_, t)| t).unwrap_or(0);
        }
        let dur_pos = pre.dur_pos && op_dur.iter().all(|&d| d >= 1);
        let mut g = Graph {
            pre, op_machine, op_dur, machine_seq,
            heads: vec![0; n], hend: vec![0; n], qend: vec![0; n],
            topo: vec![0; n],
            mp: vec![usize::MAX; n], ms: vec![usize::MAX; n], mpos: vec![0; n],
            indeg0: vec![0; n], dur_pos,
            js: (0..n).map(|oid| {
                let j = pre.op_job[oid];
                if pre.op_idx[oid] + 1 < pre.job_nops[j] { (oid + 1) as u32 } else { u32::MAX }
            }).collect(),
            nd: vec![[0u32; 8]; n],
        };
        g.sync_arcs();
        g
    }

    fn reset(&mut self, op_machine: &[usize], machine_seq: &[Vec<usize>]) {
        self.op_machine.copy_from_slice(op_machine);
        let mut dur_pos = self.pre.dur_pos;
        for oid in 0..self.op_machine.len() {
            let j = self.pre.op_job[oid];
            let o = self.pre.op_idx[oid];
            let m = self.op_machine[oid];
            let d = self.pre.job_ops[j][o].iter().find(|&&(mm, _)| mm == m)
                .map(|&(_, t)| t).unwrap_or(0);
            if d == 0 { dur_pos = false; }
            self.op_dur[oid] = d;
        }
        self.dur_pos = dur_pos;
        for (dst, src) in self.machine_seq.iter_mut().zip(machine_seq.iter()) {
            dst.clear();
            dst.extend_from_slice(src);
        }
        self.sync_arcs();
    }

    fn sync_arcs(&mut self) {
        let n = self.pre.n_ops;
        self.mp.fill(usize::MAX);
        self.ms.fill(usize::MAX);
        let nm = self.machine_seq.len();
        for m in 0..nm {
            let len = self.machine_seq[m].len();
            for i in 0..len {
                let a = self.machine_seq[m][i];
                self.mpos[a] = i;
                if i + 1 < len {
                    let b = self.machine_seq[m][i + 1];
                    self.ms[a] = b;
                    self.mp[b] = a;
                }
            }
        }
        for oid in 0..n {
            let mut d = 0u8;
            if self.pre.op_idx[oid] > 0 { d += 1; }
            if self.mp[oid] != usize::MAX { d += 1; }
            self.indeg0[oid] = d;
        }
    }

    #[inline(always)]
    fn repair_span(&mut self, m: usize, from: usize, to: usize) {
        let len = self.machine_seq[m].len();
        for i in from..to {
            unsafe {
                let seq = self.machine_seq.get_unchecked(m);
                let o = *seq.get_unchecked(i);
                let pr = if i > 0 { *seq.get_unchecked(i - 1) } else { usize::MAX };
                let sc = if i + 1 < len { *seq.get_unchecked(i + 1) } else { usize::MAX };
                *self.mpos.get_unchecked_mut(o) = i;
                *self.mp.get_unchecked_mut(o) = pr;
                *self.ms.get_unchecked_mut(o) = sc;
                *self.indeg0.get_unchecked_mut(o) =
                    (*self.pre.op_idx.get_unchecked(o) > 0) as u8 + (i > 0) as u8;
            }
        }
    }

    #[inline(always)]
    fn repair_adjacent(&mut self, m: usize, p: usize) {
        let len = self.machine_seq[m].len();
        self.repair_span(m, p.saturating_sub(1), (p + 3).min(len));
    }

    #[inline]
    fn repair_removal(&mut self, machine: usize, removed: usize) {
        let end = self.machine_seq[machine].len();
        self.repair_span(machine, removed.saturating_sub(1), (removed + 1).min(end));
        for pos in removed + 1..end {
            let op = self.machine_seq[machine][pos];
            self.mpos[op] = pos;
        }
    }

    #[inline]
    fn repair_insertion(&mut self, machine: usize, inserted: usize) {
        let end = self.machine_seq[machine].len();
        self.repair_span(machine, inserted.saturating_sub(1), (inserted + 2).min(end));
        for pos in inserted + 2..end {
            let op = self.machine_seq[machine][pos];
            self.mpos[op] = pos;
        }
    }

    fn repair_machine(&mut self, m: usize) {
        let len = self.machine_seq[m].len();
        self.repair_span(m, 0, len);
    }

    #[inline(always)]
    fn hd(&self, o: usize) -> u32 { unsafe { *self.heads.get_unchecked(o) } }
    #[inline(always)]
    fn he(&self, o: usize) -> u32 { unsafe { *self.hend.get_unchecked(o) } }
    #[inline(always)]
    fn qe(&self, o: usize) -> u32 { unsafe { *self.qend.get_unchecked(o) } }
    #[inline(always)]
    fn du(&self, o: usize) -> u32 { unsafe { *self.op_dur.get_unchecked(o) } }
    #[inline(always)]
    fn oidx(&self, o: usize) -> usize { unsafe { *self.pre.op_idx.get_unchecked(o) } }
    #[inline(always)]
    fn ojob(&self, o: usize) -> usize { unsafe { *self.pre.op_job.get_unchecked(o) } }
    #[inline(always)]
    fn jnops(&self, j: usize) -> usize { unsafe { *self.pre.job_nops.get_unchecked(j) } }

    fn eval(&mut self) -> Option<u32> {
        let n = self.pre.n_ops;
        const NONE: u32 = u32::MAX;
        {
            let nd = &mut self.nd;
            for o in 0..n {
                let ms = self.ms[o];
                nd[o] = [0, self.op_dur[o], self.js[o], if ms == usize::MAX { NONE } else { ms as u32 }, self.indeg0[o] as u32, 0, 0, 0];
            }
        }
        let mut tl = 0usize;
        for &oid in self.pre.job_off.iter() {
            if self.nd[oid][4] == 0 { self.topo[tl] = oid; tl += 1; }
        }
        let mut qi = 0;
        let mut makespan = 0u32;
        while qi < tl {
            let u = self.topo[qi]; qi += 1;
            let ru = self.nd[u];
            let end_u = ru[0] + ru[1];
            self.nd[u][6] = end_u;
            if end_u > makespan { makespan = end_u; }
            let js = ru[2];
            if js != NONE {
                let js = js as usize;
                let r = &mut self.nd[js];
                if end_u > r[0] { r[0] = end_u; }
                r[4] -= 1;
                if r[4] == 0 { self.topo[tl] = js; tl += 1; }
            }
            let mu = ru[3];
            if mu != NONE {
                let mu = mu as usize;
                let r = &mut self.nd[mu];
                if end_u > r[0] { r[0] = end_u; }
                r[4] -= 1;
                if r[4] == 0 { self.topo[tl] = mu; tl += 1; }
            }
        }
        if tl != n { return None; }
        for idx in (0..tl).rev() {
            let u = self.topo[idx];
            let ru = self.nd[u];
            let mut t = 0u32;
            if ru[2] != NONE { t = t.max(self.nd[ru[2] as usize][5]); }
            if ru[3] != NONE { t = t.max(self.nd[ru[3] as usize][5]); }
            self.nd[u][5] = t + ru[1];
        }
        for o in 0..n {
            let r = self.nd[o];
            self.heads[o] = r[0];
            self.hend[o] = r[6];
            self.qend[o] = r[5];
        }
        Some(makespan)
    }

    fn to_solution(&self) -> Solution {
        let mut job_schedule: Vec<Vec<(usize, u32)>> =
            self.pre.job_nops.iter().map(|&k| Vec::with_capacity(k)).collect();
        for oid in 0..self.pre.n_ops {
            let j = self.pre.op_job[oid];
            job_schedule[j].push((self.op_machine[oid], self.heads[oid]));
        }
        Solution { job_schedule }
    }
}

fn swap_estimate(g: &Graph, m: usize, p: usize) -> u32 {
    let seq = &g.machine_seq[m];
    let a = seq[p];
    let b = seq[p + 1];
    let comp = |o: usize| g.he(o);
    let tailc = |o: usize| g.qe(o);
    let jp_comp = |o: usize| -> u32 { if g.oidx(o) > 0 { comp(o - 1) } else { 0 } };
    let js_tail = |o: usize| -> u32 {
        let j = g.ojob(o);
        if g.oidx(o) + 1 < g.jnops(j) { tailc(o + 1) } else { 0 }
    };
    let pm_comp = if p > 0 { comp(seq[p - 1]) } else { 0 };
    let sm_tail = if p + 2 < seq.len() { tailc(seq[p + 2]) } else { 0 };
    let h_b = jp_comp(b).max(pm_comp);
    let h_a = jp_comp(a).max(h_b + g.du(b));
    let t_a = js_tail(a).max(sm_tail);
    let t_b = js_tail(b).max(g.du(a) + t_a);
    (h_a + g.du(a) + t_a).max(h_b + g.du(b) + t_b)
}

fn insert_pos(g: &Graph, mt: usize, o: usize) -> usize {
    let ho = g.heads[o];
    let seq = &g.machine_seq[mt];
    for (i, &x) in seq.iter().enumerate() {
        if g.heads[x] > ho { return i; }
    }
    seq.len()
}

struct Snap {
    off: Vec<usize>,
    he: Vec<u32>,
    qe: Vec<u32>,
    gap: Vec<u32>,
}

impl Snap {
    fn new(n_ops: usize, nm: usize) -> Snap {
        Snap { off: vec![0; nm + 1], he: vec![0; n_ops + nm], qe: vec![0; n_ops + nm], gap: vec![0; nm] }
    }

    #[inline(always)]
    fn fill(&mut self, g: &Graph, critical: Option<(u32, &mut Vec<(usize, usize)>)>) {
        match critical {
            Some((makespan, moves)) => self.fill_rows::<true>(g, makespan, moves),
            None => self.fill_rows::<false>(g, 0, &mut Vec::new()),
        }
    }

    #[inline(always)]
    fn fill_rows<const FULL: bool>(&mut self, g: &Graph, makespan: u32, moves: &mut Vec<(usize, usize)>) {
        if FULL {
            moves.clear();
            moves.reserve(g.pre.n_ops + 4);
        }
        let dst = moves.as_mut_ptr();
        let mut count = 0;
        let mut off = 0;
        for (machine, seq) in g.machine_seq.iter().enumerate() {
            unsafe {
                *self.off.get_unchecked_mut(machine) = off;
                *self.he.get_unchecked_mut(off) = 0;
                let mut prev_end = 0;
                let mut gap = u32::MAX;
                let mut start = 0;
                let mut run = 0;
                for (pos, &op) in seq.iter().enumerate() {
                    let he = g.he(op);
                    let qe = g.qe(op);
                    *self.he.get_unchecked_mut(off + pos + 1) = he;
                    *self.qe.get_unchecked_mut(off + pos) = qe;
                    gap = gap.min(prev_end + qe);
                    if FULL {
                        let head = g.hd(op);
                        let critical = head + qe == makespan;
                        let link = critical & (run > 0) & (head == prev_end);
                        n5_close(machine, start, run, !link, dst, &mut count);
                        start = choose_usize(link, start, pos);
                        run = choose_usize(link, run + 1, critical as usize);
                    }
                    prev_end = he;
                }
                if FULL {
                    n5_close(machine, start, run, true, dst, &mut count);
                }
                *self.qe.get_unchecked_mut(off + seq.len()) = 0;
                *self.gap.get_unchecked_mut(machine) = gap.min(prev_end);
            }
            off += seq.len() + 1;
        }
        self.off[g.machine_seq.len()] = off;
        if FULL {
            // Each emitted pair consumes an adjacent edge of a critical block.
            unsafe { moves.set_len(count); }
        }
    }

    #[inline(always)]
    fn machine(&self, k: usize) -> (&[u32], &[u32]) {
        unsafe {
            let a = *self.off.get_unchecked(k);
            let b = *self.off.get_unchecked(k + 1);
            (self.he.get_unchecked(a + 1..b), self.qe.get_unchecked(a..b - 1))
        }
    }

    #[inline(always)]
    fn insertion(&self, k: usize) -> (&[u32], &[u32]) {
        unsafe {
            let a = *self.off.get_unchecked(k);
            let b = *self.off.get_unchecked(k + 1);
            (self.he.get_unchecked(a..b), self.qe.get_unchecked(a..b))
        }
    }
}

#[inline(always)]
fn job_pred_end(g: &Graph, o: usize) -> u32 {
    g.he(o.saturating_sub(1)) & 0u32.wrapping_sub((g.oidx(o) > 0) as u32)
}

#[inline(always)]
fn job_succ_tail(g: &Graph, o: usize) -> u32 {
    g.qe((o + 1).min(g.pre.n_ops - 1)) & 0u32.wrapping_sub((g.oidx(o) + 1 < g.jnops(g.ojob(o))) as u32)
}

#[inline(always)]
fn is_tabu_op(tabu_hi: &[usize], re_exp: &[usize], o: usize, it: usize) -> bool {
    unsafe { (*tabu_hi.get_unchecked(o) > it) & (*re_exp.get_unchecked(o) > it) }
}

fn best_machine_move_mg(
    g: &Graph, snap: &Snap, path: &[usize], best_real: u32,
    re_exp: &[usize], it: usize,
    tabu_hi: &[usize], sweep_cap: usize,
) -> Option<(usize, usize, usize, u32)> {
    let (mut bv, mut bk, mut bp, mut bl) = (0usize, 0usize, 0usize, u32::MAX);
    let mut seen = 0usize;
    for &v in path {
        let elig = g.pre.eligible(v);
        if elig.len() < 2 { continue; }
        seen += 1;
        if seen > sweep_cap { break; }
        let m_cur = unsafe { *g.op_machine.get_unchecked(v) };
        let rpj = job_pred_end(g, v);
        let qsj = job_succ_tail(g, v);
        let tabu = is_tabu_op(tabu_hi, re_exp, v, it);
        for &(k, pk) in elig {
            if k == m_cur { continue; }
            let ceiling = if tabu { bl.min(best_real) } else { bl };
            if (rpj + pk + qsj >= ceiling) | (pk + unsafe { *snap.gap.get_unchecked(k) } >= ceiling) { continue; }
            let (he_s, qe_s) = snap.machine(k);
            let left = he_s.partition_point(|&h| h <= rpj);
            let right = qe_s.partition_point(|&q| q > qsj);
            if left > right { continue; }
            let (pe_s, qc_s) = snap.insertion(k);
            for pos in left..right + 1 {
                let hv = unsafe { *pe_s.get_unchecked(pos) }.max(rpj);
                let tv = unsafe { *qc_s.get_unchecked(pos) }.max(qsj);
                let l = hv + pk + tv;
                let take = (!tabu | (l < best_real)) & (l < bl);
                bv = choose_usize(take, v, bv);
                bk = choose_usize(take, k, bk);
                bp = choose_usize(take, pos, bp);
                bl = choose_u32(take, l, bl);
            }
        }
    }
    if bl == u32::MAX { None } else { Some((bv, bk, bp, bl)) }
}

fn best_machine_swap_mg(
    g: &Graph, snap: &Snap, path: &[usize], best_real: u32,
    re_exp: &[usize], it: usize,
    tabu_hi: &[usize], sweep_cap: usize,
) -> Option<(usize, usize, u32)> {
    let (mut bv, mut bu, mut bl) = (0usize, 0usize, u32::MAX);
    let mut seen = 0usize;
    for &v in path {
        let elig_v = g.pre.eligible(v);
        if elig_v.len() < 2 { continue; }
        seen += 1;
        if seen > sweep_cap { break; }
        let mv = unsafe { *g.op_machine.get_unchecked(v) };
        let pv = unsafe { *g.mpos.get_unchecked(v) };
        let rpv = job_pred_end(g, v);
        let qsv = job_succ_tail(g, v);
        let v_tabu = is_tabu_op(tabu_hi, re_exp, v, it);
        let (pe_mv, qc_mv) = snap.insertion(mv);
        let hu_base = unsafe { *pe_mv.get_unchecked(pv) };
        let tu_base = unsafe { *qc_mv.get_unchecked(pv + 1) };
        for &(k, pvk) in elig_v {
            if k == mv { continue; }
            if rpv + pvk + qsv >= bl { continue; }
            let seq = unsafe { g.machine_seq.get_unchecked(k) };
            let len = seq.len();
            if len == 0 { continue; }
            let (he_s, qe_s) = snap.machine(k);
            let left = he_s.partition_point(|&h| h <= rpv);
            let right = qe_s.partition_point(|&q| q > qsv);
            if left > right { continue; }
            let hi = right.min(len - 1);
            let (pe_s, qc_s) = snap.insertion(k);
            for pos in left..hi + 1 {
                let u = unsafe { *seq.get_unchecked(pos) };
                let hv = unsafe { *pe_s.get_unchecked(pos) }.max(rpv);
                let tv = unsafe { *qc_s.get_unchecked(pos + 1) }.max(qsv);
                let l_v = hv + pvk + tv;
                if l_v >= bl { continue; }
                let pumv = g.pre.dur_on(u, mv);
                if pumv == u32::MAX { continue; }
                if hu_base + pumv + tu_base >= bl { continue; }
                let l_u = hu_base.max(job_pred_end(g, u)) + pumv + tu_base.max(job_succ_tail(g, u));
                let l = l_v.max(l_u);
                if l >= bl { continue; }
                let take = !(v_tabu | is_tabu_op(tabu_hi, re_exp, u, it)) | (l < best_real);
                bv = choose_usize(take, v, bv);
                bu = choose_usize(take, u, bu);
                bl = choose_u32(take, l, bl);
            }
        }
    }
    if bl == u32::MAX { None } else { Some((bv, bu, bl)) }
}

fn critical_path_with_order(g: &Graph, makespan: u32, path: &mut Vec<usize>, prefer_job: bool) {
    let n = g.pre.n_ops;
    let crit = |o: usize| g.hd(o) + g.qe(o) == makespan;
    let mut start = usize::MAX;
    if g.dur_pos {
        for &o in g.pre.job_off.iter() {
            if crit(o) && g.hd(o) == 0 { start = o; break; }
        }
    } else {
        for o in 0..n {
            if crit(o) && g.heads[o] == 0 { start = o; break; }
        }
    }
    if start == usize::MAX {
        let mut best = u32::MAX;
        for o in 0..n { if crit(o) && g.heads[o] < best { best = g.heads[o]; start = o; } }
    }
    path.clear();
    let mut cur = start;
    loop {
        path.push(cur);
        let end = g.he(cur);
        let mut next = usize::MAX;
        if prefer_job && g.js[cur] != u32::MAX {
            let job = g.js[cur] as usize;
            if crit(job) && g.hd(job) == end {
                cur = job;
                continue;
            }
        }
        let msc = unsafe { *g.ms.get_unchecked(cur) };
        if msc != usize::MAX {
            let v = msc;
            if crit(v) && g.hd(v) == end { next = v; }
        }
        if next == usize::MAX {
            if g.oidx(cur) + 1 < g.jnops(g.ojob(cur)) {
                let v = cur + 1;
                if crit(v) && g.hd(v) == end { next = v; }
            }
        }
        if next == usize::MAX { break; }
        cur = next;
    }
}
fn critical_path(g: &Graph, makespan: u32, path: &mut Vec<usize>) {
    critical_path_with_order(g, makespan, path, false);
}

#[inline(always)]
fn n5_close(m: usize, start: usize, run: usize, close: bool, dst: *mut (usize, usize), count: &mut usize) {
    unsafe {
        dst.add(*count).write((m, start));
        *count += (close & (run >= 2)) as usize;
        dst.add(*count).write((m, start.wrapping_add(run).wrapping_sub(2)));
        *count += (close & (run >= 3)) as usize;
    }
}

fn n5_moves(g: &Graph, path: &[usize], moves: &mut Vec<(usize, usize)>, blk: &mut Vec<(u32, u32)>) {
    blk.clear();
    moves.clear();
    let mut s0 = 0usize;
    for i in 1..path.len() {
        let o = unsafe { *path.get_unchecked(i) };
        let prev = unsafe { *path.get_unchecked(i - 1) };
        if !(unsafe { *g.op_machine.get_unchecked(o) == *g.op_machine.get_unchecked(prev) } && unsafe { *g.mpos.get_unchecked(o) == *g.mpos.get_unchecked(prev) + 1 }) {
            blk.push((s0 as u32, i as u32));
            s0 = i;
        }
    }
    if !path.is_empty() { blk.push((s0 as u32, path.len() as u32)); }

    let nb = blk.len();
    for bi in 0..nb {
        let bs = blk[bi].0 as usize;
        let be = blk[bi].1 as usize;
        if be - bs < 2 { continue; }
        let m = g.op_machine[path[bs]];
        if bi != 0 {
            moves.push((m, g.mpos[path[bs]]));
        }
        if bi != nb - 1 {
            let p = g.mpos[path[be - 2]];
            if !(bi != 0 && p == g.mpos[path[bs]]) { moves.push((m, p)); }
        }
    }
}

#[inline]
fn sweep_cap(pre: &Pre) -> usize {
    debug_assert!(pre.max_flex > 1);
    if pre.n_products >= 27 { 60 } else { 80 }
}

#[inline]
fn patience(pre: &Pre) -> usize {
    debug_assert!(pre.max_flex > 1);
    if !pre.common_route { 300_000 }
    else { 3_000 }
}

type HGraph = hybrid_engine::graph::Graph;
type HModel = hybrid_engine::model::Model;

fn mirror_load(hg: &mut HGraph, hm: &HModel, g: &Graph) -> bool {
    let mut sched: Vec<Vec<(usize, u32)>> = g.pre.job_nops.iter().map(|&k| vec![(0usize, 0u32); k]).collect();
    for m in 0..g.machine_seq.len() {
        for (i, &o) in g.machine_seq[m].iter().enumerate() {
            let j = g.pre.op_job[o];
            let k = g.pre.op_idx[o];
            sched[j][k] = (m, i as u32);
        }
    }
    hg.load_schedule(hm, &sched)
}

#[inline(always)]
fn mirror_eval(g: &mut Graph, hg: &mut HGraph) -> Option<u32> {
    let mk = hg.evaluate_tracked_js()?;
    hg.compute_tails_tracked_js();
    if hg.chg_full {
        let n = g.pre.n_ops;
        for o in 0..n {
            unsafe {
                let h = *hg.head.get_unchecked(o);
                *g.heads.get_unchecked_mut(o) = h;
                *g.hend.get_unchecked_mut(o) = h + *hg.dur.get_unchecked(o);
                *g.qend.get_unchecked_mut(o) = *hg.qend.get_unchecked(o);
            }
        }
    } else {
        for i in 0..hg.chg_n {
            unsafe {
                let o = *hg.chg.get_unchecked(i) as usize;
                let h = *hg.head.get_unchecked(o);
                *g.heads.get_unchecked_mut(o) = h;
                *g.hend.get_unchecked_mut(o) = h + *hg.dur.get_unchecked(o);
                *g.qend.get_unchecked_mut(o) = *hg.qend.get_unchecked(o);
            }
        }
    }
    hg.chg_n = 0;
    hg.chg_full = false;
    Some(mk)
}

// Try both directions at each critical block boundary. The current job
// predecessor and successor paths provide a cheap estimate of the new order.
fn best_block_insertion(
    g: &Graph,
    moves: &[(usize, usize)],
    swap_tabu: &HashMap<(usize, usize), usize>,
    it: usize,
    incumbent: u32,
    mut ceiling: u32,
) -> Option<(usize, usize, usize)> {
    let mut best = None;
    for &(machine, pos) in moves {
        let sequence = &g.machine_seq[machine];
        for forward in [true, false] {
            let from = if forward { pos } else { pos + 1 };
            let op = sequence[from];
            let room = if forward { sequence.len() - 1 - from } else { from };
            for distance in 2..=room.min(7) {
                let to = if forward { from + distance } else { from - distance };
                let other = sequence[to];
                let lo = from.min(to);
                let hi = from.max(to);
                if (forward && g.hd(other) >= g.hd(op) + g.qe(op))
                    || (!forward && g.he(other) <= job_pred_end(g, op)) {
                    break;
                }
                let mut finish = lo.checked_sub(1).map_or(0, |k| g.he(sequence[k]));
                let mut estimate = 0;
                for i in lo..=hi {
                    let v = if i == to { op } else if forward { sequence[i + 1] } else { sequence[i - 1] };
                    finish = finish.max(job_pred_end(g, v)) + g.du(v);
                    estimate = estimate.max(finish + job_succ_tail(g, v));
                }
                if hi + 1 < sequence.len() {
                    estimate = estimate.max(finish + g.qe(sequence[hi + 1]));
                }
                let pair = (op.min(other), op.max(other));
                let allowed = estimate < incumbent || swap_tabu.get(&pair).map_or(true, |&end| end <= it);
                if allowed && estimate < ceiling {
                    ceiling = estimate;
                    best = Some((machine, from, to));
                }
            }
        }
    }
    best
}

fn tabu_run(
    g: &mut Graph, max_iter: usize, tenure: usize,
    full: bool, max_kicks: usize, fuel_floor: u64, rng: &mut SmallRng,
    hm: &HModel, use_gap: bool, abandon_above: u32, seed: &[u8; 32],
) -> Option<u32> {
    let fshift: u32 = 4;
    let mut cur_real = g.eval()?;
    let mut hg = HGraph::new(hm);
    let mut inc = mirror_load(&mut hg, hm, g);
    if inc {
        match mirror_eval(g, &mut hg) { Some(mk) => { debug_assert_eq!(mk, cur_real); cur_real = mk; } None => { inc = false; } }
        if !inc { cur_real = g.eval()?; }
    }
    let mut best_om: Vec<usize> = g.op_machine.clone();
    let mut best_ms: Vec<Vec<usize>> = g.machine_seq.clone();
    let mut best_real = cur_real;
    let mut re_exp: Vec<usize> = vec![0; g.pre.n_ops];
    let mut swap_tabu: HashMap<(usize, usize), usize> =
        HashMap::with_hasher(seeded_hasher(seed));
    let mut tabu_hi: Vec<usize> = vec![0; g.pre.n_ops];
    let mut freq: Vec<u32> = vec![0; g.pre.n_ops];
    let mut no_improve = 0usize;
    let mut kick_failed = false;
    let max_no_improve = if max_kicks > 0 { patience(g.pre) } else { 8 * tenure + 400 };
    let sweep_cap = sweep_cap(g.pre);
    let mut kicks_left = max_kicks;
    let n_ops = g.pre.n_ops;
    let mut snap = Snap::new(n_ops, g.machine_seq.len());
    let mut path: Vec<usize> = Vec::with_capacity(n_ops);
    let mut moves: Vec<(usize, usize)> = Vec::with_capacity(n_ops);
    let mut blk: Vec<(u32, u32)> = Vec::with_capacity(n_ops);

    for it in 0..max_iter {
        if use_gap && it == 15_000 && best_real > abandon_above { break; }
        if fuel_left() <= fuel_floor { break; }
        let ten = tenure + (no_improve >> 7).min(tenure * 2);
        snap.fill(g, full.then_some((cur_real, &mut moves)));
        critical_path_with_order(g, cur_real, &mut path, full && no_improve > 700 && it % 8 == 0);
        if path.len() < 2 { break; }
        if !full { n5_moves(g, &path, &mut moves, &mut blk); }
        if moves.is_empty() { break; }

        let mut best_pos = (0usize, 0usize);
        let mut best_est = INF;
        let mut best_pair = (0usize, 0usize);
        let mut fb_pos = (0usize, 0usize);
        let mut fb_est = INF;
        let mut fb_pair = (0usize, 0usize);
        for &(m, p) in &moves {
            let seq = unsafe { g.machine_seq.get_unchecked(m) };
            let a = unsafe { *seq.get_unchecked(p) };
            let b = unsafe { *seq.get_unchecked(p + 1) };
            let pair = (a.min(b), a.max(b));
            let est = swap_estimate(g, m, p);
            let is_tabu = if unsafe { (*tabu_hi.get_unchecked(a) <= it) | (*tabu_hi.get_unchecked(b) <= it) } { false }
                          else { swap_tabu.get(&pair).map_or(false, |&exp| exp > it) };
            debug_assert_eq!(is_tabu, swap_tabu.get(&pair).map_or(false, |&exp| exp > it));
            let take = (!is_tabu | (est < best_real)) & (est < best_est);
            best_est = choose_u32(take, est, best_est);
            best_pos.0 = choose_usize(take, m, best_pos.0);
            best_pos.1 = choose_usize(take, p, best_pos.1);
            best_pair.0 = choose_usize(take, pair.0, best_pair.0);
            best_pair.1 = choose_usize(take, pair.1, best_pair.1);
            let take_fb = est < fb_est;
            fb_est = choose_u32(take_fb, est, fb_est);
            fb_pos.0 = choose_usize(take_fb, m, fb_pos.0);
            fb_pos.1 = choose_usize(take_fb, p, fb_pos.1);
            fb_pair.0 = choose_usize(take_fb, pair.0, fb_pair.0);
            fb_pair.1 = choose_usize(take_fb, pair.1, fb_pair.1);
        }
        let mut best_swap = (best_est < INF).then_some(best_pos);
        let fb_swap = (fb_est < INF).then_some(fb_pos);
        let mm = best_machine_move_mg(g, &snap, &path, best_real, &re_exp, it, &tabu_hi, sweep_cap);
        let mm_l = mm.map_or(INF, |(_, _, _, l)| l);

        let xs = if best_est >= cur_real && mm_l >= cur_real {
            best_machine_swap_mg(g, &snap, &path, best_real, &re_exp, it, &tabu_hi, sweep_cap)
        } else { None };
        let xs_l = xs.map_or(INF, |(_, _, l)| l);

        if best_swap.is_none() && mm.is_none() && xs.is_none() {
            if let Some((m, p)) = fb_swap {
                best_swap = Some((m, p));
                best_est = fb_est;
                best_pair = fb_pair;
            } else {
                break;
            }
        }
        let insertion = if full && no_improve > 300 && it % 8 == 0
            && cur_real <= best_est.min(mm_l).min(xs_l)
        {
            best_block_insertion(g, &moves, &swap_tabu, it, best_real, best_est.min(mm_l))
        } else {
            None
        };
        let mut insertion_revert = None;
        let mut mg_revert: Option<(usize, usize, usize, u32)> = None;
        let mut swap_revert: Option<(usize, usize)> = None;
        let mut xs_revert: Option<(usize, usize, usize, u32, usize, usize, usize, u32)> = None;
        let mut xs_hg: Option<((u32, usize, u32), (u32, usize, u32))> = None;
        let mut hg_old: (u32, usize, u32) = (0, 0, 0);
        if let Some((m, from, to)) = insertion {
            let op = g.machine_seq[m][from];
            let other = g.machine_seq[m][to];
            let lo = from.min(to);
            let hi = from.max(to);
            g.machine_seq[m].remove(from);
            g.machine_seq[m].insert(to, op);
            g.repair_span(m, lo.saturating_sub(1), (hi + 2).min(g.machine_seq[m].len()));
            if inc { hg.relocate_within(op, to); }
            swap_tabu.insert((op.min(other), op.max(other)), it + ten);
            tabu_hi[op] = tabu_hi[op].max(it + ten);
            tabu_hi[other] = tabu_hi[other].max(it + ten);
            insertion_revert = Some((m, from, to, op));
        } else if xs_l < cur_real {
            let (v, u, _) = xs.unwrap();
            let mv = g.op_machine[v];
            let k = g.op_machine[u];
            debug_assert_ne!(mv, k);
            debug_assert_eq!(Some(g.mpos[v]), g.machine_seq[mv].iter().position(|&x| x == v));
            debug_assert_eq!(Some(g.mpos[u]), g.machine_seq[k].iter().position(|&x| x == u));
            let pv = g.mpos[v];
            let pu = g.mpos[u];
            let dv_old = g.op_dur[v];
            let du_old = g.op_dur[u];
            let dv_new = g.pre.dur_on(v, k);
            let du_new = g.pre.dur_on(u, mv);
            g.machine_seq[mv].remove(pv);
            g.machine_seq[k].remove(pu);
            g.machine_seq[k].insert(pu, v);
            g.machine_seq[mv].insert(pv, u);
            g.op_machine[v] = k;
            g.op_dur[v] = dv_new;
            g.op_machine[u] = mv;
            g.op_dur[u] = du_new;
            g.repair_machine(mv);
            g.repair_machine(k);
            if inc {
                let t1 = hg.reassign_at(v, k as u32, pu, dv_new);
                let t2 = hg.reassign_at(u, mv as u32, pv, du_new);
                xs_hg = Some((t1, t2));
            }
            let ten_v = ten + ((freq[v] >> fshift) as usize).min(ten);
            let ten_u = ten + ((freq[u] >> fshift) as usize).min(ten);
            re_exp[v] = it + ten_v;
            re_exp[u] = it + ten_u;
            freq[v] += 1;
            freq[u] += 1;
            if it + ten_v > tabu_hi[v] { tabu_hi[v] = it + ten_v; }
            if it + ten_u > tabu_hi[u] { tabu_hi[u] = it + ten_u; }
            xs_revert = Some((v, mv, pv, dv_old, u, k, pu, du_old));
        } else if mm_l < best_est {
            let (v, k, pos, _) = mm.unwrap();
            let m_old = g.op_machine[v];
            debug_assert_eq!(Some(g.mpos[v]), g.machine_seq[m_old].iter().position(|&x| x == v));
            let p_old = g.mpos[v];
            let old_dur = g.op_dur[v];
            let dt = g.pre.dur_on(v, k);
            g.machine_seq[m_old].remove(p_old);
            g.op_machine[v] = k;
            g.op_dur[v] = dt;
            g.machine_seq[k].insert(pos, v);
            g.repair_removal(m_old, p_old);
            g.repair_insertion(k, pos);
            if inc { hg_old = hg.reassign_at(v, k as u32, pos, dt); }
            let ten_v = ten + ((freq[v] >> fshift) as usize).min(ten);
            re_exp[v] = it + ten_v;
            freq[v] += 1;
            if it + ten_v > tabu_hi[v] { tabu_hi[v] = it + ten_v; }
            mg_revert = Some((v, m_old, p_old, old_dur));
        } else if let Some((m, p)) = best_swap {
            g.machine_seq[m].swap(p, p + 1);
            g.repair_adjacent(m, p);
            if inc { hg.swap_adjacent(best_pair.0 as u32, best_pair.1 as u32); }
            let ten_a = ten + ((freq[best_pair.0] >> fshift) as usize).min(ten);
            let ten_b = ten + ((freq[best_pair.1] >> fshift) as usize).min(ten);
            swap_tabu.insert(best_pair, it + ten_a.max(ten_b));
            freq[best_pair.0] += 1;
            freq[best_pair.1] += 1;
            if it + ten_a > tabu_hi[best_pair.0] { tabu_hi[best_pair.0] = it + ten_a; }
            if it + ten_b > tabu_hi[best_pair.1] { tabu_hi[best_pair.1] = it + ten_b; }
            swap_revert = Some((m, p));
        } else {
            break;
        }
        let ev = if inc { mirror_eval(g, &mut hg) } else { g.eval() };
        if inc {
            if let Some((v, _, _, _)) = mg_revert { g.hend[v] = g.heads[v] + g.op_dur[v]; }
            if let Some((v, _, _, _, u, _, _, _)) = xs_revert {
                g.hend[v] = g.heads[v] + g.op_dur[v];
                g.hend[u] = g.heads[u] + g.op_dur[u];
            }
        }
        cur_real = match ev {
            Some(r) => r,
            None => {
                if let Some((m, from, to, op)) = insertion_revert {
                    let lo = from.min(to);
                    let hi = from.max(to);
                    g.machine_seq[m].remove(to);
                    g.machine_seq[m].insert(from, op);
                    g.repair_span(m, lo.saturating_sub(1), (hi + 2).min(g.machine_seq[m].len()));
                    if inc { hg.relocate_within(op, from); }
                } else if let Some((v, mv, pv, dv_old, u, k, pu, du_old)) = xs_revert {
                    debug_assert_eq!(g.machine_seq[mv][pv], u);
                    debug_assert_eq!(g.machine_seq[k][pu], v);
                    g.machine_seq[mv].remove(pv);
                    g.machine_seq[k].remove(pu);
                    g.machine_seq[k].insert(pu, u);
                    g.machine_seq[mv].insert(pv, v);
                    g.op_machine[v] = mv;
                    g.op_dur[v] = dv_old;
                    g.op_machine[u] = k;
                    g.op_dur[u] = du_old;
                    g.repair_machine(mv);
                    g.repair_machine(k);
                    if inc { if let Some((t1, t2)) = xs_hg { hg.undo_reassign(u, t2); hg.undo_reassign(v, t1); } }
                } else if let Some((v, m_old, p_old, old_dur)) = mg_revert {
                    let k = g.op_machine[v];
                    debug_assert_eq!(Some(g.mpos[v]), g.machine_seq[k].iter().position(|&x| x == v));
                    let pn = g.mpos[v];
                    g.machine_seq[k].remove(pn);
                    g.op_machine[v] = m_old;
                    g.op_dur[v] = old_dur;
                    g.machine_seq[m_old].insert(p_old, v);
                    g.repair_removal(k, pn);
                    g.repair_insertion(m_old, p_old);
                    if inc { hg.undo_reassign(v, hg_old); }
                } else if let Some((m, p)) = swap_revert {
                    let a = g.machine_seq[m][p]; let b = g.machine_seq[m][p + 1];
                    g.machine_seq[m].swap(p, p + 1);
                    g.repair_adjacent(m, p);
                    if inc { hg.swap_adjacent(a as u32, b as u32); }
                }
                let ev2 = if inc { mirror_eval(g, &mut hg) } else { g.eval() };
                if inc {
                    if let Some((v, _, _, _)) = mg_revert { g.hend[v] = g.heads[v] + g.op_dur[v]; }
                    if let Some((v, _, _, _, u, _, _, _)) = xs_revert {
                        g.hend[v] = g.heads[v] + g.op_dur[v];
                        g.hend[u] = g.heads[u] + g.op_dur[u];
                    }
                }
                match ev2 { Some(r) => r, None => break }
            }
        };
        if cur_real < best_real {
            best_real = cur_real;
            best_om.copy_from_slice(&g.op_machine);
            for (dst, src) in best_ms.iter_mut().zip(g.machine_seq.iter()) {
                dst.clear();
                dst.extend_from_slice(src);
            }
            no_improve = 0;
            kick_failed = false;
        } else {
            no_improve += 1;
            if no_improve >= max_no_improve {
                if kicks_left == 0 || kick_failed {
                    break;
                }
                g.reset(&best_om, &best_ms);
                kick_critical(g, 3 + (max_kicks - kicks_left), rng, &mut path, &mut moves);
                if inc { inc = mirror_load(&mut hg, hm, g); }
                cur_real = match if inc { mirror_eval(g, &mut hg) } else { g.eval() } { Some(r) => r, None => break };
                re_exp.fill(0);
                swap_tabu.clear();
                for h in tabu_hi.iter_mut() { *h = 0; }
                no_improve = 0;
                kicks_left -= 1;
                kick_failed = true;
            }
        }
    }
    g.reset(&best_om, &best_ms);
    g.eval();
    Some(best_real)
}

fn kick(g: &mut Graph, k: usize, rng: &mut SmallRng) {
    if g.eval().is_none() { return; }
    let nm = g.pre.num_machines;
    let mut applied = 0usize;
    let mut attempts = 0usize;
    while applied < k && attempts < k * 5 {
        attempts += 1;
        if rng.gen_bool(0.7) {
            let m = rng.gen_range(0..nm);
            let len = g.machine_seq[m].len();
            if len < 2 { continue; }
            let p = rng.gen_range(0..len - 1);
            g.machine_seq[m].swap(p, p + 1);
            g.repair_machine(m);
            if g.eval().is_none() { g.machine_seq[m].swap(p, p + 1); g.repair_machine(m); } else { applied += 1; }
        } else {
            let o = rng.gen_range(0..g.pre.n_ops);
            let j = g.pre.op_job[o];
            let oi = g.pre.op_idx[o];
            let flex = g.pre.job_ops[j][oi].len();
            if flex < 2 { continue; }
            let m_old = g.op_machine[o];
            let (k2, dt) = g.pre.job_ops[j][oi][rng.gen_range(0..flex)];
            if k2 == m_old { continue; }
            debug_assert_eq!(Some(g.mpos[o]), g.machine_seq[m_old].iter().position(|&x| x == o));
            let p_old = g.mpos[o];
            let dur_old = g.op_dur[o];
            g.machine_seq[m_old].remove(p_old);
            g.op_machine[o] = k2;
            g.op_dur[o] = dt;
            let pins = insert_pos(g, k2, o);
            g.machine_seq[k2].insert(pins, o);
            g.repair_machine(m_old);
            g.repair_machine(k2);
            if g.eval().is_none() {
                debug_assert_eq!(Some(g.mpos[o]), g.machine_seq[k2].iter().position(|&x| x == o));
                let pn = g.mpos[o];
                g.machine_seq[k2].remove(pn);
                g.op_machine[o] = m_old;
                g.op_dur[o] = dur_old;
                g.machine_seq[m_old].insert(p_old, o);
                g.repair_machine(k2);
                g.repair_machine(m_old);
            } else {
                applied += 1;
            }
        }
    }
    let _ = g.eval();
}

fn kick_critical(g: &mut Graph, strength: usize, rng: &mut SmallRng,
                 path: &mut Vec<usize>, cands: &mut Vec<(usize, usize)>) {
    let cur = match g.eval() { Some(r) => r, None => return };
    critical_path(g, cur, path);
    if path.len() < 2 { kick(g, strength, rng); return; }
    cands.clear();
    for &u in path.iter() {
        let m = g.op_machine[u];
        debug_assert_eq!(Some(g.mpos[u]), g.machine_seq[m].iter().position(|&x| x == u));
        {
            let pos = g.mpos[u];
            if pos > 0 { cands.push((m, pos - 1)); }
            if pos + 1 < g.machine_seq[m].len() { cands.push((m, pos)); }
        }
    }
    cands.sort_unstable();
    cands.dedup();
    if cands.is_empty() { kick(g, strength, rng); return; }   
    let mut applied = 0usize;
    let mut attempts = 0usize;
    while applied < strength && attempts < strength * 5 {
        attempts += 1;
        if rng.gen_bool(0.35) {
            let u = path[rng.gen_range(0..path.len())];
            let j = g.pre.op_job[u];
            let oi = g.pre.op_idx[u];
            let flex = g.pre.job_ops[j][oi].len();
            if flex < 2 { continue; }
            let m_old = g.op_machine[u];
            let pick = rng.gen_range(0..flex);
            let (k2, dt) = g.pre.job_ops[j][oi][pick];
            if k2 == m_old { continue; }
            let p_old = g.mpos[u];
            let dur_old = g.op_dur[u];
            g.machine_seq[m_old].remove(p_old);
            g.op_machine[u] = k2;
            g.op_dur[u] = dt;
            let pins = insert_pos(g, k2, u);
            g.machine_seq[k2].insert(pins, u);
            g.repair_machine(m_old);
            g.repair_machine(k2);
            if g.eval().is_none() {
                let pn = g.mpos[u];
                g.machine_seq[k2].remove(pn);
                g.op_machine[u] = m_old;
                g.op_dur[u] = dur_old;
                g.machine_seq[m_old].insert(p_old, u);
                g.repair_machine(k2);
                g.repair_machine(m_old);
            } else {
                applied += 1;
            }
        } else {
            let (m, pos) = cands[rng.gen_range(0..cands.len())];
            if pos + 1 < g.machine_seq[m].len() {
                g.machine_seq[m].swap(pos, pos + 1);
                g.repair_machine(m);
                if g.eval().is_none() { g.machine_seq[m].swap(pos, pos + 1); g.repair_machine(m); } else { applied += 1; }
            }
        }
    }
    let _ = g.eval();
}

struct Der {
    op_min: Vec<u32>,
    suf_min: Vec<Vec<u32>>,
    machine_load0: Vec<f64>,
    machine_scarcity: Vec<f64>,
    machine_best_pop: Vec<f64>,
    avg_machine_load: f64,
    avg_machine_scarcity: f64,
    avg_op_min: f64,
    horizon: f64,
    time_scale: f64,
    flex_avg: f64,
    flex_factor: f64,
    high_flex: f64,
    jobshopness: f64,
    chaotic_like: bool,
    use_rich: bool,
}

impl Der {
    fn build(pre: &Pre) -> Der {
        let nm = pre.num_machines;
        let mut op_min = vec![0u32; pre.n_ops];
        let mut machine_load0 = vec![0.0f64; nm];
        let mut machine_scarcity = vec![0.0f64; nm];
        let mut machine_best_cnt = vec![0.0f64; nm];
        let mut total_min_work = 0.0f64;
        let mut total_flex = 0.0f64;
        for j in 0..pre.num_jobs {
            for oi in 0..pre.job_nops[j] {
                let oid = pre.op_id(j, oi);
                let elig = &pre.job_ops[j][oi];
                let flex = elig.len();
                let mut mn = u32::MAX;
                let mut best_m = elig[0].0;
                for &(m, pt) in elig { if pt < mn { mn = pt; best_m = m; } }
                op_min[oid] = mn;
                total_min_work += mn as f64;
                total_flex += flex as f64;
                machine_best_cnt[best_m] += 1.0;
                let ff = flex as f64;
                let delta = mn as f64 / ff;
                let delta_s = mn as f64 / (ff * ff);
                for &(m, _) in elig { machine_load0[m] += delta; machine_scarcity[m] += delta_s; }
            }
        }
        let mut suf_min = Vec::with_capacity(pre.num_jobs);
        for j in 0..pre.num_jobs {
            let n = pre.job_nops[j];
            let mut s = vec![0u32; n + 1];
            for oi in (0..n).rev() { s[oi] = s[oi + 1].saturating_add(op_min[pre.op_id(j, oi)]); }
            suf_min.push(s);
        }
        let n_ops = (pre.n_ops as f64).max(1.0);
        let avg_machine_load = (total_min_work / (nm as f64).max(1.0)).max(1.0);
        let horizon = avg_machine_load;
        let avg_op_min = (total_min_work / n_ops).max(1.0);
        let flex_avg = (total_flex / n_ops).max(1.0);
        let flex_factor = (3.0 / flex_avg).clamp(0.6, 2.2);
        let high_flex = ((flex_avg - 3.0) / 7.0).clamp(0.0, 1.0);
        let avg_machine_scarcity =
            (machine_scarcity.iter().sum::<f64>() / (nm as f64).max(1.0)).max(1e-9);
        let tot: f64 = machine_best_cnt.iter().sum();
        let mean = (tot / (nm as f64).max(1.0)).max(1e-9);
        let machine_best_pop = machine_best_cnt.iter()
            .map(|&c| { let r = (c / mean).clamp(0.0, 10.0); (r / (1.0 + r)).clamp(0.0, 1.0) })
            .collect();
        let chaotic_like = high_flex > 0.85;
        let use_rich = chaotic_like || (flex_avg >= 2.5 && flex_avg <= 6.0);
        let jobshopness = if chaotic_like { 0.85 } else { 0.55 };
        let time_scale = (horizon * (2.65 + 0.10 * jobshopness + 0.10 * high_flex)).max(1.0);
        Der {
            op_min, suf_min, machine_load0, machine_scarcity, machine_best_pop,
            avg_machine_load, avg_machine_scarcity, avg_op_min, horizon, time_scale,
            flex_avg, flex_factor, high_flex, jobshopness, chaotic_like, use_rich,
        }
    }
}

#[inline]
fn best_second_counts(time: u32, avail: &[u32], elig: &[(usize, u32)]) -> (u32, u32, usize) {
    let mut best = INF;
    let mut second = INF;
    let mut cnt = 0usize;
    for &(m, pt) in elig {
        let end = time.max(avail[m]).saturating_add(pt);
        if end < best { second = best; best = end; cnt = 1; }
        else if end == best { cnt += 1; }
        else if end < second { second = end; }
    }
    if cnt > 1 { second = best; }
    (best, second, cnt.max(1))
}

fn fjsp_construct(
    pre: &Pre,
    der: &Der,
    k: usize,
    rng: &mut SmallRng,
    route: Option<&[Vec<f32>]>,
) -> (Vec<usize>, Vec<Vec<usize>>) {
    let nj = pre.num_jobs;
    let nm = pre.num_machines;
    let mut job_next = vec![0usize; nj];
    let mut job_ready = vec![0u32; nj];
    let mut avail = vec![0u32; nm];
    let mut load = der.machine_load0.clone();
    let mut work = vec![0u64; nm];
    let mut op_machine = vec![0usize; pre.n_ops];
    let mut machine_seq: Vec<Vec<usize>> = vec![Vec::new(); nm];
    let mut remaining = pre.n_ops;
    // Each machine needs to inspect only jobs eligible for their next operation.
    // Iterate bit positions in job order to preserve the constructor's tie breaks.
    let words = nj.div_ceil(64);
    let mut eligible_jobs = vec![0u64; nm * words];
    for (job, row) in pre.job_ops.iter().enumerate() {
        if let Some(first) = row.first() {
            for &(machine, _) in first {
                eligible_jobs[machine * words + job / 64] |= 1 << (job % 64);
            }
        }
    }
    let mut time = 0u32;
    let use_rand = k > 1;
    let js = der.jobshopness;
    let fl = 1.0 - js;
    let mut cands: Vec<(f64, usize, u32, usize)> = Vec::new();

    while remaining > 0 {
        let idle: Vec<usize> = (0..nm).filter(|&m| avail[m] <= time).collect();
        let sum_work: u64 = work.iter().sum();
        let avg_work = sum_work as f64 / (nm as f64).max(1.0);
        for &m in &idle {
            cands.clear();
            for (word, &jobs) in eligible_jobs[m * words..(m + 1) * words].iter().enumerate() {
                let mut jobs = jobs;
                while jobs != 0 {
                    let j = word * 64 + jobs.trailing_zeros() as usize;
                    jobs &= jobs - 1;
                    if job_ready[j] > time {
                        continue;
                    }
                    let oi = job_next[j];
                    let elig = &pre.job_ops[j][oi];
                    let Some(&(_, pt)) = elig.iter().find(|&&(mm, _)| mm == m) else {
                        continue;
                    };
                    let (best_end, second_end, cnt) = best_second_counts(time, &avail, elig);
                    if time.max(avail[m]).saturating_add(pt) != best_end {
                        continue;
                    }
                    let oid = pre.op_id(j, oi);
                    let flex = elig.len() as f64;
                    let flex_inv = 1.0 / flex;
                    let regret = if second_end >= INF {
                        der.avg_op_min * 2.6
                    } else {
                        (second_end - best_end) as f64
                    };
                    let reg_n = (regret / der.avg_op_min.max(1.0)).clamp(0.0, 6.0);
                    let scar_urg = 1.0 / (cnt as f64).max(1.0);
                    let load_n = load[m] / der.avg_machine_load.max(1e-9);
                    let scar_n = der.machine_scarcity[m] / der.avg_machine_scarcity;
                    let scarce_match = scar_n * (flex_inv - 1.0 / der.flex_avg);
                    let end_n = best_end as f64 / der.time_scale.max(1.0);
                    let proc_n = pt as f64 / der.avg_op_min.max(1.0);
                    let rem_min_n = der.suf_min[j][oi] as f64 / der.horizon.max(1.0);
                    let progress = 1.0 - remaining as f64 / (pre.n_ops as f64).max(1.0);
                    let end_w = (0.90 * fl + 0.72 * js)
                        + (0.62 + 0.12 * fl) * progress
                        + 0.18 * der.high_flex;
                    let reg_w = (0.50 * fl + 0.78 * js) + 0.18 * (1.0 - progress);
                    let load_w = if der.flex_avg >= 5.0 {
                        -(0.45 * fl + 0.75 * js) * der.flex_factor
                    } else {
                        (0.45 * fl + 0.75 * js) * der.flex_factor
                    };
                    let pop_pen = if der.chaotic_like && elig.len() >= 2 {
                        (0.07 + 0.15 * (1.0 - progress)).clamp(0.05, 0.24)
                            * der.machine_best_pop[m]
                            * der.flex_factor
                    } else {
                        0.0
                    };
                    let bal_pen = if der.chaotic_like {
                        let dw = (avg_work + (der.avg_op_min * 3.0).max(1.0)).max(1.0);
                        let r = work[m] as f64 / dw;
                        -0.07 * (r / (r + 1.0)).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    let jitter = if use_rand {
                        rng.gen::<f64>() * 1e-9
                    } else {
                        0.0
                    };
                    let route_bonus = route.map_or(0.0, |r| {
                        (0.90 * (1.0 - 0.55 * progress)) * r[oid][m] as f64 * der.flex_factor
                    });
                    let score = 1.05 * rem_min_n
                        + reg_w * der.flex_factor * reg_n
                        + 0.62 * der.flex_factor * flex_inv
                        + 0.55 * der.flex_factor * scarce_match
                        + load_w * load_n
                        + 0.20 * der.flex_factor * scar_urg
                        - end_w * end_n
                        - (0.18 * fl + 0.12 * js) * proc_n
                        - pop_pen
                        + bal_pen
                        + route_bonus
                        + jitter;
                    cands.push((score, j, pt, oid));
                }
            }
            if cands.is_empty() {
                continue;
            }
            let (_, j, pt, oid) = if use_rand {
                cands.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap().then(a.1.cmp(&b.1)));
                if der.chaotic_like {
                    let progress = 1.0 - remaining as f64 / (pre.n_ops as f64).max(1.0);
                    let k_eff = if progress > 0.80 {
                        1
                    } else if progress > 0.60 {
                        (k + 1) / 2
                    } else {
                        k
                    };
                    let kk = k_eff.max(1).min(cands.len()).min(8);
                    if kk <= 1 {
                        cands[0]
                    } else {
                        let smin = cands[kk - 1].0;
                        let mut wsum = 0.0f64;
                        for i in 0..kk {
                            let d = cands[i].0 - smin;
                            wsum += d * d;
                        }
                        if wsum <= 1e-18 {
                            cands[rng.gen_range(0..kk)]
                        } else {
                            let mut r = rng.gen::<f64>() * wsum;
                            let mut sel = kk - 1;
                            for i in 0..kk {
                                let d = cands[i].0 - smin;
                                let wgt = d * d;
                                if r < wgt {
                                    sel = i;
                                    break;
                                }
                                r -= wgt;
                            }
                            cands[sel]
                        }
                    }
                } else {
                    let kk = k.min(cands.len());
                    cands[rng.gen_range(0..kk)]
                }
            } else {
                *cands
                    .iter()
                    .max_by(|a, b| a.0.partial_cmp(&b.0).unwrap().then(b.1.cmp(&a.1)))
                    .unwrap()
            };
            let oi = job_next[j];
            let start = time.max(avail[m]);
            let end = start + pt;
            op_machine[oid] = m;
            machine_seq[m].push(oid);
            job_next[j] += 1;
            job_ready[j] = end;
            avail[m] = end;
            work[m] += pt as u64;
            let elig = &pre.job_ops[j][oi];
            let job_bit = 1 << (j % 64);
            for &(machine, _) in elig {
                eligible_jobs[machine * words + j / 64] &= !job_bit;
            }
            if let Some(next) = pre.job_ops[j].get(oi + 1) {
                for &(machine, _) in next {
                    eligible_jobs[machine * words + j / 64] |= job_bit;
                }
            }
            let delta = der.op_min[oid] as f64 / (elig.len() as f64).max(1.0);
            for &(mm, _) in elig {
                load[mm] = (load[mm] - delta).max(0.0);
            }
            remaining -= 1;
        }
        if remaining == 0 {
            break;
        }
        let mut next: Option<u32> = None;
        for &t in &avail {
            if t > time {
                next = Some(next.map_or(t, |b| b.min(t)));
            }
        }
        for j in 0..nj {
            if job_next[j] < pre.job_nops[j] && job_ready[j] > time {
                let t = job_ready[j];
                next = Some(next.map_or(t, |b| b.min(t)));
            }
        }
        match next {
            Some(t) => time = t,
            None => break,
        }
    }
    (op_machine, machine_seq)
}

struct PoolMember {
    mk: u32,
    om: Vec<usize>,
    ms: Vec<Vec<usize>>,
    deep: bool,
}

fn sol_distance(
    pre: &Pre, om_a: &[usize], ms_a: &[Vec<usize>], om_b: &[usize], ms_b: &[Vec<usize>],
) -> usize {
    let n = pre.n_ops;
    let mut d = 0usize;
    for o in 0..n { if om_a[o] != om_b[o] { d += 2; } }
    let mut pa = vec![0usize; n];
    let mut pb = vec![0usize; n];
    for seq in ms_a { for (p, &o) in seq.iter().enumerate() { pa[o] = p; } }
    for seq in ms_b { for (p, &o) in seq.iter().enumerate() { pb[o] = p; } }
    for o in 0..n { if pa[o] != pb[o] { d += 1; } }
    d
}

fn pool_consider(
    pool: &mut Vec<PoolMember>, pre: &Pre, mk: u32,
    om: &[usize], ms: &[Vec<usize>], cap: usize, min_dist: usize,
) -> bool {
    let mut nearest = usize::MAX;
    let mut nd = usize::MAX;
    for (i, e) in pool.iter().enumerate() {
        let dd = sol_distance(pre, &e.om, &e.ms, om, ms);
        if dd < nd { nd = dd; nearest = i; }
    }
    if nearest != usize::MAX && nd < min_dist {
        if mk < pool[nearest].mk {
            pool[nearest].mk = mk;
            pool[nearest].om.copy_from_slice(om);
            for (dst, src) in pool[nearest].ms.iter_mut().zip(ms.iter()) { dst.clear(); dst.extend_from_slice(src); }
            pool[nearest].deep = false;
            return true;
        }
        return false;
    }
    if pool.len() < cap {
        pool.push(PoolMember { mk, om: om.to_vec(), ms: ms.to_vec(), deep: false });
        return true;
    }
    let mut worst = 0usize;
    for i in 1..pool.len() { if pool[i].mk > pool[worst].mk { worst = i; } }
    if mk < pool[worst].mk {
        pool[worst] = PoolMember { mk, om: om.to_vec(), ms: ms.to_vec(), deep: false };
        return true;
    }
    false
}

fn build_consensus(pre: &Pre, pool: &[PoolMember]) -> Vec<Vec<f32>> {
    let nm = pre.num_machines;
    let mut route = vec![vec![0f32; nm]; pre.n_ops];
    if pool.is_empty() { return route; }
    let mut idx: Vec<usize> = (0..pool.len()).collect();
    idx.sort_by_key(|&i| pool[i].mk);
    let best_mk = pool[idx[0]].mk as f32;
    let gap_scale = (best_mk * 0.03).max(1.0);
    let mut wsum = 0f32;
    for (rank, &i) in idx.iter().enumerate() {
        let gap = (pool[i].mk as f32 - best_mk).max(0.0);
        let w = (1.0 / (1.0 + rank as f32)) * (-gap / gap_scale).exp();
        wsum += w;
        for oid in 0..pre.n_ops { route[oid][pool[i].om[oid]] += w; }
    }
    if wsum > 0.0 { for r in route.iter_mut() { for v in r.iter_mut() { *v /= wsum; } } }
    route
}

fn cross_elite(
    pre: &Pre, a: &PoolMember, b: &PoolMember,
    om: &mut Vec<usize>, ms: &mut [Vec<usize>], placed: &mut [bool],
) {
    let nm = pre.num_machines;
    let n = pre.n_ops;
    om.clear();
    for o in 0..n {
        if a.om[o] == b.om[o] || (o & 1) == 0 {
            om.push(a.om[o]);
        } else {
            om.push(b.om[o]);
        }
    }
    for m in 0..nm {
        ms[m].clear();
    }
    for p in placed.iter_mut() {
        *p = false;
    }
    for m in 0..nm {
        for &o in b.ms[m].iter() {
            if om[o] == m && !placed[o] {
                ms[m].push(o);
                placed[o] = true;
            }
        }
    }
    for m in 0..nm {
        for &o in a.ms[m].iter() {
            if om[o] == m && !placed[o] {
                ms[m].push(o);
                placed[o] = true;
            }
        }
    }
}

fn make_seed(pre: &Pre, der: &Der, idx: usize, rng: &mut SmallRng)
    -> (Vec<usize>, Vec<Vec<usize>>) {
    if der.use_rich {
        if idx == 0 {
            fjsp_construct(pre, der, 0, rng, None)
        } else if idx % 5 == 4 {
            kacem_construct(pre, Some(rng))
        } else {
            let k = 2 + (idx % 4);
            fjsp_construct(pre, der, k, rng, None)
        }
    } else {
        if idx == 0 {
            dispatch_construct(pre, 0, None, 0)
        } else if idx % 4 == 3 {
            kacem_construct(pre, Some(rng))
        } else {
            let rule = (idx % 5) as u8;
            let top_k = 2 + (idx % 5);
            dispatch_construct(pre, rule, Some(rng), top_k)
        }
    }
}

fn solution_makespan(pre: &Pre, solution: &Solution) -> Option<u32> {
    if solution.job_schedule.len() != pre.num_jobs {
        return None;
    }
    let mut machine_usage: Vec<Vec<(u32, u32)>> = vec![Vec::new(); pre.num_machines];
    let mut makespan = 0u32;
    for j in 0..pre.num_jobs {
        let schedule = &solution.job_schedule[j];
        if schedule.len() != pre.job_nops[j] {
            return None;
        }
        let mut min_start_time = 0u32;
        for (oi, &(machine, start_time)) in schedule.iter().enumerate() {
            if machine >= pre.num_machines {
                return None;
            }
            let pt = pre.job_ops[j][oi].iter().find(|&&(m, _)| m == machine)?.1;
            if start_time < min_start_time {
                return None;
            }
            let finish_time = start_time + pt;
            machine_usage[machine].push((start_time, finish_time));
            min_start_time = finish_time;
        }
        if min_start_time > makespan {
            makespan = min_start_time;
        }
    }
    for usage in &mut machine_usage {
        usage.sort_by_key(|&(start, _)| start);
        for i in 1..usage.len() {
            if usage[i].0 < usage[i - 1].1 {
                return None;
            }
        }
    }
    Some(makespan)
}

struct Best<'a> {
    mk: u32,
    om: Vec<usize>,
    ms: Vec<Vec<usize>>,
    save: &'a dyn Fn(&Solution) -> Result<()>,
}

impl Best<'_> {
    fn offer(&mut self, g: &Graph, mk: u32) -> Result<bool> {
        if mk >= self.mk { return Ok(false); }
        let s = g.to_solution();
        if solution_makespan(g.pre, &s).is_none() { return Ok(false); }
        self.mk = mk;
        (self.save)(&s)?;
        self.om.copy_from_slice(&g.op_machine);
        for (d, sm) in self.ms.iter_mut().zip(g.machine_seq.iter()) { d.clear(); d.extend_from_slice(sm); }
        Ok(true)
    }
}

// Keep the incumbent's machine orders on either side of a time window.
// Operations inside it can change both their machine and their relative order.
fn rebuild_window(
    g: &mut Graph,
    makespan: u32,
    width: u32,
    rng: &mut SmallRng,
    path: &mut Vec<usize>,
    attempt: usize,
) -> Option<u32> {
    critical_path(g, makespan, path);
    let anchor = g.hd(*path.get(rng.gen_range(0..path.len().max(1)))?);
    let start = anchor.saturating_sub(width / 2);
    let stop = start.saturating_add(width);
    let old_assignment = g.op_machine.clone();
    let old_order = g.machine_seq.clone();
    let pre = g.pre;
    let mut orders = vec![Vec::new(); pre.num_machines];
    let mut available = vec![0u32; pre.num_machines];
    let mut ready = vec![0u32; pre.num_jobs];
    let mut next = pre.job_off.clone();
    let mut end = pre.job_off.clone();
    for (m, seq) in old_order.iter().enumerate() {
        for &op in seq.iter().take_while(|&&op| g.hd(op) < start) {
            orders[m].push(op);
            available[m] = g.he(op);
        }
    }
    for job in 0..pre.num_jobs {
        let first = pre.job_off[job];
        let cursor = &mut next[job];
        let last = first + pre.job_nops[job];
        while *cursor < last && g.hd(*cursor) < start {
            ready[job] = g.he(*cursor);
            *cursor += 1;
        }
        end[job] = *cursor;
        while end[job] < last && g.hd(end[job]) < stop {
            end[job] += 1;
        }
    }
    let mut remaining: usize = next.iter().zip(&end).map(|(lo, hi)| hi - lo).sum();
    if !(10..=400).contains(&remaining) {
        return None;
    }

    let mut assignment = old_assignment;
    // Completion times remain in the incumbent's scale. Small changes in
    // the weights produce alternative machine choices around the same block.
    let tail_weight = [1i64, 3, 4, 2][attempt % 4];
    let guide_weight = [2i64, 4, 0, 6][attempt % 4];
    while remaining > 0 {
        let mut chosen = (i64::MAX, u32::MAX, 0, 0);
        for job in 0..pre.num_jobs {
            let op = next[job];
            if op == end[job] {
                continue;
            }
            for &(m, duration) in pre.eligible(op) {
                let begin = ready[job].max(available[m]);
                let finish = begin + duration;
                let lateness = finish.saturating_sub(g.he(op));
                let suffix = g.qe(op).saturating_sub(g.du(op));
                let key = 12 * i64::from(finish) + guide_weight * i64::from(lateness)
                    - tail_weight * i64::from(suffix);
                chosen = chosen.min((key, finish, job, m));
            }
        }
        let (_, finish, job, machine) = chosen;
        let op = next[job];
        assignment[op] = machine;
        orders[machine].push(op);
        ready[job] = finish;
        available[machine] = finish;
        next[job] += 1;
        remaining -= 1;
    }
    for (m, seq) in old_order.iter().enumerate() {
        orders[m].extend(seq.iter().copied().filter(|&op| g.hd(op) >= stop));
    }
    g.reset(&assignment, &orders);
    g.eval()
}

fn solve_pool(
    challenge: &Challenge, pre: &Pre, der: &Der,
    save_solution: &dyn Fn(&Solution) -> Result<()>, rng: &mut SmallRng,
    reference: Option<&Solution>,
) -> Result<()> {
    let high = der.chaotic_like;
    let tenure = 8 + pre.num_jobs / 4;
    let cap = 16usize;
    let elites = if high { 6usize } else { 3usize };
    let min_dist = (pre.n_ops / 16 + 2).max(2);
    let polish_iters = 4000usize;
    let deep_iters = if high { 200000usize } else { 400000usize };

    let avail_fuel = fuel_left();
    let work_cap = (if high { 65_000_000_000u64 } else if reference.is_some() { 176_000_000_000u64 } else { 240_000_000_000u64 }).min(avail_fuel / 25 * 20);
    let total0 = avail_fuel.saturating_sub(FUEL_STOP).min(work_cap);
    let floor_fuel = avail_fuel.saturating_sub(total0);

    let (om0, ms0) = make_seed(pre, der, 0, rng);
    let mut g = Graph::new(pre, om0, ms0);
    let hm = HModel::build(challenge);
    let mut pool: Vec<PoolMember> = Vec::new();
    let mut best = Best { mk: INF, om: g.op_machine.clone(), ms: g.machine_seq.clone(), save: save_solution };

    if let Some(solution) = reference {
        // Start tabu on a known feasible route before spending fuel on new starts.
        let mut assignments = vec![0; pre.n_ops];
        let mut timeline = vec![Vec::new(); pre.num_machines];
        for (job, operations) in solution.job_schedule.iter().enumerate() {
            for (index, &(machine, start)) in operations.iter().enumerate() {
                let op = pre.job_off[job] + index;
                assignments[op] = machine;
                timeline[machine].push((start, op));
            }
        }
        let order: Vec<Vec<_>> = timeline.into_iter().map(|mut machine| {
            machine.sort_unstable();
            machine.into_iter().map(|(_, op)| op).collect()
        }).collect();
        g.reset(&assignments, &order);
        if let Some(makespan) = g.eval() {
            best.offer(&g, makespan)?;
            pool_consider(&mut pool, pre, makespan, &g.op_machine, &g.machine_seq, cap, min_dist);
            let first_floor = avail_fuel.saturating_sub(total0 / 20).max(floor_fuel);
            if let Some(makespan) = tabu_run(&mut g, deep_iters, tenure, true, 8, first_floor,
                                             rng, &hm, high, INF, &challenge.seed) {
                best.offer(&g, makespan)?;
                pool_consider(&mut pool, pre, makespan, &g.op_machine, &g.machine_seq, cap, min_dist);
            }
        }
    }

    let a0_cap = 24usize;
    if high {
        let a0_fuel = (total0 * 15 / 100).max(15_000_000_000u64.min(total0 * 30 / 100));
        let a0_floor = floor_fuel + total0.saturating_sub(a0_fuel);
        let mut route: Vec<Vec<f32>> = Vec::new();
        let mut c = 0usize;
        while fuel_left() > a0_floor && c < 4000 {
            if c % 24 == 0 && pool.len() >= 3 { route = build_consensus(pre, &pool); }
            let k = 2 + (c % 5);
            let use_route = !route.is_empty() && c % 2 == 0;
            let (om, ms) = fjsp_construct(pre, der, k, rng, if use_route { Some(&route[..]) } else { None });
            g.reset(&om, &ms);
            if let Some(mk) = g.eval() {
                best.offer(&g, mk)?;
                pool_consider(&mut pool, pre, mk, &g.op_machine, &g.machine_seq, a0_cap, min_dist);
            }
            c += 1;
        }
    } else {
        let a0_floor = floor_fuel + total0 * 94 / 100;
        let mut route: Vec<Vec<f32>> = Vec::new();
        let mut c = 0usize;
        while fuel_left() > a0_floor && c < 4000 {
            if c % 24 == 0 && pool.len() >= 3 { route = build_consensus(pre, &pool); }
            let k = 2 + (c % 5);
            let use_route = !route.is_empty() && c % 2 == 0;
            let (om, ms) = fjsp_construct(pre, der, k, rng, if use_route { Some(&route[..]) } else { None });
            g.reset(&om, &ms);
            if let Some(mk) = g.eval() {
                best.offer(&g, mk)?;
                pool_consider(&mut pool, pre, mk, &g.op_machine, &g.machine_seq, a0_cap, min_dist);
            }
            c += 1;
        }
    }
    if pool.is_empty() {
        if let Some(mk) = g.eval() {
            pool_consider(&mut pool, pre, mk, &g.op_machine, &g.machine_seq, cap, min_dist);
        }
    }

    let mut refresh_idx = 0usize;
    let mut window_attempt = 0usize;
    let mut kk = 2usize;
    let mut stall = 0usize;
    let mut kick_path: Vec<usize> = Vec::new();
    let mut kick_cands: Vec<(usize, usize)> = Vec::new();
    let mut xom: Vec<usize> = Vec::with_capacity(pre.n_ops);
    let mut xms: Vec<Vec<usize>> = (0..pre.num_machines).map(|_| Vec::new()).collect();
    let mut xplaced: Vec<bool> = vec![false; pre.n_ops];

    while fuel_left() > floor_fuel {
        let fuel_round_start = fuel_left();
        pool.sort_by(|a, b| a.mk.cmp(&b.mk)
            .then_with(|| a.om.cmp(&b.om))
            .then_with(|| a.ms.cmp(&b.ms)));
        let e = elites.min(pool.len());
        let mut improved = false;

        for i in 0..e {
            if fuel_left() <= floor_fuel { break; }
            if pool[i].deep { continue; }
            let rem = fuel_left().saturating_sub(floor_fuel);
            let floor = (fuel_left() - rem / 4u64).max(floor_fuel);
            let abandon_above = if high && i > 0 && best.mk != INF { best.mk + best.mk / 400 } else { INF };
            g.reset(&pool[i].om, &pool[i].ms);
            if let Some(mk) = tabu_run(&mut g, deep_iters, tenure, true, 8, floor, rng, &hm, high, abandon_above, &challenge.seed) {
                if mk < pool[i].mk {
                    pool[i].mk = mk;
                    pool[i].om.copy_from_slice(&g.op_machine);
                    for (d, sm) in pool[i].ms.iter_mut().zip(g.machine_seq.iter()) { d.clear(); d.extend_from_slice(sm); }
                    pool[i].deep = false;
                } else {
                    pool[i].deep = true;
                }
                if best.offer(&g, mk)? { improved = true; }
            }
        }

        if fuel_left() > floor_fuel && best.mk != INF {
            let rem = fuel_left().saturating_sub(floor_fuel);
            let slice = if high { (total0 * 6 / 100).min(rem) } else { rem / 3 };
            let floor = (fuel_left() - slice).max(floor_fuel);
            if stall >= 2 && pool.len() >= 2 {
                let pi = 1 + (stall % (pool.len() - 1));
                cross_elite(pre, &pool[0], &pool[pi], &mut xom, &mut xms, &mut xplaced);
                g.reset(&xom, &xms);
            } else {
                g.reset(&best.om, &best.ms);
            }
            let rebuild = reference.is_some() && !high && window_attempt % 3 != 0
                && best.mk > 0 && pre.dur_pos;
            let mut rebuilt = false;
            if rebuild {
                g.reset(&best.om, &best.ms);
                let width = (der.avg_op_min as u32).saturating_mul(10 + (window_attempt % 8) as u32);
                if let Some(span) = g.eval().and_then(|mk|
                    rebuild_window(&mut g, mk, width, rng, &mut kick_path, window_attempt)) {
                    rebuilt = span <= best.mk.saturating_add(width);
                }
                if !rebuilt {
                    g.reset(&best.om, &best.ms);
                }
            }
            window_attempt += 1;
            if !rebuilt {
                if stall >= 4 && (stall & 1) == 0 {
                    kick(&mut g, kk + 2, rng);
                } else {
                    kick_critical(&mut g, kk, rng, &mut kick_path, &mut kick_cands);
                }
            }
            if let Some(mk) = tabu_run(&mut g, deep_iters, tenure, true, 6, floor, rng, &hm, high, INF, &challenge.seed) {
                if best.offer(&g, mk)? { improved = true; }
                pool_consider(&mut pool, pre, mk, &g.op_machine, &g.machine_seq, cap, min_dist);
            }
        }

        if fuel_left() > floor_fuel {
            let (om, ms) = if der.use_rich && !pool.is_empty() && refresh_idx % 2 == 0 {
                let route = build_consensus(pre, &pool);
                fjsp_construct(pre, der, 3, rng, Some(&route))
            } else {
                make_seed(pre, der, refresh_idx, rng)
            };
            refresh_idx += 1;
            g.reset(&om, &ms);
            if let Some(mk) = tabu_run(&mut g, polish_iters, tenure, false, 0, floor_fuel, rng, &hm, high, INF, &challenge.seed) {
                if best.offer(&g, mk)? { improved = true; }
                pool_consider(&mut pool, pre, mk, &g.op_machine, &g.machine_seq, cap, min_dist);
            }
        }

        if improved {
            stall = 0; kk = 2;
        } else {
            stall += 1;
            if stall % 3 == 0 { kk = (kk + 1).min(8); }
        }

        if high && stall >= 3 { break; }
        if fuel_left() >= fuel_round_start { break; }
    }

    Ok(())
}

fn greedy_floor(pre: &Pre, guarded: &dyn Fn(&Solution) -> Result<()>) -> Result<()> {
    let (om0, ms0) = dispatch_construct(pre, 0, None, 0);
    let mut g = Graph::new(pre, om0, ms0);
    for rule in 0..5u8 {
        let (om, ms) = dispatch_construct(pre, rule, None, 0);
        g.reset(&om, &ms);
        if g.eval().is_some() {
            guarded(&g.to_solution())?;
        }
    }
    Ok(())
}

pub fn solve(
    challenge: &Challenge,
    save_solution: &dyn Fn(&Solution) -> Result<()>,
) -> Result<()> {
    solve_seeded(challenge, save_solution, None)
}

pub(super) fn solve_seeded(
    challenge: &Challenge,
    save_solution: &dyn Fn(&Solution) -> Result<()>,
    reference: Option<&Solution>,
) -> Result<()> {
    set_plan_scale(fuel_left());
    let mut pre = Pre::build(challenge);
    pre.sparse_timing = true;
    // Bundle quality is a mean over nonces, so no search stops at a fixed
    // quality just above the line; the target only guides the polish branch.
    let mut polish_target = 0u32;
    if let Some(span) = reference.and_then(|s|solution_makespan(&pre,s)) {
        polish_target=(u64::from(span)*8300/10000) as u32;
    }
    let best_mk = std::cell::Cell::new(u32::MAX);
    let best_schedule = std::cell::RefCell::new(None);
    let direction_floor = fuel_left().saturating_sub(211_000_000_000).max(FUEL_STOP);
    let finishing_floor = direction_floor.saturating_sub(55_000_000_000).max(FUEL_STOP);
    let bidirectional = reference.is_some() && pre.dur_pos && !pre.common_route;
    let guarded = |s: &Solution| -> Result<()> {
        if let Some(mk) = solution_makespan(&pre, s) {
            if mk <= best_mk.get() {
                best_mk.set(mk);
                if bidirectional {
                    *best_schedule.borrow_mut() = Some(s.clone());
                }
                return save_solution(s);
            }
        }
        Ok(())
    };
    let der = Der::build(&pre);
    if reference.is_none() {
        gate_floor::gate_floor(&pre, &challenge.seed, &guarded)?;
    }
    if let Some(seed)=reference.filter(|_|bidirectional && !der.chaotic_like){
        solve_slot_plan::<false>(challenge,&pre,seed,None,&guarded)?;
        let baseline=solution_makespan(&pre,seed).unwrap_or(INF);
        let span=best_mk.get();
        let ratio=u64::from(span)*10000/u64::from(baseline.max(1));
        if fuel_left()>FUEL_STOP {
            let _band=ratio;
            let target = polish_target;
            let (capacity, prices) = capacity_prices(&pre);
            let bound = group_bound(&pre, mandatory_machine_bound(&pre).max(capacity));
            if bound < target && !window_infeasible(&pre, target, &prices) {
                // Polish the achieved schedule before paying for a full restart.
                // An improving repair becomes a seed in the independent race.
                let start = best_schedule.borrow().clone();
                if let Some(parent) = start {
                    let floor = fuel_left().saturating_sub(7_000_000_000).max(FUEL_STOP);
                    if let Some(repaired) = slack_polish(challenge, &pre, &parent, floor) {
                        guarded(&repaired)?;
                    }
                    let after = best_mk.get();
                    if false && after > bound && (after < span || span.saturating_sub(target) <= baseline/160)
                        && fuel_left()>35_000_000_000 {
                        let incumbent = best_schedule.borrow().clone();
                        solve_slot_plan::<true>(challenge, &pre, seed, incumbent.as_ref(), &guarded)?;
                    }
                }
            }
        }
        return Ok(());
    }
    let mut rng = SmallRng::from_seed(challenge.seed);
    solve_pool(challenge, &pre, &der, &guarded, &mut rng, reference)?;
    greedy_floor(&pre, &guarded)?;
    if bidirectional && !der.chaotic_like && fuel_left() > direction_floor {
        let seed = best_schedule.borrow().clone();
        if let Some(seed) = seed {
            polish_direction(challenge, &seed, best_mk.get(), direction_floor, &guarded)?;
        }
    }
    let before_finishing = best_mk.get();
    if bidirectional && !der.chaotic_like && fuel_left() > finishing_floor {
        let seed = best_schedule.borrow().clone();
        if let Some(seed) = seed {
            repair_in_both_directions(challenge, &pre, seed, best_mk.get(), finishing_floor, &guarded)?;
        }
    }
    if bidirectional && !der.chaotic_like && best_mk.get() > mandatory_machine_bound(&pre) {
        let start = best_schedule.borrow().clone();
        if let Some(start) = start {
            let cap = direction_floor.saturating_sub(104_000_000_000).max(FUEL_STOP);
            let gain = before_finishing.saturating_sub(best_mk.get());
            if let Some((schedule, _)) = finish_with_calendars(challenge, &pre, &start, gain, cap) {
                guarded(&schedule)?;
            }
        }
    }
    if bidirectional && !der.chaotic_like && best_mk.get() > mandatory_machine_bound(&pre) {
        let seed = best_schedule.borrow().clone();
        if let Some(seed) = seed {
            let floor = fuel_left().saturating_sub(24_000_000_000).max(FUEL_STOP);
            if let Some(candidate) = slack_polish(challenge, &pre, &seed, floor) {
                guarded(&candidate)?;
            }
        }
    }
    if bidirectional && !der.chaotic_like && best_mk.get() > mandatory_machine_bound(&pre) {
        let seed = best_schedule.borrow().clone();
        if let Some(seed) = seed {
            if let Some(candidate) = balance_finishes(challenge, &pre, &seed) {
                guarded(&candidate)?;
            }
        }
    }
    Ok(())
}// Reflect all operation times around the makespan and reverse each job's
// operation order. The same machine assignments remain feasible.
fn reflect_schedule(challenge: &Challenge, solution: &Solution, span: u32) -> Solution {
    let mut result = solution.clone();
    let products = challenge.jobs_per_product.iter().enumerate()
        .flat_map(|(product, &count)| std::iter::repeat_n(product, count));
    for (row, product) in result.job_schedule.iter_mut().zip(products) {
        for ((machine, start), options) in row.iter_mut().zip(&challenge.product_processing_times[product]) {
            *start = span - *start - options[machine];
        }
        row.reverse();
    }
    result
}

fn schedule_order(pre: &Pre, solution: &Solution) -> (Vec<usize>, Vec<Vec<usize>>) {
    let mut assignment = vec![0; pre.n_ops];
    let mut orders = vec![Vec::new(); pre.num_machines];
    for (j, row) in solution.job_schedule.iter().enumerate() {
        for (i, &(m, t)) in row.iter().enumerate() {
            let id = pre.op_id(j, i);
            assignment[id] = m;
            orders[m].push((t, id));
        }
    }
    let orders = orders.into_iter().map(|mut row| {
        row.sort_unstable();
        row.into_iter().map(|(_, op)| op).collect()
    }).collect();
    (assignment, orders)
}

fn polish_direction(
    challenge: &Challenge,
    seed: &Solution,
    initial_span: u32,
    floor: u64,
    save: &dyn Fn(&Solution) -> Result<()>,
) -> Result<()> {
    let mut reversed = challenge.clone();
    for route in &mut reversed.product_processing_times {
        route.reverse();
    }
    let reverse_pre = Pre::build(&reversed);
    let seed = reflect_schedule(challenge, seed, initial_span);
    let (mut assignment, mut order) = schedule_order(&reverse_pre, &seed);
    let hm = HModel::build(&reversed);
    let mut rng = SmallRng::from_seed(challenge.seed);
    let tenure = 8 + reverse_pre.num_jobs / 4;
    let mut graph = Graph::new(&reverse_pre, assignment.clone(), order.clone());
    let mut best = initial_span;
    let mut path = Vec::new();
    let mut candidates = Vec::new();
    let width = Der::build(&reverse_pre).avg_op_min as u32;

    for restart in 0..10 {
        let fuel = fuel_left();
        if fuel <= floor {
            break;
        }
        graph.reset(&assignment, &order);
        if restart % 3 == 1 {
            if let Some(span) = graph.eval() {
                let window = width.saturating_mul(10 + restart * 2);
                let _ = rebuild_window(&mut graph, span, window, &mut rng, &mut path, restart as usize);
            }
        } else if restart != 0 {
            kick_critical(&mut graph, (2 + restart / 2) as usize, &mut rng, &mut path, &mut candidates);
        }
        let attempt_floor = floor + (fuel - floor) * 2 / 3;
        if let Some(span) = tabu_run(&mut graph, 120_000, tenure, true, 2, attempt_floor,
                                     &mut rng, &hm, false, INF, &challenge.seed) {
            if span < best {
                best = span;
                assignment.copy_from_slice(&graph.op_machine);
                order.clone_from_slice(&graph.machine_seq);
                save(&reflect_schedule(&reversed, &graph.to_solution(), span))?;
            }
        }
    }
    Ok(())
}

const DETACHED: usize = usize::MAX;

/// Longest paths after releasing one operation from its machine. The operation's
/// job arcs remain in place at zero duration, so every unmodified order is kept.
struct ReleasedOperation {
    previous: Vec<usize>,
    following: Vec<usize>,
    head: Vec<u32>,
    tail: Vec<u32>,
    incoming: Vec<u8>,
    queue: Vec<usize>,
    seen: Vec<u8>,
    stack: Vec<usize>,
}

impl ReleasedOperation {
    fn new(n: usize) -> Self {
        Self {
            previous: vec![DETACHED; n],
            following: vec![DETACHED; n],
            head: vec![0; n],
            tail: vec![0; n],
            incoming: vec![0; n],
            queue: Vec::with_capacity(n),
            seen: vec![0; n],
            stack: Vec::with_capacity(n),
        }
    }

    fn job_before(g: &Graph, op: usize) -> usize {
        if g.oidx(op) > 0 { op - 1 } else { DETACHED }
    }

    fn job_after(g: &Graph, op: usize) -> usize {
        let next = g.js[op] as usize;
        if next < g.pre.n_ops { next } else { DETACHED }
    }

    fn calculate(&mut self, g: &Graph, released: usize) -> u32 {
        self.previous.copy_from_slice(&g.mp);
        self.following.copy_from_slice(&g.ms);
        let previous = self.previous[released];
        let following = self.following[released];
        if previous != DETACHED {
            self.following[previous] = following;
        }
        if following != DETACHED {
            self.previous[following] = previous;
        }
        self.previous[released] = DETACHED;
        self.following[released] = DETACHED;
        self.head.fill(0);
        self.queue.clear();
        for op in 0..g.pre.n_ops {
            let count = (self.previous[op] != DETACHED) as u8 + (g.oidx(op) != 0) as u8;
            self.incoming[op] = count;
            if count == 0 {
                self.queue.push(op);
            }
        }
        let mut i = 0;
        let mut makespan = 0;
        while let Some(&op) = self.queue.get(i) {
            i += 1;
            let duration = if op == released { 0 } else { g.du(op) };
            let finish = self.head[op] + duration;
            makespan = makespan.max(finish);
            for next in [self.following[op], Self::job_after(g, op)] {
                if next != DETACHED {
                    self.head[next] = self.head[next].max(finish);
                    self.incoming[next] -= 1;
                    if self.incoming[next] == 0 {
                        self.queue.push(next);
                    }
                }
            }
        }
        debug_assert_eq!(i, g.pre.n_ops);
        for &op in self.queue.iter().rev() {
            let duration = if op == released { 0 } else { g.du(op) };
            let a = self.following[op];
            let b = Self::job_after(g, op);
            self.tail[op] = duration + if a == DETACHED { 0 } else { self.tail[a] }
                .max(if b == DETACHED { 0 } else { self.tail[b] });
        }
        makespan
    }

    fn dependencies(&mut self, g: &Graph, released: usize) {
        self.seen.fill(0);
        for backwards in [true, false] {
            let tag = if backwards { 1 } else { 2 };
            self.stack.push(released);
            self.seen[released] = tag;
            while let Some(op) = self.stack.pop() {
                let neighbors = if backwards {
                    [self.previous[op], Self::job_before(g, op)]
                } else {
                    [self.following[op], Self::job_after(g, op)]
                };
                for other in neighbors {
                    if other != DETACHED && self.seen[other] != tag {
                        self.seen[other] = tag;
                        self.stack.push(other);
                    }
                }
            }
        }
        self.seen[released] = 0;
    }
}

/// This score is exact whenever both new machine arcs are acyclic. The
/// inserted operation retains its job release and job tail from the relaxed DAG.
#[derive(Clone, Copy)]
struct ExactInsertion {
    span: u32,
    machine: usize,
    slot: usize,
    duration: u32,
    operation: usize,
    guide: u32,
}

fn exact_insertions(
    g: &Graph,
    released: usize,
    graph: &mut ReleasedOperation,
    ceiling: u32,
    moves: &mut Vec<ExactInsertion>,
) {
    let base = graph.calculate(g, released);
    if base > ceiling {
        return;
    }
    graph.dependencies(g, released);
    let own = g.op_machine[released];
    let own_pos = g.mpos[released];
    for &(machine, duration) in g.pre.eligible(released) {
        let row = &g.machine_seq[machine];
        let mut prior_end = 0;
        let mut prior_ordinal = 0;
        let mut blocked_after = false;
        // Ancestors form a prefix of this machine, and descendants a suffix.
        for next in row.iter().copied().filter(|&u| u != released).chain(std::iter::once(DETACHED)) {
            if next == DETACHED || graph.seen[next] != 1 {
                if !(machine == own && prior_ordinal == own_pos) {
                    let head = prior_end.max(graph.head[released]);
                    let tail = if next == DETACHED { 0 } else { graph.tail[next] }.max(graph.tail[released]);
                    let work = head + duration + tail;
                    let span = base.max(work);
                    if span <= ceiling {
                        moves.push(ExactInsertion {span, machine, slot: prior_ordinal, duration, operation: released, guide: work});
                    }
                }
            }
            if next == DETACHED || graph.seen[next] == 2 {
                blocked_after = true;
            }
            if blocked_after {
                break;
            }
            prior_end = graph.head[next] + g.du(next);
            prior_ordinal += 1;
        }
    }
}

fn install_insertion(g: &mut Graph, candidate: ExactInsertion) -> Option<u32> {
    let u = candidate.operation;
    let source = g.op_machine[u];
    let from = g.mpos[u];
    g.machine_seq[source].remove(from);
    g.machine_seq[candidate.machine].insert(candidate.slot, u);
    g.op_machine[u] = candidate.machine;
    g.op_dur[u] = candidate.duration;
    g.repair_machine(source);
    g.repair_machine(candidate.machine);
    g.eval()
}

fn exact_insertion_search(
    pre: &Pre,
    challenge: &Challenge,
    seed: &Solution,
    strategy: usize,
    iterations: usize,
    floor: u64,
) -> Result<Option<(Solution, u32)>> {
    let (assignment, order) = schedule_order(pre, seed);
    let mut g = Graph::new(pre, assignment, order);
    let Some(initial) = g.eval() else { return Ok(None); };
    let mut current = initial;
    let mut best = initial;
    let mut result = seed.clone();
    let mut best_assign = g.op_machine.clone();
    let mut best_machine = g.machine_seq.clone();
    let mut released = ReleasedOperation::new(pre.n_ops);
    let mut expiry = vec![0usize; pre.n_ops];
    let mut candidates = Vec::new();
    let mut moves = Vec::new();
    let mut rng = SmallRng::seed_from_u64(u64::from_le_bytes(challenge.seed[..8].try_into().unwrap()) ^ (strategy as u64 + 1).wrapping_mul(0x9E3779B97F4A7C15));
    let model = HModel::build(challenge);
    let mut stagnant = 0;
    for iteration in 1..=iterations {
        if fuel_left() <= floor {
            break;
        }
        let spread = match strategy % 3 {
            0 => 0,
            1 => current / 1000,
            _ => current / 460,
        };
        if stagnant > 0 && stagnant % 39 == 0 {
            g.reset(&best_assign, &best_machine);
            current = g.eval().unwrap_or(best);
            expiry.fill(0);
        }
        candidates.clear();
        for op in 0..pre.n_ops {
            let slack = current.saturating_sub(g.hd(op) + g.qe(op));
            if (slack == 0 || (iteration % 5 == 0 && slack < spread))
                && expiry[op] <= iteration
            {
                candidates.push((rng.gen::<u32>(), op));
            }
        }
        candidates.sort_unstable();
        moves.clear();
        let width = if stagnant % 9 == 8 { 30 } else { 12 };
        let ceiling = current.saturating_add(spread);
        for &(_, op) in candidates.iter().take(width) {
            exact_insertions(&g, op, &mut released, ceiling, &mut moves);
        }
        if moves.is_empty() {
            stagnant += 1;
            if stagnant > 5 && strategy % 3 == 0 {
                break;
            }
            continue;
        }
        let mut next = moves[0];
        let mut key = (u32::MAX, i64::MAX, u32::MAX);
        for &proposal in &moves {
            let delta = i64::from(proposal.duration) - i64::from(g.du(proposal.operation));
            let gap = i64::from(proposal.guide) - i64::from(proposal.span);
            let rank = match strategy % 4 {0=>delta, 1=>delta*2+gap, 2=>gap/3, _=>delta-gap/4};
            let ranked_span = if stagnant > 20 && iteration % 9 == 0 {
                proposal.guide.max(proposal.span.saturating_sub(spread))
            } else {
                proposal.span
            };
            let rank = (ranked_span, rank, rng.gen::<u32>());
            if rank < key {
                key = rank;
                next = proposal;
            }
        }
        let Some(span) = install_insertion(&mut g, next) else {
            g.reset(&best_assign, &best_machine);
            current = g.eval().unwrap_or(best);
            continue;
        };
        debug_assert_eq!(span, next.span);
        current = span;
        expiry[next.operation] = iteration + 4 + (strategy % 6);
        if (iteration % 24 == 0 && spread > 0) || iteration == iterations {
            let fuel = fuel_left();
            let slice = floor.max(fuel.saturating_sub(4_500_000_000));
            if let Some(span) = tabu_run(&mut g, 20_000, 8 + pre.num_jobs / 4 + iteration % 9,
                true, 1, slice, &mut rng, &model, false, INF, &challenge.seed)
            {
                current = span;
                expiry.fill(0);
            }
        }
        if current < best {
            best = current;
            result = g.to_solution();
            best_assign.copy_from_slice(&g.op_machine);
            best_machine.clone_from_slice(&g.machine_seq);
            stagnant = 0;
        } else {
            stagnant += 1;
        }
    }
    if best < initial { Ok(Some((result, best))) } else { Ok(None) }
}

// Relax each occupied machine to a preemptive single-machine schedule.
// Other job operations contribute only their minimum processing times.
fn mandatory_machine_bound(pre: &Pre) -> u32 {
    use std::collections::BinaryHeap;
    let mut mandatory = vec![Vec::new(); pre.num_machines];
    let mut longest = 0u64;
    let mut total_work = 0u64;
    for row in &pre.job_ops {
        let minimum: Vec<_> = row.iter().map(|options| {
            options.iter().map(|&(_, time)| u64::from(time)).min().unwrap_or(0)
        }).collect();
        let length = minimum.iter().sum::<u64>();
        total_work += length;
        longest = longest.max(length);
        let mut release = 0;
        for (options, duration) in row.iter().zip(minimum) {
            if let [(machine, _)] = options.as_slice() {
                mandatory[*machine].push((release, duration, length - release - duration));
            }
            release += duration;
        }
    }
    if pre.num_machines > 0 {
        longest = longest.max(total_work.div_ceil(pre.num_machines as u64));
    }
    for tasks in &mut mandatory {
        tasks.sort_unstable();
        let mut clock = 0;
        let mut next = 0;
        let mut ready = BinaryHeap::new();
        while next < tasks.len() || !ready.is_empty() {
            if ready.is_empty() {
                clock = clock.max(tasks[next].0);
            }
            while next < tasks.len() && tasks[next].0 <= clock {
                let (_, duration, tail) = tasks[next];
                ready.push((tail, duration));
                next += 1;
            }
            let Some((tail, duration)) = ready.pop() else { break };
            let finish = clock + duration;
            if next < tasks.len() && tasks[next].0 < finish {
                clock = tasks[next].0;
                ready.push((tail, finish - clock));
            } else {
                clock = finish;
                longest = longest.max(clock + tail);
            }
        }
    }
    longest.min(u64::from(u32::MAX)) as u32
}

fn repair_in_both_directions(
    challenge: &Challenge,
    pre: &Pre,
    mut best: Solution,
    mut span: u32,
    floor: u64,
    save: &dyn Fn(&Solution) -> Result<()>,
) -> Result<()> {
    let lower_bound = mandatory_machine_bound(pre);
    if span <= lower_bound {
        return Ok(());
    }
    let mut reversed = challenge.clone();
    for route in &mut reversed.product_processing_times {
        route.reverse();
    }
    let reverse_pre = Pre::build(&reversed);
    for (pass, strategy) in [2, 1].into_iter().enumerate() {
        let fuel = fuel_left();
        if fuel <= floor || span <= lower_bound {
            break;
        }
        let next_floor = floor.max(fuel.saturating_sub(16_000_000_000));
        let found = if pass % 2 == 0 {
            let seed = reflect_schedule(challenge, &best, span);
            exact_insertion_search(&reverse_pre, &reversed, &seed, strategy, 220, next_floor)?
                .map(|(solution, mk)| (reflect_schedule(&reversed, &solution, mk), mk))
        } else {
            exact_insertion_search(pre, challenge, &best, strategy, 220, next_floor)?
        };
        if let Some((solution, mk)) = found {
            best = solution;
            span = mk;
            save(&best)?;
        }
    }
    if span > lower_bound && fuel_left() > floor {
        let (_, order) = schedule_order(pre, &best);
        let max_machine_work = order.iter().enumerate().map(|(machine, row)| {
            row.iter().map(|&op| u64::from(pre.dur_on(op, machine))).sum::<u64>()
        }).max().unwrap_or(0);
        let wide = 100 * max_machine_work < 97 * u64::from(span);
        let rounds = if wide { 38 } else { 32 };
        let found = if wide {
            // A schedule with room on the busiest machine can take wider
            // reorders. Begin in reverse to expose the alternative job arcs.
            let seed = reflect_schedule(challenge, &best, span);
            let wide_floor = floor.saturating_sub(10_000_000_000).max(FUEL_STOP);
            repair_two_edges(&reverse_pre, &reversed, &seed, rounds, 9, true, wide_floor)
                .map(|(solution, mk)| (reflect_schedule(&reversed, &solution, mk), mk))
        } else {
            repair_two_edges(pre, challenge, &best, rounds, 5, false, floor)
        };
        if let Some((solution, _)) = found {
            save(&solution)?;
        }
    }
    Ok(())
}

struct LocalPathUpdate {
    previous: Vec<usize>,
    following: Vec<usize>,
    head: Vec<u32>,
    tail: Vec<u32>,
    ranks: Vec<usize>,
    pending: std::collections::BinaryHeap<std::cmp::Reverse<usize>>,
    queued: Vec<bool>,
    seen: Vec<u8>,
    stack: Vec<usize>,
}

impl LocalPathUpdate {
    fn new(n: usize) -> Self {
        Self {
            previous: vec![DETACHED; n],
            following: vec![DETACHED; n],
            head: vec![0; n],
            tail: vec![0; n],
            ranks: vec![0; n],
            pending: std::collections::BinaryHeap::with_capacity(n),
            queued: vec![false; n],
            seen: vec![0; n],
            stack: Vec::with_capacity(n),
        }
    }

    fn job_before(g: &Graph, op: usize) -> usize {
        if g.oidx(op) > 0 { op - 1 } else { DETACHED }
    }

    fn job_after(g: &Graph, op: usize) -> usize {
        let next = g.js[op] as usize;
        if next < g.pre.n_ops { next } else { DETACHED }
    }

    fn prepare(&mut self, g: &Graph) {
        for (position, &op) in g.topo.iter().enumerate() {
            self.ranks[op] = position;
        }
    }

    fn calculate(&mut self, g: &Graph, released: usize, ceiling: u32) -> u32 {
        self.previous.copy_from_slice(&g.mp);
        self.following.copy_from_slice(&g.ms);
        let previous = self.previous[released];
        let following = self.following[released];
        if previous != DETACHED {
            self.following[previous] = following;
        }
        if following != DETACHED {
            self.previous[following] = previous;
        }
        self.previous[released] = DETACHED;
        self.following[released] = DETACHED;
        self.head.copy_from_slice(&g.hend);
        self.recompute::<false>(g, released, following);
        let makespan = g.pre.job_off.iter().zip(&g.pre.job_nops)
            .map(|(&begin, &len)| self.head[begin + len - 1]).max().unwrap_or(0);
        if makespan <= ceiling {
            self.tail.copy_from_slice(&g.qend);
            self.recompute::<true>(g, released, previous);
        }
        makespan
    }

    fn recompute<const BACKWARDS: bool>(&mut self, g: &Graph, released: usize, neighbor: usize) {
        use std::cmp::Reverse;
        let n = g.pre.n_ops - 1;
        let distances = if BACKWARDS { &mut self.tail } else { &mut self.head };
        let enqueue = |op: usize, queued: &mut [bool], pending: &mut std::collections::BinaryHeap<_>| {
            if op != DETACHED && !queued[op] {
                queued[op] = true;
                let order = self.ranks[op];
                pending.push(Reverse(if BACKWARDS { n - order } else { order }));
            }
        };
        enqueue(released, &mut self.queued, &mut self.pending);
        enqueue(neighbor, &mut self.queued, &mut self.pending);
        while let Some(Reverse(position)) = self.pending.pop() {
            let op = g.topo[if BACKWARDS { n - position } else { position }];
            self.queued[op] = false;
            let (a,b) = if BACKWARDS {
                (self.following[op], Self::job_after(g, op))
            } else {
                (self.previous[op], Self::job_before(g, op))
            };
            let first = if a == DETACHED {0} else {distances[a]};
            let second = if b == DETACHED {0} else {distances[b]};
            let length = if op == released { 0 } else { g.du(op) };
            let replacement = first.max(second) + length;
            if replacement == distances[op] {
                continue;
            }
            distances[op] = replacement;
            let (a,b) = if BACKWARDS {
                (self.previous[op], Self::job_before(g, op))
            } else {
                (self.following[op], Self::job_after(g, op))
            };
            enqueue(a, &mut self.queued, &mut self.pending);
            enqueue(b, &mut self.queued, &mut self.pending);
        }
    }

    fn dependencies(&mut self, g: &Graph, released: usize) {
        self.seen.fill(0);
        for backwards in [true, false] {
            let tag = if backwards { 1 } else { 2 };
            self.stack.push(released);
            self.seen[released] = tag;
            while let Some(op) = self.stack.pop() {
                let neighbors = if backwards {
                    [self.previous[op], Self::job_before(g, op)]
                } else {
                    [self.following[op], Self::job_after(g, op)]
                };
                for other in neighbors {
                    if other != DETACHED && self.seen[other] != tag {
                        self.seen[other] = tag;
                        self.stack.push(other);
                    }
                }
            }
        }
        self.seen[released] = 0;
    }
}

fn nearby_exact_insertions(
    g: &Graph,
    released: usize,
    graph: &mut LocalPathUpdate,
    ceiling: u32,
    moves: &mut Vec<ExactInsertion>,
) {
    let base = graph.calculate(g, released, ceiling);
    if base > ceiling {
        return;
    }

    let own = g.op_machine[released];
    let source_slot = g.mpos[released];
    let release = graph.head[released];
    let tail = graph.tail[released];
    let rank = graph.ranks[released];
    let mut reachability_ready = false;
    for &(machine, duration) in g.pre.eligible(released) {
        if release + duration + tail > ceiling {
            continue;
        }
        let row = &g.machine_seq[machine];
        let mut before: usize = DETACHED;
        let mut before_end = 0;
        for (slot, after) in row.iter().copied()
            .filter(|&operation| operation != released)
            .chain(std::iter::once(DETACHED)).enumerate()
        {
            let after_tail = if after == DETACHED { 0 } else { graph.tail[after] };
            let work = before_end.max(release) + duration + after_tail.max(tail);
            if work <= ceiling && (machine != own || slot != source_slot) {
                let rank_is_safe = (before == DETACHED || graph.ranks[before] < rank)
                    && (after == DETACHED || rank < graph.ranks[after]);
                let feasible = if rank_is_safe {
                    true
                } else {
                    if !reachability_ready {
                        graph.dependencies(g, released);
                        reachability_ready = true;
                    }
                    (before == DETACHED || graph.seen[before] != 2)
                        && (after == DETACHED || graph.seen[after] != 1)
                };
                if feasible {
                    moves.push(ExactInsertion {
                        span: base.max(work),
                        machine,
                        slot,
                        duration,
                        operation: released,
                        guide: work,
                    });
                }
            }
            if after != DETACHED {
                before_end = graph.head[after];
            }
            before = after;
        }
    }
}

// Any path longer than the deadline has to lose an operation or a machine
// arc. Keep the common operations of a longest path and its known detours.
struct RequiredCut {
    path: Vec<usize>,
    position: Vec<usize>,
    bypassed: Vec<bool>,
}

impl RequiredCut {
    fn new(operations: usize) -> Self {
        Self {
            path: Vec::new(),
            position: vec![DETACHED; operations],
            bypassed: vec![false; operations],
        }
    }

    fn predecessor(g: &Graph, operation: usize) -> usize {
        let machine = g.mp[operation];
        if machine != DETACHED && g.he(machine) == g.hd(operation) {
            machine
        } else {
            ReleasedOperation::job_before(g, operation)
        }
    }

    fn prepare(&mut self, g: &Graph, span: u32, limit: u32) {
        self.path.clear();
        self.position.fill(DETACHED);
        self.bypassed.fill(false);
        if span <= limit {
            return;
        }
        let Some(mut end) = g.pre.job_off.iter().zip(&g.pre.job_nops)
            .map(|(&start, &count)| start + count - 1)
            .find(|&end| g.he(end) == span)
        else { return; };
        while end != DETACHED {
            self.position[end] = self.path.len();
            self.path.push(end);
            end = Self::predecessor(g, end);
        }

        for (at, &op) in self.path.iter().enumerate() {
            let expected = Self::predecessor(g, op);
            for mut alt in [g.mp[op], ReleasedOperation::job_before(g, op)] {
                if alt == DETACHED || alt == expected || g.he(alt) + (span - g.hd(op)) <= limit {
                    continue;
                }
                while alt != DETACHED && self.position[alt] == DETACHED {
                    alt = Self::predecessor(g, alt);
                }
                let rejoin = if alt == DETACHED { self.path.len() } else { self.position[alt] };
                if rejoin > at + 1 {
                    self.bypassed[at + 1..rejoin].fill(true);
                }
            }
        }

        for (&start, &count) in g.pre.job_off.iter().zip(&g.pre.job_nops) {
            let mut other_end = start + count - 1;
            if g.he(other_end) <= limit || other_end == self.path[0] {
                continue;
            }
            while other_end != DETACHED && self.position[other_end] == DETACHED {
                other_end = Self::predecessor(g, other_end);
            }
            let rejoin = if other_end == DETACHED { self.path.len() } else { self.position[other_end] };
            self.bypassed[..rejoin].fill(true);
        }
    }

    fn can_shorten(&self, operation: usize) -> bool {
        self.path.is_empty() || {
            let at = self.position[operation];
            at != DETACHED && !self.bypassed[at]
        }
    }
}

// Search a swap and a reinsertion together. An intermediate schedule may be
// worse while one of the moves is pending. Commit only verified improvements.
fn repair_two_edges(
    pre: &Pre,
    challenge: &Challenge,
    seed: &Solution,
    rounds: usize,
    strategy: usize,
    wide: bool,
    floor: u64,
) -> Option<(Solution,u32)> {
    let (mut assignments, mut order) = schedule_order(pre, seed);
    let mut graph = Graph::new(pre, assignments.clone(), order.clone());
    let mut best = graph.eval()?;
    let max_spread = best / (100 + (strategy % 5) as u32 * 25);
    let mut edges = Vec::new();
    let mut operations = Vec::new();
    let mut proposals = Vec::new();
    let mut released = LocalPathUpdate::new(pre.n_ops);
    let mut required = RequiredCut::new(pre.n_ops);
    let mut rng = SmallRng::seed_from_u64(
        u64::from_le_bytes(challenge.seed[..8].try_into().unwrap())
            ^ (strategy as u64 + 1).wrapping_mul(0x9e3779b97f4a7c15),
    );
    let mirror = HModel::build(challenge);
    let mut result = None;
    for round in 0..rounds {
        if fuel_left() <= floor {
            break;
        }
        let span = graph.eval()?;
        edges.clear();
        for (machine, row) in graph.machine_seq.iter().enumerate() {
            for (pos, &a) in row.iter().enumerate() {
                let limit = if !wide || (round + strategy) % 3 == 0 { 2 } else { 4 };
                for distance in 1..limit {
                    let Some(&b) = row.get(pos + distance) else { break; };
                    let slack = span.saturating_sub(graph.hd(a) + graph.qe(a))
                        .max(span.saturating_sub(graph.hd(b) + graph.qe(b)));
                    if slack > max_spread * 2 {
                        continue;
                    }
                    let estimate = if distance == 1 {
                        swap_estimate(&graph, machine, pos)
                    } else {
                        std::cmp::min(
                            span.saturating_add(graph.du(a) / 8),
                            span.saturating_add(graph.du(b) / 8),
                        )
                    };
                    if estimate <= best.saturating_add(max_spread) {
                        let rank = estimate + (rng.gen::<u32>() % (max_spread.max(1) * 3));
                        edges.push((rank, machine, pos, distance));
                    }
                }
            }
        }
        edges.sort_unstable();
        let mut improved = None;
        let offset = (round % 5 * 5).min(edges.len().saturating_sub(1));
        for &(_, machine, pos, distance) in edges.iter().skip(offset).take(14) {
            if fuel_left() <= floor {
                break;
            }
            graph.machine_seq[machine].swap(pos,pos+distance);
            graph.repair_span(machine,pos.saturating_sub(1),(pos+distance+2).min(graph.machine_seq[machine].len()));
            if let Some(span) = graph.eval().filter(|&mk| mk <= best.saturating_add(max_spread)) {
                if span < best {
                    improved = Some(span);
                    break;
                }
                let tolerance = [0,1,2,3][(round+strategy)%4] * max_spread / 4;
                operations.clear();
                for op in 0..pre.n_ops {
                    let slack = span.saturating_sub(graph.hd(op)+graph.qe(op));
                    if slack <= tolerance {
                        operations.push((rng.gen::<u32>() / (pre.eligible(op).len() as u32 + 1),op));
                    }
                }
                operations.sort_unstable();
                proposals.clear();
                released.prepare(&graph);
                let may_tie = if wide {
                    round % (4 + strategy % 3) == 3
                } else {
                    round % 5 == 4
                };
                let limit = best - u32::from(!may_tie);
                required.prepare(&graph, span, limit);
                for &(_,op) in operations.iter().take(12+round%3*6) {
                    if required.can_shorten(op) {
                        nearby_exact_insertions(&graph,op,&mut released,limit,&mut proposals);
                    }
                }
                let next = proposals.iter().copied().min_by_key(|p|{
                    let duration = i64::from(p.duration)-i64::from(graph.du(p.operation));
                    (p.span, duration, p.guide)
                });
                if let Some(proposal)=next {
                    let span = install_insertion(&mut graph,proposal)?;
                    debug_assert_eq!(span,proposal.span);
                    improved = Some(span);
                    break;
                }
            }
            graph.machine_seq[machine].swap(pos,pos+distance);
            graph.repair_span(machine,pos.saturating_sub(1),(pos+distance+2).min(graph.machine_seq[machine].len()));
            graph.eval()?;
        }
        if let Some(span) = improved {
            let polish_floor = floor.max(fuel_left().saturating_sub(2_400_000_000));
            let span = tabu_run(&mut graph,6000,6+pre.num_jobs/4+round%8,true,1,
                polish_floor,&mut rng,&mirror,false,INF,&challenge.seed).unwrap_or(span);
            if span < best {
                best = span;
                assignments.copy_from_slice(&graph.op_machine);
                order.clone_from_slice(&graph.machine_seq);
                result = Some((graph.to_solution(),best));
            }
        }
        if round % 6 == 5 && improved.is_none() {
            graph.reset(&assignments,&order);
        }
    }
    result
}


// Keep the machine order outside the window. Build the inside as an active
// schedule, allowing a new operation to fill a gap left by another job.
fn calendar_window(
    graph: &mut Graph,
    makespan: u32,
    width: u32,
    center: u32,
    method: usize,
    rng: &mut SmallRng,
) -> Option<u32> {
    let pre = graph.pre;
    let start = center.saturating_sub(width / 2);
    let end = start.saturating_add(width);
    let mut next = pre.job_off.clone();
    let mut stop = next.clone();
    let mut ready = vec![0; pre.num_jobs];
    let mut open = vec![0; pre.num_machines];
    let mut machine_due = vec![makespan; pre.num_machines];
    let mut choices = Vec::with_capacity(pre.num_jobs);
    let mut assignment = graph.op_machine.clone();
    let mut interior = vec![Vec::new(); pre.num_machines];
    let mut remaining = 0;
    for (job, &first) in pre.job_off.iter().enumerate() {
        let job_end = first + pre.job_nops[job];
        let prefix = (first..job_end).find(|&op| graph.hd(op) >= start).unwrap_or(job_end);
        let suffix = (prefix..job_end).find(|&op| graph.hd(op) >= end).unwrap_or(job_end);
        next[job] = prefix;
        stop[job] = suffix;
        remaining += suffix - prefix;
        if prefix > first {
            ready[job] = graph.he(prefix - 1);
        }
    }
    if !(12..=440).contains(&remaining) {
        return None;
    }
    for (machine, row) in graph.machine_seq.iter().enumerate() {
        let at = row.partition_point(|&op| graph.hd(op) < start);
        if at > 0 {
            open[machine] = graph.he(row[at - 1]);
        }
        if let Some(&suffix) = row.iter().find(|&&op| graph.hd(op) >= end) {
            machine_due[machine] = makespan.saturating_sub(graph.qe(suffix));
        }
    }
    let durations = [1i64, 1, 2, 3, 1, 2];
    let deadline_weight = [2i64, 4, 6, 3, 5, 7][method % 6];
    let fidelity = [2i64, 5, 0, 4, 8, 1][method % 6];
    for _ in 0..remaining {
        choices.clear();
        let mut earliest = u32::MAX;
        for (job, &op) in next.iter().enumerate() {
            if op == stop[job] { continue; }
            let latest = makespan.saturating_sub(graph.qe(op)).saturating_add(graph.du(op));
            let mut best = (i64::MAX, u32::MAX, u32::MAX, 0, 0);
            let mut second = i64::MAX;
            for &(machine, duration) in pre.eligible(op) {
                let row: &Vec<(u32, u32, usize)> = &interior[machine];
                let release = ready[job].max(open[machine]);
                let mut at = row.partition_point(|interval| interval.1 <= release);
                let mut from = release;
                while let Some(&(a, b, _)) = row.get(at) {
                    if from + duration <= a { break; }
                    from = from.max(b);
                    at += 1;
                }
                let to = from + duration;
                let conflict = to.saturating_sub(latest).max(to.saturating_sub(machine_due[machine]));
                let change = (machine != graph.op_machine[op]) as i64;
                let delay = to.saturating_sub(graph.he(op));
                let priority = 14 * i64::from(to) + deadline_weight * i64::from(conflict)
                    + fidelity * (i64::from(delay) + change * i64::from(duration) / 7);
                let candidate = (priority, to, from, machine, at);
                if candidate < best {
                    second = best.0;
                    best = candidate;
                } else {
                    second = second.min(priority);
                }
            }
            let (_, to, from, machine, at) = best;
            earliest = earliest.min(to);
            let urgency = i64::from(latest) - i64::from(to);
            let regret = second.saturating_sub(best.0).min(i64::from(graph.du(op)) * 7);
            let delay = i64::from(to.saturating_sub(graph.he(op)));
            let tail = i64::from(graph.qe(op));
            let priority = 4 * urgency - durations[method % 6] * tail + delay - regret;
            choices.push((priority, rng.gen::<u32>(), from, to, job, machine, at));
        }
        let allowance = (width / (65 + 15 * (method % 3) as u32)).max(4);
        choices.retain(|c| c.2 <= earliest + allowance);
        choices.sort_unstable();
        let count = if method % 4 == 0 { 1 } else { 2 + method / 6 % 3 };
        let index = rng.gen_range(0..count.min(choices.len()));
        let (_, _, from, to, job, machine, at) = choices[index];
        let op = next[job];
        assignment[op] = machine;
        interior[machine].insert(at, (from, to, op));
        ready[job] = to;
        next[job] += 1;
    }

    let order: Vec<Vec<usize>> = graph.machine_seq.iter().zip(interior).map(|(row, middle)| {
        row.iter().copied().take_while(|&op| graph.hd(op) < start)
            .chain(middle.into_iter().map(|(_,_,op)|op))
            .chain(row.iter().copied().filter(|&op| graph.hd(op) >= end))
            .collect()
    }).collect();
    graph.reset(&assignment, &order);
    graph.eval()
}

fn calendar_search(
    challenge: &Challenge,
    pre: &Pre,
    seed: &Solution,
    fuel_floor: u64,
    count: usize,
    strategy: usize,
) -> Option<(Solution,u32)> {
    let (mut assignment, mut order) = schedule_order(pre, seed);
    let mut graph = Graph::new(pre, assignment.clone(), order.clone());
    let mut makespan = graph.eval()?;
    let mut result = None;
    let model = HModel::build(challenge);
    let mut path = Vec::new();
    let mut rng = SmallRng::seed_from_u64(
        u64::from_le_bytes(challenge.seed[..8].try_into().unwrap())
            ^ ((strategy as u64).wrapping_add(1)).wrapping_mul(0x517cc1b727220a95)
    );
    let mut stagnant = 0;
    for attempt in 0..count {
        if fuel_left() <= fuel_floor { break; }
        graph.reset(&assignment, &order);
        graph.eval()?;
        critical_path_with_order(&graph, makespan, &mut path, (attempt+strategy)%3==2);
        if path.is_empty() { break; }
        let op = path[rng.gen_range(0..path.len())];
        let center = graph.hd(op);
        let width = makespan / [13, 17, 11, 19, 9, 22][(attempt+strategy)%6];
        let Some(candidate) = calendar_window(&mut graph, makespan, width, center, strategy+attempt, &mut rng) else { continue; };
        if candidate > makespan + if stagnant<5 { makespan / 60 } else { makespan / 36 } {
            continue;
        }
        let still = fuel_left().saturating_sub(fuel_floor);
        let allowance = (4_300_000_000 + (attempt%3 == 2) as u64 * 1_600_000_000).min(still);
        let next_floor = fuel_left().saturating_sub(allowance).max(fuel_floor);
        let tenure = 6 + pre.num_jobs/4 + attempt%11;
        let span = tabu_run(&mut graph, 12_000, tenure, true, 1, next_floor,
            &mut rng, &model, false, INF, &challenge.seed).unwrap_or(candidate);
        if span < makespan {
            makespan = span;
            assignment.copy_from_slice(&graph.op_machine);
            order.clone_from_slice(&graph.machine_seq);
            result = Some((graph.to_solution(),span));
            stagnant = 0;
        } else {
            stagnant += 1;
        }
    }
    result
}


#[inline(always)]
fn fast_slot_head(graph: &Graph, row: &[usize], slot: usize) -> u32 {
    if slot == 0 { 0 } else { graph.he(unsafe {*row.get_unchecked(slot-1)}) }
}

#[inline(always)]
fn fast_slot_tail(graph: &Graph, row: &[usize], slot: usize) -> u32 {
    if slot == row.len() {0} else {graph.qe(unsafe{*row.get_unchecked(slot)})}
}

// The first slot is controlled by the job release, and the last by
// its delivery tail. At each interior slot both machine times dominate.
#[inline(always)]
fn fast_cheapest_insertion(
    graph: &Graph,
    sequence: &[usize],
    left: usize,
    right: usize,
    release: u32,
    tail: u32,
) -> (usize, u32) {
    if left == right {
        return (left, release + tail);
    }
    unsafe {
        let mut best = release + fast_slot_tail(graph, sequence, left);
        let mut at = left;
        for slot in left + 1..right {
            let estimate = graph.he(*sequence.get_unchecked(slot - 1)) + graph.qe(*sequence.get_unchecked(slot));
            let better = estimate < best;
            best = choose_u32(better, estimate, best);
            at = choose_usize(better, slot, at);
        }
        let end = fast_slot_head(graph, sequence, right) + tail;
        if end < best { (right, end) } else { (at, best) }
    }
}

fn fast_machine_move<const SLACK_MOVES: bool>(
    g: &Graph, path: &[usize], best_real: u32,
    re_exp: &[usize], it: usize,
    tabu_hi: &[usize], sweep_cap: usize,
) -> Option<(usize, usize, usize, u32)> {
    let mut chosen = None;
    let mut bl = u32::MAX;
    let mut seen = 0usize;
    for &v in path {
        let elig = g.pre.eligible(v);
        if elig.len() < 2 { continue; }
        seen += 1;
        if seen > sweep_cap { break; }
        let m_cur = unsafe { *g.op_machine.get_unchecked(v) };
        let rpj = job_pred_end(g, v);
        let qsj = job_succ_tail(g, v);
        let tabu = is_tabu_op(tabu_hi, re_exp, v, it);
        for &(k, pk) in elig {
            if k == m_cur { continue; }
            let ceiling = if tabu { bl.min(best_real) } else { bl };
            if rpj + pk + qsj >= ceiling { continue; }
            let sequence = unsafe { g.machine_seq.get_unchecked(k) };
            let left = sequence.partition_point(|&op| g.he(op) <= rpj);
            let right = sequence.partition_point(|&op| g.qe(op) > qsj);
            let (slot, estimate) = if SLACK_MOVES && left > right {
                // Both job constraints dominate throughout this range.
                // Every slot has the same insertion bound.
                (right + (it + v) % (left - right + 1), rpj + qsj)
            } else {
                if left > right { continue; }
                fast_cheapest_insertion(g, sequence, left, right, rpj, qsj)
            };
            let bound = estimate + pk;
            if bound < ceiling {
                chosen = Some((v, k, slot, bound));
                bl = bound;
            }

        }
    }
    chosen
}

fn fast_machine_swap<const SLACK_MOVES: bool>(
    g: &Graph, path: &[usize], best_real: u32,
    re_exp: &[usize], it: usize,
    tabu_hi: &[usize], sweep_cap: usize,
) -> Option<(usize, usize, u32)> {
    let (mut bv, mut bu, mut bl) = (0usize, 0usize, u32::MAX);
    let mut seen = 0usize;
    for &v in path {
        let elig_v = g.pre.eligible(v);
        if elig_v.len() < 2 { continue; }
        seen += 1;
        if seen > sweep_cap { break; }
        let mv = unsafe { *g.op_machine.get_unchecked(v) };
        let pv = unsafe { *g.mpos.get_unchecked(v) };
        let rpv = job_pred_end(g, v);
        let qsv = job_succ_tail(g, v);
        let v_tabu = is_tabu_op(tabu_hi, re_exp, v, it);
        let assigned = unsafe { g.machine_seq.get_unchecked(mv) };
        let hu_base = fast_slot_head(g, assigned, pv);
        let tu_base = fast_slot_tail(g, assigned, pv + 1);
        for &(k, pvk) in elig_v {
            if k == mv { continue; }
            if rpv + pvk + qsv >= bl { continue; }
            let seq = unsafe { g.machine_seq.get_unchecked(k) };
            let len = seq.len();
            if len == 0 { continue; }
            let left = seq.partition_point(|&op| g.he(op) <= rpv);
            let right = seq.partition_point(|&op| g.qe(op) > qsv);
            if !SLACK_MOVES && left > right { continue; }
            let hi = right.max(left).min(len - 1);
            for pos in left.min(right)..hi + 1 {
                let u = unsafe { *seq.get_unchecked(pos) };
                let hv = fast_slot_head(g, seq, pos).max(rpv);
                let tv = fast_slot_tail(g, seq, pos + 1).max(qsv);
                let l_v = hv + pvk + tv;
                if l_v >= bl { continue; }
                let pumv = g.pre.dur_on(u, mv);
                if pumv == u32::MAX { continue; }
                if hu_base + pumv + tu_base >= bl { continue; }
                let l_u = hu_base.max(job_pred_end(g, u)) + pumv + tu_base.max(job_succ_tail(g, u));
                let l = l_v.max(l_u);
                if l >= bl { continue; }
                let take = !(v_tabu | is_tabu_op(tabu_hi, re_exp, u, it)) | (l < best_real);
                bv = choose_usize(take, v, bv);
                bu = choose_usize(take, u, bu);
                bl = choose_u32(take, l, bl);
            }
        }
    }
    if bl == u32::MAX { None } else { Some((bv, bu, bl)) }
}


struct FastCriticalBlocks {
    marks: Vec<usize>,
    pending: Vec<usize>,
    blocks: Vec<(usize, usize, usize)>,
}

impl FastCriticalBlocks {
    fn new(operations: usize) -> Self {
        Self {
            marks: vec![0; operations],
            pending: Vec::with_capacity(operations),
            blocks: Vec::new(),
        }
    }

    #[inline]
    fn tight(graph: &Graph, from: usize, to: usize, makespan: u32) -> bool {
        to != usize::MAX
            && graph.he(from) == graph.hd(to)
            && graph.hd(to) + graph.qe(to) == makespan
    }

    fn collect(
        &mut self,
        graph: &Graph,
        makespan: u32,
        iteration: usize,
        moves: &mut Vec<(usize, usize)>,
    ) {
        let visit = iteration + 1;
        self.pending.clear();
        self.blocks.clear();
        moves.clear();
        for &first in &graph.pre.job_off {
            if graph.hd(first) == 0 && graph.qe(first) == makespan {
                self.marks[first] = visit;
                self.pending.push(first);
            }
        }
        while let Some(op) = self.pending.pop() {
            let machine_next = graph.ms[op];
            let follows_machine = Self::tight(graph, op, machine_next, makespan);
            if follows_machine {
                let before = graph.mp[op];
                if before == usize::MAX || graph.he(before) != graph.hd(op) {
                    let mut last = machine_next;
                    while Self::tight(graph, last, graph.ms[last], makespan) {
                        last = graph.ms[last];
                    }
                    self.blocks.push((graph.op_machine[op], graph.mpos[op], graph.mpos[last]));
                }
                if self.marks[machine_next] != visit {
                    self.marks[machine_next] = visit;
                    self.pending.push(machine_next);
                }
            }
            let next_job = graph.js[op] as usize;
            if next_job < graph.pre.n_ops && Self::tight(graph, op, next_job, makespan)
                && self.marks[next_job] != visit
            {
                self.marks[next_job] = visit;
                self.pending.push(next_job);
            }
        }
        self.blocks.sort_unstable();
        for &(machine, start, last) in &self.blocks {
            moves.push((machine, start));
            if last - start >= 2 {
                moves.push((machine, last - 1));
            }
        }
    }
}


#[inline(always)]
fn fast_mirror_eval(g: &mut Graph, hg: &mut HGraph) -> Option<u32> {
    let mk = if g.pre.sparse_timing {
        let span = hg.evaluate_medium()?;
        hg.compute_tails_medium();
        span
    } else {
        let span = hg.evaluate_tracked_js()?;
        hg.compute_tails_tracked_js();
        span
    };
    if hg.chg_full {
        let n = g.pre.n_ops;
        for o in 0..n {
            unsafe {
                let h = *hg.head.get_unchecked(o);
                *g.heads.get_unchecked_mut(o) = h;
                *g.hend.get_unchecked_mut(o) = h + *hg.dur.get_unchecked(o);
                *g.qend.get_unchecked_mut(o) = *hg.qend.get_unchecked(o);
            }
        }
    }
    hg.chg_n = 0;
    hg.chg_full = false;
    Some(mk)
}


fn calendar_tabu_run<const SLACK_MOVES: bool>(
    g: &mut Graph, max_iter: usize, tenure: usize,
    full: bool, max_kicks: usize, fuel_floor: u64, rng: &mut SmallRng,
    hm: &HModel, use_gap: bool, abandon_above: u32, seed: &[u8; 32],
) -> Option<u32> {
    let fshift: u32 = 4;
    let mut cur_real = g.eval()?;
    let mut hg = HGraph::new(hm);
    // These timing buffers keep their allocations for the lifetime of this
    // search. Let the incremental evaluator write through to them.
    hg.bind_mirror(g.heads.as_mut_ptr(), g.hend.as_mut_ptr(), g.qend.as_mut_ptr());
    let mut inc = mirror_load(&mut hg, hm, g);
    if inc {
        match fast_mirror_eval(g, &mut hg) { Some(mk) => { debug_assert_eq!(mk, cur_real); cur_real = mk; } None => { inc = false; } }
        if !inc { cur_real = g.eval()?; }
    }
    let mut best_om: Vec<usize> = g.op_machine.clone();
    let mut best_ms: Vec<Vec<usize>> = g.machine_seq.clone();
    let mut best_real = cur_real;
    let mut re_exp: Vec<usize> = vec![0; g.pre.n_ops];
    let mut swap_tabu: HashMap<(usize, usize), usize> =
        HashMap::with_hasher(seeded_hasher(seed));
    let mut tabu_hi: Vec<usize> = vec![0; g.pre.n_ops];
    let mut freq: Vec<u32> = vec![0; g.pre.n_ops];
    let mut no_improve = 0usize;
    let mut kick_failed = false;
    let max_no_improve = if max_kicks > 0 { patience(g.pre) } else { 8 * tenure + 400 };
    let sweep_cap = sweep_cap(g.pre);
    let mut kicks_left = max_kicks;
    let n_ops = g.pre.n_ops;
    let mut blocks = FastCriticalBlocks::new(n_ops);
    let mut path: Vec<usize> = Vec::with_capacity(n_ops);
    let mut moves: Vec<(usize, usize)> = Vec::with_capacity(n_ops);
    let mut blk: Vec<(u32, u32)> = Vec::with_capacity(n_ops);

    for it in 0..max_iter {
        if use_gap && it == 15_000 && best_real > abandon_above { break; }
        if fuel_left() <= fuel_floor { break; }
        let ten = tenure + (no_improve >> 7).min(tenure * 2);
        critical_path_with_order(g, cur_real, &mut path, full && no_improve > 700 && it % 8 == 0);
        if path.len() < 2 { break; }
        if full {
            blocks.collect(g, cur_real, it, &mut moves);
        } else {
            n5_moves(g, &path, &mut moves, &mut blk);
        }
        if !SLACK_MOVES && moves.is_empty() { break; }

        let mut best_pos = (0usize, 0usize);
        let mut best_est = INF;
        let mut best_pair = (0usize, 0usize);
        let mut fb_pos = (0usize, 0usize);
        let mut fb_est = INF;
        let mut fb_pair = (0usize, 0usize);
        for &(m, p) in &moves {
            let seq = unsafe { g.machine_seq.get_unchecked(m) };
            let a = unsafe { *seq.get_unchecked(p) };
            let b = unsafe { *seq.get_unchecked(p + 1) };
            let pair = (a.min(b), a.max(b));
            let est = swap_estimate(g, m, p);
            let is_tabu = if unsafe { (*tabu_hi.get_unchecked(a) <= it) | (*tabu_hi.get_unchecked(b) <= it) } { false }
                          else { swap_tabu.get(&pair).map_or(false, |&exp| exp > it) };
            debug_assert_eq!(is_tabu, swap_tabu.get(&pair).map_or(false, |&exp| exp > it));
            let take = (!is_tabu | (est < best_real)) & (est < best_est);
            best_est = choose_u32(take, est, best_est);
            best_pos.0 = choose_usize(take, m, best_pos.0);
            best_pos.1 = choose_usize(take, p, best_pos.1);
            best_pair.0 = choose_usize(take, pair.0, best_pair.0);
            best_pair.1 = choose_usize(take, pair.1, best_pair.1);
            let take_fb = est < fb_est;
            fb_est = choose_u32(take_fb, est, fb_est);
            fb_pos.0 = choose_usize(take_fb, m, fb_pos.0);
            fb_pos.1 = choose_usize(take_fb, p, fb_pos.1);
            fb_pair.0 = choose_usize(take_fb, pair.0, fb_pair.0);
            fb_pair.1 = choose_usize(take_fb, pair.1, fb_pair.1);
        }
        let mut best_swap = (best_est < INF).then_some(best_pos);
        let fb_swap = (fb_est < INF).then_some(fb_pos);
        if SLACK_MOVES && no_improve > 20 && it % 4 == 0 {
            let offset = rng.gen_range(0..path.len());
            path.rotate_left(offset);
        }
        let mm = fast_machine_move::<SLACK_MOVES>(g, &path, best_real, &re_exp, it, &tabu_hi, sweep_cap);
        let mm_l = mm.map_or(INF, |(_, _, _, l)| l);

        let xs = if best_est >= cur_real && mm_l >= cur_real {
            fast_machine_swap::<SLACK_MOVES>(g, &path, best_real, &re_exp, it, &tabu_hi, sweep_cap)
        } else { None };
        let xs_l = xs.map_or(INF, |(_, _, l)| l);

        if best_swap.is_none() && mm.is_none() && xs.is_none() {
            if let Some((m, p)) = fb_swap {
                best_swap = Some((m, p));
                best_est = fb_est;
                best_pair = fb_pair;
            } else {
                break;
            }
        }
        let insertion = if full && no_improve > 300 && it % 8 == 0
            && cur_real <= best_est.min(mm_l).min(xs_l)
        {
            best_block_insertion(g, &moves, &swap_tabu, it, best_real, best_est.min(mm_l))
        } else {
            None
        };
        let mut insertion_revert = None;
        let mut mg_revert: Option<(usize, usize, usize, u32)> = None;
        let mut swap_revert: Option<(usize, usize)> = None;
        let mut xs_revert: Option<(usize, usize, usize, u32, usize, usize, usize, u32)> = None;
        let mut xs_hg: Option<((u32, usize, u32), (u32, usize, u32))> = None;
        let mut hg_old: (u32, usize, u32) = (0, 0, 0);
        if let Some((m, from, to)) = insertion {
            let op = g.machine_seq[m][from];
            let other = g.machine_seq[m][to];
            let lo = from.min(to);
            let hi = from.max(to);
            g.machine_seq[m].remove(from);
            g.machine_seq[m].insert(to, op);
            g.repair_span(m, lo.saturating_sub(1), (hi + 2).min(g.machine_seq[m].len()));
            if inc { hg.relocate_within(op, to); }
            swap_tabu.insert((op.min(other), op.max(other)), it + ten);
            tabu_hi[op] = tabu_hi[op].max(it + ten);
            tabu_hi[other] = tabu_hi[other].max(it + ten);
            insertion_revert = Some((m, from, to, op));
        } else if xs_l < (if SLACK_MOVES { best_est.min(mm_l) } else { cur_real }) {
            let (v, u, _) = xs.unwrap();
            let mv = g.op_machine[v];
            let k = g.op_machine[u];
            debug_assert_ne!(mv, k);
            debug_assert_eq!(Some(g.mpos[v]), g.machine_seq[mv].iter().position(|&x| x == v));
            debug_assert_eq!(Some(g.mpos[u]), g.machine_seq[k].iter().position(|&x| x == u));
            let pv = g.mpos[v];
            let pu = g.mpos[u];
            let dv_old = g.op_dur[v];
            let du_old = g.op_dur[u];
            let dv_new = g.pre.dur_on(v, k);
            let du_new = g.pre.dur_on(u, mv);
            g.machine_seq[mv][pv] = u;
            g.machine_seq[k][pu] = v;
            g.op_machine[v] = k;
            g.op_dur[v] = dv_new;
            g.op_machine[u] = mv;
            g.op_dur[u] = du_new;
            g.repair_adjacent(mv, pv);
            g.repair_adjacent(k, pu);
            if inc {
                let t1 = hg.reassign_at(v, k as u32, pu, dv_new);
                let t2 = hg.reassign_at(u, mv as u32, pv, du_new);
                xs_hg = Some((t1, t2));
            }
            let ten_v = ten + ((freq[v] >> fshift) as usize).min(ten);
            let ten_u = ten + ((freq[u] >> fshift) as usize).min(ten);
            re_exp[v] = it + ten_v;
            re_exp[u] = it + ten_u;
            freq[v] += 1;
            freq[u] += 1;
            if it + ten_v > tabu_hi[v] { tabu_hi[v] = it + ten_v; }
            if it + ten_u > tabu_hi[u] { tabu_hi[u] = it + ten_u; }
            xs_revert = Some((v, mv, pv, dv_old, u, k, pu, du_old));
        } else if mm_l < best_est {
            let (v, k, pos, _) = mm.unwrap();
            let m_old = g.op_machine[v];
            debug_assert_eq!(Some(g.mpos[v]), g.machine_seq[m_old].iter().position(|&x| x == v));
            let p_old = g.mpos[v];
            let old_dur = g.op_dur[v];
            let dt = g.pre.dur_on(v, k);
            g.machine_seq[m_old].remove(p_old);
            g.op_machine[v] = k;
            g.op_dur[v] = dt;
            g.machine_seq[k].insert(pos, v);
            g.repair_removal(m_old, p_old);
            g.repair_insertion(k, pos);
            if inc { hg_old = hg.reassign_at(v, k as u32, pos, dt); }
            let ten_v = ten + ((freq[v] >> fshift) as usize).min(ten);
            re_exp[v] = it + ten_v;
            freq[v] += 1;
            if it + ten_v > tabu_hi[v] { tabu_hi[v] = it + ten_v; }
            mg_revert = Some((v, m_old, p_old, old_dur));
        } else if let Some((m, p)) = best_swap {
            g.machine_seq[m].swap(p, p + 1);
            g.repair_adjacent(m, p);
            if inc { hg.swap_adjacent(best_pair.0 as u32, best_pair.1 as u32); }
            let ten_a = ten + ((freq[best_pair.0] >> fshift) as usize).min(ten);
            let ten_b = ten + ((freq[best_pair.1] >> fshift) as usize).min(ten);
            swap_tabu.insert(best_pair, it + ten_a.max(ten_b));
            freq[best_pair.0] += 1;
            freq[best_pair.1] += 1;
            if it + ten_a > tabu_hi[best_pair.0] { tabu_hi[best_pair.0] = it + ten_a; }
            if it + ten_b > tabu_hi[best_pair.1] { tabu_hi[best_pair.1] = it + ten_b; }
            swap_revert = Some((m, p));
        } else {
            break;
        }
        let ev = if inc { fast_mirror_eval(g, &mut hg) } else { g.eval() };
        if inc {
            if let Some((v, _, _, _)) = mg_revert { g.hend[v] = g.heads[v] + g.op_dur[v]; }
            if let Some((v, _, _, _, u, _, _, _)) = xs_revert {
                g.hend[v] = g.heads[v] + g.op_dur[v];
                g.hend[u] = g.heads[u] + g.op_dur[u];
            }
        }
        cur_real = match ev {
            Some(r) => r,
            None => {
                if let Some((m, from, to, op)) = insertion_revert {
                    let lo = from.min(to);
                    let hi = from.max(to);
                    g.machine_seq[m].remove(to);
                    g.machine_seq[m].insert(from, op);
                    g.repair_span(m, lo.saturating_sub(1), (hi + 2).min(g.machine_seq[m].len()));
                    if inc { hg.relocate_within(op, from); }
                } else if let Some((v, mv, pv, dv_old, u, k, pu, du_old)) = xs_revert {
                    debug_assert_eq!(g.machine_seq[mv][pv], u);
                    debug_assert_eq!(g.machine_seq[k][pu], v);
                    g.machine_seq[mv][pv] = v;
                    g.machine_seq[k][pu] = u;
                    g.op_machine[v] = mv;
                    g.op_dur[v] = dv_old;
                    g.op_machine[u] = k;
                    g.op_dur[u] = du_old;
                    g.repair_adjacent(mv, pv);
                    g.repair_adjacent(k, pu);
                    if inc { if let Some((t1, t2)) = xs_hg { hg.undo_reassign(u, t2); hg.undo_reassign(v, t1); } }
                } else if let Some((v, m_old, p_old, old_dur)) = mg_revert {
                    let k = g.op_machine[v];
                    debug_assert_eq!(Some(g.mpos[v]), g.machine_seq[k].iter().position(|&x| x == v));
                    let pn = g.mpos[v];
                    g.machine_seq[k].remove(pn);
                    g.op_machine[v] = m_old;
                    g.op_dur[v] = old_dur;
                    g.machine_seq[m_old].insert(p_old, v);
                    g.repair_removal(k, pn);
                    g.repair_insertion(m_old, p_old);
                    if inc { hg.undo_reassign(v, hg_old); }
                } else if let Some((m, p)) = swap_revert {
                    let a = g.machine_seq[m][p]; let b = g.machine_seq[m][p + 1];
                    g.machine_seq[m].swap(p, p + 1);
                    g.repair_adjacent(m, p);
                    if inc { hg.swap_adjacent(a as u32, b as u32); }
                }
                let ev2 = if inc { fast_mirror_eval(g, &mut hg) } else { g.eval() };
                if inc {
                    if let Some((v, _, _, _)) = mg_revert { g.hend[v] = g.heads[v] + g.op_dur[v]; }
                    if let Some((v, _, _, _, u, _, _, _)) = xs_revert {
                        g.hend[v] = g.heads[v] + g.op_dur[v];
                        g.hend[u] = g.heads[u] + g.op_dur[u];
                    }
                }
                match ev2 { Some(r) => r, None => break }
            }
        };
        if cur_real < best_real {
            best_real = cur_real;
            best_om.copy_from_slice(&g.op_machine);
            for (dst, src) in best_ms.iter_mut().zip(g.machine_seq.iter()) {
                dst.clear();
                dst.extend_from_slice(src);
            }
            no_improve = 0;
            kick_failed = false;
        } else {
            no_improve += 1;
            if no_improve >= max_no_improve {
                if kicks_left == 0 || kick_failed {
                    break;
                }
                g.reset(&best_om, &best_ms);
                kick_critical(g, 3 + (max_kicks - kicks_left), rng, &mut path, &mut moves);
                if inc { inc = mirror_load(&mut hg, hm, g); }
                cur_real = match if inc { fast_mirror_eval(g, &mut hg) } else { g.eval() } { Some(r) => r, None => break };
                re_exp.fill(0);
                swap_tabu.clear();
                for h in tabu_hi.iter_mut() { *h = 0; }
                no_improve = 0;
                kicks_left -= 1;
                kick_failed = true;
            }
        }
    }
    g.reset(&best_om, &best_ms);
    g.eval();
    Some(best_real)
}


// Keep the machine order outside the window. Build the inside as an active
// schedule, allowing a new operation to fill a gap left by another job.
fn reverse_calendar_window(
    graph: &mut Graph,
    makespan: u32,
    width: u32,
    center: u32,
    method: usize,
    rng: &mut SmallRng,
) -> Option<u32> {
    let pre = graph.pre;
    // Earliest starts and latest starts both respect every existing arc.
    // A cut through their interpolation keeps the fixed prefix closed.
    let fraction = [0, 3, 6, 2, 5, 7, 1, 4][method % 8];
    let key: Vec<_> = (0..pre.n_ops).map(|op| {
        let head = graph.hd(op);
        let latest = makespan.saturating_sub(graph.qe(op));
        head + latest.saturating_sub(head) * fraction / 8
    }).collect();
    let start = center.saturating_sub(width / 2);
    let end = start.saturating_add(width);
    let mut next = pre.job_off.clone();
    let mut stop = next.clone();
    let mut ready = vec![0; pre.num_jobs];
    let mut open = vec![0; pre.num_machines];
    let mut machine_due = vec![makespan; pre.num_machines];
    let mut choices = Vec::with_capacity(pre.num_jobs);
    let mut assignment = graph.op_machine.clone();
    let mut interior = vec![Vec::new(); pre.num_machines];
    let mut remaining = 0;
    for (job, &first) in pre.job_off.iter().enumerate() {
        let job_end = first + pre.job_nops[job];
        let prefix = (first..job_end).find(|&op| key[op] >= start).unwrap_or(job_end);
        let suffix = (prefix..job_end).find(|&op| key[op] >= end).unwrap_or(job_end);
        next[job] = prefix;
        stop[job] = suffix;
        remaining += suffix - prefix;
        if prefix > first {
            ready[job] = graph.he(prefix - 1);
        }
    }
    if !(12..=440).contains(&remaining) {
        return None;
    }
    for (machine, row) in graph.machine_seq.iter().enumerate() {
        let at = row.partition_point(|&op| key[op] < start);
        if at > 0 {
            open[machine] = graph.he(row[at - 1]);
        }
        if let Some(&suffix) = row.iter().find(|&&op| key[op] >= end) {
            machine_due[machine] = makespan.saturating_sub(graph.qe(suffix));
        }
    }
    // A placement changes one machine calendar and advances one job. Keep
    // the other job-head proposals until a calendar they can use changes.
    let mut proposed = vec![None; pre.num_jobs];
    let durations = [1i64, 1, 2, 3, 1, 2];
    let deadline_weight = [2i64, 4, 6, 3, 5, 7][method % 6];
    let fidelity = [2i64, 5, 0, 4, 8, 1][method % 6];
    for _ in 0..remaining {
        choices.clear();
        let mut earliest = u32::MAX;
        for (job, &op) in next.iter().enumerate() {
            if op == stop[job] { continue; }
            let latest = makespan.saturating_sub(graph.qe(op)).saturating_add(graph.du(op));
            let (best, second) = if let Some(previous) = proposed[job] {
                previous
            } else {
                let mut best = (i64::MAX, u32::MAX, u32::MAX, 0, 0);
                let mut second = i64::MAX;
                for &(machine, duration) in pre.eligible(op) {
                    let row: &Vec<(u32, u32, usize)> = &interior[machine];
                    let release = ready[job].max(open[machine]);
                    let mut at = row.partition_point(|interval| interval.1 <= release);
                    let mut from = release;
                    while let Some(&(a, b, _)) = row.get(at) {
                        if from + duration <= a { break; }
                        from = from.max(b);
                        at += 1;
                    }
                    let to = from + duration;
                    let conflict = to.saturating_sub(latest).max(to.saturating_sub(machine_due[machine]));
                    let change = (machine != graph.op_machine[op]) as i64;
                    let delay = to.saturating_sub(graph.he(op));
                    let priority = 14 * i64::from(to) + deadline_weight * i64::from(conflict)
                        + fidelity * (i64::from(delay) + change * i64::from(duration) / 7);
                    let candidate = (priority, to, from, machine, at);
                    if candidate < best {
                        second = best.0;
                        best = candidate;
                    } else {
                        second = second.min(priority);
                    }
                }
                proposed[job] = Some((best, second));
                (best, second)
            };
            let (_, to, from, machine, at) = best;
            earliest = earliest.min(to);
            let urgency = i64::from(latest) - i64::from(to);
            let regret = second.saturating_sub(best.0).min(i64::from(graph.du(op)) * 7);
            let delay = i64::from(to.saturating_sub(graph.he(op)));
            let tail = i64::from(graph.qe(op));
            let priority = 4 * urgency - durations[method % 6] * tail + delay - regret;
            choices.push((priority, rng.gen::<u32>(), from, to, job, machine, at));
        }
        let allowance = (width / (65 + 15 * (method % 3) as u32)).max(4);
        choices.retain(|c| c.2 <= earliest + allowance);
        let count = (if method % 4 == 0 { 1 } else { 2 + method / 6 % 3 }).min(choices.len());
        if count < choices.len() {
            choices.select_nth_unstable(count);
        }
        choices[..count].sort_unstable();
        let index = rng.gen_range(0..count);
        let (_, _, from, to, job, machine, at) = choices[index];
        let op = next[job];
        assignment[op] = machine;
        interior[machine].insert(at, (from, to, op));
        ready[job] = to;
        next[job] += 1;
        proposed[job] = None;
        for (other, &pending) in next.iter().enumerate() {
            if pending < stop[other] && pre.dur_on(pending, machine) != u32::MAX {
                proposed[other] = None;
            }
        }
    }

    let order: Vec<Vec<usize>> = graph.machine_seq.iter().zip(interior).map(|(row, middle)| {
        row.iter().copied().take_while(|&op| key[op] < start)
            .chain(middle.into_iter().map(|(_,_,op)|op))
            .chain(row.iter().copied().filter(|&op| key[op] >= end))
            .collect()
    }).collect();
    graph.reset(&assignment, &order);
    graph.eval()
}

fn reverse_calendar_search(
    challenge: &Challenge,
    pre: &Pre,
    seed: &Solution,
    fuel_floor: u64,
    count: usize,
    strategy: usize,
) -> Option<(Solution,u32)> {
    let (mut assignment, mut order) = schedule_order(pre, seed);
    let mut graph = Graph::new(pre, assignment.clone(), order.clone());
    let mut makespan = graph.eval()?;
    let mut result = None;
    let model = HModel::build(challenge);
    let mut path = Vec::new();
    let mut rng = SmallRng::seed_from_u64(
        u64::from_le_bytes(challenge.seed[..8].try_into().unwrap())
            ^ ((strategy as u64).wrapping_add(1)).wrapping_mul(0x517cc1b727220a95)
    );
    let mut stagnant = 0;
    let mut alternate: Option<(Vec<usize>, Vec<Vec<usize>>, usize)> = None;
    for attempt in 0..count {
        if fuel_left() <= fuel_floor { break; }
        let alternative = if attempt % 6 >= 3 && stagnant >= 3 { alternate.as_ref() } else { None };
        let base = if let Some((a,b,_)) = alternative {
            graph.reset(a,b);
            graph.eval()?
        } else {
            graph.reset(&assignment, &order);
            graph.eval()?
        };
        critical_path_with_order(&graph, base, &mut path, (attempt+strategy)%3==2);
        if path.is_empty() { break; }
        let zone=attempt % 5;
        let origin=path.len()*zone/5;
        let limit=(path.len()*(zone+2)/5).min(path.len()).max(origin+1);
        let op = path[rng.gen_range(origin..limit)];
        let center = graph.hd(op);
        let width = makespan / [13, 17, 11, 19, 9, 22, 7, 25][(attempt+strategy)%8];
        let Some(candidate) = reverse_calendar_window(&mut graph, base, width, center, strategy+attempt, &mut rng) else { continue; };
        if candidate > makespan + if stagnant<5 { makespan / 62 } else { makespan / 28 } {
            stagnant+=1;
            continue;
        }
        let still = fuel_left().saturating_sub(fuel_floor);
        let allowance = (4_100_000_000 + (attempt%3 == 2) as u64 * 1_800_000_000).min(still);
        let next_floor = fuel_left().saturating_sub(allowance).max(fuel_floor);
        let tenure = 6 + pre.num_jobs/4 + attempt%11;
        let span = calendar_tabu_run::<false>(&mut graph, if stagnant<4 {8500} else {18_000}, tenure, true, 1, next_floor,
            &mut rng, &model, false, INF, &challenge.seed).unwrap_or(candidate);
        if span < makespan {
            makespan = span;
            assignment.copy_from_slice(&graph.op_machine);
            order.clone_from_slice(&graph.machine_seq);
            result = Some((graph.to_solution(),span));
            stagnant = 0;
        } else {
            if span <= makespan + makespan / 280 && (stagnant<4 || (attempt+stagnant)%3 == 1) {
                let difference = graph.op_machine.iter().zip(&assignment).filter(|(a,b)|a!=b).count();
                let rank = (span-makespan) as usize + pre.n_ops.saturating_sub(difference)/13;
                let take=alternate.as_ref().is_none_or(|(_,_,score)|rank<=*score+1 || stagnant>7);
                if take && difference>=3 {
                    alternate=Some((graph.op_machine.clone(),graph.machine_seq.clone(),rank));
                }
            }
            stagnant += 1;
        }
    }
    result
}




fn finish_with_calendars(
    challenge: &Challenge,
    pre: &Pre,
    seed: &Solution,
    finishing_gain: u32,
    floor: u64,
) -> Option<(Solution, u32)> {
    if fuel_left() <= floor {
        return None;
    }
    let (assignment, order) = schedule_order(pre, seed);
    let mut graph = Graph::new(pre, assignment, order);
    let span = graph.eval()?;
    let mut path = Vec::new();
    critical_path(&graph, span, &mut path);
    let transitions = path.windows(2).filter(|pair| {
        graph.op_machine[pair[0]] != graph.op_machine[pair[1]]
    }).count();
    // A local calendar is most useful on an alternating path with a few
    // substantial blocks. Leave fragmented paths to the existing search.
    if transitions < 2 || transitions >= 18 || transitions * 10 > path.len() * 3 {
        return None;
    }
    let largest_work = graph.machine_seq.iter().map(|row| {
        row.iter().map(|&op| u64::from(graph.du(op))).sum::<u64>()
    }).max().unwrap_or(0);
    let utilization = 1000 * largest_work / u64::from(span).max(1);
    let (method, allowance) = match utilization {
        0..=938 => (1, 32_000_000_000),
        990.. => (2, 31_000_000_000),
        _ => {
            let local_floor = floor.max(fuel_left().saturating_sub(12_000_000_000));
            return calendar_search(challenge, pre, seed, local_floor, 11, 2);
        }
    };
    // A large improvement in the previous phase is evidence that the
    // incumbent's strongest bottleneck has already changed.
    if finishing_gain > span / 430 {
        return None;
    }
    let local_floor = floor.max(fuel_left().saturating_sub(allowance));
    let mut reversed = challenge.clone();
    for route in &mut reversed.product_processing_times {
        route.reverse();
    }
    let reversed_pre = Pre::build(&reversed);
    let seed = reflect_schedule(challenge, &graph.to_solution(), span);
    reverse_calendar_search(&reversed, &reversed_pre, &seed, local_floor, 32, method)
        .map(|(schedule, makespan)| (reflect_schedule(&reversed, &schedule, makespan), makespan))
}

fn slack_polish(challenge: &Challenge, forward_pre: &Pre, seed: &Solution, floor: u64) -> Option<Solution> {
    let mut best = seed.clone();
    let original = solution_makespan(forward_pre, seed)?;
    let mut span = original;
    let mut rng = SmallRng::from_seed(challenge.seed);
    let mut reverse = challenge.clone();
    for row in &mut reverse.product_processing_times { row.reverse(); }
    let backward_pre = Pre::build(&reverse);
    let forward_model = HModel::build(challenge);
    let backward_model = HModel::build(&reverse);
    for pass in 0..3 {
        if fuel_left() <= floor { break; }
        let backwards = pass % 2 == 0;
        let (pre,model,starting) = if backwards {
            (&backward_pre,&backward_model,reflect_schedule(challenge,&best,span))
        } else {
            (forward_pre,&forward_model,best.clone())
        };
        let (a,b) = schedule_order(pre,&starting);
        let mut graph = Graph::new(pre,a,b);
        if pass >= 2 {
            graph.eval()?;
            kick_critical(&mut graph,pass+1,&mut rng,&mut Vec::new(),&mut Vec::new());
        }
        if let Some(found) = calendar_tabu_run::<true>(&mut graph,15_000,9+pass*2,true,2,floor,&mut rng,model,false,INF,&challenge.seed) {
            if found < span {
                let schedule = graph.to_solution();
                best = if backwards { reflect_schedule(&reverse,&schedule,found) } else { schedule };
                span = found;
            }
        }
    }
    (span<original).then_some(best)
}

#[derive(Clone, Copy)]
struct RouteSwap {
    a: usize,
    b: usize,
    len: usize,
}

fn swap_fragment(g: &mut Graph, mv: RouteSwap) {
    for i in 0..mv.len {
        let a = mv.a + i;
        let b = mv.b + i;
        let ma = g.op_machine[a];
        let mb = g.op_machine[b];
        let pa = g.mpos[a];
        let pb = g.mpos[b];
        g.machine_seq[ma][pa] = b;
        g.machine_seq[mb][pb] = a;
        g.op_machine.swap(a, b);
        g.mpos.swap(a, b);
        g.op_dur[a] = g.pre.dur_on(a, mb);
        g.op_dur[b] = g.pre.dur_on(b, ma);
    }
    g.sync_arcs();
}

fn fragment_search(c: &Challenge, p: &Pre, s: &Solution, floor: u64) -> Option<Solution> {
    let (a, b) = schedule_order(p, s);
    let mut g = Graph::new(p, a, b);
    let initial = g.eval()?;
    let mut best = initial;
    let mut incumbent = (g.op_machine.clone(), g.machine_seq.clone());
    let mut rng = SmallRng::from_seed(c.seed);
    let model = HModel::build(c);
    let mut path = Vec::new();
    for pass in 0..64 {
        if fuel_left() <= floor {
            break;
        }
        g.reset(&incumbent.0, &incumbent.1);
        let base = g.eval()?;
        critical_path_with_order(&g, base, &mut path, pass % 2 == 0);
        let mut choices = Vec::new();
        for _ in 0..8 {
            let a = path[rng.gen_range(0..path.len())];
            let ja = p.op_job[a];
            let length = (p.job_nops[ja] - p.op_idx[a]).min(1 + rng.gen_range(1..12));
            let ma = g.op_machine[a];
            let ra = job_pred_end(&g, a);
            for b in 0..p.n_ops {
                let jb = p.op_job[b];
                if ja == jb || g.hd(a).abs_diff(g.hd(b)) > base / 9 {
                    continue;
                }
                let rb = job_pred_end(&g, b);
                if ra > g.hd(b) + base / 90 || rb > g.hd(a) + base / 90 {
                    continue;
                }
                let mb = g.op_machine[b];
                if p.dur_on(a, mb) == u32::MAX || p.dur_on(b, ma) == u32::MAX {
                    continue;
                }
                let mut gain = 0i64;
                for i in 0..length.min(p.job_nops[jb] - p.op_idx[b]) {
                    let (x, y) = (a + i, b + i);
                    let dx = p.dur_on(x, g.op_machine[y]);
                    let dy = p.dur_on(y, g.op_machine[x]);
                    if dx == u32::MAX || dy == u32::MAX {
                        break;
                    }
                    gain += i64::from(g.du(x)) + i64::from(g.du(y)) - i64::from(dx) - i64::from(dy);
                    let end = g.he(x).max(g.he(y));
                    let qa = job_succ_tail(&g, x);
                    let qb = job_succ_tail(&g, y);
                    let late = (g.he(y) + qa).max(g.he(x) + qb).saturating_sub(base);
                    let early = ra.saturating_sub(g.hd(b)) + rb.saturating_sub(g.hd(a));
                    let rank = 3 * i64::from(late + early)
                        - gain
                        - i64::from(end.saturating_sub(g.he(x)).min(32))
                        + rng.gen_range(0..45);
                    choices.push((rank, RouteSwap { a, b, len: i + 1 }));
                }
            }
        }
        choices.sort_unstable_by_key(|&(rank, mv)| (rank, mv.a, mv.b, mv.len));
        let mut selected = None;
        for (_, mv) in choices.iter().skip((pass % 4) * 4).take(18) {
            swap_fragment(&mut g, *mv);
            if let Some(span) = g.eval() {
                let key = (span, rng.gen::<u32>());
                if selected.as_ref().is_none_or(|(old, _)| key < *old) {
                    selected = Some((key, *mv));
                }
            }
            swap_fragment(&mut g, *mv);
        }
        if let Some(((span, _), mv)) = selected {
            if span > base + base / 60 {
                continue;
            }
            swap_fragment(&mut g, mv);
            let real = calendar_tabu_run::<true>(
                &mut g,
                5500,
                12 + pass % 9,
                true,
                1,
                floor,
                &mut rng,
                &model,
                false,
                INF,
                &c.seed,
            )?;
            if real <= best {
                best = real;
                incumbent = (g.op_machine.clone(), g.machine_seq.clone());
            }
        }
    }
    if best >= initial {
        return None;
    }
    g.reset(&incumbent.0, &incumbent.1);
    g.eval()?;
    Some(g.to_solution())
}

#[derive(Clone, Copy)]
struct OperationShift {
    op: usize,
    to: usize,
    pos: usize,
}
fn apply_shift(graph: &mut Graph, proposal: OperationShift) -> OperationShift {
    let op = proposal.op;
    let old = graph.op_machine[op];
    let was = graph.mpos[op];
    graph.machine_seq[old].remove(was);
    graph.repair_removal(old, was);
    graph.machine_seq[proposal.to].insert(proposal.pos, op);
    graph.op_machine[op] = proposal.to;
    graph.op_dur[op] = graph.pre.dur_on(op, proposal.to);
    graph.repair_insertion(proposal.to, proposal.pos);
    OperationShift {
        op,
        to: old,
        pos: was,
    }
}
// Trial moves only need forward completion times. Reverse distances are
// refreshed once after accepting a move.
struct TrialFinishes {
    ends: Vec<u32>,
    degree: Vec<u8>,
    ready: Vec<usize>,
}
impl TrialFinishes {
    fn new(count: usize) -> Self {
        Self {
            ends: vec![0; count],
            degree: vec![0; count],
            ready: Vec::with_capacity(count),
        }
    }
    fn score(&mut self, graph: &Graph, cut: u32, limit: u32) -> Option<(u32, u64)> {
        self.ends.fill(0);
        self.degree.copy_from_slice(&graph.indeg0);
        self.ready.clear();
        for &op in &graph.pre.job_off {
            if self.degree[op] == 0 {
                self.ready.push(op);
            }
        }
        let mut cursor = 0;
        let mut span = 0;
        while cursor < self.ready.len() {
            let op = self.ready[cursor];
            cursor += 1;
            let end = self.ends[op] + graph.du(op);
            if end > limit {
                return None;
            }
            self.ends[op] = end;
            span = span.max(end);
            for next in [graph.js[op] as usize, graph.ms[op]] {
                if next >= graph.pre.n_ops {
                    continue;
                }
                self.ends[next] = self.ends[next].max(end);
                self.degree[next] -= 1;
                if self.degree[next] == 0 {
                    self.ready.push(next);
                }
            }
        }
        if cursor != graph.pre.n_ops {
            return None;
        }
        let lateness = |&op: &usize| u64::from(self.ends[op].saturating_sub(cut)).pow(2);
        let jobs: u64 = graph
            .pre
            .job_off
            .iter()
            .zip(&graph.pre.job_nops)
            .map(|(&a, &n)| lateness(&(a + n - 1)))
            .sum();
        let machines: u64 = graph
            .machine_seq
            .iter()
            .filter_map(|row| row.last())
            .map(lateness)
            .sum();
        Some((
            span,
            jobs + machines + 5 * u64::from(span.saturating_sub(cut)).pow(2),
        ))
    }
}
fn search_late_finishes(
    challenge: &Challenge,
    pre: &Pre,
    seed: &Solution,
    floor: u64,
) -> Option<Solution> {
    let (a, b) = schedule_order(pre, seed);
    let mut graph = Graph::new(pre, a, b);
    let initial = graph.eval()?;
    let mut best = initial;
    let mut best_state = seed.clone();
    let mut rng = SmallRng::from_seed(challenge.seed);
    let model = HModel::build(challenge);
    let mut warm = best_state.clone();
    let mut tabu = vec![0usize; pre.n_ops];
    let mut trial = TrialFinishes::new(pre.n_ops);
    for phase in 0..50 {
        if fuel_left() <= floor {
            break;
        }
        // Spend the extended budget only after an initial improvement.
        if phase == 4 && best == initial {
            break;
        }
        if phase % 4 == 0 {
            warm = best_state.clone();
        }
        let (a, b) = schedule_order(pre, &warm);
        graph.reset(&a, &b);
        let mut current = graph.eval()?;
        let cut = best.saturating_sub(best / [22, 35, 55, 70][phase % 4]);
        for step in 0..75 {
            if fuel_left() <= floor {
                break;
            }
            let iteration = phase * 100 + step + 1;
            let radius = [8, 30, 60, 100][(phase + step / 7) % 4];
            let near_critical: Vec<_> = (0..pre.n_ops)
                .filter(|&op| {
                    current.saturating_sub(graph.hd(op) + graph.qe(op)) <= radius
                        && tabu[op] <= iteration
                })
                .collect();
            if near_critical.is_empty() {
                break;
            }
            let mut samples = Vec::new();
            for _ in 0..12 {
                let op = near_critical[rng.gen_range(0..near_critical.len())];
                let old = graph.op_machine[op];
                let (to, _) = pre.eligible(op)[rng.gen_range(0..pre.eligible(op).len())];
                let row = &graph.machine_seq[to];
                let pos = graph.mpos[op];
                if old == to && row.len() < 2 {
                    continue;
                }
                let last = row.len() - usize::from(old == to);
                let anchor = if old == to {
                    pos
                } else {
                    row.partition_point(|&o| graph.hd(o) < graph.hd(op))
                };
                let width = if step % 5 == 0 { 10 } else { 3 };
                let destination =
                    rng.gen_range(anchor.saturating_sub(width)..=(anchor + width).min(last));
                if old != to || destination != pos {
                    samples.push(OperationShift {
                        op,
                        to,
                        pos: destination,
                    });
                }
            }
            let mut chosen = None;
            for proposal in samples {
                let undo = apply_shift(&mut graph, proposal);
                if let Some((span, soft)) = trial.score(&graph, cut, best + best / 45) {
                    let scale = if step % 9 < 6 { 100u64 } else { 2000 };
                    let key = soft / scale + u64::from(span) * [270, 60, 20][phase % 3];
                    if chosen.is_none_or(|(score, _)| key < score) {
                        chosen = Some((key, proposal));
                    }
                }
                apply_shift(&mut graph, undo);
            }
            if let Some((_, proposal)) = chosen {
                apply_shift(&mut graph, proposal);
                current = graph.eval()?;
                tabu[proposal.op] = iteration + 5 + rng.gen_range(0..8);
                if current < best {
                    best = current;
                    best_state = graph.to_solution();
                }
            } else {
                current = graph.eval()?;
            }
        }
        let span = calendar_tabu_run::<true>(
            &mut graph,
            11_500,
            10 + (phase * 5) % 17,
            true,
            1,
            floor,
            &mut rng,
            &model,
            false,
            INF,
            &challenge.seed,
        )?;
        if span <= best + best / 70 {
            warm = graph.to_solution();
            if span < best {
                best = span;
                best_state = warm.clone();
            }
        }
    }
    (best < initial).then_some(best_state)
}

fn balance_finishes(challenge: &Challenge, pre: &Pre, seed: &Solution) -> Option<Solution> {
    let span = solution_makespan(pre, seed)?;
    let (assign, _) = schedule_order(pre, seed);
    let mut load = vec![0u64; pre.num_machines];
    for (op, &machine) in assign.iter().enumerate() {
        load[machine] += u64::from(pre.dur_on(op, machine));
    }
    let busiest = *load.iter().max()?;
    if busiest == u64::from(span) {
        // With continuous busy time, transferring work is the only way to
        // shorten this machine's completion time.
        let floor = fuel_left().saturating_sub(45_000_000_000).max(FUEL_STOP);
        return fragment_search(challenge, pre, seed, floor);
    }
    if busiest * 100 < u64::from(span) * 98 {
        return None;
    }
    let floor = fuel_left().saturating_sub(80_000_000_000).max(FUEL_STOP);
    let mut reversed = challenge.clone();
    for row in &mut reversed.product_processing_times {
        row.reverse();
    }
    let backwards = reflect_schedule(challenge, seed, span);
    let backwards_pre = Pre::build(&reversed);
    let found = search_late_finishes(&reversed, &backwards_pre, &backwards, floor)?;
    let result = solution_makespan(&backwards_pre, &found)?;
    Some(reflect_schedule(&reversed, &found, result))
}

#[derive(Clone, Copy, Default)]
struct SlotBooking {
    machine: usize,
    start: usize,
    ticks: usize,
}
struct SlotPlanner {
    horizon: usize,
    unit: u32,
    use_time: Vec<i32>,
    price: Vec<i32>,
    prefix: Vec<i64>,
    route: Vec<SlotBooking>,
    trail: Vec<(u16, u16)>,
    cost: Vec<i64>,
    next: Vec<i64>,
}
impl SlotPlanner {
    fn new(p: &Pre, bins: usize, span: u32) -> Self {
        let width = bins + 1;
        Self {
            horizon: bins,
            unit: span.div_ceil(bins as u32).max(1),
            use_time: vec![0; width * p.num_machines],
            price: vec![0; width * p.num_machines],
            prefix: vec![0; width * p.num_machines],
            route: vec![SlotBooking::default(); p.n_ops],
            trail: vec![(0, 0); width * p.n_ops],
            cost: vec![0; width],
            next: vec![0; width],
        }
    }
    fn book(&mut self, p: &Pre, op: usize, sign: i32) {
        let r = self.route[op];
        if r.ticks == 0 {
            return;
        }
        let offset = r.machine * (self.horizon + 1);
        let d = p.dur_on(op, r.machine);
        let ticks = r.ticks as i32;
        let scaled = (32 * d / self.unit) as i32;
        for t in 0..r.ticks {
            self.use_time[offset + r.start + t] += sign * ((scaled + (t as i32)) / ticks);
        }
    }
    // Sum the overload from other jobs that each booking encounters. Looking
    // at excess capacity over time lets a sweep repair the bookings that can
    // actually relieve contention before revisiting settled job routes.
    fn booking_pressure(&self, p: &Pre, job: usize) -> i64 {
        let width = self.horizon + 1;
        let first = p.job_off[job];
        let mut pressure = 0i64;
        for op in first..first + p.job_nops[job] {
            let booking = self.route[op];
            let begin = booking.machine * width + booking.start;
            for &load in &self.use_time[begin..begin + booking.ticks] {
                pressure += i64::from((load - 32).max(0));
            }
        }
        pressure
    }
    fn assign(
        &mut self,
        p: &Pre,
        j: usize,
        phase: usize,
        old: bool,
        rng: &mut SmallRng,
    ) -> Option<()> {
        let n = self.horizon;
        let w = n + 1;
        let first = p.job_off[j];
        let count = p.job_nops[j];
        if old {
            for o in first..first + count {
                self.book(p, o, -1);
            }
        }
        for k in 0..p.num_machines {
            let b = k * w;
            let mut sum = 0i64;
            for t in 0..n {
                let load = self.use_time[b + t];
                let price = self.price[b + t];
                sum += i64::from((load * 3 / 4 + (load - 24).max(0) * 4 + price).max(0));
                self.prefix[b + t + 1] = sum;
            }
        }
        self.cost.fill(0);
        let mut random = vec![0i32; w];
        for x in &mut random {
            *x = rng.gen_range(0..12);
        }
        random.extend_from_within(..);
        let rounded = |duration: u32, frac: u32| {
            ((duration.saturating_add(self.unit * frac / 100)) / self.unit).max(1) as usize
        };
        let frac_for = |op: usize| 1 + ((op * 197 + phase / 8 * 37) % 100) as u32;
        let minimum: Vec<_> = (first..first + count).map(|op| {
            p.eligible(op).iter().map(|&(_,d)| rounded(d, frac_for(op))).min().unwrap_or(n+1)
        }).collect();
        let mut remaining: usize = minimum.iter().sum();
        if remaining > n {
            if old {
                for op in first..first+count { self.book(p, op, 1); }
            }
            return None;
        }
        let big = 1i64 << 50;
        let mut earliest = 0;
        for op in first..first + count {
            let min_ticks = minimum[op-first];
            remaining -= min_ticks;
            let deadline = n - remaining;
            let noise = &random[op % w..op % w + w];
            let bias = if phase % 3 == 0 && old { 8 } else { 0 };
            self.next[earliest+min_ticks..=deadline].fill(big);
            for &(m, d) in p.eligible(op) {
                let frac = 1 + ((op * 197 + phase / 8 * 37) % 100) as u32;
                let ticks =
                    ((d.saturating_add(self.unit * frac / 100)) / self.unit).max(1) as usize;
                if earliest + ticks > deadline {
                    continue;
                }
                let b = m * w;
                let dur = self.unit.max(1);
                let scale = (32 * d / dur).max(1) as i64;
                let divisor = ticks as u64 * 32;
                let reciprocal = (u64::MAX / divisor) + 1;
                let attr = self.route[op];
                let routecost = i64::from(d) * (1 + (phase % 3) as i64);
                let prior = if m == attr.machine { 0 } else { bias * 3 };
                for t in earliest..=deadline - ticks {
                    let end = t + ticks;
                    let sum = self.prefix[b + end] - self.prefix[b + t];
                    let value = (sum * scale) as u64;
                    let upper = ((u128::from(value) * u128::from(reciprocal)) >> 64) as u64;
                    let cost = upper - u64::from(upper * divisor > value);
                    let merit = self.cost[t]
                        + cost as i64
                        + routecost
                        + prior
                        + i64::from(noise[t])
                        + if bias == 0 {
                            0
                        } else {
                            (t.abs_diff(attr.start) as i64).min(12) * bias
                        };
                    if merit < self.next[end] {
                        self.next[end] = merit;
                        self.trail[op * w + end] = (t as u16, m as u16);
                    }
                }
            }
            earliest += min_ticks;
            let mut last = earliest;
            let mut val = big;
            for t in earliest..=deadline {
                if self.next[t] < val {
                    val = self.next[t];
                    last = t;
                } else if val < big {
                    self.trail[op * w + t] = (u16::MAX, last as u16);
                }
                self.cost[t] = val;
            }
        }
        if self.cost[n] >= big {
            if old {
                for o in first..first + count {
                    self.book(p, o, 1);
                }
            }
            return None;
        }
        let mut end = n;
        for op in (first..first + count).rev() {
            let (mut t, mut m) = self.trail[op * w + end];
            if t == u16::MAX {
                end = m as usize;
                (t, m) = self.trail[op * w + end];
            }
            let start = t as usize;
            self.route[op] = SlotBooking {
                machine: m as usize,
                start,
                ticks: end - start,
            };
            end = start;
        }
        for o in first..first + count {
            self.book(p, o, 1);
        }
        Some(())
    }
    fn assign_full_grid(
        &mut self,
        p: &Pre,
        j: usize,
        phase: usize,
        old: bool,
        rng: &mut SmallRng,
    ) -> Option<()> {
        let n = self.horizon;
        let w = n + 1;
        let first = p.job_off[j];
        let count = p.job_nops[j];
        if old {
            for o in first..first + count {
                self.book(p, o, -1);
            }
        }
        for k in 0..p.num_machines {
            let b = k * w;
            let mut sum = 0i64;
            for t in 0..n {
                let load = self.use_time[b + t];
                let price = self.price[b + t];
                sum += i64::from((load * 3 / 4 + (load - 24).max(0) * 4 + price).max(0));
                self.prefix[b + t + 1] = sum;
            }
        }
        self.cost.fill(0);
        let mut random = vec![0i32; w];
        for x in &mut random {
            *x = rng.gen_range(0..12);
        }
        let big = 1i64 << 50;
        for op in first..first + count {
            let bias = if phase % 3 == 0 && old { 8 } else { 0 };
            self.next.fill(big);
            for &(m, d) in p.eligible(op) {
                let frac = 1 + ((op * 197 + phase / 8 * 37) % 100) as u32;
                let ticks =
                    ((d.saturating_add(self.unit * frac / 100)) / self.unit).max(1) as usize;
                if ticks > n {
                    continue;
                }
                let b = m * w;
                let dur = self.unit.max(1);
                let scale = (32 * d / dur).max(1) as i64;
                let attr = self.route[op];
                let routecost = i64::from(d) * (1 + (phase % 3) as i64);
                let prior = if m == attr.machine { 0 } else { bias * 3 };
                for t in 0..=n - ticks {
                    let end = t + ticks;
                    let sum = self.prefix[b + end] - self.prefix[b + t];
                    let merit = self.cost[t]
                        + sum * scale / (ticks as i64 * 32)
                        + routecost
                        + prior
                        + i64::from(random[(t + op) % w])
                        + if bias == 0 {
                            0
                        } else {
                            (t.abs_diff(attr.start) as i64).min(12) * bias
                        };
                    if merit < self.next[end] {
                        self.next[end] = merit;
                        self.trail[op * w + end] = (t as u16, m as u16);
                    }
                }
            }
            let mut last = 0;
            let mut val = big;
            for t in 0..=n {
                if self.next[t] < val {
                    val = self.next[t];
                    last = t;
                } else if val < big {
                    self.trail[op * w + t] = (u16::MAX, last as u16);
                }
                self.cost[t] = val;
            }
        }
        if self.cost[n] >= big {
            if old {
                for o in first..first + count {
                    self.book(p, o, 1);
                }
            }
            return None;
        }
        let mut end = n;
        for op in (first..first + count).rev() {
            let (mut t, mut m) = self.trail[op * w + end];
            if t == u16::MAX {
                end = m as usize;
                (t, m) = self.trail[op * w + end];
            }
            let start = t as usize;
            self.route[op] = SlotBooking {
                machine: m as usize,
                start,
                ticks: end - start,
            };
            end = start;
        }
        for o in first..first + count {
            self.book(p, o, 1);
        }
        Some(())
    }
    fn decode(&self, p: &Pre, phase: usize, rng: &mut SmallRng, backward: bool) -> (Vec<usize>, Vec<Vec<usize>>) {
        let mut todo: Vec<_> = (0..p.n_ops)
            .map(|op| {
                let r = self.route[op];
                (
                    if backward { self.horizon.saturating_sub(r.start+r.ticks) } else { r.start },
                    (if phase % 3 == 0 {
                        if backward { p.op_idx[op] } else { p.job_nops[p.op_job[op]] - p.op_idx[op] }
                    } else {
                        0
                    }),
                    rng.gen::<u16>(),
                    op,
                )
            })
            .collect();
        todo.sort_unstable();
        let mut rows: Vec<Vec<(u32, u32, usize)>> = vec![Vec::new(); p.num_machines];
        let mut je = vec![0; p.num_jobs];
        let mut a = vec![0; p.n_ops];
        for (_, _, _, o) in todo {
            let j = p.op_job[o];
            let r = self.route[o];
            let mut best = (i64::MAX, 0, 0, 0, 0);
            for &(m, d) in p.eligible(o) {
                let row = &rows[m];
                let mut pos = row.partition_point(|x| x.1 <= je[j]);
                let mut t = je[j];
                while pos < row.len() && t + d > row[pos].0 {
                    t = t.max(row[pos].1);
                    pos += 1;
                }
                let end = t + d;
                let planned = if backward { self.horizon.saturating_sub(r.start+r.ticks) } else { r.start };
                let delay = end.saturating_sub((planned as u32) * self.unit + d);
                let price = if m == r.machine {
                    0
                } else {
                    [15, 45, 95, 190, 380, 50000][phase % 6]
                };
                let key = i64::from(end) + price + i64::from(delay) / 3;
                best = best.min((key, m, pos, t, end));
            }
            let (_, m, pos, t, end) = best;
            a[o] = m;
            rows[m].insert(pos, (t, end, o));
            je[j] = end;
        }
        if backward { for row in &mut rows { row.reverse(); } }
        (
            a,
            rows.into_iter()
                .map(|r| r.into_iter().map(|x| x.2).collect())
                .collect(),
        )
    }
}

// The slot plan's fuel floors and slices were sized for a ~150B allowance. With a small
// allowance (<= 120B, e.g. the 100B test) the plan is cut off mid-stage; scale every
// floor and slice so the plan completes cleanly within the allowance. The value is set
// once per solve and read where the floors are computed.
static PLAN_SCALE_BITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0x3FF0000000000000); // 1.0f64
fn set_plan_scale(fuel_at_start: u64) {
    let s: f64 = if fuel_at_start <= 120_000_000_000 { 0.30 * (fuel_at_start as f64 / 100_000_000_000f64) } else { 1.0 };
    PLAN_SCALE_BITS.store(s.to_bits(), std::sync::atomic::Ordering::Relaxed);
}
fn plan_scale() -> f64 {
    f64::from_bits(PLAN_SCALE_BITS.load(std::sync::atomic::Ordering::Relaxed))
}

// Lower bound from machine eligibility, independent of the incumbent's assignments.
// Every operation whose entire eligibility set lies in a group must consume time
// on that group between its earliest job release and its latest job tail.
fn group_bound(p: &Pre, initial: u32) -> u32 {
    if p.num_machines > 63 { return initial; }
    use std::collections::BTreeSet;
    let mut groups = BTreeSet::new();
    let mut tasks = Vec::with_capacity(p.n_ops);
    for j in 0..p.num_jobs {
        let row = p.job_off[j]..p.job_off[j] + p.job_nops[j];
        let duration = |op| p.eligible(op).iter().map(|x| x.1).min().unwrap_or(0);
        let total: u32 = row.clone().map(duration).sum();
        let mut release = 0;
        for op in row {
            let mask = p.eligible(op).iter().fold(0, |mask, x| mask | (1u64 << x.0));
            let d = duration(op);
            groups.insert(mask);
            tasks.push((mask, release, total - release - d, d));
            release += d;
        }
    }
    let base: Vec<_> = groups.iter().copied().collect();
    for (i, &a) in base.iter().enumerate() {
        for &b in &base[i + 1..] {
            if a & b != 0 { groups.insert(a | b); }
        }
    }
    groups.insert((1u64 << p.num_machines) - 1);
    let mut best = initial;
    let mut selected = Vec::new();
    let mut releases = Vec::new();
    for mask in groups {
        let machines = mask.count_ones();
        if machines == 0 {continue;}
        selected.clear();
        selected.extend(tasks.iter().copied().filter(|x| x.0 & !mask == 0));
        if selected.is_empty() {continue;}
        let sum: u32 = selected.iter().map(|x| x.3).sum();
        let max_release = selected.iter().map(|x| x.1).max().unwrap_or(0);
        let max_tail = selected.iter().map(|x| x.2).max().unwrap_or(0);
        if max_release + max_tail + sum.div_ceil(machines) <= best {continue;}
        selected.sort_unstable_by_key(|x| std::cmp::Reverse(x.2));
        releases.clear();
        releases.extend(selected.iter().map(|x| x.1));
        releases.sort_unstable();
        releases.dedup();
        for &r in releases.iter().step_by((releases.len() / 32).max(1)) {
            let mut work = 0;
            for &(_, head, tail, duration) in &selected {
                if head >= r {
                    work += duration;
                    best = best.max(r + tail + work.div_ceil(machines));
                }
            }
        }
    }
    best
}


// The price of one unit of time on a machine is a dual variable for its capacity.
// Every nonnegative vector gives a valid lower bound even before convergence.
fn capacity_prices(p: &Pre) -> (u32, Vec<u32>) {
    let n = p.num_machines;
    if n==0 { return (0, Vec::new()); }
    let mut w=vec![1.0f64;n];
    let mut best=(0, vec![256;n]);
    let mut load=vec![0.0f64;n];
    for step in 0..80 {
        load.fill(0.0);
        let prices:Vec<u32>=w.iter().map(|&x|(x*256.0).round().max(1.0) as u32).collect();
        let total=prices.iter().map(|x|u64::from(*x)).sum::<u64>();
        let mut work=0u64;
        for op in 0..p.n_ops {
            let Some((unit,m,d))=p.eligible(op).iter()
                .map(|&(m,d)|(u64::from(prices[m])*u64::from(d),m,d)).min() else {continue};
            work+=unit;load[m]+=f64::from(d);
        }
        let bound=(work/total) as u32;
        if bound>best.0 {best=(bound,prices);}
        let mean=(load.iter().sum::<f64>()/n as f64).max(1.0);
        let rate=0.65/(1.0+step as f64/8.0).sqrt();
        for (price,value) in w.iter_mut().zip(&load) {
            *price*= (rate*(value/mean-1.0)).clamp(-1.0,1.0).exp();
        }
        let sum=w.iter().sum::<f64>();
        for price in &mut w { *price = (*price * n as f64 / sum).max(0.0001); }
    }
    best
}
// Test the necessary machine capacity of a time interval at the given makespan.
// Every job must finish its suffix, so the operation can only start between
// its prefix length and the target minus its duration and remaining suffix.
// The least intersection with the interval occurs at one of these endpoints.
fn window_infeasible(p: &Pre, target: u32, prices: &[u32]) -> bool {
    if target == 0 { return true; }
    let mut earliest = vec![0u32; p.n_ops];
    let mut suffix = vec![0u32; p.n_ops];
    for j in 0..p.num_jobs {
        let first = p.job_off[j];
        let count = p.job_nops[j];
        let mut work = 0u32;
        for op in first..first + count {
            earliest[op] = work;
            work = work.saturating_add(p.eligible(op).iter().map(|x| x.1).min().unwrap_or(0));
        }
        if work > target { return true; }
        for op in first..first + count {
            let duration = p.eligible(op).iter().map(|x| x.1).min().unwrap_or(0);
            suffix[op] = work - earliest[op] - duration;
        }
    }
    let price_sum: u64 = prices.iter().map(|&v| u64::from(v)).sum();
    let points = 8;
    for left in 0..points {
        for right in left + 1..=points {
            let a = (u64::from(target) * left / points) as u32;
            let b = (u64::from(target) * right / points) as u32;
            let capacity = u64::from(b-a) * price_sum;
            let mut energy = 0u64;
            for op in 0..p.n_ops {
                let first = earliest[op];
                let deadline = target - suffix[op];
                let mut minimum = u64::MAX;
                for &(m, d) in p.eligible(op) {
                    if d > deadline - first { continue; }
                    let overlap = |s:u32| (s+d).min(b).saturating_sub(s.max(a));
                    let required = overlap(first).min(overlap(deadline-d));
                    minimum = minimum.min(u64::from(required) * u64::from(prices[m]));
                    if minimum == 0 { break; }
                }
                if minimum == u64::MAX { return true; }
                energy += minimum;
                if energy > capacity { return true; }
            }
        }
    }
    false
}
fn solve_slot_plan<const FORWARD_ONLY:bool>(
    c: &Challenge,
    p: &Pre,
    reference: &Solution,
    incumbent: Option<&Solution>,
    save: &dyn Fn(&Solution) -> Result<()>,
) -> Result<()> {
    use rand::seq::SliceRandom;
    let mut rng = SmallRng::from_seed(c.seed);
    let baseline = solution_makespan(p, reference).unwrap_or(INF);
    let mut best = (baseline, reference.clone());
    if let Some(seed) = incumbent {
        if let Some(value) = solution_makespan(p, seed).filter(|&v| v < baseline) {
            best = (value, seed.clone());
        }
    }
    save(&best.1)?;
    let start = fuel_left();
    let (capacity, prices) = capacity_prices(p);
    let bound=if FORWARD_ONLY {mandatory_machine_bound(p)} else {group_bound(p,mandatory_machine_bound(p).max(capacity))};
    if baseline <= bound {
        return Ok(());
    }
    // A lower bound on the attainable makespan certifies when a full race
    // cannot approach the requested quality. Give that schedule a short
    // resource-reassignment pass and keep the best verified incumbent.
    if u64::from(bound)*1000 >= u64::from(baseline)*842 {
        // Bundle quality is a mean over nonces, so an instance whose bound is
        // out of reach of the line still earns every ppm gained: run the
        // reassignment pass, then continue into the full race.
        let model=HModel::build(c);
        let (assignment,order)=schedule_order(p,reference);
        let mut graph=Graph::new(p,assignment,order);
        let floor=fuel_left().saturating_sub(3_000_000_000).max(FUEL_STOP);
        if let Some(span)=wide_glide::<true>(&mut graph,45_000,17,true,2,floor,
            &mut rng,&model,false,INF,&c.seed) {
            if span<baseline {save(&graph.to_solution())?;}
        }
    }
    let ktm = plan_scale();
    let construction_fuel=if FORWARD_ONLY {23_000_000_000f64} else {16_000_000_000f64};
    let raw_stop = start.saturating_sub((construction_fuel * ktm) as u64).max(FUEL_STOP);
    let primary = start.saturating_sub(106_000_000_000).max(FUEL_STOP);
    let end = start.saturating_sub(150_000_000_000).max(FUEL_STOP);
    let mut pool = Vec::new();let mut epochs:Vec<Option<(u32,Solution,usize)>>=vec![None;8];
    let mut jobs: Vec<_> = (0..p.num_jobs).collect();
    let forward=p;
    let mut reflected=c.clone();
    for row in &mut reflected.product_processing_times {row.reverse();}
    let mut reverse_pre=Pre::build(&reflected);
    reverse_pre.sparse_timing=forward.sparse_timing;
    reverse_pre.desired_span=forward.desired_span;
    'epochs: for epoch in 0..8 {
        let backward=!FORWARD_ONLY && epoch%2==1;
        let p=if backward {&reverse_pre} else {forward};
        let horizon = (baseline * [84, 87, 82, 90, 86, 83, 80, 85][epoch] / 100).max(bound.saturating_add(bound/40));
        let mut lp = SlotPlanner::new(p, [154, 220, 296, 172, 252, 328, 198, 276][epoch], horizon);
        if !FORWARD_ONLY && epoch%3==2 {
            let width=lp.horizon+1;
            for (m,&price) in prices.iter().enumerate() {
                let stress=price.saturating_sub(150).min(768) as i32 / 6;
                lp.price[m*width..(m+1)*width].fill(stress);
            }
        }
        for sweep in 0..20 {
            jobs.shuffle(&mut rng);
            // Refresh every job periodically. Between refreshes keep a random
            // exploration group, then prioritize jobs in overloaded intervals.
            let mut active = jobs.len();
            if sweep % 4 != 0 && jobs.len() > 4 {
                let explore = jobs.len().div_ceil(8);
                jobs[explore..].sort_by_cached_key(|&j| std::cmp::Reverse(lp.booking_pressure(p, j)));
                active = explore + (jobs.len() - explore).div_ceil(2);
            }
            for &j in &jobs[..active] {
                if fuel_left() <= raw_stop {
                    break 'epochs;
                }
                // Seed each direction once using the complete booking grid,
                // then focus the cheaper repairs on its contested intervals.
                let full_seed = epoch < 2 && sweep == 0;
                let updated=if FORWARD_ONLY || full_seed {
                    lp.assign_full_grid(p,j,epoch*137+sweep,sweep!=0,&mut rng)
                }else{
                    lp.assign(p,j,epoch*137+sweep,sweep!=0,&mut rng)
                };
                if updated.is_none() {
                    continue 'epochs;
                }
            }
            for (k, price) in lp.price.iter_mut().enumerate() {
                *price = (*price + (lp.use_time[k] - 32) * 3 / 4).clamp(0, 800);
            }
            if sweep % 2 != 0 && sweep >= 3 {
                continue;
            }
            for attempt in 0..6 {
                let (a, b) = lp.decode(p, attempt + 3 * sweep, &mut rng, !FORWARD_ONLY && attempt>=4 && (epoch+sweep)%3!=0);
                let mut g = Graph::new(p, a, b);
                if let Some(v) = g.eval() {
                    let original=||{
                        let local=g.to_solution();
                        if backward {reflect_schedule(&reflected,&local,v)} else {local}
                    };
                    if epochs[epoch].as_ref().map_or(true,|x|v<x.0){epochs[epoch]=Some((v,original(),epoch*20+sweep));}

                    if v < best.0 {
                        best = (v, original());
                        save(&best.1)?;
                        if v <= bound || v <= p.desired_span {return Ok(());}
                    }
                    if pool.len() < 6
                        || pool
                            .last()
                            .is_some_and(|x: &(u32, Solution, usize)| v < x.0)
                    {
                        let family = epoch * 20 + sweep;
                        if let Some(idx) = pool
                            .iter()
                            .position(|x: &(u32, Solution, usize)| x.2 == family)
                        {
                            if pool[idx].0 <= v {
                                continue;
                            }
                            pool.remove(idx);
                        }
                        pool.push((v, original(), family));
                        pool.sort_by_key(|x| x.0);
                        pool.truncate(6);
                    }
                }
            }
        }
    }
    if let Some(seed) = incumbent {
        if let Some(value) = solution_makespan(p, seed) {
            pool.push((value, seed.clone(), 160));
            pool.sort_by_key(|x| (x.0, x.2));
        }
    }
    if pool.is_empty() {
        pool.push((baseline, reference.clone(), 0));
    }
    league_search::<FORWARD_ONLY>(c,p,&pool,epochs,best,&mut rng,start,baseline,bound,&reflected,&reverse_pre,save)
}
#[derive(Clone, Copy, Default)]
struct MachineRun {
    width: u32,
    first: u32,
    last: u32,
    constrained: u32,
}
impl MachineRun {
    fn node(g: &Graph, o: usize) -> Self {
        let d = g.du(o);
        let h = job_pred_end(g, o);
        let q = job_succ_tail(g, o);
        Self {
            width: d,
            first: h + d,
            last: d + q,
            constrained: h + d + q,
        }
    }
    #[inline(always)]
    fn concat(self, following: Self) -> Self {
        Self {
            width: self.width + following.width,
            first: (self.first + following.width).max(following.first),
            last: self.last.max(self.width + following.last),
            constrained: self
                .constrained
                .max(following.constrained)
                .max(self.first + following.last),
        }
    }
    #[inline(always)]
    fn peak(self, release: u32, tail: u32) -> u32 {
        self.constrained
            .max(release + self.last)
            .max(self.first + tail)
            .max(release + self.width + tail)
    }
}
fn movable_chain(
    g: &Graph,
    path: &[usize],
    rng: &mut SmallRng,
    bound: u32,
    iteration: usize,
    repark: &[usize],
    mode: usize,
) -> Option<(usize, usize, usize, u32)> {
    if path.is_empty() {
        return None;
    }
    let from = rng.gen_range(0..path.len());
    let depth = [7, 15, 30, 64][mode % 4];
    let width = [3, 5, 6, 7][mode % 4];
    let mut tried = 0;
    let mut best = bound;
    let mut chosen = None;
    let span = g.hend[*path.last()?];
    let kick = iteration % 9 == 0;
    for k in 0..path.len() {
        let op = path[(k + from) % path.len()];
        let m = g.op_machine[op];
        let row = &g.machine_seq[m];
        let p = g.mpos[op];
        if repark[op] > iteration {
            continue;
        }
        let first = p == 0 || g.he(row[p - 1]) != g.hd(op);
        let last = p + 1 == row.len()
            || g.hd(row[p + 1]) + g.qe(row[p + 1]) != span
            || g.he(op) != g.hd(row[p + 1]);
        if !first && !last && !kick {
            continue;
        }
        if row.len() < 3 {
            continue;
        }
        tried += 1;
        let node = MachineRun::node(g, op);
        let job = g.pre.op_job[op];
        for backward in [false, true] {
            let mut segment: Option<MachineRun> = None;
            let mut limit = if backward { p } else { row.len() - 1 - p };
            limit = limit.min(depth);
            for distance in 1..=limit {
                let dest = if backward { p - distance } else { p + distance };
                let u = row[dest];
                if g.pre.op_job[u] == job {
                    break;
                }
                let other = MachineRun::node(g, u);
                let body = match segment {
                    None => other,
                    Some(run) => {
                        if backward {
                            other.concat(run)
                        } else {
                            run.concat(other)
                        }
                    }
                };
                segment = Some(body);
                if distance == 1 {
                    continue;
                }
                let (lo, hi, order) = if backward {
                    (dest, p, node.concat(body))
                } else {
                    (p, dest, body.concat(node))
                };
                let h = if lo == 0 { 0 } else { g.he(row[lo - 1]) };
                let q = if hi + 1 >= row.len() {
                    0
                } else {
                    g.qe(row[hi + 1])
                };
                let val = order.peak(h, q);
                if val < best || (val == best && chosen.is_none() && kick) {
                    best = val;
                    chosen = Some((m, p, dest, val));
                }
            }
        }
        if tried >= width {
            break;
        }
    }
    chosen
}
fn reach_tabu<const SLACK_MOVES: bool>(
    g: &mut Graph,
    max_iter: usize,
    tenure: usize,
    full: bool,
    max_kicks: usize,
    fuel_floor: u64,
    rng: &mut SmallRng,
    hm: &HModel,
    use_gap: bool,
    abandon_above: u32,
    seed: &[u8; 32],
) -> Option<u32> {
    let mode = tenure / 100;
    let tenure = tenure % 100;
    let fshift: u32 = 5;
    let mut repark = vec![0usize; g.pre.n_ops];
    let mut cur_real = g.eval()?;
    let mut hg = HGraph::new(hm);
    // These timing buffers keep their allocations for the lifetime of this
    // search. Let the incremental evaluator write through to them.
    hg.bind_mirror(
        g.heads.as_mut_ptr(),
        g.hend.as_mut_ptr(),
        g.qend.as_mut_ptr(),
    );
    let mut inc = mirror_load(&mut hg, hm, g);
    if inc {
        match fast_mirror_eval(g, &mut hg) {
            Some(mk) => {
                debug_assert_eq!(mk, cur_real);
                cur_real = mk;
            }
            None => {
                inc = false;
            }
        }
        if !inc {
            cur_real = g.eval()?;
        }
    }
    let mut best_om: Vec<usize> = g.op_machine.clone();
    let mut best_ms: Vec<Vec<usize>> = g.machine_seq.clone();
    let mut best_real = cur_real;
    let mut re_exp: Vec<usize> = vec![0; g.pre.n_ops];
    let mut swap_tabu: HashMap<(usize, usize), usize> = HashMap::with_hasher(seeded_hasher(seed));
    let mut tabu_hi: Vec<usize> = vec![0; g.pre.n_ops];
    let mut freq: Vec<u32> = vec![0; g.pre.n_ops];
    let mut no_improve = 0usize;
    let mut kick_failed = false;
    let max_no_improve = if max_kicks > 0 {
        patience(g.pre)
    } else {
        8 * tenure + 400
    };
    let sweep_cap = sweep_cap(g.pre);
    let mut kicks_left = max_kicks;
    let n_ops = g.pre.n_ops;
    let mut blocks = FastCriticalBlocks::new(n_ops);
    let mut path: Vec<usize> = Vec::with_capacity(n_ops);
    let mut moves: Vec<(usize, usize)> = Vec::with_capacity(n_ops);
    let mut blk: Vec<(u32, u32)> = Vec::with_capacity(n_ops);

    for it in 0..max_iter {
        if use_gap && it == 15_000 && best_real > abandon_above {
            break;
        }
        if fuel_left() <= fuel_floor {
            break;
        }
        let ten = tenure + (it / 19) % (tenure / 2 + 1);
        critical_path_with_order(
            g,
            cur_real,
            &mut path,
            full && no_improve > 700 && it % 8 == 0,
        );
        if path.len() < 2 {
            break;
        }
        if full {
            blocks.collect(g, cur_real, it, &mut moves);
        } else {
            n5_moves(g, &path, &mut moves, &mut blk);
        }

        let mut best_pos = (0usize, 0usize);
        let mut best_est = INF;
        let mut best_pair = (0usize, 0usize);
        let mut fb_pos = (0usize, 0usize);
        let mut fb_est = INF;
        let mut fb_pair = (0usize, 0usize);
        for &(m, p) in &moves {
            let seq = unsafe { g.machine_seq.get_unchecked(m) };
            let a = unsafe { *seq.get_unchecked(p) };
            let b = unsafe { *seq.get_unchecked(p + 1) };
            let pair = (a.min(b), a.max(b));
            let est = swap_estimate(g, m, p);
            let is_tabu =
                if unsafe { (*tabu_hi.get_unchecked(a) <= it) | (*tabu_hi.get_unchecked(b) <= it) }
                {
                    false
                } else {
                    swap_tabu.get(&pair).map_or(false, |&exp| exp > it)
                };
            debug_assert_eq!(is_tabu, swap_tabu.get(&pair).map_or(false, |&exp| exp > it));
            let take = (!is_tabu | (est < best_real)) & (est < best_est);
            best_est = choose_u32(take, est, best_est);
            best_pos.0 = choose_usize(take, m, best_pos.0);
            best_pos.1 = choose_usize(take, p, best_pos.1);
            best_pair.0 = choose_usize(take, pair.0, best_pair.0);
            best_pair.1 = choose_usize(take, pair.1, best_pair.1);
            let take_fb = est < fb_est;
            fb_est = choose_u32(take_fb, est, fb_est);
            fb_pos.0 = choose_usize(take_fb, m, fb_pos.0);
            fb_pos.1 = choose_usize(take_fb, p, fb_pos.1);
            fb_pair.0 = choose_usize(take_fb, pair.0, fb_pair.0);
            fb_pair.1 = choose_usize(take_fb, pair.1, fb_pair.1);
        }
        let mut best_swap = (best_est < INF).then_some(best_pos);
        let fb_swap = (fb_est < INF).then_some(fb_pos);
        if SLACK_MOVES && no_improve > 20 && it % 4 == 0 {
            let offset = rng.gen_range(0..path.len());
            path.rotate_left(offset);
        }
        let mm =
            fast_machine_move::<SLACK_MOVES>(g, &path, best_real, &re_exp, it, &tabu_hi, sweep_cap);
        let mm_l = mm.map_or(INF, |(_, _, _, l)| l);

        let xs = if best_est >= cur_real && mm_l >= cur_real {
            fast_machine_swap::<SLACK_MOVES>(g, &path, best_real, &re_exp, it, &tabu_hi, sweep_cap)
        } else {
            None
        };
        let xs_l = xs.map_or(INF, |(_, _, l)| l);

        if best_swap.is_none() && mm.is_none() && xs.is_none() {
            if let Some((m, p)) = fb_swap {
                best_swap = Some((m, p));
                best_est = fb_est;
                best_pair = fb_pair;
            } else {
                break;
            }
        }
        let insertion = if it % [4, 3, 2, 1][mode % 4] == 0
            && (best_est.min(mm_l) >= cur_real || no_improve > 22)
        {
            let ceiling = if no_improve > 90 && it % 19 == 0 {
                cur_real.saturating_add(18)
            } else {
                best_est.min(mm_l).min(xs_l)
            };
            movable_chain(g, &path, rng, ceiling, it, &repark, mode).map(|(m, a, b, _)| (m, a, b))
        } else {
            None
        };
        let mut insertion_revert = None;
        let mut mg_revert: Option<(usize, usize, usize, u32)> = None;
        let mut swap_revert: Option<(usize, usize)> = None;
        let mut xs_revert: Option<(usize, usize, usize, u32, usize, usize, usize, u32)> = None;
        let mut xs_hg: Option<((u32, usize, u32), (u32, usize, u32))> = None;
        let mut hg_old: (u32, usize, u32) = (0, 0, 0);
        if let Some((m, from, to)) = insertion {
            let op = g.machine_seq[m][from];
            let other = g.machine_seq[m][to];
            let lo = from.min(to);
            let hi = from.max(to);
            g.machine_seq[m].remove(from);
            g.machine_seq[m].insert(to, op);
            g.repair_span(
                m,
                lo.saturating_sub(1),
                (hi + 2).min(g.machine_seq[m].len()),
            );
            if inc {
                hg.relocate_within(op, to);
            }
            swap_tabu.insert((op.min(other), op.max(other)), it + ten);
            tabu_hi[op] = tabu_hi[op].max(it + ten);
            tabu_hi[other] = tabu_hi[other].max(it + ten);
            repark[op] = it + ten + 3;
            insertion_revert = Some((m, from, to, op));
        } else if xs_l
            < (if SLACK_MOVES {
                best_est.min(mm_l)
            } else {
                cur_real
            })
        {
            let (v, u, _) = xs.unwrap();
            let mv = g.op_machine[v];
            let k = g.op_machine[u];
            debug_assert_ne!(mv, k);
            debug_assert_eq!(
                Some(g.mpos[v]),
                g.machine_seq[mv].iter().position(|&x| x == v)
            );
            debug_assert_eq!(
                Some(g.mpos[u]),
                g.machine_seq[k].iter().position(|&x| x == u)
            );
            let pv = g.mpos[v];
            let pu = g.mpos[u];
            let dv_old = g.op_dur[v];
            let du_old = g.op_dur[u];
            let dv_new = g.pre.dur_on(v, k);
            let du_new = g.pre.dur_on(u, mv);
            g.machine_seq[mv][pv] = u;
            g.machine_seq[k][pu] = v;
            g.op_machine[v] = k;
            g.op_dur[v] = dv_new;
            g.op_machine[u] = mv;
            g.op_dur[u] = du_new;
            g.repair_adjacent(mv, pv);
            g.repair_adjacent(k, pu);
            if inc {
                let t1 = hg.reassign_at(v, k as u32, pu, dv_new);
                let t2 = hg.reassign_at(u, mv as u32, pv, du_new);
                xs_hg = Some((t1, t2));
            }
            let ten_v = ten + ((freq[v] >> fshift) as usize).min(ten);
            let ten_u = ten + ((freq[u] >> fshift) as usize).min(ten);
            re_exp[v] = it + ten_v;
            re_exp[u] = it + ten_u;
            freq[v] += 1;
            freq[u] += 1;
            if it + ten_v > tabu_hi[v] {
                tabu_hi[v] = it + ten_v;
            }
            if it + ten_u > tabu_hi[u] {
                tabu_hi[u] = it + ten_u;
            }
            xs_revert = Some((v, mv, pv, dv_old, u, k, pu, du_old));
        } else if mm_l < best_est {
            let (v, k, pos, _) = mm.unwrap();
            let m_old = g.op_machine[v];
            debug_assert_eq!(
                Some(g.mpos[v]),
                g.machine_seq[m_old].iter().position(|&x| x == v)
            );
            let p_old = g.mpos[v];
            let old_dur = g.op_dur[v];
            let dt = g.pre.dur_on(v, k);
            g.machine_seq[m_old].remove(p_old);
            g.op_machine[v] = k;
            g.op_dur[v] = dt;
            g.machine_seq[k].insert(pos, v);
            g.repair_removal(m_old, p_old);
            g.repair_insertion(k, pos);
            if inc {
                hg_old = hg.reassign_at(v, k as u32, pos, dt);
            }
            let ten_v = ten + ((freq[v] >> fshift) as usize).min(ten);
            re_exp[v] = it + ten_v;
            freq[v] += 1;
            if it + ten_v > tabu_hi[v] {
                tabu_hi[v] = it + ten_v;
            }
            mg_revert = Some((v, m_old, p_old, old_dur));
        } else if let Some((m, p)) = best_swap {
            g.machine_seq[m].swap(p, p + 1);
            g.repair_adjacent(m, p);
            if inc {
                hg.swap_adjacent(best_pair.0 as u32, best_pair.1 as u32);
            }
            let ten_a = ten + ((freq[best_pair.0] >> fshift) as usize).min(ten);
            let ten_b = ten + ((freq[best_pair.1] >> fshift) as usize).min(ten);
            swap_tabu.insert(best_pair, it + ten_a.max(ten_b));
            freq[best_pair.0] += 1;
            freq[best_pair.1] += 1;
            if it + ten_a > tabu_hi[best_pair.0] {
                tabu_hi[best_pair.0] = it + ten_a;
            }
            if it + ten_b > tabu_hi[best_pair.1] {
                tabu_hi[best_pair.1] = it + ten_b;
            }
            swap_revert = Some((m, p));
        } else {
            break;
        }
        let ev = if inc {
            fast_mirror_eval(g, &mut hg)
        } else {
            g.eval()
        };
        if inc {
            if let Some((v, _, _, _)) = mg_revert {
                g.hend[v] = g.heads[v] + g.op_dur[v];
            }
            if let Some((v, _, _, _, u, _, _, _)) = xs_revert {
                g.hend[v] = g.heads[v] + g.op_dur[v];
                g.hend[u] = g.heads[u] + g.op_dur[u];
            }
        }
        cur_real = match ev {
            Some(r) => r,
            None => {
                if let Some((m, from, to, op)) = insertion_revert {
                    let lo = from.min(to);
                    let hi = from.max(to);
                    g.machine_seq[m].remove(to);
                    g.machine_seq[m].insert(from, op);
                    g.repair_span(
                        m,
                        lo.saturating_sub(1),
                        (hi + 2).min(g.machine_seq[m].len()),
                    );
                    if inc {
                        hg.relocate_within(op, from);
                    }
                } else if let Some((v, mv, pv, dv_old, u, k, pu, du_old)) = xs_revert {
                    debug_assert_eq!(g.machine_seq[mv][pv], u);
                    debug_assert_eq!(g.machine_seq[k][pu], v);
                    g.machine_seq[mv][pv] = v;
                    g.machine_seq[k][pu] = u;
                    g.op_machine[v] = mv;
                    g.op_dur[v] = dv_old;
                    g.op_machine[u] = k;
                    g.op_dur[u] = du_old;
                    g.repair_adjacent(mv, pv);
                    g.repair_adjacent(k, pu);
                    if inc {
                        if let Some((t1, t2)) = xs_hg {
                            hg.undo_reassign(u, t2);
                            hg.undo_reassign(v, t1);
                        }
                    }
                } else if let Some((v, m_old, p_old, old_dur)) = mg_revert {
                    let k = g.op_machine[v];
                    debug_assert_eq!(
                        Some(g.mpos[v]),
                        g.machine_seq[k].iter().position(|&x| x == v)
                    );
                    let pn = g.mpos[v];
                    g.machine_seq[k].remove(pn);
                    g.op_machine[v] = m_old;
                    g.op_dur[v] = old_dur;
                    g.machine_seq[m_old].insert(p_old, v);
                    g.repair_removal(k, pn);
                    g.repair_insertion(m_old, p_old);
                    if inc {
                        hg.undo_reassign(v, hg_old);
                    }
                } else if let Some((m, p)) = swap_revert {
                    let a = g.machine_seq[m][p];
                    let b = g.machine_seq[m][p + 1];
                    g.machine_seq[m].swap(p, p + 1);
                    g.repair_adjacent(m, p);
                    if inc {
                        hg.swap_adjacent(a as u32, b as u32);
                    }
                }
                let ev2 = if inc {
                    fast_mirror_eval(g, &mut hg)
                } else {
                    g.eval()
                };
                if inc {
                    if let Some((v, _, _, _)) = mg_revert {
                        g.hend[v] = g.heads[v] + g.op_dur[v];
                    }
                    if let Some((v, _, _, _, u, _, _, _)) = xs_revert {
                        g.hend[v] = g.heads[v] + g.op_dur[v];
                        g.hend[u] = g.heads[u] + g.op_dur[u];
                    }
                }
                match ev2 {
                    Some(r) => r,
                    None => break,
                }
            }
        };
        if cur_real < best_real {
            best_real = cur_real;
            best_om.copy_from_slice(&g.op_machine);
            for (dst, src) in best_ms.iter_mut().zip(g.machine_seq.iter()) {
                dst.clear();
                dst.extend_from_slice(src);
            }
            no_improve = 0;
            kick_failed = false;
        } else {
            no_improve += 1;
            if no_improve >= max_no_improve {
                if kicks_left == 0 {
                    break;
                }
                g.reset(&best_om, &best_ms);
                kick_critical(g, 3 + (max_kicks - kicks_left), rng, &mut path, &mut moves);
                if inc {
                    inc = mirror_load(&mut hg, hm, g);
                }
                cur_real = match if inc {
                    fast_mirror_eval(g, &mut hg)
                } else {
                    g.eval()
                } {
                    Some(r) => r,
                    None => break,
                };
                re_exp.fill(0);
                swap_tabu.clear();
                for h in tabu_hi.iter_mut() {
                    *h = 0;
                }
                no_improve = 0;
                kicks_left -= 1;
                kick_failed = true;
            }
        }
    }
    g.reset(&best_om, &best_ms);
    g.eval();
    Some(best_real)
}

fn search_reach_both(
    c: &Challenge,
    p: &Pre,
    seed: &Solution,
    level: usize,
    floor: u64,
) -> Option<Solution> {
    let mut rc = c.clone();
    for route in &mut rc.product_processing_times {
        route.reverse();
    }
    let rp = Pre::build(&rc);
    let fm = HModel::build(c);
    let rm = HModel::build(&rc);
    let mut rng = SmallRng::from_seed(c.seed);
    let mut best = solution_makespan(p, seed)?;
    let mut champ = seed.clone();
    let mut nearby = champ.clone();
    let mut path = Vec::new();
    let mut moves = Vec::new();
    let mut failures = 0;
    let allowance = fuel_left().saturating_sub(floor);
    let cap = [8usize, 20, 48][level % 3];
    for stage in 0..cap {
        if fuel_left() <= floor {
            break;
        }
        let back = (stage + level / 3) % 2 == 0;
        let src = if stage % 6 == 4 { &nearby } else { &champ };
        let (pre, hm, start) = if back {
            (
                &rp,
                &rm,
                reflect_schedule(c, src, solution_makespan(p, src)?),
            )
        } else {
            (p, &fm, src.clone())
        };
        let (a, b) = schedule_order(pre, &start);
        let mut g = Graph::new(pre, a, b);
        let mut base = g.eval()?;
        if failures > 2 && stage % 3 == 2 {
            let strength = 1 + (stage % 7);
            kick_critical(&mut g, strength, &mut rng, &mut path, &mut moves);
            base = g.eval().unwrap_or(base);
        }
        let it = [14500, 26000, 45000][level % 3] * (1 + usize::from(stage % 6 == 1));
        let slice = (allowance / 8).min(if stage % 5 == 0 {
            14_000_000_000
        } else {
            9_000_000_000
        });
        let stop = floor.max(fuel_left().saturating_sub(slice));
        let span = reach_tabu::<true>(
            &mut g,
            it,
            11 + ((stage * 7) % 15) + 100 * ((stage / 2 + level) % 4),
            true,
            2,
            stop,
            &mut rng,
            hm,
            false,
            INF,
            &c.seed,
        )
        .unwrap_or(base);
        let out = g.to_solution();
        let full = if back {
            reflect_schedule(&rc, &out, span)
        } else {
            out
        };
        if span < best {
            best = span;
            champ = full.clone();
            failures = 0;
        } else {
            failures += 1;
        }
        if span <= best + 40 {
            nearby = full;
        }
    }
    Some(champ)
}

// A critical operation leads to each successor with the largest remaining duration.
// Record tight machine edges in slot order while tracing the preferred path.
struct CriticalEdges {
    rows: Vec<[u64; 4]>,
    stamp: Vec<usize>,
    pending: Vec<usize>,
}
impl CriticalEdges {
    fn new(p: &Pre) -> Self {
        Self {
            rows: vec![[0; 4]; p.num_machines],
            stamp: vec![0; p.n_ops],
            pending: Vec::with_capacity(p.n_ops),
        }
    }
    fn collect(
        &mut self,
        g: &Graph,
        span: u32,
        it: usize,
        prefer_job: bool,
        path: &mut Vec<usize>,
        moves: &mut Vec<(usize, usize)>,
    ) -> bool {
        if !g.dur_pos || g.pre.num_machines > 64 {
            return false;
        }
        self.pending.clear();
        path.clear();
        moves.clear();
        for &o in g.pre.job_off.iter().rev() {
            if g.qe(o) == span {
                self.pending.push(o);
            }
        }
        let Some(mut op) = self.pending.pop() else {
            return false;
        };
        let mut preferred = true;
        let mut used = 0u64;
        let stamp = it + 1;
        loop {
            if self.stamp[op] != stamp {
                self.stamp[op] = stamp;
                if preferred {
                    path.push(op);
                }
                let m = g.ms[op];
                let j = g.js[op] as usize;
                let qm = if m == usize::MAX { 0 } else { g.qe(m) };
                let qj = if j >= g.pre.n_ops { 0 } else { g.qe(j) };
                if qm >= qj && m != usize::MAX {
                    let row = g.op_machine[op];
                    let slot = g.mpos[op];
                    let word = slot >> 6;
                    if word >= 4 {
                        for i in 0..self.rows.len() {
                            self.rows[i] = [0; 4];
                        }
                        return false;
                    }
                    self.rows[row][word] |= 1u64 << (slot & 63);
                    used |= 1u64 << row;
                    if qm == qj && j < g.pre.n_ops && m != j {
                        if prefer_job {
                            self.pending.push(m);
                            op = j;
                        } else {
                            self.pending.push(j);
                            op = m;
                        }
                    } else {
                        op = m;
                    }
                    continue;
                }
                if j < g.pre.n_ops {
                    op = j;
                    continue;
                }
            }
            preferred = false;
            if let Some(next) = self.pending.pop() {
                op = next;
            } else {
                break;
            }
        }
        while used != 0 {
            let k = used.trailing_zeros() as usize;
            used &= used - 1;
            let row = self.rows[k];
            self.rows[k] = [0; 4];
            for word in 0..4 {
                let edges = row[word];
                if edges == 0 {
                    continue;
                }
                let prev = if word == 0 { 0 } else { row[word - 1] >> 63 };
                let next = if word + 1 == 4 {
                    0
                } else {
                    row[word + 1] << 63
                };
                let mut ends = edges & (!(edges << 1 | prev) | !(edges >> 1 | next));
                while ends != 0 {
                    let bit = ends.trailing_zeros() as usize;
                    ends &= ends - 1;
                    moves.push((k, word * 64 + bit));
                }
            }
        }
        true
    }
}
struct RecentPairs {
    expirations: Vec<u32>,
    large: HashMap<(usize, usize), usize>,
}
impl RecentPairs {
    fn new(n: usize, seed: &[u8; 32]) -> Self {
        Self {
            expirations: if n <= 2304 {
                vec![0; n * (n + 1) / 2]
            } else {
                Vec::new()
            },
            large: HashMap::with_hasher(seeded_hasher(seed)),
        }
    }
    #[inline(always)]
    fn forbidden(&self, (a, b): (usize, usize), it: usize) -> bool {
        if self.expirations.is_empty() {
            self.large.get(&(a, b)).is_some_and(|&t| t > it)
        } else {
            usize::try_from(unsafe { *self.expirations.get_unchecked(b * (b + 1) / 2 + a) })
                .unwrap()
                > it
        }
    }
    fn insert(&mut self, (a, b): (usize, usize), t: usize) {
        if self.expirations.is_empty() {
            self.large.insert((a, b), t);
        } else {
            self.expirations[b * (b + 1) / 2 + a] = t as u32;
        }
    }
    fn clear(&mut self) {
        self.expirations.fill(0);
        self.large.clear();
    }
}
#[inline(always)]
fn row_swap_span(g: &Graph, row: &[usize], p: usize, a: usize, b: usize) -> u32 {
    let before = fast_slot_head(g, row, p);
    let after = fast_slot_tail(g, row, p + 2);
    let h = before.max(job_pred_end(g, b));
    let t = after.max(job_succ_tail(g, a));
    let e = h + g.du(b);
    let q = t + g.du(a);
    (e.max(job_pred_end(g, a)) + q).max(e + job_succ_tail(g, b))
}
fn pick_swaps(
    g: &Graph,
    moves: &[(usize, usize)],
    it: usize,
    incumbent: u32,
    tabu: &RecentPairs,
    hi: &[usize],
) -> (u64, u64) {
    let mut best = u64::MAX;
    let mut fallback = u64::MAX;
    for (i, &(m, pos)) in moves.iter().enumerate() {
        let row = unsafe { g.machine_seq.get_unchecked(m) };
        let a = unsafe { *row.get_unchecked(pos) };
        let b = unsafe { *row.get_unchecked(pos + 1) };
        let val = row_swap_span(g, row, pos, a, b);
        let key = (u64::from(val) << 32) | (i as u64);
        fallback = fallback.min(key);
        if key < best
            && (val < incumbent
                || hi[a] <= it
                || hi[b] <= it
                || !tabu.forbidden((a.min(b), a.max(b)), it))
        {
            best = key;
        }
    }
    (best, fallback)
}
fn row_block_insertion(
    g: &Graph,
    moves: &[(usize, usize)],
    swap_tabu: &RecentPairs,
    it: usize,
    incumbent: u32,
    mut ceiling: u32,
) -> Option<(usize, usize, usize)> {
    let mut best = None;
    for &(machine, pos) in moves {
        let sequence = &g.machine_seq[machine];
        for forward in [true, false] {
            let from = if forward { pos } else { pos + 1 };
            let op = sequence[from];
            let room = if forward {
                sequence.len() - 1 - from
            } else {
                from
            };
            for distance in 2..=room.min(7) {
                let to = if forward {
                    from + distance
                } else {
                    from - distance
                };
                let other = sequence[to];
                let lo = from.min(to);
                let hi = from.max(to);
                if (forward && g.hd(other) >= g.hd(op) + g.qe(op))
                    || (!forward && g.he(other) <= job_pred_end(g, op))
                {
                    break;
                }
                let mut finish = lo.checked_sub(1).map_or(0, |k| g.he(sequence[k]));
                let mut estimate = 0;
                for i in lo..=hi {
                    let v = if i == to {
                        op
                    } else if forward {
                        sequence[i + 1]
                    } else {
                        sequence[i - 1]
                    };
                    finish = finish.max(job_pred_end(g, v)) + g.du(v);
                    estimate = estimate.max(finish + job_succ_tail(g, v));
                }
                if hi + 1 < sequence.len() {
                    estimate = estimate.max(finish + g.qe(sequence[hi + 1]));
                }
                let pair = (op.min(other), op.max(other));
                let allowed = estimate < incumbent || !swap_tabu.forbidden(pair, it);
                if allowed && estimate < ceiling {
                    ceiling = estimate;
                    best = Some((machine, from, to));
                }
            }
        }
    }
    best
}

struct SlotHints {
    ranges: Vec<(u16, u16)>,
}
impl SlotHints {
    fn new(p: &Pre) -> Self {
        Self {
            ranges: vec![(u16::MAX, u16::MAX); p.elig_flat.len()],
        }
    }
    #[inline(always)]
    fn boundary<const TAIL: bool>(g: &Graph, row: &[usize], value: u32, at: u16) -> usize {
        let len = row.len();
        let check = |pos: usize| unsafe {
            let o = *row.get_unchecked(pos);
            if TAIL {
                g.qe(o) > value
            } else {
                g.he(o) <= value
            }
        };
        let hint = usize::from(at);
        if hint <= len {
            if hint > 0 && !check(hint - 1) {
                if hint < 2 || check(hint - 2) {
                    return hint - 1;
                }
                if hint < 3 || check(hint - 3) {
                    return hint - 2;
                }
                return row[..hint - 2].partition_point(|&o| {
                    if TAIL {
                        g.qe(o) > value
                    } else {
                        g.he(o) <= value
                    }
                });
            }
            if hint == len || !check(hint) {
                return hint;
            }
            if hint + 1 >= len || !check(hint + 1) {
                return hint + 1;
            }
            if hint + 2 >= len || !check(hint + 2) {
                return hint + 2;
            }
            return hint
                + 3
                + row[hint + 3..].partition_point(|&o| {
                    if TAIL {
                        g.qe(o) > value
                    } else {
                        g.he(o) <= value
                    }
                });
        }
        row.partition_point(|&o| {
            if TAIL {
                g.qe(o) > value
            } else {
                g.he(o) <= value
            }
        })
    }
    #[inline(always)]
    fn get(
        &mut self,
        g: &Graph,
        row: &[usize],
        index: usize,
        release: u32,
        tail: u32,
    ) -> (usize, usize) {
        let slot = unsafe { self.ranges.get_unchecked_mut(index) };
        let l = Self::boundary::<false>(g, row, release, slot.0);
        let r = Self::boundary::<true>(g, row, tail, slot.1);
        *slot = (l.min(65535) as u16, r.min(65535) as u16);
        (l, r)
    }
}
fn hinted_move<const SLACK_MOVES: bool>(
    g: &Graph,
    path: &[usize],
    best_real: u32,
    re_exp: &[usize],
    it: usize,
    tabu_hi: &[usize],
    sweep_cap: usize,
    hints: &mut SlotHints,
) -> Option<(usize, usize, usize, u32)> {
    let mut chosen = None;
    let mut bl = u32::MAX;
    let mut seen = 0usize;
    for &v in path {
        let elig = g.pre.eligible(v);
        if elig.len() < 2 {
            continue;
        }
        seen += 1;
        if seen > sweep_cap {
            break;
        }
        let m_cur = unsafe { *g.op_machine.get_unchecked(v) };
        let rpj = job_pred_end(g, v);
        let qsj = job_succ_tail(g, v);
        let tabu = is_tabu_op(tabu_hi, re_exp, v, it);
        for (idx, &(k, pk)) in elig.iter().enumerate() {
            if k == m_cur {
                continue;
            }
            let ceiling = if tabu { bl.min(best_real) } else { bl };
            if rpj + pk + qsj >= ceiling {
                continue;
            }
            let sequence = unsafe { g.machine_seq.get_unchecked(k) };
            let (left, right) = hints.get(g, sequence, g.pre.elig_off[v] + idx, rpj, qsj);
            let (slot, estimate) = if SLACK_MOVES && left > right {
                // Both job constraints dominate throughout this range.
                // Every slot has the same insertion bound.
                (right + (it + v) % (left - right + 1), rpj + qsj)
            } else {
                if left > right {
                    continue;
                }
                fast_cheapest_insertion(g, sequence, left, right, rpj, qsj)
            };
            let bound = estimate + pk;
            if bound < ceiling {
                chosen = Some((v, k, slot, bound));
                bl = bound;
            }
        }
    }
    chosen
}

fn hinted_swap<const SLACK_MOVES: bool>(
    g: &Graph,
    path: &[usize],
    best_real: u32,
    re_exp: &[usize],
    it: usize,
    tabu_hi: &[usize],
    sweep_cap: usize,
    hints: &mut SlotHints,
) -> Option<(usize, usize, u32)> {
    let (mut bv, mut bu, mut bl) = (0usize, 0usize, u32::MAX);
    let mut seen = 0usize;
    for &v in path {
        let elig_v = g.pre.eligible(v);
        if elig_v.len() < 2 {
            continue;
        }
        seen += 1;
        if seen > sweep_cap {
            break;
        }
        let mv = unsafe { *g.op_machine.get_unchecked(v) };
        let pv = unsafe { *g.mpos.get_unchecked(v) };
        let rpv = job_pred_end(g, v);
        let qsv = job_succ_tail(g, v);
        let v_tabu = is_tabu_op(tabu_hi, re_exp, v, it);
        let assigned = unsafe { g.machine_seq.get_unchecked(mv) };
        let hu_base = fast_slot_head(g, assigned, pv);
        let tu_base = fast_slot_tail(g, assigned, pv + 1);
        for (idx, &(k, pvk)) in elig_v.iter().enumerate() {
            if k == mv {
                continue;
            }
            if rpv + pvk + qsv >= bl {
                continue;
            }
            let seq = unsafe { g.machine_seq.get_unchecked(k) };
            let len = seq.len();
            if len == 0 {
                continue;
            }
            let (left, right) = hints.get(g, seq, g.pre.elig_off[v] + idx, rpv, qsv);
            if !SLACK_MOVES && left > right {
                continue;
            }
            let hi = right.max(left).min(len - 1);
            for pos in left.min(right)..hi + 1 {
                let u = unsafe { *seq.get_unchecked(pos) };
                let hv = fast_slot_head(g, seq, pos).max(rpv);
                let tv = fast_slot_tail(g, seq, pos + 1).max(qsv);
                let l_v = hv + pvk + tv;
                if l_v >= bl {
                    continue;
                }
                let pumv = g.pre.dur_on(u, mv);
                if pumv == u32::MAX {
                    continue;
                }
                if hu_base + pumv + tu_base >= bl {
                    continue;
                }
                let l_u = hu_base.max(job_pred_end(g, u)) + pumv + tu_base.max(job_succ_tail(g, u));
                let l = l_v.max(l_u);
                if l >= bl {
                    continue;
                }
                let take = !(v_tabu | is_tabu_op(tabu_hi, re_exp, u, it)) | (l < best_real);
                bv = choose_usize(take, v, bv);
                bu = choose_usize(take, u, bu);
                bl = choose_u32(take, l, bl);
            }
        }
    }
    if bl == u32::MAX {
        None
    } else {
        Some((bv, bu, bl))
    }
}

fn row_tabu<const SLACK_MOVES: bool>(
    g: &mut Graph,
    max_iter: usize,
    tenure: usize,
    full: bool,
    max_kicks: usize,
    fuel_floor: u64,
    rng: &mut SmallRng,
    hm: &HModel,
    use_gap: bool,
    abandon_above: u32,
    seed: &[u8; 32],
) -> Option<u32> {
    let fshift: u32 = 4;
    let mut hints = SlotHints::new(g.pre);
    let mut cur_real = g.eval()?;
    let mut hg = HGraph::new(hm);
    // These timing buffers keep their allocations for the lifetime of this
    // search. Let the incremental evaluator write through to them.
    hg.bind_mirror(
        g.heads.as_mut_ptr(),
        g.hend.as_mut_ptr(),
        g.qend.as_mut_ptr(),
    );
    let mut inc = mirror_load(&mut hg, hm, g);
    if inc {
        match fast_mirror_eval(g, &mut hg) {
            Some(mk) => {
                debug_assert_eq!(mk, cur_real);
                cur_real = mk;
            }
            None => {
                inc = false;
            }
        }
        if !inc {
            cur_real = g.eval()?;
        }
    }
    let mut best_om: Vec<usize> = g.op_machine.clone();
    let mut best_ms: Vec<Vec<usize>> = g.machine_seq.clone();
    let mut best_real = cur_real;
    let mut re_exp: Vec<usize> = vec![0; g.pre.n_ops];
    let mut swap_tabu = RecentPairs::new(g.pre.n_ops, seed);
    let mut tabu_hi: Vec<usize> = vec![0; g.pre.n_ops];
    let mut freq: Vec<u32> = vec![0; g.pre.n_ops];
    let mut no_improve = 0usize;
    let mut kick_failed = false;
    let max_no_improve = if max_kicks > 0 {
        patience(g.pre)
    } else {
        8 * tenure + 400
    };
    let sweep_cap = sweep_cap(g.pre);
    let mut kicks_left = max_kicks;
    let n_ops = g.pre.n_ops;
    let mut blocks = FastCriticalBlocks::new(n_ops);
    let mut critical_edges = CriticalEdges::new(g.pre);
    let mut path: Vec<usize> = Vec::with_capacity(n_ops);
    let mut moves: Vec<(usize, usize)> = Vec::with_capacity(n_ops);
    let mut blk: Vec<(u32, u32)> = Vec::with_capacity(n_ops);

    for it in 0..max_iter {
        if it >= 70000 && no_improve >= if tenure <= 20 { 42000 } else { 68000 } {
            break;
        }
        if use_gap && it == 15_000 && best_real > abandon_above {
            break;
        }
        if fuel_left() <= fuel_floor {
            break;
        }
        let ten = tenure + (no_improve >> 7).min(tenure * 2);
        let prefer_job = full && no_improve > 700 && it % 8 == 0;
        if !full || !critical_edges.collect(g, cur_real, it, prefer_job, &mut path, &mut moves) {
            critical_path_with_order(
                g,
                cur_real,
                &mut path,
                full && no_improve > 700 && it % 8 == 0,
            );
            if path.len() < 2 {
                break;
            }
            if full {
                blocks.collect(g, cur_real, it, &mut moves);
            } else {
                n5_moves(g, &path, &mut moves, &mut blk);
            }
        } else if path.len() < 2 {
            break;
        }
        if !SLACK_MOVES && moves.is_empty() {
            break;
        }

        let (score, fallback) = pick_swaps(g, &moves, it, best_real, &swap_tabu, &tabu_hi);
        let mut best_est = (score >> 32) as u32;
        let fb_est = (fallback >> 32) as u32;
        let mut best_swap = (best_est < INF).then(|| moves[score as u32 as usize]);
        let fb_swap = (fb_est < INF).then(|| moves[fallback as u32 as usize]);
        if SLACK_MOVES && no_improve > 20 && it % 4 == 0 {
            let offset = rng.gen_range(0..path.len());
            path.rotate_left(offset);
        }
        let mm = hinted_move::<SLACK_MOVES>(
            g, &path, best_real, &re_exp, it, &tabu_hi, sweep_cap, &mut hints,
        );
        let mm_l = mm.map_or(INF, |(_, _, _, l)| l);

        let xs = if best_est >= cur_real && mm_l >= cur_real {
            hinted_swap::<SLACK_MOVES>(
                g, &path, best_real, &re_exp, it, &tabu_hi, sweep_cap, &mut hints,
            )
        } else {
            None
        };
        let xs_l = xs.map_or(INF, |(_, _, l)| l);

        if best_swap.is_none() && mm.is_none() && xs.is_none() {
            if let Some((m, p)) = fb_swap {
                best_swap = Some((m, p));
                best_est = fb_est;
            } else {
                break;
            }
        }
        let insertion = if full
            && no_improve > 300
            && it % 8 == 0
            && cur_real <= best_est.min(mm_l).min(xs_l)
        {
            row_block_insertion(g, &moves, &swap_tabu, it, best_real, best_est.min(mm_l))
        } else {
            None
        };
        let mut insertion_revert = None;
        let mut mg_revert: Option<(usize, usize, usize, u32)> = None;
        let mut swap_revert: Option<(usize, usize)> = None;
        let mut xs_revert: Option<(usize, usize, usize, u32, usize, usize, usize, u32)> = None;
        let mut xs_hg: Option<((u32, usize, u32), (u32, usize, u32))> = None;
        let mut hg_old: (u32, usize, u32) = (0, 0, 0);
        if let Some((m, from, to)) = insertion {
            let op = g.machine_seq[m][from];
            let other = g.machine_seq[m][to];
            let lo = from.min(to);
            let hi = from.max(to);
            g.machine_seq[m].remove(from);
            g.machine_seq[m].insert(to, op);
            g.repair_span(
                m,
                lo.saturating_sub(1),
                (hi + 2).min(g.machine_seq[m].len()),
            );
            if inc {
                hg.relocate_within(op, to);
            }
            swap_tabu.insert((op.min(other), op.max(other)), it + ten);
            tabu_hi[op] = tabu_hi[op].max(it + ten);
            tabu_hi[other] = tabu_hi[other].max(it + ten);
            insertion_revert = Some((m, from, to, op));
        } else if xs_l
            < (if SLACK_MOVES {
                best_est.min(mm_l)
            } else {
                cur_real
            })
        {
            let (v, u, _) = xs.unwrap();
            let mv = g.op_machine[v];
            let k = g.op_machine[u];
            debug_assert_ne!(mv, k);
            debug_assert_eq!(
                Some(g.mpos[v]),
                g.machine_seq[mv].iter().position(|&x| x == v)
            );
            debug_assert_eq!(
                Some(g.mpos[u]),
                g.machine_seq[k].iter().position(|&x| x == u)
            );
            let pv = g.mpos[v];
            let pu = g.mpos[u];
            let dv_old = g.op_dur[v];
            let du_old = g.op_dur[u];
            let dv_new = g.pre.dur_on(v, k);
            let du_new = g.pre.dur_on(u, mv);
            g.machine_seq[mv][pv] = u;
            g.machine_seq[k][pu] = v;
            g.op_machine[v] = k;
            g.op_dur[v] = dv_new;
            g.op_machine[u] = mv;
            g.op_dur[u] = du_new;
            g.repair_adjacent(mv, pv);
            g.repair_adjacent(k, pu);
            if inc {
                let t1 = hg.reassign_at(v, k as u32, pu, dv_new);
                let t2 = hg.reassign_at(u, mv as u32, pv, du_new);
                xs_hg = Some((t1, t2));
            }
            let ten_v = ten + ((freq[v] >> fshift) as usize).min(ten);
            let ten_u = ten + ((freq[u] >> fshift) as usize).min(ten);
            re_exp[v] = it + ten_v;
            re_exp[u] = it + ten_u;
            freq[v] += 1;
            freq[u] += 1;
            if it + ten_v > tabu_hi[v] {
                tabu_hi[v] = it + ten_v;
            }
            if it + ten_u > tabu_hi[u] {
                tabu_hi[u] = it + ten_u;
            }
            xs_revert = Some((v, mv, pv, dv_old, u, k, pu, du_old));
        } else if mm_l < best_est {
            let (v, k, pos, _) = mm.unwrap();
            let m_old = g.op_machine[v];
            debug_assert_eq!(
                Some(g.mpos[v]),
                g.machine_seq[m_old].iter().position(|&x| x == v)
            );
            let p_old = g.mpos[v];
            let old_dur = g.op_dur[v];
            let dt = g.pre.dur_on(v, k);
            g.machine_seq[m_old].remove(p_old);
            g.op_machine[v] = k;
            g.op_dur[v] = dt;
            g.machine_seq[k].insert(pos, v);
            g.repair_removal(m_old, p_old);
            g.repair_insertion(k, pos);
            if inc {
                hg_old = hg.reassign_at(v, k as u32, pos, dt);
            }
            let ten_v = ten + ((freq[v] >> fshift) as usize).min(ten);
            re_exp[v] = it + ten_v;
            freq[v] += 1;
            if it + ten_v > tabu_hi[v] {
                tabu_hi[v] = it + ten_v;
            }
            mg_revert = Some((v, m_old, p_old, old_dur));
        } else if let Some((m, p)) = best_swap {
            let a = g.machine_seq[m][p];
            let b = g.machine_seq[m][p + 1];
            let best_pair = (a.min(b), a.max(b));
            g.machine_seq[m].swap(p, p + 1);
            g.repair_adjacent(m, p);
            if inc {
                hg.swap_adjacent(best_pair.0 as u32, best_pair.1 as u32);
            }
            let ten_a = ten + ((freq[best_pair.0] >> fshift) as usize).min(ten);
            let ten_b = ten + ((freq[best_pair.1] >> fshift) as usize).min(ten);
            swap_tabu.insert(best_pair, it + ten_a.max(ten_b));
            freq[best_pair.0] += 1;
            freq[best_pair.1] += 1;
            if it + ten_a > tabu_hi[best_pair.0] {
                tabu_hi[best_pair.0] = it + ten_a;
            }
            if it + ten_b > tabu_hi[best_pair.1] {
                tabu_hi[best_pair.1] = it + ten_b;
            }
            swap_revert = Some((m, p));
        } else {
            break;
        }
        let ev = if inc {
            fast_mirror_eval(g, &mut hg)
        } else {
            g.eval()
        };
        if inc {
            if let Some((v, _, _, _)) = mg_revert {
                g.hend[v] = g.heads[v] + g.op_dur[v];
            }
            if let Some((v, _, _, _, u, _, _, _)) = xs_revert {
                g.hend[v] = g.heads[v] + g.op_dur[v];
                g.hend[u] = g.heads[u] + g.op_dur[u];
            }
        }
        cur_real = match ev {
            Some(r) => r,
            None => {
                if let Some((m, from, to, op)) = insertion_revert {
                    let lo = from.min(to);
                    let hi = from.max(to);
                    g.machine_seq[m].remove(to);
                    g.machine_seq[m].insert(from, op);
                    g.repair_span(
                        m,
                        lo.saturating_sub(1),
                        (hi + 2).min(g.machine_seq[m].len()),
                    );
                    if inc {
                        hg.relocate_within(op, from);
                    }
                } else if let Some((v, mv, pv, dv_old, u, k, pu, du_old)) = xs_revert {
                    debug_assert_eq!(g.machine_seq[mv][pv], u);
                    debug_assert_eq!(g.machine_seq[k][pu], v);
                    g.machine_seq[mv][pv] = v;
                    g.machine_seq[k][pu] = u;
                    g.op_machine[v] = mv;
                    g.op_dur[v] = dv_old;
                    g.op_machine[u] = k;
                    g.op_dur[u] = du_old;
                    g.repair_adjacent(mv, pv);
                    g.repair_adjacent(k, pu);
                    if inc {
                        if let Some((t1, t2)) = xs_hg {
                            hg.undo_reassign(u, t2);
                            hg.undo_reassign(v, t1);
                        }
                    }
                } else if let Some((v, m_old, p_old, old_dur)) = mg_revert {
                    let k = g.op_machine[v];
                    debug_assert_eq!(
                        Some(g.mpos[v]),
                        g.machine_seq[k].iter().position(|&x| x == v)
                    );
                    let pn = g.mpos[v];
                    g.machine_seq[k].remove(pn);
                    g.op_machine[v] = m_old;
                    g.op_dur[v] = old_dur;
                    g.machine_seq[m_old].insert(p_old, v);
                    g.repair_removal(k, pn);
                    g.repair_insertion(m_old, p_old);
                    if inc {
                        hg.undo_reassign(v, hg_old);
                    }
                } else if let Some((m, p)) = swap_revert {
                    let a = g.machine_seq[m][p];
                    let b = g.machine_seq[m][p + 1];
                    g.machine_seq[m].swap(p, p + 1);
                    g.repair_adjacent(m, p);
                    if inc {
                        hg.swap_adjacent(a as u32, b as u32);
                    }
                }
                let ev2 = if inc {
                    fast_mirror_eval(g, &mut hg)
                } else {
                    g.eval()
                };
                if inc {
                    if let Some((v, _, _, _)) = mg_revert {
                        g.hend[v] = g.heads[v] + g.op_dur[v];
                    }
                    if let Some((v, _, _, _, u, _, _, _)) = xs_revert {
                        g.hend[v] = g.heads[v] + g.op_dur[v];
                        g.hend[u] = g.heads[u] + g.op_dur[u];
                    }
                }
                match ev2 {
                    Some(r) => r,
                    None => break,
                }
            }
        };
        if cur_real < best_real {
            best_real = cur_real;
            best_om.copy_from_slice(&g.op_machine);
            for (dst, src) in best_ms.iter_mut().zip(g.machine_seq.iter()) {
                dst.clear();
                dst.extend_from_slice(src);
            }
            no_improve = 0;
            kick_failed = false;
        } else {
            no_improve += 1;
            if no_improve >= max_no_improve {
                if kicks_left == 0 || kick_failed {
                    break;
                }
                g.reset(&best_om, &best_ms);
                kick_critical(g, 3 + (max_kicks - kicks_left), rng, &mut path, &mut moves);
                if inc {
                    inc = mirror_load(&mut hg, hm, g);
                }
                cur_real = match if inc {
                    fast_mirror_eval(g, &mut hg)
                } else {
                    g.eval()
                } {
                    Some(r) => r,
                    None => break,
                };
                re_exp.fill(0);
                swap_tabu.clear();
                for h in tabu_hi.iter_mut() {
                    *h = 0;
                }
                no_improve = 0;
                kicks_left -= 1;
                kick_failed = true;
            }
        }
    }
    g.reset(&best_om, &best_ms);
    g.eval();
    Some(best_real)
}

fn wide_glide<const SLACK_MOVES: bool>(
    g: &mut Graph,
    max_iter: usize,
    tenure: usize,
    full: bool,
    max_kicks: usize,
    fuel_floor: u64,
    rng: &mut SmallRng,
    hm: &HModel,
    use_gap: bool,
    abandon_above: u32,
    seed: &[u8; 32],
) -> Option<u32> {
    let mode = tenure / 100;
    let tenure = tenure % 100;
    let fshift: u32 = 5;
    let mut hints = SlotHints::new(g.pre);
    let mut repark = vec![0usize; g.pre.n_ops];
    let mut cur_real = g.eval()?;
    let mut hg = HGraph::new(hm);
    // These timing buffers keep their allocations for the lifetime of this
    // search. Let the incremental evaluator write through to them.
    hg.bind_mirror(
        g.heads.as_mut_ptr(),
        g.hend.as_mut_ptr(),
        g.qend.as_mut_ptr(),
    );
    let mut inc = mirror_load(&mut hg, hm, g);
    if inc {
        match fast_mirror_eval(g, &mut hg) {
            Some(mk) => {
                debug_assert_eq!(mk, cur_real);
                cur_real = mk;
            }
            None => {
                inc = false;
            }
        }
        if !inc {
            cur_real = g.eval()?;
        }
    }
    let mut best_om: Vec<usize> = g.op_machine.clone();
    let mut best_ms: Vec<Vec<usize>> = g.machine_seq.clone();
    let mut best_real = cur_real;
    let mut re_exp: Vec<usize> = vec![0; g.pre.n_ops];
    let mut swap_tabu = RecentPairs::new(g.pre.n_ops, seed);
    let mut tabu_hi: Vec<usize> = vec![0; g.pre.n_ops];
    let mut freq: Vec<u32> = vec![0; g.pre.n_ops];
    let mut no_improve = 0usize;
    let mut kick_failed = false;
    let max_no_improve = if max_kicks > 0 {
        patience(g.pre)
    } else {
        8 * tenure + 400
    };
    let sweep_cap = sweep_cap(g.pre);
    let mut kicks_left = max_kicks;
    let n_ops = g.pre.n_ops;
    let mut blocks = FastCriticalBlocks::new(n_ops);
    let mut critical_edges = CriticalEdges::new(g.pre);
    let mut path: Vec<usize> = Vec::with_capacity(n_ops);
    let mut moves: Vec<(usize, usize)> = Vec::with_capacity(n_ops);
    let mut blk: Vec<(u32, u32)> = Vec::with_capacity(n_ops);

    for it in 0..max_iter {
        if use_gap && it == 15_000 && best_real > abandon_above {
            break;
        }
        if fuel_left() <= fuel_floor {
            break;
        }
        let ten = tenure + (it / 19) % (tenure / 2 + 1);
        let prefer_job = full && no_improve > 700 && it % 8 == 0;
        if !full || !critical_edges.collect(g, cur_real, it, prefer_job, &mut path, &mut moves) {
            critical_path_with_order(
                g,
                cur_real,
                &mut path,
                full && no_improve > 700 && it % 8 == 0,
            );
            if path.len() < 2 {
                break;
            }
            if full {
                blocks.collect(g, cur_real, it, &mut moves);
            } else {
                n5_moves(g, &path, &mut moves, &mut blk);
            }
        } else if path.len() < 2 {
            break;
        }
        if !SLACK_MOVES && moves.is_empty() {
            break;
        }
        let (score, fallback) = pick_swaps(g, &moves, it, best_real, &swap_tabu, &tabu_hi);
        let mut best_est = (score >> 32) as u32;
        let fb_est = (fallback >> 32) as u32;
        let mut best_swap = (best_est < INF).then(|| moves[score as u32 as usize]);
        let fb_swap = (fb_est < INF).then(|| moves[fallback as u32 as usize]);
        if SLACK_MOVES && no_improve > 20 && it % 4 == 0 {
            let offset = rng.gen_range(0..path.len());
            path.rotate_left(offset);
        }
        let mm = hinted_move::<SLACK_MOVES>(
            g, &path, best_real, &re_exp, it, &tabu_hi, sweep_cap, &mut hints,
        );
        let mm_l = mm.map_or(INF, |(_, _, _, l)| l);

        let xs = if best_est >= cur_real && mm_l >= cur_real {
            hinted_swap::<SLACK_MOVES>(
                g, &path, best_real, &re_exp, it, &tabu_hi, sweep_cap, &mut hints,
            )
        } else {
            None
        };
        let xs_l = xs.map_or(INF, |(_, _, l)| l);

        if best_swap.is_none() && mm.is_none() && xs.is_none() {
            if let Some((m, p)) = fb_swap {
                best_swap = Some((m, p));
                best_est = fb_est;
            } else {
                break;
            }
        }
        let insertion = if it % [4, 3, 2, 1][mode % 4] == 0
            && (best_est.min(mm_l) >= cur_real || no_improve > 22)
        {
            let ceiling = if no_improve > 90 && it % 19 == 0 {
                cur_real.saturating_add(18)
            } else {
                best_est.min(mm_l).min(xs_l)
            };
            movable_chain(g, &path, rng, ceiling, it, &repark, mode).map(|(m, a, b, _)| (m, a, b))
        } else {
            None
        };
        let mut insertion_revert = None;
        let mut mg_revert: Option<(usize, usize, usize, u32)> = None;
        let mut swap_revert: Option<(usize, usize)> = None;
        let mut xs_revert: Option<(usize, usize, usize, u32, usize, usize, usize, u32)> = None;
        let mut xs_hg: Option<((u32, usize, u32), (u32, usize, u32))> = None;
        let mut hg_old: (u32, usize, u32) = (0, 0, 0);
        if let Some((m, from, to)) = insertion {
            let op = g.machine_seq[m][from];
            let other = g.machine_seq[m][to];
            let lo = from.min(to);
            let hi = from.max(to);
            g.machine_seq[m].remove(from);
            g.machine_seq[m].insert(to, op);
            g.repair_span(
                m,
                lo.saturating_sub(1),
                (hi + 2).min(g.machine_seq[m].len()),
            );
            if inc {
                hg.relocate_within(op, to);
            }
            swap_tabu.insert((op.min(other), op.max(other)), it + ten);
            tabu_hi[op] = tabu_hi[op].max(it + ten);
            tabu_hi[other] = tabu_hi[other].max(it + ten);
            repark[op] = it + ten + 3;
            insertion_revert = Some((m, from, to, op));
        } else if xs_l
            < (if SLACK_MOVES {
                best_est.min(mm_l)
            } else {
                cur_real
            })
        {
            let (v, u, _) = xs.unwrap();
            let mv = g.op_machine[v];
            let k = g.op_machine[u];
            debug_assert_ne!(mv, k);
            debug_assert_eq!(
                Some(g.mpos[v]),
                g.machine_seq[mv].iter().position(|&x| x == v)
            );
            debug_assert_eq!(
                Some(g.mpos[u]),
                g.machine_seq[k].iter().position(|&x| x == u)
            );
            let pv = g.mpos[v];
            let pu = g.mpos[u];
            let dv_old = g.op_dur[v];
            let du_old = g.op_dur[u];
            let dv_new = g.pre.dur_on(v, k);
            let du_new = g.pre.dur_on(u, mv);
            g.machine_seq[mv][pv] = u;
            g.machine_seq[k][pu] = v;
            g.op_machine[v] = k;
            g.op_dur[v] = dv_new;
            g.op_machine[u] = mv;
            g.op_dur[u] = du_new;
            g.repair_adjacent(mv, pv);
            g.repair_adjacent(k, pu);
            if inc {
                let t1 = hg.reassign_at(v, k as u32, pu, dv_new);
                let t2 = hg.reassign_at(u, mv as u32, pv, du_new);
                xs_hg = Some((t1, t2));
            }
            let ten_v = ten + ((freq[v] >> fshift) as usize).min(ten);
            let ten_u = ten + ((freq[u] >> fshift) as usize).min(ten);
            re_exp[v] = it + ten_v;
            re_exp[u] = it + ten_u;
            freq[v] += 1;
            freq[u] += 1;
            if it + ten_v > tabu_hi[v] {
                tabu_hi[v] = it + ten_v;
            }
            if it + ten_u > tabu_hi[u] {
                tabu_hi[u] = it + ten_u;
            }
            xs_revert = Some((v, mv, pv, dv_old, u, k, pu, du_old));
        } else if mm_l < best_est {
            let (v, k, pos, _) = mm.unwrap();
            let m_old = g.op_machine[v];
            debug_assert_eq!(
                Some(g.mpos[v]),
                g.machine_seq[m_old].iter().position(|&x| x == v)
            );
            let p_old = g.mpos[v];
            let old_dur = g.op_dur[v];
            let dt = g.pre.dur_on(v, k);
            g.machine_seq[m_old].remove(p_old);
            g.op_machine[v] = k;
            g.op_dur[v] = dt;
            g.machine_seq[k].insert(pos, v);
            g.repair_removal(m_old, p_old);
            g.repair_insertion(k, pos);
            if inc {
                hg_old = hg.reassign_at(v, k as u32, pos, dt);
            }
            let ten_v = ten + ((freq[v] >> fshift) as usize).min(ten);
            re_exp[v] = it + ten_v;
            freq[v] += 1;
            if it + ten_v > tabu_hi[v] {
                tabu_hi[v] = it + ten_v;
            }
            mg_revert = Some((v, m_old, p_old, old_dur));
        } else if let Some((m, p)) = best_swap {
            let a = g.machine_seq[m][p];
            let b = g.machine_seq[m][p + 1];
            let best_pair = (a.min(b), a.max(b));
            g.machine_seq[m].swap(p, p + 1);
            g.repair_adjacent(m, p);
            if inc {
                hg.swap_adjacent(best_pair.0 as u32, best_pair.1 as u32);
            }
            let ten_a = ten + ((freq[best_pair.0] >> fshift) as usize).min(ten);
            let ten_b = ten + ((freq[best_pair.1] >> fshift) as usize).min(ten);
            swap_tabu.insert(best_pair, it + ten_a.max(ten_b));
            freq[best_pair.0] += 1;
            freq[best_pair.1] += 1;
            if it + ten_a > tabu_hi[best_pair.0] {
                tabu_hi[best_pair.0] = it + ten_a;
            }
            if it + ten_b > tabu_hi[best_pair.1] {
                tabu_hi[best_pair.1] = it + ten_b;
            }
            swap_revert = Some((m, p));
        } else {
            break;
        }
        let ev = if inc {
            fast_mirror_eval(g, &mut hg)
        } else {
            g.eval()
        };
        if inc {
            if let Some((v, _, _, _)) = mg_revert {
                g.hend[v] = g.heads[v] + g.op_dur[v];
            }
            if let Some((v, _, _, _, u, _, _, _)) = xs_revert {
                g.hend[v] = g.heads[v] + g.op_dur[v];
                g.hend[u] = g.heads[u] + g.op_dur[u];
            }
        }
        cur_real = match ev {
            Some(r) => r,
            None => {
                if let Some((m, from, to, op)) = insertion_revert {
                    let lo = from.min(to);
                    let hi = from.max(to);
                    g.machine_seq[m].remove(to);
                    g.machine_seq[m].insert(from, op);
                    g.repair_span(
                        m,
                        lo.saturating_sub(1),
                        (hi + 2).min(g.machine_seq[m].len()),
                    );
                    if inc {
                        hg.relocate_within(op, from);
                    }
                } else if let Some((v, mv, pv, dv_old, u, k, pu, du_old)) = xs_revert {
                    debug_assert_eq!(g.machine_seq[mv][pv], u);
                    debug_assert_eq!(g.machine_seq[k][pu], v);
                    g.machine_seq[mv][pv] = v;
                    g.machine_seq[k][pu] = u;
                    g.op_machine[v] = mv;
                    g.op_dur[v] = dv_old;
                    g.op_machine[u] = k;
                    g.op_dur[u] = du_old;
                    g.repair_adjacent(mv, pv);
                    g.repair_adjacent(k, pu);
                    if inc {
                        if let Some((t1, t2)) = xs_hg {
                            hg.undo_reassign(u, t2);
                            hg.undo_reassign(v, t1);
                        }
                    }
                } else if let Some((v, m_old, p_old, old_dur)) = mg_revert {
                    let k = g.op_machine[v];
                    debug_assert_eq!(
                        Some(g.mpos[v]),
                        g.machine_seq[k].iter().position(|&x| x == v)
                    );
                    let pn = g.mpos[v];
                    g.machine_seq[k].remove(pn);
                    g.op_machine[v] = m_old;
                    g.op_dur[v] = old_dur;
                    g.machine_seq[m_old].insert(p_old, v);
                    g.repair_removal(k, pn);
                    g.repair_insertion(m_old, p_old);
                    if inc {
                        hg.undo_reassign(v, hg_old);
                    }
                } else if let Some((m, p)) = swap_revert {
                    let a = g.machine_seq[m][p];
                    let b = g.machine_seq[m][p + 1];
                    g.machine_seq[m].swap(p, p + 1);
                    g.repair_adjacent(m, p);
                    if inc {
                        hg.swap_adjacent(a as u32, b as u32);
                    }
                }
                let ev2 = if inc {
                    fast_mirror_eval(g, &mut hg)
                } else {
                    g.eval()
                };
                if inc {
                    if let Some((v, _, _, _)) = mg_revert {
                        g.hend[v] = g.heads[v] + g.op_dur[v];
                    }
                    if let Some((v, _, _, _, u, _, _, _)) = xs_revert {
                        g.hend[v] = g.heads[v] + g.op_dur[v];
                        g.hend[u] = g.heads[u] + g.op_dur[u];
                    }
                }
                match ev2 {
                    Some(r) => r,
                    None => break,
                }
            }
        };
        if cur_real < best_real {
            best_real = cur_real;
            best_om.copy_from_slice(&g.op_machine);
            for (dst, src) in best_ms.iter_mut().zip(g.machine_seq.iter()) {
                dst.clear();
                dst.extend_from_slice(src);
            }
            if best_real<=g.pre.desired_span {break;}
            no_improve = 0;
            kick_failed = false;
        } else {
            no_improve += 1;
            if no_improve >= max_no_improve {
                if kicks_left == 0 {
                    break;
                }
                g.reset(&best_om, &best_ms);
                kick_critical(g, 3 + (max_kicks - kicks_left), rng, &mut path, &mut moves);
                if inc {
                    inc = mirror_load(&mut hg, hm, g);
                }
                cur_real = match if inc {
                    fast_mirror_eval(g, &mut hg)
                } else {
                    g.eval()
                } {
                    Some(r) => r,
                    None => break,
                };
                re_exp.fill(0);
                swap_tabu.clear();
                for h in tabu_hi.iter_mut() {
                    *h = 0;
                }
                no_improve = 0;
                kicks_left -= 1;
                kick_failed = true;
            }
        }
    }
    g.reset(&best_om, &best_ms);
    g.eval();
    Some(best_real)
}

fn finish_glide(
    c: &Challenge,
    p: &Pre,
    seed: &Solution,
    level: usize,
    planned_floor: u64,
    reserve: u64,
) -> Option<Solution> {
    let mut rc = c.clone();
    for route in &mut rc.product_processing_times {
        route.reverse();
    }
    let mut rp = Pre::build(&rc);
    rp.sparse_timing = p.sparse_timing;
    rp.desired_span = p.desired_span;
    let fm = HModel::build(c);
    let rm = HModel::build(&rc);
    let mut rng = SmallRng::from_seed(c.seed);
    let mut best = solution_makespan(p, seed)?;
    let mut champ = seed.clone();
    let mut nearby = champ.clone();
    let mut path = Vec::new();
    let mut moves = Vec::new();
    let mut failures = 0;
    let allowance = fuel_left().saturating_sub(planned_floor);
    let floor = planned_floor.saturating_sub(reserve).max(FUEL_STOP);
    let cap = [8usize, 20, 48][level % 3];
    for stage in 0..cap {
        if fuel_left() <= floor || best<=p.desired_span {
            break;
        }
        let back = (stage + level / 3) % 2 == 0;
        let src = if stage % 6 == 4 { &nearby } else { &champ };
        let (pre, hm, start) = if back {
            (
                &rp,
                &rm,
                reflect_schedule(c, src, solution_makespan(p, src)?),
            )
        } else {
            (p, &fm, src.clone())
        };
        let (a, b) = schedule_order(pre, &start);
        let mut g = Graph::new(pre, a, b);
        let mut base = g.eval()?;
        if failures > 2 && stage % 3 == 2 {
            let strength = 1 + (stage % 7);
            kick_critical(&mut g, strength, &mut rng, &mut path, &mut moves);
            base = g.eval().unwrap_or(base);
        }
        let it = [14500, 26000, 45000][level % 3] * (1 + usize::from(stage % 6 == 1));
        let slice = (allowance / 8).min(if stage % 5 == 0 {
            14_000_000_000
        } else {
            9_000_000_000
        });
        let stop = floor.max(fuel_left().saturating_sub(slice));
        let span = wide_glide::<true>(
            &mut g,
            it,
            11 + ((stage * 7) % 15) + 100 * ((stage / 2 + level) % 4),
            true,
            2,
            stop,
            &mut rng,
            hm,
            false,
            INF,
            &c.seed,
        )
        .unwrap_or(base);
        let out = g.to_solution();
        let full = if back {
            reflect_schedule(&rc, &out, span)
        } else {
            out
        };
        if span < best {
            best = span;
            champ = full.clone();
            failures = 0;
        } else {
            failures += 1;
        }
        if span <= best + 40 {
            nearby = full;
        }
    }
    Some(champ)
}

struct SearchCarry {
    best_om: Vec<usize>,
    best_ms: Vec<Vec<usize>>,
    best_real: u32,
    re_exp: Vec<usize>,
    swap_tabu: HashMap<(usize, usize), usize>,
    tabu_hi: Vec<usize>,
    freq: Vec<u32>,
    no_improve: usize,
    kick_failed: bool,
    kicks_left: usize,
    elapsed: usize,
    live: bool,
}
impl SearchCarry {
    fn new(g: &Graph, v: u32, kicks: usize, seed: &[u8; 32]) -> Self {
        Self {
            best_om: g.op_machine.clone(),
            best_ms: g.machine_seq.clone(),
            best_real: v,
            re_exp: vec![0; g.pre.n_ops],
            swap_tabu: HashMap::with_hasher(seeded_hasher(seed)),
            tabu_hi: vec![0; g.pre.n_ops],
            freq: vec![0; g.pre.n_ops],
            no_improve: 0,
            kick_failed: false,
            kicks_left: kicks,
            elapsed: 0,
            live: true,
        }
    }
}
fn continue_tabu<const SLACK_MOVES: bool>(
    g: &mut Graph,
    max_iter: usize,
    tenure: usize,
    full: bool,
    max_kicks: usize,
    fuel_floor: u64,
    rng: &mut SmallRng,
    hm: &HModel,
    use_gap: bool,
    abandon_above: u32,
    seed: &[u8; 32],
    carry: &mut Option<SearchCarry>,
) -> Option<u32> {
    let fshift: u32 = 4;
    let mut hints = SlotHints::new(g.pre);
    let mut cur_real = g.eval()?;
    let mut hg = HGraph::new(hm);
    // These timing buffers keep their allocations for the lifetime of this
    // search. Let the incremental evaluator write through to them.
    hg.bind_mirror(
        g.heads.as_mut_ptr(),
        g.hend.as_mut_ptr(),
        g.qend.as_mut_ptr(),
    );
    let mut inc = mirror_load(&mut hg, hm, g);
    if inc {
        match fast_mirror_eval(g, &mut hg) {
            Some(mk) => {
                debug_assert_eq!(mk, cur_real);
                cur_real = mk;
            }
            None => {
                inc = false;
            }
        }
        if !inc {
            cur_real = g.eval()?;
        }
    }
    let mut state = carry
        .take()
        .unwrap_or_else(|| SearchCarry::new(g, cur_real, max_kicks, seed));
    let SearchCarry {
        mut best_om,
        mut best_ms,
        mut best_real,
        mut re_exp,
        mut swap_tabu,
        mut tabu_hi,
        mut freq,
        mut no_improve,
        mut kick_failed,
        mut kicks_left,
        mut elapsed,
        ..
    } = state;
    let max_no_improve = if max_kicks > 0 {
        patience(g.pre)
    } else {
        8 * tenure + 400
    };
    let sweep_cap = sweep_cap(g.pre);
    let mut live = true;
    let n_ops = g.pre.n_ops;
    let mut blocks = FastCriticalBlocks::new(n_ops);
    let mut critical_edges = CriticalEdges::new(g.pre);
    let mut path: Vec<usize> = Vec::with_capacity(n_ops);
    let mut moves: Vec<(usize, usize)> = Vec::with_capacity(n_ops);
    let mut blk: Vec<(u32, u32)> = Vec::with_capacity(n_ops);

    for _ in 0..max_iter {
        let it = elapsed;
        if use_gap && it == 15_000 && best_real > abandon_above {
            break;
        }
        if fuel_left() <= fuel_floor {
            break;
        }
        elapsed += 1;
        let ten = tenure + (no_improve >> 7).min(tenure * 2);
        let prefer_job = full && no_improve > 700 && it % 8 == 0;
        if !full || !critical_edges.collect(g, cur_real, it, prefer_job, &mut path, &mut moves) {
            critical_path_with_order(
                g,
                cur_real,
                &mut path,
                full && no_improve > 700 && it % 8 == 0,
            );
            if path.len() < 2 {
                live = false;
                break;
            }
            if full {
                blocks.collect(g, cur_real, it, &mut moves);
            } else {
                n5_moves(g, &path, &mut moves, &mut blk);
            }
        } else if path.len() < 2 {
            break;
        }
        if !SLACK_MOVES && moves.is_empty() {
            live = false;
            break;
        }

        let mut best_pos = (0usize, 0usize);
        let mut best_est = INF;
        let mut best_pair = (0usize, 0usize);
        let mut fb_pos = (0usize, 0usize);
        let mut fb_est = INF;
        let mut fb_pair = (0usize, 0usize);
        for &(m, p) in &moves {
            let seq = unsafe { g.machine_seq.get_unchecked(m) };
            let a = unsafe { *seq.get_unchecked(p) };
            let b = unsafe { *seq.get_unchecked(p + 1) };
            let pair = (a.min(b), a.max(b));
            let est = swap_estimate(g, m, p);
            let is_tabu =
                if unsafe { (*tabu_hi.get_unchecked(a) <= it) | (*tabu_hi.get_unchecked(b) <= it) }
                {
                    false
                } else {
                    swap_tabu.get(&pair).map_or(false, |&exp| exp > it)
                };
            debug_assert_eq!(is_tabu, swap_tabu.get(&pair).map_or(false, |&exp| exp > it));
            let take = (!is_tabu | (est < best_real)) & (est < best_est);
            best_est = choose_u32(take, est, best_est);
            best_pos.0 = choose_usize(take, m, best_pos.0);
            best_pos.1 = choose_usize(take, p, best_pos.1);
            best_pair.0 = choose_usize(take, pair.0, best_pair.0);
            best_pair.1 = choose_usize(take, pair.1, best_pair.1);
            let take_fb = est < fb_est;
            fb_est = choose_u32(take_fb, est, fb_est);
            fb_pos.0 = choose_usize(take_fb, m, fb_pos.0);
            fb_pos.1 = choose_usize(take_fb, p, fb_pos.1);
            fb_pair.0 = choose_usize(take_fb, pair.0, fb_pair.0);
            fb_pair.1 = choose_usize(take_fb, pair.1, fb_pair.1);
        }
        let mut best_swap = (best_est < INF).then_some(best_pos);
        let fb_swap = (fb_est < INF).then_some(fb_pos);
        if SLACK_MOVES && no_improve > 20 && it % 4 == 0 {
            let offset = rng.gen_range(0..path.len());
            path.rotate_left(offset);
        }
        let mm = hinted_move::<SLACK_MOVES>(
            g, &path, best_real, &re_exp, it, &tabu_hi, sweep_cap, &mut hints,
        );
        let mm_l = mm.map_or(INF, |(_, _, _, l)| l);

        let xs = if best_est >= cur_real && mm_l >= cur_real {
            hinted_swap::<SLACK_MOVES>(
                g, &path, best_real, &re_exp, it, &tabu_hi, sweep_cap, &mut hints,
            )
        } else {
            None
        };
        let xs_l = xs.map_or(INF, |(_, _, l)| l);

        if best_swap.is_none() && mm.is_none() && xs.is_none() {
            if let Some((m, p)) = fb_swap {
                best_swap = Some((m, p));
                best_est = fb_est;
                best_pair = fb_pair;
            } else {
                live = false;
                break;
            }
        }
        let insertion = if full
            && no_improve > 300
            && it % 8 == 0
            && cur_real <= best_est.min(mm_l).min(xs_l)
        {
            best_block_insertion(g, &moves, &swap_tabu, it, best_real, best_est.min(mm_l))
        } else {
            None
        };
        let mut insertion_revert = None;
        let mut mg_revert: Option<(usize, usize, usize, u32)> = None;
        let mut swap_revert: Option<(usize, usize)> = None;
        let mut xs_revert: Option<(usize, usize, usize, u32, usize, usize, usize, u32)> = None;
        let mut xs_hg: Option<((u32, usize, u32), (u32, usize, u32))> = None;
        let mut hg_old: (u32, usize, u32) = (0, 0, 0);
        if let Some((m, from, to)) = insertion {
            let op = g.machine_seq[m][from];
            let other = g.machine_seq[m][to];
            let lo = from.min(to);
            let hi = from.max(to);
            g.machine_seq[m].remove(from);
            g.machine_seq[m].insert(to, op);
            g.repair_span(
                m,
                lo.saturating_sub(1),
                (hi + 2).min(g.machine_seq[m].len()),
            );
            if inc {
                hg.relocate_within(op, to);
            }
            swap_tabu.insert((op.min(other), op.max(other)), it + ten);
            tabu_hi[op] = tabu_hi[op].max(it + ten);
            tabu_hi[other] = tabu_hi[other].max(it + ten);
            insertion_revert = Some((m, from, to, op));
        } else if xs_l
            < (if SLACK_MOVES {
                best_est.min(mm_l)
            } else {
                cur_real
            })
        {
            let (v, u, _) = xs.unwrap();
            let mv = g.op_machine[v];
            let k = g.op_machine[u];
            debug_assert_ne!(mv, k);
            debug_assert_eq!(
                Some(g.mpos[v]),
                g.machine_seq[mv].iter().position(|&x| x == v)
            );
            debug_assert_eq!(
                Some(g.mpos[u]),
                g.machine_seq[k].iter().position(|&x| x == u)
            );
            let pv = g.mpos[v];
            let pu = g.mpos[u];
            let dv_old = g.op_dur[v];
            let du_old = g.op_dur[u];
            let dv_new = g.pre.dur_on(v, k);
            let du_new = g.pre.dur_on(u, mv);
            g.machine_seq[mv][pv] = u;
            g.machine_seq[k][pu] = v;
            g.op_machine[v] = k;
            g.op_dur[v] = dv_new;
            g.op_machine[u] = mv;
            g.op_dur[u] = du_new;
            g.repair_adjacent(mv, pv);
            g.repair_adjacent(k, pu);
            if inc {
                let t1 = hg.reassign_at(v, k as u32, pu, dv_new);
                let t2 = hg.reassign_at(u, mv as u32, pv, du_new);
                xs_hg = Some((t1, t2));
            }
            let ten_v = ten + ((freq[v] >> fshift) as usize).min(ten);
            let ten_u = ten + ((freq[u] >> fshift) as usize).min(ten);
            re_exp[v] = it + ten_v;
            re_exp[u] = it + ten_u;
            freq[v] += 1;
            freq[u] += 1;
            if it + ten_v > tabu_hi[v] {
                tabu_hi[v] = it + ten_v;
            }
            if it + ten_u > tabu_hi[u] {
                tabu_hi[u] = it + ten_u;
            }
            xs_revert = Some((v, mv, pv, dv_old, u, k, pu, du_old));
        } else if mm_l < best_est {
            let (v, k, pos, _) = mm.unwrap();
            let m_old = g.op_machine[v];
            debug_assert_eq!(
                Some(g.mpos[v]),
                g.machine_seq[m_old].iter().position(|&x| x == v)
            );
            let p_old = g.mpos[v];
            let old_dur = g.op_dur[v];
            let dt = g.pre.dur_on(v, k);
            g.machine_seq[m_old].remove(p_old);
            g.op_machine[v] = k;
            g.op_dur[v] = dt;
            g.machine_seq[k].insert(pos, v);
            g.repair_removal(m_old, p_old);
            g.repair_insertion(k, pos);
            if inc {
                hg_old = hg.reassign_at(v, k as u32, pos, dt);
            }
            let ten_v = ten + ((freq[v] >> fshift) as usize).min(ten);
            re_exp[v] = it + ten_v;
            freq[v] += 1;
            if it + ten_v > tabu_hi[v] {
                tabu_hi[v] = it + ten_v;
            }
            mg_revert = Some((v, m_old, p_old, old_dur));
        } else if let Some((m, p)) = best_swap {
            g.machine_seq[m].swap(p, p + 1);
            g.repair_adjacent(m, p);
            if inc {
                hg.swap_adjacent(best_pair.0 as u32, best_pair.1 as u32);
            }
            let ten_a = ten + ((freq[best_pair.0] >> fshift) as usize).min(ten);
            let ten_b = ten + ((freq[best_pair.1] >> fshift) as usize).min(ten);
            swap_tabu.insert(best_pair, it + ten_a.max(ten_b));
            freq[best_pair.0] += 1;
            freq[best_pair.1] += 1;
            if it + ten_a > tabu_hi[best_pair.0] {
                tabu_hi[best_pair.0] = it + ten_a;
            }
            if it + ten_b > tabu_hi[best_pair.1] {
                tabu_hi[best_pair.1] = it + ten_b;
            }
            swap_revert = Some((m, p));
        } else {
            live = false;
            break;
        }
        let ev = if inc {
            fast_mirror_eval(g, &mut hg)
        } else {
            g.eval()
        };
        if inc {
            if let Some((v, _, _, _)) = mg_revert {
                g.hend[v] = g.heads[v] + g.op_dur[v];
            }
            if let Some((v, _, _, _, u, _, _, _)) = xs_revert {
                g.hend[v] = g.heads[v] + g.op_dur[v];
                g.hend[u] = g.heads[u] + g.op_dur[u];
            }
        }
        cur_real = match ev {
            Some(r) => r,
            None => {
                if let Some((m, from, to, op)) = insertion_revert {
                    let lo = from.min(to);
                    let hi = from.max(to);
                    g.machine_seq[m].remove(to);
                    g.machine_seq[m].insert(from, op);
                    g.repair_span(
                        m,
                        lo.saturating_sub(1),
                        (hi + 2).min(g.machine_seq[m].len()),
                    );
                    if inc {
                        hg.relocate_within(op, from);
                    }
                } else if let Some((v, mv, pv, dv_old, u, k, pu, du_old)) = xs_revert {
                    debug_assert_eq!(g.machine_seq[mv][pv], u);
                    debug_assert_eq!(g.machine_seq[k][pu], v);
                    g.machine_seq[mv][pv] = v;
                    g.machine_seq[k][pu] = u;
                    g.op_machine[v] = mv;
                    g.op_dur[v] = dv_old;
                    g.op_machine[u] = k;
                    g.op_dur[u] = du_old;
                    g.repair_adjacent(mv, pv);
                    g.repair_adjacent(k, pu);
                    if inc {
                        if let Some((t1, t2)) = xs_hg {
                            hg.undo_reassign(u, t2);
                            hg.undo_reassign(v, t1);
                        }
                    }
                } else if let Some((v, m_old, p_old, old_dur)) = mg_revert {
                    let k = g.op_machine[v];
                    debug_assert_eq!(
                        Some(g.mpos[v]),
                        g.machine_seq[k].iter().position(|&x| x == v)
                    );
                    let pn = g.mpos[v];
                    g.machine_seq[k].remove(pn);
                    g.op_machine[v] = m_old;
                    g.op_dur[v] = old_dur;
                    g.machine_seq[m_old].insert(p_old, v);
                    g.repair_removal(k, pn);
                    g.repair_insertion(m_old, p_old);
                    if inc {
                        hg.undo_reassign(v, hg_old);
                    }
                } else if let Some((m, p)) = swap_revert {
                    let a = g.machine_seq[m][p];
                    let b = g.machine_seq[m][p + 1];
                    g.machine_seq[m].swap(p, p + 1);
                    g.repair_adjacent(m, p);
                    if inc {
                        hg.swap_adjacent(a as u32, b as u32);
                    }
                }
                let ev2 = if inc {
                    fast_mirror_eval(g, &mut hg)
                } else {
                    g.eval()
                };
                if inc {
                    if let Some((v, _, _, _)) = mg_revert {
                        g.hend[v] = g.heads[v] + g.op_dur[v];
                    }
                    if let Some((v, _, _, _, u, _, _, _)) = xs_revert {
                        g.hend[v] = g.heads[v] + g.op_dur[v];
                        g.hend[u] = g.heads[u] + g.op_dur[u];
                    }
                }
                match ev2 {
                    Some(r) => r,
                    None => {
                        live = false;
                        break;
                    }
                }
            }
        };
        if cur_real < best_real {
            best_real = cur_real;
            best_om.copy_from_slice(&g.op_machine);
            for (dst, src) in best_ms.iter_mut().zip(g.machine_seq.iter()) {
                dst.clear();
                dst.extend_from_slice(src);
            }
            if best_real<=g.pre.desired_span {break;}
            no_improve = 0;
            kick_failed = false;
        } else {
            no_improve += 1;
            if no_improve >= max_no_improve {
                if kicks_left == 0 || kick_failed {
                    live = false;
                    break;
                }
                g.reset(&best_om, &best_ms);
                kick_critical(g, 3 + (max_kicks - kicks_left), rng, &mut path, &mut moves);
                if inc {
                    inc = mirror_load(&mut hg, hm, g);
                }
                cur_real = match if inc {
                    fast_mirror_eval(g, &mut hg)
                } else {
                    g.eval()
                } {
                    Some(r) => r,
                    None => {
                        live = false;
                        break;
                    }
                };
                re_exp.fill(0);
                swap_tabu.clear();
                for h in tabu_hi.iter_mut() {
                    *h = 0;
                }
                no_improve = 0;
                kicks_left -= 1;
                kick_failed = true;
            }
        }
    }
    let out = SearchCarry {
        best_om,
        best_ms,
        best_real,
        re_exp,
        swap_tabu,
        tabu_hi,
        freq,
        no_improve,
        kick_failed,
        kicks_left,
        elapsed,
        live,
    };
    *carry = Some(out);
    Some(best_real)
}

struct SlotArm<'a> {
    g: Graph<'a>,
    memo: Option<SearchCarry>,
    random: SmallRng,
    value: u32,
    old: u32,
    family: usize,
    rank: usize,
    backward: bool,
}
impl<'a> SlotArm<'a> {
    fn original(&self,reflected:&Challenge)->Option<Solution>{
        let local=self.solution()?;
        Some(if self.backward {reflect_schedule(reflected,&local,self.value)} else {local})
    }
    fn solution(&self) -> Option<Solution> {
        let mem = self.memo.as_ref()?;
        let mut g = Graph::new(self.g.pre, mem.best_om.clone(), mem.best_ms.clone());
        (g.eval() == Some(self.value)).then(|| g.to_solution())
    }
}
// Both parents give each job a precedence-respecting order. A weighted
// ordering of their operation starts preserves that order and lets us combine
// their machine choices without constructing a cyclic disjunctive graph.
fn merge_schedules(pre: &Pre, a: &Solution, b: &Solution, weight: u64) -> Option<(u32, Solution)> {
    let mut priority = Vec::with_capacity(pre.n_ops);
    for (job, (left, right)) in a.job_schedule.iter().zip(&b.job_schedule).enumerate() {
        for (operation, (&(_, start_a), &(_, start_b))) in left.iter().zip(right).enumerate() {
            priority.push((u64::from(start_a) * weight + u64::from(start_b) * (4 - weight),
                           job, operation));
        }
    }
    priority.sort_unstable();
    let mut calendars = vec![Vec::<(u32, u32)>::new(); pre.num_machines];
    let mut ready = vec![0; pre.num_jobs];
    let mut child = a.clone();
    for (_, job, operation) in priority {
        let id = pre.op_id(job, operation);
        let left = a.job_schedule[job][operation].0;
        let right = b.job_schedule[job][operation].0;
        let machines = if weight >= 2 { [left, right] } else { [right, left] };
        let mut best = (u32::MAX, usize::MAX, 0, 0);
        for (rank, &machine) in machines.iter().enumerate() {
            if rank == 1 && machine == machines[0] { break; }
            let duration = pre.dur_on(id, machine);
            let row = &calendars[machine];
            let mut start = ready[job];
            let mut pos = row.partition_point(|&(_, end)| end <= start);
            while pos < row.len() && start.checked_add(duration)? > row[pos].0 {
                start = row[pos].1;
                pos += 1;
            }
            best = best.min((start.checked_add(duration)?, rank, start, pos));
        }
        let (end, rank, start, pos) = best;
        let machine = machines[rank];
        calendars[machine].insert(pos, (start, end));
        child.job_schedule[job][operation] = (machine, start);
        ready[job] = end;
    }
    Some((*ready.iter().max()?, child))
}

fn league_search<const FORWARD_ONLY:bool>(
    c: &Challenge,
    p: &Pre,
    pool: &[(u32, Solution, usize)],
    epochs: Vec<Option<(u32, Solution, usize)>>,
    mut best: (u32, Solution),
    rng: &mut SmallRng,
    entry: u64,
    baseline: u32,
    bound: u32,
    reflected:&Challenge,
    reverse_pre:&Pre,
    save: &dyn Fn(&Solution) -> Result<()>,
) -> Result<()> {
    let ratio = |v:u32| u64::from(v)*1000/u64::from(baseline.max(1));
    let goal=p.desired_span;
    if best.0<=goal || best.0<=bound { return Ok(()); }
    let mut reserve = 0;
    let ktm = plan_scale();
    let total_fuel=112_000_000_000f64;
    let racing_fuel=82_000_000_000f64;
    let mut end = entry.saturating_sub((total_fuel * ktm) as u64).max(FUEL_STOP);
    let deep = entry.saturating_sub((racing_fuel * ktm) as u64).max(end);
    let model = HModel::build(c);
    let reverse_model=HModel::build(reflected);
    let mut roots: Vec<_> = pool.iter().take(3).cloned().collect();
    let mut extra: Vec<_> = epochs.into_iter().flatten().collect();
    extra.sort_by_key(|x| x.0);
    for candidate in extra {
        if roots.len() == 8 {
            break;
        }
        if roots
            .iter()
            .all(|v| v.2 != candidate.2 && v.0 != candidate.0)
        {
            roots.push(candidate);
        }
    }
    let mut arms = Vec::new();
    for (i, (v, s, fam)) in roots.into_iter().enumerate() {
        let backward=!FORWARD_ONLY && (fam/20)%2==1;
        let view=if backward {reverse_pre} else {p};
        let start=if backward {reflect_schedule(c,&s,v)} else {s};
        let (a,b)=schedule_order(view,&start);
        let mut salt = c.seed;
        for x in &mut salt {
            *x ^= rng.gen::<u8>();
        }
        arms.push(SlotArm {
            g: Graph::new(view,a,b),
            backward,
            memo: None,
            random: SmallRng::from_seed(salt),
            value: v,
            old: v,
            family: fam / 20,
            rank: i,
        });
    }
    for stage in 0..3 {
        let budgets=[1_600_000_000u64,3_000_000_000,7_200_000_000];
        let slice=(budgets[stage] as f64*ktm) as u64;
        let steps = [24500, 58000, 120000][stage];
        for arm in &mut arms {
            if best.0<=goal || best.0<=bound { return Ok(()); }
            if fuel_left() <= deep {
                break;
            }
            let floor = fuel_left().saturating_sub(slice).max(deep);
            arm.old = arm.value;
            if let Some(v) = continue_tabu::<false>(
                &mut arm.g,
                steps,
                16 + 2 * (arm.rank % 3),
                true,
                5,
                floor,
                &mut arm.random,
                if arm.backward {&reverse_model} else {&model},
                false,
                INF,
                &c.seed,
                &mut arm.memo,
            ) {
                arm.value = v;
                if v < best.0 {
                    if let Some(s) = arm.original(reflected) {
                        best = (v, s);
                        save(&best.1)?;
                        if v <= bound {
                            return Ok(());
                        }
                    }
                }
            }
        }
        if best.0<=goal || best.0<=bound {return Ok(());}
        // No ratio-based exits: every nonce keeps racing to its fuel budget.
        if stage == 0 && arms.len() >= 3 && best.0 > goal && fuel_left() > deep {
            let last = arms.len() - 1;
            let mate = arms[1..last].iter().find(|arm| arm.family != arms[0].family);
            if let Some(other) = mate.and_then(|arm| arm.original(reflected)) {
                let child = [1, 2, 3].into_iter()
                    .filter_map(|weight| merge_schedules(p, &best.1, &other, weight))
                    .min_by_key(|(span, _)| *span);
                // Pay for a walk from the child only when it already outranks
                // an arm that would survive the ordinary successive-halving cut.
                let survivor = last.min(if FORWARD_ONLY { 4 } else { 3 });
                if let Some((span, solution)) = child.filter(|(v, _)| *v < arms[survivor].value) {
                    if span < best.0 {
                        save(&solution)?;
                        best = (span, solution.clone());
                    }
                    let (machines, rows) = schedule_order(p, &solution);
                    let arm = &mut arms[last];
                    arm.g = Graph::new(p, machines, rows);
                    arm.backward = false;
                    arm.memo = None;
                    arm.value = span;
                    arm.old = span;
                    arm.family = usize::MAX;
                    arms.sort_by_key(|arm| arm.value);
                }
            }
        }
        let keep=(if FORWARD_ONLY {[5,3,2]}else{[4,2,2]})[stage].min(arms.len());
        if keep >= 3 && arms.len() > keep {
            let primary = arms[0].family;
            let mark = arms[keep - 1].value;
            if let Some(ix) = (keep..arms.len())
                .filter(|&i| arms[i].value <= mark + mark / 160 && arms[i].family != primary)
                .max_by_key(|&i| arms[i].old.saturating_sub(arms[i].value))
            {
                if arms[ix].old.saturating_sub(arms[ix].value)
                    > arms[keep - 1].old.saturating_sub(arms[keep - 1].value) + mark / 120
                {
                    arms.swap(ix, keep - 1);
                }
            }
        }
        arms.truncate(keep);
    }
    for (k, arm) in arms.iter_mut().enumerate() {
        if fuel_left() <= deep {
            break;
        }
        let floor = if k == 0 {
            fuel_left().saturating_sub((fuel_left() - deep) * 3 / 5)
        } else {
            deep
        };
        if k == 1 && arm.value > best.0.saturating_add(best.0.div_ceil(135)) {
            // The first finalist already opened a lead. Give the finishing
            // search its usual restart sizes and a little of the saved work.
            let saved = fuel_left().saturating_sub(deep);
            end = end.saturating_add(saved);
            reserve = (saved / 8).min(2_000_000_000);
            break;
        }
        if k == 1 || arm.memo.as_ref().is_some_and(|m| m.no_improve > 55000) {
            if let Some(s) = arm.solution() {
                let view=if arm.backward {reverse_pre} else {p};
                let (a,b)=schedule_order(view,&s);
                arm.g=Graph::new(view,a,b);
                arm.memo = None;
            }
        }
        if let Some(v) = continue_tabu::<false>(
            &mut arm.g,
            650000,
            20 + 3 * k,
            true,
            6,
            floor,
            &mut arm.random,
            if arm.backward {&reverse_model} else {&model},
            false,
            INF,
            &c.seed,
            &mut arm.memo,
        ) {
            arm.value = v;
            if v < best.0 {
                if let Some(s) = arm.original(reflected) {
                    best = (v, s);
                    save(&best.1)?;
                }
            }
        }
    }
    if best.0<=goal || best.0<=bound {return Ok(());}
    if best.0 > bound && fuel_left() > end {
        if let Some(s) = finish_glide(c, p, &best.1, 1, end, reserve) {
            if let Some(v)=solution_makespan(p,&s).filter(|&v|v<best.0) {
                save(&s)?;
                best=(v,s);
            }
        }
    }
    // Give close schedules a second neighborhood. Alternate the direction
    // of the initial sweep and move a different block of critical operations.
    let fraction=u64::from(best.0)*1000/u64::from(baseline.max(1));
    if best.0>goal && (819..=834).contains(&fraction) && best.0>bound && fuel_left()>14_000_000_000 {
        let mut alt=c.clone();
        alt.seed.rotate_right(9);
        let floor=fuel_left().saturating_sub(12_000_000_000).max(FUEL_STOP);
        if let Some(s)=finish_glide(&alt,p,&best.1,3,floor,0) {
            if let Some(v)=solution_makespan(p,&s).filter(|&v|v<best.0){
                save(&s)?;
                best=(v,s);
            }
        }
        // Launch the next walk from the better of a reverse window repair
        // and the current schedule. A failed repair cannot replace the elite.
        if best.0>bound && fuel_left()>22_000_000_000 {
            let window=fuel_left()-4_000_000_000;
            if let Some(s)=slack_polish(c,p,&best.1,window) {
                if let Some(v)=solution_makespan(p,&s).filter(|&v|v<best.0){
                    save(&s)?;
                    best=(v,s);
                }
            }
            let stop=fuel_left().saturating_sub(15_000_000_000).max(FUEL_STOP);
            alt.seed.rotate_left(17);
            if let Some(s)=finish_glide(&alt,p,&best.1,2,stop,0) {
                if solution_makespan(p,&s).is_some_and(|v|v<best.0){save(&s)?;}
            }
        }
    }
    Ok(())
}
// Refine fixed machine sequences from either end of a feasible flow schedule.
pub(super) fn refine_flow_order(
    challenge: &Challenge, incumbent: &Solution, span: u32, reverse: bool,
) -> Result<Option<Solution>> {
    let mut backward;
    let reflected;
    let (view, start) = if reverse {
        backward = challenge.clone();
        for route in &mut backward.product_processing_times { route.reverse(); }
        reflected = reflect_schedule(challenge, incumbent, span);
        (&backward, &reflected)
    } else {
        (challenge, incumbent)
    };
    let pre = Pre::build(view);
    let (lanes, order) = schedule_order(&pre, start);
    let mut graph = Graph::new(&pre, lanes, order);
    let model = HModel::build(view);
    let mut salt = challenge.seed;
    salt[5] = salt[5].wrapping_add(u8::from(reverse));
    let mut rng = SmallRng::from_seed(salt);
    let floor = fuel_left().saturating_sub(2_000_000_000).max(FUEL_STOP);
    let improved = tabu_run(&mut graph, 1800, 8 + pre.num_jobs / 4, true, 2,
        floor, &mut rng, &model, false, INF, &salt);
    if let Some(m) = improved.filter(|&m| m < span) {
        let result = graph.to_solution();
        let restored = if reverse { reflect_schedule(view, &result, m) } else { result };
        if challenge.evaluate_makespan(&restored)? < span { return Ok(Some(restored)); }
    }
    Ok(None)
}
