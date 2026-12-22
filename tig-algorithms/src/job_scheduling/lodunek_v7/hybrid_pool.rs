use anyhow::Result;
use rand::{rngs::SmallRng, Rng, SeedableRng};
use crate::{seeded_hasher, HashMap};
use super::{hybrid_engine, Der};
use tig_challenges::job_scheduling::*;

const INF: u32 = u32::MAX / 4;
const FUEL_STOP: u64 = 100_000_000;
use super::super::fuel_left;

struct LoadBias {
    machine: usize,
    share: f64,
}

impl LoadBias {
    fn build(der: &Der) -> Self {
        let mut machine = 0;
        let mut load = f64::NEG_INFINITY;
        for (m, &w) in der.machine_load0.iter().enumerate() {
            if w > load { load = w; machine = m; }
        }
        let share = (load / der.avg_machine_load).clamp(1.0, 4.0);
        Self { machine, share }
    }
}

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

#[inline(always)]
fn choose_u64(take: bool, yes: u64, no: u64) -> u64 {
    let mask = 0u64.wrapping_sub(take as u64);
    (yes & mask) | (no & !mask)
}

#[inline(always)]
fn choose_u128(take: bool, yes: u128, no: u128) -> u128 {
    let mask = 0u128.wrapping_sub(take as u128);
    (yes & mask) | (no & !mask)
}

#[inline(always)]
fn choose_f64(take: bool, yes: f64, no: f64) -> f64 {
    f64::from_bits(choose_u64(take, yes.to_bits(), no.to_bits()))
}

#[inline(always)]
fn rank_key(estimate: u32, tie: u32) -> u64 {
    ((estimate as u64) << 32) | (!tie as u64)
}

#[inline(always)]
fn move_key(estimate: u32, gap: u32, operations: usize) -> u128 {
    ((estimate as u128) << 96) | ((gap as u128) << 64) | operations as u128
}

#[inline(always)]
fn age_aspiration(value: u32, best: u32) -> u32 {
    let midpoint = ((value as u64 + best as u64 + (value > best) as u64) / 2) as u32;
    choose_u32(value != INF, midpoint, value)
}


struct Pre {
    seed: [u8; 32],
    num_jobs: usize,
    num_machines: usize,
    job_ops: Vec<Vec<Vec<(usize, u32)>>>,
    job_nops: Vec<usize>,
    n_ops: usize,
    job_off: Vec<usize>,
    op_job: Vec<usize>,
    op_idx: Vec<usize>,
    common_route: bool,
    max_flex: usize,
    op_w: Vec<f64>,
    dur_pos: bool,
    dur_tab: Vec<u32>,
    dur_first: Vec<u32>,
    elig_off: Vec<usize>,
    elig_flat: Vec<(usize, u32)>,
}

impl Pre {
    fn build(challenge: &Challenge, common_route: bool) -> Self {
        let num_jobs = challenge.num_jobs;
        let mut job_ops: Vec<Vec<Vec<(usize, u32)>>> = Vec::with_capacity(num_jobs);
        for (product, &count) in challenge.jobs_per_product.iter().enumerate() {
            let ops = &challenge.product_processing_times[product];
            for _ in 0..count {
                let mut this_job = Vec::with_capacity(ops.len());
                for op in ops.iter() {
                    let cands = super::processing_row(op, challenge.num_machines)
                        .expect("machine id out of range").into_iter().enumerate()
                        .filter_map(|(m, t)| t.map(|t| (m, t))).collect();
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
                for &(m, t) in cands { dur_tab[m * off + oid] = t; }
            }
        }
        let mut dur_first = vec![u32::MAX; off * nm];
        for (j, ops) in job_ops.iter().enumerate() {
            for (oi, cands) in ops.iter().enumerate() {
                let oid = job_off[j] + oi;
                for &(m, t) in cands.iter().rev() { dur_first[oid * nm + m] = t; }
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
        Pre {
            seed: challenge.seed,
            num_jobs, num_machines: nm, job_ops, job_nops,
            n_ops: off, job_off, op_job, op_idx, common_route, max_flex,
            op_w, dur_pos, dur_tab, dur_first, elig_off, elig_flat,
        }
    }
    #[inline]
    fn op_id(&self, job: usize, oi: usize) -> usize { self.job_off[job] + oi }
    #[inline(always)]
    fn dur_first(&self, o: usize, m: usize) -> u32 {
        (*self.dur_first.get(o * self.num_machines + m).unwrap())
    }
    #[inline(always)]
    fn durations_on(&self, m: usize) -> &[u32] {
        (self.dur_tab.get(m * self.n_ops..(m + 1) * self.n_ops).unwrap())
    }
    #[inline(always)]
    fn eligible(&self, o: usize) -> &[(usize, u32)] {
        {
            let a = *self.elig_off.get(o).unwrap();
            let b = *self.elig_off.get(o + 1).unwrap();
            self.elig_flat.get(a..b).unwrap()
        }
    }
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

    fn repair_machine(&mut self, m: usize) {
        self.repair_span(m, 0, self.machine_seq[m].len());
    }

    #[inline(always)]
    fn repair_span(&mut self, m: usize, from: usize, to: usize) {
        let len = self.machine_seq[m].len();
        for i in from..to {
            {
                let seq = &self.machine_seq[m];
                let o = *seq.get(i).unwrap();
                let p = *seq.get(i.saturating_sub(1)).unwrap() | 0usize.wrapping_sub((i == 0) as usize);
                let sc = *seq.get((i + 1).min(len - 1)).unwrap() | 0usize.wrapping_sub((i + 1 == len) as usize);
                *self.mpos.get_mut(o).unwrap() = i;
                *self.mp.get_mut(o).unwrap() = p;
                *self.ms.get_mut(o).unwrap() = sc;
                *self.indeg0.get_mut(o).unwrap() = (*self.pre.op_idx.get(o).unwrap() > 0) as u8 + (i > 0) as u8;
            }
        }
    }

    #[inline(always)]
    fn repair_adjacent(&mut self, m: usize, p: usize) {
        self.repair_span(m, p.saturating_sub(1), (p + 3).min(self.machine_seq[m].len()));
    }

    #[inline(always)]
    fn hd(&self, o: usize) -> u32 { (*self.heads.get(o).unwrap()) }
    #[inline(always)]
    fn he(&self, o: usize) -> u32 { (*self.hend.get(o).unwrap()) }
    #[inline(always)]
    fn qe(&self, o: usize) -> u32 { (*self.qend.get(o).unwrap()) }
    #[inline(always)]
    fn du(&self, o: usize) -> u32 { (*self.op_dur.get(o).unwrap()) }
    #[inline(always)]
    fn oidx(&self, o: usize) -> usize { (*self.pre.op_idx.get(o).unwrap()) }
    #[inline(always)]
    fn ojob(&self, o: usize) -> usize { (*self.pre.op_job.get(o).unwrap()) }
    #[inline(always)]
    fn jnops(&self, j: usize) -> usize { (*self.pre.job_nops.get(j).unwrap()) }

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

#[inline(always)]
fn swap_estimate(g: &Graph, snap: &Snap, m: usize, p: usize) -> u32 {
    let seq = (g.machine_seq.get(m).unwrap());
    let a = (*seq.get(p).unwrap());
    let b = (*seq.get(p + 1).unwrap());
    let comp = |o: usize| g.he(o);
    let tailc = |o: usize| g.qe(o);
    let jp_comp = |o: usize| -> u32 { comp(o.saturating_sub(1)) & 0u32.wrapping_sub((g.oidx(o) > 0) as u32) };
    let js_tail = |o: usize| -> u32 {
        let j = g.ojob(o);
        tailc((o + 1).min(g.pre.n_ops - 1)) & 0u32.wrapping_sub((g.oidx(o) + 1 < g.jnops(j)) as u32)
    };
    let (pe, qc) = snap.insertion(m);
    let pm_comp = (*pe.get(p).unwrap());
    let sm_tail = (*qc.get(p + 2).unwrap());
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

#[inline(always)]
fn critical_path(g: &Graph, makespan: u32, path: &mut Vec<usize>) {
    let n = g.pre.n_ops;
    let crit = |o: usize| g.hd(o) + g.qe(o) == makespan;
    let mut start = usize::MAX;
    if g.dur_pos {
        for &o in g.pre.job_off.iter() {
            if crit(o) & (g.hd(o) == 0) { start = o; break; }
        }
    } else {
        for o in 0..n {
            if crit(o) & (g.hd(o) == 0) { start = o; break; }
        }
    }
    if start == usize::MAX {
        let mut best = u32::MAX;
        for o in 0..n {
            let h = g.hd(o);
            let take = crit(o) & (h < best);
            best = choose_u32(take, h, best);
            start = choose_usize(take, o, start);
        }
    }
    path.clear();
    let mut cur = start;
    loop {
        path.push(cur);
        let end = g.he(cur);
        let msc = (*g.ms.get(cur).unwrap());
        let m = msc.min(n - 1);
        let j = (cur + 1).min(n - 1);
        let take_m = (msc != usize::MAX) & crit(m) & (g.hd(m) == end);
        let take_j = (g.oidx(cur) + 1 < g.jnops(g.ojob(cur))) & crit(j) & (g.hd(j) == end);
        let next = choose_usize(take_m, m, choose_usize(take_j, j, usize::MAX));
        if next == usize::MAX { break; }
        cur = next;
    }
    #[cfg(debug_assertions)]
    {
        fn reference(g: &Graph, makespan: u32, path: &mut Vec<usize>) {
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
                let msc = (*g.ms.get(cur).unwrap());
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
        let mut expected = Vec::new();
        reference(g, makespan, &mut expected);
        debug_assert_eq!(*path, expected);
    }
}

#[inline(always)]
fn n5_moves(g: &Graph, path: &[usize], moves: &mut Vec<(usize, usize)>, blk: &mut Vec<(u32, u32)>) {
    blk.clear();
    moves.clear();
    let mut s0 = 0usize;
    for i in 1..path.len() {
        let o = (*path.get(i).unwrap());
        let prev = (*path.get(i - 1).unwrap());
        if !((*g.op_machine.get(o).unwrap() == *g.op_machine.get(prev).unwrap()) & (*g.mpos.get(o).unwrap() == *g.mpos.get(prev).unwrap() + 1)) {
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
    if !pre.common_route { 60 } else { 80 }
}

#[inline]
fn patience(pre: &Pre) -> usize {
    debug_assert!(pre.max_flex > 1);
    if !pre.common_route { 150_000 }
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
            {
                let h = *hg.head.get(o).unwrap();
                *g.heads.get_mut(o).unwrap() = h;
                *g.hend.get_mut(o).unwrap() = h + *hg.dur.get(o).unwrap();
                *g.qend.get_mut(o).unwrap() = *hg.qend.get(o).unwrap();
            }
        }
    } else {
        for i in 0..hg.chg_n {
            {
                let o = *hg.chg.get(i).unwrap() as usize;
                let h = *hg.head.get(o).unwrap();
                *g.heads.get_mut(o).unwrap() = h;
                *g.hend.get_mut(o).unwrap() = h + *hg.dur.get(o).unwrap();
                *g.qend.get_mut(o).unwrap() = *hg.qend.get(o).unwrap();
            }
        }
    }
    hg.chg_n = 0;
    hg.chg_full = false;
    Some(mk)
}

#[inline(always)]
fn work<const ALT: bool>(g: &Graph) -> u64 {
    if ALT { g.op_dur.iter().map(|&d| d as u64).sum() } else { 0 }
}

fn tabu_run<const ALT: bool>(
    g: &mut Graph, max_iter: usize, tenure: usize,
    full: bool, max_kicks: usize, fuel_floor: u64, rng: &mut SmallRng,
    hm: &HModel, use_gap: bool, abandon_above: u32, bias: &LoadBias,
    fm_pat: usize,
) -> Option<u32> {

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
    let mut w_cur = work::<ALT>(g);
    let mut best_w = w_cur;
    let mut re_exp: Vec<usize> = vec![0; g.pre.n_ops];
    let mut swap_tabu: HashMap<(usize, usize), usize> = HashMap::with_hasher(seeded_hasher(&g.pre.seed));
    let mut tabu_hi: Vec<usize> = vec![0; g.pre.n_ops];
    let mut freq = vec![0u32; g.pre.n_ops];
    let mut no_improve = 0usize;
    let mut kick_failed = false;
    let mut aspire = { vec![INF; g.pre.num_machines] };
    let max_no_improve = if max_kicks > 0 {
        if !g.pre.common_route { fm_pat } else { patience(g.pre) }
    } else { 8 * tenure + 400 };
    let sweep_cap = sweep_cap(g.pre);
    let mut kicks_left = max_kicks;
    let n_ops = g.pre.n_ops;
    let mut snap = Snap::new(n_ops, g.machine_seq.len());
    let mut path: Vec<usize> = Vec::with_capacity(n_ops);
    let mut moves: Vec<(usize, usize)> = Vec::with_capacity(n_ops + 2);
    let mut blk: Vec<(u32, u32)> = Vec::with_capacity(n_ops);

    for it in 0..max_iter {
        let over = best_real.saturating_sub(abandon_above);
        let need = choose_usize(over > abandon_above / 50, 1_500,
            choose_usize(over > abandon_above / 100, 3_000, 5_000));
        let abandon = use_gap & (it > 0) & (best_real > abandon_above) & (no_improve >= need);
        if abandon | (fuel_left() <= fuel_floor) { break; }
        debug_assert!(re_exp.iter().zip(&tabu_hi).all(|(&r, &h)| r <= h));
        snap.fill(g, true);
        critical_path(g, cur_real, &mut path);
        if path.len() < 2 { break; }
        if full {
            block_moves(g, cur_real, &mut moves);
        } else { n5_moves(g, &path, &mut moves, &mut blk) };
        if moves.is_empty() { break; }
        let mut best_idx = 0usize;
        let mut best_est = INF;
        let mut best_key = rank_key(INF, 0);
        let mut fb_idx = 0usize;
        let mut fb_est = INF;
        for (idx, &(m, p)) in moves.iter().enumerate() {
            let seq = (g.machine_seq.get(m).unwrap());
            let a = (*seq.get(p).unwrap());
            let b = (*seq.get(p + 1).unwrap());
            let est = swap_estimate(g, &snap, m, p);
            let is_tabu = if ((*tabu_hi.get(a).unwrap() <= it) | (*tabu_hi.get(b).unwrap() <= it)) { false }
                          else { swap_tabu.get(&(a.min(b), a.max(b))).map_or(false, |&exp| exp > it) };
            debug_assert_eq!(is_tabu, swap_tabu.get(&(a.min(b), a.max(b))).map_or(false, |&exp| exp > it));
            let key = rank_key(est, g.qe(a).max(g.qe(b)));
            let admission = best_real.max((*aspire.get(m).unwrap()));
            let take = (!is_tabu | (est < admission)) & (key < best_key);
            best_key = choose_u64(take, key, best_key);
            best_est = choose_u32(take, est, best_est);
            best_idx = choose_usize(take, idx, best_idx);
            let take_fb = est < fb_est;
            fb_est = choose_u32(take_fb, est, fb_est);
            fb_idx = choose_usize(take_fb, idx, fb_idx);
        }
        let mut best_swap = (best_est < INF).then_some(moves[best_idx]);
        let fb_swap = (fb_est < INF).then_some(moves[fb_idx]);
        let mut mm_dw = 0i64;
        let mm = best_machine_move_mg::<ALT>(g, &snap, &path, best_real, &re_exp, it, sweep_cap, &aspire, &mut mm_dw);
        let mm_l = mm.map_or(INF, |(_, _, _, l)| l);
        let mut xs_dw = 0i64;
        let xs = if best_est.min(mm_l) >= cur_real {
            best_machine_swap_mg::<ALT>(g, &snap, &path, best_real, &re_exp, it, sweep_cap, &aspire, &mut xs_dw)
        } else { None };
        let xs_l = xs.map_or(INF, |(_, _, l)| l);
        if best_swap.is_none() & mm.is_none() & xs.is_none() {
            if let Some((m, p)) = fb_swap {
                best_swap = Some((m, p));
                best_est = fb_est;
            } else {
                break;
            }
        }
        {
            if let Some((m, _)) = best_swap { aspire[m] = aspire[m].min(best_est); }
            if let Some((_, m, _, l)) = mm { aspire[m] = aspire[m].min(l); }
            if let Some((_, u, l)) = xs {
                let m = g.op_machine[u];
                aspire[m] = aspire[m].min(l);
            }
        }
        let t_eff = tenure * 3 / 4 + rng.gen_range(0..=tenure / 2);
        let t_eff = t_eff + (no_improve >> 7).min(tenure * 2);
        let mut mg_revert: Option<(usize, usize, usize, u32)> = None;
        let mut swap_revert: Option<(usize, usize)> = None;
        let mut xs_revert: Option<(usize, usize, usize, u32, usize, usize, usize, u32)> = None;
        let mut xs_hg: Option<((u32, usize, u32), (u32, usize, u32))> = None;
        let mut hg_old: (u32, usize, u32) = (0, 0, 0);
        if xs_l < cur_real || (ALT && xs.is_some() && xs_l == cur_real && xs_dw < 0) {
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
            let dv_new = g.pre.dur_first(v, k);
            let du_new = g.pre.dur_first(u, mv);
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
            let ten_v = frequency_tenure(&mut freq, v, t_eff);
            let ten_u = frequency_tenure(&mut freq, u, t_eff);
            re_exp[v] = it + ten_v;
            re_exp[u] = it + ten_u;
            tabu_hi[v] = tabu_hi[v].max(it + ten_v);
            tabu_hi[u] = tabu_hi[u].max(it + ten_u);
            if ALT { w_cur = w_cur + dv_new as u64 + du_new as u64 - dv_old as u64 - du_old as u64; }
            xs_revert = Some((v, mv, pv, dv_old, u, k, pu, du_old));
        } else if mm_l < best_est || (ALT && mm.is_some() && mm_l == best_est && mm_dw < 0) {
            let (v, k, pos, _) = mm.unwrap();
            let m_old = g.op_machine[v];
            debug_assert_eq!(Some(g.mpos[v]), g.machine_seq[m_old].iter().position(|&x| x == v));
            let p_old = g.mpos[v];
            let old_dur = g.op_dur[v];
            let dt = g.pre.dur_first(v, k);
            g.machine_seq[m_old].remove(p_old);
            g.op_machine[v] = k;
            g.op_dur[v] = dt;
            g.machine_seq[k].insert(pos, v);
            g.repair_machine(m_old);
            g.repair_machine(k);
            if inc { hg_old = hg.reassign_at(v, k as u32, pos, dt); }
            let ten_v = frequency_tenure(&mut freq, v, t_eff);
            re_exp[v] = it + ten_v;
            tabu_hi[v] = tabu_hi[v].max(it + ten_v);
            if ALT { w_cur = w_cur + dt as u64 - old_dur as u64; }
            mg_revert = Some((v, m_old, p_old, old_dur));
        } else if let Some((m, p)) = best_swap {
            let a = g.machine_seq[m][p];
            let b = g.machine_seq[m][p + 1];
            let best_pair = (a.min(b), a.max(b));
            g.machine_seq[m].swap(p, p + 1);
            g.repair_adjacent(m, p);
            if inc { hg.swap_adjacent(best_pair.0 as u32, best_pair.1 as u32); }
            let ten_pair = {
                let ta = frequency_tenure(&mut freq, best_pair.0, t_eff);
                let tb = frequency_tenure(&mut freq, best_pair.1, t_eff);
                ta.max(tb)
            };
            swap_tabu.insert(best_pair, it + ten_pair);
            tabu_hi[best_pair.0] = tabu_hi[best_pair.0].max(it + ten_pair);
            tabu_hi[best_pair.1] = tabu_hi[best_pair.1].max(it + ten_pair);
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
                if let Some((v, mv, pv, dv_old, u, k, pu, du_old)) = xs_revert {
                    if ALT { w_cur = w_cur + dv_old as u64 + du_old as u64 - g.op_dur[v] as u64 - g.op_dur[u] as u64; }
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
                    if ALT { w_cur = w_cur + old_dur as u64 - g.op_dur[v] as u64; }
                    let k = g.op_machine[v];
                    debug_assert_eq!(Some(g.mpos[v]), g.machine_seq[k].iter().position(|&x| x == v));
                    let pn = g.mpos[v];
                    g.machine_seq[k].remove(pn);
                    g.op_machine[v] = m_old;
                    g.op_dur[v] = old_dur;
                    g.machine_seq[m_old].insert(p_old, v);
                    g.repair_machine(k);
                    g.repair_machine(m_old);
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
        if ALT { debug_assert_eq!(w_cur, work::<ALT>(g)); }
        if cur_real < best_real || (ALT && cur_real == best_real && w_cur < best_w) {
            best_real = cur_real;
            if ALT { best_w = w_cur; }
            best_om.copy_from_slice(&g.op_machine);
            for (dst, src) in best_ms.iter_mut().zip(g.machine_seq.iter()) {
                dst.clear();
                dst.extend_from_slice(src);
            }
            {
                for e in &mut aspire {
                    *e = age_aspiration(*e, best_real);
                }
            }
            no_improve = 0;
            kick_failed = false;
        } else {
            no_improve += 1;
            if no_improve >= max_no_improve {
                if kicks_left == 0 || kick_failed { break; }
                g.reset(&best_om, &best_ms);
                kick_medium(g, 3 + (max_kicks - kicks_left), rng, bias, &mut path, &mut moves);
                if ALT { w_cur = work::<ALT>(g); }
                if inc { inc = mirror_load(&mut hg, hm, g); }
                cur_real = match if inc { mirror_eval(g, &mut hg) } else { g.eval() } { Some(r) => r, None => break };
                re_exp.fill(0);
                swap_tabu.clear();
                for h in tabu_hi.iter_mut() { *h = 0; }
                aspire.fill(INF);
                no_improve = 0;
                kicks_left -= 1;
                kick_failed = true;
            }
        }
    }
    g.reset(&best_om, &best_ms);
    if ALT { debug_assert_eq!(work::<ALT>(g), best_w); }
    g.eval();
    Some(best_real)
}

#[inline(always)]
fn frequency_tenure(freq: &mut [u32], op: usize, tenure: usize) -> usize {
    debug_assert!(op < freq.len());
    let frequency = (freq.get_mut(op).unwrap());
    let value = tenure + ((*frequency >> 4) as usize).min(tenure);
    *frequency += 1;
    value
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

fn kick_medium(
    g: &mut Graph, strength: usize, rng: &mut SmallRng, bias: &LoadBias,
    path: &mut Vec<usize>, cands: &mut Vec<(usize, usize)>,
) {

    let cur = match g.eval() { Some(r) => r, None => return };
    critical_path(g, cur, path);
    if path.len() < 2 { kick(g, strength, rng); return; }
    cands.clear();
    for &u in path.iter() {
        let m = g.op_machine[u];
        let pos = g.mpos[u];
        if pos > 0 { cands.push((m, pos - 1)); }
        if pos + 1 < g.machine_seq[m].len() { cands.push((m, pos)); }
    }
    cands.sort_unstable();
    cands.dedup();
    if cands.is_empty() { kick(g, strength, rng); return; }
    {
        let mut weighted = Vec::with_capacity(cands.len() * 2);
        for &c in cands.iter() {
            weighted.push(c);
            if c.0 == bias.machine { weighted.push(c); }
        }
        cands.clear();
        cands.extend_from_slice(&weighted);
    }
    let mut applied = 0usize;
    let mut attempts = 0usize;
    while applied < strength && attempts < strength * 5 {
        attempts += 1;
        if rng.gen_bool(0.35) {
            let u = path[rng.gen_range(0..path.len())];
            let elig = g.pre.eligible(u);
            if elig.len() < 2 { continue; }
            let m_old = g.op_machine[u];
            let (k2, dt) = elig[rng.gen_range(0..elig.len())];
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
            } else { applied += 1; }
        } else {
            let (m, pos) = cands[rng.gen_range(0..cands.len())];
            if pos + 1 < g.machine_seq[m].len() {
                g.machine_seq[m].swap(pos, pos + 1);
                g.repair_machine(m);
                if g.eval().is_none() {
                    g.machine_seq[m].swap(pos, pos + 1);
                    g.repair_machine(m);
                } else { applied += 1; }
            }
        }
    }
    let _ = g.eval();
}

fn schedule_order(pre: &Pre, solution: &Solution) -> (Vec<usize>, Vec<Vec<usize>>) {
    let mut machines = vec![0; pre.n_ops];
    let mut sequences = vec![Vec::new(); pre.num_machines];
    let mut starts = vec![0; pre.n_ops];
    for (job, schedule) in solution.job_schedule.iter().enumerate() {
        for (op, &(machine, start)) in schedule.iter().enumerate() {
            let id = pre.op_id(job, op);
            machines[id] = machine;
            sequences[machine].push(id);
            starts[id] = start;
        }
    }
    for sequence in &mut sequences {
        sequence.sort_unstable_by_key(|&id| (starts[id], id));
    }
    (machines, sequences)
}

fn rebuild_hybrid_seed(pre: &Pre, incumbent: &Solution, fuel_floor: u64) -> Solution {
    let mut seed = incumbent.clone();
    let mut order: Vec<_> = (0..pre.num_jobs).collect();
    let mut calendars = vec![Vec::new(); pre.num_machines];
    for _ in 0..4 {
        let mut improved = false;
        order.sort_unstable_by_key(|&job| {
            let schedule = &seed.job_schedule[job];
            let end = schedule.last().map_or(0, |&(machine, start)| {
                start.saturating_add(pre.dur_first(pre.op_id(job, schedule.len() - 1), machine))
            });
            (std::cmp::Reverse(end), job)
        });
        'jobs: for &job in &order {
            if fuel_left() <= fuel_floor {
                return seed;
            }
            for calendar in &mut calendars {
                calendar.clear();
            }
            for (other, schedule) in seed.job_schedule.iter().enumerate() {
                if other == job {
                    continue;
                }
                for (op, &(machine, start)) in schedule.iter().enumerate() {
                    let end = start.saturating_add(pre.dur_first(pre.op_id(other, op), machine));
                    calendars[machine].push((start, end));
                }
            }
            for calendar in &mut calendars {
                calendar.sort_unstable();
            }
            let schedule = &seed.job_schedule[job];
            let mut rebuilt = Vec::with_capacity(schedule.len());
            let mut earlier = false;
            let mut ready = 0u32;
            for (op, &(old_machine, old_start)) in schedule.iter().enumerate() {
                if fuel_left() <= fuel_floor {
                    return seed;
                }
                let id = pre.op_id(job, op);
                let mut first = None;
                // Only its completion constrains the next operation in this job.
                for &(machine, duration) in pre.eligible(id) {
                    let mut start = ready;
                    for &(busy_start, busy_end) in &calendars[machine] {
                        if start.checked_add(duration).is_some_and(|end| end <= busy_start) {
                            break;
                        }
                        start = start.max(busy_end);
                    }
                    if let Some(end) = start.checked_add(duration) {
                        let choice = (end, duration, machine);
                        first = Some(first.map_or(choice, |old| choice.min(old)));
                    }
                }
                let Some((end, duration, machine)) = first else { continue 'jobs };
                let old_end = old_start.saturating_add(pre.dur_first(id, old_machine));
                if end > old_end {
                    continue 'jobs;
                }
                earlier |= end < old_end;
                ready = end;
                rebuilt.push((machine, end - duration));
            }
            if earlier {
                seed.job_schedule[job] = rebuilt;
                improved = true;
            }
        }
        if !improved {
            break;
        }
    }
    seed
}

pub(super) fn refine_hybrid_incumbent(
    challenge: &Challenge,
    save_solution: &dyn Fn(&Solution) -> Result<()>,
    incumbent: &Solution,
    mut best_mk: u32,
    der: &Der,
    fuel_budget: u64,
) -> Result<()> {
    // Leave space within each branch for the final graph evaluation and validation.
    const FINISH_FUEL: u64 = 100_000_000;
    let left = fuel_left();
    let available = fuel_budget.min(left.saturating_sub(FUEL_STOP));
    let branch_budget = available / 2;
    if branch_budget <= FINISH_FUEL
        || super::checked_makespan(challenge, incumbent).ok() != Some(best_mk)
    {
        return Ok(());
    }
    let total_floor = left - available;
    let first_floor = left - branch_budget;
    let pre = Pre::build(challenge, true);
    if pre.job_nops.contains(&0) {
        return Ok(());
    }
    let model = HModel::build(challenge);
    let bias = LoadBias::build(der);
    let (machines, sequences) = schedule_order(&pre, incumbent);
    let mut graph = Graph::new(&pre, machines.clone(), sequences.clone());

    let offer = |candidate: &Solution, best_mk: &mut u32| -> Result<()> {
        if let Ok(checked) = super::checked_makespan(challenge, candidate) {
            if checked < *best_mk {
                save_solution(candidate)?;
                *best_mk = checked;
            }
        }
        Ok(())
    };
    let search = |graph: &mut Graph<'_>, branch_floor: u64, best_mk: &mut u32| -> Result<()> {
        let search_floor = branch_floor + FINISH_FUEL;
        if fuel_left() > search_floor {
            let mut seed = challenge.seed;
            seed[0] ^= 0xA7;
            let mut rng = SmallRng::from_seed(seed);
            let tenure = 8 + pre.num_jobs / 4;
            let makespan = tabu_run::<false>(
                graph, 4000, tenure, true, 2, search_floor, &mut rng, &model,
                false, 0, &bias, 450000,
            );
            if makespan.is_some_and(|mk| mk < *best_mk) && fuel_left() > branch_floor {
                offer(&graph.to_solution(), best_mk)?;
            }
        }
        Ok(())
    };

    search(&mut graph, first_floor, &mut best_mk)?;
    let left = fuel_left();
    let second_floor = left.saturating_sub(branch_budget).max(total_floor);
    if left <= second_floor + FINISH_FUEL {
        return Ok(());
    }
    let rebuilt = rebuild_hybrid_seed(&pre, incumbent, second_floor + FINISH_FUEL);
    if fuel_left() > second_floor {
        offer(&rebuilt, &mut best_mk)?;
    }
    if fuel_left() > second_floor + FINISH_FUEL {
        let (rebuilt_machines, rebuilt_sequences) = schedule_order(&pre, &rebuilt);
        if rebuilt_machines != machines || rebuilt_sequences != sequences {
            graph.reset(&rebuilt_machines, &rebuilt_sequences);
            search(&mut graph, second_floor, &mut best_mk)?;
        }
    }
    Ok(())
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
    fn fill_one(&mut self, g: &Graph, o: usize, off: usize, a: &mut u32, lo: &mut u32) {
        let he = g.he(o);
        let qe = g.qe(o);
        {
            *self.he.get_mut(off + 1).unwrap() = he;
            *self.qe.get_mut(off).unwrap() = qe;
        }
        *lo = (*lo).min(*a + qe);
        *a = he;
    }

    #[inline(always)]
    fn fill(&mut self, g: &Graph, use_gap: bool) {
        let mut off = 0usize;
        for (k, seq) in g.machine_seq.iter().enumerate() {
            let seq = seq.as_slice();
            self.off[k] = off;
            self.he[off] = 0;
            let mut a = 0u32;
            let mut lo = u32::MAX;
            let mut p = 0usize;
            let end = seq.len() & !3usize;
            while p < end {
                {
                    self.fill_one(g, *seq.get(p).unwrap(), off, &mut a, &mut lo);
                    self.fill_one(g, *seq.get(p + 1).unwrap(), off + 1, &mut a, &mut lo);
                    self.fill_one(g, *seq.get(p + 2).unwrap(), off + 2, &mut a, &mut lo);
                    self.fill_one(g, *seq.get(p + 3).unwrap(), off + 3, &mut a, &mut lo);
                }
                p += 4;
                off += 4;
            }
            while p < seq.len() {
                self.fill_one(g, (*seq.get(p).unwrap()), off, &mut a, &mut lo);
                p += 1;
                off += 1;
            }
            self.gap[k] = lo.min(a) & 0u32.wrapping_sub(use_gap as u32);
            self.qe[off] = 0;
            off += 1;
        }
        self.off[g.machine_seq.len()] = off;
    }

    #[inline(always)]
    fn insertion(&self, k: usize) -> (&[u32], &[u32]) {
        {
            let a = *self.off.get(k).unwrap();
            let b = *self.off.get(k + 1).unwrap();
            (self.he.get(a..b).unwrap(), self.qe.get(a..b).unwrap())
        }
    }
}

#[inline(always)]
fn ins_window(pe: &[u32], qc: &[u32], n: usize, r: u32, q: u32) -> (usize, usize) {
    if n >= 256 {
        let l = (pe.get(1..n + 1).unwrap()).partition_point(|&h| h <= r);
        let rr = (qc.get(..n).unwrap()).partition_point(|&x| x > q);
        return (l, rr);
    }
    let mut l = 0usize;
    let mut rr = 0usize;
    let mut size = n + 1;
    macro_rules! st {
        () => {
            let half = size / 2;
            let i = l + half;
            l = choose_usize((*pe.get(i).unwrap()) <= r, i, l);
            let j = rr + half.saturating_sub(1);
            rr = choose_usize((*qc.get(j).unwrap()) > q, rr + half, rr);
            size -= half;
        };
    }
    match n {
        0..=15 => {},
        16..=31 => { st!(); },
        32..=63 => { st!(); st!(); },
        _ => { st!(); st!(); st!(); st!(); },
    }
    st!(); st!(); st!(); st!();
    debug_assert_eq!(size, 1);
    (l, rr)
}

#[inline(always)]
fn best_machine_move_mg<const ALT: bool>(
    g: &Graph, snap: &Snap, path: &[usize], best_real: u32,
    re_exp: &[usize], it: usize, sweep_cap: usize, aspire: &[u32], best_dw: &mut i64,
) -> Option<(usize, usize, usize, u32)> {
    let (mut bv, mut bk, mut bp, mut bl) = (0usize, 0usize, 0usize, u32::MAX);
    let mut best_key = move_key(u32::MAX, u32::MAX, usize::MAX);
    let mut seen = 0usize;
    let mut bdw = 0i64;
    for &v in path {
        let j = g.ojob(v);
        let oi = g.oidx(v);
        let elig = g.pre.eligible(v);
        if elig.len() < 2 { continue; }
        seen += 1;
        if seen > sweep_cap { break; }
        let m_cur = (*g.op_machine.get(v).unwrap());
        let rpj = g.he(v.saturating_sub(1)) & 0u32.wrapping_sub((oi > 0) as u32);
        let qsj = g.qe((v + 1).min(g.pre.n_ops - 1)) & 0u32.wrapping_sub((oi + 1 < g.jnops(j)) as u32);
        let is_tabu = (*re_exp.get(v).unwrap() > it);
        for &(k, pk) in elig {
            let gap = (*snap.gap.get(k).unwrap());
            let admission = best_real.max((*aspire.get(k).unwrap()));
            let limit = bl.saturating_add(1).min(choose_u32(is_tabu, admission, u32::MAX));
            if (k == m_cur) | ((rpj + pk + qsj).max(pk + gap) >= limit) { continue; }
            let (pe_s, qc_s) = snap.insertion(k);
            let n = pe_s.len() - 1;
            let (left, right) = ins_window(pe_s, qc_s, n, rpj, qsj);
            if left > right { continue; }

            let dw = if ALT { pk as i64 - g.op_dur[v] as i64 } else { 0 };
            let mut pos = left;
            loop {
                let hv = (*pe_s.get(pos).unwrap()).max(rpj);
                let tv = (*qc_s.get(pos).unwrap()).max(qsj);
                let l = hv + pk + tv;
                let key = move_key(l, gap, n);
                let better = if ALT {
                    (l < bl) | ((l == bl) & ((dw < bdw) | ((dw == bdw) & (key < best_key))))
                } else { key < best_key };
                let take = (!is_tabu | (l < admission)) & better;
                if ALT { bdw = choose_u64(take, dw as u64, bdw as u64) as i64; }
                bv = choose_usize(take, v, bv);
                bk = choose_usize(take, k, bk);
                bp = choose_usize(take, pos, bp);
                bl = choose_u32(take, l, bl);
                best_key = choose_u128(take, key, best_key);
                let p2 = pos + 1;
                let q2 = p2.min(n);
                let hv2 = (*pe_s.get(q2).unwrap()).max(rpj);
                let tv2 = (*qc_s.get(q2).unwrap()).max(qsj);
                let l2 = hv2 + pk + tv2;
                let key2 = move_key(l2, gap, n);
                let better2 = if ALT {
                    (l2 < bl) | ((l2 == bl) & ((dw < bdw) | ((dw == bdw) & (key2 < best_key))))
                } else { key2 < best_key };
                let take2 = (p2 <= right) & (!is_tabu | (l2 < admission)) & better2;
                if ALT { bdw = choose_u64(take2, dw as u64, bdw as u64) as i64; }
                bv = choose_usize(take2, v, bv);
                bk = choose_usize(take2, k, bk);
                bp = choose_usize(take2, p2, bp);
                bl = choose_u32(take2, l2, bl);
                best_key = choose_u128(take2, key2, best_key);
                pos += 2;
                if pos > right { break; }
            }
        }
    }
    if ALT { *best_dw = bdw; }
    if bl == u32::MAX { None } else { Some((bv, bk, bp, bl)) }
}

#[inline(always)]
fn best_machine_swap_mg<const ALT: bool>(
    g: &Graph, snap: &Snap, path: &[usize], best_real: u32,
    re_exp: &[usize], it: usize, sweep_cap: usize, aspire: &[u32], best_dw: &mut i64,
) -> Option<(usize, usize, u32)> {
    let (mut bv, mut bu, mut bl) = (0usize, 0usize, u32::MAX);
    let mut best_slack = 0u32;
    let mut bdw = 0i64;
    let mut seen = 0usize;
    for &v in path {
        let jv = g.ojob(v);
        let oiv = g.oidx(v);
        let elig_v = g.pre.eligible(v);
        if elig_v.len() < 2 { continue; }
        seen += 1;
        if seen > sweep_cap { break; }
        let mv = (*g.op_machine.get(v).unwrap());
        let pv = (*g.mpos.get(v).unwrap());
        let rpv = g.he(v.saturating_sub(1)) & 0u32.wrapping_sub((oiv > 0) as u32);
        let qsv = g.qe((v + 1).min(g.pre.n_ops - 1)) & 0u32.wrapping_sub((oiv + 1 < g.jnops(jv)) as u32);
        let v_tabu = (*re_exp.get(v).unwrap() > it);
        let durations = g.pre.durations_on(mv);
        let (he_mv, qe_mv) = snap.insertion(mv);
        let hu_base = (*he_mv.get(pv).unwrap());
        let tu_base = (*qe_mv.get(pv + 1).unwrap());
        for &(k, pvk) in elig_v {
            let seq = (g.machine_seq.get(k).unwrap()).as_slice();
            let len = seq.len();
            let admission = best_real.max((*aspire.get(k).unwrap()));
            let initial_limit = bl.min(choose_u32(v_tabu, admission, u32::MAX));
            let prune = bl.saturating_add(1).min(choose_u32(v_tabu, admission, u32::MAX));
            if (k == mv) | (rpv + pvk + qsv >= prune) | (len == 0) { continue; }
            let (pe_s, nq_s) = snap.insertion(k);
            let (left, right) = ins_window(pe_s, nq_s, len, rpv, qsv);
            let hi = right.min(len - 1);
            if left > hi { continue; }
            let mut pos = left;
            let mut limit = initial_limit;
            let mut best_key = rank_key(limit, choose_u32(limit == bl, best_slack, u32::MAX));
            let mut changed = false;
            macro_rules! consider {
                ($pos:expr) => {{
                    let pos = $pos;
                    let u = (*seq.get(pos).unwrap());
                    let hv = (*pe_s.get(pos).unwrap()).max(rpv);
                    let tv = (*nq_s.get(pos + 1).unwrap()).max(qsv);
                    let l_v = hv + pvk + tv;
                    let pumv = (*durations.get(u).unwrap());
                    let oiu = (*g.pre.op_idx.get(u).unwrap());
                    let rpu = g.he(u.saturating_sub(1)) & 0u32.wrapping_sub((oiu > 0) as u32);
                    let qsu = g.qe((u + 1).min(g.pre.n_ops - 1)) & 0u32.wrapping_sub(((*g.js.get(u).unwrap()) != u32::MAX) as u32);
                    let l_u = hu_base.max(rpu).wrapping_add(pumv).wrapping_add(tu_base.max(qsu));
                    let l = l_v.max(l_u);
                    let u_tabu = (*re_exp.get(u).unwrap() > it);
                    let slack = g.hd(u) + g.qe(u);
                    let key = rank_key(l, slack);
                    let dw = if ALT {
                        pvk as i64 + pumv as i64 - g.op_dur[v] as i64 - g.op_dur[u] as i64
                    } else { 0 };
                    let better = if ALT {
                        (l < limit) | ((l == limit) & ((dw < bdw) | ((dw == bdw) & (key < best_key))))
                    } else { key < best_key };
                    let take = (pumv != u32::MAX) & (!(v_tabu | u_tabu) | (l < admission)) & better;
                    if ALT { bdw = choose_u64(take, dw as u64, bdw as u64) as i64; }
                    best_slack = choose_u32(take, slack, best_slack);
                    changed |= take;
                    bu = choose_usize(take, u, bu);
                    limit = choose_u32(take, l, limit);
                    choose_u64(take, key, best_key)
                }};
            }
            while pos < hi {
                best_key = consider!(pos);
                best_key = consider!(pos + 1);
                pos += 2;
            }
            if pos <= hi { consider!(pos); }
            bv = choose_usize(changed, v, bv);
            bl = choose_u32(changed, limit, bl);
        }
    }
    if ALT { *best_dw = bdw; }
    if bl == u32::MAX { None } else { Some((bv, bu, bl)) }
}

fn critical_blocks(g: &Graph, makespan: u32, mut visit: impl FnMut(usize, usize, usize)) {
    for (m, seq) in g.machine_seq.iter().enumerate() {
        let mut start = usize::MAX;
        let mut prev_end = 0;
        for (pos, &o) in seq.iter().enumerate() {
            let h = g.hd(o);
            let critical = h + g.qe(o) == makespan;
            if !(critical && start != usize::MAX && h == prev_end) {
                if start != usize::MAX && pos - start >= 2 { visit(m, start, pos - 1); }
                start = if critical { pos } else { usize::MAX };
            }
            prev_end = if critical { g.he(o) } else { 0 };
        }
        if start != usize::MAX && seq.len() - start >= 2 { visit(m, start, seq.len() - 1); }
    }
}

fn block_moves(g: &Graph, makespan: u32, moves: &mut Vec<(usize, usize)>) {
    moves.clear();
    critical_blocks(g, makespan, |m, start, end| {
        if end - start <= 6 {
            for p in start..end { moves.push((m, p)); }
        } else {
            for p in start..start + 3 { moves.push((m, p)); }
            for p in end - 3..end { moves.push((m, p)); }
        }
    });
}
