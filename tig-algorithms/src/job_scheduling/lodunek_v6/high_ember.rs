mod hfs_construct {
    #![allow(dead_code)]
    use anyhow::Result;
    use tig_challenges::job_scheduling::*;

    pub fn construct(
        _challenge: &Challenge,
        _save_solution: &dyn Fn(&Solution) -> Result<()>,
        _iters: usize,
    ) -> Result<()> {
        Ok(())
    }
}
use anyhow::Result;
use rand::{rngs::SmallRng, Rng, SeedableRng};
use tig_challenges::job_scheduling::*;

use crate::{seeded_hasher, HashMap};

#[path = "high_fjsp_engine.rs"]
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
                        if m < challenge.num_machines {
                            row[m] = t;
                        }
                    }
                    let mut cands: Vec<(usize, u32)> = Vec::with_capacity(op.len());
                    for (m, &t) in row.iter().enumerate() {
                        if t != u32::MAX {
                            cands.push((m, t));
                        }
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
        let max_flex = job_ops
            .iter()
            .flat_map(|j| j.iter())
            .map(|o| o.len())
            .max()
            .unwrap_or(1);
        let dur_pos = job_ops
            .iter()
            .flat_map(|j| j.iter())
            .flat_map(|o| o.iter())
            .all(|&(_, t)| t >= 1);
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
                for &(m, t) in cands {
                    dur_tab[oid * nm + m] = t;
                }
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
            num_jobs,
            num_machines: nm,
            job_ops,
            job_nops,
            elig_off,
            elig_flat,
            common_route,
            n_ops: off,
            job_off,
            op_job,
            op_idx,
            n_products: challenge.jobs_per_product.len(),
            max_flex,
            op_w,
            dur_pos,
            dur_tab,
        }
    }
    #[inline]
    fn op_id(&self, job: usize, oi: usize) -> usize {
        self.job_off[job] + oi
    }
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
            op_dur[oid] = pre.job_ops[j][o]
                .iter()
                .find(|&&(mm, _)| mm == m)
                .map(|&(_, t)| t)
                .unwrap_or(0);
        }
        let dur_pos = pre.dur_pos && op_dur.iter().all(|&d| d >= 1);
        let mut g = Graph {
            pre,
            op_machine,
            op_dur,
            machine_seq,
            heads: vec![0; n],
            hend: vec![0; n],
            qend: vec![0; n],
            topo: vec![0; n],
            mp: vec![usize::MAX; n],
            ms: vec![usize::MAX; n],
            mpos: vec![0; n],
            indeg0: vec![0; n],
            dur_pos,
            js: (0..n)
                .map(|oid| {
                    let j = pre.op_job[oid];
                    if pre.op_idx[oid] + 1 < pre.job_nops[j] {
                        (oid + 1) as u32
                    } else {
                        u32::MAX
                    }
                })
                .collect(),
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
            let d = self.pre.job_ops[j][o]
                .iter()
                .find(|&&(mm, _)| mm == m)
                .map(|&(_, t)| t)
                .unwrap_or(0);
            if d == 0 {
                dur_pos = false;
            }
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
            if self.pre.op_idx[oid] > 0 {
                d += 1;
            }
            if self.mp[oid] != usize::MAX {
                d += 1;
            }
            self.indeg0[oid] = d;
        }
    }

    #[inline(always)]
    fn replace_slot(&mut self, machine: usize, pos: usize, incoming: usize, duration: u32) {
        self.machine_seq[machine][pos] = incoming;
        self.op_machine[incoming] = machine;
        self.op_dur[incoming] = duration;
        let end = (pos + 2).min(self.machine_seq[machine].len());
        self.repair_span(machine, pos.saturating_sub(1), end);
    }

    #[inline(always)]
    fn repair_span(&mut self, m: usize, from: usize, to: usize) {
        let len = self.machine_seq[m].len();
        for i in from..to {
            unsafe {
                let seq = self.machine_seq.get_unchecked(m);
                let o = *seq.get_unchecked(i);
                let pr = if i > 0 {
                    *seq.get_unchecked(i - 1)
                } else {
                    usize::MAX
                };
                let sc = if i + 1 < len {
                    *seq.get_unchecked(i + 1)
                } else {
                    usize::MAX
                };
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

    fn transfer(&mut self, op: usize, machine: usize, slot: usize, duration: u32) {
        let source = self.op_machine[op];
        let old = self.mpos[op];
        debug_assert_ne!(source, machine);
        self.machine_seq[source].remove(old);
        self.machine_seq[machine].insert(slot, op);
        self.op_machine[op] = machine;
        self.op_dur[op] = duration;
        self.repair_span(source, old.saturating_sub(1), self.machine_seq[source].len());
        self.repair_span(machine, slot.saturating_sub(1), self.machine_seq[machine].len());
    }

    fn repair_machine(&mut self, m: usize) {
        let len = self.machine_seq[m].len();
        self.repair_span(m, 0, len);
    }

    #[inline(always)]
    fn hd(&self, o: usize) -> u32 {
        unsafe { *self.heads.get_unchecked(o) }
    }
    #[inline(always)]
    fn he(&self, o: usize) -> u32 {
        unsafe { *self.hend.get_unchecked(o) }
    }
    #[inline(always)]
    fn qe(&self, o: usize) -> u32 {
        unsafe { *self.qend.get_unchecked(o) }
    }
    #[inline(always)]
    fn du(&self, o: usize) -> u32 {
        unsafe { *self.op_dur.get_unchecked(o) }
    }
    #[inline(always)]
    fn oidx(&self, o: usize) -> usize {
        unsafe { *self.pre.op_idx.get_unchecked(o) }
    }
    #[inline(always)]
    fn ojob(&self, o: usize) -> usize {
        unsafe { *self.pre.op_job.get_unchecked(o) }
    }
    #[inline(always)]
    fn jnops(&self, j: usize) -> usize {
        unsafe { *self.pre.job_nops.get_unchecked(j) }
    }

    fn eval(&mut self) -> Option<u32> {
        let n = self.pre.n_ops;
        const NONE: u32 = u32::MAX;
        {
            let nd = &mut self.nd;
            for o in 0..n {
                let ms = self.ms[o];
                nd[o] = [
                    0,
                    self.op_dur[o],
                    self.js[o],
                    if ms == usize::MAX { NONE } else { ms as u32 },
                    self.indeg0[o] as u32,
                    0,
                    0,
                    0,
                ];
            }
        }
        let mut tl = 0usize;
        for &oid in self.pre.job_off.iter() {
            if self.nd[oid][4] == 0 {
                self.topo[tl] = oid;
                tl += 1;
            }
        }
        let mut qi = 0;
        let mut makespan = 0u32;
        while qi < tl {
            let u = self.topo[qi];
            qi += 1;
            let ru = self.nd[u];
            let end_u = ru[0] + ru[1];
            self.nd[u][6] = end_u;
            if end_u > makespan {
                makespan = end_u;
            }
            let js = ru[2];
            if js != NONE {
                let js = js as usize;
                let r = &mut self.nd[js];
                if end_u > r[0] {
                    r[0] = end_u;
                }
                r[4] -= 1;
                if r[4] == 0 {
                    self.topo[tl] = js;
                    tl += 1;
                }
            }
            let mu = ru[3];
            if mu != NONE {
                let mu = mu as usize;
                let r = &mut self.nd[mu];
                if end_u > r[0] {
                    r[0] = end_u;
                }
                r[4] -= 1;
                if r[4] == 0 {
                    self.topo[tl] = mu;
                    tl += 1;
                }
            }
        }
        if tl != n {
            return None;
        }
        for idx in (0..tl).rev() {
            let u = self.topo[idx];
            let ru = self.nd[u];
            let mut t = 0u32;
            if ru[2] != NONE {
                t = t.max(self.nd[ru[2] as usize][5]);
            }
            if ru[3] != NONE {
                t = t.max(self.nd[ru[3] as usize][5]);
            }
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
        let mut job_schedule: Vec<Vec<(usize, u32)>> = self
            .pre
            .job_nops
            .iter()
            .map(|&k| Vec::with_capacity(k))
            .collect();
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
    let jp_comp = |o: usize| -> u32 {
        if g.oidx(o) > 0 {
            comp(o - 1)
        } else {
            0
        }
    };
    let jp2_comp = |o: usize| -> u32 {
        if g.oidx(o) > 1 {
            comp(o - 2)
        } else {
            0
        }
    };
    let js_tail = |o: usize| -> u32 {
        let j = g.ojob(o);
        if g.oidx(o) + 1 < g.jnops(j) {
            tailc(o + 1)
        } else {
            0
        }
    };
    let js2_tail = |o: usize| -> u32 {
        let j = g.ojob(o);
        if g.oidx(o) + 2 < g.jnops(j) {
            tailc(o + 2)
        } else {
            0
        }
    };
    let pm_comp = if p > 0 { comp(seq[p - 1]) } else { 0 };
    let pm2_comp = if p >= 2 { comp(seq[p - 2]) } else { 0 };
    let sm_tail = if p + 2 < seq.len() {
        tailc(seq[p + 2])
    } else {
        0
    };
    let sm2_tail = if p + 3 < seq.len() {
        tailc(seq[p + 3])
    } else {
        0
    };
    let h_b = jp_comp(b).max(jp2_comp(b)).max(pm_comp).max(pm2_comp);
    let h_a = jp_comp(a).max(jp2_comp(a)).max(h_b + g.du(b));
    let t_a = js_tail(a).max(js2_tail(a)).max(sm_tail).max(sm2_tail);
    let t_b = js_tail(b).max(js2_tail(b)).max(g.du(a) + t_a);
    (h_a + g.du(a) + t_a).max(h_b + g.du(b) + t_b)
}

fn insert_pos(g: &Graph, mt: usize, o: usize) -> usize {
    let ho = g.heads[o];
    let seq = &g.machine_seq[mt];
    for (i, &x) in seq.iter().enumerate() {
        if g.heads[x] > ho {
            return i;
        }
    }
    seq.len()
}

#[inline(always)]
fn job_pred_end(g: &Graph, o: usize) -> u32 {
    g.he(o.saturating_sub(1)) & 0u32.wrapping_sub((g.oidx(o) > 0) as u32)
}

#[inline(always)]
fn job_succ_tail(g: &Graph, o: usize) -> u32 {
    g.qe((o + 1).min(g.pre.n_ops - 1))
        & 0u32.wrapping_sub((g.oidx(o) + 1 < g.jnops(g.ojob(o))) as u32)
}

#[inline(always)]
fn is_tabu_op(tabu_hi: &[usize], re_exp: &[usize], o: usize, it: usize) -> bool {
    unsafe { (*tabu_hi.get_unchecked(o) > it) & (*re_exp.get_unchecked(o) > it) }
}

fn critical_path(g: &Graph, makespan: u32, path: &mut Vec<usize>) {
    let n = g.pre.n_ops;
    let crit = |o: usize| g.hd(o) + g.qe(o) == makespan;
    let mut start = usize::MAX;
    if g.dur_pos {
        for &o in g.pre.job_off.iter() {
            if crit(o) && g.hd(o) == 0 {
                start = o;
                break;
            }
        }
    } else {
        for o in 0..n {
            if crit(o) && g.heads[o] == 0 {
                start = o;
                break;
            }
        }
    }
    if start == usize::MAX {
        let mut best = u32::MAX;
        for o in 0..n {
            if crit(o) && g.heads[o] < best {
                best = g.heads[o];
                start = o;
            }
        }
    }
    path.clear();
    let mut cur = start;
    loop {
        path.push(cur);
        let end = g.he(cur);
        let mut next = usize::MAX;
        let msc = unsafe { *g.ms.get_unchecked(cur) };
        if msc != usize::MAX {
            let v = msc;
            if crit(v) && g.hd(v) == end {
                next = v;
            }
        }
        if next == usize::MAX {
            if g.oidx(cur) + 1 < g.jnops(g.ojob(cur)) {
                let v = cur + 1;
                if crit(v) && g.hd(v) == end {
                    next = v;
                }
            }
        }
        if next == usize::MAX {
            break;
        }
        cur = next;
    }
}

#[inline]
fn n5_flush(m: usize, start: usize, run: usize, moves: &mut Vec<(usize, usize)>) {
    if run < 2 {
        return;
    }
    let npairs = run - 1;
    if npairs <= 6 {
        for i in 0..npairs {
            moves.push((m, start + i));
        }
    } else {
        let run_end = start + run - 1;
        for i in 0..3 {
            moves.push((m, start + i));
        }
        for i in 0..3 {
            moves.push((m, run_end - 3 + i));
        }
    }
}

fn n5_moves(g: &Graph, path: &[usize], moves: &mut Vec<(usize, usize)>, blk: &mut Vec<(u32, u32)>) {
    blk.clear();
    moves.clear();
    let mut s0 = 0usize;
    for i in 1..path.len() {
        let o = unsafe { *path.get_unchecked(i) };
        let prev = unsafe { *path.get_unchecked(i - 1) };
        if !(unsafe { *g.op_machine.get_unchecked(o) == *g.op_machine.get_unchecked(prev) }
            && unsafe { *g.mpos.get_unchecked(o) == *g.mpos.get_unchecked(prev) + 1 })
        {
            blk.push((s0 as u32, i as u32));
            s0 = i;
        }
    }
    if !path.is_empty() {
        blk.push((s0 as u32, path.len() as u32));
    }

    let nb = blk.len();
    for bi in 0..nb {
        let bs = blk[bi].0 as usize;
        let be = blk[bi].1 as usize;
        if be - bs < 2 {
            continue;
        }
        let m = g.op_machine[path[bs]];
        if bi != 0 {
            moves.push((m, g.mpos[path[bs]]));
        }
        if bi != nb - 1 {
            let p = g.mpos[path[be - 2]];
            if !(bi != 0 && p == g.mpos[path[bs]]) {
                moves.push((m, p));
            }
        }
    }
}

#[inline]
fn sweep_cap(pre: &Pre) -> usize {
    debug_assert!(pre.max_flex > 1);
    if pre.n_products >= 27 {
        60
    } else {
        80
    }
}

#[inline]
fn patience(pre: &Pre) -> usize {
    debug_assert!(pre.max_flex > 1);
    if !pre.common_route {
        300_000
    } else {
        3_000
    }
}

type HGraph = hybrid_engine::graph::Graph;
type HModel = hybrid_engine::model::Model;

fn mirror_load(hg: &mut HGraph, hm: &HModel, g: &Graph) -> bool {
    let mut sched: Vec<Vec<(usize, u32)>> = g
        .pre
        .job_nops
        .iter()
        .map(|&k| vec![(0usize, 0u32); k])
        .collect();
    for m in 0..g.machine_seq.len() {
        for (i, &o) in g.machine_seq[m].iter().enumerate() {
            let j = g.pre.op_job[o];
            let k = g.pre.op_idx[o];
            sched[j][k] = (m, i as u32);
        }
    }
    hg.load_schedule(hm, &sched)
}

fn tabu_run(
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
    bottleneck_m: usize,
) -> Option<u32> {
    let mut cur_real = g.eval()?;
    let mut hg = HGraph::new(hm);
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
    let mut no_improve = 0usize;
    let mut kick_failed = false;
    let mut best_est_machine: Vec<u32> = vec![INF; g.pre.num_machines];
    let max_no_improve = if max_kicks > 0 {
        patience(g.pre)
    } else {
        8 * tenure + 400
    };
    let sweep_cap = sweep_cap(g.pre);
    let mut kicks_left = max_kicks;
    let n_ops = g.pre.n_ops;
    let mut blocks = FastCriticalBlocks::new(g.pre.n_ops);
    let mut path: Vec<usize> = Vec::with_capacity(n_ops);
    let mut moves: Vec<(usize, usize)> = Vec::with_capacity(n_ops);
    let mut blk: Vec<(u32, u32)> = Vec::with_capacity(n_ops);

    for it in 0..max_iter {
        if use_gap && it > 0 && best_real > abandon_above {
            let over = best_real - abandon_above;
            let need = if over > abandon_above / 50 {
                1_500
            } else if over > abandon_above / 100 {
                3_000
            } else {
                5_000
            };
            if no_improve >= need {
                break;
            }
        }
        if fuel_left() <= fuel_floor {
            break;
        }

        critical_path(g, cur_real, &mut path);
        if path.len() < 2 {
            break;
        }
        if full {
            blocks.collect(g, cur_real, it, &mut moves)
        } else {
            n5_moves(g, &path, &mut moves, &mut blk)
        };
        if moves.is_empty() && !full {
            break;
        }
        let mut best_swap: Option<(usize, usize)> = None;
        let mut best_est = INF;
        let mut best_tie = 0u32;
        let mut best_pair = (0usize, 0usize);
        let mut fb_swap: Option<(usize, usize)> = None;
        let mut fb_est = INF;
        let mut fb_pair = (0usize, 0usize);
        for &(m, p) in &moves {
            let a = g.machine_seq[m][p];
            let b = g.machine_seq[m][p + 1];
            let pair = if a < b { (a, b) } else { (b, a) };
            let est = swap_estimate(g, m, p);
            let is_tabu = if tabu_hi[a] <= it || tabu_hi[b] <= it {
                false
            } else {
                swap_tabu.get(&pair).map_or(false, |&exp| exp > it)
            };
            debug_assert_eq!(is_tabu, swap_tabu.get(&pair).map_or(false, |&exp| exp > it));
            let tie = g.qe(a).max(g.qe(b));
            if (!is_tabu || est < best_real || est < best_est_machine[m])
                && (est < best_est || (est == best_est && tie > best_tie))
            {
                best_est = est;
                best_tie = tie;
                best_swap = Some((m, p));
                best_pair = pair;
            }
            if est < fb_est {
                fb_est = est;
                fb_swap = Some((m, p));
                fb_pair = pair;
            }
        }
        let mm = fast_machine_move::<true>(g, &path, best_real, &re_exp, it, &tabu_hi, sweep_cap);
        let mm_l = mm.map_or(INF, |(_, _, _, l)| l);
        let xs = if best_est >= cur_real && mm_l >= cur_real {
            fast_machine_swap::<true>(g, &path, best_real, &re_exp, it, &tabu_hi, sweep_cap)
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
        if let Some((m, _)) = best_swap {
            if best_est < best_est_machine[m] {
                best_est_machine[m] = best_est;
            }
        }
        if let Some((_, k, _, l)) = mm {
            if l < best_est_machine[k] {
                best_est_machine[k] = l;
            }
        }
        if let Some((_, u, l)) = xs {
            let k = g.op_machine[u];
            if l < best_est_machine[k] {
                best_est_machine[k] = l;
            }
        }
        let t_eff = tenure * 3 / 4 + rng.gen_range(0..=tenure / 2);
        let mut mg_revert: Option<(usize, usize, usize, u32)> = None;
        let mut swap_revert: Option<(usize, usize)> = None;
        let mut xs_revert: Option<(usize, usize, usize, u32, usize, usize, usize, u32)> = None;
        let mut xs_hg: Option<((u32, usize, u32), (u32, usize, u32))> = None;
        let mut hg_old: (u32, usize, u32) = (0, 0, 0);
        if xs_l < cur_real || (xs.is_some() && xs_l < mm_l && xs_l < best_est) {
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
            g.replace_slot(mv, pv, u, du_new);
            g.replace_slot(k, pu, v, dv_new);
            if inc {
                let t1 = hg.reassign_at(v, k as u32, pu, dv_new);
                let t2 = hg.reassign_at(u, mv as u32, pv, du_new);
                xs_hg = Some((t1, t2));
            }
            re_exp[v] = it + t_eff;
            re_exp[u] = it + t_eff;
            if it + t_eff > tabu_hi[v] {
                tabu_hi[v] = it + t_eff;
            }
            if it + t_eff > tabu_hi[u] {
                tabu_hi[u] = it + t_eff;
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
            g.transfer(v, k, pos, dt);
            if inc {
                hg_old = hg.reassign_at(v, k as u32, pos, dt);
            }
            re_exp[v] = it + t_eff;
            if it + t_eff > tabu_hi[v] {
                tabu_hi[v] = it + t_eff;
            }
            mg_revert = Some((v, m_old, p_old, old_dur));
        } else if let Some((m, p)) = best_swap {
            g.machine_seq[m].swap(p, p + 1);
            g.repair_adjacent(m, p);
            if inc {
                hg.swap_adjacent(best_pair.0 as u32, best_pair.1 as u32);
            }
            swap_tabu.insert(best_pair, it + t_eff);
            if it + t_eff > tabu_hi[best_pair.0] {
                tabu_hi[best_pair.0] = it + t_eff;
            }
            if it + t_eff > tabu_hi[best_pair.1] {
                tabu_hi[best_pair.1] = it + t_eff;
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
                if let Some((v, mv, pv, dv_old, u, k, pu, du_old)) = xs_revert {
                    debug_assert_eq!(g.machine_seq[mv][pv], u);
                    debug_assert_eq!(g.machine_seq[k][pu], v);
                    g.replace_slot(mv, pv, v, dv_old);
                    g.replace_slot(k, pu, u, du_old);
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
                    g.transfer(v, m_old, p_old, old_dur);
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
            for e in best_est_machine.iter_mut() {
                if *e != INF {
                    if *e < best_real {
                        *e += (best_real - *e) / 2;
                    } else {
                        *e -= (*e - best_real) / 2;
                    }
                }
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
                kick_critical(g, 3 + (max_kicks - kicks_left), rng, bottleneck_m);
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
                for e in best_est_machine.iter_mut() {
                    *e = INF;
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

fn kick(g: &mut Graph, k: usize, rng: &mut SmallRng) {
    if g.eval().is_none() {
        return;
    }
    let nm = g.pre.num_machines;
    let mut applied = 0usize;
    let mut attempts = 0usize;
    while applied < k && attempts < k * 5 {
        attempts += 1;
        if rng.gen_bool(0.7) {
            let m = rng.gen_range(0..nm);
            let len = g.machine_seq[m].len();
            if len < 2 {
                continue;
            }
            let p = rng.gen_range(0..len - 1);
            g.machine_seq[m].swap(p, p + 1);
            g.repair_machine(m);
            if g.eval().is_none() {
                g.machine_seq[m].swap(p, p + 1);
                g.repair_machine(m);
            } else {
                applied += 1;
            }
        } else {
            let o = rng.gen_range(0..g.pre.n_ops);
            let j = g.pre.op_job[o];
            let oi = g.pre.op_idx[o];
            let flex = g.pre.job_ops[j][oi].len();
            if flex < 2 {
                continue;
            }
            let m_old = g.op_machine[o];
            let (k2, dt) = g.pre.job_ops[j][oi][rng.gen_range(0..flex)];
            if k2 == m_old {
                continue;
            }
            debug_assert_eq!(
                Some(g.mpos[o]),
                g.machine_seq[m_old].iter().position(|&x| x == o)
            );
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
                debug_assert_eq!(
                    Some(g.mpos[o]),
                    g.machine_seq[k2].iter().position(|&x| x == o)
                );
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

fn kick_critical(g: &mut Graph, strength: usize, rng: &mut SmallRng, bottleneck_m: usize) {
    let cur = match g.eval() {
        Some(r) => r,
        None => return,
    };
    let mut path: Vec<usize> = Vec::new();
    critical_path(g, cur, &mut path);
    if path.len() < 2 {
        kick(g, strength, rng);
        return;
    }
    let mut cands: Vec<(usize, usize)> = Vec::with_capacity(path.len() * 2);
    for &u in &path {
        let m = g.op_machine[u];
        debug_assert_eq!(
            Some(g.mpos[u]),
            g.machine_seq[m].iter().position(|&x| x == u)
        );
        {
            let pos = g.mpos[u];
            if pos > 0 {
                cands.push((m, pos - 1));
            }
            if pos + 1 < g.machine_seq[m].len() {
                cands.push((m, pos));
            }
        }
    }
    cands.sort_unstable();
    cands.dedup();
    if cands.is_empty() {
        kick(g, strength, rng);
        return;
    }
    let mut weighted: Vec<(usize, usize)> = Vec::with_capacity(cands.len() * 2);
    for &c in &cands {
        weighted.push(c);
        if c.0 == bottleneck_m {
            weighted.push(c);
        }
    }
    let mut applied = 0usize;
    let mut attempts = 0usize;
    while applied < strength && attempts < strength * 5 {
        attempts += 1;
        let (m, pos) = weighted[rng.gen_range(0..weighted.len())];
        if pos + 1 < g.machine_seq[m].len() {
            g.machine_seq[m].swap(pos, pos + 1);
            g.repair_machine(m);
            if g.eval().is_none() {
                g.machine_seq[m].swap(pos, pos + 1);
                g.repair_machine(m);
            } else {
                applied += 1;
            }
        }
    }
    let _ = g.eval();
}

fn most_loaded_machine(pre: &Pre) -> usize {
    let mut loads = vec![0.0; pre.num_machines];
    for op in 0..pre.n_ops {
        let options = pre.eligible(op);
        let affordable = options.iter().map(|choice| choice.1).min().unwrap();
        let share = f64::from(affordable) / options.len() as f64;
        for &(machine, _) in options {
            loads[machine] += share;
        }
    }
    let mut best = 0;
    for machine in 1..loads.len() {
        if loads[machine] > loads[best] {
            best = machine;
        }
    }
    best
}

pub fn solve(challenge: &Challenge, save: &dyn Fn(&Solution) -> Result<()>) -> Result<()> {
    let p = Pre::build(challenge);
    let entry = fuel_left();
    dispatch_search(challenge, &p, save, entry, 59_000_000_000)
}

fn reflect_schedule(challenge: &Challenge, solution: &Solution, span: u32) -> Solution {
    let mut result = solution.clone();
    let products = challenge
        .jobs_per_product
        .iter()
        .enumerate()
        .flat_map(|(product, &count)| std::iter::repeat_n(product, count));
    for (row, product) in result.job_schedule.iter_mut().zip(products) {
        for ((machine, start), options) in row
            .iter_mut()
            .zip(&challenge.product_processing_times[product])
        {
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
    let orders = orders
        .into_iter()
        .map(|mut row| {
            row.sort_unstable();
            row.into_iter().map(|(_, op)| op).collect()
        })
        .collect();
    (assignment, orders)
}

fn fast_slot_head(graph: &Graph, row: &[usize], slot: usize) -> u32 {
    if slot == 0 {
        0
    } else {
        graph.he(unsafe { *row.get_unchecked(slot - 1) })
    }
}

#[inline(always)]
fn fast_slot_tail(graph: &Graph, row: &[usize], slot: usize) -> u32 {
    if slot == row.len() {
        0
    } else {
        graph.qe(unsafe { *row.get_unchecked(slot) })
    }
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
            let estimate = graph.he(*sequence.get_unchecked(slot - 1))
                + graph.qe(*sequence.get_unchecked(slot));
            let better = estimate < best;
            best = choose_u32(better, estimate, best);
            at = choose_usize(better, slot, at);
        }
        let end = fast_slot_head(graph, sequence, right) + tail;
        if end < best {
            (right, end)
        } else {
            (at, best)
        }
    }
}

fn fast_machine_move<const SLACK_MOVES: bool>(
    g: &Graph,
    path: &[usize],
    best_real: u32,
    re_exp: &[usize],
    it: usize,
    tabu_hi: &[usize],
    sweep_cap: usize,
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
        for &(k, pk) in elig {
            if k == m_cur {
                continue;
            }
            let ceiling = if tabu { bl.min(best_real) } else { bl };
            if rpj + pk + qsj >= ceiling {
                continue;
            }
            let sequence = unsafe { g.machine_seq.get_unchecked(k) };
            let left = sequence.partition_point(|&op| g.he(op) <= rpj);
            let right = sequence.partition_point(|&op| g.qe(op) > qsj);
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

fn fast_machine_swap<const SLACK_MOVES: bool>(
    g: &Graph,
    path: &[usize],
    best_real: u32,
    re_exp: &[usize],
    it: usize,
    tabu_hi: &[usize],
    sweep_cap: usize,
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
        for &(k, pvk) in elig_v {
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
            let left = seq.partition_point(|&op| g.he(op) <= rpv);
            let right = seq.partition_point(|&op| g.qe(op) > qsv);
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
                    self.blocks
                        .push((graph.op_machine[op], graph.mpos[op], graph.mpos[last]));
                }
                if self.marks[machine_next] != visit {
                    self.marks[machine_next] = visit;
                    self.pending.push(machine_next);
                }
            }
            let next_job = graph.js[op] as usize;
            if next_job < graph.pre.n_ops
                && Self::tight(graph, op, next_job, makespan)
                && self.marks[next_job] != visit
            {
                self.marks[next_job] = visit;
                self.pending.push(next_job);
            }
        }
        self.blocks.sort_unstable();
        for &(machine, start, last) in &self.blocks {
            n5_flush(machine, start, last - start + 1, moves);
        }
    }
}

#[inline(always)]
fn fast_mirror_eval(g: &mut Graph, hg: &mut HGraph) -> Option<u32> {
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
    }
    hg.chg_n = 0;
    hg.chg_full = false;
    Some(mk)
}

struct MachinePrices {
    price: Vec<i32>,
    cheapest: Vec<i32>,
    tail: Vec<u32>,
    average: u32,
    premiums: Vec<Vec<(usize, i32)>>,
}
impl MachinePrices {
    fn new(p: &Pre) -> Self {
        let mut price = vec![1024i32; p.num_machines];
        let total: u64 = (0..p.n_ops)
            .map(|op| p.eligible(op).iter().map(|x| x.1).min().unwrap() as u64)
            .sum();
        let target = (total / p.num_machines as u64).max(1) as i64;
        let mut smooth = vec![0i32; p.num_machines];
        for round in 0..56 {
            let mut load = vec![0i64; p.num_machines];
            for op in 0..p.n_ops {
                let &(m, d) = p
                    .eligible(op)
                    .iter()
                    .min_by_key(|&&(m, d)| i64::from(price[m]) * i64::from(d))
                    .unwrap();
                load[m] += i64::from(d);
            }
            let mean = load.iter().sum::<i64>() / p.num_machines as i64;
            for m in 0..p.num_machines {
                price[m] = (price[m]
                    + ((load[m] - mean) * 130 / (target * (1 + round / 5))) as i32)
                    .clamp(600, 1500);
                if round >= 40 {
                    smooth[m] += price[m];
                }
            }
        }
        for (v, s) in price.iter_mut().zip(smooth) {
            *v = s / 16;
        }
        let cheapest: Vec<i32> = (0..p.n_ops)
            .map(|op| {
                p.eligible(op)
                    .iter()
                    .map(|&(m, d)| price[m] * d as i32)
                    .min()
                    .unwrap()
            })
            .collect();
        let mut tail = vec![0; p.n_ops];
        for j in 0..p.num_jobs {
            let mut sum = 0;
            for i in (0..p.job_nops[j]).rev() {
                let op = p.op_id(j, i);
                sum += p.eligible(op).iter().map(|x| x.1).min().unwrap();
                tail[op] = sum;
            }
        }
        let premiums = (0..p.n_ops)
            .map(|op| {
                p.eligible(op)
                    .iter()
                    .map(|&(m, d)| (m, (price[m] * d as i32 - cheapest[op]) / 128))
                    .collect()
            })
            .collect();
        Self {
            price,
            cheapest,
            tail,
            premiums,
            average: (total / p.n_ops as u64).max(1) as u32,
        }
    }
}

/// Rectangular minimum-cost matching. Each free machine receives one job or
/// an idle slot, and a job can be claimed by at most one machine in this pass.
fn match_jobs_to_machines(cost: &[i32], rows: usize, cols: usize, result: &mut [usize]) {
    let mut u = vec![0; rows + 1];
    let mut v = vec![0; cols + 1];
    let mut owner = vec![0; cols + 1];
    let mut pred = vec![0; cols + 1];
    let mut dist = vec![0; cols + 1];
    let mut visited = vec![false; cols + 1];
    // Independent row minima can be matched immediately. Their zero reduced
    // costs remain valid when augmenting the rows that compete for a job.
    let mut waiting = Vec::new();
    for row in 1..=rows {
        let values = &cost[(row - 1) * cols..row * cols];
        let mut best = 0;
        for k in 1..cols {
            if values[k] < values[best] {
                best = k;
            }
        }
        u[row] = values[best];
        if owner[best + 1] == 0 {
            owner[best + 1] = row;
        } else {
            waiting.push(row);
        }
    }
    for row in waiting {
        owner[0] = row;
        dist.fill(i32::MAX / 4);
        visited.fill(false);
        let mut j = 0;
        loop {
            visited[j] = true;
            let current = owner[j];
            let mut delta = i32::MAX / 4;
            let mut next = 0;
            for k in 1..=cols {
                if visited[k] {
                    continue;
                }
                let reduced = cost[(current - 1) * cols + k - 1] - u[current] - v[k];
                if reduced < dist[k] {
                    dist[k] = reduced;
                    pred[k] = j;
                }
                if dist[k] < delta {
                    delta = dist[k];
                    next = k;
                }
            }
            for k in 0..=cols {
                if visited[k] {
                    u[owner[k]] += delta;
                    v[k] -= delta;
                } else {
                    dist[k] -= delta;
                }
            }
            j = next;
            if owner[j] == 0 {
                break;
            }
        }
        while j != 0 {
            let prev = pred[j];
            owner[j] = owner[prev];
            j = prev;
        }
    }
    result.fill(usize::MAX);
    for k in 1..=cols {
        if owner[k] > 0 {
            result[owner[k] - 1] = k - 1;
        }
    }
}

#[derive(Clone)]
struct DispatchState {
    avail: Vec<u32>,
    ready: Vec<u32>,
    next: Vec<usize>,
    assign: Vec<usize>,
    orders: Vec<Vec<usize>>,
    now: u32,
    count: usize,
    extra: i64,
}
fn extend_dispatch(
    p: &Pre,
    market: &MachinePrices,
    rng: &mut SmallRng,
    variant: usize,
    stop: usize,
    state: &mut DispatchState,
) {
    let nm = p.num_machines;
    let avail = &mut state.avail;
    let ready = &mut state.ready;
    let next = &mut state.next;
    let assign = &mut state.assign;
    let orders = &mut state.orders;
    let mut slots = vec![usize::MAX; nm];
    let mut machines: Vec<_> = (0..nm).collect();
    let mut jobs: Vec<_> = (0..p.num_jobs)
        .filter(|&j| next[j] < p.job_nops[j])
        .collect();
    let mut costs = Vec::new();
    let mut matching = vec![usize::MAX; nm];
    let mut chosen = Vec::new();
    let a = [9, 15, 24, 40, 65, 95][variant % 6];
    let gap = [35, 75, 140, 230][(variant / 2) % 4];
    let noise = [1, 4, 12, 25][(variant / 3) % 4];
    let batch = [5, 9, 14, 7][variant % 4];
    let mut now = state.now;
    let mut count = state.count;
    while count < stop {
        machines.sort_unstable_by_key(|&m| (avail[m], m));
        let first = avail[machines[0]].max(now);
        let width = nm.min(batch + 5 + variant % 5);
        let cols = jobs.len() + width;
        costs.clear();
        costs.resize(width * cols, 500_000);
        slots.fill(usize::MAX);
        for (i, &m) in machines[..width].iter().enumerate() {
            slots[m] = i;
            costs[i * cols + jobs.len() + i] = 150_000;
        }
        let salt = rng.gen::<u32>() | 1;
        let reserve_weight = [11, 6, 16, 0, 9][variant % 5];
        for (k, &j) in jobs.iter().enumerate() {
            let op = p.op_id(j, next[j]);
            let release = ready[j];
            let min_start = release.max(first);
            let urgency = (market.tail[op] + release.saturating_sub(first)) as i32
                * (1 + (variant % 3) as i32);
            let mut opportunity = i32::MAX;
            for &(m, premium) in &market.premiums[op] {
                if slots[m] == usize::MAX {
                    let wait = avail[m].saturating_sub(min_start) as i32;
                    opportunity = opportunity.min(premium * a + wait * 20);
                }
            }
            let credit = opportunity.min(market.average as i32 * 28) * reserve_weight / 16;
            for &(m, premium) in &market.premiums[op] {
                let i = slots[m];
                if i == usize::MAX {
                    continue;
                }
                let start = avail[m].max(release);
                let wasted = start.saturating_sub(avail[m].max(first));
                let key = (op as u32)
                    .wrapping_add((m as u32).wrapping_mul(0x9e3779b9))
                    .wrapping_mul(salt);
                let jitter = ((key >> 24) as i32 * noise) >> 5;
                costs[i * cols + k] =
                    (start.saturating_sub(first) as i32) * 12 + (wasted as i32) * gap + premium * a
                        - urgency
                        - credit
                        + jitter;
            }
        }
        match_jobs_to_machines(&costs, width, cols, &mut matching[..width]);
        chosen.clear();
        for (i, &m) in machines[..width].iter().enumerate() {
            let k = matching[i];
            if k >= jobs.len() || costs[i * cols + k] >= 150_000 {
                continue;
            }
            let j = jobs[k];
            chosen.push((avail[m].max(ready[j]), avail[m], m, j));
        }
        if chosen.is_empty() {
            // The first machines can all be ineligible late in a schedule.
            for &j in &jobs {
                let op = p.op_id(j, next[j]);
                for &(m, _) in p.eligible(op) {
                    chosen.push((avail[m].max(ready[j]), avail[m], m, j));
                }
            }
            chosen.sort_unstable();
            chosen.truncate(1);
        } else {
            chosen.sort_unstable();
            chosen.truncate(batch.min(stop - count));
        }
        for &(t, _, m, j) in &chosen {
            let op = p.op_id(j, next[j]);
            let finish = t + p.dur_on(op, m);
            state.extra += i64::from(finish - avail[m]) * i64::from(market.price[m])
                - i64::from(market.cheapest[op]);
            assign[op] = m;
            orders[m].push(op);
            avail[m] = finish;
            ready[j] = finish;
            next[j] += 1;
            count += 1;
        }
        now = chosen[0].0;
        jobs.retain(|&j| next[j] < p.job_nops[j]);
    }

    state.count = count;
    state.now = now;
}
// Price the remaining work and bound the finish of the longest remaining job.
// The pressure term separates partial schedules with the same lower bound.
fn dispatch_bound(
    p: &Pre,
    prices: &MachinePrices,
    x: &DispatchState,
    base: i64,
    weights: i64,
    level: usize,
) -> i64 {
    if x.count == p.n_ops {
        return i64::from(*x.avail.iter().max().unwrap()) * 100;
    }
    let earliest = x.avail.iter().copied().min().unwrap_or(0);
    let mut longest = 0i64;
    let mut pressure = 0i64;
    let load = (base + x.extra) / weights;
    let amplification = [129, 145, 157, 172][level % 4];
    for (j, &next) in x.next.iter().enumerate() {
        if next == p.job_nops[j] {
            continue;
        }
        let r = i64::from(x.ready[j].max(earliest));
        let tail = i64::from(prices.tail[p.op_id(j, next)]);
        longest = longest.max(r + tail);
        pressure += (r + tail * amplification / 100 - load).max(0);
    }
    load.max(longest)
        .max(i64::from(*x.avail.iter().max().unwrap()))
        * 100
        + pressure * 3
}
fn beam_seed(
    p: &Pre,
    m: &MachinePrices,
    rng: &mut SmallRng,
    level: usize,
    branch: usize,
    width: usize,
) -> (Vec<usize>, Vec<Vec<usize>>) {
    let empty = DispatchState {
        avail: vec![0; p.num_machines],
        ready: vec![0; p.num_jobs],
        next: vec![0; p.num_jobs],
        assign: vec![0; p.n_ops],
        orders: vec![Vec::new(); p.num_machines],
        now: 0,
        count: 0,
        extra: 0,
    };
    let base = m.cheapest.iter().map(|&v| i64::from(v)).sum();
    let weights = m.price.iter().map(|&v| i64::from(v)).sum();
    extend_beam(p, m, rng, level, branch, width, empty, base, weights)
}
fn extend_beam(
    p: &Pre,
    m: &MachinePrices,
    rng: &mut SmallRng,
    level: usize,
    branch: usize,
    width: usize,
    initial: DispatchState,
    base: i64,
    weights: i64,
) -> (Vec<usize>, Vec<Vec<usize>>) {
    let mut at = initial.count;
    let mut beam = vec![initial];
    let mut expanded = Vec::new();
    while at < p.n_ops {
        let stop = (at + if at * 4 >= p.n_ops * 3 { 34 } else { 64 }).min(p.n_ops);
        for (parent, x) in beam.iter().enumerate() {
            for k in 0..branch {
                let mut child = x.clone();
                let policy = if k == 0 {
                    level * 3 + parent
                } else {
                    rng.gen_range(0..144)
                };
                extend_dispatch(p, m, rng, policy, stop, &mut child);
                let score = dispatch_bound(p, m, &child, base, weights, level);
                expanded.push((score, parent, child));
            }
        }
        expanded.sort_by_key(|(v, _, _)| *v);
        beam.clear();
        // Retain distinct arrival profiles when several dispatches make the same choices.
        for (_, _, child) in expanded.drain(..) {
            if beam.iter().all(|other| other.avail != child.avail) {
                beam.push(child);
                if beam.len() == width {
                    break;
                }
            }
        }
        at = stop;
    }
    let result = beam.swap_remove(0);
    (result.assign, result.orders)
}

// Preserve precedence on both jobs and machines at the cut. The remaining
// operations can change machines and order when the search rebuilds the suffix.
fn freeze_prefix(p: &Pre, m: &MachinePrices, sol: &Solution, cut: u32) -> DispatchState {
    let mut x = DispatchState {
        avail: vec![0; p.num_machines],
        ready: vec![0; p.num_jobs],
        next: vec![0; p.num_jobs],
        assign: vec![0; p.n_ops],
        orders: vec![Vec::new(); p.num_machines],
        now: 0,
        count: 0,
        extra: 0,
    };
    let mut min_cost = 0i64;
    for (j, route) in sol.job_schedule.iter().enumerate() {
        for (k, &(machine, t)) in route.iter().enumerate() {
            if t >= cut {
                break;
            }
            let op = p.op_id(j, k);
            let end = t + p.dur_on(op, machine);
            x.next[j] += 1;
            x.count += 1;
            x.assign[op] = machine;
            x.orders[machine].push(op);
            x.ready[j] = end;
            x.avail[machine] = x.avail[machine].max(end);
            min_cost += i64::from(m.cheapest[op]);
        }
    }
    for line in &mut x.orders {
        line.sort_unstable_by_key(|&op| sol.job_schedule[p.op_job[op]][p.op_idx[op]].1);
    }
    x.extra = x
        .avail
        .iter()
        .zip(&m.price)
        .map(|(&a, &b)| i64::from(a) * i64::from(b))
        .sum::<i64>()
        - min_cost;
    x.now = x.avail.iter().copied().min().unwrap_or(0);
    x
}
fn replacement_bound(g: &Graph, slot: usize, incoming: usize, duration: u32) -> u32 {
    let release = job_pred_end(g, incoming);
    let tail = job_succ_tail(g, incoming);
    let before = g.hend.get(g.mp[slot]).copied().unwrap_or(0);
    let after = g.qend.get(g.ms[slot]).copied().unwrap_or(0);
    before
        .max(release)
        .saturating_add(duration)
        .saturating_add(after.max(tail))
}

fn exchange_gain(g: &Graph, left: usize, right: usize, span: u32, slack: u32) -> u32 {
    let left_time = g.pre.dur_on(left, g.op_machine[right]);
    let right_time = g.pre.dur_on(right, g.op_machine[left]);
    let current = g.du(left).saturating_add(g.du(right));
    let saving = current.saturating_sub(left_time.saturating_add(right_time));
    if saving == 0 {
        return 0;
    }
    let left_delay = replacement_bound(g, right, left, left_time).saturating_sub(span);
    let right_delay = replacement_bound(g, left, right, right_time).saturating_sub(span);
    if left_delay.max(right_delay) > slack {
        return 0;
    }
    saving
        .saturating_mul(2)
        .saturating_sub(left_delay)
        .saturating_sub(right_delay)
}

fn window_slots<'a>(g: &'a Graph, machine: usize, latest_tail: u32, latest_head: u32) -> &'a [usize] {
    let row = &g.machine_seq[machine];
    let first = row.partition_point(|&slot| {
        g.qend.get(g.ms[slot]).copied().unwrap_or(0) > latest_tail
    });
    let count = row[first..].partition_point(|&slot| {
        g.hend.get(g.mp[slot]).copied().unwrap_or(0) <= latest_head
    });
    &row[first..first + count]
}

fn window_pairs(g: &Graph, span: u32, slack: u32) -> Vec<(u32, usize, usize)> {
    let mut pairs = Vec::new();
    let ceiling = span.saturating_add(slack);
    for op in 0..g.pre.n_ops {
        let release = job_pred_end(g, op);
        let tail = job_succ_tail(g, op);
        for &(machine, duration) in g.pre.eligible(op).iter().filter(|&&(_, time)| time < g.du(op)) {
            let latest_tail = ceiling.saturating_sub(release.saturating_add(duration));
            let latest_head = ceiling.saturating_sub(duration.saturating_add(tail));
            let slots = window_slots(g, machine, latest_tail, latest_head);
            pairs.extend(slots.iter().filter_map(|&slot| {
                if g.ojob(slot) == g.ojob(op) {
                    return None;
                }
                if slot < op && g.pre.dur_on(slot, g.op_machine[op]) < g.du(slot) {
                    return None;
                }
                let gain = exchange_gain(g, op, slot, span, slack);
                (gain > 0).then_some((gain, op, slot))
            }));
        }
    }
    pairs.sort_unstable();
    pairs
}

fn exchange_slots(g: &mut Graph, left: usize, right: usize) {
    let left_machine = g.op_machine[left];
    let right_machine = g.op_machine[right];
    let right_pos = g.mpos[right];
    g.replace_slot(left_machine, g.mpos[left], right, g.pre.dur_on(right, left_machine));
    g.replace_slot(right_machine, right_pos, left, g.pre.dur_on(left, right_machine));
}

fn machine_finishes(g: &Graph) -> u64 {
    g.machine_seq.iter().filter_map(|row| row.last()).map(|&op| u64::from(g.he(op))).sum()
}

fn try_exchange(g: &mut Graph, left: usize, right: usize, ceiling: u32, finishes: u64) -> Option<u64> {
    exchange_slots(g, left, right);
    if g.eval().is_some_and(|span| span <= ceiling) {
        let next = machine_finishes(g);
        if next <= finishes {
            return Some(next);
        }
    }
    exchange_slots(g, left, right);
    None
}

fn exchange_windows(g: &mut Graph, slack: u32, limit: usize) -> bool {
    let Some(span) = g.eval() else { return false };
    let ceiling = span.saturating_add(slack);
    let mut finishes = machine_finishes(g);
    let mut changed = 0;
    let mut moved = vec![false; g.pre.n_ops];
    let mut trials = 0;
    for (_, left, right) in window_pairs(g, span, slack).into_iter().rev() {
        if changed == limit || trials >= limit * 3 {
            break;
        }
        if moved[left] || moved[right] {
            continue;
        }
        trials += 1;
        if let Some(next) = try_exchange(g, left, right, ceiling, finishes) {
            finishes = next;
            moved[left] = true;
            moved[right] = true;
            changed += 1;
        }
    }
    if trials != changed {
        g.eval();
    }
    changed > 0
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Diversion {
    bound: u32,
    critical: usize,
    displaced: usize,
    destination: usize,
    slot: usize,
}

fn escape_slot(g: &Graph, op: usize, excluded: usize, span: u32) -> Option<(u32, usize, usize)> {
    let release = job_pred_end(g, op);
    let tail = job_succ_tail(g, op);
    let mut best = None;
    let mut ceiling = span;
    for &(machine, duration) in g.pre.eligible(op) {
        if machine == excluded || machine == g.op_machine[op] {
            continue;
        }
        if release + duration + tail >= ceiling {
            continue;
        }
        let row = &g.machine_seq[machine];
        let left = row.partition_point(|&id| g.he(id) <= release);
        let right = row.partition_point(|&id| g.qe(id) > tail);
        let (slot, bound) = if left > right {
            (right, release + tail)
        } else {
            fast_cheapest_insertion(g, row, left, right, release, tail)
        };
        if bound + duration < ceiling {
            ceiling = bound + duration;
            best = Some((ceiling, machine, slot));
        }
    }
    best
}

fn diversions(g: &Graph, span: u32) -> Vec<Diversion> {
    let mut moves = Vec::new();
    for critical in 0..g.pre.n_ops {
        if g.hd(critical) + g.qe(critical) != span {
            continue;
        }
        let source = g.op_machine[critical];
        let release = job_pred_end(g, critical);
        let tail = job_succ_tail(g, critical);
        for &(machine, duration) in g.pre.eligible(critical) {
            if machine == source || release + duration + tail >= span {
                continue;
            }
            let deadline = span - duration - 1;
            let slots = window_slots(g, machine, deadline - release, deadline - tail);
            for &displaced in slots {
                let first = replacement_bound(g, displaced, critical, duration);
                if first >= span || g.ojob(critical) == g.ojob(displaced) {
                    continue;
                }
                if let Some((second, destination, slot)) = escape_slot(g, displaced, source, span) {
                    moves.push(Diversion { bound: first.max(second), critical, displaced, destination, slot });
                }
            }
        }
    }
    moves.sort_unstable();
    moves
}

fn try_diversion(g: &mut Graph, step: Diversion, span: u32, tight: usize) -> Option<u32> {
    let Diversion { critical, displaced, destination, slot, .. } = step;
    let source = g.op_machine[critical];
    let middle = g.op_machine[displaced];
    let from = g.mpos[critical];
    let at = g.mpos[displaced];
    let old_first = g.du(critical);
    let old_second = g.du(displaced);
    g.transfer(displaced, destination, slot, g.pre.dur_on(displaced, destination));
    g.transfer(critical, middle, at, g.pre.dur_on(critical, middle));
    if let Some(next) = g.eval() {
        if next < span || (next == span && critical_count(g, next) < tight) {
            return Some(next);
        }
    }
    g.transfer(critical, source, from, old_first);
    g.transfer(displaced, middle, at, old_second);
    None
}

fn critical_count(g: &Graph, span: u32) -> usize {
    (0..g.pre.n_ops).filter(|&op| g.hd(op) + g.qe(op) == span).count()
}

fn clear_bottlenecks(g: &mut Graph) -> Option<u32> {
    let mut span = g.eval()?;
    for _ in 0..4 {
        let tight = critical_count(g, span);
        let mut steps = diversions(g, span).into_iter().take(12);
        let Some(next) = steps.find_map(|step| try_diversion(g, step, span, tight)) else {
            return g.eval();
        };
        span = next;
    }
    Some(span)
}

fn dispatch_search(
    c: &Challenge,
    fp: &Pre,
    save: &dyn Fn(&Solution) -> Result<()>,
    entry: u64,
    limit: u64,
) -> Result<()> {
    let mut rev = c.clone();
    for row in &mut rev.product_processing_times {
        row.reverse();
    }
    let rp = Pre::build(&rev);
    let prices = [MachinePrices::new(fp), MachinePrices::new(&rp)];
    let bottleneck = [most_loaded_machine(fp), most_loaded_machine(&rp)];
    let models = [HModel::build(c), HModel::build(&rev)];
    let mut rng = SmallRng::from_seed(c.seed);
    let end = entry.saturating_sub(limit).max(FUEL_STOP);
    let construction_end = entry.saturating_sub(10_000_000_000).max(end);
    let mut roots = Vec::new();
    for i in 0..8 {
        if i >= 2 && fuel_left() <= construction_end {
            break;
        }
        let side = i % 2;
        let p = if side == 0 { fp } else { &rp };
        let (a, b) = if i < 4 {
            beam_seed(p, &prices[side], &mut rng, i / 2, 3, 3)
        } else {
            let mut empty = DispatchState {
                avail: vec![0; p.num_machines],
                ready: vec![0; p.num_jobs],
                next: vec![0; p.num_jobs],
                assign: vec![0; p.n_ops],
                orders: vec![Vec::new(); p.num_machines],
                now: 0,
                count: 0,
                extra: 0,
            };
            extend_dispatch(p, &prices[side], &mut rng, i / 2, p.n_ops, &mut empty);
            (empty.assign, empty.orders)
        };
        let mut g = Graph::new(p, a, b);
        if let Some(v) = g.eval() {
            let s = g.to_solution();
            roots.push((
                v,
                if side == 0 {
                    s
                } else {
                    reflect_schedule(&rev, &s, v)
                },
            ));
        }
    }
    roots.sort_by_key(|r| r.0);
    roots.dedup_by_key(|r| r.0);
    let Some(mut best) = roots.first().cloned() else {
        return Ok(());
    };
    save(&best.1)?;
    let mut advanced = Vec::new();
    let mut stale = 0;
    for i in 0..16 {
        let fuel = fuel_left();
        if fuel <= end {
            break;
        }
        let side = i % 2;
        let p = if side == 0 { fp } else { &rp };
        let src = if i < 4 {
            &roots[i.min(roots.len() - 1)]
        } else if stale > 2 && i % 3 == 0 && advanced.len() > 1 {
            &advanced[1]
        } else {
            &best
        };
        let parent = if side == 0 {
            src.1.clone()
        } else {
            reflect_schedule(c, &src.1, src.0)
        };
        let (a, b) = if i > 4 && i % 4 == 2 {
            let m = &prices[side];
            let frac = [72, 56, 81, 32, 65][(i / 4) % 5];
            let x = freeze_prefix(p, m, &parent, (u64::from(src.0) * frac / 100) as u32);
            let base = m.cheapest.iter().map(|&v| i64::from(v)).sum();
            let weight = m.price.iter().map(|&v| i64::from(v)).sum();
            extend_beam(p, m, &mut rng, i, 3, 3, x, base, weight)
        } else {
            schedule_order(p, &parent)
        };
        let mut g = Graph::new(p, a, b);
        if i > 4 && i % 4 == 0 && !exchange_windows(&mut g, src.0 / 400, 10) {
            kick_critical(&mut g, 3, &mut rng, bottleneck[side]);
        }
        let floor = fuel_left()
            .saturating_sub(if i < 4 { 6_500_000_000 } else { 3_900_000_000 })
            .max(end);
        if let Some(v) = tabu_run(
            &mut g,
            28_000,
            13 + (3 * i) % 15,
            true,
            3,
            floor,
            &mut rng,
            &models[side],
            false,
            INF,
            &c.seed,
            bottleneck[side],
        ) {
            let s = g.to_solution();
            let front = if side == 0 {
                s
            } else {
                reflect_schedule(&rev, &s, v)
            };
            if v < best.0 {
                best = (v, front.clone());
                save(&best.1)?;
                stale = 0;
            } else {
                stale += 1;
            }
            if advanced.len() < 3 || v < advanced.last().unwrap().0 {
                advanced.push((v, front));
                advanced.sort_by_key(|r| r.0);
                advanced.dedup_by_key(|r| r.0);
                advanced.truncate(3);
            }
        }
    }
    if fuel_left() > FUEL_STOP {
        let (machines, orders) = schedule_order(fp, &best.1);
        let mut graph = Graph::new(fp, machines, orders);
        if clear_bottlenecks(&mut graph).is_some_and(|span| span < best.0) {
            save(&graph.to_solution())?;
        }
    }
    Ok(())
}
