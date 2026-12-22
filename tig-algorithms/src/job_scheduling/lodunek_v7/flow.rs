use anyhow::{anyhow, Result};
use rand::{rngs::SmallRng, seq::SliceRandom, Rng, SeedableRng};
use std::cmp::Reverse;
use std::collections::hash_map::DefaultHasher;
use std::collections::{BinaryHeap, HashMap};
use std::hash::BuildHasherDefault;
use tig_challenges::job_scheduling::*;

const NONE: usize = usize::MAX;

#[derive(Clone, Copy)]
struct Op {
    machine: usize,
    pt: u32,
}

const CAL_SLOTS: usize = 1024;
const CAL_WORDS: usize = CAL_SLOTS / 64;
const NONE16: u16 = u16::MAX;
const DUMMY_MACHINE: usize = 63;

struct FlowFast {
    r: usize,
    route: Vec<usize>,
    pt: Vec<u32>,
    tail_next: Vec<u32>,
    mload: Vec<u32>,
}

struct Pre {
    num_jobs: usize,
    num_machines: usize,
    job_products: Vec<usize>,
    job_ops_len: Vec<usize>,
    product_ops: Vec<Vec<Op>>,
    product_suf_min: Vec<Vec<u32>>,
    product_suf_bn: Vec<Vec<f64>>,
    machine_load0: Vec<f64>,
    avg_machine_load: f64,
    avg_op_min: f64,
    horizon: f64,
    time_scale: f64,
    max_ops: usize,
    max_job_work: f64,
    max_job_bn: f64,
    bn_focus: f64,
    regret_n: f64,
    job_flow_pref: Vec<f64>,
    total_ops: usize,
    route: Option<Vec<usize>>,
    pt_by_job: Option<Vec<Vec<u32>>>,
    flow_mload: Vec<u32>,
    flow_fast: Option<FlowFast>,
}

fn flow_makespan(seq: &[usize], pt: &[Vec<u32>], comp: &mut [u32]) -> u32 {
    comp.fill(0);
    for &j in seq {
        let row = &pt[j];
        if row.is_empty() {
            continue;
        }
        comp[0] = comp[0].saturating_add(row[0]);
        for k in 1..row.len() {
            comp[k] = comp[k].max(comp[k - 1]).saturating_add(row[k]);
        }
    }
    *comp.last().unwrap_or(&0)
}

fn build_pre(challenge: &Challenge) -> Result<Pre> {
    let num_jobs = challenge.num_jobs;
    let num_machines = challenge.num_machines;

    let mut job_products = Vec::with_capacity(num_jobs);
    for (p, &cnt) in challenge.jobs_per_product.iter().enumerate() {
        for _ in 0..cnt {
            job_products.push(p);
        }
    }
    if job_products.len() != num_jobs {
        return Err(anyhow!("jobs_per_product sum mismatch"));
    }

    let num_products = challenge.product_processing_times.len();
    let mut product_ops: Vec<Vec<Op>> = Vec::with_capacity(num_products);
    let mut machine_load0 = vec![0.0f64; num_machines];
    let mut total_ops: usize = 0;
    let mut total_min_work: f64 = 0.0;
    let mut max_ops: usize = 1;
    let mut max_job_work: f64 = 1.0;

    for (p, ops) in challenge.product_processing_times.iter().enumerate() {
        max_ops = max_ops.max(ops.len());
        let mut ops_info: Vec<Op> = Vec::with_capacity(ops.len());
        let mut sum_pt: u64 = 0;
        for op in ops {
            if op.len() != 1 {
                return Err(anyhow!("one eligible machine per operation expected"));
            }
            let (&machine, &pt) = op.iter().next().unwrap();
            if machine >= num_machines {
                return Err(anyhow!("machine id out of range"));
            }
            sum_pt += pt as u64;
            ops_info.push(Op { machine, pt });
        }
        max_job_work = max_job_work.max(sum_pt as f64);
        let cnt_u = challenge.jobs_per_product[p];
        let cnt_f = cnt_u as f64;
        total_ops += ops_info.len() * cnt_u;
        total_min_work += (sum_pt as f64) * cnt_f;
        for op in &ops_info {
            machine_load0[op.machine] += (op.pt as f64) * cnt_f;
        }
        product_ops.push(ops_info);
    }

    let job_ops_len: Vec<usize> = job_products.iter().map(|&p| product_ops[p].len()).collect();
    let avg_machine_load = (total_min_work / (num_machines as f64).max(1.0)).max(1.0);
    let horizon = avg_machine_load;
    let avg_op_min = (total_min_work / (total_ops as f64).max(1.0)).max(1.0);
    let regret_n = ((avg_op_min * 2.6) / avg_op_min).clamp(0.0, 6.0);

    let load_cv = {
        let mut var = 0.0f64;
        for &x in &machine_load0 {
            let d = (x / avg_machine_load) - 1.0;
            var += d * d;
        }
        (var / (num_machines as f64)).sqrt().clamp(0.0, 2.5)
    };

    let mut machine_weight = vec![1.0f64; num_machines];
    {
        let exp = (1.10 + 0.35 * load_cv).clamp(1.05, 1.70);
        for m in 0..num_machines {
            let r = (machine_load0[m] / avg_machine_load).max(0.05);
            machine_weight[m] = r.powf(exp).clamp(0.55, 3.75);
        }
    }

    let bn_focus = (2.6 * (1.0 + 0.55 * load_cv) * 0.85).clamp(0.6, 3.4);

    let mut product_suf_min: Vec<Vec<u32>> = Vec::with_capacity(product_ops.len());
    let mut product_suf_bn: Vec<Vec<f64>> = Vec::with_capacity(product_ops.len());
    let mut max_job_bn: f64 = 1e-9;
    for ops in product_ops.iter() {
        let n = ops.len();
        let mut suf_m = vec![0u32; n + 1];
        let mut suf_bn = vec![0.0f64; n + 1];
        for i in (0..n).rev() {
            let op = ops[i];
            suf_m[i] = suf_m[i + 1].saturating_add(op.pt);
            suf_bn[i] = suf_bn[i + 1] + (op.pt as f64) * machine_weight[op.machine];
        }
        max_job_bn = max_job_bn.max(suf_bn[0]);
        product_suf_min.push(suf_m);
        product_suf_bn.push(suf_bn);
    }

    let time_scale = (horizon * (2.65 + 0.15 * load_cv)).max(1.0);

    let mut route: Option<Vec<usize>> = None;
    let mut pt_by_job: Option<Vec<Vec<u32>>> = None;
    if let Some(first) = product_ops.first() {
        let common_len = first.len();
        let same_route = common_len > 0
            && product_ops.iter().all(|ops| {
                ops.len() == common_len
                    && ops
                        .iter()
                        .zip(first.iter())
                        .all(|(a, b)| a.machine == b.machine)
            });
        if same_route {
            route = Some(first.iter().map(|op| op.machine).collect());
            pt_by_job = Some(
                job_products
                    .iter()
                    .map(|&p| product_ops[p].iter().map(|op| op.pt).collect())
                    .collect(),
            );
        }
    }

    let mut job_flow_pref = vec![0.0f64; num_jobs];
    if let Some(pt) = pt_by_job.as_ref() {
        let m = max_ops.max(1);
        let mut jobs: Vec<usize> = (0..num_jobs).collect();
        jobs.sort_unstable_by(|&a, &b| {
            let sa: u32 = pt[a].iter().copied().sum();
            let sb: u32 = pt[b].iter().copied().sum();
            sb.cmp(&sa).then_with(|| a.cmp(&b))
        });
        let mut perm: Vec<usize> = Vec::with_capacity(num_jobs);
        let mut comp = vec![0u32; m];
        let mut tmp: Vec<usize> = Vec::with_capacity(num_jobs);
        for &j in &jobs {
            if perm.is_empty() {
                perm.push(j);
                continue;
            }
            let mut best_mk = u32::MAX;
            let mut best_pos = 0usize;
            for pos in 0..=perm.len() {
                tmp.clear();
                tmp.extend_from_slice(&perm[..pos]);
                tmp.push(j);
                tmp.extend_from_slice(&perm[pos..]);
                let mk = flow_makespan(&tmp, pt, &mut comp);
                if mk < best_mk {
                    best_mk = mk;
                    best_pos = pos;
                }
            }
            perm.insert(best_pos, j);
        }
        let n1 = num_jobs.saturating_sub(1) as f64;
        for (pos, &j) in perm.iter().enumerate() {
            job_flow_pref[j] = if n1 > 0.0 {
                1.0 - (pos as f64) / n1
            } else {
                1.0
            };
        }
    }

    let mut flow_mload: Vec<u32> = vec![0u32; num_machines];
    let mut flow_fast: Option<FlowFast> = None;
    if let (Some(route), Some(pt)) = (route.as_ref(), pt_by_job.as_ref()) {
        let r = route.len();
        for row in pt.iter() {
            for k in 0..r {
                flow_mload[route[k]] = flow_mload[route[k]].saturating_add(row[k]);
            }
        }
        let ok = (1..=63).contains(&r)
            && num_jobs <= 64
            && num_machines <= DUMMY_MACHINE
            && pt
                .iter()
                .all(|row| row.iter().all(|&v| v >= 1 && (v as usize) < CAL_SLOTS));
        if ok {
            let mut flat_pt: Vec<u32> = vec![0u32; 64 * 64];
            let mut flat_tail: Vec<u32> = vec![0u32; 64 * 64];
            for j in 0..num_jobs {
                let mut tail = 0u32;
                for k in (0..r).rev() {
                    flat_pt[(j << 6) | k] = pt[j][k];
                    flat_tail[(j << 6) | k] = tail;
                    tail = tail.saturating_add(pt[j][k]);
                }
            }
            let mut route64 = vec![DUMMY_MACHINE; 64];
            route64[..r].copy_from_slice(route);
            let mut mload = vec![0u32; 64];
            mload[..num_machines].copy_from_slice(&flow_mload);
            // After a machine's last operation at least the shortest job tail must follow.
            let mut min_tail = vec![u32::MAX; num_machines];
            for j in 0..num_jobs {
                for k in 0..r {
                    let t = &mut min_tail[route[k]];
                    *t = (*t).min(flat_tail[(j << 6) | k]);
                }
            }
            for m in 0..num_machines {
                if min_tail[m] != u32::MAX {
                    mload[m] = mload[m].saturating_add(min_tail[m]);
                }
            }
            flow_fast = Some(FlowFast {
                r,
                route: route64,
                pt: flat_pt,
                tail_next: flat_tail,
                mload,
            });
        }
    }

    Ok(Pre {
        num_jobs,
        num_machines,
        job_products,
        job_ops_len,
        product_ops,
        product_suf_min,
        product_suf_bn,
        machine_load0,
        avg_machine_load,
        avg_op_min,
        horizon,
        time_scale,
        max_ops: max_ops.max(1),
        max_job_work: max_job_work.max(1.0),
        max_job_bn: max_job_bn.max(1e-9),
        bn_focus,
        regret_n,
        job_flow_pref,
        total_ops,
        route,
        pt_by_job,
        flow_mload,
        flow_fast,
    })
}

fn greedy_baseline(pre: &Pre) -> Result<(Solution, u32)> {
    let num_jobs = pre.num_jobs;
    let num_machines = pre.num_machines;
    let mut job_next_op = vec![0usize; num_jobs];
    let mut job_ready = vec![0u32; num_jobs];
    let mut machine_avail = vec![0u32; num_machines];
    let mut job_schedule: Vec<Vec<(usize, u32)>> = pre
        .job_ops_len
        .iter()
        .map(|&len| Vec::with_capacity(len))
        .collect();
    let mut work_left: Vec<u64> = pre
        .job_products
        .iter()
        .map(|&p| pre.product_ops[p].iter().map(|op| op.pt as u64).sum())
        .collect();
    let mut remaining: usize = pre.job_ops_len.iter().sum();
    let mut time = 0u32;
    let mut best_by_m: Vec<usize> = vec![NONE; num_machines];
    let mut best_work_by_m: Vec<u64> = vec![0; num_machines];
    while remaining > 0 {
        best_by_m.fill(NONE);
        for j in 0..num_jobs {
            let k = job_next_op[j];
            if k >= pre.job_ops_len[j] || job_ready[j] > time {
                continue;
            }
            let m = pre.product_ops[pre.job_products[j]][k].machine;
            if machine_avail[m] > time {
                continue;
            }
            if best_by_m[m] == NONE || work_left[j] > best_work_by_m[m] {
                best_work_by_m[m] = work_left[j];
                best_by_m[m] = j;
            }
        }
        let mut did_work = false;
        for m in 0..num_machines {
            let j = best_by_m[m];
            if machine_avail[m] > time || j == NONE {
                continue;
            }
            let op = pre.product_ops[pre.job_products[j]][job_next_op[j]];
            let end = time + op.pt;
            job_schedule[j].push((m, time));
            job_next_op[j] += 1;
            job_ready[j] = end;
            machine_avail[m] = end;
            work_left[j] = work_left[j].saturating_sub(op.pt as u64);
            remaining -= 1;
            did_work = true;
        }
        if remaining == 0 {
            break;
        }
        if !did_work {
            let mut next = u32::MAX;
            for &t in &machine_avail {
                if t > time && t < next {
                    next = t;
                }
            }
            for j in 0..num_jobs {
                if job_next_op[j] < pre.job_ops_len[j] && job_ready[j] > time && job_ready[j] < next
                {
                    next = job_ready[j];
                }
            }
            if next == u32::MAX {
                return Err(anyhow!("greedy stalled"));
            }
            time = next;
        }
    }
    let mk = job_ready.iter().copied().max().unwrap_or(0);
    Ok((Solution { job_schedule }, mk))
}

#[derive(Clone)]
struct DisjSchedule {
    n: usize,
    num_jobs: usize,
    num_machines: usize,
    job_offsets: Vec<usize>,
    job_succ: Vec<usize>,
    indeg_job: Vec<u16>,
    node_machine: Vec<usize>,
    node_pt: Vec<u32>,
    node_job: Vec<usize>,
    node_op: Vec<usize>,
    machine_seq: Vec<Vec<usize>>,
}

struct EvalBuf {
    indeg: Vec<u16>,
    start: Vec<u32>,
    best_pred: Vec<usize>,
    machine_succ: Vec<usize>,
    tstack: Vec<usize>,
    roots: Vec<usize>,
}

impl EvalBuf {
    fn new(n: usize) -> Self {
        Self {
            indeg: vec![0u16; n + 1],
            start: vec![0u32; n + 1],
            best_pred: vec![NONE; n + 1],
            machine_succ: vec![NONE; n + 1],
            tstack: vec![0usize; n + 1],
            roots: Vec::with_capacity(n.min(256)),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum MoveKind {
    Insert,
    AdjacentSwap,
    Swap,
}

#[derive(Clone, Copy)]
struct MoveCand {
    kind: MoveKind,
    machine: usize,
    from: usize,
    to: usize,
    score: u32,
}

fn build_disj_from_solution(pre: &Pre, sol: &Solution) -> Result<DisjSchedule> {
    let num_jobs = pre.num_jobs;
    let num_machines = pre.num_machines;
    let mut job_offsets = vec![0usize; num_jobs + 1];
    for j in 0..num_jobs {
        job_offsets[j + 1] = job_offsets[j] + pre.job_ops_len[j];
    }
    let n = job_offsets[num_jobs];
    if n == 0 {
        return Err(anyhow!("No operations"));
    }
    let mut node_machine = vec![0usize; n];
    let mut node_pt = vec![0u32; n + 1];
    let mut node_job = vec![0usize; n];
    let mut node_op = vec![0usize; n];
    let mut per_machine: Vec<Vec<(u32, usize)>> = vec![Vec::new(); num_machines];
    for job in 0..num_jobs {
        let expected = pre.job_ops_len[job];
        if sol.job_schedule[job].len() != expected {
            return Err(anyhow!("Invalid solution"));
        }
        let product = pre.job_products[job];
        for op_idx in 0..expected {
            let id = job_offsets[job] + op_idx;
            let (m, st) = sol.job_schedule[job][op_idx];
            let op = pre.product_ops[product][op_idx];
            if op.machine != m {
                return Err(anyhow!("pt missing"));
            }
            node_machine[id] = m;
            node_pt[id] = op.pt;
            node_job[id] = job;
            node_op[id] = op_idx;
            per_machine[m].push((st, id));
        }
    }
    let mut machine_seq: Vec<Vec<usize>> = Vec::with_capacity(num_machines);
    for m in 0..num_machines {
        per_machine[m].sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        machine_seq.push(per_machine[m].iter().map(|&(_, id)| id).collect());
    }
    let mut job_succ = vec![NONE; n + 1];
    let mut indeg_job = vec![0u16; n];
    for job in 0..num_jobs {
        let base = job_offsets[job];
        for k in 0..pre.job_ops_len[job] {
            let id = base + k;
            if k + 1 < pre.job_ops_len[job] {
                job_succ[id] = id + 1;
                indeg_job[id + 1] = indeg_job[id + 1].saturating_add(1);
            }
        }
    }
    Ok(DisjSchedule {
        n,
        num_jobs,
        num_machines,
        job_offsets,
        job_succ,
        indeg_job,
        node_machine,
        node_pt,
        node_job,
        node_op,
        machine_seq,
    })
}

fn rebuild_eval_machine_state_into(
    ds: &DisjSchedule,
    machine_succ: &mut [usize],
    indeg: &mut [u16],
    indeg_job: &[u16],
) {
    indeg[..indeg_job.len()].clone_from_slice(indeg_job);
    machine_succ.fill(NONE);
    for seq in &ds.machine_seq {
        if seq.len() <= 1 {
            continue;
        }
        for i in 0..(seq.len() - 1) {
            let u = seq[i];
            let v = seq[i + 1];
            machine_succ[u] = v;
            indeg[v] = indeg[v].saturating_add(1);
        }
    }
}

#[cfg(debug_assertions)]
fn machine_state_consistent(ds: &DisjSchedule, buf: &EvalBuf, indeg_base: &[u16]) -> bool {
    let mut succ = vec![NONE; ds.n];
    let mut deg = ds.indeg_job.clone();
    for m in 0..ds.num_machines {
        let s = &ds.machine_seq[m];
        for i in 0..s.len().saturating_sub(1) {
            succ[s[i]] = s[i + 1];
            deg[s[i + 1]] = deg[s[i + 1]].saturating_add(1);
        }
    }
    succ.as_slice() == &buf.machine_succ[..ds.n] && deg.as_slice() == &indeg_base[..ds.n]
}

#[cfg(not(debug_assertions))]
#[inline(always)]
fn machine_state_consistent(_ds: &DisjSchedule, _buf: &EvalBuf, _indeg_base: &[u16]) -> bool {
    true
}

#[inline]
fn patch_eval_machine_state_window(
    ds: &DisjSchedule,
    buf: &mut EvalBuf,
    indeg_base: &mut [u16],
    machine: usize,
    lo: usize,
    hi: usize,
    old_head: usize,
) {
    if machine >= ds.num_machines {
        return;
    }
    let seq = &ds.machine_seq[machine];
    let len = seq.len();
    if len == 0 {
        return;
    }
    let a = lo.saturating_sub(1);
    let b = hi.min(len - 1);
    for i in a..=b {
        buf.machine_succ[seq[i]] = if i + 1 < len { seq[i + 1] } else { NONE };
    }
    let nh = seq[0];
    if nh != old_head {
        indeg_base[old_head] = indeg_base[old_head].saturating_add(1);
        indeg_base[nh] = indeg_base[nh].saturating_sub(1);
    }
    debug_assert!(
        machine_state_consistent(ds, buf, indeg_base),
        "machine_succ / indeg out of sync with machine_seq after a move"
    );
}

#[inline]
fn eval_disj_prepared(ds: &DisjSchedule, buf: &mut EvalBuf) -> Option<(u32, usize)> {
    let n = ds.n;
    if n == 0 || n >= (1usize << 40) {
        return if n == 0 { Some((0, 0)) } else { None };
    }
    let EvalBuf {
        indeg,
        start,
        best_pred,
        machine_succ,
        tstack,
        roots,
    } = buf;
    let indeg = &mut indeg[..n + 1];
    let start = &mut start[..n + 1];
    let best_pred = &mut best_pred[..n + 1];
    let tstack = &mut tstack[..n + 1];
    let machine_succ = &machine_succ[..n + 1];
    let node_pt = &ds.node_pt[..n + 1];
    let job_succ = &ds.job_succ[..n + 1];
    start.fill(0);
    best_pred.fill(NONE);
    indeg[n] = u16::MAX;
    roots.clear();
    for m in 0..ds.num_machines {
        if let Some(&h) = ds.machine_seq[m].first() {
            if h < n && indeg[h] == 0 {
                roots.push(h);
            }
        }
    }
    roots.sort_unstable();
    let mut sl = roots.len().min(n);
    tstack[..sl].copy_from_slice(&roots[..sl]);
    let mut processed = 0usize;
    let mut mk = 0u32;
    let mut mk_node = 0usize;
    while sl > 0 {
        sl -= 1;
        let u = tstack[sl.min(n)].min(n);
        processed += 1;
        let end_u = start[u].saturating_add(node_pt[u]);
        let up = end_u > mk;
        mk = if up { end_u } else { mk };
        mk_node = if up { u } else { mk_node };
        let js = job_succ[u].min(n);
        let ms = machine_succ[u].min(n);
        let sj = start[js];
        let lj = sj < end_u;
        start[js] = if lj { end_u } else { sj };
        best_pred[js] = if lj { u } else { best_pred[js] };
        let dj = indeg[js].saturating_sub(1);
        indeg[js] = dj;
        tstack[sl.min(n)] = js;
        sl += (dj == 0) as usize;
        let sm = start[ms];
        let lm = sm < end_u;
        start[ms] = if lm { end_u } else { sm };
        best_pred[ms] = if lm { u } else { best_pred[ms] };
        let dm = indeg[ms].saturating_sub(1);
        indeg[ms] = dm;
        tstack[sl.min(n)] = ms;
        sl += (dm == 0) as usize;
    }
    if processed != n {
        return None;
    }
    Some((mk, mk_node))
}

#[inline]
fn eval_disj_stateful(
    ds: &DisjSchedule,
    buf: &mut EvalBuf,
    indeg_base: &[u16],
) -> Option<(u32, usize)> {
    buf.indeg[..indeg_base.len()].clone_from_slice(indeg_base);
    eval_disj_prepared(ds, buf)
}

/// A bounded evaluation of a trial move with an early cut: `tt[u]` is the processing time of `u` plus a
/// lower bound on what must still run after it (its job's later operations, or the later
/// operations of its machine followed by the shortest of their job tails). Every
/// `start[u] + tt[u]` is a lower bound on the makespan and the largest of them is the
/// makespan itself, so the answer is the same; a move that cannot reach `bound` stops sooner.
#[inline]
fn eval_disj_trial_lb(
    ds: &DisjSchedule,
    buf: &mut EvalBuf,
    indeg_base: &[u16],
    bound: u32,
    tt: &[u32],
) -> Option<u32> {
    let n = ds.n;
    if n == 0 || n >= (1usize << 40) || indeg_base.len() < n || tt.len() < n + 1 {
        return if n == 0 { Some(0) } else { None };
    }
    let EvalBuf {
        indeg,
        start,
        machine_succ,
        tstack,
        roots,
        ..
    } = buf;
    let indeg = &mut indeg[..n + 1];
    let start = &mut start[..n + 1];
    let tstack = &mut tstack[..n + 1];
    let machine_succ = &machine_succ[..n + 1];
    let node_pt = &ds.node_pt[..n + 1];
    let job_succ = &ds.job_succ[..n + 1];
    let tt = &tt[..n + 1];
    indeg[..n].copy_from_slice(&indeg_base[..n]);
    indeg[n] = u16::MAX;
    start.fill(0);
    roots.clear();
    for m in 0..ds.num_machines {
        if let Some(&h) = ds.machine_seq[m].first() {
            if h < n && indeg[h] == 0 {
                roots.push(h);
            }
        }
    }
    roots.sort_unstable();
    let mut tail = roots.len().min(n);
    tstack[..tail].copy_from_slice(&roots[..tail]);
    let lim = bound.max(1);
    let mut head = 0usize;
    let mut mk = 0u32;
    while head < tail && mk < lim {
        let u = tstack[head.min(n)].min(n);
        head += 1;
        let su = start[u];
        let end_u = su.saturating_add(node_pt[u]);
        mk = mk.max(su.saturating_add(tt[u]));
        let js = job_succ[u].min(n);
        let ms = machine_succ[u].min(n);
        start[js] = start[js].max(end_u);
        let dj = indeg[js].saturating_sub(1);
        indeg[js] = dj;
        start[ms] = start[ms].max(end_u);
        let dm = indeg[ms].saturating_sub(1);
        indeg[ms] = dm;
        tstack[tail.min(n)] = js;
        tail += (dj == 0) as usize;
        tstack[tail.min(n)] = ms;
        tail += (dm == 0) as usize;
    }
    if mk >= lim || head != n {
        None
    } else {
        Some(mk)
    }
}

/// Tail bounds for `eval_disj_trial_lb` on the schedule as it is. `suf_sum[v]` and
/// `suf_min[v]` hold, for the operations from `v` to the end of its machine sequence, the
/// sum of their processing times and the shortest of their job tails.
fn tail_bounds_all(
    ds: &DisjSchedule,
    jtail: &[u32],
    suf_sum: &mut [u32],
    suf_min: &mut [u32],
    tt: &mut [u32],
) {
    for seq in &ds.machine_seq {
        let mut s = 0u32;
        let mut mn = u32::MAX;
        for &v in seq.iter().rev() {
            let after = if mn == u32::MAX { 0 } else { s.saturating_add(mn) };
            tt[v] = ds.node_pt[v].saturating_add(jtail[v].max(after));
            s = s.saturating_add(ds.node_pt[v]);
            mn = mn.min(jtail[v]);
            suf_sum[v] = s;
            suf_min[v] = mn;
        }
    }
}

/// Recompute the tail bounds of positions `lo..=hi` of machine `m` for its current
/// sequence. A move inside that window changes the set of later operations only there.
#[inline]
fn tail_bounds_window(
    ds: &DisjSchedule,
    m: usize,
    lo: usize,
    hi: usize,
    jtail: &[u32],
    suf_sum: &[u32],
    suf_min: &[u32],
    tt: &mut [u32],
) {
    let seq = &ds.machine_seq[m];
    let len = seq.len();
    if len == 0 || lo > hi {
        return;
    }
    let hi = hi.min(len - 1);
    let (mut s, mut mn) = if hi + 1 < len {
        let w = seq[hi + 1];
        (suf_sum[w], suf_min[w])
    } else {
        (0u32, u32::MAX)
    };
    for p in (lo..=hi).rev() {
        let v = seq[p];
        let after = if mn == u32::MAX { 0 } else { s.saturating_add(mn) };
        tt[v] = ds.node_pt[v].saturating_add(jtail[v].max(after));
        s = s.saturating_add(ds.node_pt[v]);
        mn = mn.min(jtail[v]);
    }
}

fn eval_disj(ds: &DisjSchedule, buf: &mut EvalBuf) -> Option<(u32, usize)> {
    rebuild_eval_machine_state_into(ds, &mut buf.machine_succ, &mut buf.indeg, &ds.indeg_job);
    eval_disj_prepared(ds, buf)
}

fn disj_to_solution(pre: &Pre, ds: &DisjSchedule, start: &[u32]) -> Solution {
    let mut job_schedule: Vec<Vec<(usize, u32)>> = Vec::with_capacity(ds.num_jobs);
    for j in 0..ds.num_jobs {
        let base = ds.job_offsets[j];
        job_schedule.push(
            (0..pre.job_ops_len[j])
                .map(|k| (ds.node_machine[base + k], start[base + k]))
                .collect(),
        );
    }
    Solution { job_schedule }
}

fn mark_critical(buf: &EvalBuf, mk_node: usize, crit: &mut [bool]) {
    crit.fill(false);
    let mut u = mk_node;
    while u != NONE {
        crit[u] = true;
        u = buf.best_pred[u];
    }
}

#[inline]
fn arc_key(machine: usize, left: usize, right: usize) -> u64 {
    ((machine as u64 + 1) << 42) ^ ((left as u64 + 1) << 21) ^ (right as u64 + 1)
}

#[inline]
fn collect_machine_arcs(seq: &[usize], machine: usize, out: &mut Vec<u64>) {
    out.clear();
    if seq.len() <= 1 {
        return;
    }
    for i in 0..(seq.len() - 1) {
        out.push(arc_key(machine, seq[i], seq[i + 1]));
    }
}

fn move_hits_recent_arc(
    ds: &DisjSchedule,
    cand: &MoveCand,
    tabu_keys: &[u64],
    tabu_until: &[usize],
    step: usize,
) -> bool {
    let m = cand.machine;
    if m >= ds.num_machines {
        return false;
    }
    let seq = &ds.machine_seq[m];
    let len = seq.len();
    if len <= 1 {
        return false;
    }
    let hits = |left: usize, right: usize| -> bool {
        let key = arc_key(m, left, right);
        for i in 0..tabu_keys.len() {
            if tabu_keys[i] == key && tabu_until[i] > step {
                return true;
            }
        }
        false
    };
    match cand.kind {
        MoveKind::Insert => {
            let from = cand.from;
            if from >= len {
                return false;
            }
            let t = cand.to.min(len - 1);
            if t == from {
                return false;
            }
            let x = seq[from];
            if t < from {
                (t > 0 && hits(seq[t - 1], seq[t]))
                    || (from > 0 && hits(seq[from - 1], x))
                    || (from + 1 < len && hits(x, seq[from + 1]))
            } else {
                (from > 0 && hits(seq[from - 1], x))
                    || (from + 1 < len && hits(x, seq[from + 1]))
                    || (t + 1 < len && hits(seq[t], seq[t + 1]))
            }
        }
        MoveKind::AdjacentSwap => {
            let from = cand.from;
            if from + 1 >= len {
                return false;
            }
            (from > 0 && hits(seq[from - 1], seq[from]))
                || hits(seq[from], seq[from + 1])
                || (from + 2 < len && hits(seq[from + 1], seq[from + 2]))
        }
        MoveKind::Swap => {
            let from = cand.from;
            let to = cand.to;
            if from >= len || to >= len || from + 1 >= to {
                return false;
            }
            (from > 0 && hits(seq[from - 1], seq[from]))
                || hits(seq[from], seq[from + 1])
                || hits(seq[to - 1], seq[to])
                || (to + 1 < len && hits(seq[to], seq[to + 1]))
        }
    }
}

fn protect_recent_created_arcs(
    before_seq: &[usize],
    after_seq: &[usize],
    machine: usize,
    tenure: usize,
    step: usize,
    tabu_keys: &mut [u64],
    tabu_until: &mut [usize],
    tabu_pos: &mut usize,
    old_arcs: &mut Vec<u64>,
    new_arcs: &mut Vec<u64>,
) {
    if tabu_keys.is_empty() {
        return;
    }
    collect_machine_arcs(before_seq, machine, old_arcs);
    collect_machine_arcs(after_seq, machine, new_arcs);
    for &key in new_arcs.iter() {
        if old_arcs.iter().any(|&k2| k2 == key) {
            continue;
        }
        let idx = *tabu_pos % tabu_keys.len();
        tabu_keys[idx] = key;
        tabu_until[idx] = step.saturating_add(tenure).saturating_add(1);
        *tabu_pos = idx + 1;
    }
}

#[inline]
fn apply_insert(seq: &mut [usize], from: usize, to_after_removal: usize) -> usize {
    let len = seq.len();
    if len == 0 || from >= len {
        return from.min(len.saturating_sub(1));
    }
    let t = to_after_removal.min(len - 1);
    if t < from {
        seq[t..=from].rotate_right(1);
    } else if t > from {
        seq[from..=t].rotate_left(1);
    }
    t
}

fn apply_move(
    ds: &mut DisjSchedule,
    buf: &mut EvalBuf,
    indeg_base: &mut [u16],
    c: &MoveCand,
) -> Option<(usize, usize, usize)> {
    let m = c.machine;
    if m >= ds.num_machines {
        return None;
    }
    let seq = &mut ds.machine_seq[m];
    let len = seq.len();
    let head0 = seq.first().copied().unwrap_or(NONE);
    let (lo, hi, back) = match c.kind {
        MoveKind::Insert => {
            if c.from >= len {
                return None;
            }
            let new_idx = apply_insert(seq, c.from, c.to);
            (new_idx.min(c.from), new_idx.max(c.from), new_idx)
        }
        MoveKind::AdjacentSwap => {
            if c.from + 1 >= len {
                return None;
            }
            seq.swap(c.from, c.from + 1);
            (c.from, c.from + 1, 0)
        }
        MoveKind::Swap => {
            if c.from >= len || c.to >= len || c.from + 1 >= c.to {
                return None;
            }
            seq.swap(c.from, c.to);
            (c.from, c.to, 0)
        }
    };
    patch_eval_machine_state_window(ds, buf, indeg_base, m, lo, hi, head0);
    Some((lo, hi, back))
}

fn undo_move(
    ds: &mut DisjSchedule,
    buf: &mut EvalBuf,
    indeg_base: &mut [u16],
    c: &MoveCand,
    applied: (usize, usize, usize),
) {
    let m = c.machine;
    let (lo, hi, back) = applied;
    let seq = &mut ds.machine_seq[m];
    let head1 = seq.first().copied().unwrap_or(NONE);
    match c.kind {
        MoveKind::Insert => {
            apply_insert(seq, back, c.from);
        }
        MoveKind::AdjacentSwap => seq.swap(c.from, c.from + 1),
        MoveKind::Swap => seq.swap(c.from, c.to),
    }
    patch_eval_machine_state_window(ds, buf, indeg_base, m, lo, hi, head1);
}

#[inline]
fn push_top_k_by<T, K: PartialOrd>(top: &mut Vec<T>, c: T, k: usize, key: impl Fn(&T) -> K) {
    if k == 0 {
        return;
    }
    let kc = key(&c);
    let mut pos = top.len();
    while pos > 0 && key(&top[pos - 1]) < kc {
        pos -= 1;
    }
    if pos >= k {
        return;
    }
    top.insert(pos, c);
    if top.len() > k {
        top.pop();
    }
}

fn descent_phase(
    ds: &mut DisjSchedule,
    buf: &mut EvalBuf,
    crit: &mut [bool],
    cur_eval: &mut (u32, usize),
    max_iters: usize,
    prescreen_k: usize,
) -> bool {
    let mut cur_mk = cur_eval.0;
    let mut best_seen = cur_mk;
    let mut improved = false;
    let mut aspiration: u32 = 0;

    let hlen = max_iters.max(1);
    let mut delta_hist: Vec<u32> = vec![0u32; hlen];
    let mut delta_sorted: Vec<u32> = Vec::with_capacity(hlen);
    let mut dhpos: usize = 0;
    let mut dhfill: usize = 0;

    let mut tenure = 2usize;
    let tabu_cap = 48usize;
    let mut tabu_keys: Vec<u64> = vec![0u64; tabu_cap];
    let mut tabu_until: Vec<usize> = vec![0usize; tabu_cap];
    let mut tabu_pos: usize = 0;
    let mut arc_old: Vec<u64> = Vec::new();
    let mut arc_new: Vec<u64> = Vec::new();
    let n = ds.n;
    let mut chain: Vec<usize> = Vec::with_capacity(n);
    let mut crit_tail = vec![0u32; n];
    let mut crit_rank = vec![NONE; n];
    let mut machine_pos = vec![NONE; n];
    let mut crit_blocks: Vec<(usize, usize, usize)> = Vec::new();
    let mut indeg_base = vec![0u16; n];
    let mut seen_moves: Vec<(MoveKind, usize, usize, usize)> = Vec::with_capacity(64);
    rebuild_eval_machine_state_into(ds, &mut buf.machine_succ, &mut indeg_base, &ds.indeg_job);
    // Static tails for the early cut of trial moves (job arcs never change here).
    let mut jtail = vec![0u32; n + 1];
    for u in (0..n).rev() {
        let js = ds.job_succ[u];
        if js < n {
            jtail[u] = ds.node_pt[js].saturating_add(jtail[js]);
        }
    }
    let mut suf_sum = vec![0u32; n + 1];
    let mut suf_min = vec![u32::MAX; n + 1];
    let mut tt = vec![0u32; n + 1];
    tail_bounds_all(ds, &jtail, &mut suf_sum, &mut suf_min, &mut tt);
    // Trial results on the current schedule: (move, makespan or u32::MAX when cut, bound).
    const MEMO_CAP: usize = 192;
    let mut memo: Vec<((MoveKind, usize, usize, usize), u32, u32)> = Vec::with_capacity(MEMO_CAP);

    let mut recent_makespans: Vec<u32> = vec![0u32; 50];
    let mut recent_fill: usize = 0;
    let mut recent_idx: usize = 0;
    let mut non_improving_count: usize = 0;

    for iter_ix in 0..max_iters {
        mark_critical(buf, cur_eval.1, crit);

        chain.clear();
        let mut z = cur_eval.1;
        while z != NONE {
            chain.push(z);
            z = buf.best_pred[z];
        }
        chain.reverse();

        crit_tail.fill(0);
        crit_rank.fill(NONE);
        let mut carry = 0u32;
        for idx in (0..chain.len()).rev() {
            let v = chain[idx];
            carry = ds.node_pt[v].saturating_add(carry);
            crit_tail[v] = carry;
            crit_rank[v] = idx;
        }

        machine_pos.fill(NONE);
        crit_blocks.clear();
        for m in 0..ds.num_machines {
            let seq = &ds.machine_seq[m];
            let len = seq.len();
            let mut i = 0usize;
            while i < len {
                let a = seq[i];
                machine_pos[a] = i;
                if !crit[a] {
                    i += 1;
                    continue;
                }
                let bstart = i;
                let mut bend = i;
                while bend + 1 < len {
                    let y = seq[bend + 1];
                    machine_pos[y] = bend + 1;
                    if !crit[y] {
                        break;
                    }
                    let x = seq[bend];
                    if buf.start[y] != buf.start[x].saturating_add(ds.node_pt[x]) {
                        break;
                    }
                    bend += 1;
                }
                if bend > bstart {
                    crit_blocks.push((m, bstart, bend));
                }
                i = bend + 1;
            }
        }

        let cycle_detected =
            recent_fill > 0 && recent_makespans[..recent_fill].iter().any(|&x| x == cur_mk);
        if cycle_detected {
            tenure = 12;
        }

        let op_surrogate = |u: usize| -> u64 {
            let st = buf.start[u];
            let ptu = ds.node_pt[u];
            let end_u = st.saturating_add(ptu);
            let js = ds.job_succ[u];
            let ms = buf.machine_succ[u];
            let job_prev = if ds.node_op[u] > 0 { u - 1 } else { NONE };
            let m = ds.node_machine[u];
            let pos = machine_pos[u];
            let mach_prev = if pos > 0 && pos != NONE {
                ds.machine_seq[m][pos - 1]
            } else {
                NONE
            };
            let mach_next = if pos != NONE && pos + 1 < ds.machine_seq[m].len() {
                ds.machine_seq[m][pos + 1]
            } else {
                NONE
            };
            let gap_before = |p: usize| -> u32 {
                if p == NONE {
                    0
                } else {
                    st.saturating_sub(buf.start[p].saturating_add(ds.node_pt[p]))
                }
            };
            let gap_after = |v: usize| -> u32 {
                if v == NONE {
                    0
                } else {
                    buf.start[v].saturating_sub(end_u)
                }
            };
            let tight_before = |p: usize| -> u64 {
                if p == NONE {
                    0
                } else {
                    ds.node_pt[p].saturating_sub(gap_before(p).min(ds.node_pt[p])) as u64
                }
            };
            let tight_after = |v: usize| -> u64 {
                if v == NONE {
                    0
                } else {
                    ds.node_pt[v].saturating_sub(gap_after(v).min(ds.node_pt[v])) as u64
                }
            };
            let down_job = if js != NONE {
                ds.node_pt[js].saturating_add(gap_after(js))
            } else {
                0
            };
            let down_mach = if ms != NONE {
                ds.node_pt[ms].saturating_add(gap_after(ms))
            } else {
                0
            };
            let head_tail = if crit_tail[u] > 0 {
                crit_tail[u]
            } else {
                ptu.saturating_add(down_job.max(down_mach))
            };
            let near_chain = (job_prev != NONE && crit[job_prev])
                || (js != NONE && crit[js])
                || (mach_prev != NONE && crit[mach_prev])
                || (mach_next != NONE && crit[mach_next]);
            (end_u as u64) * 7
                + (ptu as u64) * 9
                + (head_tail as u64) * 11
                + tight_before(job_prev) * 3
                + tight_before(mach_prev) * 5
                + tight_after(js) * 4
                + tight_after(ms) * 6
                + if crit[u] {
                    (ptu as u64) * 3 + (head_tail as u64) * 2
                } else {
                    0
                }
                + if near_chain { (ptu as u64) * 2 } else { 0 }
        };

        let pair_surrogate = |u: usize, v: usize| -> u32 {
            let mut s = op_surrogate(u).saturating_add(op_surrogate(v));
            if crit[u] && crit[v] {
                s = s.saturating_add((ds.node_pt[u] as u64 + ds.node_pt[v] as u64) * 6);
            }
            let ru = crit_rank[u];
            let rv = crit_rank[v];
            if ru != NONE && rv != NONE {
                let dist = ru.max(rv) - ru.min(rv);
                s = s.saturating_add((chain.len().saturating_sub(dist) as u64) * 3);
            }
            s.min(u32::MAX as u64) as u32
        };

        let mut cands: Vec<MoveCand> = Vec::with_capacity(prescreen_k.min(64));
        seen_moves.clear();
        for &(m, bstart, bend) in &crit_blocks {
            let seq = &ds.machine_seq[m];
            let max_shift = bend - bstart;
            for &sh in &[1usize, 2, max_shift] {
                if sh == 0 || sh > max_shift {
                    continue;
                }
                let to_after = bstart + sh;
                if bstart < seq.len() && to_after <= seq.len() {
                    let tgt_idx = to_after.min(seq.len() - 1);
                    let score = pair_surrogate(seq[bstart], seq[tgt_idx]);
                    push_top_k_by(
                        &mut cands,
                        MoveCand {
                            kind: MoveKind::Insert,
                            machine: m,
                            from: bstart,
                            to: to_after,
                            score,
                        },
                        prescreen_k,
                        |c| c.score,
                    );
                }
                let to_after2 = bend - sh;
                let tgt_idx2 = to_after2.min(seq.len().saturating_sub(1));
                let score = pair_surrogate(seq[bend], seq[tgt_idx2]);
                push_top_k_by(
                    &mut cands,
                    MoveCand {
                        kind: MoveKind::Insert,
                        machine: m,
                        from: bend,
                        to: to_after2,
                        score,
                    },
                    prescreen_k,
                    |c| c.score,
                );
            }
            if bstart > 0 {
                let score = pair_surrogate(seq[bstart - 1], seq[bstart]);
                push_top_k_by(
                    &mut cands,
                    MoveCand {
                        kind: MoveKind::AdjacentSwap,
                        machine: m,
                        from: bstart - 1,
                        to: 0,
                        score,
                    },
                    prescreen_k,
                    |c| c.score,
                );
            }
            if bend + 1 < seq.len() {
                let score = pair_surrogate(seq[bend], seq[bend + 1]);
                push_top_k_by(
                    &mut cands,
                    MoveCand {
                        kind: MoveKind::AdjacentSwap,
                        machine: m,
                        from: bend,
                        to: 0,
                        score,
                    },
                    prescreen_k,
                    |c| c.score,
                );
            }
            let mid = (bstart + bend) / 2;
            let mut push_swap = |i1: usize, i2: usize| {
                let (lo, hi) = if i1 < i2 { (i1, i2) } else { (i2, i1) };
                if lo + 1 >= hi {
                    return;
                }
                let score = pair_surrogate(seq[lo], seq[hi]);
                push_top_k_by(
                    &mut cands,
                    MoveCand {
                        kind: MoveKind::Swap,
                        machine: m,
                        from: lo,
                        to: hi,
                        score,
                    },
                    prescreen_k,
                    |c| c.score,
                );
            };
            push_swap(bstart, bend);
            push_swap(bstart, mid);
            push_swap(mid, bend);
        }

        if cands.is_empty() {
            break;
        }

        let mut best_cand: Option<MoveCand> = None;
        let mut best_mk = u32::MAX;
        for cand in &cands {
            let key = (cand.kind, cand.machine, cand.from, cand.to);
            if seen_moves.iter().any(|&k| k == key) {
                continue;
            }
            seen_moves.push(key);
            let cand_tabu = move_hits_recent_arc(ds, cand, &tabu_keys, &tabu_until, iter_ix);
            // The schedule has not changed since this move was last evaluated: reuse the
            // result when it decides the same thing under the current bound.
            let known = memo.iter().find(|e| e.0 == key).map(|e| (e.1, e.2));
            let reuse = match known {
                Some((v, _)) if v != u32::MAX => Some(if v < best_mk { Some(v) } else { None }),
                Some((_, b0)) if b0 >= best_mk => Some(None),
                _ => None,
            };
            let res = if let Some(r) = reuse {
                r
            } else {
                let Some(applied) = apply_move(ds, buf, &mut indeg_base, cand) else {
                    continue;
                };
                let (wlo, whi, _) = applied;
                tail_bounds_window(ds, cand.machine, wlo, whi, &jtail, &suf_sum, &suf_min, &mut tt);
                let r = eval_disj_trial_lb(ds, buf, &indeg_base, best_mk, &tt);
                undo_move(ds, buf, &mut indeg_base, cand, applied);
                tail_bounds_window(ds, cand.machine, wlo, whi, &jtail, &suf_sum, &suf_min, &mut tt);
                let entry = (key, r.unwrap_or(u32::MAX), best_mk);
                if let Some(e) = memo.iter_mut().find(|e| e.0 == key) {
                    *e = entry;
                } else if memo.len() < MEMO_CAP {
                    memo.push(entry);
                }
                r
            };
            if let Some(mk2) = res {
                if mk2 < best_mk && (!cand_tabu || mk2 < best_seen.saturating_add(aspiration)) {
                    best_mk = mk2;
                    best_cand = Some(*cand);
                }
            }
        }

        let Some(bc) = best_cand else { break };
        let prev_mk = cur_mk;

        let d = if best_mk > best_seen {
            best_mk - best_seen
        } else {
            best_seen - best_mk
        };
        if dhfill < hlen {
            delta_hist[dhpos] = d;
            let pos = delta_sorted.binary_search(&d).unwrap_or_else(|p| p);
            delta_sorted.insert(pos, d);
            dhfill += 1;
        } else {
            let old = delta_hist[dhpos];
            if let Ok(pos) = delta_sorted.binary_search(&old) {
                delta_sorted.remove(pos);
            }
            delta_hist[dhpos] = d;
            let pos = delta_sorted.binary_search(&d).unwrap_or_else(|p| p);
            delta_sorted.insert(pos, d);
        }
        dhpos += 1;
        if dhpos >= hlen {
            dhpos = 0;
        }
        let band = if dhfill == 0 {
            0
        } else {
            delta_sorted[dhfill >> 1]
        };
        let rrt_limit = best_seen.saturating_add(band);

        let mut accepted = false;
        let mut global_improved = false;
        let m = bc.machine;
        let before_seq = ds.machine_seq[m].clone();
        if let Some(applied) = apply_move(ds, buf, &mut indeg_base, &bc) {
            let mut keep = false;
            if let Some(next_eval) = eval_disj_stateful(ds, buf, &indeg_base) {
                let next_mk = next_eval.0;
                if next_mk < prev_mk || next_mk <= rrt_limit {
                    *cur_eval = next_eval;
                    cur_mk = next_mk;
                    if next_mk < prev_mk {
                        improved = true;
                    }
                    if next_mk < best_seen {
                        best_seen = next_mk;
                        global_improved = true;
                    }
                    protect_recent_created_arcs(
                        &before_seq,
                        &ds.machine_seq[m],
                        m,
                        tenure,
                        iter_ix,
                        &mut tabu_keys,
                        &mut tabu_until,
                        &mut tabu_pos,
                        &mut arc_old,
                        &mut arc_new,
                    );
                    accepted = true;
                    keep = true;
                }
            }
            if !keep {
                undo_move(ds, buf, &mut indeg_base, &bc, applied);
            } else {
                tail_bounds_all(ds, &jtail, &mut suf_sum, &mut suf_min, &mut tt);
                memo.clear();
            }
        }

        if !accepted {
            aspiration = (aspiration + 1).min(5);
        } else {
            aspiration = 0;
            if global_improved {
                tenure = 2;
                non_improving_count = 0;
            } else {
                non_improving_count += 1;
                tenure = (2 + non_improving_count).min(12);
            }
            if recent_fill < recent_makespans.len() {
                recent_makespans[recent_fill] = cur_mk;
                recent_fill += 1;
            } else {
                recent_makespans[recent_idx] = cur_mk;
                recent_idx = (recent_idx + 1) % recent_makespans.len();
            }
        }
    }
    improved
}

fn critical_block_local_search(
    pre: &Pre,
    seed: &[u8; 32],
    base_sol: &Solution,
    perturb_cycles: usize,
    behind_cap: u32,
    idle_cycles: usize,
) -> Result<Option<(Solution, u32)>> {
    const MAX_ITERS: usize = 28;
    const PRESCREEN_K: usize = 48;
    let mut ds = build_disj_from_solution(pre, base_sol)?;
    let mut buf = EvalBuf::new(ds.n);
    let mut crit = vec![false; ds.n];
    let mut cur_eval = match eval_disj(&ds, &mut buf) {
        Some(x) => x,
        None => return Ok(None),
    };
    let initial_mk = cur_eval.0;
    descent_phase(
        &mut ds,
        &mut buf,
        &mut crit,
        &mut cur_eval,
        MAX_ITERS,
        PRESCREEN_K,
    );
    let Some((mk_after, _)) = eval_disj(&ds, &mut buf) else {
        return Ok(None);
    };
    let mut global_best_mk = mk_after;
    let mut global_best_ds = ds.clone();
    let mut pseed: u64 = (seed[0] as u64).wrapping_mul(0x9E3779B97F4A7C15)
        ^ (initial_mk as u64).wrapping_shl(16)
        ^ (ds.n as u64);
    let mut blocks: Vec<(usize, usize, usize)> = Vec::new();
    // Perturbed schedules already descended from in this call. The descent is
    // deterministic, so a repeated start gives a result that is already counted.
    let mut seen_starts: Vec<Vec<Vec<usize>>> = Vec::with_capacity(perturb_cycles);
    let mut idle = 0usize;
    for _ in 0..perturb_cycles {
        // Stop after `idle_cycles` cycles in a row without a better schedule.
        if idle >= idle_cycles {
            break;
        }
        // Far behind the run's best schedule: more cycles of this search do not catch up.
        if global_best_mk > behind_cap {
            break;
        }
        idle += 1;
        ds = global_best_ds.clone();
        let Some((_, mk_node)) = eval_disj(&ds, &mut buf) else {
            break;
        };
        mark_critical(&buf, mk_node, &mut crit);
        blocks.clear();
        for m in 0..ds.num_machines {
            let seq = &ds.machine_seq[m];
            if seq.len() <= 1 {
                continue;
            }
            let mut i = 0usize;
            while i < seq.len() {
                if !crit[seq[i]] {
                    i += 1;
                    continue;
                }
                let bstart = i;
                let mut bend = i;
                while bend + 1 < seq.len() {
                    let x = seq[bend];
                    let y = seq[bend + 1];
                    if !crit[y] || buf.start[y] != buf.start[x].saturating_add(ds.node_pt[x]) {
                        break;
                    }
                    bend += 1;
                }
                if bend > bstart {
                    blocks.push((m, bstart, bend));
                }
                i = bend + 1;
            }
        }
        if blocks.is_empty() {
            break;
        }
        for _ in 0..2 {
            pseed ^= pseed.wrapping_shl(13);
            pseed ^= pseed.wrapping_shr(7);
            pseed ^= pseed.wrapping_shl(17);
            let (m, bstart, bend) = blocks[(pseed as usize) % blocks.len()];
            let block_len = bend - bstart;
            if block_len == 0 {
                continue;
            }
            pseed ^= pseed.wrapping_shl(13);
            pseed ^= pseed.wrapping_shr(7);
            pseed ^= pseed.wrapping_shl(17);
            let swap_pos = bstart + ((pseed as usize) % block_len);
            if swap_pos + 1 < ds.machine_seq[m].len() {
                ds.machine_seq[m].swap(swap_pos, swap_pos + 1);
            }
        }
        if seen_starts.iter().any(|seq| *seq == ds.machine_seq) {
            continue;
        }
        seen_starts.push(ds.machine_seq.clone());
        match eval_disj(&ds, &mut buf) {
            Some(x) => cur_eval = x,
            None => continue,
        }
        descent_phase(
            &mut ds,
            &mut buf,
            &mut crit,
            &mut cur_eval,
            MAX_ITERS,
            PRESCREEN_K,
        );
        if let Some((mk_now, _)) = eval_disj(&ds, &mut buf) {
            if mk_now < global_best_mk {
                global_best_mk = mk_now;
                global_best_ds = ds.clone();
                idle = 0;
            }
        }
    }
    if global_best_mk >= initial_mk {
        return Ok(None);
    }
    ds = global_best_ds;
    let Some((mk_final, _)) = eval_disj(&ds, &mut buf) else {
        return Ok(None);
    };
    Ok(Some((disj_to_solution(pre, &ds, &buf.start), mk_final)))
}

fn reentrant_makespan(seq: &[usize], route: &[usize], pt: &[Vec<u32>], mready: &mut [u32]) -> u32 {
    mready.fill(0);
    let mut mk = 0u32;
    for &j in seq {
        let row = &pt[j];
        let mut prev = 0u32;
        for (op_idx, &m) in route.iter().enumerate() {
            let end = prev.max(mready[m]).saturating_add(row[op_idx]);
            mready[m] = end;
            prev = end;
        }
        mk = mk.max(prev);
    }
    mk
}

fn johnson_order_from_ab(a: &[u32], b: &[u32]) -> Vec<usize> {
    let n = a.len().min(b.len());
    let mut front: Vec<(u32, usize)> = Vec::with_capacity(n);
    let mut back: Vec<(u32, usize)> = Vec::with_capacity(n);
    for j in 0..n {
        if a[j] <= b[j] {
            front.push((a[j], j));
        } else {
            back.push((b[j], j));
        }
    }
    front.sort_unstable_by(|x, y| x.0.cmp(&y.0).then_with(|| x.1.cmp(&y.1)));
    back.sort_unstable_by(|x, y| y.0.cmp(&x.0).then_with(|| x.1.cmp(&y.1)));
    front.iter().chain(back.iter()).map(|&(_, j)| j).collect()
}

fn palmer_order(pt: &[Vec<u32>]) -> Vec<usize> {
    let n = pt.len();
    let m = pt.first().map(|r| r.len()).unwrap_or(0);
    if m == 0 {
        return (0..n).collect();
    }
    let mm = m as i64;
    let mut jobs: Vec<(i64, usize)> = Vec::with_capacity(n);
    for j in 0..n {
        let mut s: i64 = 0;
        for k in 0..m {
            s += (mm - 2 * (k as i64) - 1) * (pt[j][k] as i64);
        }
        jobs.push((s, j));
    }
    jobs.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    jobs.into_iter().map(|x| x.1).collect()
}

fn cds_orders(pt: &[Vec<u32>]) -> Vec<Vec<usize>> {
    let n = pt.len();
    if n == 0 {
        return vec![];
    }
    let m = pt[0].len();
    if m <= 1 {
        return vec![(0..n).collect()];
    }
    let mut totals = vec![0u32; n];
    let mut prefix = vec![vec![0u32; m + 1]; n];
    for j in 0..n {
        let mut s = 0u32;
        for k in 0..m {
            s = s.saturating_add(pt[j][k]);
            prefix[j][k + 1] = s;
        }
        totals[j] = s;
    }
    let mut res: Vec<Vec<usize>> = Vec::with_capacity(m - 1);
    let mut a = vec![0u32; n];
    let mut b = vec![0u32; n];
    for k in 1..m {
        for j in 0..n {
            a[j] = prefix[j][k];
            b[j] = totals[j].saturating_sub(prefix[j][k]);
        }
        res.push(johnson_order_from_ab(&a, &b));
    }
    res
}

fn route_is_unique(route: &[usize], num_machines: usize) -> bool {
    if route.is_empty() {
        return false;
    }
    let mut seen = vec![false; num_machines.max(1)];
    for &m in route {
        if m >= seen.len() || seen[m] {
            return false;
        }
        seen[m] = true;
    }
    true
}

#[derive(Default)]
struct PermInsBuf {
    f: Vec<u32>,
    b: Vec<u32>,
    e: Vec<u32>,
    comp: Vec<u32>,
}

impl PermInsBuf {
    fn ensure(&mut self, len: usize, m: usize) {
        let need = (len + 1) * m;
        if self.f.len() < need {
            self.f.resize(need, 0);
        }
        if self.b.len() < need {
            self.b.resize(need, 0);
        }
        if self.e.len() < m {
            self.e.resize(m, 0);
        }
        if self.comp.len() < m {
            self.comp.resize(m, 0);
        }
    }
}

fn perm_best_insert_pos(
    seq: &[usize],
    job: usize,
    pt: &[Vec<u32>],
    m: usize,
    buf: &mut PermInsBuf,
) -> (usize, u32) {
    let l = seq.len();
    if m == 0 {
        return (0, 0);
    }
    buf.ensure(l, m);
    let f = &mut buf.f;
    let b = &mut buf.b;
    let e = &mut buf.e;
    for k in 0..m {
        f[k] = 0;
    }
    for t in 1..=l {
        let row = &pt[seq[t - 1]];
        let base = t * m;
        let prev = (t - 1) * m;
        f[base] = f[prev].saturating_add(row[0]);
        for k in 1..m {
            f[base + k] = f[base + k - 1].max(f[prev + k]).saturating_add(row[k]);
        }
    }
    let base_l = l * m;
    for k in 0..m {
        b[base_l + k] = 0;
    }
    for t in (0..l).rev() {
        let row = &pt[seq[t]];
        let base = t * m;
        let next = (t + 1) * m;
        b[base + (m - 1)] = b[next + (m - 1)].saturating_add(row[m - 1]);
        for k in (0..m - 1).rev() {
            b[base + k] = b[base + k + 1].max(b[next + k]).saturating_add(row[k]);
        }
    }
    let prow = &pt[job];
    let mut best_pos = 0usize;
    let mut best_mk = u32::MAX;
    for pos in 0..=l {
        let fb = pos * m;
        e[0] = f[fb].saturating_add(prow[0]);
        for k in 1..m {
            e[k] = e[k - 1].max(f[fb + k]).saturating_add(prow[k]);
        }
        let mut mk = 0u32;
        for k in 0..m {
            mk = mk.max(e[k].saturating_add(b[fb + k]));
        }
        if mk < best_mk {
            best_mk = mk;
            best_pos = pos;
        }
    }
    (best_pos, best_mk)
}

fn neh_build_perm(order: &[usize], pt: &[Vec<u32>], m: usize, buf: &mut PermInsBuf) -> Vec<usize> {
    let mut seq: Vec<usize> = Vec::with_capacity(order.len());
    for &j in order {
        if seq.is_empty() {
            seq.push(j);
            continue;
        }
        let (pos, _) = perm_best_insert_pos(&seq, j, pt, m, buf);
        seq.insert(pos, j);
    }
    seq
}

fn improve_perm_seq(seq: &mut Vec<usize>, pt: &[Vec<u32>], rounds: usize, buf: &mut PermInsBuf) {
    let m = pt.first().map(|r| r.len()).unwrap_or(0);
    if seq.len() <= 2 || m == 0 {
        return;
    }
    buf.ensure(seq.len(), m);
    let mut cur_mk = flow_makespan(seq, pt, &mut buf.comp[..m]);
    for _ in 0..rounds {
        let mut improved_any = false;
        for i0 in 0..seq.len() {
            let job = seq.remove(i0);
            let (pos, mk) = perm_best_insert_pos(seq, job, pt, m, buf);
            seq.insert(pos, job);
            if mk < cur_mk {
                cur_mk = mk;
                improved_any = true;
            }
        }
        if !improved_any {
            break;
        }
    }
}

#[derive(Default)]
struct ReentrantInsBuf {
    f: Vec<u32>,
    b: Vec<u32>,
    e: Vec<u32>,
    first_r: Vec<usize>,
    last_r: Vec<usize>,
    arcs: Vec<(usize, usize)>,
    fcol: Vec<usize>,
    bcol: Vec<usize>,
    r_len: usize,
}

impl ReentrantInsBuf {
    fn set_route(&mut self, route: &[usize], num_machines: usize) {
        let r_len = route.len();
        self.r_len = r_len;
        let nm = num_machines.max(route.iter().copied().max().map_or(0, |x| x + 1));
        self.first_r.clear();
        self.first_r.resize(nm, usize::MAX);
        self.last_r.clear();
        self.last_r.resize(nm, usize::MAX);
        for (r, &m) in route.iter().enumerate() {
            if self.first_r[m] == usize::MAX {
                self.first_r[m] = r;
            }
            self.last_r[m] = r;
        }
        self.arcs.clear();
        for (r, &m) in route.iter().enumerate() {
            if self.last_r[m] == r {
                self.arcs.push((r, self.first_r[m]));
            }
        }
        self.fcol.clear();
        self.bcol.clear();
        for (r, &m) in route.iter().enumerate() {
            self.fcol.push(if self.first_r[m] == r {
                self.last_r[m].min(r_len)
            } else {
                r_len
            });
            self.bcol.push(if self.last_r[m] == r {
                self.first_r[m].min(r_len)
            } else {
                r_len
            });
        }
        self.e.clear();
        self.e.resize(r_len, 0);
    }

    fn rebuild(&mut self, seq: &[usize], pt: &[Vec<u32>]) {
        let l = seq.len();
        let r_len = self.r_len.min(1usize << 40);
        let w = r_len + 1;
        let sz = (l + 1) * w;
        self.f.clear();
        self.f.resize(sz, 0);
        self.b.clear();
        self.b.resize(sz, 0);
        let fcol = &self.fcol[..r_len];
        let bcol = &self.bcol[..r_len];
        for t in 0..l {
            let row = &pt[seq[t]][..r_len];
            let (prv, cur) = self.f.split_at_mut((t + 1) * w);
            let prv = &prv[t * w..(t + 1) * w];
            let cur = &mut cur[..w];
            let mut prev_end = 0u32;
            for r in 0..r_len {
                let st = prev_end.max(prv[fcol[r].min(r_len)]);
                prev_end = st.saturating_add(row[r]);
                cur[r] = prev_end;
            }
        }
        for t in (0..l).rev() {
            let row = &pt[seq[t]][..r_len];
            let (cur, nxt) = self.b.split_at_mut((t + 1) * w);
            let cur = &mut cur[t * w..(t + 1) * w];
            let nxt = &nxt[..w];
            let mut next_tail = 0u32;
            for r in (0..r_len).rev() {
                let v = next_tail.max(nxt[bcol[r].min(r_len)]);
                next_tail = v.saturating_add(row[r]);
                cur[r] = next_tail;
            }
        }
    }

    #[inline]
    fn makespan_at(&mut self, job: usize, pos: usize, pt: &[Vec<u32>]) -> u32 {
        let r_len = self.r_len.min(1usize << 40);
        let w = r_len + 1;
        let base = pos * w;
        let row = &pt[job][..r_len];
        let fcol = &self.fcol[..r_len];
        let prv = &self.f[base..base + w];
        let bnx = &self.b[base..base + w];
        let e = &mut self.e[..r_len];
        let mut prev_end = 0u32;
        for r in 0..r_len {
            let st = prev_end.max(prv[fcol[r].min(r_len)]);
            prev_end = st.saturating_add(row[r]);
            e[r] = prev_end;
        }
        let mut mk = 0u32;
        for &(lr, fr) in self.arcs.iter() {
            mk = mk.max(e[lr.min(r_len - 1)].saturating_add(bnx[fr.min(r_len)]));
        }
        mk
    }

    fn best_insert(&mut self, job: usize, seq_len: usize, pt: &[Vec<u32>]) -> (usize, u32) {
        let mut best_mk = u32::MAX;
        let mut best_pos = 0usize;
        for pos in 0..=seq_len {
            let mk = self.makespan_at(job, pos, pt);
            if mk < best_mk {
                best_mk = mk;
                best_pos = pos;
            }
        }
        (best_pos, best_mk)
    }
}

fn neh_build_reentrant(order: &[usize], pt: &[Vec<u32>], buf: &mut ReentrantInsBuf) -> Vec<usize> {
    let mut seq: Vec<usize> = Vec::with_capacity(order.len());
    for &j in order {
        if seq.is_empty() {
            seq.push(j);
            continue;
        }
        buf.rebuild(&seq, pt);
        let (pos, _) = buf.best_insert(j, seq.len(), pt);
        seq.insert(pos, j);
    }
    seq
}

fn improve_reentrant_seq(
    seq: &mut Vec<usize>,
    route: &[usize],
    pt: &[Vec<u32>],
    mready: &mut [u32],
    buf: &mut ReentrantInsBuf,
) {
    if seq.len() <= 2 || route.is_empty() {
        return;
    }
    let mut cur_mk = reentrant_makespan(seq, route, pt, mready);
    for _ in 0..8usize {
        let mut improved_any = false;
        for i0 in 0..seq.len() {
            let j = seq.remove(i0);
            buf.rebuild(seq, pt);
            let (pos, mk) = buf.best_insert(j, seq.len(), pt);
            seq.insert(pos, j);
            if mk < cur_mk {
                cur_mk = mk;
                improved_any = true;
            }
        }
        if !improved_any {
            break;
        }
    }
}

fn build_perm_solution_from_seq(
    seq: &[usize],
    route: &[usize],
    pt: &[Vec<u32>],
    num_jobs: usize,
    num_machines: usize,
) -> Solution {
    let mut job_schedule: Vec<Vec<(usize, u32)>> = vec![Vec::with_capacity(route.len()); num_jobs];
    let mut machine_ready = vec![0u32; num_machines];
    for &j in seq {
        if j >= num_jobs {
            continue;
        }
        let row = &pt[j];
        let mut prev_end = 0u32;
        for (op_idx, &m) in route.iter().enumerate() {
            if op_idx >= row.len() || m >= num_machines {
                break;
            }
            let st = prev_end.max(machine_ready[m]);
            job_schedule[j].push((m, st));
            let end = st.saturating_add(row[op_idx]);
            machine_ready[m] = end;
            prev_end = end;
        }
    }
    Solution { job_schedule }
}

fn order_from_solution_first_op_start(sol: &Solution, num_jobs: usize) -> Vec<usize> {
    let mut v: Vec<(u32, usize)> = Vec::with_capacity(num_jobs);
    for j in 0..num_jobs {
        if let Some(t) = sol
            .job_schedule
            .get(j)
            .and_then(|ops| ops.first())
            .map(|x| x.1)
        {
            v.push((t, j));
        }
    }
    v.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    let mut seen = vec![false; num_jobs];
    let mut ord: Vec<usize> = Vec::with_capacity(num_jobs);
    for &(_, j) in &v {
        if j < num_jobs && !seen[j] {
            seen[j] = true;
            ord.push(j);
        }
    }
    for j in 0..num_jobs {
        if !seen[j] {
            ord.push(j);
        }
    }
    ord
}

fn neh_best_sequence(
    route: &[usize],
    pt: &[Vec<u32>],
    num_jobs: usize,
    num_machines: usize,
) -> Result<Vec<usize>> {
    let ops = route.len();
    if ops == 0 || pt.len() != num_jobs {
        return Err(anyhow!("Invalid flow data"));
    }
    let mut candidates: Vec<Vec<usize>> = Vec::new();
    {
        let mut jobs: Vec<usize> = (0..num_jobs).collect();
        jobs.sort_unstable_by(|&a, &b| {
            let sa: u32 = pt[a].iter().copied().sum();
            let sb: u32 = pt[b].iter().copied().sum();
            sb.cmp(&sa).then_with(|| a.cmp(&b))
        });
        candidates.push(jobs);
    }
    candidates.push(palmer_order(pt));
    for o in cds_orders(pt) {
        if o.len() == num_jobs {
            candidates.push(o);
        }
    }
    let mut best_seq: Vec<usize> = (0..num_jobs).collect();
    let mut best_mk: u32 = u32::MAX;
    if route_is_unique(route, num_machines) {
        let mut buf = PermInsBuf::default();
        for ord in candidates.iter().filter(|o| o.len() == num_jobs) {
            let mut seq = neh_build_perm(ord, pt, ops, &mut buf);
            improve_perm_seq(&mut seq, pt, 8, &mut buf);
            buf.ensure(seq.len(), ops);
            let mk = flow_makespan(&seq, pt, &mut buf.comp[..ops]);
            if mk < best_mk {
                best_mk = mk;
                best_seq = seq;
            }
        }
    } else {
        let mut buf = ReentrantInsBuf::default();
        buf.set_route(route, num_machines);
        let mut mready = vec![0u32; num_machines];
        for ord in candidates.iter().filter(|o| o.len() == num_jobs) {
            let mut seq = neh_build_reentrant(ord, pt, &mut buf);
            improve_reentrant_seq(&mut seq, route, pt, &mut mready, &mut buf);
            let mk = reentrant_makespan(&seq, route, pt, &mut mready);
            if mk < best_mk {
                best_mk = mk;
                best_seq = seq;
            }
        }
    }
    Ok(best_seq)
}

fn perm_adjacent_swap_polish(
    seq: &mut [usize],
    pt: &[Vec<u32>],
    cur_mk: u32,
    buf: &mut PermInsBuf,
) -> u32 {
    let n = seq.len();
    let m = pt.first().map(|r| r.len()).unwrap_or(0);
    if n <= 1 || m == 0 {
        return cur_mk;
    }
    buf.ensure(n, m);
    let tail = &mut buf.b;
    let base_n = n * m;
    for k in 0..m {
        tail[base_n + k] = 0;
    }
    for t in (0..n).rev() {
        let row = &pt[seq[t]];
        let base = t * m;
        let next = (t + 1) * m;
        tail[base + (m - 1)] = tail[next + (m - 1)].saturating_add(row[m - 1]);
        for k in (0..m - 1).rev() {
            tail[base + k] = tail[base + k + 1]
                .max(tail[next + k])
                .saturating_add(row[k]);
        }
    }
    let prefix = &mut buf.comp[..m];
    let first_after = &mut buf.e[..m];
    let swap_after = &mut buf.f[..m];
    prefix.fill(0);
    let mut best = cur_mk;
    for i in 0..(n - 1) {
        let row_a = &pt[seq[i]];
        let row_b = &pt[seq[i + 1]];
        first_after[0] = prefix[0].saturating_add(row_b[0]);
        for k in 1..m {
            first_after[k] = first_after[k - 1].max(prefix[k]).saturating_add(row_b[k]);
        }
        swap_after[0] = first_after[0].saturating_add(row_a[0]);
        for k in 1..m {
            swap_after[k] = swap_after[k - 1]
                .max(first_after[k])
                .saturating_add(row_a[k]);
        }
        let base = (i + 2) * m;
        let mut mk2 = 0u32;
        for k in 0..m {
            mk2 = mk2.max(swap_after[k].saturating_add(tail[base + k]));
        }
        if mk2 <= best {
            seq.swap(i, i + 1);
            best = mk2;
            prefix.copy_from_slice(first_after);
        } else {
            prefix[0] = prefix[0].saturating_add(row_a[0]);
            for k in 1..m {
                prefix[k] = prefix[k].max(prefix[k - 1]).saturating_add(row_a[k]);
            }
        }
    }
    best
}

fn iterated_greedy_search(
    init: &[usize],
    pt: &[Vec<u32>],
    iters: usize,
    d: usize,
    rng: &mut SmallRng,
) -> Vec<usize> {
    let n = init.len();
    if n <= 2 {
        return init.to_vec();
    }
    let m = pt.first().map(|r| r.len()).unwrap_or(0);
    if m == 0 {
        return init.to_vec();
    }
    let mut buf = PermInsBuf::default();
    buf.ensure(n, m);
    let mut cur = init.to_vec();
    let mut best = cur.clone();
    let mut cur_mk = flow_makespan(&cur, pt, &mut buf.comp[..m]);
    let mut best_mk = cur_mk;
    let mut temp = (cur_mk as f64) * 0.10 + 1.0;
    let dd = d.clamp(2, n.saturating_sub(1));
    let mut idxs: Vec<usize> = Vec::with_capacity(dd);
    let mut removed: Vec<usize> = Vec::with_capacity(dd);
    let mut partial: Vec<usize> = Vec::with_capacity(n);
    let mut remove_mark: Vec<u32> = vec![0u32; n];
    let mut mark_epoch: u32 = 1;
    for _ in 0..iters.max(1) {
        idxs.clear();
        while idxs.len() < dd {
            let x = rng.gen_range(0..n);
            if !idxs.iter().any(|&y| y == x) {
                idxs.push(x);
            }
        }
        idxs.sort_unstable();
        removed.clear();
        partial.clear();
        if mark_epoch == u32::MAX {
            remove_mark.fill(0);
            mark_epoch = 1;
        }
        let epoch = mark_epoch;
        mark_epoch += 1;
        for &ix in &idxs {
            remove_mark[ix] = epoch;
        }
        for &ix in idxs.iter().rev() {
            removed.push(cur[ix]);
        }
        for (pos, &job) in cur.iter().enumerate() {
            if remove_mark[pos] != epoch {
                partial.push(job);
            }
        }
        removed.shuffle(rng);
        for &j in &removed {
            let (pos, _) = perm_best_insert_pos(&partial, j, pt, m, &mut buf);
            partial.insert(pos, j);
        }
        let mut cand_mk = flow_makespan(&partial, pt, &mut buf.comp[..m]);
        if partial.len() >= 2 {
            cand_mk = perm_adjacent_swap_polish(&mut partial, pt, cand_mk, &mut buf);
        }
        if cand_mk < best_mk {
            best_mk = cand_mk;
            best.clear();
            best.extend_from_slice(&partial);
        }
        if cand_mk <= cur_mk {
            cur.clear();
            cur.extend_from_slice(&partial);
            cur_mk = cand_mk;
        } else {
            let delta = (cand_mk - cur_mk) as f64;
            let prob = (-delta / temp).exp();
            if rng.gen::<f64>() < prob {
                cur.clear();
                cur.extend_from_slice(&partial);
                cur_mk = cand_mk;
            }
        }
        temp = (temp * 0.995).max(1.0);
    }
    best
}

#[derive(Clone, Copy)]
struct RankView<'a> {
    rank: &'a [usize],
    stride: usize,
    col_group: &'a [usize],
}

#[cfg(debug_assertions)]
fn schedule_is_valid(pre: &Pre, route: &[usize], js: &[Vec<(usize, u32)>]) -> bool {
    let mut per_machine: Vec<Vec<(u32, u32)>> = vec![Vec::new(); pre.num_machines];
    for job in 0..pre.num_jobs {
        if js[job].len() != pre.job_ops_len[job] {
            return false;
        }
        let product = pre.job_products[job];
        let mut prev_end = 0u32;
        for (op, &(m, st)) in js[job].iter().enumerate() {
            let info = pre.product_ops[product][op];
            if route[op] != m || info.machine != m || st < prev_end {
                return false;
            }
            prev_end = st + info.pt;
            per_machine[m].push((st, prev_end));
        }
    }
    for v in per_machine.iter_mut() {
        v.sort_unstable();
        for i in 1..v.len() {
            if v[i].0 < v[i - 1].1 {
                return false;
            }
        }
    }
    true
}

struct PreparedRanks {
    rk: [u8; 4096],
    cg: [u8; 64],
}

impl PreparedRanks {
    fn new(pre: &Pre, ff: &FlowFast, rank: RankView<'_>) -> Self {
        let n = pre.num_jobs.min(64);
        let stride = rank.stride;
        let mut rk = [0u8; 4096];
        let src = &rank.rank[..n * stride];
        for j in 0..n {
            let row = &src[j * stride..(j + 1) * stride];
            for (g, &v) in row.iter().enumerate() {
                rk[(j << 6) | (g & 63)] = (v & 63) as u8;
            }
        }
        let mut cg = [0u8; 64];
        for (k, &g) in rank.col_group[..ff.r].iter().enumerate() {
            cg[k & 63] = (g & 63) as u8;
        }
        Self { rk, cg }
    }
}

fn rank_fits(pre: &Pre, ff: &FlowFast, rank: RankView<'_>) -> bool {
    let num_jobs = pre.num_jobs;
    let stride = rank.stride;
    (1..=64).contains(&stride)
        && rank.col_group.len() >= ff.r
        && rank.rank.len() >= num_jobs * stride
        && rank.col_group[..ff.r].iter().all(|&g| g < stride)
        && rank.rank[..num_jobs * stride].iter().all(|&v| v < 64)
}

fn strict_run_flat<const BUILD_SOL: bool, const USE_LB: bool>(
    pre: &Pre,
    ff: &FlowFast,
    rank: RankView<'_>,
    bound: u32,
) -> Result<(u32, Vec<Vec<(usize, u32)>>)> {
    let prepared = PreparedRanks::new(pre, ff, rank);
    strict_run_prepared::<BUILD_SOL, USE_LB, 0>(pre, ff, &prepared, bound, &mut [[0u64; WAIT_GROUPS]; WAIT_LEN])
}

fn strict_run_prepared<const BUILD_SOL: bool, const USE_LB: bool, const LANES: usize>(
    pre: &Pre,
    ff: &FlowFast,
    prepared: &PreparedRanks,
    bound: u32,
    waited: &mut [WaitRow; WAIT_LEN],
) -> Result<(u32, Vec<Vec<(usize, u32)>>)> {
    let mut waiting = [[0u64; WAIT_GROUPS]; 64];
    let n = pre.num_jobs.min(64);
    let r = ff.r;
    let route = &ff.route[..64];
    let pt = &ff.pt[..4096];
    let tail_next = &ff.tail_next[..4096];
    let rk = &prepared.rk;
    let cg = &prepared.cg;
    let mut ready = [0u64; 4096];
    let mut ready_ranks = [0u64; 64];
    let mut mach_avail = [0u32; 64];
    mach_avail[DUMMY_MACHINE] = u32::MAX;
    let mut job_next = [0u32; 64];
    let mut rem_load = [0u32; 64];
    if USE_LB {
        rem_load.copy_from_slice(&ff.mload[..64]);
    }
    let mut cal_head = [NONE16; CAL_SLOTS];
    let mut cal_next = [NONE16; 64];
    let mut cal_occ = [0u64; CAL_WORDS];
    let mut job_schedule: Vec<Vec<(usize, u32)>> = if BUILD_SOL {
        pre.job_ops_len
            .iter()
            .map(|&len| Vec::with_capacity(len))
            .collect()
    } else {
        Vec::new()
    };
    let m0 = route[0] & 63;
    for j in 0..n {
        let k = rk[(j << 6) | (cg[0] as usize)] as usize;
        ready[(m0 << 6) | k] |= 1u64 << j;
        ready_ranks[m0] |= 1u64 << k;
        waiting[m0][cg[0] as usize & (WAIT_GROUPS - 1)] |= 1u64 << j;
    }
    let mut touched: u64 = 1u64 << m0;
    let mut remaining = n * r;
    let mut t = 0u32;
    let mut makespan = 0u32;
    let mut over = false;
    let mut cal_sum: u32 = 0;
    loop {
        if touched != 0 {
            loop {
                let m = (touched.trailing_zeros() & 63) as usize;
                touched &= touched.wrapping_sub(1);
                let rks = ready_ranks[m];
                debug_assert!(rks != 0);
                let k = (rks.trailing_zeros() & 63) as usize;
                let wi = (m << 6) | k;
                let w = ready[wi];
                let j = (w.trailing_zeros() & 63) as usize;
                let w2 = w & w.wrapping_sub(1);
                ready[wi] = w2;
                ready_ranks[m] = rks & !(((w2 == 0) as u64) << k);
                let op = job_next[j] as usize;
                let ji = (j << 6) | (op & 63);
                if LANES > 0 {
                    let jg = cg[op & 63] as usize & LANES.wrapping_sub(1) & (WAIT_GROUPS - 1);
                    waiting[m][jg] &= !(1u64 << j);
                    let others = waiting[m];
                    let row = &mut waited[(jg << 6) | j];
                    for q in 0..LANES.min(WAIT_GROUPS) {
                        row[q] |= others[q];
                    }
                }
                let p = pt[ji];
                let end = t.saturating_add(p);
                mach_avail[m] = end;
                if USE_LB {
                    let lb = t
                        .saturating_add(rem_load[m])
                        .max(end.saturating_add(tail_next[ji]));
                    over |= lb >= bound;
                    rem_load[m] = rem_load[m].wrapping_sub(p);
                } else if !BUILD_SOL {
                    over |= end >= bound;
                }
                if BUILD_SOL {
                    job_schedule[j].push((m, t));
                }
                job_next[j] = (op + 1) as u32;
                remaining -= 1;
                makespan = makespan.max(end);
                let slot = (end as usize) & (CAL_SLOTS - 1);
                cal_next[j] = cal_head[slot];
                cal_head[slot] = j as u16;
                cal_occ[slot >> 6] |= 1u64 << (slot & 63);
                cal_sum |= 1u32 << (slot >> 6);
                if touched == 0 {
                    break;
                }
            }
        }
        if over || remaining == 0 {
            break;
        }
        let s0 = ((t as usize) + 1) & (CAL_SLOTS - 1);
        let wi0 = s0 >> 6;
        let w0 = cal_occ[wi0] & (u64::MAX << (s0 & 63));
        let dbl = cal_sum | (cal_sum << 16);
        let wi1 = (wi0 + 1 + ((dbl >> (wi0 + 1)).trailing_zeros() as usize)) & (CAL_WORDS - 1);
        let w1 = cal_occ[wi1];
        let here = w0 != 0;
        let wi = if here { wi0 } else { wi1 };
        let w = if here { w0 } else { w1 };
        debug_assert!(w != 0);
        let slot = (wi << 6) | (w.trailing_zeros() as usize & 63);
        let d = slot.wrapping_sub(t as usize) & (CAL_SLOTS - 1);
        t = t.saturating_add(d as u32);
        let left = w & !(1u64 << (slot & 63));
        cal_occ[wi] = left;
        cal_sum &= !(((left == 0) as u32) << wi);
        let mut j = cal_head[slot];
        cal_head[slot] = NONE16;
        macro_rules! release {
            () => {{
                let jj = (j & 63) as usize;
                let op = job_next[jj] as usize;
                let mf = route[op.wrapping_sub(1) & 63] & 63;
                touched |= ((ready_ranks[mf] != 0) as u64) << mf;
                let m2 = route[op & 63] & 63;
                let k = rk[(jj << 6) | (cg[op & 63] as usize)] as usize;
                ready[(m2 << 6) | k] |= 1u64 << jj;
                ready_ranks[m2] |= 1u64 << k;
                if LANES > 0 {
                    waiting[m2][cg[op & 63] as usize & (WAIT_GROUPS - 1)] |= 1u64 << jj;
                }
                touched |= ((mach_avail[m2] <= t) as u64) << m2;
                j = cal_next[jj];
            }};
        }
        release!();
        while j != NONE16 {
            release!();
        }
    }
    if over {
        return Ok((u32::MAX, Vec::new()));
    }
    if remaining != 0 {
        return Err(anyhow!("stalled"));
    }
    #[cfg(debug_assertions)]
    if BUILD_SOL {
        debug_assert!(
            schedule_is_valid(pre, &ff.route[..r], &job_schedule),
            "strict_run_flat built an invalid schedule"
        );
    }
    Ok((makespan, job_schedule))
}

fn strict_run<const BUILD_SOL: bool>(
    pre: &Pre,
    rank: RankView<'_>,
    bound: u32,
) -> Result<(u32, Vec<Vec<(usize, u32)>>)> {
    let ff = pre
        .flow_fast
        .as_ref()
        .ok_or_else(|| anyhow!("no flat tables"))?;
    if !rank_fits(pre, ff, rank) {
        return Err(anyhow!("rank view out of range"));
    }
    if !BUILD_SOL && bound != u32::MAX {
        strict_run_flat::<BUILD_SOL, true>(pre, ff, rank, bound)
    } else {
        strict_run_flat::<BUILD_SOL, false>(pre, ff, rank, bound)
    }
}

/// Per (pass group, job): the jobs, by their own pass group, seen waiting whenever that
/// job was picked.
const WAIT_GROUPS: usize = 4;
/// Recording stops after this many swaps unless 1 in RECORD_MIN_SHARE was neutral.
const RECORD_TRIAL: usize = 2000;
const RECORD_MIN_SHARE: usize = 10;
const WAIT_LEN: usize = WAIT_GROUPS * 64;
type WaitRow = [u64; WAIT_GROUPS];

/// True when swapping the jobs at positions `i` and `j` of group `g` cannot change any
/// pick of the recorded run, so the schedule stays exactly the same. May say false
/// when the schedule would not change; never the reverse.
fn swap_is_neutral(
    orders: &[Vec<usize>],
    waited: &[WaitRow; WAIT_LEN],
    g: usize,
    i: usize,
    j: usize,
) -> bool {
    let (lo, hi) = if i < j { (i, j) } else { (j, i) };
    let first = orders[g][lo];
    let late = orders[g][hi];
    let own = &waited[(g << 6) | (first & 63)];
    for (h, order) in orders.iter().enumerate() {
        let rows = &waited[h << 6..(h << 6) + 64];
        let mut hit = 0u64;
        let mut between = 0u64;
        for &c in &order[lo..=hi] {
            hit |= rows[c & 63][g] >> (late & 63);
            between |= 1u64 << (c & 63);
        }
        if (hit & 1) | (own[h] & between) != 0 {
            return false;
        }
    }
    true
}

/// One pick of a simulated run: at time `t` job `j` starts its next operation, which is in
/// pass group `g`; `others` holds the jobs still waiting at that machine, by their group.
#[derive(Clone, Copy)]
struct Pick {
    t: u32,
    j: u8,
    g: u8,
    others: WaitRow,
}

const LOG_LEN: usize = 4096;
type PickLog = [Pick; LOG_LEN];
const EMPTY_PICK: Pick = Pick {
    t: 0,
    j: 0,
    g: 0,
    others: [0u64; WAIT_GROUPS],
};

/// Picks between two saved replay states of the group search's logged run.
const SNAP_EVERY: usize = 128;

/// The simulation state after the first `(k + 1) * SNAP_EVERY` picks of the logged run.
#[derive(Clone, Copy)]
struct SnapState {
    job_next: [u32; 64],
    job_end: [u32; 64],
    mach_avail: [u32; 64],
    rem_load: [u32; 64],
    makespan: u32,
}

/// Saved replay states; the first `valid` match the current logged run.
struct ReplaySnaps {
    states: Vec<SnapState>,
    valid: usize,
    enabled: bool,
}

impl ReplaySnaps {
    fn new(enabled: bool) -> Self {
        let blank = SnapState {
            job_next: [0; 64],
            job_end: [0; 64],
            mach_avail: [0; 64],
            rem_load: [0; 64],
            makespan: 0,
        };
        Self {
            states: vec![blank; if enabled { LOG_LEN / SNAP_EVERY + 1 } else { 0 }],
            valid: 0,
            enabled,
        }
    }
}

/// A group-search trial that may re-join the logged run: once both swapped jobs are past the
/// swapped group and the trial's state equals the logged run's state at the same moment,
/// every later pick is the logged one.
struct Rejoin {
    /// The swapped jobs and the last route position of their group.
    a: usize,
    b: usize,
    k1: u32,
    /// Last pick of the logged run that ends at its makespan `base_mk`.
    last_crit: usize,
    base_mk: u32,
    /// Picks done when the trial re-joined the logged run (usize::MAX: it did not).
    stop_q: usize,
    /// Last pick of this run that ends at its makespan (0 when not known).
    crit: usize,
    /// Operations started per job when the trial re-joined.
    jn_end: [u32; 64],
    /// The swapped group, the front position, the first route position of the group and
    /// the jobs at positions `lo..=hi` of every group's order (before the swap).
    g: usize,
    lo: usize,
    k0: u32,
    between: [u64; WAIT_GROUPS],
    /// Where a trial in the logged run's state resumes: the first pick it can change.
    skip: usize,
}

impl Rejoin {
    fn off() -> Self {
        Self {
            a: 0,
            b: 0,
            k1: u32::MAX,
            last_crit: 0,
            base_mk: u32::MAX,
            stop_q: usize::MAX,
            crit: 0,
            jn_end: [0; 64],
            g: 0,
            lo: 0,
            k0: 0,
            between: [0; WAIT_GROUPS],
            skip: 0,
        }
    }
}

/// Fewest picks worth skipping: a skip rebuilds the run's queues and calendar.
const SKIP_MIN: usize = 24;

/// `first_changed_pick` restricted to picks from `q0` on (`usize::MAX`: none can change).
/// `rk` may hold the ranks after the swap: the test reads ranks of winners only, and a
/// winner's rank is on the same side of `lo` before and after the swap.
fn first_changed_pick_from(
    log: &PickLog,
    pidx: &[u32; 4096],
    rk: &[u8; 4096],
    rj: &Rejoin,
    q0: usize,
) -> usize {
    let a = rj.a & 63;
    let b = rj.b & 63;
    let gl = rj.g & (WAIT_GROUPS - 1);
    let between = &rj.between;
    let k0 = rj.k0 as usize;
    let k1 = rj.k1 as usize;
    let mut first = usize::MAX;
    for k in k0..=k1 {
        let idx = pidx[(a << 6) | (k & 63)] as usize;
        if idx < q0 {
            continue;
        }
        let o = &log[idx & (LOG_LEN - 1)].others;
        if (o[0] & between[0]) | (o[1] & between[1]) | (o[2] & between[2]) | (o[3] & between[3]) != 0 {
            first = idx;
            break;
        }
    }
    for k in k0..=k1 {
        let from = if k == 0 {
            0
        } else {
            pidx[(b << 6) | ((k - 1) & 63)] as usize + 1
        }
        .max(q0);
        if from >= first {
            break;
        }
        let to = (pidx[(b << 6) | (k & 63)] as usize).min(first);
        for idx in from..to {
            let e = &log[idx & (LOG_LEN - 1)];
            let waits = (e.others[gl] >> b) & 1 != 0;
            let later = rk[(((e.j & 63) as usize) << 6) | ((e.g & 63) as usize)] as usize >= rj.lo;
            if waits & later {
                return idx;
            }
        }
    }
    first
}

static NO_PIDX: [u32; 4096] = [0u32; 4096];
/// Picks between two looks at whether a group-search trial has re-joined the logged run.
const REJOIN_STEP: usize = 64;

fn new_log() -> Box<PickLog> {
    match vec![EMPTY_PICK; LOG_LEN].into_boxed_slice().try_into() {
        Ok(b) => b,
        Err(_) => unreachable!(),
    }
}

/// The first pick of the logged run that swapping positions `lo < hi` of group `g` could
/// change; None when no pick can change (the swap leaves the schedule as it is).
/// A pick can change only if the moved-back job `a` wins one of its group-`g` operations
/// while a job of rank `lo..=hi` waits, or the moved-forward job `b` waits for one of its
/// group-`g` operations while the winner has rank `lo` or more. `pidx` gives the log index
/// of every (job, operation) pick, so only those picks and those waits are looked at.
fn first_changed_pick(
    log: &PickLog,
    pidx: &[u32; 4096],
    rk: &[u8; 4096],
    between: &[u64; WAIT_GROUPS],
    a: usize,
    b: usize,
    g: usize,
    lo: usize,
    k0: usize,
    k1: usize,
) -> Option<usize> {
    let a = a & 63;
    let b = b & 63;
    let gl = g & (WAIT_GROUPS - 1);
    let mut first = usize::MAX;
    for k in k0..=k1 {
        let idx = pidx[(a << 6) | (k & 63)] as usize;
        let o = &log[idx & (LOG_LEN - 1)].others;
        if (o[0] & between[0]) | (o[1] & between[1]) | (o[2] & between[2]) | (o[3] & between[3]) != 0 {
            first = idx;
            break;
        }
    }
    for k in k0..=k1 {
        let from = if k == 0 {
            0
        } else {
            pidx[(b << 6) | ((k - 1) & 63)] as usize + 1
        };
        if from >= first {
            break;
        }
        let to = (pidx[(b << 6) | (k & 63)] as usize).min(first);
        for idx in from..to {
            let e = &log[idx & (LOG_LEN - 1)];
            let waits = (e.others[gl] >> b) & 1 != 0;
            let later = rk[(((e.j & 63) as usize) << 6) | ((e.g & 63) as usize)] as usize >= lo;
            if waits & later {
                return Some(idx);
            }
        }
    }
    if first == usize::MAX {
        None
    } else {
        Some(first)
    }
}

/// The group search's simulation (same picks and makespan as `strict_run_prepared` with a
/// bound), started at time `t0` from the state that the first `upto` picks of `base` leave,
/// and logging its own picks into `out`. Returns u32::MAX once the bound is reached.
fn strict_run_logged<const LOG: bool, const LB_LOG: bool, const RC: bool>(
    pre: &Pre,
    ff: &FlowFast,
    prepared: &PreparedRanks,
    bound: u32,
    base: &PickLog,
    upto: usize,
    t0: u32,
    out: &mut PickLog,
    tp: &mut [u32; 4096],
    jn0: &mut [u32; 64],
    lb_log: &mut [u32; 4096],
    snaps: &mut ReplaySnaps,
    base_pidx: &[u32; 4096],
    rj: &mut Rejoin,
) -> u32 {
    rj.stop_q = usize::MAX;
    let n = pre.num_jobs.min(64);
    let r = ff.r;
    let route = &ff.route[..64];
    let pt = &ff.pt[..4096];
    let tail_next = &ff.tail_next[..4096];
    let rk = &prepared.rk;
    let cg = &prepared.cg;
    let mut waiting = [[0u64; WAIT_GROUPS]; 64];
    let mut ready = [0u64; 4096];
    let mut ready_ranks = [0u64; 64];
    let mut mach_avail = [0u32; 64];
    mach_avail[DUMMY_MACHINE] = u32::MAX;
    let mut job_next = [0u32; 64];
    let mut job_end = [0u32; 64];
    let mut rem_load = [0u32; 64];
    rem_load.copy_from_slice(&ff.mload[..64]);
    let mut cal_head = [NONE16; CAL_SLOTS];
    let mut cal_next = [NONE16; 64];
    let mut cal_occ = [0u64; CAL_WORDS];
    let mut cal_sum: u32 = 0;
    let mut makespan = 0u32;
    // The shared prefix: replay its picks without choosing again, from the last saved
    // state before it, saving a state every SNAP_EVERY picks on the way.
    macro_rules! replay {
        ($from:expr, $to:expr) => {
            for e in &base[$from..$to] {
                let j = (e.j & 63) as usize;
                let op = job_next[j] as usize;
                let ji = (j << 6) | (op & 63);
                let p = pt[ji];
                let end = e.t.saturating_add(p);
                let m = route[op & 63] & 63;
                mach_avail[m] = end;
                rem_load[m] = rem_load[m].wrapping_sub(p);
                makespan = makespan.max(end);
                job_next[j] = (op + 1) as u32;
                job_end[j] = end;
            }
        };
    }
    let upto_c = upto.min(LOG_LEN);
    let mut done = 0usize;
    if snaps.enabled {
        let c = snaps.valid.min(upto_c / SNAP_EVERY);
        if c > 0 {
            let sn = &snaps.states[c - 1];
            job_next = sn.job_next;
            job_end = sn.job_end;
            mach_avail = sn.mach_avail;
            rem_load = sn.rem_load;
            makespan = sn.makespan;
            done = c * SNAP_EVERY;
        }
        while done + SNAP_EVERY <= upto_c {
            replay!(done, done + SNAP_EVERY);
            done += SNAP_EVERY;
            let k = done / SNAP_EVERY - 1;
            if k == snaps.valid && k < snaps.states.len() {
                snaps.states[k] = SnapState {
                    job_next,
                    job_end,
                    mach_avail,
                    rem_load,
                    makespan,
                };
                snaps.valid = k + 1;
            }
        }
    }
    replay!(done, upto_c);
    jn0.copy_from_slice(&job_next);
    let total = n * r;
    let mut t = t0;
    let mut q = upto;
    let mut lb_run = 0u32;
    // The run stops to look at pick `lim`: the last pick, or in group-search trials the
    // next look at whether the trial has re-joined the logged run.
    let mut lim = if RC { (upto + REJOIN_STEP).min(total) } else { total };
    let mut backoff = REJOIN_STEP;
    let mut touched = 0u64;
    // Queues and calendar for the state after `q` picks at time `t`.
    macro_rules! seed_queues {
        () => {
            for j in 0..n {
                let op = job_next[j] as usize;
                let end = job_end[j];
                if end > t {
                    let slot = (end as usize) & (CAL_SLOTS - 1);
                    cal_next[j] = cal_head[slot];
                    cal_head[slot] = j as u16;
                    cal_occ[slot >> 6] |= 1u64 << (slot & 63);
                    cal_sum |= 1u32 << (slot >> 6);
                } else {
                    let m2 = route[op & 63] & 63;
                    let c = cg[op & 63] as usize;
                    let k = rk[(j << 6) | c] as usize;
                    ready[(m2 << 6) | k] |= 1u64 << j;
                    ready_ranks[m2] |= 1u64 << k;
                    if LOG {
                        waiting[m2][c & (WAIT_GROUPS - 1)] |= 1u64 << j;
                    }
                    touched |= ((mach_avail[m2] <= t) as u64) << m2;
                }
            }
        };
    }
    seed_queues!();
    let mut over = false;
    // Picks left in this stretch of the run: to the end, or in group-search trials to the
    // next look at whether the trial has re-joined the logged run.
    let mut remaining = lim.saturating_sub(q) as isize;
    'run: loop {
    loop {
        if touched != 0 {
            loop {
                let m = (touched.trailing_zeros() & 63) as usize;
                touched &= touched.wrapping_sub(1);
                let rks = ready_ranks[m];
                let k = (rks.trailing_zeros() & 63) as usize;
                let wi = (m << 6) | k;
                let w = ready[wi];
                let j = (w.trailing_zeros() & 63) as usize;
                let w2 = w & w.wrapping_sub(1);
                ready[wi] = w2;
                ready_ranks[m] = rks & !(((w2 == 0) as u64) << k);
                let op = job_next[j] as usize;
                let ji = (j << 6) | (op & 63);
                if LOG {
                    let jg = cg[op & 63] as usize & (WAIT_GROUPS - 1);
                    waiting[m][jg] &= !(1u64 << j);
                    tp[ji] = q as u32;
                    out[q & (LOG_LEN - 1)] = Pick {
                        t,
                        j: j as u8,
                        g: jg as u8,
                        others: waiting[m],
                    };
                }
                q += 1;
                let p = pt[ji];
                let end = t.saturating_add(p);
                mach_avail[m] = end;
                let lb = t
                    .saturating_add(rem_load[m])
                    .max(end.saturating_add(tail_next[ji]));
                over |= lb >= bound;
                if LB_LOG {
                    lb_run = lb_run.max(lb);
                    lb_log[(q - 1) & (LOG_LEN - 1)] = lb_run;
                }
                rem_load[m] = rem_load[m].wrapping_sub(p);
                job_next[j] = (op + 1) as u32;
                remaining -= 1;
                makespan = makespan.max(end);
                let slot = (end as usize) & (CAL_SLOTS - 1);
                cal_next[j] = cal_head[slot];
                cal_head[slot] = j as u16;
                cal_occ[slot >> 6] |= 1u64 << (slot & 63);
                cal_sum |= 1u32 << (slot >> 6);
                if touched == 0 {
                    break;
                }
            }
        }
        if over || remaining <= 0 {
            break;
        }
        let s0 = ((t as usize) + 1) & (CAL_SLOTS - 1);
        let wi0 = s0 >> 6;
        let w0 = cal_occ[wi0] & (u64::MAX << (s0 & 63));
        let dbl = cal_sum | (cal_sum << 16);
        let wi1 = (wi0 + 1 + ((dbl >> (wi0 + 1)).trailing_zeros() as usize)) & (CAL_WORDS - 1);
        let w1 = cal_occ[wi1];
        let here = w0 != 0;
        let wi = if here { wi0 } else { wi1 };
        let w = if here { w0 } else { w1 };
        let slot = (wi << 6) | (w.trailing_zeros() as usize & 63);
        let d = slot.wrapping_sub(t as usize) & (CAL_SLOTS - 1);
        t = t.saturating_add(d as u32);
        let left = w & !(1u64 << (slot & 63));
        cal_occ[wi] = left;
        cal_sum &= !(((left == 0) as u32) << wi);
        let mut j = cal_head[slot];
        cal_head[slot] = NONE16;
        macro_rules! release {
            () => {{
                let jj = (j & 63) as usize;
                let op = job_next[jj] as usize;
                let mf = route[op.wrapping_sub(1) & 63] & 63;
                touched |= ((ready_ranks[mf] != 0) as u64) << mf;
                let m2 = route[op & 63] & 63;
                let c = cg[op & 63] as usize;
                let k = rk[(jj << 6) | c] as usize;
                ready[(m2 << 6) | k] |= 1u64 << jj;
                ready_ranks[m2] |= 1u64 << k;
                if LOG {
                    waiting[m2][c & (WAIT_GROUPS - 1)] |= 1u64 << jj;
                }
                touched |= ((mach_avail[m2] <= t) as u64) << m2;
                j = cal_next[jj];
            }};
        }
        release!();
        while j != NONE16 {
            release!();
        }
    }
    if over || q >= total {
        break 'run;
    }
    match rejoin_look(base, base_pidx, out, tp, jn0, &job_next, pt, n, r, q, t, rj, rk) {
        3 => {
            // Same state as the logged run, and the next picks are the logged ones: take
            // them from the log, then rebuild the queues and resume at the changed pick.
            let up = rj.skip.min(total);
            for idx in q..up {
                let e = base[idx & (LOG_LEN - 1)];
                let j = (e.j & 63) as usize;
                let op = job_next[j] as usize;
                let ji = (j << 6) | (op & 63);
                let p = pt[ji];
                let end = e.t.saturating_add(p);
                let m = route[op & 63] & 63;
                mach_avail[m] = end;
                rem_load[m] = rem_load[m].wrapping_sub(p);
                makespan = makespan.max(end);
                job_next[j] = (op + 1) as u32;
                job_end[j] = end;
                out[idx & (LOG_LEN - 1)] = e;
                tp[ji] = idx as u32;
            }
            // The run's own picks do not keep `job_end`; in the logged run's state every
            // job's last start is the logged one (ends at or before `t` matter only as such).
            for jj in 0..n {
                let nt = job_next[jj] as usize;
                job_end[jj] = if nt > 0 {
                    let ji = (jj << 6) | ((nt - 1) & 63);
                    let ix = base_pidx[ji] as usize;
                    base[ix & (LOG_LEN - 1)].t.saturating_add(pt[ji])
                } else {
                    0
                };
            }
            q = up;
            t = base[up & (LOG_LEN - 1)].t;
            ready = [0u64; 4096];
            ready_ranks = [0u64; 64];
            waiting = [[0u64; WAIT_GROUPS]; 64];
            cal_head = [NONE16; CAL_SLOTS];
            cal_occ = [0u64; CAL_WORDS];
            cal_sum = 0;
            touched = 0;
            seed_queues!();
            lim = (q + REJOIN_STEP).min(total);
        }
        2 => {
            rj.stop_q = q;
            rj.jn_end = job_next;
            let fin = makespan.max(rj.base_mk);
            return if fin < bound { fin } else { u32::MAX };
        }
        1 => {
            lim = (q + backoff).min(total);
            backoff = backoff.saturating_mul(2);
        }
        _ => {
            lim = (q + REJOIN_STEP).min(total);
        }
    }
    remaining = lim.saturating_sub(q) as isize;
    }
    if over || q != total {
        return u32::MAX;
    }
    if RC {
        rj.crit = last_makespan_pick(base, base_pidx, out, tp, jn0, pt, n, r, makespan);
    }
    makespan
}

/// A look at whether a group-search trial, after its first `q` picks (all picks up to time
/// `t`), is in the logged run's state: 0 not worth checking, 1 checked and not, 2 it is.
#[inline(never)]
fn rejoin_look(
    base: &PickLog,
    base_pidx: &[u32; 4096],
    out: &PickLog,
    tp: &[u32; 4096],
    jn0: &[u32; 64],
    job_next: &[u32; 64],
    pt: &[u32],
    n: usize,
    r: usize,
    q: usize,
    t: u32,
    rj: &mut Rejoin,
    rk: &[u8; 4096],
) -> u8 {
    let pt = &pt[..4096];
    let armed = (job_next[rj.a & 63] > rj.k1) & (job_next[rj.b & 63] > rj.k1);
    if !armed && rj.k1 == u32::MAX {
        return 0;
    }
    let lastp = &out[q.wrapping_sub(1) & (LOG_LEN - 1)];
    let basep = &base[q.wrapping_sub(1) & (LOG_LEN - 1)];
    let aligned = (base[q & (LOG_LEN - 1)].t > t) & (lastp.j == basep.j) & (lastp.t == basep.t);
    let likely = (q <= rj.last_crit) & aligned;
    if !(if armed { likely } else { aligned }) {
        return 0;
    }
    // Same test as below for one job: started operations and the end of its last one.
    let same_as_logged = |jj: usize| -> bool {
        let nt = job_next[jj] as usize;
        let prev = base_pidx[(jj << 6) | (nt.wrapping_sub(1) & 63)] as usize;
        let nxt = base_pidx[(jj << 6) | (nt & 63)] as usize;
        let started = (nt == 0) | (prev < q);
        let not_more = (nt >= r) | (nxt >= q);
        let lp = pt[(jj << 6) | (nt.wrapping_sub(1) & 63)];
        let eb = if nt > 0 { base[prev & (LOG_LEN - 1)].t.saturating_add(lp) } else { 0 };
        let own = nt > jn0[jj] as usize;
        let ti = tp[(jj << 6) | (nt.wrapping_sub(1) & 63)] as usize;
        let et = if own { out[ti & (LOG_LEN - 1)].t.saturating_add(lp) } else { eb };
        started & not_more & (eb.max(t) == et.max(t))
    };
    // The swapped jobs are the first to differ: test them before all jobs.
    if !(same_as_logged(rj.a & 63) && same_as_logged(rj.b & 63)) {
        return if armed { 1 } else { 0 };
    }
    let mut ok = true;
    for jj in 0..n.min(64) {
        let nt = job_next[jj] as usize;
        let prev = base_pidx[(jj << 6) | (nt.wrapping_sub(1) & 63)] as usize;
        let nxt = base_pidx[(jj << 6) | (nt & 63)] as usize;
        let started = (nt == 0) | (prev < q);
        let not_more = (nt >= r) | (nxt >= q);
        let lp = pt[(jj << 6) | (nt.wrapping_sub(1) & 63)];
        let eb = if nt > 0 { base[prev & (LOG_LEN - 1)].t.saturating_add(lp) } else { 0 };
        // This run's last start of the job: logged now, or in the shared prefix.
        let own = nt > jn0[jj] as usize;
        let ti = tp[(jj << 6) | (nt.wrapping_sub(1) & 63)] as usize;
        let et = if own { out[ti & (LOG_LEN - 1)].t.saturating_add(lp) } else { eb };
        ok &= started & not_more & (eb.max(t) == et.max(t));
    }
    if !armed {
        // In the logged run's state while a swapped job still has operations in the
        // group: the run goes on as the logged one up to the first pick the swap changes.
        if !ok {
            return 0;
        }
        let c = first_changed_pick_from(base, base_pidx, rk, rj, q);
        if c == usize::MAX {
            return if likely { 2 } else { 0 };
        }
        let t0 = base[c & (LOG_LEN - 1)].t;
        let mut up = c;
        while up > q && base[(up - 1) & (LOG_LEN - 1)].t == t0 {
            up -= 1;
        }
        if up >= q + SKIP_MIN {
            rj.skip = up;
            return 3;
        }
        return 0;
    }
    if ok {
        2
    } else {
        1
    }
}

/// The last pick of a finished run that ends at its makespan (always a job's last pick).
#[inline(never)]
fn last_makespan_pick(
    base: &PickLog,
    base_pidx: &[u32; 4096],
    out: &PickLog,
    tp: &[u32; 4096],
    jn0: &[u32; 64],
    pt: &[u32],
    n: usize,
    r: usize,
    makespan: u32,
) -> usize {
    let pt = &pt[..4096];
    let last = r.wrapping_sub(1) & 63;
    let mut crit = 0usize;
    for jj in 0..n.min(64) {
        let own = r.wrapping_sub(1) >= jn0[jj] as usize;
        let ix = if own { tp[(jj << 6) | last] } else { base_pidx[(jj << 6) | last] } as usize;
        let src = if own { &out[ix & (LOG_LEN - 1)] } else { &base[ix & (LOG_LEN - 1)] };
        let e = src.t.saturating_add(pt[(jj << 6) | last]);
        crit = if e == makespan { crit.max(ix) } else { crit };
    }
    crit
}

/// The group search on logged runs: same swaps, same decisions and the same result as the
/// plain walk, but a trial only simulates from the first pick its swap can change, and a
/// swap that can change no pick is kept without simulating.
fn pass_group_walk_logged(
    pre: &Pre,
    ff: &FlowFast,
    packed: &mut PreparedRanks,
    orders: &mut [Vec<usize>],
    rank: &mut Vec<usize>,
    col_group: &[usize],
    last_gain: &mut Vec<usize>,
    rng: &mut SmallRng,
    mut base_log: Box<PickLog>,
    mut base_pidx: Box<[u32; 4096]>,
    base_mk: u32,
    base_crit: usize,
) -> u32 {
    let n = pre.num_jobs;
    let s = orders.len();
    let r = ff.r;
    // Route positions of each group (groups are consecutive stretches of the route).
    let mut gk0 = [0usize; WAIT_GROUPS];
    let mut gk1 = [0usize; WAIT_GROUPS];
    for k in (0..r).rev() {
        gk0[col_group[k] & (WAIT_GROUPS - 1)] = k;
    }
    for k in 0..r {
        gk1[col_group[k] & (WAIT_GROUPS - 1)] = k;
    }
    // prefix[h][p]: the jobs at positions 0..p of group h's order.
    let mut prefix = vec![[0u64; 65]; s];
    for h in 0..s {
        for p in 0..n {
            prefix[h][p + 1] = prefix[h][p] | (1u64 << (orders[h][p] & 63));
        }
    }
    let total = n * r;
    let mut trial_log: Box<PickLog> = new_log();
    let mut tp: Box<[u32; 4096]> = Box::new([0u32; 4096]);
    let mut jn0 = [0u32; 64];
    let mut lb_none: Box<[u32; 4096]> = Box::new([0u32; 4096]);
    let mut snaps = ReplaySnaps::new(true);
    let mut rj = Rejoin::off();
    rj.last_crit = base_crit;
    let mut cur_mk = base_mk;
    for _ in 0..PASS_SWAP_BUDGET {
        let g = rng.gen_range(0..s);
        let i = rng.gen_range(0..n);
        let j = rng.gen_range(0..n);
        if i == j {
            continue;
        }
        let (lo, hi) = if i < j { (i, j) } else { (j, i) };
        let a = orders[g][lo];
        let b = orders[g][hi];
        let mut between = [0u64; WAIT_GROUPS];
        for h in 0..s {
            between[h] = prefix[h][hi + 1] & !prefix[h][lo];
        }
        let gl = g & (WAIT_GROUPS - 1);
        let hit = first_changed_pick(&base_log, &base_pidx, &packed.rk, &between, a, b, g, lo, gk0[gl], gk1[gl]);
        orders[g].swap(i, j);
        rank[orders[g][i] * s + g] = i;
        rank[orders[g][j] * s + g] = j;
        packed.rk[(orders[g][i] << 6) | g] = i as u8;
        packed.rk[(orders[g][j] << 6) | g] = j as u8;
        let keep = match hit {
            // Same schedule, same makespan: the swap is kept, as the run would decide.
            None => true,
            Some(idx) => {
                let t0 = base_log[idx & (LOG_LEN - 1)].t;
                let mut upto = idx;
                while upto > 0 && base_log[(upto - 1) & (LOG_LEN - 1)].t == t0 {
                    upto -= 1;
                }
                let bound = cur_mk.saturating_add(1);
                rj.a = a;
                rj.b = b;
                rj.k1 = gk1[gl] as u32;
                rj.base_mk = cur_mk;
                rj.g = g;
                rj.lo = lo;
                rj.k0 = gk0[gl] as u32;
                rj.between = between;
                let mk = strict_run_logged::<true, false, true>(
                    pre, ff, packed, bound, &base_log, upto, t0, &mut trial_log, &mut tp, &mut jn0, &mut lb_none,
                    &mut snaps, &base_pidx, &mut rj,
                );
                if mk < bound {
                    if mk < cur_mk {
                        last_gain.clone_from(rank);
                    }
                    cur_mk = mk;
                    let stop = rj.stop_q.min(total);
                    base_log[upto..stop].copy_from_slice(&trial_log[upto..stop]);
                    snaps.valid = snaps.valid.min(upto / SNAP_EVERY);
                    for jj in 0..n {
                        let s0 = (jj << 6) | (jn0[jj] as usize & 63);
                        let e0 = if rj.stop_q == usize::MAX {
                            (jj << 6) + r
                        } else {
                            (jj << 6) + (rj.jn_end[jj] as usize).min(r)
                        };
                        if s0 < e0 {
                            base_pidx[s0..e0].copy_from_slice(&tp[s0..e0]);
                        }
                    }
                    if rj.stop_q == usize::MAX {
                        rj.last_crit = rj.crit;
                    }
                    true
                } else {
                    false
                }
            }
        };
        if keep {
            let bits = (1u64 << (a & 63)) ^ (1u64 << (b & 63));
            for p in lo + 1..=hi {
                prefix[g][p] ^= bits;
            }
        } else {
            orders[g].swap(i, j);
            rank[orders[g][i] * s + g] = i;
            rank[orders[g][j] * s + g] = j;
            packed.rk[(orders[g][i] << 6) | g] = i as u8;
            packed.rk[(orders[g][j] << 6) | g] = j as u8;
        }
    }
    cur_mk
}

struct FirstConflict {
    seen: [u64; 64],
    first: Box<[[u16; 64]; 64]>,
}

impl FirstConflict {
    fn new() -> Self {
        const { assert!(LOG_LEN <= u16::MAX as usize) };
        Self { seen: [0; 64], first: Box::new([[0; 64]; 64]) }
    }

    fn rebuild(&mut self, log: &PickLog, len: usize) {
        self.seen.fill(0);
        for (idx, pick) in log[..len].iter().enumerate() {
            let j = (pick.j & 63) as usize;
            let mut fresh = pick.others[0] & !self.seen[j];
            self.seen[j] |= fresh;
            while fresh != 0 {
                self.first[j][fresh.trailing_zeros() as usize] = idx as u16;
                fresh &= fresh - 1;
            }
        }
    }

    fn hit(&self, mut winners: u64, waiting: u64, mut limit: usize) -> usize {
        while winners != 0 {
            let j = winners.trailing_zeros() as usize;
            winners &= winners - 1;
            let mut changed = self.seen[j] & waiting;
            while changed != 0 {
                limit = limit.min(self.first[j][changed.trailing_zeros() as usize] as usize);
                changed &= changed - 1;
            }
        }
        limit
    }
}

fn quick_flow(bound: u32, greedy: u32) -> bool {
    bound > 0 && bound <= greedy && u64::from(bound) * 100 > u64::from(greedy) * 97
}

/// The order search's current order, simulated once with its picks logged, so that a
/// neighbouring order is only simulated from the first pick its move can change.
struct OrderBase {
    conflict: FirstConflict,
    packed: PreparedRanks,
    log: Box<PickLog>,
    trial: Box<PickLog>,
    lb_max: Box<[u32; 4096]>,
    tp: Box<[u32; 4096]>,
    lb_scratch: Box<[u32; 4096]>,
    snaps: ReplaySnaps,
    len: usize,
    mk: u32,
    prefix: [u64; 65],
    valid: bool,
}

impl OrderBase {
    fn new() -> Self {
        Self {
            conflict: FirstConflict::new(),
            packed: PreparedRanks { rk: [0; 4096], cg: [0; 64] },
            log: new_log(),
            trial: new_log(),
            lb_max: Box::new([0u32; 4096]),
            tp: Box::new([0u32; 4096]),
            lb_scratch: Box::new([0u32; 4096]),
            snaps: ReplaySnaps::new(true),
            len: 0,
            mk: u32::MAX,
            prefix: [0u64; 65],
            valid: false,
        }
    }

    /// Log the run of `order`; usable only if it gives the makespan the search holds.
    fn rebase(&mut self, pre: &Pre, order: &[usize], mk_expect: u32) {
        self.valid = false;
        // The log is replaced: saved replay states of the old one no longer apply.
        self.snaps.valid = 0;
        let Some(ff) = pre.flow_fast.as_ref() else {
            return;
        };
        let n = order.len();
        if n != pre.num_jobs || n > 64 || n * ff.r > LOG_LEN {
            return;
        }
        let mut rank = [0usize; 64];
        for (pos, &j) in order.iter().enumerate() {
            rank[j & 63] = pos;
        }
        let view = RankView {
            rank: &rank[..n],
            stride: 1,
            col_group: &ZERO_GROUPS,
        };
        if !rank_fits(pre, ff, view) {
            return;
        }
        let packed = PreparedRanks::new(pre, ff, view);
        let mut jn0 = [0u32; 64];
        let mk = strict_run_logged::<true, true, false>(
            pre, ff, &packed, u32::MAX, &self.trial, 0, 0, &mut self.log, &mut self.tp, &mut jn0, &mut self.lb_max,
            &mut self.snaps, &NO_PIDX, &mut Rejoin::off(),
        );
        if mk != mk_expect {
            return;
        }
        for (pos, &j) in order.iter().enumerate() {
            self.prefix[pos + 1] = self.prefix[pos] | (1u64 << (j & 63));
        }
        self.len = n * ff.r;
        self.conflict.rebuild(&self.log, self.len);
        self.mk = mk;
        self.valid = true;
    }

    /// The jobs at positions `from..to` of the current order.
    fn span(&self, from: usize, to: usize) -> u64 {
        self.prefix[to.min(64)] & !self.prefix[from.min(64)]
    }

    /// Bounded makespan of the order given by `rank`, which differs from the current order
    /// only in that jobs of `p1` now come after jobs of `q1` (and `p2` after `q2`).
    /// The same value as `strict_makespan_bounded`.
    fn eval(&mut self, pre: &Pre, rank: &[usize], bound: u32, mv: [u64; 4]) -> u32 {
        let Some(ff) = pre.flow_fast.as_ref() else {
            return strict_makespan_bounded(pre, rank, bound).unwrap_or(u32::MAX);
        };
        let len = self.len.min(LOG_LEN);
        // From this pick on, the current order's run is already at or past the bound.
        let past = self.lb_max[..len].partition_point(|&v| v < bound);
        let limit = (past + 1).min(len);
        let [p1, q1, p2, q2] = mv;
        let first = self.conflict.hit(p1, q1, limit);
        let hit = self.conflict.hit(p2, q2, first);
        if hit == limit {
            // Every pick up to there stays the same: same lower bound, or the same schedule.
            if past < len {
                return u32::MAX;
            }
            return if self.mk < bound { self.mk } else { u32::MAX };
        }
        let t0 = self.log[hit & (LOG_LEN - 1)].t;
        let mut upto = hit;
        while upto > 0 && self.log[(upto - 1) & (LOG_LEN - 1)].t == t0 {
            upto -= 1;
        }
        if rank.len() < pre.num_jobs || pre.num_jobs > 64 {
            return u32::MAX;
        }
        for (j, &pos) in rank[..pre.num_jobs].iter().enumerate() {
            if pos >= 64 {
                return u32::MAX;
            }
            self.packed.rk[j << 6] = pos as u8;
        }
        let mut jn0 = [0u32; 64];
        strict_run_logged::<false, false, false>(
            pre, ff, &self.packed, bound, &self.log, upto, t0, &mut self.trial, &mut self.tp, &mut jn0, &mut self.lb_scratch,
            &mut self.snaps, &NO_PIDX, &mut Rejoin::off(),
        )
    }
}

/// `strict_makespan_cached` for a neighbour of the order held in `base`.
fn strict_makespan_cached_move(
    pre: &Pre,
    order: &[usize],
    rank: &mut [usize],
    eval_cache: &mut EvalCache,
    cache_cap: usize,
    bound: u32,
    base: &mut OrderBase,
    mv: [u64; 4],
) -> Result<u32> {
    if !base.valid {
        return strict_makespan_cached(pre, order, rank, eval_cache, cache_cap, bound);
    }
    let EvalCache::Arena { index, products } = eval_cache;
    let key = order_fingerprint(pre, order);
    if let Some(&(offset, len, mk)) = index.get(&key) {
        if len == order.len()
            && products[offset..offset + len]
                .iter()
                .zip(order.iter())
                .all(|(&p, &j)| p == pre.job_products[j])
        {
            return Ok(mk);
        }
    }
    for (pos, &j) in order.iter().enumerate() {
        rank[j] = pos;
    }
    let mk = base.eval(pre, rank, bound, mv);
    if cache_cap > 0 {
        if !index.contains_key(&key) && index.len() >= cache_cap {
            index.clear();
            products.clear();
        }
        let offset = match index.get(&key).copied() {
            Some((offset, len, _)) if len == order.len() => {
                for (slot, &j) in products[offset..offset + len].iter_mut().zip(order.iter()) {
                    *slot = pre.job_products[j];
                }
                offset
            }
            _ => {
                let offset = products.len();
                products.extend(order.iter().map(|&j| pre.job_products[j]));
                offset
            }
        };
        index.insert(key, (offset, order.len(), mk));
    }
    Ok(mk)
}

const ZERO_GROUPS: [usize; 64] = [0usize; 64];

fn strict_makespan_bounded(pre: &Pre, rank: &[usize], bound: u32) -> Result<u32> {
    strict_run::<false>(
        pre,
        RankView {
            rank,
            stride: 1,
            col_group: &ZERO_GROUPS,
        },
        bound,
    )
    .map(|x| x.0)
}

fn strict_simulate(pre: &Pre, rank: &[usize]) -> Result<(Solution, u32)> {
    strict_run::<true>(
        pre,
        RankView {
            rank,
            stride: 1,
            col_group: &ZERO_GROUPS,
        },
        u32::MAX,
    )
    .map(|(makespan, job_schedule)| (Solution { job_schedule }, makespan))
}

#[inline]
fn order_fingerprint(pre: &Pre, order: &[usize]) -> u64 {
    let mut h = 1469598103934665603u64 ^ (order.len() as u64);
    for &j in order {
        h ^= (pre.job_products[j] as u64).wrapping_add(1);
        h = h.wrapping_mul(1099511628211u64);
    }
    h
}

enum EvalCache {
    Arena {
        index: HashMap<u64, (usize, usize, u32), BuildHasherDefault<DefaultHasher>>,
        products: Vec<usize>,
    },
}

impl EvalCache {
    fn new(initial_capacity: usize, cache_cap: usize, num_jobs: usize) -> Self {
        Self::Arena {
            index: HashMap::with_capacity_and_hasher(initial_capacity, Default::default()),
            products: Vec::with_capacity(cache_cap.saturating_mul(num_jobs)),
        }
    }
}

fn strict_makespan_cached(
    pre: &Pre,
    order: &[usize],
    rank: &mut [usize],
    eval_cache: &mut EvalCache,
    cache_cap: usize,
    bound: u32,
) -> Result<u32> {
    let EvalCache::Arena { index, products } = eval_cache;
    strict_makespan_cached_arena(pre, order, rank, index, products, cache_cap, bound)
}

fn strict_makespan_cached_arena(
    pre: &Pre,
    order: &[usize],
    rank: &mut [usize],
    index: &mut HashMap<u64, (usize, usize, u32), BuildHasherDefault<DefaultHasher>>,
    products: &mut Vec<usize>,
    cache_cap: usize,
    bound: u32,
) -> Result<u32> {
    let key = order_fingerprint(pre, order);
    if let Some(&(offset, len, mk)) = index.get(&key) {
        if len == order.len()
            && products[offset..offset + len]
                .iter()
                .zip(order.iter())
                .all(|(&p, &j)| p == pre.job_products[j])
        {
            return Ok(mk);
        }
    }
    for (pos, &j) in order.iter().enumerate() {
        rank[j] = pos;
    }
    let mk = strict_makespan_bounded(pre, rank, bound).unwrap_or(u32::MAX);
    if cache_cap > 0 {
        if !index.contains_key(&key) && index.len() >= cache_cap {
            index.clear();
            products.clear();
        }
        let offset = match index.get(&key).copied() {
            Some((offset, len, _)) if len == order.len() => {
                for (slot, &j) in products[offset..offset + len].iter_mut().zip(order.iter()) {
                    *slot = pre.job_products[j];
                }
                offset
            }
            _ => {
                let offset = products.len();
                products.extend(order.iter().map(|&j| pre.job_products[j]));
                offset
            }
        };
        index.insert(key, (offset, order.len(), mk));
    }
    Ok(mk)
}

fn segment_move(order: &[usize], start: usize, seg_len: usize, ins: usize, out: &mut [usize]) {
    let rem_len = order.len() - seg_len;
    let mut o = 0usize;
    for r in 0..=rem_len {
        if r == ins {
            for t in 0..seg_len {
                out[o] = order[start + t];
                o += 1;
            }
        }
        if r == rem_len {
            break;
        }
        out[o] = order[if r < start { r } else { r + seg_len }];
        o += 1;
    }
}

const PASS_SWAP_BUDGET: usize = 17_000;

fn route_pass_groups(pre: &Pre, route: &[usize]) -> (Vec<usize>, usize) {
    let num_machines = pre.num_machines;
    let rl = route.len();
    let mut col_group = vec![0usize; rl];
    if pre.flow_mload.len() != num_machines || num_machines == 0 {
        return (col_group, 1);
    }
    let mut bn = 0usize;
    for m in 1..num_machines {
        if pre.flow_mload[m] > pre.flow_mload[bn] {
            bn = m;
        }
    }
    let visits: Vec<usize> = (0..rl).filter(|&k| route[k] == bn).collect();
    if visits.len() < 2 {
        return (col_group, 1);
    }
    let mut g = 0usize;
    let mut next_cut = 1usize;
    for k in 0..rl {
        if next_cut < visits.len() && k == visits[next_cut] {
            g += 1;
            next_cut += 1;
        }
        col_group[k] = g;
    }
    (col_group, g + 1)
}

struct GroupWalk {
    rank: Vec<usize>,
    ngroups: usize,
    col_group: Vec<usize>,
    mk: u32,
    last_gain: Vec<usize>,
}

fn pass_group_search(
    pre: &Pre,
    seed: &[u8; 32],
    route: &[usize],
    base_order: &[usize],
    base_mk: u32,
) -> Option<GroupWalk> {
    let n = pre.num_jobs;
    if n < 3 || base_order.len() != n {
        return None;
    }
    let (col_group, s) = route_pass_groups(pre, route);
    if s < 2 {
        return None;
    }
    let mut orders: Vec<Vec<usize>> = (0..s).map(|_| base_order.to_vec()).collect();
    let mut rank = vec![0usize; n * s];
    for g in 0..s {
        for (pos, &j) in orders[g].iter().enumerate() {
            rank[j * s + g] = pos;
        }
    }
    let initial_view = RankView {
        rank: &rank,
        stride: s,
        col_group: &col_group,
    };
    let mut prepared = pre
        .flow_fast
        .as_ref()
        .filter(|ff| rank_fits(pre, ff, initial_view))
        .map(|ff| PreparedRanks::new(pre, ff, initial_view));
    let mut cur_mk = base_mk;
    let mut last_gain = rank.clone();
    let mut seed = *seed;
    seed[0] ^= 0x5D;
    let mut rng = SmallRng::from_seed(seed);
    if let (Some(packed), Some(ff)) = (prepared.as_mut(), pre.flow_fast.as_ref()) {
        if s <= WAIT_GROUPS && n <= 64 && base_mk < u32::MAX - 1 {
            let mut base_log: Box<PickLog> = new_log();
            let empty: Box<PickLog> = new_log();
            let mut base_pidx: Box<[u32; 4096]> = Box::new([0u32; 4096]);
            let mut jn0 = [0u32; 64];
            let mut lb_none: Box<[u32; 4096]> = Box::new([0u32; 4096]);
            let mut rj0 = Rejoin::off();
            let mk0 = strict_run_logged::<true, false, true>(
                pre, ff, packed, u32::MAX, &empty, 0, 0, &mut base_log, &mut base_pidx, &mut jn0, &mut lb_none,
                &mut ReplaySnaps::new(false), &NO_PIDX, &mut rj0,
            );
            if mk0 == base_mk && n * ff.r <= LOG_LEN {
                let mk = pass_group_walk_logged(
                    pre,
                    ff,
                    packed,
                    &mut orders,
                    &mut rank,
                    &col_group,
                    &mut last_gain,
                    &mut rng,
                    base_log,
                    base_pidx,
                    base_mk,
                    rj0.crit,
                );
                return Some(GroupWalk {
                    rank,
                    ngroups: s,
                    col_group,
                    mk,
                    last_gain,
                });
            }
        }
    }
    let mut waited = [[0u64; WAIT_GROUPS]; WAIT_LEN];
    let mut trial_waited = [[0u64; WAIT_GROUPS]; WAIT_LEN];
    let mut recorded = false;
    let mut tries = 0usize;
    let mut caught = 0usize;
    let mut recordable = s <= WAIT_GROUPS && n <= 64;
    for _ in 0..PASS_SWAP_BUDGET {
        let g = rng.gen_range(0..s);
        let i = rng.gen_range(0..n);
        let j = rng.gen_range(0..n);
        if i == j {
            continue;
        }
        let neutral = recorded && swap_is_neutral(&orders, &waited, g, i, j);
        orders[g].swap(i, j);
        rank[orders[g][i] * s + g] = i;
        rank[orders[g][j] * s + g] = j;
        if let Some(packed) = prepared.as_mut() {
            packed.rk[(orders[g][i] << 6) | g] = i as u8;
            packed.rk[(orders[g][j] << 6) | g] = j as u8;
        }
        tries += 1;
        if tries == RECORD_TRIAL && caught * RECORD_MIN_SHARE < tries {
            recordable = false;
        }
        if neutral {
            caught += 1;
            // Same schedule, same makespan: the swap is kept, as the run would decide.
            continue;
        }
        let bound = cur_mk.saturating_add(1);
        let view = RankView {
            rank: &rank,
            stride: s,
            col_group: &col_group,
        };
        let result = match (prepared.as_ref(), pre.flow_fast.as_ref()) {
            (Some(packed), Some(ff)) => {
                if bound != u32::MAX && recordable {
                    trial_waited[..s << 6].fill([0u64; WAIT_GROUPS]);
                    if s == 2 {
                        strict_run_prepared::<false, true, 2>(pre, ff, packed, bound, &mut trial_waited)
                    } else {
                        strict_run_prepared::<false, true, 4>(pre, ff, packed, bound, &mut trial_waited)
                    }
                } else if bound != u32::MAX {
                    strict_run_prepared::<false, true, 0>(pre, ff, packed, bound, &mut trial_waited)
                } else {
                    strict_run_prepared::<false, false, 0>(pre, ff, packed, bound, &mut trial_waited)
                }
            }
            _ => strict_run::<false>(pre, view, bound),
        };
        let mk = result.map_or(u32::MAX, |x| x.0);
        if mk < bound {
            if mk < cur_mk {
                last_gain.clone_from(&rank);
            }
            cur_mk = mk;
            core::mem::swap(&mut waited, &mut trial_waited);
            recorded = recordable && prepared.is_some() && bound != u32::MAX;
        } else {
            orders[g].swap(i, j);
            rank[orders[g][i] * s + g] = i;
            rank[orders[g][j] * s + g] = j;
            if let Some(packed) = prepared.as_mut() {
                packed.rk[(orders[g][i] << 6) | g] = i as u8;
                packed.rk[(orders[g][j] << 6) | g] = j as u8;
            }
        }
    }
    Some(GroupWalk {
        rank,
        ngroups: s,
        col_group,
        mk: cur_mk,
        last_gain,
    })
}

fn group_schedule(pre: &Pre, walk: &GroupWalk, rank: &[usize]) -> Option<(Solution, u32)> {
    let view = RankView {
        rank,
        stride: walk.ngroups,
        col_group: &walk.col_group,
    };
    strict_run::<true>(pre, view, u32::MAX)
        .ok()
        .map(|(mk, js)| (Solution { job_schedule: js }, mk))
}

fn strict_best_by_order_search(
    pre: &Pre,
    seed: &[u8; 32],
    route: &[usize],
    pt: &[Vec<u32>],
    quick: bool,
) -> Result<(Solution, u32, Vec<(Solution, u32)>)> {
    const MAX_PASSES: usize = 6;
    let n = pre.num_jobs;
    let mut cand_orders: Vec<Vec<usize>> = Vec::new();
    let total: Vec<u32> = pt.iter().map(|row| row.iter().copied().sum()).collect();
    {
        let mut lpt: Vec<usize> = (0..n).collect();
        lpt.sort_unstable_by(|&a, &b| total[b].cmp(&total[a]).then_with(|| a.cmp(&b)));
        cand_orders.push(lpt);
    }
    {
        let mut spt: Vec<usize> = (0..n).collect();
        spt.sort_unstable_by(|&a, &b| total[a].cmp(&total[b]).then_with(|| a.cmp(&b)));
        cand_orders.push(spt);
    }
    cand_orders.push(palmer_order(pt));
    for o in cds_orders(pt) {
        if o.len() == n {
            cand_orders.push(o);
        }
    }
    {
        let mut seed = *seed;
        seed[0] ^= 0x3C;
        let mut rng = SmallRng::from_seed(seed);
        for _ in 0..if quick { 8 } else { 100 } {
            let mut r: Vec<usize> = (0..n).collect();
            r.shuffle(&mut rng);
            cand_orders.push(r);
        }
    }
    let cache_cap = n.saturating_mul(cand_orders.len().max(1)).max(1);
    let mut eval_cache = EvalCache::new(cand_orders.len().max(1), cache_cap, n);
    let mut rank = vec![0usize; n];
    let mut best_mk = u32::MAX;
    let mut best_order: Vec<usize> = (0..n).collect();
    for ord in cand_orders.iter() {
        if ord.len() != n {
            continue;
        }
        let mk = strict_makespan_cached(pre, ord, &mut rank, &mut eval_cache, cache_cap, best_mk)?;
        if mk < best_mk {
            best_mk = mk;
            best_order.clone_from(ord);
        }
    }

    let mut cand_order: Vec<usize> = vec![0usize; n];
    if quick {
        for (pos, &job) in best_order.iter().enumerate() {
            rank[job] = pos;
        }
        let (sol, mk) = strict_simulate(pre, &rank)?;
        return Ok((sol, mk, Vec::new()));
    }
    let mut ob = OrderBase::new();
    ob.rebase(pre, &best_order, best_mk);
    for _ in 0..2 {
        let mut improved = false;
        for i in 0..n {
            let job = best_order[i];
            let mut best_pos = i;
            let mut best_local_mk = best_mk;
            for pos in 0..n {
                if pos == i {
                    continue;
                }
                if pos < i {
                    cand_order[..pos].copy_from_slice(&best_order[..pos]);
                    cand_order[pos] = job;
                    cand_order[pos + 1..=i].copy_from_slice(&best_order[pos..i]);
                    cand_order[i + 1..].copy_from_slice(&best_order[i + 1..]);
                } else {
                    cand_order[..i].copy_from_slice(&best_order[..i]);
                    cand_order[i..pos].copy_from_slice(&best_order[i + 1..=pos]);
                    cand_order[pos] = job;
                    cand_order[pos + 1..].copy_from_slice(&best_order[pos + 1..]);
                }
                let bit = 1u64 << (job & 63);
                let mv = if pos < i {
                    [ob.span(pos, i), bit, 0, 0]
                } else {
                    [bit, ob.span(i + 1, pos + 1), 0, 0]
                };
                let mk = strict_makespan_cached_move(
                    pre,
                    &cand_order,
                    &mut rank,
                    &mut eval_cache,
                    cache_cap,
                    best_local_mk,
                    &mut ob,
                    mv,
                )?;
                if mk < best_local_mk {
                    best_local_mk = mk;
                    best_pos = pos;
                }
            }
            if best_local_mk < best_mk {
                best_mk = best_local_mk;
                if best_pos < i {
                    best_order[best_pos..=i].rotate_right(1);
                } else if best_pos > i {
                    best_order[i..=best_pos].rotate_left(1);
                }
                ob.rebase(pre, &best_order, best_mk);
                improved = true;
            }
        }
        if !improved {
            break;
        }
    }

    let mut order = best_order.clone();
    let seg_lens: [usize; 2] = [2, 3];
    let base_window = (n / MAX_PASSES).max(MAX_PASSES).min(n);
    let mut focus: Option<(usize, usize)> = None;
    if !ob.valid || ob.mk != best_mk || order != best_order {
        ob.rebase(pre, &order, best_mk);
    }
    for _ in 0..MAX_PASSES {
        let (start_lo, start_hi) = focus.unwrap_or((0usize, base_window));
        let start_hi = start_hi.min(n);
        let mut best_local_mk = best_mk;
        let mut best_move: Option<(usize, usize, usize)> = None;
        for &seg_len in &seg_lens {
            if seg_len > n {
                continue;
            }
            let max_start = n - seg_len;
            let s0 = start_lo.min(max_start + 1);
            let s1 = start_hi.min(max_start + 1);
            if s0 >= s1 {
                continue;
            }
            let rem_len = n - seg_len;
            for start in s0..s1 {
                for ins in 0..=rem_len {
                    if ins == start {
                        continue;
                    }
                    segment_move(&order, start, seg_len, ins, &mut cand_order);
                    let seg = ob.span(start, start + seg_len);
                    let mv = if ins < start {
                        [ob.span(ins, start), seg, 0, 0]
                    } else {
                        [seg, ob.span(start + seg_len, ins + seg_len), 0, 0]
                    };
                    let mk = strict_makespan_cached_move(
                        pre,
                        &cand_order,
                        &mut rank,
                        &mut eval_cache,
                        cache_cap,
                        best_local_mk,
                        &mut ob,
                        mv,
                    )?;
                    if mk < best_local_mk {
                        best_local_mk = mk;
                        best_move = Some((seg_len, start, ins));
                    }
                }
            }
        }
        let Some((seg_len, start, ins)) = best_move else {
            break;
        };
        segment_move(&order, start, seg_len, ins, &mut cand_order);
        order.clone_from(&cand_order);
        best_mk = best_local_mk;
        best_order.clone_from(&order);
        ob.rebase(pre, &order, best_mk);
        let min_pos = start.min(ins);
        let max_pos = start.max(ins);
        let lo = min_pos.saturating_sub(base_window.min(MAX_PASSES));
        let hi = (max_pos + base_window).min(n);
        focus = Some((lo, hi));
    }

    order.clone_from(&best_order);
    for (pos, &j) in order.iter().enumerate() {
        rank[j] = pos;
    }
    {
        let mut seed = *seed;
        seed[0] ^= 0xA5;
        let mut rng = SmallRng::from_seed(seed);
        let swap_budget = (n * 12).clamp(200, 800);
        if !ob.valid || ob.mk != best_mk || order != best_order {
            ob.rebase(pre, &order, best_mk);
        }
        for _ in 0..swap_budget {
            let i = rng.gen_range(0..n);
            let j = rng.gen_range(0..n);
            if i == j {
                continue;
            }
            let (lo, hi) = if i < j { (i, j) } else { (j, i) };
            let mv = [
                1u64 << (order[lo] & 63),
                ob.span(lo + 1, hi + 1),
                ob.span(lo + 1, hi),
                1u64 << (order[hi] & 63),
            ];
            order.swap(i, j);
            rank[order[i]] = i;
            rank[order[j]] = j;
            let mk = strict_makespan_cached_move(
                pre,
                &order,
                &mut rank,
                &mut eval_cache,
                cache_cap,
                best_mk,
                &mut ob,
                mv,
            )?;
            if mk < best_mk {
                best_mk = mk;
                best_order.clone_from(&order);
                ob.rebase(pre, &order, best_mk);
            } else {
                order.swap(i, j);
                rank[order[i]] = i;
                rank[order[j]] = j;
            }
        }
    }

    order.clone_from(&best_order);
    for (pos, &j) in order.iter().enumerate() {
        rank[j] = pos;
    }
    if n >= 2 {
        let max_seg = 5usize.min(n);
        if !ob.valid || ob.mk != best_mk || order != best_order {
            ob.rebase(pre, &order, best_mk);
        }
        for _ in 0..2 {
            let mut improved = false;
            for seg_len in 2..=max_seg {
                for start in 0..=(n - seg_len) {
                    let seg = ob.span(start, start + seg_len);
                    order[start..start + seg_len].reverse();
                    for k in start..start + seg_len {
                        rank[order[k]] = k;
                    }
                    let mk = strict_makespan_cached_move(
                        pre,
                        &order,
                        &mut rank,
                        &mut eval_cache,
                        cache_cap,
                        best_mk,
                        &mut ob,
                        [seg, seg, 0, 0],
                    )?;
                    if mk < best_mk {
                        best_mk = mk;
                        best_order.clone_from(&order);
                        ob.rebase(pre, &order, best_mk);
                        improved = true;
                    } else {
                        order[start..start + seg_len].reverse();
                        for k in start..start + seg_len {
                            rank[order[k]] = k;
                        }
                    }
                }
            }
            if !improved {
                break;
            }
        }
    }

    for (pos, &j) in best_order.iter().enumerate() {
        rank[j] = pos;
    }
    if let Some(walk) = pass_group_search(pre, seed, route, &best_order, best_mk) {
        if walk.mk < best_mk {
            if let Some((sol, mk)) = group_schedule(pre, &walk, &walk.rank) {
                let mut seeds: Vec<(Solution, u32)> = Vec::with_capacity(2);
                if walk.last_gain != walk.rank {
                    if let Some(sibling) = group_schedule(pre, &walk, &walk.last_gain) {
                        seeds.push(sibling);
                    }
                }
                return Ok((sol, mk, seeds));
            }
        }
    }
    let (sol, mk) = strict_simulate(pre, &rank)?;
    Ok((sol, mk, Vec::new()))
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Rule {
    BnHeavy,
    MostWork,
    EndTight,
    ShortestProc,
    LeastFlex,
    CriticalPath,
    Regret,
    EarliestStart,
    MachineBalance,
    SlackRatio,
    BackwardCritical,
    WeightedCompletion,
}

const GRASP_RULES: [Rule; 12] = [
    Rule::BnHeavy,
    Rule::MostWork,
    Rule::EndTight,
    Rule::ShortestProc,
    Rule::LeastFlex,
    Rule::CriticalPath,
    Rule::Regret,
    Rule::EarliestStart,
    Rule::MachineBalance,
    Rule::SlackRatio,
    Rule::BackwardCritical,
    Rule::WeightedCompletion,
];

const CONFLICT_GAIN: f64 = 0.45 * 1.8;
const FLOW_PREF_WEIGHT: f64 = 0.36;

struct AdaptiveBoost {
    boost_strength: f64,
    ema_delta: f64,
}

impl AdaptiveBoost {
    fn new() -> Self {
        AdaptiveBoost {
            boost_strength: 1.0,
            ema_delta: 0.0,
        }
    }

    fn update_from_test(&mut self, mk_boost: u32, mk_no_boost: u32) {
        let delta = (mk_no_boost as f64 - mk_boost as f64) / mk_boost.max(1) as f64;
        let lr = 0.05;
        self.ema_delta += lr * (delta - self.ema_delta);
        self.boost_strength = (1.0 + 0.1 * self.ema_delta).clamp(0.5, 2.0);
    }
}

#[derive(Clone, Copy)]
struct Cand {
    job: usize,
    machine: usize,
    pt: u32,
    score: f64,
}

#[derive(Clone, Copy)]
struct RawCand {
    job: usize,
    machine: usize,
    pt: u32,
    base_score: f64,
    rigidity: f64,
}

#[derive(Clone, Copy)]
struct ScoreTerms {
    rem_min: f64,
    rem_bn: f64,
    rem_min_n: f64,
    ops_n: f64,
    proc_n: f64,
    density_n: f64,
    next_term_raw: f64,
}

impl ScoreTerms {
    fn new(pre: &Pre, product: usize, op_idx: usize, ops_rem: usize, pt: u32) -> Self {
        let ops = &pre.product_ops[product];
        let rem_min = pre.product_suf_min[product][op_idx] as f64;
        let rem_bn = pre.product_suf_bn[product][op_idx];
        let rem_min_n = rem_min / pre.horizon;
        let ops_n = (ops_rem as f64) / (pre.max_ops as f64).max(1.0);
        let proc_n = (pt as f64) / pre.avg_op_min;
        let density_n = ((rem_min / (ops_rem as f64).max(1.0)) / pre.avg_op_min).clamp(0.0, 4.0);
        let next_term_raw = if op_idx + 1 < ops.len() {
            0.55 * (ops[op_idx + 1].pt as f64 / pre.horizon) + 0.45
        } else {
            0.0
        };
        Self {
            rem_min,
            rem_bn,
            rem_min_n,
            ops_n,
            proc_n,
            density_n,
            next_term_raw,
        }
    }
}

struct GraspTerms {
    offsets: Vec<usize>,
    terms: Vec<ScoreTerms>,
}

impl GraspTerms {
    fn new(pre: &Pre) -> Self {
        let mut offsets = Vec::with_capacity(pre.product_ops.len());
        let mut terms = Vec::with_capacity(pre.product_ops.iter().map(|ops| ops.len()).sum());
        for (product, ops) in pre.product_ops.iter().enumerate() {
            offsets.push(terms.len());
            for (op_idx, op) in ops.iter().enumerate() {
                terms.push(ScoreTerms::new(
                    pre,
                    product,
                    op_idx,
                    ops.len() - op_idx,
                    op.pt,
                ));
            }
        }
        Self { offsets, terms }
    }
}

fn score_candidate(
    pre: &Pre,
    prepared: &GraspTerms,
    rule: Rule,
    job: usize,
    product: usize,
    op_idx: usize,
    time: u32,
    best_end: u32,
    progress: f64,
    job_bias: f64,
    dynamic_load: f64,
    jitter: f64,
) -> f64 {
    let ScoreTerms {
        rem_min,
        rem_bn,
        rem_min_n,
        ops_n,
        proc_n,
        density_n,
        next_term_raw,
    } = prepared.terms[prepared.offsets[product] + op_idx];
    let end_n = (best_end as f64) / pre.time_scale;
    let reg_n = pre.regret_n;
    let next_w_base = 0.12 + progress * progress * 0.28;
    let flow_term = FLOW_PREF_WEIGHT * pre.job_flow_pref[job] * (0.65 + 0.70 * (1.0 - progress));

    match rule {
        Rule::BnHeavy => {
            let bn_w = 0.90 * pre.bn_focus;
            let end_w = 0.65 + 0.70 * progress;
            let reg_w = (0.60 + 0.25 * (1.0 - progress)) * 0.85;
            let next_term = next_w_base * 0.55 * next_term_raw;
            (0.95 * rem_min_n)
                + (bn_w * rem_bn / pre.max_job_bn)
                + (0.10 * ops_n)
                + (reg_w * 2.2) * reg_n
                + 0.18
                + next_term
                - end_w * end_n
                - 0.18 * proc_n
                + 0.60 * job_bias
                + flow_term
                + jitter
        }
        Rule::MostWork => {
            let next_term = next_w_base * 0.25 * next_term_raw;
            (1.00 * rem_min) / pre.max_job_work + (0.12 * ops_n) + 0.18 + next_term - (0.62 * end_n)
                + (0.45 * job_bias)
                + flow_term
                + jitter
        }
        Rule::EndTight => {
            let end_w = 1.10 + 1.00 * progress;
            let cp_w = 1.15;
            let reg_w = (0.55 + 0.20 * (1.0 - progress)) * 0.85;
            let next_term = next_w_base * 0.45 * next_term_raw;
            (cp_w * rem_min_n) + 0.08 * ops_n + 0.18 + (reg_w * 2.2) * reg_n + next_term
                - end_w * end_n
                - 0.22 * proc_n
                + 0.55 * job_bias
                + flow_term
                + jitter
        }
        Rule::ShortestProc => {
            let next_term = next_w_base * 0.20 * next_term_raw;
            (-1.00 * proc_n) + (0.25 * rem_min_n) + 0.12 + next_term - (0.20 * end_n)
                + (0.25 * job_bias)
                + flow_term
                + jitter
        }
        Rule::LeastFlex => {
            let next_term = next_w_base * 0.20 * next_term_raw;
            1.00 + (0.28 * rem_min_n) + 0.22 + next_term - (0.55 * end_n)
                + (0.35 * job_bias)
                + flow_term
                + jitter
        }
        Rule::CriticalPath => {
            let next_term = next_w_base * 0.30 * next_term_raw;
            (1.03 * rem_min_n) + (0.10 * ops_n) + 0.24 + next_term - (0.70 * end_n)
                + (0.45 * job_bias)
                + flow_term
                + jitter
        }
        Rule::Regret => {
            let next_term = next_w_base * 0.25 * next_term_raw;
            (1.05 * reg_n) + (0.55 * rem_min_n) + 0.22 + next_term - (0.68 * end_n)
                + (0.35 * job_bias)
                + flow_term
                + jitter
        }
        Rule::EarliestStart => {
            let start_n = (time as f64) / pre.time_scale;
            let next_term = next_w_base * 0.20 * next_term_raw;
            -(1.20 * start_n) + (0.40 * rem_min_n) + 0.15 + next_term - (0.30 * proc_n)
                + (0.30 * job_bias)
                + flow_term
                + jitter
        }
        Rule::MachineBalance => {
            let load_n = dynamic_load / pre.avg_machine_load;
            let next_term = next_w_base * 0.20 * next_term_raw;
            -(0.80 * load_n) + (0.50 * rem_min_n) + 0.25 + next_term - (0.45 * end_n)
                + (0.35 * job_bias)
                + flow_term
                + jitter
        }
        Rule::SlackRatio => {
            let time_to_horizon = (pre.horizon - time as f64).max(1.0);
            let cr = (rem_min / time_to_horizon).clamp(0.0, 4.0);
            let next_term = next_w_base * 0.25 * next_term_raw;
            (1.10 * cr) + (0.35 * rem_min_n) + 0.20 + next_term - (0.55 * end_n)
                + (0.40 * job_bias)
                + flow_term
                + jitter
        }
        Rule::BackwardCritical => {
            let bn_suf = rem_bn / pre.max_job_bn;
            let next_term = next_w_base * 0.30 * next_term_raw;
            (1.15 * bn_suf) + (0.45 * density_n) + 0.20 + next_term - (0.60 * end_n)
                + (0.40 * job_bias)
                + flow_term
                + jitter
        }
        Rule::WeightedCompletion => {
            let work_n = rem_min / pre.max_job_work;
            let wspt = if best_end > 0 {
                work_n / (best_end as f64 / pre.time_scale).max(0.01)
            } else {
                work_n
            };
            let next_term = next_w_base * 0.20 * next_term_raw;
            (1.20 * wspt) + (0.30 * rem_min_n) + 0.15 + next_term - (0.40 * end_n)
                + (0.35 * job_bias)
                + flow_term
                + jitter
        }
    }
}

#[inline]
fn choose_from_top_weighted(rng: &mut SmallRng, top: &[Cand]) -> Cand {
    let n = top.len();
    if n <= 1 {
        return top[0];
    }
    if n == 2 {
        return top[rng.gen_range(0..2)];
    }
    let b1 = n / 3;
    let b2 = (2 * n) / 3;
    let mut ranges: [(usize, usize); 3] = [(0, b1), (b1, b2), (b2, n)];
    let mut cnt = 0usize;
    for i in 0..3 {
        if ranges[i].0 < ranges[i].1 {
            ranges[cnt] = ranges[i];
            cnt += 1;
        }
    }
    let (s, e) = ranges[rng.gen_range(0..cnt)];
    top[s + rng.gen_range(0..(e - s))]
}

fn construct_solution_conflict(
    pre: &Pre,
    prepared: &GraspTerms,
    rule: Rule,
    k: usize,
    target_mk: u32,
    rng: &mut SmallRng,
    boost_strength: f64,
    job_bias: Option<&[f64]>,
) -> Result<(Solution, u32)> {
    let num_jobs = pre.num_jobs;
    let num_machines = pre.num_machines;
    if num_jobs > 64 {
        return Err(anyhow!("at most 64 jobs"));
    }
    let mut job_next_op = vec![0usize; num_jobs];
    let mut job_ready_time = vec![0u32; num_jobs];
    let mut machine_avail = vec![0u32; num_machines];
    let mut machine_load = pre.machine_load0.clone();
    let mut job_schedule: Vec<Vec<(usize, u32)>> = pre
        .job_ops_len
        .iter()
        .map(|&len| Vec::with_capacity(len))
        .collect();
    let mut remaining_ops = pre.total_ops;
    let mut time = 0u32;
    let mut demand: Vec<u16> = vec![0u16; num_machines];
    let cap_per_machine = if k == 0 { 12usize } else { (k + 6).min(12) };
    let raw_capacity = cap_per_machine + 1;
    let mut raw_by_machine: Vec<Vec<RawCand>> = (0..num_machines)
        .map(|_| Vec::with_capacity(raw_capacity))
        .collect();
    let mut reusable_top: Vec<Cand> = if k > 0 {
        Vec::with_capacity(k + 1)
    } else {
        Vec::new()
    };
    let mut idle_machines: Vec<usize> = Vec::with_capacity(num_machines);
    let mut future_jobs: BinaryHeap<Reverse<(u32, usize)>> = BinaryHeap::new();
    let mut ready_on: Vec<u64> = vec![0u64; num_machines];
    let mut cand_list: Vec<usize> = Vec::with_capacity(num_jobs);
    let regc = pre.regret_n.clamp(0.0, 4.5);

    for job in 0..num_jobs {
        if pre.job_ops_len[job] > 0 {
            ready_on[pre.product_ops[pre.job_products[job]][0].machine] |= 1u64 << job;
        }
    }

    while remaining_ops > 0 {
        while let Some(Reverse((release, job))) = future_jobs.peek().copied() {
            if release > time {
                break;
            }
            future_jobs.pop();
            if job_next_op[job] < pre.job_ops_len[job] && job_ready_time[job] == release {
                ready_on[pre.product_ops[pre.job_products[job]][job_next_op[job]].machine] |=
                    1u64 << job;
            }
        }

        idle_machines.clear();
        for m in 0..num_machines {
            if machine_avail[m] <= time {
                idle_machines.push(m);
            }
        }
        loop {
            if idle_machines.is_empty() {
                break;
            }
            for &m in &idle_machines {
                demand[m] = 0;
                raw_by_machine[m].clear();
            }
            let progress = 1.0 - (remaining_ops as f64) / (pre.total_ops as f64).max(1.0);

            let mut cm = 0u64;
            for &m in &idle_machines {
                cm |= ready_on[m];
            }
            cand_list.clear();
            while cm != 0 {
                cand_list.push(cm.trailing_zeros() as usize);
                cm &= cm.wrapping_sub(1);
            }
            for &job in cand_list.iter() {
                let op_idx = job_next_op[job];
                let product = pre.job_products[job];
                let op = pre.product_ops[product][op_idx];
                let m = op.machine;
                let best_end = time.saturating_add(op.pt);
                let jb = job_bias.map(|v| v[job]).unwrap_or(0.0);
                let rem_min = pre.product_suf_min[product][op_idx] as f64;
                let excess = (best_end as f64 + rem_min - target_mk as f64).max(0.0);
                let cp_pen = (excess / pre.avg_op_min).clamp(0.0, 8.0);
                demand[m] = demand[m].saturating_add(1);
                let jitter = if k > 0 { rng.gen::<f64>() * 1e-9 } else { 0.0 };
                let base = score_candidate(
                    pre,
                    prepared,
                    rule,
                    job,
                    product,
                    op_idx,
                    time,
                    best_end,
                    progress,
                    jb,
                    machine_load[m],
                    jitter,
                );
                push_top_k_by(
                    &mut raw_by_machine[m],
                    RawCand {
                        job,
                        machine: m,
                        pt: op.pt,
                        base_score: base,
                        rigidity: cp_pen,
                    },
                    cap_per_machine,
                    |c| c.base_score,
                );
            }

            let denom = (idle_machines.len() as f64).max(1.0);
            let mut best: Option<Cand> = None;
            let top = &mut reusable_top;
            top.clear();
            for &m in &idle_machines {
                let dem = demand[m] as f64;
                if dem <= 0.0 || raw_by_machine[m].is_empty() {
                    continue;
                }
                let dem_n = ((dem - 1.0) / denom).clamp(0.0, 2.5);
                for rc in &raw_by_machine[m] {
                    let cp = rc.rigidity.clamp(0.0, 8.0);
                    let boost = CONFLICT_GAIN * dem_n * (0.85 * regc + 0.35 * cp) * boost_strength;
                    let c = Cand {
                        job: rc.job,
                        machine: rc.machine,
                        pt: rc.pt,
                        score: rc.base_score + boost,
                    };
                    if k == 0 {
                        if best.map_or(true, |bb| c.score > bb.score) {
                            best = Some(c);
                        }
                    } else {
                        push_top_k_by(top, c, k, |x| x.score);
                    }
                }
            }

            let chosen = if k == 0 {
                match best {
                    Some(c) => c,
                    None => break,
                }
            } else {
                if top.is_empty() {
                    break;
                }
                choose_from_top_weighted(rng, top)
            };

            let job = chosen.job;
            let machine = chosen.machine;
            let pt = chosen.pt;
            let product = pre.job_products[job];
            ready_on[machine] &= !(1u64 << job);
            let end_time = time.saturating_add(pt);
            job_schedule[job].push((machine, time));
            job_next_op[job] += 1;
            job_ready_time[job] = end_time;
            machine_avail[machine] = end_time;
            if end_time > time {
                if let Ok(pos_m) = idle_machines.binary_search(&machine) {
                    idle_machines.remove(pos_m);
                }
            }
            remaining_ops -= 1;
            let delta = pt as f64;
            if delta > 0.0 {
                let v = machine_load[machine] - delta;
                machine_load[machine] = if v > 0.0 { v } else { 0.0 };
            }
            if job_next_op[job] < pre.job_ops_len[job] {
                if end_time <= time {
                    ready_on[pre.product_ops[product][job_next_op[job]].machine] |= 1u64 << job;
                } else {
                    future_jobs.push(Reverse((end_time, job)));
                }
            }
            if remaining_ops == 0 {
                break;
            }
        }
        if remaining_ops == 0 {
            break;
        }
        let mut next_time: Option<u32> = None;
        for &t in &machine_avail {
            if t > time {
                next_time = Some(next_time.map_or(t, |b| b.min(t)));
            }
        }
        if let Some(Reverse((t, _))) = future_jobs.peek().copied() {
            if t > time {
                next_time = Some(next_time.map_or(t, |b| b.min(t)));
            }
        }
        time = next_time.ok_or_else(|| anyhow!("Stalled: no next event"))?;
    }
    let mk = machine_avail.into_iter().max().unwrap_or(0);
    Ok((Solution { job_schedule }, mk))
}

fn job_bias_from_solution(pre: &Pre, sol: &Solution) -> Option<Vec<f64>> {
    let ds = build_disj_from_solution(pre, sol).ok()?;
    let mut buf = EvalBuf::new(ds.n);
    let (_, mk_node) = eval_disj(&ds, &mut buf)?;
    let mut job_bias = vec![0.0f64; pre.num_jobs];
    let mut u = mk_node;
    while u != NONE {
        job_bias[ds.node_job[u]] += ds.node_pt[u] as f64;
        u = buf.best_pred[u];
    }
    let max_bias = job_bias.iter().cloned().fold(0.0f64, f64::max);
    if max_bias > 0.0 {
        let scale = 5.0 / max_bias;
        for b in &mut job_bias {
            *b *= scale;
        }
    }
    Some(job_bias)
}

fn job_bias_from_eval(pre: &Pre, ds: &DisjSchedule, buf: &EvalBuf, mk_node: usize) -> Vec<f64> {
    let mut job_bias = vec![0.0f64; pre.num_jobs];
    let mut u = mk_node;
    while u != NONE {
        job_bias[ds.node_job[u]] += ds.node_pt[u] as f64;
        u = buf.best_pred[u];
    }
    let max_bias = job_bias.iter().cloned().fold(0.0f64, f64::max);
    if max_bias > 0.0 {
        let scale = 5.0 / max_bias;
        for b in &mut job_bias {
            *b *= scale;
        }
    }
    job_bias
}

fn signature(s: &Solution, ksig: usize) -> Vec<usize> {
    let mut best: Vec<(u32, usize)> = Vec::with_capacity(ksig);
    for j in 0..s.job_schedule.len() {
        let t = s.job_schedule[j].first().map(|x| x.1).unwrap_or(u32::MAX);
        let mut pos = best.len();
        while pos > 0 {
            let (bt, bj) = best[pos - 1];
            if bt < t || (bt == t && bj < j) {
                break;
            }
            pos -= 1;
        }
        if pos >= ksig {
            continue;
        }
        best.insert(pos, (t, j));
        if best.len() > ksig {
            best.pop();
        }
    }
    best.into_iter().map(|(_, j)| j).collect()
}

fn similarity(a: &[usize], b: &[usize]) -> usize {
    a.iter().zip(b.iter()).filter(|(x, y)| x == y).count()
}

fn push_top_solutions(top: &mut Vec<(Solution, u32)>, sol: &Solution, mk: u32, cap: usize) {
    if cap == 0 {
        return;
    }
    let ksig = cap.min(sol.job_schedule.len().max(1));
    let sig_new = signature(sol, ksig);
    let sigs: Vec<Vec<usize>> = top.iter().map(|(s2, _)| signature(s2, ksig)).collect();
    let mut best_sim = 0usize;
    let mut best_idx = NONE;
    for (i, sig2) in sigs.iter().enumerate() {
        let sim = similarity(&sig_new, sig2);
        if sim > best_sim {
            best_sim = sim;
            best_idx = i;
        }
    }
    if best_idx != NONE && best_sim >= ksig {
        if mk < top[best_idx].1 {
            top[best_idx] = (sol.clone(), mk);
        }
        return;
    }
    if top.len() < cap {
        top.push((sol.clone(), mk));
        return;
    }
    let mut crowd_max: Vec<usize> = vec![0usize; top.len()];
    for i in 0..top.len() {
        for j in (i + 1)..top.len() {
            let sim = similarity(&sigs[i], &sigs[j]);
            crowd_max[i] = crowd_max[i].max(sim);
            crowd_max[j] = crowd_max[j].max(sim);
        }
    }
    let mut evict_idx = 0usize;
    let mut evict_crowd = crowd_max[0];
    for i in 1..top.len() {
        let crowd = crowd_max[i];
        if crowd > evict_crowd || (crowd == evict_crowd && top[i].1 > top[evict_idx].1) {
            evict_crowd = crowd;
            evict_idx = i;
        }
    }
    let new_crowd = sigs
        .iter()
        .map(|sig| similarity(&sig_new, sig))
        .max()
        .unwrap_or(0);
    if new_crowd < evict_crowd || (new_crowd <= evict_crowd + 1 && mk < top[evict_idx].1) {
        top[evict_idx] = (sol.clone(), mk);
    }
}

fn pick_diverse(top: &[(Solution, u32)], cap: usize, ksig: usize) -> Vec<usize> {
    let sigs: Vec<Vec<usize>> = top.iter().map(|(s, _)| signature(s, ksig)).collect();
    let mut picked: Vec<usize> = Vec::with_capacity(cap);
    let mut first = 0usize;
    for i in 1..top.len() {
        if top[i].1 < top[first].1 {
            first = i;
        }
    }
    picked.push(first);
    while picked.len() < cap {
        let mut best_i = NONE;
        let mut best_max_sim = usize::MAX;
        let mut best_mk = u32::MAX;
        for i in 0..top.len() {
            if picked.iter().any(|&p| p == i) {
                continue;
            }
            let max_sim = picked
                .iter()
                .map(|&p| similarity(&sigs[i], &sigs[p]))
                .max()
                .unwrap_or(0);
            let mk_i = top[i].1;
            if max_sim < best_max_sim || (max_sim == best_max_sim && mk_i < best_mk) {
                best_max_sim = max_sim;
                best_mk = mk_i;
                best_i = i;
            }
        }
        if best_i == NONE {
            break;
        }
        picked.push(best_i);
    }
    picked
}

struct Incumbent<'a> {
    sol: Solution,
    mk: u32,
    save: &'a dyn Fn(&Solution) -> Result<()>,
}

impl Incumbent<'_> {
    fn offer_le(&mut self, sol: &Solution, mk: u32) -> Result<()> {
        if mk <= self.mk {
            self.mk = mk;
            self.sol = sol.clone();
            (self.save)(&self.sol)?;
        }
        Ok(())
    }

    fn offer_lt(&mut self, sol: &Solution, mk: u32) -> Result<()> {
        if mk < self.mk {
            self.mk = mk;
            self.sol = sol.clone();
            (self.save)(&self.sol)?;
        }
        Ok(())
    }
}

fn distinct_orders(starts: Vec<Vec<usize>>, n: usize, cap: usize) -> Vec<Vec<usize>> {
    let mut uniq: Vec<Vec<usize>> = Vec::new();
    for ord in starts {
        if ord.len() == n && !uniq.iter().any(|u| *u == ord) {
            uniq.push(ord);
        }
        if uniq.len() >= cap {
            break;
        }
    }
    uniq
}

fn descent_starts(
    top: &[(Solution, u32)],
    seeds: Vec<(Solution, u32)>,
    cap: usize,
) -> Vec<(Solution, u32)> {
    let mut by_mk: Vec<usize> = (0..top.len()).collect();
    by_mk.sort_by_key(|&i| (top[i].1, i));
    let mut starts: Vec<(Solution, u32)> = Vec::with_capacity(cap);
    if let Some(&i) = by_mk.first() {
        starts.push(top[i].clone());
    }
    starts.extend(seeds);
    for &i in by_mk.iter().skip(1) {
        if starts.len() >= cap {
            break;
        }
        starts.push(top[i].clone());
    }
    starts.truncate(cap);
    starts
}

/// Makespan lower bound for a common route: the longest job, and for every machine its
/// load plus the shortest work any job must do before reaching it and after leaving it.
fn flow_lower_bound(route: &[usize], pt: &[Vec<u32>], nm: usize) -> u32 {
    let r = route.len();
    let mut load = vec![0u64; nm];
    let mut head = vec![u64::MAX; nm];
    let mut tail = vec![u64::MAX; nm];
    let mut lb = 0u64;
    for row in pt {
        if row.len() != r {
            return 0;
        }
        let total: u64 = row.iter().map(|&p| p as u64).sum();
        lb = lb.max(total);
        let mut h = 0u64;
        for k in 0..r {
            let m = route[k];
            if m >= nm {
                return 0;
            }
            let p = row[k] as u64;
            load[m] += p;
            head[m] = head[m].min(h);
            tail[m] = tail[m].min(total - h - p);
            h += p;
        }
    }
    for m in 0..nm {
        if load[m] > 0 {
            lb = lb.max(head[m] + load[m] + tail[m]);
        }
    }
    lb.min(u32::MAX as u64) as u32
}

fn solve(
    challenge: &Challenge,
    save_solution: &dyn Fn(&Solution) -> Result<()>,
    pre: &Pre,
) -> Result<()> {
    let n = pre.num_jobs;
    let nm = pre.num_machines;
    let (greedy_sol, greedy_mk) = greedy_baseline(pre)?;
    save_solution(&greedy_sol)?;
    let mut inc = Incumbent {
        sol: greedy_sol,
        mk: greedy_mk,
        save: save_solution,
    };
    let mut top_solutions: Vec<(Solution, u32)> = Vec::new();
    push_top_solutions(&mut top_solutions, &inc.sol, inc.mk, 5);

    let common = pre.route.as_ref().zip(pre.pt_by_job.as_ref());
    let unique = common.map_or(false, |(route, _)| route_is_unique(route, nm));
    // No schedule can be shorter than this: once the best one reaches it, stop.
    let lower_bound = common.map_or(0, |(route, pt)| flow_lower_bound(route, pt, nm));
    let mut strict_sol: Option<(Solution, u32)> = None;
    let mut descent_seeds: Vec<(Solution, u32)> = Vec::new();

    if let Some((route, pt)) = common {
        if let Ok((sol, mk, seeds)) = strict_best_by_order_search(pre, &challenge.seed, route, pt, false) {
            inc.offer_le(&sol, mk)?;
            if mk <= inc.mk {
                push_top_solutions(&mut top_solutions, &sol, mk, 5);
            }
            strict_sol = Some((sol, mk));
            descent_seeds = seeds;
        }

        if !unique {
        } else if let Ok(neh_seq) = neh_best_sequence(route, pt, n, nm) {
            let perm_sol = build_perm_solution_from_seq(&neh_seq, route, pt, n, nm);
            if let Ok(mk) = cut::checked_makespan(challenge, &perm_sol) {
                inc.offer_le(&perm_sol, mk)?;
                push_top_solutions(&mut top_solutions, &perm_sol, mk, 5);
            }
            let mut rank = vec![n; n];
            for (pos, &j) in neh_seq.iter().enumerate() {
                rank[j] = pos;
            }
            if let Ok((ssol, _)) = strict_simulate(pre, &rank) {
                if let Ok(mk) = cut::checked_makespan(challenge, &ssol) {
                    inc.offer_le(&ssol, mk)?;
                    push_top_solutions(&mut top_solutions, &ssol, mk, 5);
                    descent_seeds.insert(0, (ssol.clone(), mk));
                }
            }
            if unique {
                let mut starts: Vec<Vec<usize>> = vec![neh_seq.clone()];
                if let Some((s, _)) = &strict_sol {
                    starts.push(order_from_solution_first_op_start(s, n));
                }
                starts.push(order_from_solution_first_op_start(&inc.sol, n));
                let uniq = distinct_orders(starts, n, 3);
                let mut seed = challenge.seed;
                seed[0] ^= 0x6B;
                let mut rng = SmallRng::from_seed(seed);
                let per = (2200 / uniq.len().max(1)).max(600);
                let m = route.len();
                let mut comp = vec![0u32; m];
                let mut best_ig_seq = neh_seq;
                let mut best_ig_mk = flow_makespan(&best_ig_seq, pt, &mut comp);
                for start_seq in uniq.iter() {
                    let cand_seq = iterated_greedy_search(start_seq, pt, per, 4, &mut rng);
                    let mk = flow_makespan(&cand_seq, pt, &mut comp);
                    if mk < best_ig_mk {
                        best_ig_mk = mk;
                        best_ig_seq = cand_seq;
                    }
                }
                let ig_perm_sol = build_perm_solution_from_seq(&best_ig_seq, route, pt, n, nm);
                if let Ok(mk) = cut::checked_makespan(challenge, &ig_perm_sol) {
                    inc.offer_le(&ig_perm_sol, mk)?;
                    push_top_solutions(&mut top_solutions, &ig_perm_sol, mk, 5);
                }
            }
        }

        if !unique && inc.mk > lower_bound {
            grasp(pre, challenge, &mut inc, &mut top_solutions, lower_bound)?;
        }
    }

    if !unique {
        if inc.mk <= lower_bound {
            return Ok(());
        }
        let perturb_cycles = (pre.total_ops / 160).clamp(1, 10);
        // A search ends once it is this far behind the run's best schedule (1/10000 units).
        const STOP_BEHIND: u64 = 120;
        // Only the best schedule is searched. Searches from the next-best starts (the group
        // search's last-gain sibling, GRASP or greedy schedules) cost about a tenth of the
        // run and improved the result on 2 of 32 training instances, by 0.05 to 0.15 %.
        let _ = descent_seeds;
        for (k, (s0, _mk0)) in descent_starts(&top_solutions, Vec::new(), 1).into_iter().enumerate() {
            let inc_mk = inc.mk as u64;
            let behind_cap = (inc_mk * (10_000 + STOP_BEHIND) / 10_000).min(u32::MAX as u64) as u32;
            let idle_cycles = if k == 0 { 3 } else { 2 };
            if let Ok(Some((sol2, mk2))) = critical_block_local_search(
                pre,
                &challenge.seed,
                &s0,
                perturb_cycles,
                behind_cap,
                idle_cycles,
            ) {
                inc.offer_lt(&sol2, mk2)?;
                push_top_solutions(&mut top_solutions, &sol2, mk2, 15);
            }
        }
    } else if let Some((route, pt)) = common {
        perm_iterated_greedy(challenge, pre, route, pt, &mut inc, &top_solutions);
    }
    Ok(())
}

fn grasp(
    pre: &Pre,
    challenge: &Challenge,
    inc: &mut Incumbent<'_>,
    top_solutions: &mut Vec<(Solution, u32)>,
    lower_bound: u32,
) -> Result<()> {
    let mut seed = challenge.seed;
    seed[0] ^= 0xF1;
    let mut rng = SmallRng::from_seed(seed);
    let mut adaptive_boost = AdaptiveBoost::new();
    let nr = GRASP_RULES.len();
    let mut attempts: Vec<u32> = vec![0u32; nr];
    let mut improves: Vec<u32> = vec![0u32; nr];
    let mut delta_sum: Vec<u64> = vec![0u64; nr];
    let mut total_attempts: u32 = 0;
    let mut job_bias: Option<Vec<f64>> = None;
    let prepared = GraspTerms::new(pre);
    let reuse_bias = pre
        .product_ops
        .iter()
        .all(|ops| ops.iter().all(|op| op.pt > 0));
    let num_restarts = 40usize;
    // Stop after this many restarts in a row without a better schedule.
    const GRASP_IDLE: usize = 10;
    let mut idle = 0usize;
    // A restart beat the best schedule only when its construction alone came within 0.1 %
    // of it. Stop after this many constructions in a row more than GRASP_NEAR behind.
    const GRASP_FAR_RUN: usize = 2;
    const GRASP_NEAR: u64 = 100; // 1/10000 units
    let mut far_run = 0usize;
    for r in 0..num_restarts {
        if idle >= GRASP_IDLE || far_run >= GRASP_FAR_RUN || inc.mk <= lower_bound {
            break;
        }
        idle += 1;
        let do_test = (r % 45 == 0) && r > 0;
        let untried: Vec<usize> = (0..nr).filter(|&i| attempts[i] == 0).collect();
        let ridx = if !untried.is_empty() {
            untried[rng.gen_range(0..untried.len())]
        } else {
            let mut best_i = 0usize;
            let mut best_score = 0u64;
            let mut best_succ = 0u32;
            for i in 0..nr {
                let a = attempts[i].max(1) as u64;
                let score = (delta_sum[i] / a).saturating_add((total_attempts as u64) / a);
                if score > best_score || (score == best_score && improves[i] > best_succ) {
                    best_score = score;
                    best_succ = improves[i];
                    best_i = i;
                } else if score == best_score
                    && improves[i] == best_succ
                    && (rng.gen::<u32>() & 1) == 0
                {
                    best_i = i;
                }
            }
            best_i
        };
        let rule = GRASP_RULES[ridx];
        let k = if r < nr { 0 } else { rng.gen_range(2..=5) };
        attempts[ridx] = attempts[ridx].saturating_add(1);
        total_attempts = total_attempts.saturating_add(1);

        let prev_best = inc.mk;
        let target = inc.mk.saturating_add(inc.mk / 20);
        let Ok((mut sol, mut mk)) = construct_solution_conflict(
            pre,
            &prepared,
            rule,
            k,
            target,
            &mut rng,
            adaptive_boost.boost_strength,
            job_bias.as_deref(),
        ) else {
            continue;
        };
        let near = (prev_best as u64) * (10_000 + GRASP_NEAR) / 10_000;
        far_run = if (mk as u64) > near { far_run + 1 } else { 0 };
        let mut evaluated_bias = None;
        if mk <= target {
            if let Ok(mut ds) = build_disj_from_solution(pre, &sol) {
                let mut buf = EvalBuf::new(ds.n);
                if let Some(initial) = eval_disj(&ds, &mut buf) {
                    if reuse_bias {
                        evaluated_bias = Some(job_bias_from_eval(pre, &ds, &buf, initial.1));
                    }
                    let mut crit = vec![false; ds.n];
                    let mut cur_eval = initial;
                    if descent_phase(&mut ds, &mut buf, &mut crit, &mut cur_eval, 1, 20) {
                        if let Some((new_mk, mk_node)) = eval_disj(&ds, &mut buf) {
                            if new_mk < mk {
                                sol = disj_to_solution(pre, &ds, &buf.start);
                                mk = new_mk;
                                if reuse_bias {
                                    evaluated_bias =
                                        Some(job_bias_from_eval(pre, &ds, &buf, mk_node));
                                }
                            }
                        }
                    }
                }
            }
        }
        if mk < prev_best {
            idle = 0;
            improves[ridx] = improves[ridx].saturating_add(1);
            delta_sum[ridx] = delta_sum[ridx].saturating_add((prev_best - mk) as u64);
        }
        inc.offer_lt(&sol, mk)?;
        push_top_solutions(top_solutions, &sol, mk, 15);
        if mk <= inc.mk.saturating_mul(11) / 10 {
            let bias = evaluated_bias.or_else(|| job_bias_from_solution(pre, &sol));
            if let Some(bias) = bias {
                job_bias = Some(bias);
            }
        }
        if do_test {
            let target = inc.mk.saturating_add(inc.mk / 20);
            if let Ok((_, mk_no_boost)) = construct_solution_conflict(
                pre,
                &prepared,
                rule,
                k,
                target,
                &mut rng,
                0.0,
                job_bias.as_deref(),
            ) {
                adaptive_boost.update_from_test(mk, mk_no_boost);
            }
        }
    }
    Ok(())
}

fn perm_iterated_greedy(
    challenge: &Challenge,
    pre: &Pre,
    route: &[usize],
    pt: &[Vec<u32>],
    inc: &mut Incumbent<'_>,
    top_solutions: &[(Solution, u32)],
) {
    if pt.is_empty() || top_solutions.is_empty() {
        return;
    }
    let n = pre.num_jobs;
    let nm = pre.num_machines;
    let mut seed = challenge.seed;
    seed[0] ^= 0xD4;
    let mut rng = SmallRng::from_seed(seed);
    let m = route.len();
    let mut comp = vec![0u32; m];
    let initial_best_mk = inc.mk;
    let seed_cap = top_solutions.len().min(5);
    let picked = pick_diverse(top_solutions, seed_cap, seed_cap.min(n.max(1)));

    let mut best_ig_seq = order_from_solution_first_op_start(&inc.sol, n);
    let mut best_ig_mk = inc.mk;
    let mut stagnation = 0usize;
    let mut perturbation_attempts = 0usize;
    let perturb_max = 3usize;
    for &i in &picked {
        let perturb_mode =
            stagnation >= 2 && perturbation_attempts < perturb_max && best_ig_seq.len() == n;
        let start_ord = if perturb_mode {
            let ratio = (initial_best_mk - best_ig_mk) as f64 / initial_best_mk.max(1) as f64;
            let d_perturb = ((n as f64 * (0.08 - 0.05 * ratio)).max(2.0).min(6.0)) as usize;
            let mut seq = best_ig_seq.clone();
            let mut indices: Vec<usize> = (0..seq.len()).collect();
            indices.shuffle(&mut rng);
            let removed: Vec<usize> = indices
                .iter()
                .take(d_perturb)
                .map(|&idx| seq[idx])
                .collect();
            let mut to_remove: Vec<usize> = indices.iter().take(d_perturb).cloned().collect();
            to_remove.sort_unstable_by(|a, b| b.cmp(a));
            for idx in to_remove {
                seq.remove(idx);
            }
            for job in removed {
                let pos = rng.gen_range(0..=seq.len());
                seq.insert(pos, job);
            }
            seq
        } else {
            order_from_solution_first_op_start(&top_solutions[i].0, n)
        };
        if start_ord.len() != n {
            continue;
        }
        let cand_seq = iterated_greedy_search(&start_ord, pt, 320, 4, &mut rng);
        let mk = flow_makespan(&cand_seq, pt, &mut comp);
        if mk < best_ig_mk {
            best_ig_mk = mk;
            if mk < inc.mk {
                inc.mk = mk;
                inc.sol = build_perm_solution_from_seq(&cand_seq, route, pt, n, nm);
                let _ = (inc.save)(&inc.sol);
            }
            best_ig_seq = cand_seq;
            stagnation = 0;
        } else {
            stagnation += 1;
            if perturb_mode {
                perturbation_attempts += 1;
                if perturbation_attempts >= perturb_max {
                    stagnation = 0;
                }
            }
        }
    }
}

#[path = "route_cut.rs"]
pub(super) mod cut;

pub(super) fn solve_challenge(
    challenge: &Challenge,
    save: &dyn Fn(&Solution) -> Result<()>,
    hp: &Option<serde_json::Map<String, serde_json::Value>>,
    initial: &Solution,
    greedy: u32,
    screen: bool,
) -> Result<()> {
    let state = cut::Best::new(challenge, save);
    let floor = super::fuel_left().saturating_sub(10_000_000_000).max(100_000_000);
    let pre = build_pre(challenge)?;
    let common = pre.route.as_ref().zip(pre.pt_by_job.as_ref());
    let bound = common.map_or(0, |(route, times)| flow_lower_bound(route, times, pre.num_machines));
    if screen && quick_flow(bound, greedy) {
        if bound == greedy {
            return Ok(());
        }
        if let Some((route, pt)) = common {
            state.offer(initial)?;
            if let Ok((sol, _, _)) = strict_best_by_order_search(&pre, &challenge.seed, route, pt, true) {
                state.offer(&sol)?;
            }
            return state.refine(u64::from(bound), false);
        }
    }
    let stopped = std::cell::Cell::new(false);
    let result = solve(challenge, &|candidate| {
        state.offer(candidate)?;
        if super::fuel_left() <= floor {
            stopped.set(true);
            return Err(anyhow!("flow budget exhausted"));
        }
        Ok(())
    }, &pre);
    if !stopped.get() {
        result?;
    }
    if !cut::donor(hp) {
        state.refine(u64::from(bound), false)?;
    }
    Ok(())
}
