// Exact Carlier (1982) single-machine 1|r_j, q_j|C_max branch-and-bound
// and Shifting Bottleneck Procedure (construction + incumbent reoptimization).
use super::*;
use super::graph::Graph;
use std::collections::BinaryHeap;

pub(crate) struct CarlierResult {
    pub best_val: u32,
    pub best_order: Vec<usize>,
}

/// Evaluate a given permutation `order` of `0..k` on `1 | r, p, q | C_max`.
#[inline]
fn eval_1m(order: &[usize], r: &[u32], p: &[u32], q: &[u32]) -> u32 {
    let mut t = 0u32;
    let mut cmax = 0u32;
    for &i in order {
        if r[i] > t {
            t = r[i];
        }
        t += p[i];
        let v = t + q[i];
        if v > cmax {
            cmax = v;
        }
    }
    cmax
}

/// Preemptive Schrage (Jackson's preemptive schedule) gives a valid, tight lower bound in O(k log k).
fn schrage_pmtn_lb(r: &[u32], p: &[u32], q: &[u32], by_r: &[usize], heap: &mut BinaryHeap<(u32, usize)>, rem: &mut [u32]) -> u32 {
    let k = r.len();
    for i in 0..k {
        rem[i] = p[i];
    }
    heap.clear();
    let mut idx = 0usize;
    let mut t = 0u32;
    let mut lb = 0u32;

    while idx < k || !heap.is_empty() {
        if heap.is_empty() {
            t = r[by_r[idx]];
        }
        while idx < k && r[by_r[idx]] <= t {
            let j = by_r[idx];
            heap.push((q[j], j));
            idx += 1;
        }
        let (qj, j) = heap.pop().unwrap();
        let next_r = if idx < k { r[by_r[idx]] } else { u32::MAX };
        if t + rem[j] <= next_r {
            t += rem[j];
            rem[j] = 0;
            let v = t + qj;
            if v > lb {
                lb = v;
            }
        } else {
            let run = next_r - t;
            rem[j] -= run;
            t = next_r;
            heap.push((qj, j));
        }
    }
    lb
}

/// Non-preemptive Schrage algorithm. Writes permutation into `order`, starts/ends into buffers.
/// Returns `(cmax, c_pos)` where `c_pos` is the last index attaining `cmax`.
fn schrage(
    r: &[u32],
    p: &[u32],
    q: &[u32],
    by_r: &[usize],
    heap: &mut BinaryHeap<(u32, usize)>,
    order: &mut Vec<usize>,
    starts: &mut Vec<u32>,
    ends: &mut Vec<u32>,
) -> (u32, usize) {
    let k = r.len();
    heap.clear();
    order.clear();
    starts.clear();
    ends.clear();

    let mut idx = 0usize;
    let mut t = 0u32;
    let mut cmax = 0u32;
    let mut c_pos = 0usize;

    while order.len() < k {
        if heap.is_empty() && idx < k && r[by_r[idx]] > t {
            t = r[by_r[idx]];
        }
        while idx < k && r[by_r[idx]] <= t {
            let j = by_r[idx];
            heap.push((q[j], j));
            idx += 1;
        }
        let (qj, j) = heap.pop().unwrap();
        let pos = order.len();
        order.push(j);
        starts.push(t);
        t += p[j];
        ends.push(t);
        let v = t + qj;
        if v >= cmax {
            cmax = v;
            c_pos = pos;
        }
    }
    (cmax, c_pos)
}

/// Exact Carlier branch-and-bound for `1 | r_i, q_i | C_max` with bounded node budget.
pub(crate) fn carlier_solve(r0: &[u32], p: &[u32], q0: &[u32], node_budget: usize) -> Option<CarlierResult> {
    let k = r0.len();
    if k == 0 {
        return None;
    }
    if k == 1 {
        return Some(CarlierResult {
            best_val: r0[0] + p[0] + q0[0],
            best_order: vec![0],
        });
    }

    let mut heap: BinaryHeap<(u32, usize)> = BinaryHeap::with_capacity(k);
    let mut by_r: Vec<usize> = (0..k).collect();
    let mut rem = vec![0u32; k];
    let mut order = Vec::with_capacity(k);
    let mut starts = Vec::with_capacity(k);
    let mut ends = Vec::with_capacity(k);

    let mut ub = u32::MAX;
    let mut best_order = Vec::with_capacity(k);
    let mut stack: Vec<(Vec<u32>, Vec<u32>)> = Vec::with_capacity(64);
    stack.push((r0.to_vec(), q0.to_vec()));

    let mut nodes = 0usize;
    while let Some((r, q)) = stack.pop() {
        nodes += 1;
        if nodes > node_budget {
            break;
        }
        for i in 0..k {
            by_r[i] = i;
        }
        by_r.sort_unstable_by(|&a, &b| r[a].cmp(&r[b]).then_with(|| q[b].cmp(&q[a])));

        let lb_p = schrage_pmtn_lb(&r, p, &q, &by_r, &mut heap, &mut rem);
        if lb_p >= ub {
            continue;
        }

        let (cmax, c_pos) = schrage(&r, p, &q, &by_r, &mut heap, &mut order, &mut starts, &mut ends);
        if cmax < ub {
            ub = cmax;
            best_order.clear();
            best_order.extend_from_slice(&order);
            if ub <= lb_p {
                continue;
            }
        }

        // Find start `a` of the critical block ending at `c_pos`
        let mut a = c_pos;
        while a > 0 && starts[a] == ends[a - 1] {
            a -= 1;
        }
        // Find interference job `b`: largest position in a..c_pos with q[order[b]] < q[order[c_pos]]
        let qc = q[order[c_pos]];
        let mut b_opt = None;
        let mut idx = c_pos;
        while idx > a {
            idx -= 1;
            if q[order[idx]] < qc {
                b_opt = Some(idx);
                break;
            }
        }
        let b = match b_opt {
            Some(pos) => pos,
            None => continue, // Current Schrage solution is optimal for this subproblem!
        };

        let job_b = order[b];
        let mut r_j = u32::MAX;
        let mut q_j = u32::MAX;
        let mut p_j = 0u32;
        for pos in (b + 1)..=c_pos {
            let ji = order[pos];
            if r[ji] < r_j {
                r_j = r[ji];
            }
            if q[ji] < q_j {
                q_j = q[ji];
            }
            p_j += p[ji];
        }
        let lb_j = r_j + p_j + q_j;
        let lb_jb = r_j.min(r[job_b]) + p_j + p[job_b] + q_j.min(q[job_b]);
        if lb_j.max(lb_jb) >= ub {
            continue;
        }

        // Branch 1: force job_b AFTER J -> r'[job_b] = max(r[job_b], r_j + p_j)
        let forced_r = r_j + p_j;
        if forced_r > r[job_b] && forced_r + p[job_b] + q[job_b] < ub {
            let mut r2 = r.clone();
            r2[job_b] = forced_r;
            stack.push((r2, q.clone()));
        }
        // Branch 2: force job_b BEFORE J -> q'[job_b] = max(q[job_b], q_j + p_j)
        let forced_q = q_j + p_j;
        if forced_q > q[job_b] && r[job_b] + p[job_b] + forced_q < ub {
            let mut q2 = q;
            q2[job_b] = forced_q;
            stack.push((r, q2));
        }
    }

    if best_order.len() == k {
        Some(CarlierResult {
            best_val: ub,
            best_order,
        })
    } else {
        None
    }
}

struct DagBuf {
    msucc: Vec<u32>,
    mpred: Vec<u32>,
    deg: Vec<u8>,
    order: Vec<u32>,
    head: Vec<u32>,
    tail: Vec<u32>,
    dur: Vec<u32>,
}

impl DagBuf {
    fn new(n: usize) -> Self {
        Self {
            msucc: vec![0; n],
            mpred: vec![0; n],
            deg: vec![0; n],
            order: Vec::with_capacity(n),
            head: vec![0; n],
            tail: vec![0; n],
            dur: vec![0; n],
        }
    }

    /// Compute heads (`r[v]` = earliest start) and tails (`q_tail[v]` = time AFTER `v` finishes)
    /// for the DAG given by `lines`, ignoring disjunctive arcs on machine `excl_m` (`usize::MAX` = none).
    /// Returns `false` if the remaining graph contains a cycle!
    fn heads_tails_excl(&mut self, data: &Data, lines: &[Vec<u32>], op_dur: &[u32], excl_m: usize) -> bool {
        let n = data.ops.len();
        self.msucc.fill(0);
        self.mpred.fill(0);
        for (m, seq) in lines.iter().enumerate() {
            if m == excl_m || seq.len() < 2 {
                continue;
            }
            for i in 0..seq.len() - 1 {
                let u = seq[i];
                let v = seq[i + 1];
                self.msucc[u as usize] = v;
                self.mpred[v as usize] = u;
            }
        }
        self.order.clear();
        for v in 1..n {
            let d = (data.ops[v].j != 0) as u8 + (self.mpred[v] != 0) as u8;
            self.deg[v] = d;
            self.dur[v] = op_dur[v];
            if d == 0 {
                self.order.push(v as u32);
            }
        }
        self.head[0] = 0;
        let mut idx = 0usize;
        while idx < self.order.len() {
            let v = self.order[idx] as usize;
            idx += 1;
            let jp = data.ops[v].j as usize;
            let mp = self.mpred[v] as usize;
            let r = (self.head[jp] + self.dur[jp]).max(self.head[mp] + self.dur[mp]);
            self.head[v] = r;
            let jk = data.ops[v].k as usize;
            if jk != 0 {
                self.deg[jk] -= 1;
                if self.deg[jk] == 0 {
                    self.order.push(jk as u32);
                }
            }
            let ms = self.msucc[v] as usize;
            if ms != 0 {
                self.deg[ms] -= 1;
                if self.deg[ms] == 0 {
                    self.order.push(ms as u32);
                }
            }
        }
        if self.order.len() != n - 1 {
            return false;
        }
        self.tail[0] = 0;
        for &v in self.order.iter().rev() {
            let vi = v as usize;
            let jk = data.ops[vi].k as usize;
            let ms = self.msucc[vi] as usize;
            let qk = if jk != 0 { self.tail[jk] + self.dur[jk] } else { 0 };
            let qm = if ms != 0 { self.tail[ms] + self.dur[ms] } else { 0 };
            self.tail[vi] = qk.max(qm);
        }
        true
    }
}

/// Construct a complete fixed-machine schedule using the Shifting Bottleneck Procedure (Adams-Balas-Zawack 1988).
pub(crate) fn sbp_construct(data: &Data, reopt_cycles: usize, node_budget: usize) -> Option<Graph> {
    let nm = data.m;
    let n = data.ops.len();
    let mut members: Vec<Vec<u32>> = vec![Vec::new(); nm];
    let mut op_dur = vec![0u32; n];
    for v in 1..n {
        let (m, p) = data.ops[v].alt[0];
        members[m].push(v as u32);
        op_dur[v] = p;
    }

    let mut lines: Vec<Vec<u32>> = vec![Vec::new(); nm];
    let mut sequenced = vec![false; nm];
    let mut pending = 0usize;
    for m in 0..nm {
        if members[m].len() < 2 {
            lines[m].extend_from_slice(&members[m]);
            sequenced[m] = true;
        } else {
            pending += 1;
        }
    }

    let mut dag = DagBuf::new(n);
    let mut fixed_order: Vec<usize> = Vec::with_capacity(nm);
    let mut r_buf = Vec::new();
    let mut p_buf = Vec::new();
    let mut q_buf = Vec::new();
    let mut best_seq = Vec::new();

    while pending > 0 {
        if low_fuel() {
            return None;
        }
        let mut best_m = usize::MAX;
        let mut best_val = 0u32;

        for m in 0..nm {
            if sequenced[m] {
                continue;
            }
            if !dag.heads_tails_excl(data, &lines, &op_dur, m) {
                continue;
            }
            let mem = &members[m];
            r_buf.clear();
            p_buf.clear();
            q_buf.clear();
            for &v in mem {
                let vi = v as usize;
                r_buf.push(dag.head[vi]);
                p_buf.push(op_dur[vi]);
                q_buf.push(dag.tail[vi]);
            }
            if let Some(res) = carlier_solve(&r_buf, &p_buf, &q_buf, node_budget) {
                if best_m == usize::MAX || res.best_val > best_val {
                    best_val = res.best_val;
                    best_m = m;
                    best_seq.clear();
                    for &idx in &res.best_order {
                        best_seq.push(mem[idx]);
                    }
                }
            }
        }
        if best_m == usize::MAX {
            return None;
        }

        lines[best_m].clear();
        lines[best_m].extend_from_slice(&best_seq);
        if !dag.heads_tails_excl(data, &lines, &op_dur, usize::MAX) {
            // Fallback to head-sorted order if Carlier order caused a cycle with previously fixed machines
            lines[best_m].clear();
            if !dag.heads_tails_excl(data, &lines, &op_dur, best_m) {
                return None;
            }
            let mut fallback = members[best_m].clone();
            fallback.sort_unstable_by_key(|&v| (dag.head[v as usize], v));
            lines[best_m] = fallback;
            if !dag.heads_tails_excl(data, &lines, &op_dur, usize::MAX) {
                return None;
            }
        }
        sequenced[best_m] = true;
        fixed_order.push(best_m);
        pending -= 1;

        // Reoptimization cycles on already-sequenced machines
        let cycles = reopt_cycles.min(fixed_order.len());
        for _ in 0..cycles {
            let mut changed = false;
            for &m2 in &fixed_order {
                let k = lines[m2].len();
                if k < 3 {
                    continue;
                }
                if !dag.heads_tails_excl(data, &lines, &op_dur, m2) {
                    continue;
                }
                r_buf.clear();
                p_buf.clear();
                q_buf.clear();
                for &v in &lines[m2] {
                    let vi = v as usize;
                    r_buf.push(dag.head[vi]);
                    p_buf.push(op_dur[vi]);
                    q_buf.push(dag.tail[vi]);
                }
                let id_order: Vec<usize> = (0..k).collect();
                let cur_val = eval_1m(&id_order, &r_buf, &p_buf, &q_buf);
                if let Some(res) = carlier_solve(&r_buf, &p_buf, &q_buf, node_budget) {
                    if res.best_val < cur_val {
                        let saved = lines[m2].clone();
                        for pos in 0..k {
                            lines[m2][pos] = saved[res.best_order[pos]];
                        }
                        if dag.heads_tails_excl(data, &lines, &op_dur, usize::MAX) {
                            changed = true;
                        } else {
                            lines[m2] = saved;
                        }
                    }
                }
            }
            if !changed {
                break;
            }
        }
    }

    Graph::new(data, lines)
}

/// Reoptimize top critical bottleneck machines on an existing `Graph` using exact Carlier 1-machine B&B.
/// Works for both `JobShop` and reentrant `FlowShop` (or fixed-routing slice of any graph)!
/// Returns `true` if makespan strictly improved.
pub(crate) fn sbp_reoptimize(
    data: &Data,
    g: &mut Graph,
    max_machines: usize,
    rounds: usize,
    node_budget: usize,
) -> bool {
    let nm = data.m;
    let n = data.ops.len();
    let mut op_dur = vec![0u32; n];
    for v in 1..n {
        op_dur[v] = g.d[v].p;
    }

    // Rank machines by critical load first, then total load.
    let mut crit_load = vec![0u32; nm];
    let mk = g.mk;
    for v in 1..n {
        let nd = g.d[v];
        if nd.r + nd.q == mk {
            crit_load[g.mach[v] as usize] += nd.p;
        }
    }
    let mut order: Vec<usize> = (0..nm).filter(|&m| g.line[m].len() >= 3).collect();
    order.sort_unstable_by(|&a, &b| {
        crit_load[b]
            .cmp(&crit_load[a])
            .then_with(|| g.load[b].cmp(&g.load[a]))
            .then_with(|| a.cmp(&b))
    });
    order.truncate(max_machines);
    if order.is_empty() {
        return false;
    }

    let mut dag = DagBuf::new(n);
    let mut lines = g.line.clone();
    let mut cur_mk = g.mk;
    let mut improved_any = false;
    let mut r_buf = Vec::new();
    let mut p_buf = Vec::new();
    let mut q_buf = Vec::new();

    for _ in 0..rounds {
        let mut improved_round = false;
        for &m in &order {
            if low_fuel() {
                break;
            }
            let k = lines[m].len();
            if k < 3 {
                continue;
            }
            if !dag.heads_tails_excl(data, &lines, &op_dur, m) {
                continue;
            }
            r_buf.clear();
            p_buf.clear();
            q_buf.clear();
            for &v in &lines[m] {
                let vi = v as usize;
                r_buf.push(dag.head[vi]);
                p_buf.push(op_dur[vi]);
                q_buf.push(dag.tail[vi]);
            }
            let id_order: Vec<usize> = (0..k).collect();
            let cur_val = eval_1m(&id_order, &r_buf, &p_buf, &q_buf);
            if let Some(res) = carlier_solve(&r_buf, &p_buf, &q_buf, node_budget) {
                if res.best_val < cur_val {
                    let saved = lines[m].clone();
                    for pos in 0..k {
                        lines[m][pos] = saved[res.best_order[pos]];
                    }
                    if let Some(cand) = Graph::new(data, lines.clone()) {
                        if cand.mk < cur_mk {
                            cur_mk = cand.mk;
                            *g = cand;
                            improved_round = true;
                            improved_any = true;
                            continue;
                        }
                    }
                    lines[m] = saved;
                }
            }
        }
        if !improved_round {
            break;
        }
    }
    improved_any
}
