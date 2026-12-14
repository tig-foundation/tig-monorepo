fn lower_bound(pre: &types::Pre, machines: usize) -> u64 {
    let mut load = vec![0u64; machines];
    let mut longest = 0u64;
    for &product in &pre.job_products {
        let mut total = 0u64;
        for op in &pre.product_ops[product] {
            load[op.machine] += op.pt as u64;
            total += op.pt as u64;
        }
        longest = longest.max(total);
    }
    let mut critical = 0usize;
    for m in 1..machines { if load[m] > load[critical] { critical = m; } }
    if machines == 0 { return longest; }
    let mut tasks: Vec<(u64, u64, u64, usize)> = Vec::new();
    for &product in &pre.job_products {
        let ops = &pre.product_ops[product];
        let total: u64 = ops.iter().map(|o| o.pt as u64).sum();
        let mut head = 0u64;
        for op in ops {
            let p = op.pt as u64;
            if op.machine == critical { tasks.push((head, p, total - head - p, tasks.len())); }
            head += p;
        }
    }
    longest.max(load[critical]).max(preemptive_machine_bound(&mut tasks))
}

fn preemptive_machine_bound(tasks: &mut [(u64, u64, u64, usize)]) -> u64 {
    tasks.sort_unstable_by_key(|&(r, _, _, id)| (r, id));
    let mut ready = std::collections::BinaryHeap::new();
    let mut i = 0usize;
    let mut t = 0u64;
    let mut lb = 0u64;
    while i < tasks.len() || !ready.is_empty() {
        if ready.is_empty() && i < tasks.len() { t = t.max(tasks[i].0); }
        while i < tasks.len() && tasks[i].0 <= t {
            let (_, p, q, id) = tasks[i];
            ready.push((q, std::cmp::Reverse(id), p));
            i += 1;
        }
        let Some((q, id, p)) = ready.pop() else { break };
        if i < tasks.len() && tasks[i].0 < t + p {
            let next = tasks[i].0;
            ready.push((q, id, p - (next - t)));
            t = next;
        } else {
            t += p;
            lb = lb.max(t + q);
        }
    }
    lb
}

pub(super) fn fixed_machine_lower_bound(pre: &super::Pre) -> u64 {
    let mut machines = vec![Vec::new(); pre.num_machines];
    let mut lb = 0;
    for job in &pre.job_ops {
        let work: u64 = job.iter().map(|operation| u64::from(operation[0].1)).sum();
        lb = lb.max(work);
        let mut release = 0;
        for operation in job {
            let (machine, duration) = operation[0];
            let duration = u64::from(duration);
            let tail = work - release - duration;
            let queue = &mut machines[machine];
            queue.push((release, duration, tail, queue.len()));
            release += duration;
        }
    }
    for machine in &mut machines {
        lb = lb.max(preemptive_machine_bound(machine));
    }
    lb
}

// Necessary conditions for a deadline with fixed machine assignments.
// Each machine is sorted once by release and once by remaining job length.
// For every prefix S ordered by deadline d, compute the earliest finish of S.
// If S + i cannot finish by d, i must follow every member of S.
fn tighten_machine(order: &mut [usize], work: &[u64], head: &mut [u64], tail: &[u64], horizon: u64) -> Option<bool> {
    let mut dirty = false;
    let mut by_due = order.to_vec();
    by_due.sort_unstable_by_key(|&i| std::cmp::Reverse(tail[i]));
    order.sort_unstable_by_key(|&i| head[i]);
    let released: Vec<u64> = order.iter().map(|&i| head[i]).collect();
    let mut load = 0;
    for (k, &last) in by_due.iter().enumerate() {
        load += work[last];
        if k + 1 < by_due.len() && tail[by_due[k+1]] == tail[last] { continue; }
        let due = horizon.checked_sub(tail[last])?;
        if load > due { return None; }
        let mut end = 0u64;
        for (j, &op) in order.iter().enumerate() {
            if tail[op] >= tail[last] {
                end = end.max(released[j]) + work[op];
            }
        }
        if end > due { return None; }
        // ECT(S+i) = max(ECT(S), end(prefix+i) + remaining workload).
        let mut t = 0;
        let mut left = load;
        for (j, &op) in order.iter().enumerate() {
            if tail[op] >= tail[last] {
                t = released[j].max(t) + work[op];
                left -= work[op];
            } else if end > head[op] && t.max(released[j]) + work[op] + left > due {
                head[op] = end;
                dirty = true;
                if end + work[op] + tail[op] > horizon { return None; }
            }
        }
    }
    Some(dirty)
}

pub(super) fn misses_deadline(jobs: &[Vec<Vec<(usize, u32)>>], nm: usize, horizon: u64) -> bool {
    let mut machine = vec![Vec::new(); nm];
    let mut p = Vec::new();
    let mut offsets = vec![0];
    let mut r = Vec::new();
    let mut q = Vec::new();
    for job in jobs {
        let total: u64 = job.iter().map(|x| u64::from(x[0].1)).sum();
        if total > horizon { return true; }
        let mut t = 0;
        for op in job {
            let (m, dur) = op[0];
            machine[m].push(p.len());
            p.push(u64::from(dur));
            r.push(t);
            t += u64::from(dur);
            q.push(total - t);
        }
        offsets.push(p.len());
    }
    for _ in 0..3 {
        let mut changed = false;
        for rev in [false,true] {
            let (a,b) = if rev { (&mut q,&r) } else { (&mut r,&q) };
            for group in &mut machine {
                match tighten_machine(group, &p, a, b, horizon) {
                    None => return true,
                    Some(hit) => changed |= hit,
                }
            }
            for edge in offsets.windows(2) {
                let (start, end) = (edge[0],edge[1]);
                let mut t = 0;
                for j in start..end {
                    let i = if rev { end - 1 - (j-start) } else { j };
                    a[i] = a[i].max(t);
                    t = a[i] + p[i];
                    if t + b[i] > horizon { return true; }
                }
            }
        }
        if !changed { break; }
    }
    false
}

struct BoundState<'a> {
    lb: u64,
    triage: Option<&'a super::Triage<'a>>,
    route_weights: Option<&'a std::cell::Cell<u32>>,
    two_machine_seed: bool,
    probe_start: bool,
}

impl<'a> BoundState<'a> {
    fn new(
        pre: &types::Pre, machines: usize, triage: Option<&'a super::Triage<'a>>,
        route_weights: Option<&'a std::cell::Cell<u32>>, two_machine_seed: bool, probe_start: bool,
    ) -> Self {
        Self { lb: lower_bound(pre, machines), triage, route_weights, two_machine_seed, probe_start }
    }

    fn check_triage(&self) -> anyhow::Result<()> {
        if self.triage.map_or(false, |t| t.stop()) { return Err(anyhow::Error::new(BoundReached)); }
        Ok(())
    }

    fn offer(&self, pre: &types::Pre, sol: &tig_challenges::job_scheduling::Solution) -> bool {
        let mut mk = 0u64;
        for (j, ops) in sol.job_schedule.iter().enumerate() {
            let product = pre.job_products[j];
            for (o, &(_, start)) in ops.iter().enumerate() {
                mk = mk.max(start as u64 + pre.product_ops[product][o].pt as u64);
            }
        }
        mk == self.lb
    }
}

#[derive(Debug)]
struct BoundReached;
impl std::fmt::Display for BoundReached {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { f.write_str("bound reached") }
}
impl std::error::Error for BoundReached {}
const START_ITERS: usize = 70_000;
const SEED_ITERS: usize = 140_000;
const FINAL_ITERS: usize = 70_000;
const SBP_INC_ITERS: usize = 23_333;
const DEEP_ITERS: usize = 560_000;
const DIVERSE_STARTS: usize = 3;
const SBP_NODE_BUDGET: usize = 1_200;
const NUM_RESTARTS: usize = 150;
const BASELINE_TRIES: usize = 20;
const REFINE_TRIES: usize = 20;
const SBP_SEED_CYCLES: [usize; 2] = [4, 10];
const SBP_INC_ROUNDS: usize = 4;

mod dual_path_kick {
use super::infra_shared::{eval_disj, eval_disj_without_machine_edges};
use super::types::{DisjSchedule, EvalBuf, NONE_USIZE};

fn critical_swap(
    graph: &DisjSchedule,
    positions: &[usize],
    predecessors: &[usize],
    mut node: usize,
    excluded_machine: Option<usize>,
) -> Option<(usize, usize)> {
    while node != NONE_USIZE {
        let previous = predecessors[node];
        if previous == NONE_USIZE {
            break;
        }
        let machine = graph.node_machine[node];
        if Some(machine) != excluded_machine && graph.node_job[previous] != graph.node_job[node] {
            if let Some(position) = positions[node].checked_sub(1) {
                if graph.machine_seq[machine][position] == previous {
                    return Some((machine, position));
                }
            }
        }
        node = previous;
    }
    None
}

pub(super) fn choose_swaps(
    graph: &DisjSchedule,
    positions: &[usize],
    makespan: u32,
) -> Option<[(usize, usize); 2]> {
    let mut work = EvalBuf::new(graph.n);
    let (checked, last) = eval_disj(graph, &mut work)?;
    if checked != makespan {
        return None;
    }
    let first = critical_swap(graph, positions, &work.best_pred, last, None)?;
    let edge = |(machine, position): (usize, usize)| {
        (graph.machine_seq[machine][position], graph.machine_seq[machine][position + 1])
    };
    let first_edge = edge(first);
    let (remaining, last) = eval_disj_without_machine_edges(graph, &mut work, &[first_edge])?;
    if remaining != makespan {
        return None;
    }
    let second = critical_swap(graph, positions, &work.best_pred, last, Some(first.0))?;
    let (relaxed, _) = eval_disj_without_machine_edges(graph, &mut work, &[first_edge, edge(second)])?;
    // Each reversed pair still orders the outside neighbors transitively.
    // The relaxation screens the move; the caller checks the full swapped graph.
    (relaxed < makespan).then_some([first, second])
}
}
mod terminal_block_permutation {
use super::infra_shared::{disj_to_solution, eval_disj, eval_disj_without_machine_edges};
use super::super::fuel_left;
use super::types::{DisjSchedule, EvalBuf, Pre, NONE_USIZE};
use tig_challenges::job_scheduling::Solution;

const REORDERS: [[usize; 3]; 5] = [[0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]];

#[derive(Clone, Copy, PartialEq, Eq)]
struct Block {
    machine: usize,
    start: usize,
}

impl Block {
    fn operations(self, graph: &DisjSchedule) -> [usize; 3] {
        graph.machine_seq[self.machine][self.start..self.start + 3].try_into().unwrap()
    }

    fn replace(self, graph: &mut DisjSchedule, operations: [usize; 3]) {
        graph.machine_seq[self.machine][self.start..self.start + 3].copy_from_slice(&operations);
    }

    fn internal_edges(self, graph: &DisjSchedule) -> [(usize, usize); 2] {
        let [a, b, c] = self.operations(graph);
        [(a, b), (b, c)]
    }
}

fn critical_blocks(
    graph: &DisjSchedule,
    positions: &[usize],
    previous: &[usize],
    mut node: usize,
    exclude_machine: Option<usize>,
) -> Vec<Block> {
    let mut blocks = Vec::new();
    while node != NONE_USIZE {
        let predecessor = previous[node];
        if predecessor == NONE_USIZE {
            break;
        }
        let machine = graph.node_machine[node];
        let position = positions[node];
        let order = &graph.machine_seq[machine];
        if Some(machine) != exclude_machine
            && position > 0
            && order[position - 1] == predecessor
            && graph.node_job[node] != graph.node_job[predecessor]
        {
            for start in [position.saturating_sub(2), position - 1] {
                let block = Block { machine, start };
                if start + 3 <= order.len() && !blocks.contains(&block) {
                    blocks.push(block);
                }
            }
        }
        node = predecessor;
    }
    blocks
}

struct Best {
    makespan: u32,
    solution: Option<Solution>,
}

fn search(
    pre: &Pre,
    graph: &mut DisjSchedule,
    work: &mut EvalBuf,
    first: Block,
    second: Option<Block>,
    best: &mut Best,
    floor: u64,
) {
    let first_ops = first.operations(graph);
    let second_ops = second.map(|block| block.operations(graph));
    let choices: &[[usize; 3]] = if second.is_some() { &REORDERS } else { &[[0, 1, 2]] };
    'permutations: for permutation in REORDERS {
        first.replace(graph, permutation.map(|position| first_ops[position]));
        for &order in choices {
            if fuel_left() <= floor {
                break 'permutations;
            }
            if let Some((block, ops)) = second.zip(second_ops) {
                block.replace(graph, order.map(|position| ops[position]));
            }
            if let Some((makespan, _)) = eval_disj(graph, work) {
                if makespan < best.makespan {
                    best.makespan = makespan;
                    best.solution = Some(disj_to_solution(pre, graph, &work.start));
                }
            }
        }
    }
    first.replace(graph, first_ops);
    if let Some((block, ops)) = second.zip(second_ops) {
        block.replace(graph, ops);
    }
}

pub(super) fn improve(
    pre: &Pre,
    mut graph: DisjSchedule,
    incumbent_makespan: u32,
    floor: u64,
) -> Option<(Solution, u32)> {
    const FIRST_BLOCKS: usize = 16;
    const SECOND_BLOCKS: usize = 4;
    if graph.node_pt.contains(&0) || fuel_left() <= floor {
        return None;
    }
    let mut positions = vec![0; graph.n];
    for order in &graph.machine_seq {
        for (position, &op) in order.iter().enumerate() {
            positions[op] = position;
        }
    }
    let mut work = EvalBuf::new(graph.n);
    let (makespan, tail) = eval_disj(&graph, &mut work)?;
    let first = critical_blocks(&graph, &positions, &work.best_pred, tail, None);
    let mut best = Best { makespan: makespan.min(incumbent_makespan), solution: None };
    let count = first.len().min(FIRST_BLOCKS);
    for i in 0..count {
        if fuel_left() <= floor {
            break;
        }
        let block = first[i * first.len() / count];
        let [a, b] = block.internal_edges(&graph);
        let (relaxed, tail) = eval_disj_without_machine_edges(&graph, &mut work, &[a, b])?;
        // After reordering, the operations still follow the preceding outside
        // operation and precede the next one, so all retained edges imply a lower bound.
        if relaxed < best.makespan {
            search(pre, &mut graph, &mut work, block, None, &mut best, floor);
            continue;
        }
        let other = critical_blocks(&graph, &positions, &work.best_pred, tail, Some(block.machine));
        let pairs = other.len().min(SECOND_BLOCKS);
        for j in 0..pairs {
            if fuel_left() <= floor {
                break;
            }
            let second = other[j * other.len() / pairs];
            let [c, d] = second.internal_edges(&graph);
            let (relaxed, _) = eval_disj_without_machine_edges(&graph, &mut work, &[a, b, c, d])?;
            if relaxed < best.makespan {
                search(pre, &mut graph, &mut work, block, Some(second), &mut best, floor);
            }
        }
    }
    best.solution.map(|solution| (solution, best.makespan))
}
}
mod terminal_job_shift {
use super::infra_shared::{disj_to_solution, eval_disj};
use super::types::{DisjSchedule, EvalBuf, Pre, NONE_USIZE};
use super::super::fuel_left;
use tig_challenges::job_scheduling::Solution;

pub(super) fn seed(pre: &Pre, graph: &DisjSchedule, fuel_floor: u64) -> Option<(Solution, u32)> {
    const MAX_PROPOSALS: usize = 16;
    if graph.node_pt.contains(&0) || fuel_left() <= fuel_floor {
        return None;
    }
    let mut incumbent = EvalBuf::new(graph.n);
    let (makespan, mut node) = eval_disj(graph, &mut incumbent)?;
    let mut shifts = Vec::new();
    while node != NONE_USIZE {
        let previous = incumbent.best_pred[node];
        if previous == NONE_USIZE {
            break;
        }
        if incumbent.machine_succ[previous] == node && graph.node_job[previous] != graph.node_job[node] {
            let shift = i64::from(incumbent.start[node]) - i64::from(incumbent.start[previous]) + 1;
            shifts.push((shift, graph.node_job[previous], shift));
            shifts.push((shift, graph.node_job[node], -shift));
        }
        node = previous;
    }
    shifts.sort_unstable();
    shifts.dedup();

    let ceiling = makespan.saturating_add((2.0 * pre.avg_op_min).ceil() as u32);
    let mut best = None;
    let mut best_mk = ceiling;
    let mut order: Vec<_> = (0..graph.n).collect();
    let mut job_ready = vec![0u32; graph.num_jobs];
    let mut machine_ready = vec![0u32; graph.num_machines];
    let mut times = vec![0u32; graph.n];
    for (_, selected_job, shift) in shifts.into_iter().take(MAX_PROPOSALS) {
        if fuel_left() <= fuel_floor {
            break;
        }
        // A constant shift keeps the selected job's operations in job order.
        // Processing this total order also fixes a valid order on each machine.
        order.sort_unstable_by_key(|&op| {
            let priority = i64::from(incumbent.start[op]);
            let offset = if graph.node_job[op] == selected_job { shift } else { 0 };
            (priority + offset, op)
        });
        job_ready.fill(0);
        machine_ready.fill(0);
        for &op in &order {
            let job = graph.node_job[op];
            let machine = graph.node_machine[op];
            let start = job_ready[job].max(machine_ready[machine]);
            let end = start.checked_add(graph.node_pt[op])?;
            times[op] = start;
            job_ready[job] = end;
            machine_ready[machine] = end;
        }
        let candidate_mk = job_ready.iter().copied().max()?;
        if candidate_mk <= best_mk && (best.is_none() || candidate_mk < best_mk) {
            best_mk = candidate_mk;
            best = Some((disj_to_solution(pre, graph, &times), candidate_mk));
        }
    }
    best
}
}
mod terminal_joint_swap {
use super::infra_shared::{disj_to_solution, eval_disj};
use super::types::{DisjSchedule, EvalBuf, Pre, NONE_USIZE};
use super::super::fuel_left;
use tig_challenges::job_scheduling::Solution;

#[derive(Clone, Copy)]
struct Exchange {
    machine: usize,
    first: usize,
    second: usize,
    first_position: usize,
    second_position: usize,
}

impl Exchange {
    fn new(graph: &DisjSchedule, positions: &[usize], first: usize, second: usize) -> Self {
        Self {
            machine: graph.node_machine[first],
            first,
            second,
            first_position: positions[first],
            second_position: positions[second],
        }
    }

    fn compatible(self, other: Self) -> bool {
        self.machine != other.machine
            && self.first.cmp(&other.first) == self.second.cmp(&other.second)
    }

    fn swap(self, graph: &mut DisjSchedule) {
        graph.machine_seq[self.machine].swap(self.first_position, self.second_position);
    }
}

fn matched_exchanges(graph: &DisjSchedule, positions: &[usize], anchor: Exchange) -> Vec<Exchange> {
    const MAX_MACHINES: usize = 4;
    let first_job = graph.node_job[anchor.first];
    let second_job = graph.node_job[anchor.second];
    let mut choices = Vec::new();
    for first in graph.job_offsets[first_job]..graph.job_offsets[first_job+1] {
        for second in graph.job_offsets[second_job]..graph.job_offsets[second_job+1] {
            if graph.node_machine[first] != graph.node_machine[second] {
                continue;
            }
            let exchange = Exchange::new(graph, positions, first, second);
            if anchor.compatible(exchange) {
                choices.push(exchange);
            }
        }
    }
    choices.sort_unstable_by_key(|exchange| {
        (
            exchange.first_position.abs_diff(exchange.second_position),
            exchange.first.abs_diff(anchor.first) + exchange.second.abs_diff(anchor.second),
            exchange.first,
            exchange.second,
        )
    });
    let mut selected = vec![anchor];
    for choice in choices {
        if selected.iter().all(|&prior| choice.compatible(prior)) {
            selected.push(choice);
            if selected.len() == MAX_MACHINES {
                break;
            }
        }
    }
    selected
}

pub(super) fn seed(pre: &Pre, mut graph: DisjSchedule, fuel_floor: u64) -> Option<(Solution, u32)> {
    const MAX_ANCHORS: usize = 8;
    if graph.node_pt.contains(&0) || fuel_left() <= fuel_floor {
        return None;
    }
    let mut work = EvalBuf::new(graph.n);
    let (makespan, mut node) = eval_disj(&graph, &mut work)?;
    let mut anchors = Vec::new();
    let mut job_pairs = Vec::new();
    let mut positions = vec![0; graph.n];
    for order in &graph.machine_seq {
        for (position, &op) in order.iter().enumerate() {
            positions[op] = position;
        }
    }
    while node != NONE_USIZE && anchors.len() < MAX_ANCHORS {
        let earlier = work.best_pred[node];
        if earlier == NONE_USIZE {
            break;
        }
        let (first_job, second_job) = (graph.node_job[earlier], graph.node_job[node]);
        let pair = (first_job.min(second_job), first_job.max(second_job));
        if work.machine_succ[earlier] == node && first_job != second_job && !job_pairs.contains(&pair) {
            job_pairs.push(pair);
            anchors.push(Exchange::new(&graph, &positions, earlier, node));
        }
        node = earlier;
    }

    let mut best = None;
    let mut ceiling = makespan.saturating_add((makespan / 200).max(1));
    for anchor in anchors {
        let exchanges = matched_exchanges(&graph, &positions, anchor);
        for mask in 1..(1usize << (exchanges.len()-1)) {
            if fuel_left() <= fuel_floor {
                return best;
            }
            let selected = exchanges[1..].iter().enumerate()
                .filter_map(|(i, exchange)| (mask & (1 << i) != 0).then_some(exchange));
            anchor.swap(&mut graph);
            for exchange in selected.clone() {
                exchange.swap(&mut graph);
            }
            if let Some((candidate, _)) = eval_disj(&graph, &mut work) {
                if candidate <= ceiling && (best.is_none() || candidate < ceiling) {
                    ceiling = candidate;
                    best = Some((disj_to_solution(pre, &graph, &work.start), candidate));
                }
            }
            for exchange in selected {
                exchange.swap(&mut graph);
            }
            anchor.swap(&mut graph);
        }
    }
    best
}
}
mod terminal_relink {
use super::infra_shared::disj_to_solution;
use super::types::{DisjSchedule, Pre, NONE_USIZE};
use super::super::fuel_left;
use tig_challenges::job_scheduling::Solution;

fn chronological_order(graph: &DisjSchedule, solution: &Solution) -> Vec<usize> {
    let mut order: Vec<_> = (0..graph.n).collect();
    order.sort_unstable_by_key(|&op| {
        (solution.job_schedule[graph.node_job[op]][graph.node_op[op]].1, op)
    });
    order
}

fn changed_prefixes(graph: &DisjSchedule, donor: &[usize], guide: &[usize]) -> Vec<usize> {
    let mut prev = vec![NONE_USIZE; graph.n];
    let mut next = vec![NONE_USIZE; graph.n];
    let mut last = vec![NONE_USIZE; graph.num_machines];
    for &op in donor {
        let tail = &mut last[graph.node_machine[op]];
        prev[op] = *tail;
        if *tail != NONE_USIZE {
            next[*tail] = op;
        }
        *tail = op;
    }

    let mut changes = Vec::new();
    for (index, &op) in guide.iter().enumerate() {
        let predecessor = prev[op];
        let successor = next[op];
        // Only taking an operation from inside its remaining machine order changes an arc.
        if predecessor != NONE_USIZE {
            next[predecessor] = successor;
            changes.push(index + 1);
        }
        if successor != NONE_USIZE {
            prev[successor] = predecessor;
        }
    }
    // After the last change, the machine order is already that of the guide.
    changes.pop();
    changes
}

fn common_path_reaches(
    graph: &DisjSchedule,
    current_order: &[usize],
    guide_order: &[usize],
    makespan: u32,
) -> bool {
    let mut guide_rank = vec![0; graph.n];
    for (rank, &op) in guide_order.iter().enumerate() {
        guide_rank[op] = rank;
    }
    let mut common_predecessor = vec![NONE_USIZE; graph.n];
    for order in &graph.machine_seq {
        for pair in order.windows(2) {
            if guide_rank[pair[0]] < guide_rank[pair[1]] {
                common_predecessor[pair[1]] = pair[0];
            }
        }
    }
    let mut job_ready = vec![0u32; graph.num_jobs];
    let mut finish = vec![0u32; graph.n];
    for &op in current_order {
        let job = graph.node_job[op];
        let mut start = job_ready[job];
        let predecessor = common_predecessor[op];
        if predecessor != NONE_USIZE {
            start = start.max(finish[predecessor]);
        }
        let end = start.saturating_add(graph.node_pt[op]);
        if end >= makespan {
            return true;
        }
        finish[op] = end;
        job_ready[job] = end;
    }
    false
}

pub(super) fn seed<const STRICT: bool>(
    pre: &Pre,
    graph: &DisjSchedule,
    incumbent: &Solution,
    earlier: &Solution,
    makespan: u32,
    fuel_floor: u64,
) -> Option<(Solution, u32)> {
    const SAMPLES_PER_DIRECTION: usize = 24;
    if graph.node_pt.contains(&0) || fuel_left() <= fuel_floor {
        return None;
    }
    let current_order = chronological_order(graph, incumbent);
    let earlier_order = chronological_order(graph, earlier);
    // A mixed prefix preserves every precedence shared by both parents.
    if STRICT && common_path_reaches(graph, &current_order, &earlier_order, makespan) {
        return None;
    }
    let mut rank = vec![0; graph.n];
    let mut job_ready = vec![0u32; graph.num_jobs];
    let mut machine_ready = vec![0u32; graph.num_machines];
    let mut starts = vec![0u32; graph.n];
    let mut best = None;
    let mut ceiling = if STRICT {
        makespan.checked_sub(1)?
    } else {
        makespan.saturating_add(makespan.div_ceil(400))
    };

    for (donor, guide) in [(&current_order, &earlier_order), (&earlier_order, &current_order)] {
        for (index, &op) in guide.iter().enumerate() {
            rank[op] = index;
        }
        let changed = changed_prefixes(graph, donor, guide);
        let sample_count = SAMPLES_PER_DIRECTION.min(changed.len());
        for sample in 0..sample_count {
            if fuel_left() <= fuel_floor {
                return best;
            }
            let prefix = changed[sample * changed.len() / sample_count];
            job_ready.fill(0);
            machine_ready.fill(0);
            // Each predecessor of a guide-prefix operation is also in that prefix.
            // The rest of each job keeps its order in the donor.
            let order = guide[..prefix].iter().copied()
                .chain(donor.iter().copied().filter(|&op| rank[op] >= prefix));
            for op in order {
                let job = graph.node_job[op];
                let machine = graph.node_machine[op];
                let start = job_ready[job].max(machine_ready[machine]);
                let end = start.checked_add(graph.node_pt[op])?;
                starts[op] = start;
                job_ready[job] = end;
                machine_ready[machine] = end;
            }
            let candidate = job_ready.iter().copied().max()?;
            if candidate <= ceiling && (best.is_none() || candidate < ceiling) {
                ceiling = candidate;
                best = Some((disj_to_solution(pre, graph, &starts), candidate));
            }
        }
    }
    best
}
}
mod terminal_route_weights {
use super::infra_shared::build_disj_from_solution;
use super::super::{checked_makespan, fuel_left, FUEL_STOP};
use super::types::{DisjSchedule, Pre, NONE_USIZE};
use std::collections::BTreeMap;
use tig_challenges::job_scheduling::{Challenge, Solution};

const MAX_ROUNDS: usize = 4;
const WORK_CAP: u64 = 400_000_000;
const SAVE_FLOOR: u64 = FUEL_STOP + 100_000_000;

struct FixedOrder {
    predecessors: Vec<[usize; 2]>,
    topo: Vec<usize>,
}

impl FixedOrder {
    fn new(graph: &DisjSchedule, incumbent: &Solution) -> Self {
        let n = graph.n;
        let mut predecessors = vec![[n; 2]; n];
        for (op, &next) in graph.job_succ.iter().enumerate() {
            if next != NONE_USIZE {
                predecessors[next][0] = op;
            }
        }
        for sequence in &graph.machine_seq {
            for pair in sequence.windows(2) {
                predecessors[pair[1]][1] = pair[0];
            }
        }

        // Every arc strictly advances time in the checked positive-duration
        // incumbent. A start-time sort is therefore a topological order.
        let mut topo: Vec<_> = (0..n).collect();
        topo.sort_unstable_by_key(|&op| {
            (incumbent.job_schedule[graph.node_job[op]][graph.node_op[op]].1, op)
        });
        Self { predecessors, topo }
    }

    fn evaluate(&self, durations: &[u32], ends: &mut [u32], cutoff: u32) -> Option<(u32, usize)> {
        let mut makespan = 0;
        let mut sink = 0;
        for &op in &self.topo {
            let [job, machine] = self.predecessors[op];
            let finish = ends[job].max(ends[machine]) + durations[op];
            if finish >= cutoff {
                return None;
            }
            ends[op] = finish;
            if finish > makespan {
                makespan = finish;
                sink = op;
            }
        }
        Some((makespan, sink))
    }

    fn mark_path(&self, ends: &[u32], mut op: usize, path: &mut [bool]) {
        path.fill(false);
        while op < path.len() {
            path[op] = true;
            let [job, machine] = self.predecessors[op];
            op = if ends[job] >= ends[machine] { job } else { machine };
        }
    }
}

fn swap_weights(durations: &mut [u32], first: usize, second: usize, width: usize) {
    let (left, right) = durations.split_at_mut(second);
    left[first..first + width].swap_with_slice(&mut right[..width]);
}

pub(super) fn refine(
    pre: &Pre,
    challenge: &Challenge,
    incumbent: &Solution,
    incumbent_mk: u32,
) -> Option<(Solution, u32)> {
    let entry = fuel_left();
    if entry <= SAVE_FLOOR + 50_000_000 || pre.total_ops > 3000 {
        return None;
    }
    let floor = entry.saturating_sub(WORK_CAP).max(SAVE_FLOOR);
    if checked_makespan(challenge, incumbent).ok()? != incumbent_mk {
        return None;
    }
    let graph = build_disj_from_solution(pre, challenge, incumbent).ok()?;
    if graph.node_pt.contains(&0)
        || graph.node_pt.iter().map(|&pt| u64::from(pt)).sum::<u64>() >= u64::from(u32::MAX)
    {
        return None;
    }
    let mut groups = BTreeMap::<&[usize], Vec<usize>>::new();
    for job in 0..graph.num_jobs {
        let range = graph.job_offsets[job]..graph.job_offsets[job + 1];
        if !range.is_empty() {
            groups.entry(&graph.node_machine[range]).or_default().push(job);
        }
    }
    if !groups.values().any(|jobs| jobs.len() >= 2) {
        return None;
    }

    let order = FixedOrder::new(&graph, incumbent);
    let mut durations = graph.node_pt.clone();
    let mut ends = vec![0; graph.n + 1];
    let mut path = vec![false; graph.n];
    let mut slot_to_job: Vec<_> = (0..graph.num_jobs).collect();
    let (mut current_mk, mut sink) = order.evaluate(&durations, &mut ends, u32::MAX)?;
    let mut changed = false;
    for _ in 0..MAX_ROUNDS {
        if fuel_left() <= floor {
            break;
        }
        order.mark_path(&ends, sink, &mut path);
        let mut best = None;
        let mut best_mk = current_mk;
        'groups: for (&route, jobs) in &groups {
            let width = route.len();
            for (index, &a_job) in jobs.iter().enumerate() {
                let a = graph.job_offsets[a_job];
                for &b_job in &jobs[index + 1..] {
                    if fuel_left() <= floor {
                        break 'groups;
                    }
                    let b = graph.job_offsets[b_job];
                    if durations[a..a + width] == durations[b..b + width] {
                        continue;
                    }
                    let mut path_length = i64::from(current_mk);
                    for i in 0..width {
                        let shift = i64::from(durations[b + i]) - i64::from(durations[a + i]);
                        path_length += shift * (path[a + i] as i64 - path[b + i] as i64);
                    }
                    // Changing node weights leaves every path present.
                    if path_length >= i64::from(best_mk) {
                        continue;
                    }
                    swap_weights(&mut durations, a, b, width);
                    if let Some((mk, _)) = order.evaluate(&durations, &mut ends, best_mk) {
                        best_mk = mk;
                        best = Some((a_job, b_job, a, b, width));
                    }
                    swap_weights(&mut durations, a, b, width);
                }
            }
        }
        let Some((a_job, b_job, a, b, width)) = best else {
            break;
        };
        swap_weights(&mut durations, a, b, width);
        slot_to_job.swap(a_job, b_job);
        (current_mk, sink) = order.evaluate(&durations, &mut ends, u32::MAX)?;
        debug_assert_eq!(current_mk, best_mk);
        changed = true;
    }

    if !changed || current_mk >= incumbent_mk || fuel_left() <= SAVE_FLOOR {
        return None;
    }
    // A final unsuccessful scan can leave the trial's end times in the buffer.
    let (replayed_mk, _) = order.evaluate(&durations, &mut ends, u32::MAX)?;
    if replayed_mk != current_mk {
        return None;
    }
    let mut job_schedule = vec![Vec::new(); graph.num_jobs];
    for (slot, job) in slot_to_job.into_iter().enumerate() {
        let range = graph.job_offsets[slot]..graph.job_offsets[slot + 1];
        job_schedule[job] = range
            .map(|op| (graph.node_machine[op], ends[op] - durations[op]))
            .collect();
    }
    let candidate = Solution { job_schedule };
    (checked_makespan(challenge, &candidate).ok() == Some(current_mk)
        && fuel_left() > FUEL_STOP)
        .then_some((candidate, current_mk))
}
}
mod terminal_rescue {
use tig_challenges::job_scheduling::Solution;

use super::infra_shared::{disj_to_solution, eval_disj};
use super::job_shop::rebuild_machine_pred_nodes;
use super::types::{DisjSchedule, EvalBuf, Pre, NONE_USIZE};
use super::super::fuel_left;

fn active_pass(
    pre: &Pre,
    graph: &DisjSchedule,
    incumbent: &Solution,
    reverse: bool,
    floor: u64,
) -> Option<(Solution, u32)> {
    let mut order: Vec<_> = (0..graph.n).collect();
    order.sort_unstable_by_key(|&node| {
        let start = incumbent.job_schedule[graph.node_job[node]][graph.node_op[node]].1;
        (start, node)
    });
    if reverse {
        order.reverse();
    }
    let mut starts = vec![0u32; graph.n];
    let mut ready = vec![0u32; graph.num_jobs];
    let mut calendars = vec![Vec::new(); graph.num_machines];
    for node in order {
        if fuel_left() <= floor {
            return None;
        }
        let job = graph.node_job[node];
        let duration = graph.node_pt[node];
        let calendar = &mut calendars[graph.node_machine[node]];
        let mut start = ready[job];
        let mut position = calendar.len();
        for (index, &(busy_start, busy_end)) in calendar.iter().enumerate() {
            if start.checked_add(duration)? <= busy_start {
                position = index;
                break;
            }
            start = start.max(busy_end);
        }
        let end = start.checked_add(duration)?;
        calendar.insert(position, (start, end));
        ready[job] = end;
        starts[node] = start;
    }
    let makespan = ready.into_iter().max().unwrap_or(0);
    if reverse {
        // Reflect the reverse-time schedule to restore each job's precedence.
        for (start, &duration) in starts.iter_mut().zip(&graph.node_pt) {
            *start = makespan.checked_sub(*start)?.checked_sub(duration)?;
        }
    }
    Some((disj_to_solution(pre, graph, &starts), makespan))
}

pub(super) fn justify(
    pre: &Pre,
    graph: &DisjSchedule,
    incumbent: &Solution,
    mut best_makespan: u32,
    floor: u64,
    qualifies: &dyn Fn(u32) -> bool,
) -> Option<Solution> {
    let mut best = None;
    for _ in 0..16 {
        let current = best.as_ref().unwrap_or(incumbent);
        let Some((forward, forward_mk)) = active_pass(pre, graph, current, false, floor) else { break };
        if forward_mk < best_makespan && qualifies(forward_mk) {
            return Some(forward);
        }
        let backward = active_pass(pre, graph, &forward, true, floor)
            .filter(|(_, backward_mk)| *backward_mk < forward_mk);
        let backward_improved = backward.is_some();
        let (candidate, makespan) = backward.unwrap_or((forward, forward_mk));
        if makespan >= best_makespan {
            break;
        }
        best = Some(candidate);
        best_makespan = makespan;
        if qualifies(makespan) || !backward_improved {
            break;
        }
    }
    best
}

fn critical_nodes(graph: &DisjSchedule, work: &EvalBuf, makespan: u32) -> Vec<bool> {
    let mut machine_predecessor = vec![NONE_USIZE; graph.n];
    rebuild_machine_pred_nodes(graph, &mut machine_predecessor);
    let mut stack = (0..graph.n).filter(|&node| {
        work.start[node].saturating_add(graph.node_pt[node]) == makespan
    }).collect::<Vec<_>>();
    let mut critical = vec![false; graph.n];
    while let Some(node) = stack.pop() {
        if critical[node] {
            continue;
        }
        critical[node] = true;
        let job_predecessor = if graph.indeg_job[node] == 0 { NONE_USIZE } else { node - 1 };
        for predecessor in [job_predecessor, machine_predecessor[node]] {
            if predecessor != NONE_USIZE
                && work.start[predecessor].saturating_add(graph.node_pt[predecessor]) == work.start[node]
            {
                stack.push(predecessor);
            }
        }
    }
    critical
}

pub(super) fn insert(
    pre: &Pre,
    mut graph: DisjSchedule,
    incumbent_makespan: u32,
    floor: u64,
    qualifies: &dyn Fn(u32) -> bool,
) -> Option<Solution> {
    let mut work = EvalBuf::new(graph.n);
    let (mut makespan, _) = eval_disj(&graph, &mut work)?;
    for _ in 0..4 {
        if fuel_left() <= floor || qualifies(makespan) {
            break;
        }
        let critical = critical_nodes(&graph, &work, makespan);
        let mut best = makespan;
        let mut accepted = None;
        for (node, &is_critical) in critical.iter().enumerate() {
            if fuel_left() <= floor || qualifies(best) {
                break;
            }
            if !is_critical {
                continue;
            }
            let machine = graph.node_machine[node];
            let origin = graph.machine_seq[machine].iter().position(|&entry| entry == node)?;
            graph.machine_seq[machine].remove(origin);
            for destination in 0..=graph.machine_seq[machine].len() {
                if fuel_left() <= floor {
                    break;
                }
                if destination == origin {
                    continue;
                }
                graph.machine_seq[machine].insert(destination, node);
                let trial = eval_disj(&graph, &mut work).map(|(makespan, _)| makespan);
                graph.machine_seq[machine].remove(destination);
                if let Some(trial) = trial.filter(|&trial| trial < best) {
                    best = trial;
                    accepted = Some((machine, origin, destination));
                    if qualifies(best) {
                        break;
                    }
                }
            }
            graph.machine_seq[machine].insert(origin, node);
        }
        if let Some((machine, origin, destination)) = accepted {
            let node = graph.machine_seq[machine].remove(origin);
            graph.machine_seq[machine].insert(destination, node);
        }
        (makespan, _) = eval_disj(&graph, &mut work)?;
        if accepted.is_none() {
            break;
        }
    }
    (makespan < incumbent_makespan).then(|| disj_to_solution(pre, &graph, &work.start))
}
}
mod terminal_time_window {
use std::cmp::Reverse;
use std::collections::{BinaryHeap, VecDeque};

use super::infra_shared::{disj_to_solution, eval_disj};
use super::super::fuel_left;
use super::types::{DisjSchedule, EvalBuf, Pre, NONE_USIZE};
use tig_challenges::job_scheduling::Solution;

const VISIT_LIMIT: usize = 8_000;
const DEPTH_LIMIT: usize = 1_024;

#[derive(Clone, Copy, PartialEq, Eq)]
struct Block {
    machine: usize,
    start: usize,
    end: usize,
}

fn collect_blocks(graph: &DisjSchedule, starts: &[u32], begin: u32, end: u32) -> Vec<Block> {
    graph.machine_seq.iter().enumerate().filter_map(|(machine, nodes)| {
        let start = nodes.partition_point(|&node| starts[node] + graph.node_pt[node] <= begin);
        let end = nodes.partition_point(|&node| starts[node] < end);
        (end >= start + 2).then_some(Block { machine, start, end })
    }).collect()
}

struct FixedGraph {
    successors: Vec<Vec<usize>>,
    topological: Vec<usize>,
    earliest: Vec<i32>,
    latest: Vec<i32>,
}

impl FixedGraph {
    fn new(graph: &DisjSchedule, blocks: &[Block], target: i32) -> Option<Self> {
        let mut successors = vec![Vec::new(); graph.n];
        let mut indegree = vec![0; graph.n];
        let mut add = |u: usize, v: usize| {
            successors[u].push(v);
            indegree[v] += 1;
        };
        for (node, &successor) in graph.job_succ.iter().enumerate() {
            if successor != NONE_USIZE {
                add(node, successor);
            }
        }
        let mut blocks = blocks.iter().peekable();
        for (machine, order) in graph.machine_seq.iter().enumerate() {
            if let Some(block) = blocks.next_if(|block| block.machine == machine) {
                for pair in order[..block.start].windows(2).chain(order[block.end..].windows(2)) {
                    add(pair[0], pair[1]);
                }
                for &op in &order[block.start..block.end] {
                    if block.start > 0 {
                        add(order[block.start - 1], op);
                    }
                    if block.end < order.len() {
                        add(op, order[block.end]);
                    }
                }
            } else {
                for pair in order.windows(2) {
                    add(pair[0], pair[1]);
                }
            }
        }
        let mut earliest = vec![0i32; graph.n];
        let mut topological = Vec::with_capacity(graph.n);
        let mut ready: Vec<usize> = indegree.iter().enumerate()
            .filter_map(|(node, &degree)| (degree == 0).then_some(node)).collect();
        while let Some(node) = ready.pop() {
            topological.push(node);
            let finish = earliest[node] + graph.node_pt[node] as i32;
            if finish > target {
                return None;
            }
            for &next in &successors[node] {
                earliest[next] = earliest[next].max(finish);
                indegree[next] -= 1;
                if indegree[next] == 0 {
                    ready.push(next);
                }
            }
        }
        if topological.len() != graph.n {
            return None;
        }
        let mut latest = vec![target; graph.n];
        for &node in topological.iter().rev() {
            let finish = successors[node].iter().fold(target, |end, &next| end.min(latest[next]));
            latest[node] = finish - graph.node_pt[node] as i32;
        }
        Some(Self { successors, topological, earliest, latest })
    }
}

#[derive(Clone)]
struct Domains {
    earliest: Vec<i32>,
    latest: Vec<i32>,
    orders: Vec<i8>,
}

#[derive(Clone, Copy)]
struct Lag {
    node: usize,
    duration: i32,
}

#[derive(Clone, Copy)]
struct Partner {
    node: usize,
    pair: usize,
    direction: i8,
}

struct WindowModel {
    duration: Vec<i32>,
    machines: Vec<Vec<usize>>,
    successors: Vec<Vec<Lag>>,
    predecessors: Vec<Vec<Lag>>,
    pairs: Vec<(usize, usize)>,
    partners: Vec<Vec<Partner>>,
}

impl WindowModel {
    fn new(
        graph: &DisjSchedule, fixed: &FixedGraph, blocks: &[Block], floor: u64,
    ) -> Option<(Self, Domains, Vec<usize>)> {
        let mut active: Vec<usize> = blocks.iter().flat_map(|block| {
            graph.machine_seq[block.machine][block.start..block.end].iter().copied()
        }).collect();
        active.sort_unstable();
        let mut local = vec![NONE_USIZE; graph.n];
        for (i, &node) in active.iter().enumerate() {
            local[node] = i;
        }
        let duration = active.iter().map(|&node| graph.node_pt[node] as i32).collect();
        let earliest = active.iter().map(|&node| fixed.earliest[node]).collect();
        let latest = active.iter().map(|&node| fixed.latest[node]).collect();
        let machines: Vec<Vec<usize>> = blocks.iter().map(|block| {
            graph.machine_seq[block.machine][block.start..block.end].iter()
                .map(|&node| local[node]).collect()
        }).collect();
        let mut successors = vec![Vec::new(); active.len()];
        let mut predecessors = vec![Vec::new(); active.len()];
        let mut position = vec![0; graph.n];
        for (i, &node) in fixed.topological.iter().enumerate() {
            position[node] = i;
        }
        let last = active.iter().map(|&node| position[node]).max()?;
        let mut distance = vec![-1; graph.n];
        for (i, &source) in active.iter().enumerate() {
            if i % 16 == 0 && fuel_left() <= floor {
                return None;
            }
            distance.fill(-1);
            distance[source] = 0;
            for &node in &fixed.topological[position[source]..=last] {
                let lag = distance[node];
                if lag < 0 {
                    continue;
                }
                let dest = local[node];
                if node != source && dest != NONE_USIZE {
                    // A path through another mutable operation is represented by
                    // successive constraints, so stop at the next mutable operation.
                    successors[i].push(Lag { node: dest, duration: lag });
                    predecessors[dest].push(Lag { node: i, duration: lag });
                } else {
                    let finish = lag + graph.node_pt[node] as i32;
                    for &next in &fixed.successors[node] {
                        distance[next] = distance[next].max(finish);
                    }
                }
            }
        }
        let mut pairs = Vec::new();
        let mut partners = vec![Vec::new(); active.len()];
        for machine in &machines {
            for (i, &before) in machine.iter().enumerate() {
                for &after in &machine[i + 1..] {
                    let pair = pairs.len();
                    pairs.push((before, after));
                    partners[before].push(Partner { node: after, pair, direction: 1 });
                    partners[after].push(Partner { node: before, pair, direction: -1 });
                }
            }
        }
        let domains = Domains { earliest, latest, orders: vec![0; pairs.len()] };
        let model = Self { duration, machines, successors, predecessors, pairs, partners };
        Some((model, domains, local))
    }
}

struct PreemptiveWork {
    arrivals: Vec<(i32, usize)>,
    pending: BinaryHeap<Reverse<(i32, usize, i32)>>,
}

impl PreemptiveWork {
    fn new() -> Self {
        Self { arrivals: Vec::new(), pending: BinaryHeap::new() }
    }

    fn fits(&mut self, nodes: &[usize], earliest: &[i32], latest: &[i32], duration: impl Fn(usize) -> i32) -> bool {
        self.arrivals.clear();
        self.arrivals.extend(nodes.iter().map(|&node| (earliest[node], node)));
        self.arrivals.sort_unstable();
        self.pending.clear();
        let mut time = 0;
        let mut next = 0;
        while next < self.arrivals.len() || !self.pending.is_empty() {
            if self.pending.is_empty() {
                time = time.max(self.arrivals[next].0);
            }
            while next < self.arrivals.len() && self.arrivals[next].0 <= time {
                let node = self.arrivals[next].1;
                self.pending.push(Reverse((latest[node] + duration(node), node, duration(node))));
                next += 1;
            }
            let Reverse((deadline, node, mut remaining)) = self.pending.pop().unwrap();
            if let Some(&(arrival, _)) = self.arrivals.get(next).filter(|&&(arrival, _)| arrival < time + remaining) {
                remaining -= arrival - time;
                time = arrival;
                self.pending.push(Reverse((deadline, node, remaining)));
            } else {
                time += remaining;
                if time > deadline {
                    return false;
                }
            }
        }
        true
    }
}

struct SearchWork {
    queue: VecDeque<usize>,
    queued: Vec<bool>,
    preemptive: PreemptiveWork,
    visits: usize,
    floor: u64,
}

impl SearchWork {
    fn new(nodes: usize, floor: u64) -> Self {
        Self {
            queue: VecDeque::with_capacity(nodes), queued: vec![false; nodes],
            preemptive: PreemptiveWork::new(), visits: 0, floor,
        }
    }

    fn push(&mut self, node: usize) {
        if !self.queued[node] {
            self.queue.push_back(node);
            self.queued[node] = true;
        }
    }

    fn clear(&mut self) {
        self.queue.clear();
        self.queued.fill(false);
    }

    fn available(&self) -> bool {
        self.visits < VISIT_LIMIT && fuel_left() > self.floor
    }
}

impl Domains {
    fn tighten(&mut self, node: usize, earliest: i32, latest: i32, work: &mut SearchWork) -> bool {
        let new_earliest = earliest.max(self.earliest[node]);
        let new_latest = latest.min(self.latest[node]);
        if new_earliest > new_latest {
            return false;
        }
        if (new_earliest, new_latest) != (self.earliest[node], self.latest[node]) {
            self.earliest[node] = new_earliest;
            self.latest[node] = new_latest;
            work.push(node);
        }
        true
    }

    fn add_order(&mut self, before: usize, after: usize, duration: i32, work: &mut SearchWork) -> bool {
        self.tighten(after, self.earliest[before] + duration, i32::MAX, work)
            && self.tighten(before, i32::MIN, self.latest[after] - duration, work)
    }
}

impl WindowModel {
    fn propagate(&self, domains: &mut Domains, work: &mut SearchWork) -> bool {
        while let Some(node) = work.queue.pop_front() {
            work.queued[node] = false;
            if work.visits == VISIT_LIMIT || (work.visits % 64 == 0 && fuel_left() <= work.floor) {
                return false;
            }
            work.visits += 1;
            for &arc in &self.successors[node] {
                if !domains.tighten(arc.node, domains.earliest[node] + arc.duration, i32::MAX, work) {
                    return false;
                }
            }
            for &arc in &self.predecessors[node] {
                if !domains.tighten(arc.node, i32::MIN, domains.latest[node] - arc.duration, work) {
                    return false;
                }
            }
            for &Partner { node: other, pair, direction } in &self.partners[node] {
                let finish = domains.earliest[node] + self.duration[node];
                let other_finish = domains.earliest[other] + self.duration[other];
                let order = domains.orders[pair] * direction;
                let valid = match order {
                    1 => domains.tighten(other, finish, i32::MAX, work),
                    -1 => domains.tighten(other, i32::MIN, domains.latest[node] - self.duration[other], work),
                    _ if finish > domains.latest[other] => {
                        domains.orders[pair] = -direction;
                        domains.add_order(other, node, self.duration[other], work)
                    }
                    _ if other_finish > domains.latest[node] => {
                        domains.orders[pair] = direction;
                        domains.add_order(node, other, self.duration[node], work)
                    }
                    _ => true,
                };
                if !valid {
                    return false;
                }
            }
        }
        true
    }

    fn conflict(&self, domains: &Domains) -> Option<usize> {
        let mut best = None;
        for (i, &(before, after)) in self.pairs.iter().enumerate() {
            let end_before = domains.earliest[before] + self.duration[before];
            let end_after = domains.earliest[after] + self.duration[after];
            if domains.orders[i] != 0 || end_before <= domains.earliest[after] || end_after <= domains.earliest[before] {
                continue;
            }
            let forward = domains.latest[after] - end_before;
            let reverse = domains.latest[before] - end_after;
            let key = (forward.min(reverse), forward.max(reverse), -(self.duration[before] + self.duration[after]), i);
            if best.is_none_or(|previous| key < previous) {
                best = Some(key);
            }
        }
        best.map(|(_, _, _, pair)| pair)
    }

    fn search(&self, initial: Domains, work: &mut SearchWork) -> Option<Vec<i32>> {
        let mut pending = vec![(initial, None::<(usize, i8)>, 0)];
        while let Some((mut domains, decision, depth)) = pending.pop() {
            if !work.available() {
                break;
            }
            work.clear();
            if let Some((pair, direction)) = decision {
                let (a, b) = self.pairs[pair];
                let (before, after) = if direction == 1 { (a, b) } else { (b, a) };
                domains.orders[pair] = direction;
                if !domains.add_order(before, after, self.duration[before], work) {
                    continue;
                }
            } else {
                for node in 0..self.duration.len() {
                    work.push(node);
                }
            }
            if !self.propagate(&mut domains, work) {
                continue;
            }
            let Some(pair) = self.conflict(&domains) else {
                return Some(domains.earliest);
            };
            if depth == DEPTH_LIMIT || self.machines.iter().any(|machine| {
                !work.preemptive.fits(machine, &domains.earliest, &domains.latest, |op| self.duration[op])
            }) {
                continue;
            }
            // Follow the incumbent order first. Keep the alternative so local
            // conflicts can be repaired by changes across several machines.
            pending.push((domains.clone(), Some((pair, -1)), depth + 1));
            pending.push((domains, Some((pair, 1)), depth + 1));
        }
        None
    }
}

fn proposal(
    graph: &DisjSchedule, blocks: &[Block], target: i32, floor: u64, work: &mut PreemptiveWork,
) -> Option<(Vec<i32>, Vec<usize>)> {
    let fixed = FixedGraph::new(graph, blocks, target)?;
    if blocks.iter().any(|block| {
        !work.fits(
            &graph.machine_seq[block.machine][block.start..block.end], &fixed.earliest, &fixed.latest,
            |op| graph.node_pt[op] as i32,
        )
    }) {
        return None;
    }
    let (model, domains, local) = WindowModel::new(graph, &fixed, blocks, floor)?;
    let mut search = SearchWork::new(model.duration.len(), floor);
    model.search(domains, &mut search).map(|start| (start, local))
}

pub(super) fn improve(
    pre: &Pre, mut graph: DisjSchedule, incumbent_makespan: u32, floor: u64,
) -> Option<(Solution, u32)> {
    if graph.node_pt.contains(&0)
        || graph.node_pt.iter().map(|&duration| u64::from(duration)).sum::<u64>() > i32::MAX as u64 / 4
    {
        return None;
    }
    let mut eval = EvalBuf::new(graph.n);
    let (makespan, _) = eval_disj(&graph, &mut eval)?;
    let target = makespan.min(incumbent_makespan).checked_sub(1)?;
    let mut seen = Vec::new();
    let mut preemptive = PreemptiveWork::new();
    for percent in [12, 22] {
        let width = (u64::from(makespan) * percent / 100) as u32;
        for step in 0..=6 {
            if fuel_left() <= floor {
                return None;
            }
            let begin = (makespan - width) * step / 6;
            let blocks = collect_blocks(&graph, &eval.start, begin, begin + width);
            if blocks.is_empty() || seen.contains(&blocks) {
                continue;
            }
            let Some((starts, local)) = proposal(&graph, &blocks, target as i32, floor, &mut preemptive) else {
                seen.push(blocks);
                continue;
            };
            for block in blocks {
                graph.machine_seq[block.machine][block.start..block.end].sort_unstable_by_key(|&op| starts[local[op]]);
            }
            let (candidate, _) = eval_disj(&graph, &mut eval)?;
            return (candidate <= target).then(|| (disj_to_solution(pre, &graph, &eval.start), candidate));
        }
    }
    None
}
}
mod two_machine_seed {
use super::super::fuel_left;
use super::types::DisjSchedule;
use std::cmp::Reverse;

const JOBS: usize = 50;
const MACHINES: usize = 30;
const NODES: usize = 2 * JOBS;
const NO_NODE: usize = NODES;
const ROUNDS: usize = 8;
const TRIALS: usize = 64;
const WORK_CAP: u64 = 300_000_000;
const MIN_START_FUEL: u64 = 1_000_000_000;

type Order = [usize; JOBS];
type Orders = [Order; 2];

pub(super) struct Seed {
    pub(super) machines: [usize; 2],
    pub(super) orders: [Vec<usize>; 2],
    pub(super) makespan: u32,
}

struct JobData {
    operations: [[usize; MACHINES]; JOBS],
    releases: [u32; JOBS * MACHINES],
    totals: [u32; JOBS],
}

impl JobData {
    fn new(graph: &DisjSchedule) -> Option<Self> {
        if graph.num_jobs != JOBS || graph.num_machines != MACHINES || graph.n != JOBS * MACHINES
            || graph.machine_seq.iter().any(|seq| seq.len() != JOBS)
            || graph.node_pt.contains(&0)
            || graph.node_pt.iter().map(|&p| u64::from(p)).sum::<u64>() >= u64::from(u32::MAX)
        {
            return None;
        }
        let mut operations = [[usize::MAX; MACHINES]; JOBS];
        let mut releases = [0; JOBS * MACHINES];
        let mut totals = [0; JOBS];
        for job in 0..JOBS {
            let from = graph.job_offsets[job];
            let to = graph.job_offsets[job + 1];
            if to - from != MACHINES {
                return None;
            }
            for op in from..to {
                let slot = operations[job].get_mut(graph.node_machine[op])?;
                if *slot != usize::MAX {
                    return None;
                }
                *slot = op;
                releases[op] = totals[job];
                totals[job] += graph.node_pt[op];
            }
        }
        Some(Self { operations, releases, totals })
    }

    fn busiest(&self, graph: &DisjSchedule) -> Vec<usize> {
        let longest_job = self.totals.iter().copied().max().unwrap_or(0);
        let mut machines: Vec<_> = (0..MACHINES).collect();
        machines.sort_unstable_by_key(|&machine| {
            let mut first_release = u32::MAX;
            let mut shortest_tail = u32::MAX;
            let mut load = 0;
            for (job, row) in self.operations.iter().enumerate() {
                let op = row[machine];
                let p = graph.node_pt[op];
                first_release = first_release.min(self.releases[op]);
                shortest_tail = shortest_tail.min(self.totals[job] - self.releases[op] - p);
                load += p;
            }
            let lower = longest_job.max(first_release + load + shortest_tail);
            (Reverse(lower), machine)
        });
        machines.truncate(4);
        machines
    }
}

struct Projection {
    machines: [usize; 2],
    release: [u32; NODES],
    duration: [u32; NODES],
    tail: [u32; NODES],
    job_next: [usize; NODES],
    lag: [u32; NODES],
    job_indegree: [u8; NODES],
}

impl Projection {
    fn new(graph: &DisjSchedule, data: &JobData, machines: [usize; 2]) -> (Self, Orders) {
        let mut model = Self {
            machines, release: [0; NODES], duration: [0; NODES], tail: [0; NODES],
            job_next: [NO_NODE; NODES], lag: [0; NODES], job_indegree: [0; NODES],
        };
        let mut orders = [[0; JOBS]; 2];
        for side in 0..2 {
            let machine = machines[side];
            for (position, &actual) in graph.machine_seq[machine].iter().enumerate() {
                let job = graph.node_job[actual];
                let node = 2 * job + side;
                model.release[node] = data.releases[actual];
                model.duration[node] = graph.node_pt[actual];
                model.tail[node] = data.totals[job] - model.release[node] - model.duration[node];
                orders[side][position] = node;
            }
        }
        for job in 0..JOBS {
            let a = 2 * job;
            let b = a + 1;
            let (first, second) = if model.release[a] < model.release[b] { (a, b) } else { (b, a) };
            model.job_next[first] = second;
            model.lag[first] = model.release[second] - model.release[first];
            model.job_indegree[second] = 1;
        }
        (model, orders)
    }

    fn evaluate(&self, orders: &Orders, active: u8, buf: &mut Evaluation) -> Option<(u32, usize)> {
        buf.machine_next.fill(NO_NODE);
        buf.indegree = self.job_indegree;
        buf.start = self.release;
        buf.parent.fill(NO_NODE);
        for (side, order) in orders.iter().enumerate() {
            if active & (1 << side) != 0 {
                for edge in order.windows(2) {
                    buf.machine_next[edge[0]] = edge[1];
                    buf.indegree[edge[1]] += 1;
                }
            }
        }
        let mut queued = 0;
        for node in 0..NODES {
            if buf.indegree[node] == 0 {
                buf.stack[queued] = node;
                queued += 1;
            }
        }
        let mut visited = 0;
        let mut best = 0;
        let mut sink = 0;
        while queued != 0 {
            queued -= 1;
            let op = buf.stack[queued];
            visited += 1;
            let start = buf.start[op];
            let finish = start + self.duration[op];
            let complete = finish + self.tail[op];
            if complete > best {
                best = complete;
                sink = op;
            }
            buf.relax(op, self.job_next[op], start + self.lag[op], &mut queued, false);
            buf.relax(op, buf.machine_next[op], finish, &mut queued, true);
        }
        (visited == NODES).then_some((best, sink))
    }

    // Johnson order in each direction, joined in opposite orders on the two
    // machines. This is a starting point only. The projected evaluator still
    // enforces all the omitted releases, delays and tails.
    fn jackson_order(&self) -> Orders {
        let mut direction = [Vec::new(), Vec::new()];
        for job in 0..JOBS {
            let first_side = usize::from(self.job_indegree[2 * job]);
            direction[first_side].push(job);
        }
        for (side, jobs) in direction.iter_mut().enumerate() {
            jobs.sort_unstable_by_key(|&job| {
                let first = self.duration[2 * job + side];
                let second = self.duration[2 * job + (1 - side)];
                if first <= second { (false, first, job) } else { (true, u32::MAX - second, job) }
            });
        }
        let mut orders = [[0; JOBS]; 2];
        for side in 0..2 {
            for (position, &job) in direction[side].iter().chain(&direction[1 - side]).enumerate() {
                orders[side][position] = 2 * job + side;
            }
        }
        orders
    }
}

struct Evaluation {
    machine_next: [usize; NODES],
    indegree: [u8; NODES],
    start: [u32; NODES],
    parent: [usize; NODES],
    stack: [usize; NODES],
}

impl Evaluation {
    fn new() -> Self {
        Self {
            machine_next: [NO_NODE; NODES], indegree: [0; NODES], start: [0; NODES],
            parent: [NO_NODE; NODES], stack: [0; NODES],
        }
    }

    fn relax(&mut self, parent: usize, node: usize, start: u32, queued: &mut usize, machine: bool) {
        if node == NO_NODE {
            return;
        }
        if start > self.start[node] || (machine && start == self.start[node]) {
            self.start[node] = start;
            self.parent[node] = parent;
        }
        self.indegree[node] -= 1;
        if self.indegree[node] == 0 {
            self.stack[*queued] = node;
            *queued += 1;
        }
    }
}

#[derive(Clone, Copy)]
struct Insertion {
    side: usize,
    from: usize,
    to: usize,
}

impl Insertion {
    fn apply(self, orders: &mut Orders) {
        let order = &mut orders[self.side];
        if self.from < self.to {
            order[self.from..=self.to].rotate_left(1);
        } else {
            order[self.to..=self.from].rotate_right(1);
        }
    }
}

fn candidates(orders: &Orders, buf: &Evaluation, mut node: usize) -> Vec<Insertion> {
    let mut position = [0; NODES];
    for order in orders {
        for (index, &op) in order.iter().enumerate() {
            position[op] = index;
        }
    }
    let mut critical = [Vec::new(), Vec::new()];
    while buf.parent[node] != NO_NODE {
        let parent = buf.parent[node];
        if node % 2 == parent % 2 {
            critical[node % 2].push(position[parent]);
        }
        node = parent;
    }
    // Moving either endpoint across this arc can break the known critical
    // path. Alternate machines at each tested insertion distance.
    let mut proposals = Vec::with_capacity(TRIALS);
    'distance: for distance in [1, 2, 4, 8, 16, JOBS - 1] {
        for index in 0..critical[0].len().max(critical[1].len()) {
            for (side, edges) in critical.iter().enumerate() {
                let Some(&left) = edges.get(index) else { continue; };
                let right = left + 1;
                let later = (left + distance).min(JOBS - 1);
                if later - left == distance || distance == JOBS - 1 {
                    proposals.push(Insertion { side, from: left, to: later });
                    if proposals.len() == TRIALS { break 'distance; }
                }
                let earlier = right.saturating_sub(distance);
                if distance > 1 && (right - earlier == distance || distance == JOBS - 1) {
                    proposals.push(Insertion { side, from: right, to: earlier });
                    if proposals.len() == TRIALS { break 'distance; }
                }
            }
        }
    }
    proposals
}

pub(super) fn propose(graph: &DisjSchedule) -> Option<Seed> {
    let entry = fuel_left();
    if entry < MIN_START_FUEL {
        return None;
    }
    let floor = entry - WORK_CAP;
    let data = JobData::new(graph)?;
    let busiest = data.busiest(graph);
    let mut buf = Evaluation::new();
    let mut chosen = None;
    for (index, &a) in busiest.iter().enumerate() {
        for &b in &busiest[index + 1..] {
            if fuel_left() <= floor {
                return None;
            }
            let (model, orders) = Projection::new(graph, &data, [a, b]);
            let (first, _) = model.evaluate(&orders, 1, &mut buf)?;
            let (second, _) = model.evaluate(&orders, 2, &mut buf)?;
            let (both, _) = model.evaluate(&orders, 3, &mut buf)?;
            let rank = (both.saturating_sub(first.max(second)), both);
            if chosen.as_ref().is_none_or(|(old_rank, _, _)| rank > *old_rank) {
                chosen = Some((rank, model, orders));
            }
        }
    }
    let ((_, initial), model, mut orders) = chosen?;
    let mut best = initial;
    let alternate = model.jackson_order();
    if let Some((mk, _)) = model.evaluate(&alternate, 3, &mut buf) {
        if mk < best {
            orders = alternate;
            best = mk;
        }
    }

    for _ in 0..ROUNDS {
        if fuel_left() <= floor {
            break;
        }
        let (replayed, sink) = model.evaluate(&orders, 3, &mut buf)?;
        if replayed != best {
            return None;
        }
        let mut selected = None;
        let mut round_best = best;
        for insertion in candidates(&orders, &buf, sink) {
            if fuel_left() <= floor {
                break;
            }
            let mut trial = orders;
            insertion.apply(&mut trial);
            if let Some((mk, _)) = model.evaluate(&trial, 3, &mut buf) {
                if mk < round_best {
                    selected = Some(insertion);
                    round_best = mk;
                }
            }
        }
        let Some(insertion) = selected else { break; };
        insertion.apply(&mut orders);
        best = round_best;
    }

    if best >= initial {
        return None;
    }
    let nodes = std::array::from_fn(|side| {
        orders[side].iter().map(|&op| data.operations[op / 2][model.machines[side]]).collect()
    });
    Some(Seed { machines: model.machines, orders: nodes, makespan: best })
}
}
mod window_seed {
use super::infra_shared::{build_disj_from_solution, disj_to_solution, eval_disj};
use super::types::{EvalBuf, Pre, NONE_USIZE};
use tig_challenges::job_scheduling::{Challenge, Solution};

fn time_order(starts: &[u32]) -> Vec<usize> {
    let mut order: Vec<_> = (0..starts.len()).collect();
    order.sort_unstable_by_key(|&node| (starts[node], node));
    order
}

fn order_rank(order: &[usize]) -> Vec<usize> {
    let mut rank = vec![0; order.len()];
    for (i, &node) in order.iter().enumerate() {
        rank[node] = i;
    }
    rank
}

pub(super) fn construct(
    pre: &Pre,
    challenge: &Challenge,
    first: &(Solution, u32),
    second: &(Solution, u32),
    replaced_makespan: u32,
) -> Option<(Solution, u32)> {
    const MAX_WINDOW_OPS: usize = 96;
    const MAX_EVALUATIONS: usize = 8;

    let (base, guide) = if first.1 <= second.1 {
        (first, second)
    } else {
        (second, first)
    };
    let mut graph = build_disj_from_solution(pre, challenge, &base.0).ok()?;
    let guide_graph = build_disj_from_solution(pre, challenge, &guide.0).ok()?;
    if graph.machine_seq == guide_graph.machine_seq || graph.node_pt.contains(&0) {
        return None;
    }
    let mut buffer = EvalBuf::new(graph.n);
    eval_disj(&guide_graph, &mut buffer)?;
    let guide_rank = order_rank(&time_order(&buffer.start[..graph.n]));
    let (base_makespan, mut node) = eval_disj(&graph, &mut buffer)?;
    let mut order = time_order(&buffer.start[..graph.n]);
    let base_rank = order_rank(&order);

    let mut windows = Vec::new();
    while node != NONE_USIZE {
        let previous = buffer.best_pred[node];
        if previous == NONE_USIZE {
            break;
        }
        if buffer.machine_succ[previous] == node && guide_rank[previous] > guide_rank[node] {
            let start = base_rank[previous];
            let end = base_rank[node] + 1;
            if end - start <= MAX_WINDOW_OPS {
                windows.push((start, end));
            }
        }
        node = previous;
    }
    windows.sort_unstable_by_key(|&(start, end)| (end - start, start));

    let margin = (pre.avg_op_min * 0.5).ceil() as u32;
    let ceiling = base_makespan
        .saturating_add(margin)
        .min(replaced_makespan.checked_sub(1)?);
    let mut best: Option<(Solution, u32)> = None;
    for (start, end) in windows.into_iter().take(MAX_EVALUATIONS) {
        // A contiguous edit preserves the order between all inside and outside
        // operations. Inside the window both parents already obey job order.
        order[start..end].sort_unstable_by_key(|&op| guide_rank[op]);
        for sequence in &mut graph.machine_seq {
            sequence.clear();
        }
        for &op in &order {
            graph.machine_seq[graph.node_machine[op]].push(op);
        }
        if graph.machine_seq != guide_graph.machine_seq {
            if let Some((makespan, _)) = eval_disj(&graph, &mut buffer) {
                if makespan <= ceiling
                    && best.as_ref().is_none_or(|candidate| makespan < candidate.1)
                {
                    best = Some((disj_to_solution(pre, &graph, &buffer.start), makespan));
                }
            }
        }
        order[start..end].sort_unstable_by_key(|&op| base_rank[op]);
    }
    best
}
}

mod types {
pub const NONE_USIZE: usize = usize::MAX;
pub const NONE_U32: u32 = u32::MAX;

pub const FLEX_FACTOR: f64 = 2.2;

#[derive(Clone, Copy)]
pub struct OpInfo {
    pub machine: usize,
    pub pt: u32,
    pub bn_avg: f64,
}

pub struct Pre {
    pub job_products: Vec<usize>,
    pub job_ops_len: Vec<usize>,
    pub product_ops: Vec<Vec<OpInfo>>,
    pub product_suf_min: Vec<Vec<u32>>,
    pub product_suf_bn: Vec<Vec<f64>>,
    pub product_next_min: Vec<Vec<u32>>,
    pub product_next_flag: Vec<Vec<f64>>,
    pub machine_load: Vec<f64>,
    pub avg_machine_load: f64,
    pub avg_op_min: f64,
    pub time_scale: f64,
    pub max_ops: usize,
    pub max_job_work: f64,
    pub max_job_bn: f64,
    pub reg_n: f64,
    pub flow_w: f64,
    pub job_flow_pref: Vec<f64>,
    pub jobshopness: f64,
    pub bn_focus: f64,
    pub load_cv: f64,
    pub slack_base: f64,
    pub total_ops: usize,
}

#[derive(Clone, Copy)]
pub struct Cand {
    pub job: usize,
    pub machine: usize,
    pub pt: u32,
    pub score: f64,
}

#[derive(Clone, Copy)]
pub enum GreedyRule {
    MostWork,
    MostOps,
    EarliestEnd,
    ShortestProc,
    LongestProc,
}

#[derive(Clone)]
pub struct DisjSchedule {
    pub n: usize,
    pub num_jobs: usize,
    pub num_machines: usize,
    pub job_offsets: Vec<usize>,
    pub job_succ: Vec<usize>,
    pub indeg_job: Vec<u16>,
    pub indeg_job_plus1: Vec<u16>,
    pub node_machine: Vec<usize>,
    pub node_pt: Vec<u32>,
    pub node_job: Vec<usize>,
    pub node_op: Vec<usize>,
    pub machine_seq: Vec<Vec<usize>>,
}

#[derive(Clone, Copy)]
pub struct NodeRec {
    pub pt: u32,
    pub job_succ: u32,
    pub machine_succ: u32,
    pub indeg: u32,
    pub best_pred: u32,
    pub machine_pred: u32,
}

pub struct EvalBuf {
    pub indeg: Vec<u16>,
    pub start: Vec<u32>,
    pub best_pred: Vec<usize>,
    pub machine_succ: Vec<usize>,
    pub stack: Vec<usize>,
    pub nd: Vec<NodeRec>,
}

impl EvalBuf {
    pub fn new(n: usize) -> Self {
        let empty = NodeRec { pt: 0, job_succ: NONE_U32, machine_succ: NONE_U32, indeg: 0, best_pred: NONE_U32, machine_pred: NONE_U32 };
        Self {
            indeg: vec![0u16; n + 1],
            start: vec![0u32; n + 1],
            best_pred: vec![NONE_USIZE; n + 1],
            machine_succ: vec![NONE_USIZE; n],
            stack: vec![0usize; n],
            nd: vec![empty; n + 1],
        }
    }
}

}
mod infra_shared {
use anyhow::{anyhow, Result};
use rand::{rngs::SmallRng, Rng, SeedableRng};
use tig_challenges::job_scheduling::*;
use super::types::*;

pub fn run_simple_greedy_baseline(challenge: &Challenge, pre: &Pre) -> Result<(Solution, u32)> {
    let job_total_work: Vec<f64> = pre.job_products.iter()
        .map(|&p| pre.product_ops[p].iter().map(|op| op.pt as f64).sum())
        .collect();
    let rules = [GreedyRule::MostWork, GreedyRule::MostOps, GreedyRule::EarliestEnd, GreedyRule::ShortestProc, GreedyRule::LongestProc];
    let mut best_mk = u32::MAX;
    let mut best_sol: Option<Solution> = None;
    for rule in rules {
        let (sol, mk) = run_greedy_rule(challenge, pre, &job_total_work, rule, None)?;
        if mk < best_mk { best_mk = mk; best_sol = Some(sol); }
    }
    let mut rng = SmallRng::from_seed(challenge.seed);
    for _ in 0..super::BASELINE_TRIES {
        let seed = rng.gen::<u64>();
        let rule = rules[rng.gen_range(0..rules.len())];
        let random_top_k = rng.gen_range(2..=5);
        let mut local_rng = SmallRng::seed_from_u64(seed);
        let (sol, mk) = run_greedy_rule(challenge, pre, &job_total_work, rule, Some((random_top_k, &mut local_rng)))?;
        if mk < best_mk { best_mk = mk; best_sol = Some(sol); }
    }
    Ok((best_sol.ok_or_else(|| anyhow!("No greedy solution"))?, best_mk))
}

#[derive(Clone, Copy)]
struct GCandidate { job: usize, priority: f64, end: u32, pt: u32 }

#[inline(always)]
fn greedy_priority(rule: GreedyRule, work_left: f64, ops_left: usize, pt: u32) -> f64 {
    match rule {
        GreedyRule::MostWork => work_left,
        GreedyRule::MostOps => ops_left as f64,
        GreedyRule::EarliestEnd => 0.0,
        GreedyRule::ShortestProc => -(pt as f64),
        GreedyRule::LongestProc => pt as f64,
    }
}

pub fn run_greedy_rule(
    challenge: &Challenge, pre: &Pre, job_total_work: &[f64],
    rule: GreedyRule, mut random_top_k: Option<(usize, &mut SmallRng)>,
) -> Result<(Solution, u32)> {
    let num_jobs = challenge.num_jobs;
    let num_machines = challenge.num_machines;
    let mut job_next_op = vec![0usize; num_jobs];
    let mut job_ready = vec![0u32; num_jobs];
    let mut machine_avail = vec![0u32; num_machines];
    let mut job_schedule: Vec<Vec<(usize, u32)>> = pre.job_ops_len.iter().map(|&len| Vec::with_capacity(len)).collect();
    let mut job_work_left = job_total_work.to_vec();
    let mut remaining = pre.total_ops;
    let mut time = 0u32;
    let eps = 1e-9;
    let mut available_machines: Vec<usize> = Vec::with_capacity(num_machines);
    let mut candidates: Vec<GCandidate> = Vec::with_capacity(num_jobs);

    while remaining > 0 {
        available_machines.clear();
        for m in 0..num_machines {
            if machine_avail[m] <= time { available_machines.push(m); }
        }
        if let Some((_, ref mut rng)) = random_top_k { use rand::seq::SliceRandom; available_machines.shuffle(*rng); }

        for &m in &available_machines {
            candidates.clear();
            let mut best: Option<GCandidate> = None;
            for j in 0..num_jobs {
                if job_next_op[j] >= pre.job_ops_len[j] || job_ready[j] > time { continue; }
                let op = pre.product_ops[pre.job_products[j]][job_next_op[j]];
                if op.machine != m { continue; }
                let end = time.max(machine_avail[m]) + op.pt;
                let priority = greedy_priority(rule, job_work_left[j], pre.job_ops_len[j] - job_next_op[j], op.pt);
                let cand = GCandidate { job: j, priority, end, pt: op.pt };
                if random_top_k.is_some() {
                    candidates.push(cand);
                } else {
                    let better = match best {
                        Some(b) => {
                            if (cand.priority - b.priority).abs() > eps { cand.priority > b.priority }
                            else if cand.end != b.end { cand.end < b.end }
                            else if cand.pt != b.pt { cand.pt < b.pt }
                            else { cand.job < b.job }
                        }
                        None => true,
                    };
                    if better { best = Some(cand); }
                }
            }
            let chosen = if let Some((top_k, ref mut rng)) = random_top_k {
                if candidates.is_empty() { continue; }
                candidates.sort_by(|a, b| {
                    if (b.priority - a.priority).abs() > eps { b.priority.partial_cmp(&a.priority).unwrap() }
                    else if a.end != b.end { a.end.cmp(&b.end) }
                    else if a.pt != b.pt { a.pt.cmp(&b.pt) }
                    else { a.job.cmp(&b.job) }
                });
                let top = candidates.len().min(top_k);
                candidates[rng.gen_range(0..top)]
            } else {
                let Some(best) = best else { continue };
                best
            };
            let j = chosen.job;
            let st = time.max(machine_avail[m]);
            let end = st + chosen.pt;
            job_schedule[j].push((m, st));
            job_next_op[j] += 1;
            job_ready[j] = end;
            machine_avail[m] = end;
            job_work_left[j] -= chosen.pt as f64;
            if job_work_left[j] < 0.0 { job_work_left[j] = 0.0; }
            remaining -= 1;
        }

        if remaining == 0 { break; }
        let mut next = u32::MAX;
        for &t in &machine_avail { if t > time && t < next { next = t; } }
        for j in 0..num_jobs { if job_next_op[j] < pre.job_ops_len[j] && job_ready[j] > time && job_ready[j] < next { next = job_ready[j]; } }
        if next == u32::MAX { return Err(anyhow!("Greedy baseline stuck")); }
        time = next;
    }
    let mk = job_ready.iter().copied().max().unwrap_or(0);
    Ok((Solution { job_schedule }, mk))
}

pub fn build_disj_from_solution(pre: &Pre, challenge: &Challenge, sol: &Solution) -> Result<DisjSchedule> {
    let num_jobs = challenge.num_jobs;
    let num_machines = challenge.num_machines;
    let mut job_offsets = vec![0usize; num_jobs + 1];
    for j in 0..num_jobs { job_offsets[j + 1] = job_offsets[j] + pre.job_ops_len[j]; }
    let n = job_offsets[num_jobs];
    if n == 0 { return Err(anyhow!("No operations")); }
    let mut node_machine = vec![0usize; n];
    let mut node_pt = vec![0u32; n];
    let mut node_job = vec![0usize; n];
    let mut node_op = vec![0usize; n];
    let mut per_machine: Vec<Vec<(u32, usize)>> = vec![Vec::new(); num_machines];
    for job in 0..num_jobs {
        let expected = pre.job_ops_len[job];
        if sol.job_schedule[job].len() != expected { return Err(anyhow!("Invalid solution: job {} ops len mismatch", job)); }
        let product = pre.job_products[job];
        for op_idx in 0..expected {
            let id = job_offsets[job] + op_idx;
            let (m, st) = sol.job_schedule[job][op_idx];
            let op = pre.product_ops[product][op_idx];
            if m != op.machine || m >= num_machines { return Err(anyhow!("Invalid solution: machine mismatch")); }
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
    let mut job_succ = vec![NONE_USIZE; n];
    let mut indeg_job = vec![0u16; n];
    for job in 0..num_jobs {
        let len = pre.job_ops_len[job];
        let base = job_offsets[job];
        for k in 0..len { let id = base + k; if k + 1 < len { job_succ[id] = id + 1; indeg_job[id + 1] = indeg_job[id + 1].saturating_add(1); } }
    }
    let mut indeg_job_plus1 = indeg_job.clone();
    for d in indeg_job_plus1.iter_mut() { *d += 1; }
    Ok(DisjSchedule { n, num_jobs, num_machines, job_offsets, job_succ, indeg_job, indeg_job_plus1, node_machine, node_pt, node_job, node_op, machine_seq })
}

fn prepare_eval(ds: &DisjSchedule, buf: &mut EvalBuf) {
    buf.indeg[..ds.n].copy_from_slice(&ds.indeg_job_plus1);
    buf.start.fill(0);
    for seq in &ds.machine_seq {
        if seq.is_empty() { continue; }
        buf.indeg[seq[0]] -= 1;
        let mut prev = seq[0];
        for &v in &seq[1..] {
            buf.machine_succ[prev] = v;
            prev = v;
        }
        buf.machine_succ[prev] = NONE_USIZE;
    }
}


pub fn eval_disj(ds: &DisjSchedule, buf: &mut EvalBuf) -> Option<(u32, usize)> {
    prepare_eval(ds, buf);
    eval_prepared_disj(ds, buf)
}

pub(super) fn eval_disj_without_machine_edges(
    ds: &DisjSchedule, buf: &mut EvalBuf, edges: &[(usize, usize)],
) -> Option<(u32, usize)> {
    prepare_eval(ds, buf);
    for &(from, to) in edges {
        if buf.machine_succ[from] != to {
            return None;
        }
        buf.machine_succ[from] = NONE_USIZE;
        buf.indeg[to] -= 1;
    }
    eval_prepared_disj(ds, buf)
}

#[inline(always)]
fn eval_prepared_disj(ds: &DisjSchedule, buf: &mut EvalBuf) -> Option<(u32, usize)> {
    let n = ds.n;
    let mut sl = 0usize;
    for j in 0..ds.num_jobs {
        let h = ds.job_offsets[j];
        if h < ds.job_offsets[j + 1] && buf.indeg[h] == 0 {
            buf.best_pred[h] = NONE_USIZE;
            buf.stack[sl] = h;
            sl += 1;
        }
    }
    let mut processed = 0usize;
    let mut mk = 0u32;
    let mut mk_node = 0usize;
    unsafe {
        let start = buf.start.as_mut_ptr();
        let indeg = buf.indeg.as_mut_ptr();
        let stack = buf.stack.as_mut_ptr();
        let bp = buf.best_pred.as_mut_ptr();
        let msucc = buf.machine_succ.as_ptr();
        let jsucc = ds.job_succ.as_ptr();
        let pt = ds.node_pt.as_ptr();
        while sl > 0 {
            sl -= 1;
            let u = *stack.add(sl);
            processed += 1;
            let end_u = (*start.add(u)).saturating_add(*pt.add(u));
            let up = end_u > mk;
            mk_node = if up { u } else { mk_node };
            mk = mk.max(end_u);
            for s in [(*jsucc.add(u)).min(n), (*msucc.add(u)).min(n)] {
                let t = *start.add(s) < end_u;
                *start.add(s) = (*start.add(s)).max(end_u);
                *bp.add(s) = if t { u } else { *bp.add(s) };
                let d = (*indeg.add(s)).wrapping_sub(1);
                *indeg.add(s) = d;
                *stack.add(sl) = s;
                sl += (d == 0) as usize;
                *indeg.add(n) = u16::MAX;
            }
        }
    }
    if processed != n { return None; }
    Some((mk, mk_node))
}

pub fn disj_to_solution(pre: &Pre, ds: &DisjSchedule, start: &[u32]) -> Solution {
    let num_jobs = ds.num_jobs;
    let mut job_schedule: Vec<Vec<(usize, u32)>> = Vec::with_capacity(num_jobs);
    for j in 0..num_jobs {
        let len = pre.job_ops_len[j];
        let base = ds.job_offsets[j];
        let mut v = Vec::with_capacity(len);
        for k in 0..len { let id = base + k; v.push((ds.node_machine[id], start[id])); }
        job_schedule.push(v);
    }
    Solution { job_schedule }
}





pub fn job_bias_from_solution(pre: &Pre, sol: &Solution) -> Vec<f64> {
    let num_jobs = pre.job_ops_len.len();
    let mut completion = vec![0u32; num_jobs];
    let mut makespan = 0u32;
    for job in 0..num_jobs {
        let product = pre.job_products[job];
        let mut end_j = 0u32;
        for (op_idx, &(_, st)) in sol.job_schedule[job].iter().enumerate() {
            end_j = end_j.max(st.saturating_add(pre.product_ops[product][op_idx].pt));
        }
        completion[job] = end_j;
        makespan = makespan.max(end_j);
    }
    let denom = (makespan as f64).max(1.0);
    let exp = 3.0 + 0.6 * pre.jobshopness;
    completion.into_iter().map(|c| ((c as f64) / denom).powf(exp).clamp(0.0, 1.0)).collect()
}

pub fn machine_penalty_from_solution(pre: &Pre, sol: &Solution, num_machines: usize) -> Vec<f64> {
    let num_jobs = pre.job_ops_len.len();
    let mut m_end = vec![0u32; num_machines];
    let mut m_sum = vec![0u64; num_machines];
    let mut makespan = 0u32;
    for job in 0..num_jobs {
        let product = pre.job_products[job];
        for (op_idx, &(m, st)) in sol.job_schedule[job].iter().enumerate() {
            let pt = pre.product_ops[product][op_idx].pt;
            let end = st.saturating_add(pt);
            if end > m_end[m] { m_end[m] = end; }
            m_sum[m] = m_sum[m].saturating_add(pt as u64);
            makespan = makespan.max(end);
        }
    }
    let mk = (makespan as f64).max(1.0);
    let total: u64 = m_sum.iter().copied().sum();
    let avg = ((total as f64) / (num_machines as f64).max(1.0)).max(1.0);
    let w_load = if pre.jobshopness > 0.45 { (0.20 + 0.12 * pre.jobshopness).clamp(0.18, 0.58) } else { 0.0 };
    let w_end = 1.0 - w_load;
    let exp = 2.0 + 0.55 * pre.jobshopness;
    let mut mp = vec![0.0f64; num_machines];
    for m in 0..num_machines {
        let endn = (m_end[m] as f64 / mk).clamp(0.0, 1.0);
        let loadr = ((m_sum[m] as f64) / avg).max(0.0);
        let loadn = (loadr / (loadr + 1.0)).clamp(0.0, 1.0);
        let mix = (w_end * endn + w_load * loadn).clamp(0.0, 1.0);
        mp[m] = mix.powf(exp).clamp(0.0, 1.0);
    }
    mp
}

pub fn push_top_solutions(top: &mut Vec<(Solution, u32)>, sol: &Solution, mk: u32, cap: usize) {
    let pos = top.binary_search_by_key(&mk, |(_, m)| *m).unwrap_or_else(|e| e);
    top.insert(pos, (sol.clone(), mk));
    if top.len() > cap { top.truncate(cap); }
}

#[inline]
pub fn push_top_k(top: &mut Vec<Cand>, c: Cand, k: usize) {
    if k == 0 { return; }
    let mut pos = top.len();
    while pos > 0 && top[pos - 1].score < c.score { pos -= 1; }
    if pos >= k { return; }
    top.insert(pos, c);
    if top.len() > k { top.pop(); }
}
}
mod preprocess {
use anyhow::{anyhow, Result};
use tig_challenges::job_scheduling::*;
use super::types::*;

fn flow_makespan(seq: &[usize], pt: &[Vec<u32>], comp: &mut [u32]) -> u32 {
    comp.fill(0);
    for &j in seq {
        let row = &pt[j];
        if row.is_empty() { continue; }
        comp[0] = comp[0].saturating_add(row[0]);
        for k in 1..row.len() {
            comp[k] = comp[k].max(comp[k - 1]).saturating_add(row[k]);
        }
    }
    *comp.last().unwrap_or(&0)
}

pub fn build_pre(challenge: &Challenge) -> Result<Pre> {
    let num_jobs = challenge.num_jobs;
    let num_machines = challenge.num_machines;

    let mut job_products = Vec::with_capacity(num_jobs);
    for (p, &cnt) in challenge.jobs_per_product.iter().enumerate() {
        for _ in 0..cnt { job_products.push(p); }
    }
    if job_products.len() != num_jobs {
        return Err(anyhow!("jobs_per_product sum mismatch"));
    }
    let num_products = challenge.product_processing_times.len();

    let mut product_ops: Vec<Vec<OpInfo>> = Vec::with_capacity(num_products);
    let mut machine_load = vec![0.0f64; num_machines];
    let mut total_ops: usize = 0;
    let mut total_work: f64 = 0.0;
    let mut max_ops: usize = 1;
    let mut max_job_work: f64 = 1.0;

    for (p, ops) in challenge.product_processing_times.iter().enumerate() {
        max_ops = max_ops.max(ops.len());
        let mut ops_info: Vec<OpInfo> = Vec::with_capacity(ops.len());
        let mut sum_pt: u64 = 0;
        let mut sum_pt_f: f64 = 0.0;
        for op in ops {
            if op.len() != 1 {
                return Err(anyhow!("expected exactly one eligible machine per operation"));
            }
            let (&m, &pt) = op.iter().next().unwrap();
            if m >= num_machines {
                return Err(anyhow!("machine id out of range"));
            }
            sum_pt += pt as u64;
            sum_pt_f += pt as f64;
            ops_info.push(OpInfo { machine: m, pt, bn_avg: 0.0 });
        }
        max_job_work = max_job_work.max(sum_pt_f);
        let cnt_f = challenge.jobs_per_product[p] as f64;
        total_ops += ops_info.len() * challenge.jobs_per_product[p];
        total_work += (sum_pt as f64) * cnt_f;
        for oi in &ops_info {
            machine_load[oi.machine] += (oi.pt as f64) * cnt_f;
        }
        product_ops.push(ops_info);
    }

    let job_ops_len: Vec<usize> = job_products.iter().map(|&p| product_ops[p].len()).collect();
    let avg_machine_load = (total_work / (num_machines as f64).max(1.0)).max(1.0);
    let avg_op_min = (total_work / (total_ops as f64).max(1.0)).max(1.0);
    let reg_n = (avg_op_min * 2.6 / avg_op_min.max(1.0)).clamp(0.0, 6.0);

    let load_cv = {
        let mean = avg_machine_load.max(1e-9);
        let mut var = 0.0f64;
        for &x in &machine_load {
            let d = (x / mean) - 1.0;
            var += d * d;
        }
        (var / (num_machines as f64)).sqrt().clamp(0.0, 2.5)
    };

    let mut flow_sum = 0.0f64;
    let mut flow_cnt = 0usize;
    let mut counts = vec![0u32; num_machines];
    for op_idx in 0..max_ops {
        counts.fill(0);
        let mut tot = 0u32;
        for p in 0..num_products {
            if op_idx >= product_ops[p].len() { continue; }
            let w = challenge.jobs_per_product[p] as u32;
            if w == 0 { continue; }
            let bm = product_ops[p][op_idx].machine;
            counts[bm] = counts[bm].saturating_add(w);
            tot = tot.saturating_add(w);
        }
        if tot > 0 {
            let mx = counts.iter().copied().max().unwrap_or(0);
            flow_sum += (mx as f64) / (tot as f64);
            flow_cnt += 1;
        }
    }
    let flow_like = if flow_cnt > 0 { (flow_sum / (flow_cnt as f64)).clamp(0.0, 1.0) } else { 0.5 };
    let jobshopness = (1.0 - flow_like).clamp(0.0, 1.0);

    let mut machine_weight = vec![1.0f64; num_machines];
    {
        let mean = avg_machine_load.max(1e-9);
        let exp = (1.10 + 0.35 * load_cv + 0.20 * jobshopness).clamp(1.05, 1.70);
        for m in 0..num_machines {
            let r = (machine_load[m] / mean).max(0.05);
            machine_weight[m] = r.powf(exp).clamp(0.55, 3.75);
        }
    }

    let bn_focus = (2.6 * (1.0 + 0.55 * load_cv) * (0.85 + 0.55 * jobshopness)).clamp(0.6, 3.4);

    let mut product_suf_min: Vec<Vec<u32>> = Vec::with_capacity(product_ops.len());
    let mut product_suf_bn: Vec<Vec<f64>> = Vec::with_capacity(product_ops.len());
    let mut product_next_min: Vec<Vec<u32>> = Vec::with_capacity(product_ops.len());
    let mut product_next_flag: Vec<Vec<f64>> = Vec::with_capacity(product_ops.len());
    let mut max_job_bn: f64 = 1e-9;
    for ops in product_ops.iter_mut() {
        let n = ops.len();
        let mut suf_m = vec![0u32; n + 1];
        let mut suf_bn = vec![0.0f64; n + 1];
        let mut nxt_m = vec![0u32; n + 1];
        let mut nxt_flag = vec![0.0f64; n + 1];
        for i in (0..n).rev() {
            let oi = &mut ops[i];
            oi.bn_avg = (oi.pt as f64) * machine_weight[oi.machine];
            suf_m[i] = suf_m[i + 1].saturating_add(oi.pt);
            suf_bn[i] = suf_bn[i + 1] + oi.bn_avg;
            if i + 1 < n {
                nxt_m[i] = ops[i + 1].pt;
                nxt_flag[i] = 1.0;
            }
        }
        max_job_bn = max_job_bn.max(suf_bn[0]);
        product_suf_min.push(suf_m);
        product_suf_bn.push(suf_bn);
        product_next_min.push(nxt_m);
        product_next_flag.push(nxt_flag);
    }

    let time_scale = (avg_machine_load * (2.65 + 0.15 * load_cv + 0.10 * jobshopness)).max(1.0);

    let mut job_flow_pref = vec![0.0f64; num_jobs];
    let use_flow_pref = flow_like > 0.82 && jobshopness < 0.38 && max_ops >= 2;
    if use_flow_pref {
        let m = max_ops.max(1);
        let mut job_pt: Vec<Vec<u32>> = Vec::with_capacity(num_jobs);
        for j in 0..num_jobs {
            let ops = &product_ops[job_products[j]];
            let mut v = vec![0u32; m];
            for s in 0..m.min(ops.len()) { v[s] = ops[s].pt; }
            job_pt.push(v);
        }
        let mut jobs2: Vec<usize> = (0..num_jobs).collect();
        jobs2.sort_unstable_by(|&a, &b| {
            let sa: u32 = job_pt[a].iter().copied().sum();
            let sb: u32 = job_pt[b].iter().copied().sum();
            sb.cmp(&sa).then_with(|| a.cmp(&b))
        });
        let mut perm: Vec<usize> = Vec::with_capacity(num_jobs);
        let mut comp = vec![0u32; m];
        let mut tmp: Vec<usize> = Vec::with_capacity(num_jobs);
        for &j in &jobs2 {
            if perm.is_empty() { perm.push(j); continue; }
            let mut best_mk = u32::MAX;
            let mut best_pos = 0usize;
            for pos in 0..=perm.len() {
                tmp.clear();
                tmp.extend_from_slice(&perm[..pos]);
                tmp.push(j);
                tmp.extend_from_slice(&perm[pos..]);
                let mk = flow_makespan(&tmp, &job_pt, &mut comp);
                if mk < best_mk { best_mk = mk; best_pos = pos; }
            }
            perm.insert(best_pos, j);
        }
        let n1 = (num_jobs.saturating_sub(1)) as f64;
        for (pos, &j) in perm.iter().enumerate() {
            job_flow_pref[j] = if n1 > 0.0 { 1.0 - (pos as f64) / n1 } else { 1.0 };
        }
    }
    let flow_w = if use_flow_pref {
        let t = ((flow_like - 0.82) / 0.18).clamp(0.0, 1.0);
        (0.10 + 0.26 * t).clamp(0.10, 0.36)
    } else {
        0.0
    };
    let slack_base = (0.04 + 0.14 * jobshopness).clamp(0.03, 0.22);

    Ok(Pre {
        job_products,
        job_ops_len,
        product_ops,
        product_suf_min,
        product_suf_bn,
        product_next_min,
        product_next_flag,
        machine_load,
        avg_machine_load,
        avg_op_min,
        time_scale,
        max_ops: max_ops.max(1),
        max_job_work: max_job_work.max(1.0),
        max_job_bn: max_job_bn.max(1e-9),
        reg_n,
        flow_w,
        job_flow_pref,
        jobshopness,
        bn_focus,
        load_cv,
        slack_base,
        total_ops,
    })
}
}
mod job_shop {
mod probe_start {
use std::cell::Cell;
use std::cmp::Reverse;

use super::super::super::{checked_makespan, fuel_left, FUEL_STOP};
use super::super::BoundState;
use super::{
    build_disj_from_solution, eval_disj, tabu_search_phase_core, Challenge, DisjSchedule, EvalBuf,
    Pre, Solution, NONE_USIZE,
};

pub(super) const MOVES_PER_START: usize = 64;
const RESERVED_MOVES: usize = 3 * MOVES_PER_START;
const FUEL_CAP: u64 = 300_000_000;
const SAVE_FLOOR: u64 = FUEL_STOP + 50_000_000;

pub(super) struct Progress {
    pub(super) steps: usize,
    pub(super) fuel_floor: u64,
}

fn supports(challenge: &Challenge, pre: &Pre) -> bool {
    if challenge.num_jobs != 50 || challenge.num_machines != 30 || pre.total_ops != 1500 {
        return false;
    }
    challenge.product_processing_times.iter().all(|route| {
        if route.len() != 30 {
            return false;
        }
        let mut machines = 0u32;
        for operation in route {
            let Some((&machine, &duration)) = operation.iter().next() else {
                return false;
            };
            if operation.len() != 1 || machine >= 30 || duration == 0 {
                return false;
            }
            machines |= 1 << machine;
        }
        machines == (1 << 30) - 1
    })
}

fn critical_machine_edges(graph: &DisjSchedule, eval: &EvalBuf, makespan: u32) -> Vec<[usize; 2]> {
    // All arcs advance start time in the checked, positive-duration DAG. The
    // reverse start order lets us compute the longest tail through each node.
    let mut order: Vec<_> = (0..graph.n).collect();
    order.sort_unstable_by_key(|&op| (eval.start[op], op));
    let mut tail = vec![0; graph.n + 1];
    for op in order.into_iter().rev() {
        let job = graph.job_succ[op].min(graph.n);
        let machine = eval.machine_succ[op].min(graph.n);
        tail[op] = graph.node_pt[op] + tail[job].max(tail[machine]);
    }
    eval.machine_succ
        .iter()
        .enumerate()
        .filter_map(|(from, &to)| {
            (to != NONE_USIZE && eval.start[from] + graph.node_pt[from] + tail[to] == makespan)
                .then_some([from, to])
        })
        .collect()
}

fn select_challengers(
    pool: &[(Solution, u32)],
    picked: &[usize],
    cutoff: u32,
    reversals: impl Fn(&Solution) -> Option<usize>,
) -> Option<[usize; 2]> {
    let unused = || {
        pool.iter()
            .enumerate()
            .filter(|(index, _)| !picked.contains(index))
    };
    let (best, _) = unused().min_by_key(|&(index, (_, makespan))| (*makespan, index))?;
    let (diverse, _, _) = unused()
        .filter(|&(index, (_, makespan))| index != best && *makespan <= cutoff)
        .filter_map(|(index, (solution, makespan))| Some((index, *makespan, reversals(solution)?)))
        .min_by_key(|&(index, makespan, reversed)| (Reverse(reversed), makespan, index))?;
    Some([best, diverse])
}

fn reversal_count(
    graph: &DisjSchedule,
    edges: &[[usize; 2]],
    solution: &Solution,
) -> Option<usize> {
    let start = |op: usize| {
        let &(machine, start) = solution
            .job_schedule
            .get(graph.node_job[op])?
            .get(graph.node_op[op])?;
        (machine == graph.node_machine[op]).then_some(start)
    };
    edges.iter().try_fold(0, |count, &[from, to]| {
        Some(count + usize::from(start(from)? > start(to)?))
    })
}

fn winner(
    [(_, original), (first, first_mk), (second, second_mk)]: [(Solution, u32); 3],
) -> Option<Solution> {
    if first_mk < original && first_mk < second_mk {
        Some(first)
    } else if second_mk < original && second_mk < first_mk {
        Some(second)
    } else {
        None
    }
}

fn compare(
    bound: &BoundState,
    pre: &Pre,
    challenge: &Challenge,
    starts: [&(Solution, u32); 3],
    nominal_iterations: usize,
    tenure: usize,
    floor: u64,
) -> Option<Solution> {
    // Keep the search settings and selected boost from the actual START phase.
    // The local checkpoint and incumbent cannot affect the live search.
    let incumbent = Cell::new(bound.triage.map_or(u32::MAX, |t| t.best_mk.get()));
    let mut triage = bound.triage.cloned();
    if let Some(snapshot) = triage.as_mut() {
        snapshot.best_mk = &incumbent;
    }
    let isolated = BoundState {
        lb: bound.lb,
        triage: triage.as_ref(),
        route_weights: None,
        two_machine_seed: false,
        probe_start: false,
    };

    let mut results = Vec::with_capacity(3);
    for (start, makespan) in starts {
        if fuel_left() <= floor || checked_makespan(challenge, start).ok() != Some(*makespan) {
            return None;
        }
        let mut progress = Progress {
            steps: 0,
            fuel_floor: floor,
        };
        let (solution, result) = tabu_search_phase_core::<true, false, false, false, false, true>(
            &isolated,
            pre,
            challenge,
            start,
            nominal_iterations,
            tenure,
            0,
            &|_| Ok(()),
            0,
            0,
            0,
            None,
            0,
            &[],
            Some(&mut progress),
            0,
        )
        .ok()??;
        if progress.steps != MOVES_PER_START
            || fuel_left() <= floor
            || checked_makespan(challenge, &solution).ok() != Some(result)
        {
            return None;
        }
        results.push((solution, result));
    }
    winner(results.try_into().ok()?)
}

pub(super) fn choose(
    bound: &BoundState,
    pre: &Pre,
    challenge: &Challenge,
    original: &(Solution, u32),
    pool: &[(Solution, u32)],
    picked: &[usize],
    nominal_iterations: usize,
    tenure: usize,
) -> (Option<Solution>, usize) {
    let entry = fuel_left();
    if entry <= SAVE_FLOOR + FUEL_CAP
        || nominal_iterations <= RESERVED_MOVES
        || !supports(challenge, pre)
        || bound
            .triage
            .cloned()
            .is_some_and(|snapshot| snapshot.scale(nominal_iterations) <= RESERVED_MOVES)
    {
        return (None, 0);
    }
    let floor = entry - FUEL_CAP;
    let Some((graph, edges, cutoff)) = (|| {
        if checked_makespan(challenge, &original.0).ok()? != original.1 {
            return None;
        }
        let graph = build_disj_from_solution(pre, challenge, &original.0).ok()?;
        if graph.node_pt.iter().map(|&pt| u64::from(pt)).sum::<u64>() >= u64::from(u32::MAX) {
            return None;
        }
        let mut eval = EvalBuf::new(graph.n);
        let (makespan, _) = eval_disj(&graph, &mut eval)?;
        let edges = critical_machine_edges(&graph, &eval, makespan);
        let cutoff = original
            .1
            .saturating_add(super::competitive_seed_band(pre, original.1));
        Some((graph, edges, cutoff))
    })() else {
        return (None, 0);
    };
    let Some([first, second]) = select_challengers(pool, picked, cutoff, |solution| {
        reversal_count(&graph, &edges, solution)
    }) else {
        return (None, 0);
    };
    if fuel_left() <= floor {
        return (None, 0);
    }
    let replacement = compare(
        bound,
        pre,
        challenge,
        [original, &pool[first], &pool[second]],
        nominal_iterations,
        tenure,
        floor,
    );
    // Charge the third long search even when an attempted comparison falls back.
    (replacement, RESERVED_MOVES)
}

}

use anyhow::{anyhow, Result};
use rand::{rngs::SmallRng, Rng, SeedableRng};
use tig_challenges::job_scheduling::*;
use super::types::*;
use super::infra_shared::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Rule {
    Adaptive, BnHeavy, EndTight, CriticalPath, MostWork, EarlyEnd, Regret, ShortestProc,
}

const RULES: [Rule; 8] = [Rule::Adaptive, Rule::BnHeavy, Rule::EndTight, Rule::CriticalPath, Rule::MostWork, Rule::EarlyEnd, Rule::Regret, Rule::ShortestProc];

#[inline]
fn rule_idx(r: Rule) -> usize {
    match r { Rule::Adaptive => 0, Rule::BnHeavy => 1, Rule::EndTight => 2, Rule::CriticalPath => 3, Rule::MostWork => 4, Rule::EarlyEnd => 5, Rule::Regret => 6, Rule::ShortestProc => 7 }
}

struct CandCtx {
    job: usize,
    product: usize,
    op_idx: usize,
    ops_rem: usize,
    pt: u32,
    time: u32,
    target_mk: Option<u32>,
    end: u32,
    progress: f64,
    job_bias: f64,
    machine_penalty: f64,
    dynamic_load: f64,
    jitter: f64,
}

#[inline]
fn slack_urgency(pre: &Pre, target_mk: Option<u32>, time: u32, product: usize, op_idx: usize) -> f64 {
    let Some(tgt) = target_mk else { return 0.0 };
    let lb = (time as u64).saturating_add(pre.product_suf_min[product][op_idx] as u64);
    let slack = (tgt as i64) - (lb as i64);
    let scale = (0.70 * pre.avg_op_min).max(1.0);
    let pos = (slack.max(0) as f64) / scale;
    let neg = ((-slack).max(0) as f64) / scale;
    (1.0 / (1.0 + pos)).clamp(0.0, 1.0) + (0.35 * neg).min(3.0)
}

#[inline(always)]
fn progress_phase(progress: f64) -> u8 {
    if progress < 0.34 { 0 } else if progress < 0.72 { 1 } else { 2 }
}

#[inline(always)]
fn rem_min_n(pre: &Pre, c: &CandCtx) -> f64 {
    (pre.product_suf_min[c.product][c.op_idx] as f64) / pre.avg_machine_load.max(1.0)
}

#[inline(always)]
fn rem_avg_n(pre: &Pre, c: &CandCtx) -> f64 {
    (pre.product_suf_min[c.product][c.op_idx] as f64) / pre.max_job_work.max(1e-9)
}

#[inline(always)]
fn ops_n(pre: &Pre, c: &CandCtx) -> f64 {
    (c.ops_rem as f64) / (pre.max_ops as f64).max(1.0)
}

#[inline(always)]
fn end_n(pre: &Pre, c: &CandCtx) -> f64 {
    (c.end as f64) / pre.time_scale.max(1.0)
}

#[inline(always)]
fn proc_n(pre: &Pre, c: &CandCtx) -> f64 {
    (c.pt as f64) / pre.avg_op_min.max(1.0)
}

#[inline(always)]
fn density_n(pre: &Pre, c: &CandCtx) -> f64 {
    let rem_min = pre.product_suf_min[c.product][c.op_idx] as f64;
    ((rem_min / (c.ops_rem as f64).max(1.0)) / pre.avg_op_min.max(1.0)).clamp(0.0, 4.0)
}

#[inline(always)]
fn next_term_raw(pre: &Pre, c: &CandCtx) -> f64 {
    let next_min_n = (pre.product_next_min[c.product][c.op_idx] as f64) / pre.avg_machine_load.max(1.0);
    0.55 * next_min_n + 0.45 * pre.product_next_flag[c.product][c.op_idx]
}

#[inline(always)]
fn flow_term(pre: &Pre, c: &CandCtx, gain: f64) -> f64 {
    pre.flow_w * pre.job_flow_pref[c.job] * gain
}

#[inline(always)]
fn early_gain(progress: f64) -> f64 {
    0.65 + 0.70 * (1.0 - progress)
}

#[inline(always)]
fn next_w_base(progress: f64) -> f64 {
    0.12 + progress * progress * 0.28
}

#[inline]
fn score_critical_path(pre: &Pre, c: &CandCtx) -> f64 {
    let slack_u = slack_urgency(pre, c.target_mk, c.time, c.product, c.op_idx);
    let slack_w = pre.slack_base * (0.25 + 0.75 * c.progress);
    let slack_reg_boost = 1.0 + 0.40 * pre.reg_n * c.progress;
    let next_term = next_w_base(c.progress) * 0.30 * next_term_raw(pre, c);
    let slack_term = slack_w * slack_u * slack_reg_boost;
    1.03 * rem_min_n(pre, c) + 0.10 * ops_n(pre, c) + 0.24 + 0.20 * FLEX_FACTOR + next_term + 0.10 * slack_term
        - 0.70 * end_n(pre, c) + 0.45 * c.job_bias + flow_term(pre, c, early_gain(c.progress)) + c.jitter
}

#[inline]
fn score_most_work(pre: &Pre, c: &CandCtx) -> f64 {
    let next_term = next_w_base(c.progress) * 0.25 * next_term_raw(pre, c);
    1.00 * rem_avg_n(pre, c) + 0.12 * ops_n(pre, c) + 0.18 + 0.15 * FLEX_FACTOR + next_term
        - 0.62 * end_n(pre, c) + 0.45 * c.job_bias + flow_term(pre, c, early_gain(c.progress)) + c.jitter
}

#[inline]
fn score_early_end(pre: &Pre, c: &CandCtx) -> f64 {
    let next_term = next_w_base(c.progress) * 0.20 * next_term_raw(pre, c);
    1.00 + 0.28 * rem_min_n(pre, c) + 0.22 + next_term
        - 0.55 * end_n(pre, c) + 0.35 * c.job_bias + flow_term(pre, c, early_gain(c.progress)) + c.jitter
}

#[inline]
fn score_shortest_proc(pre: &Pre, c: &CandCtx) -> f64 {
    let next_term = next_w_base(c.progress) * 0.20 * next_term_raw(pre, c);
    -1.00 * proc_n(pre, c) + 0.25 * rem_min_n(pre, c) + 0.12 + next_term
        - 0.20 * end_n(pre, c) + 0.25 * c.job_bias + flow_term(pre, c, early_gain(c.progress)) + c.jitter
}

#[inline]
fn score_regret(pre: &Pre, c: &CandCtx) -> f64 {
    let next_term = next_w_base(c.progress) * 0.25 * next_term_raw(pre, c);
    1.05 * pre.reg_n + 0.55 * rem_min_n(pre, c) + 0.22 + next_term
        - 0.68 * end_n(pre, c) + 0.35 * c.job_bias + flow_term(pre, c, early_gain(c.progress)) + c.jitter
}

#[inline]
fn score_end_tight(pre: &Pre, c: &CandCtx) -> f64 {
    let js = pre.jobshopness;
    let mpen = c.machine_penalty.clamp(0.0, 1.0);
    let phase = progress_phase(c.progress);
    let (cp_w, phase_reg_w, next_w, end_w, flow_gain, slack_w, proc_w, flex_w, scarcity_w, mpen_w) = match phase {
        0 => (1.00 + 0.18 * js, 0.32 + 0.28 * js, 0.17 * (0.80 + 0.40 * js), 0.92, 1.24, 0.0, 0.18, 0.24 * FLEX_FACTOR, 0.14, 0.08 * FLEX_FACTOR),
        1 => (1.15 + 0.30 * js, 0.50 + 0.40 * js, 0.24 * (0.90 + 0.50 * js), 1.18, 0.96, pre.slack_base * (0.40 + 0.30 * js), 0.20, 0.30 * FLEX_FACTOR, 0.18, 0.10 * FLEX_FACTOR),
        _ => (1.30 + 0.32 * js, 0.72 + 0.42 * js, 0.18 * (0.70 + 0.45 * js), 1.58, 0.72, pre.slack_base * (0.92 + 0.34 * js), 0.24, 0.34 * FLEX_FACTOR, 0.20, 0.12 * FLEX_FACTOR),
    };
    let slack_term = if slack_w > 0.0 {
        let slack_u = slack_urgency(pre, c.target_mk, c.time, c.product, c.op_idx);
        let reg_boost = if phase == 2 { 0.50 } else { 0.30 };
        slack_w * slack_u * (1.0 + reg_boost * pre.reg_n)
    } else { 0.0 };
    let next_term = next_w * next_term_raw(pre, c);
    cp_w * rem_min_n(pre, c) + 0.12 * rem_avg_n(pre, c) + 0.08 * ops_n(pre, c) + scarcity_w + flex_w
        + (phase_reg_w * FLEX_FACTOR) * pre.reg_n + next_term + slack_term
        - end_w * end_n(pre, c) - proc_w * proc_n(pre, c) - mpen_w * mpen
        + 0.55 * c.job_bias + flow_term(pre, c, flow_gain) + c.jitter
}

#[inline]
fn score_bn_heavy(pre: &Pre, c: &CandCtx) -> f64 {
    let js = pre.jobshopness;
    let bn_n = pre.product_suf_bn[c.product][c.op_idx] / pre.max_job_bn.max(1e-9);
    let load_n = c.dynamic_load / pre.avg_machine_load.max(1e-9);
    let mpen = c.machine_penalty.clamp(0.0, 1.0);
    let phase = progress_phase(c.progress);
    let (bn_w, end_w, phase_reg_w, load_w, density_w, next_w, flow_gain, slack_w, proc_w, mpen_w, scarcity_w) = match phase {
        0 => ((0.44 + 0.26 * js) * pre.bn_focus, 0.58, 0.28 + 0.18 * js, (0.65 + 0.18 * js) * FLEX_FACTOR, 0.12, 0.16 * (0.70 + 0.50 * js), 1.26, 0.0, 0.16, (0.08 + 0.16 * js) * FLEX_FACTOR * 0.95, 0.16),
        1 => ((0.88 + 0.55 * js) * pre.bn_focus, 0.82, 0.60 + 0.25 * js, (0.55 + 0.24 * js) * FLEX_FACTOR, 0.22, 0.23 * (0.70 + 0.65 * js), 0.98, 0.0, 0.18, (0.12 + 0.30 * js) * FLEX_FACTOR * 0.95, 0.18),
        _ => ((0.60 + 0.30 * js) * pre.bn_focus, 1.10, 0.70 + 0.30 * js, (0.18 + 0.08 * js) * FLEX_FACTOR, 0.16, 0.18 * (0.55 + 0.55 * js), 0.70, pre.slack_base * (0.55 + 0.50 * js), 0.20, (0.14 + 0.34 * js) * FLEX_FACTOR, 0.20),
    };
    let slack_term = if slack_w > 0.0 {
        let slack_u = slack_urgency(pre, c.target_mk, c.time, c.product, c.op_idx);
        slack_w * slack_u * (1.0 + 0.45 * pre.reg_n)
    } else { 0.0 };
    let next_term = next_w * next_term_raw(pre, c);
    0.94 * rem_min_n(pre, c) + 0.30 * rem_avg_n(pre, c) + bn_w * bn_n + density_w * density_n(pre, c) + 0.10 * ops_n(pre, c)
        + 0.64 * FLEX_FACTOR + load_w * load_n + (phase_reg_w * FLEX_FACTOR) * pre.reg_n + scarcity_w + next_term + slack_term
        - end_w * end_n(pre, c) - proc_w * proc_n(pre, c) - mpen_w * mpen
        + 0.60 * c.job_bias + flow_term(pre, c, flow_gain) + c.jitter
}

#[inline]
fn score_adaptive(pre: &Pre, c: &CandCtx) -> f64 {
    let js = pre.jobshopness;
    let fl = 1.0 - js;
    let bn_n = pre.product_suf_bn[c.product][c.op_idx] / pre.max_job_bn.max(1e-9);
    let load_n = c.dynamic_load / pre.avg_machine_load.max(1e-9);
    let mpen = c.machine_penalty.clamp(0.0, 1.0);
    let phase = progress_phase(c.progress);
    let (bn_w, end_w, phase_reg_w, load_w, density_w, next_w, flow_gain, slack_w, proc_w, mpen_w, scarcity_w) = match phase {
        0 => ((0.20 + 0.18 * js) * pre.bn_focus, 0.86 * fl + 0.72 * js, 0.24 * fl + 0.46 * js, (0.60 * fl + 0.92 * js) * FLEX_FACTOR, 0.05 * fl + 0.12 * js, 0.16 * (0.65 * fl + 1.20 * js), 1.28, 0.0, 0.18 * fl + 0.14 * js, (0.05 * fl + 0.16 * js) * FLEX_FACTOR, 0.12 * FLEX_FACTOR),
        1 => ((0.48 + 0.42 * js) * pre.bn_focus, 1.00 * fl + 0.92 * js, 0.48 * fl + 0.78 * js, (0.42 * fl + 0.72 * js) * FLEX_FACTOR, 0.08 * fl + 0.20 * js, 0.23 * (0.55 * fl + 1.50 * js), 0.98, 0.0, 0.16 * fl + 0.12 * js, (0.08 * fl + 0.28 * js) * FLEX_FACTOR, 0.18 * FLEX_FACTOR),
        _ => ((0.34 + 0.30 * js) * pre.bn_focus, 1.22 + 0.28 * js, 0.72 * fl + 0.96 * js, (0.18 * fl + 0.32 * js) * FLEX_FACTOR, 0.04 * fl + 0.16 * js, 0.18 * (0.40 * fl + 1.25 * js), 0.72, pre.slack_base * (0.95 + 0.30 * js), 0.12 * fl + 0.10 * js, (0.10 * fl + 0.34 * js) * FLEX_FACTOR, 0.24 * FLEX_FACTOR),
    };
    let slack_term = if slack_w > 0.0 {
        let slack_u = slack_urgency(pre, c.target_mk, c.time, c.product, c.op_idx);
        slack_w * slack_u * (1.0 + 0.55 * pre.reg_n)
    } else { 0.0 };
    let next_term = next_w * next_term_raw(pre, c);
    1.03 * rem_min_n(pre, c) + 0.48 * rem_avg_n(pre, c) + bn_w * bn_n + density_w * density_n(pre, c) + 0.08 * ops_n(pre, c)
        + 0.60 * FLEX_FACTOR + load_w * load_n + (phase_reg_w * FLEX_FACTOR) * pre.reg_n + scarcity_w + next_term + slack_term
        - end_w * end_n(pre, c) - proc_w * proc_n(pre, c) - mpen_w * mpen
        + (0.60 + 0.06 * js) * c.job_bias + flow_term(pre, c, flow_gain) + c.jitter
}

#[inline]
fn score_candidate<const RULE: u8>(pre: &Pre, c: &CandCtx) -> f64 {
    match RULE {
        0 => score_adaptive(pre, c),
        1 => score_bn_heavy(pre, c),
        2 => score_end_tight(pre, c),
        3 => score_critical_path(pre, c),
        4 => score_most_work(pre, c),
        5 => score_early_end(pre, c),
        6 => score_regret(pre, c),
        _ => score_shortest_proc(pre, c),
    }
}

fn choose_rule_bandit(rng: &mut SmallRng, rule_best: &[u32], rule_tries: &[u32], global_best: u32, margin: u32, stuck: usize, late_phase: bool) -> Rule {
    let mut best_seen = global_best;
    for &mk in rule_best { if mk < best_seen { best_seen = mk; } }
    let scale = (margin as f64).max(1.0);
    let s = ((stuck as f64) / 140.0).clamp(0.0, 1.0);
    let explore_mix = (0.10 + 0.55 * s).clamp(0.10, 0.65);
    let mut w = [0.0f64; 8];
    for (i, &r) in RULES.iter().enumerate() {
        let idx = rule_idx(r);
        let mk = rule_best[idx];
        let t = rule_tries[idx].max(1) as f64;
        let delta = mk.saturating_sub(best_seen) as f64;
        let exploit = (-delta / scale).exp();
        let explore = (1.0 / t).sqrt();
        let mut ww = (1.0 - explore_mix) * exploit + explore_mix * explore;
        ww = ww.max(1e-6);
        if late_phase { ww = ww.powf(1.18); }
        w[i] = ww;
    }
    let mut sum = 0.0;
    for i in 0..RULES.len() { sum += w[i].max(0.0); }
    if !(sum > 0.0) { return RULES[rng.gen_range(0..RULES.len())]; }
    let mut r = rng.gen::<f64>() * sum;
    for i in 0..RULES.len() { r -= w[i].max(0.0); if r <= 0.0 { return RULES[i]; } }
    RULES[RULES.len() - 1]
}

#[inline]
fn choose_from_top_weighted_temp(rng: &mut SmallRng, top: &[Cand], temperature: f64) -> Cand {
    if top.len() <= 1 { return top[0]; }
    let flat = temperature.clamp(0.0, 1.0);
    let sharp = 1.0 - flat;
    let n = top.len();
    let mut sum = 0.0;
    for i in 0..n {
        sum += flat + sharp * ((n - i) as f64);
    }
    let mut r = rng.gen::<f64>() * sum;
    for i in 0..n {
        r -= flat + sharp * ((n - i) as f64);
        if r <= 0.0 { return top[i]; }
    }
    top[n - 1]
}

type Guidance<'a> = Option<(&'a [f64], &'a [f64])>;

fn construct_solution_conflict(
    challenge: &Challenge, pre: &Pre, rule: Rule, k: usize, target_mk: Option<u32>,
    rng: &mut SmallRng, guidance: Guidance,
) -> Result<(Solution, u32)> {
    macro_rules! dispatch {
        ($g:expr) => {
            match rule {
                Rule::Adaptive => construct_impl::<0, $g>(challenge, pre, k, target_mk, rng, guidance),
                Rule::BnHeavy => construct_impl::<1, $g>(challenge, pre, k, target_mk, rng, guidance),
                Rule::EndTight => construct_impl::<2, $g>(challenge, pre, k, target_mk, rng, guidance),
                Rule::CriticalPath => construct_impl::<3, $g>(challenge, pre, k, target_mk, rng, guidance),
                Rule::MostWork => construct_impl::<4, $g>(challenge, pre, k, target_mk, rng, guidance),
                Rule::EarlyEnd => construct_impl::<5, $g>(challenge, pre, k, target_mk, rng, guidance),
                Rule::Regret => construct_impl::<6, $g>(challenge, pre, k, target_mk, rng, guidance),
                Rule::ShortestProc => construct_impl::<7, $g>(challenge, pre, k, target_mk, rng, guidance),
            }
        };
    }
    if guidance.is_some() { dispatch!(true) } else { dispatch!(false) }
}

#[inline]
fn construct_impl<const RULE: u8, const GUIDED: bool>(
    challenge: &Challenge, pre: &Pre, k: usize, target_mk: Option<u32>,
    rng: &mut SmallRng, guidance: Guidance,
) -> Result<(Solution, u32)> {
    let num_jobs = challenge.num_jobs;
    let num_machines = challenge.num_machines;
    let (job_bias, machine_penalty): (&[f64], &[f64]) = guidance.unwrap_or((&[], &[]));
    let mut job_next_op = vec![0usize; num_jobs];
    let mut job_ready_time = vec![0u32; num_jobs];
    let mut machine_avail = vec![0u32; num_machines];
    let mut machine_load = pre.machine_load.clone();
    let mut job_schedule: Vec<Vec<(usize, u32)>> = pre.job_ops_len.iter().map(|&len| Vec::with_capacity(len)).collect();
    let mut remaining_ops = pre.total_ops;
    let mut time = 0u32;
    let mut demand: Vec<u16> = vec![0u16; num_machines];
    let mut raw_by_machine: Vec<Vec<Cand>> = (0..num_machines).map(|_| Vec::with_capacity(13)).collect();
    let mut idle_machines: Vec<usize> = (0..num_machines).collect();
    let mut idle_pos: Vec<usize> = (0..num_machines).collect();
    let mut busy_machine_heap: std::collections::BinaryHeap<std::cmp::Reverse<(u32, usize)>> = std::collections::BinaryHeap::with_capacity(num_machines);
    let mut blocked_job_heap: std::collections::BinaryHeap<std::cmp::Reverse<(u32, usize)>> = std::collections::BinaryHeap::with_capacity(num_jobs);
    let mut touched_machines: Vec<usize> = Vec::with_capacity(num_machines);
    let mut top: Vec<Cand> = if k > 0 { Vec::with_capacity(k + 1) } else { Vec::new() };
    let mut ready_by_machine: Vec<Vec<(usize, u32, u32)>> = (0..num_machines).map(|_| Vec::with_capacity(32)).collect();
    let mut job_gen: Vec<u32> = vec![0u32; num_jobs];
    let rigidity = (0.60 + 0.40_f64).clamp(0.0, 2.5);
    let regc = pre.reg_n.clamp(0.0, 4.5);
    let conflict_scale = (0.90 + 0.40 * FLEX_FACTOR).clamp(0.85, 1.75);
    let cap_per_machine = if k == 0 { 12usize } else { (k + 6).min(12) };
    for job in 0..num_jobs {
        if pre.job_ops_len[job] == 0 { continue; }
        let op = pre.product_ops[pre.job_products[job]][0];
        ready_by_machine[op.machine].push((job, job_gen[job], op.pt));
    }
    while remaining_ops > 0 {
        loop {
            while let Some(entry) = busy_machine_heap.peek() {
                let std::cmp::Reverse((t, m)) = *entry;
                if t > time { break; }
                busy_machine_heap.pop();
                if machine_avail[m] == t && idle_pos[m] == NONE_USIZE {
                    idle_pos[m] = idle_machines.len();
                    idle_machines.push(m);
                }
            }
            while let Some(entry) = blocked_job_heap.peek() {
                let std::cmp::Reverse((t, j)) = *entry;
                if t > time { break; }
                blocked_job_heap.pop();
                if job_next_op[j] >= pre.job_ops_len[j] || job_ready_time[j] != t { continue; }
                let op = pre.product_ops[pre.job_products[j]][job_next_op[j]];
                ready_by_machine[op.machine].push((j, job_gen[j], op.pt));
            }
            if idle_machines.is_empty() { break; }
            touched_machines.clear();
            let progress = 1.0 - (remaining_ops as f64) / (pre.total_ops as f64).max(1.0);
            for &m in &idle_machines {
                demand[m] = 0;
                raw_by_machine[m].clear();
                let list = &mut ready_by_machine[m];
                let mut write = 0usize;
                for read in 0..list.len() {
                    let (job, gen, pt) = list[read];
                    if job_gen[job] != gen { continue; }
                    let op_idx = job_next_op[job];
                    if op_idx >= pre.job_ops_len[job] || job_ready_time[job] > time { continue; }
                    list[write] = (job, gen, pt);
                    write += 1;
                    if demand[m] == 0 { touched_machines.push(m); }
                    demand[m] = demand[m].saturating_add(1);
                    let product = pre.job_products[job];
                    let ctx = CandCtx {
                        job,
                        product,
                        op_idx,
                        ops_rem: pre.job_ops_len[job] - op_idx,
                        pt,
                        time,
                        target_mk,
                        end: time.saturating_add(pt),
                        progress,
                        job_bias: if GUIDED { job_bias[job] } else { 0.0 },
                        machine_penalty: if GUIDED { machine_penalty[m] } else { 0.0 },
                        dynamic_load: machine_load[m],
                        jitter: if k > 0 { rng.gen::<f64>() * 1e-9 } else { 0.0 },
                    };
                    let base = score_candidate::<RULE>(pre, &ctx);
                    if raw_by_machine[m].len() < cap_per_machine || base >= raw_by_machine[m][cap_per_machine - 1].score {
                        push_top_k(&mut raw_by_machine[m], Cand { job, machine: m, pt, score: base }, cap_per_machine);
                    }
                }
                list.truncate(write);
            }
            touched_machines.sort_unstable();
            let denom = (idle_machines.len() as f64).max(1.0);
            let conflict_w = (0.09 + 0.26 * pre.jobshopness + 0.16 * (1.0 - progress)).clamp(0.05, 0.45);
            let mut best: Option<Cand> = None;
            top.clear();
            let mut demand_excess_sum = 0u32;
            let mut max_demand = 1u16;
            for &m in &touched_machines {
                let dem_u = demand[m];
                if dem_u > max_demand { max_demand = dem_u; }
                demand_excess_sum = demand_excess_sum.saturating_add(dem_u.saturating_sub(1) as u32);
                let dem = dem_u as f64;
                if dem <= 0.0 || raw_by_machine[m].is_empty() { continue; }
                let dem_n = ((dem - 1.0) / denom).clamp(0.0, 2.5);
                let boost = conflict_w * conflict_scale * dem_n * (1.15 * rigidity + 0.85 * regc);
                for rc in &raw_by_machine[m] {
                    let c = Cand { job: rc.job, machine: rc.machine, pt: rc.pt, score: rc.score + boost };
                    if k == 0 {
                        if best.map_or(true, |bb| c.score > bb.score) { best = Some(c); }
                    } else if top.len() < k || c.score >= top[k - 1].score {
                        push_top_k(&mut top, c, k);
                    }
                }
            }
            let select_temp = if k == 0 || top.len() <= 1 { 0.0 } else {
                let conflict_avg = ((demand_excess_sum as f64) / denom).clamp(0.0, 3.0) / 3.0;
                let conflict_peak = ((max_demand.saturating_sub(1)) as f64).clamp(0.0, 4.0) / 4.0;
                ((1.0 - progress) * (0.22 + 0.58 * conflict_avg + 0.20 * conflict_peak)).clamp(0.0, 0.92)
            };
            let chosen = if k == 0 {
                match best { Some(c) => c, None => break }
            } else {
                if top.is_empty() { break; }
                choose_from_top_weighted_temp(rng, &top, select_temp)
            };
            let job = chosen.job;
            let machine = chosen.machine;
            let pt = chosen.pt;
            let op = pre.product_ops[pre.job_products[job]][job_next_op[job]];
            debug_assert!(machine_avail[machine] <= time && op.machine == machine);
            let end_time = time.saturating_add(pt);
            job_schedule[job].push((machine, time));
            job_next_op[job] += 1;
            job_ready_time[job] = end_time;
            machine_avail[machine] = end_time;
            remaining_ops -= 1;
            job_gen[job] = job_gen[job].wrapping_add(1);
            let pos = idle_pos[machine];
            if pos != NONE_USIZE {
                let last = idle_machines.pop().unwrap();
                if pos < idle_machines.len() {
                    idle_machines[pos] = last;
                    idle_pos[last] = pos;
                }
                idle_pos[machine] = NONE_USIZE;
            }
            busy_machine_heap.push(std::cmp::Reverse((end_time, machine)));
            if job_next_op[job] < pre.job_ops_len[job] {
                blocked_job_heap.push(std::cmp::Reverse((end_time, job)));
            }
            let v = machine_load[op.machine] - op.pt as f64;
            machine_load[op.machine] = if v > 0.0 { v } else { 0.0 };
            if remaining_ops == 0 { break; }
        }
        if remaining_ops == 0 { break; }
        let next_machine_time = loop {
            match busy_machine_heap.peek() {
                Some(entry) => {
                    let std::cmp::Reverse((t, m)) = *entry;
                    if machine_avail[m] != t || t <= time {
                        busy_machine_heap.pop();
                        continue;
                    }
                    break Some(t);
                }
                None => break None,
            }
        };
        let next_job_time = loop {
            match blocked_job_heap.peek() {
                Some(entry) => {
                    let std::cmp::Reverse((t, j)) = *entry;
                    if job_next_op[j] >= pre.job_ops_len[j] || job_ready_time[j] != t || t <= time {
                        blocked_job_heap.pop();
                        continue;
                    }
                    break Some(t);
                }
                None => break None,
            }
        };
        time = match (next_machine_time, next_job_time) {
            (Some(a), Some(b)) => a.min(b),
            (Some(a), None) => a,
            (None, Some(b)) => b,
            (None, None) => return Err(anyhow!("Stalled")),
        };
    }
    let mk = machine_avail.into_iter().max().unwrap_or(0);
    Ok((Solution { job_schedule }, mk))
}

#[inline]
pub(super) fn rebuild_machine_pred_nodes(ds: &DisjSchedule, machine_pred_node: &mut [usize]) {
    machine_pred_node.fill(NONE_USIZE);
    for seq in &ds.machine_seq {
        for i in 1..seq.len() {
            machine_pred_node[seq[i]] = seq[i - 1];
        }
    }
}

fn rebuild_machine_succ_indeg(ds: &DisjSchedule, machine_succ: &mut [usize], indeg_full: &mut [u16]) {
    indeg_full.copy_from_slice(&ds.indeg_job_plus1);
    for seq in &ds.machine_seq {
        if seq.is_empty() { continue; }
        indeg_full[seq[0]] -= 1;
        let mut prev = seq[0];
        for &v in &seq[1..] {
            machine_succ[prev] = v;
            prev = v;
        }
        machine_succ[prev] = NONE_USIZE;
    }
}

#[inline]
fn u2n(x: usize) -> u32 { if x == NONE_USIZE { NONE_U32 } else { x as u32 } }

#[inline]
fn n2u(x: u32) -> usize { if x == NONE_U32 { NONE_USIZE } else { x as usize } }

type HGraph = super::super::js_graph::graph::Graph;
type HModel = super::super::js_graph::model::Model;

fn hg_load(hg: &mut HGraph, hm: &HModel, ds: &DisjSchedule) -> bool {
    let mut sched: Vec<Vec<(usize, u32)>> = (0..ds.num_jobs)
        .map(|j| vec![(0usize, 0u32); ds.job_offsets[j + 1] - ds.job_offsets[j]])
        .collect();
    for m in 0..ds.num_machines {
        for (i, &o) in ds.machine_seq[m].iter().enumerate() {
            sched[ds.node_job[o]][ds.node_op[o]] = (m, i as u32);
        }
    }
    hg.load_schedule(hm, &sched)
}

struct MachineEndSinks {
    nodes: [usize; 64],
    active: u64,
}

impl MachineEndSinks {
    fn set_tail(&mut self, machine: usize, tail: Option<usize>, job_succ: &[usize]) {
        let bit = 1u64 << machine;
        if let Some(node) = tail.filter(|&node| job_succ[node] == NONE_USIZE) {
            self.nodes[machine] = node;
            self.active |= bit;
        } else {
            self.active &= !bit;
        }
    }

    fn summary(&self, head: &[u32], duration: &[u32]) -> (u32, usize, bool) {
        let mut active = self.active;
        debug_assert_ne!(active, 0);
        let mut makespan = 0;
        let mut last = NONE_USIZE;
        let mut unique = true;
        while active != 0 {
            let machine = active.trailing_zeros() as usize;
            active &= active - 1;
            let node = self.nodes[machine];
            let finish = head[node] + duration[node];
            if finish > makespan {
                makespan = finish;
                last = node;
                unique = true;
            } else if finish == makespan {
                last = last.min(node);
                unique = false;
            }
        }
        (makespan, last, unique)
    }
}

#[inline]
fn hg_eval_nd(
    hg: &mut HGraph,
    node_pt: &[u32],
    sinks: &[usize],
    prune: bool,
    machine_ends: Option<&MachineEndSinks>,
) -> Option<(u32, usize, bool)> {
    if let Some(ends) = machine_ends {
        if prune {
            hg.update_js_heads::<true>()?;
            hg.compute_tails_js_with_pruning::<true>();
        } else {
            hg.update_js_heads::<false>()?;
            hg.compute_tails_js();
        }
        let result = ends.summary(&hg.head, node_pt);
        hg.makespan = result.0;
        return Some(result);
    }
    let mk = if prune {
        let makespan = hg.evaluate_js_with_pruning::<true>()?;
        hg.compute_tails_js_with_pruning::<true>();
        makespan
    } else {
        let makespan = hg.evaluate_js()?;
        hg.compute_tails_js();
        makespan
    };
    let mut mk_node = NONE_USIZE;
    let mut hits = 0usize;
    for &u in sinks {
        let hit = unsafe { *hg.head.get_unchecked(u) }.saturating_add(unsafe { *node_pt.get_unchecked(u) }) == mk;
        mk_node = if hit & (mk_node == NONE_USIZE) { u } else { mk_node };
        hits += hit as usize;
    }
    Some((mk, mk_node, hits <= 1))
}

#[inline]
fn hg_sinks(ds: &DisjSchedule) -> Vec<usize> {
    (0..ds.n).filter(|&u| ds.job_succ[u] == NONE_USIZE).collect()
}

fn nd_sync(ds: &DisjSchedule, buf: &mut EvalBuf, machine_pred_node: &[usize]) {
    for u in 0..ds.n {
        let r = &mut buf.nd[u];
        r.pt = ds.node_pt[u];
        r.job_succ = u2n(ds.job_succ[u]);
        r.machine_succ = u2n(buf.machine_succ[u]);
        r.best_pred = u2n(buf.best_pred[u]);
        r.machine_pred = u2n(machine_pred_node[u]);
    }
}

#[inline(always)]
fn bp_of(nd: &[NodeRec], job_pred: &[usize], u: usize, head: &[u32]) -> usize {
    let (jt, mt, jp, mp) = tight_preds(nd, job_pred, u, head);
    if jt { jp } else if mt { mp } else { NONE_USIZE }
}

#[inline(always)]
fn store_critical_position(
    counts: &mut [usize], positions: &mut [usize], width: usize, tm: &TabuMirror, node: usize,
) {
    // A DAG path visits each node once and can contain at most width nodes on one machine.
    unsafe {
        let machine = *tm.node_machine.get_unchecked(node);
        let count = counts.get_unchecked_mut(machine);
        *positions.get_unchecked_mut((machine + 1) * width - 1 - *count) =
            *tm.current_pos.get_unchecked(node);
        *count += 1;
    }
}

#[inline(always)]
fn tight_preds(nd: &[NodeRec], job_pred: &[usize], u: usize, head: &[u32]) -> (bool, bool, usize, usize) {
    let last = head.len() - 1;
    let h = unsafe { *head.get_unchecked(u) };
    let jp = unsafe { *job_pred.get_unchecked(u) };
    let jpc = jp.min(last);
    let jt = (jp != NONE_USIZE) & (unsafe { *head.get_unchecked(jpc) }.saturating_add(unsafe { nd.get_unchecked(jpc) }.pt) == h);
    let mp32 = unsafe { nd.get_unchecked(u) }.machine_pred;
    let mp = n2u(mp32);
    let mpc = mp.min(last);
    let mt = (mp32 != NONE_U32) & (unsafe { *head.get_unchecked(mpc) }.saturating_add(unsafe { nd.get_unchecked(mpc) }.pt) == h);
    (jt, mt, jp, mp)
}

#[inline(always)]
fn settle_path(ds: &DisjSchedule, buf: &mut EvalBuf, indeg_full: &[u16], job_pred: &[usize], mk_node: usize, single: bool, head: &[u32], mk: u32, rank_ties: bool) -> Option<(usize, bool)> {
    let mut clear = single;
    if clear && mk_node != NONE_USIZE {
        let nd = &buf.nd;
        let mut u = mk_node;
        loop {
            let (jt, mt, jp, mp) = tight_preds(nd, job_pred, u, head);
            if jt == mt { clear = !jt; break; }
            u = if jt { jp } else { mp };
        }
    }
    if clear { return Some((mk_node, false)); }
    let node = if rank_ties {
        settle_topo_by_rank(ds, buf, indeg_full, job_pred, head, mk)?
    } else {
        settle_topo_nd(ds, buf, indeg_full, head, mk)?
    };
    Some((node, true))
}

fn settle_topo_by_rank(
    ds: &DisjSchedule,
    buf: &mut EvalBuf,
    indeg_full: &[u16],
    job_pred: &[usize],
    head: &[u32],
    makespan: u32,
) -> Option<usize> {
    let n = ds.n;
    buf.indeg[..n].copy_from_slice(indeg_full);
    let mut pending = 0;
    for job in 0..ds.num_jobs {
        let root = ds.job_offsets[job];
        if root < ds.job_offsets[job + 1] && buf.indeg[root] == 0 {
            buf.stack[pending] = root;
            pending += 1;
        }
    }
    // The incremental graph supplies exact heads and an acyclic schedule.
    // Use the full evaluator's start buffer for the original LIFO pop order.
    let mut rank = 0u32;
    while pending > 0 {
        pending -= 1;
        let node = buf.stack[pending];
        buf.start[node] = rank;
        rank += 1;
        let record = buf.nd[node];
        if head[node].saturating_add(record.pt) == makespan {
            let mut current = node;
            loop {
                let (job_tight, machine_tight, job, machine) =
                    tight_preds(&buf.nd, job_pred, current, head);
                let previous = match (job_tight, machine_tight) {
                    (true, true) => {
                        if buf.start[job] <= buf.start[machine] { job } else { machine }
                    }
                    (true, false) => job,
                    (false, true) => machine,
                    (false, false) => NONE_USIZE,
                };
                buf.nd[current].best_pred = u2n(previous);
                if previous == NONE_USIZE {
                    return Some(node);
                }
                current = previous;
            }
        }
        for successor in [record.job_succ, record.machine_succ] {
            if successor != NONE_U32 {
                let successor = successor as usize;
                buf.indeg[successor] -= 1;
                if buf.indeg[successor] == 0 {
                    buf.stack[pending] = successor;
                    pending += 1;
                }
            }
        }
    }
    None
}

fn settle_topo_nd(ds: &DisjSchedule, buf: &mut EvalBuf, indeg_full: &[u16], head: &[u32], mk: u32) -> Option<usize> {
    let n = ds.n;
    let nd = &mut buf.nd;
    for u in 0..n {
        let r = unsafe { nd.get_unchecked_mut(u) };
        r.indeg = unsafe { *indeg_full.get_unchecked(u) } as u32;
        r.best_pred = NONE_U32;
    }
    nd[n].indeg = u32::MAX;
    let mut sl = 0usize;
    for j in 0..ds.num_jobs {
        let h = ds.job_offsets[j];
        if h < ds.job_offsets[j + 1] && unsafe { nd.get_unchecked(h) }.indeg == 0 {
            unsafe { *buf.stack.get_unchecked_mut(sl) = h; }
            sl += 1;
        }
    }
    let mut popped = 0usize;
    let mut mk_node = NONE_USIZE;
    while sl > 0 {
        sl -= 1;
        let u = unsafe { *buf.stack.get_unchecked(sl) };
        popped += 1;
        let ru = unsafe { *nd.get_unchecked(u) };
        let end_u = unsafe { *head.get_unchecked(u) }.saturating_add(ru.pt);
        mk_node = if (end_u == mk) & (mk_node == NONE_USIZE) { u } else { mk_node };
        settle_relax(nd, head, &mut buf.stack, &mut sl, u, end_u, (ru.job_succ as usize).min(n), n);
        settle_relax(nd, head, &mut buf.stack, &mut sl, u, end_u, (ru.machine_succ as usize).min(n), n);
    }
    if popped != n { return None; }
    Some(mk_node)
}

#[inline(always)]
fn settle_relax(nd: &mut [NodeRec], head: &[u32], stack: &mut [usize], sl: &mut usize, u: usize, end_u: u32, s: usize, n: usize) {
    let r = unsafe { nd.get_unchecked_mut(s) };
    let tight = (end_u == unsafe { *head.get_unchecked(s.min(n - 1)) }) & (r.best_pred == NONE_U32);
    r.best_pred = if tight { u as u32 } else { r.best_pred };
    r.indeg = r.indeg.wrapping_sub(1);
    unsafe { *stack.get_unchecked_mut(*sl) = s; }
    *sl += (r.indeg == 0) as usize;
}

#[inline(always)]
fn estimate_swap_nd(u: usize, v: usize, nd: &[NodeRec], job_pred: &[usize], head: &[u32], qend: &[u32]) -> u32 {
    let rend = |i: usize| -> u32 { unsafe { *head.get_unchecked(i) }.saturating_add(unsafe { nd.get_unchecked(i) }.pt) };
    let q_at = |i: usize| -> u32 { unsafe { *qend.get_unchecked(i) } };
    let last = head.len() - 1;
    let ru = unsafe { *nd.get_unchecked(u) };
    let rv = unsafe { *nd.get_unchecked(v) };
    let jp_u = unsafe { *job_pred.get_unchecked(u) };
    let jp_v = unsafe { *job_pred.get_unchecked(v) };
    let r_jp_v = rend(jp_v.min(last)) & 0u32.wrapping_sub((jp_v != NONE_USIZE) as u32);
    let r_mp_u = rend((ru.machine_pred as usize).min(last)) & 0u32.wrapping_sub((ru.machine_pred != NONE_U32) as u32);
    let new_r_v = r_jp_v.max(r_mp_u);
    let r_jp_u = rend(jp_u.min(last)) & 0u32.wrapping_sub((jp_u != NONE_USIZE) as u32);
    let new_r_u = r_jp_u.max(new_r_v.saturating_add(rv.pt));
    let q_js_u = q_at((ru.job_succ as usize).min(last)) & 0u32.wrapping_sub((ru.job_succ != NONE_U32) as u32);
    let q_ms_v = q_at((rv.machine_succ as usize).min(last)) & 0u32.wrapping_sub((rv.machine_succ != NONE_U32) as u32);
    let new_q_u = q_js_u.max(q_ms_v);
    let q_js_v = q_at((rv.job_succ as usize).min(last)) & 0u32.wrapping_sub((rv.job_succ != NONE_U32) as u32);
    let new_q_v = q_js_v.max(ru.pt.saturating_add(new_q_u));
    let path_v = new_r_v.saturating_add(rv.pt).saturating_add(new_q_v);
    let path_u = new_r_u.saturating_add(ru.pt).saturating_add(new_q_u);
    path_v.max(path_u)
}


#[inline]
fn rebuild_machine_pos_map(machine_seq: &[Vec<usize>], node_pos: &mut [usize]) {
    for seq in machine_seq {
        for (pos, &node) in seq.iter().enumerate() {
            node_pos[node] = pos;
        }
    }
}

#[inline]
fn collect_guided_kick_moves<const CLONE_FIFO: bool>(
    ds: &DisjSchedule,
    best_pred: &[usize],
    mk_node: usize,
    current_pos: &[usize],
    node_machine: &[usize],
    ref_pos: &[usize],
    clone_classes: &[usize],
    used_machine: &mut [u8],
    out: &mut Vec<(u32, usize, usize)>,
) {
    out.clear();
    used_machine.fill(0);
    let mut u = mk_node;
    while u != NONE_USIZE {
        let m = node_machine[u];
        if used_machine[m] == 0 {
            let pos = current_pos[u];
            let target = ref_pos[u];
            let seq = &ds.machine_seq[m];
            if pos > target && pos > 0 {
                let left = seq[pos - 1];
                if ref_pos[u] < ref_pos[left]
                    && (!CLONE_FIFO || clone_classes[u] != clone_classes[left]) {
                    out.push(((pos - target) as u32, m, pos - 1));
                    used_machine[m] = 1;
                }
            } else if pos < target && pos + 1 < seq.len() {
                let right = seq[pos + 1];
                if ref_pos[u] > ref_pos[right]
                    && (!CLONE_FIFO || clone_classes[u] != clone_classes[right]) {
                    out.push(((target - pos) as u32, m, pos));
                    used_machine[m] = 1;
                }
            }
        }
        u = best_pred[u];
    }
}

fn ts_seed_key(pre: &Pre, num_machines: usize, sol: &Solution) -> Vec<u32> {
    let num_jobs = sol.job_schedule.len();
    if num_jobs != pre.job_ops_len.len() { return Vec::new(); }
    let mut job_offsets = vec![0usize; num_jobs + 1];
    for j in 0..num_jobs { job_offsets[j + 1] = job_offsets[j] + pre.job_ops_len[j]; }
    let mut per_machine: Vec<Vec<(u32, usize)>> = vec![Vec::new(); num_machines];
    for j in 0..num_jobs {
        if sol.job_schedule[j].len() != pre.job_ops_len[j] { return Vec::new(); }
        for (k, &(m, st)) in sol.job_schedule[j].iter().enumerate() {
            if m >= num_machines { return Vec::new(); }
            per_machine[m].push((st, job_offsets[j] + k));
        }
    }
    let mut key: Vec<u32> = Vec::with_capacity(job_offsets[num_jobs] + num_machines);
    for m in 0..num_machines {
        per_machine[m].sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        for &(_, id) in &per_machine[m] { key.push(id as u32); }
        key.push(u32::MAX);
    }
    key
}

#[inline]
fn ts_seed_key_distance(a: &[u32], b: &[u32]) -> u32 {
    if a.is_empty() || b.is_empty() || a.len() != b.len() { return 0; }
    let mut d = 0u32;
    for (&ai, &bi) in a.iter().zip(b.iter()) {
        d += (ai != bi) as u32;
    }
    d
}

#[inline(always)]
fn tie_break(tie_n: &mut u64, tseed: &mut u64) -> bool {
    *tie_n = tie_n.saturating_add(1);
    *tseed ^= tseed.wrapping_shl(13);
    *tseed ^= tseed.wrapping_shr(7);
    *tseed ^= tseed.wrapping_shl(17);
    (*tseed % (*tie_n).max(1)) == 0
}

struct MoveSel {
    best: Option<(usize, usize, u32)>,
    best_key: u32,
    best_tie_n: u64,
    relaxed: Option<(usize, usize, u32)>,
    relaxed_key: u32,
    relaxed_tie_n: u64,
}

impl MoveSel {
    fn new() -> Self {
        Self { best: None, best_key: u32::MAX, best_tie_n: 0, relaxed: None, relaxed_key: u32::MAX, relaxed_tie_n: 0 }
    }

    #[inline(always)]
    fn offer(&mut self, m: usize, pos: usize, est_mk: u32, adj_mk: u32, admissible: bool, tseed: &mut u64) {
        if admissible {
            if adj_mk < self.best_key { self.best_key = adj_mk; self.best = Some((m, pos, est_mk)); self.best_tie_n = 1; }
            else if adj_mk == self.best_key && tie_break(&mut self.best_tie_n, tseed) { self.best = Some((m, pos, est_mk)); }
        }
        if adj_mk < self.relaxed_key { self.relaxed_key = adj_mk; self.relaxed = Some((m, pos, est_mk)); self.relaxed_tie_n = 1; }
        else if adj_mk == self.relaxed_key && tie_break(&mut self.relaxed_tie_n, tseed) { self.relaxed = Some((m, pos, est_mk)); }
    }
}

#[inline(always)]
fn for_each_block(positions: &[usize], seq: &[usize], head: &[u32], node_pt: &[u32], mut f: impl FnMut(usize, usize)) {
    let rend = |node: usize| -> u32 { unsafe { (*head.get_unchecked(node)).saturating_add(*node_pt.get_unchecked(node)) } };
    let mut run_start = positions[0];
    let mut prev_pos = run_start;
    let mut prev_end = rend(unsafe { *seq.get_unchecked(prev_pos) });
    for &pos in &positions[1..] {
        let node = unsafe { *seq.get_unchecked(pos) };
        let extend = (pos == prev_pos + 1) & (unsafe { *head.get_unchecked(node) } == prev_end);
        if !extend {
            if prev_pos > run_start { f(run_start, prev_pos); }
            run_start = pos;
        }
        prev_pos = pos;
        prev_end = rend(node);
    }
    if prev_pos > run_start { f(run_start, prev_pos); }
}

struct TabuMirror {
    current_pos: Vec<usize>,
    node_machine: Vec<usize>,
    machine_pred_node: Vec<usize>,
    indeg_full: Vec<u16>,
    prune_updates: bool,
    machine_end_sinks: Option<MachineEndSinks>,
}

fn reload_mirror(ds: &DisjSchedule, buf: &mut EvalBuf, tm: &mut TabuMirror, hg: &mut HGraph, hm: &HModel, sinks: &[usize]) -> Option<(u32, usize, bool)> {
    rebuild_machine_pred_nodes(ds, &mut tm.machine_pred_node);
    for m in 0..ds.num_machines {
        if let Some(ends) = tm.machine_end_sinks.as_mut() {
            ends.set_tail(m, ds.machine_seq[m].last().copied(), &ds.job_succ);
        }
        for (i, &node) in ds.machine_seq[m].iter().enumerate() {
            tm.current_pos[node] = i;
            tm.node_machine[node] = m;
        }
    }
    rebuild_machine_succ_indeg(ds, &mut buf.machine_succ, &mut tm.indeg_full);
    nd_sync(ds, buf, &tm.machine_pred_node);
    if !hg_load(hg, hm, ds) { return None; }
    hg_eval_nd(hg, &ds.node_pt, sinks, tm.prune_updates, tm.machine_end_sinks.as_ref())
}

#[inline(always)]
fn tabu_search_phase(
    bound: &super::BoundState,
    pre: &Pre, challenge: &Challenge, base_sol: &Solution, max_iterations: usize, tenure: usize,
    stall_stop: usize,
    publish: &dyn Fn(&Solution) -> Result<()>, published_mk: u32, traj_salt: u64,
) -> Result<Option<(Solution, u32)>> {
    tabu_search_phase_impl::<true, false, false, false, false>(bound, pre, challenge, base_sol, max_iterations, tenure, stall_stop, publish, published_mk, 0, traj_salt, None, 0, &[])
}

#[inline(always)]
fn tabu_search_phase_impl<const RESTORE: bool, const KICK: bool, const LIMITED: bool, const DUAL_PATH: bool, const CLONE_FIFO: bool>(
    bound: &super::BoundState,
    pre: &Pre, challenge: &Challenge, base_sol: &Solution, max_iterations: usize, tenure: usize,
    stall_stop: usize,
    publish: &dyn Fn(&Solution) -> Result<()>, published_mk: u32, pass_id: usize, traj_salt: u64,
    quality_target: Option<i128>, fuel_floor: u64, clone_classes: &[usize],
) -> Result<Option<(Solution, u32)>> {
    tabu_search_phase_core::<RESTORE, KICK, LIMITED, DUAL_PATH, CLONE_FIFO, false>(
        bound, pre, challenge, base_sol, max_iterations, tenure, stall_stop, publish,
        published_mk, pass_id, traj_salt, quality_target, fuel_floor, clone_classes, None, 0,
    )
}

fn tabu_search_phase_core<
    const RESTORE: bool, const KICK: bool, const LIMITED: bool, const DUAL_PATH: bool,
    const CLONE_FIFO: bool, const PROBE: bool,
>(
    bound: &super::BoundState,
    pre: &Pre, challenge: &Challenge, base_sol: &Solution, max_iterations: usize, tenure: usize,
    stall_stop: usize,
    publish: &dyn Fn(&Solution) -> Result<()>, published_mk: u32, pass_id: usize, traj_salt: u64,
    quality_target: Option<i128>, fuel_floor: u64, clone_classes: &[usize],
    mut probe: Option<&mut probe_start::Progress>, reserved_moves: usize,
) -> Result<Option<(Solution, u32)>> {
    if !PROBE { bound.check_triage()?; }
    let (max_iterations, stall_stop) = match (LIMITED, bound.triage) {
        (false, Some(t)) => (t.scale(max_iterations), t.scale(stall_stop)),
        _ => (max_iterations, stall_stop),
    };
    let mut ds = build_disj_from_solution(pre, challenge, base_sol)?;
    if ds.node_pt.iter().any(|&p| p == 0) { return Ok(None); }
    let n = ds.n;
    debug_assert!(!CLONE_FIFO || (!KICK && !DUAL_PATH && clone_classes.len() == n));
    let mut buf = EvalBuf::new(n);
    let Some((initial_mk, initial_node)) = eval_disj(&ds, &mut buf) else { return Ok(None) };
    let mut best_global_mk = initial_mk;
    let mut best_global_machine_seq = ds.machine_seq.clone();
    let tenure_delta = (tenure / 3).max(2);
    let rank_ties = bound.triage.is_some_and(|triage| triage.topological_rank_ties);
    let collect_critical_once =
        !LIMITED && bound.triage.is_some_and(|triage| triage.collect_critical_once);
    let max_no_improve = (max_iterations / 2).max(60);
    let mut pair_offsets = vec![0usize; ds.num_machines + 1];
    for m in 0..ds.num_machines {
        let len = ds.machine_seq[m].len();
        pair_offsets[m + 1] = pair_offsets[m] + len.saturating_mul(len.saturating_sub(1)) / 2;
    }
    let mut tabu_expiry = vec![0usize; pair_offsets[ds.num_machines]];
    let mut no_improve = 0usize;
    let mut pseed: u64 = (challenge.seed[0] as u64).wrapping_mul(0x9E3779B97F4A7C15) ^ (initial_mk as u64).wrapping_shl(16) ^ (n as u64).wrapping_mul(0x517CC1B727220A95);
    if traj_salt != 0 { pseed ^= traj_salt.wrapping_mul(0x2545F4914F6CDD1D); }
    let mut tseed: u64 = ((challenge.seed[0] as u64).wrapping_mul(0xD1B54A32D192ED03)
        ^ (initial_mk as u64).wrapping_mul(0xA24BAED4963EE407)
        ^ (n as u64).wrapping_shl(32)) | 1;
    let mut job_pred_node = vec![NONE_USIZE; n];
    for j in 0..ds.num_jobs { let base = ds.job_offsets[j]; let end = ds.job_offsets[j + 1]; for k in (base + 1)..end { job_pred_node[k] = k - 1; } }
    let crit_ml = ds.machine_seq.iter().map(|s| s.len()).max().unwrap_or(0).max(1);
    let mut crit_pos_flat = vec![0usize; ds.num_machines * crit_ml];
    let mut crit_cnt = vec![0usize; ds.num_machines];
    let mut machine_last_pick = vec![0usize; ds.num_machines];
    let mut guided_kicks: Vec<(u32, usize, usize)> = Vec::with_capacity(ds.num_machines);
    let mut guided_used_machine = vec![0u8; ds.num_machines];
    let mut tm = TabuMirror {
        current_pos: vec![0usize; n],
        node_machine: vec![0usize; n],
        machine_pred_node: vec![NONE_USIZE; n],
        indeg_full: vec![0u16; n],
        prune_updates: bound.triage.is_some_and(|triage| {
            triage.prune_graph_updates && triage.uncertain()
        }),
        machine_end_sinks: (bound.triage.is_some_and(|triage| {
            triage.machine_end_sinks && triage.uncertain()
        }) && ds.num_machines <= 64
            && ds.node_pt.iter().map(|&duration| u64::from(duration)).sum::<u64>() < u64::from(u32::MAX))
            .then_some(MachineEndSinks { nodes: [0; 64], active: 0 }),
    };
    let hm = HModel::build(challenge);
    let mut hg = HGraph::new(&hm);
    if !LIMITED && !tm.prune_updates
        && bound.triage.is_some_and(|triage| {
            triage.rank_graph_distances
                && (triage.uncertain() || (triage.rank_graph_early && triage.class.get().is_none()))
        })
        && ds.node_pt.iter().all(|&duration| u16::try_from(duration).is_ok())
        && ds.node_pt.iter().map(|&duration| u64::from(duration)).sum::<u64>() <= u64::from(u32::MAX)
    {
        hg.enable_js_rank_distances();
    } else if bound.triage.is_some_and(|triage| triage.dense_graph_distances && triage.uncertain())
        && ds.node_pt.iter().map(|&duration| u64::from(duration)).sum::<u64>() <= u64::from(u32::MAX)
    {
        hg.enable_js_dense_distances();
    }
    let sinks = hg_sinks(&ds);
    let Some((mut cur_mk, mut mk_node, mut mk_single)) = reload_mirror(&ds, &mut buf, &mut tm, &mut hg, &hm, &sinks) else { return Ok(None) };
    let node_local = tm.current_pos.clone();
    let mut best_global_pos = node_local.clone();
    let diversify_threshold = (max_no_improve / 3).max(20);
    let diversify_unit = (pre.avg_op_min * (0.10 + 0.16 * pre.jobshopness)).max(1.0) as u32;
    let kick_step = (max_no_improve / 4).max(1);
    const DUAL_PATH_ITERATION_RESERVE: usize = 64;
    let dual_path_limit = max_iterations.saturating_sub(DUAL_PATH_ITERATION_RESERVE);
    let mut dual_path_attempted = false;
    let mut kicks_left = 4usize;
    let mut stall_best = initial_mk;
    let mut stall_last_gain = 0usize;
    if KICK {
        debug_assert!(pass_id > 0);
        pseed ^= (pass_id as u64).wrapping_mul(0x9E3779B97F4A7C15);
        tseed = (tseed ^ (pass_id as u64).wrapping_mul(0xD1B54A32D192ED03)) | 1;
    }
    for iter in 0..max_iterations.saturating_sub(reserved_moves) {
        if PROBE {
            let progress = probe.as_deref().expect("probe progress");
            if progress.steps == probe_start::MOVES_PER_START
                || super::super::fuel_left() <= progress.fuel_floor
            {
                break;
            }
        }
        if DUAL_PATH && dual_path_attempted && iter >= dual_path_limit {
            break;
        }
        if LIMITED && iter % 64 == 0 && super::super::fuel_left() <= fuel_floor {
            break;
        }
        if quality_target.map_or(false, |target| bound.triage.map_or(false, |t| {
            t.quality(cur_mk.min(best_global_mk).min(published_mk)).map_or(false, |q| q as i128 >= target)
        })) { break; }
        if cur_mk as u64 == bound.lb {
            if PROBE { break; }
            let sol = disj_to_solution(pre, &ds, &hg.head);
            publish(&sol)?;
            return Ok(Some((sol, cur_mk)));
        }
        if !PROBE { bound.check_triage()?; }
        if KICK && iter == 0 {
            let mut node = initial_node;
            while node != NONE_USIZE {
                let pred = buf.best_pred[node];
                let m = tm.node_machine[node];
                let pos = tm.current_pos[node];
                if pred != NONE_USIZE && pos > 0 && ds.machine_seq[m][pos - 1] == pred
                    && ds.node_job[pred] != ds.node_job[node] {
                    guided_kicks.push((0, m, pos - 1));
                }
                node = pred;
            }
            if !guided_kicks.is_empty() {
                let (_, m, pos) = guided_kicks[(pass_id - 1) % guided_kicks.len()];
                ds.machine_seq[m].swap(pos, pos + 1);
                let ev = reload_mirror(&ds, &mut buf, &mut tm, &mut hg, &hm, &sinks);
                let value = match ev {
                    Some(value) => {
                        let (a, b) = (pos, pos + 1);
                        tabu_expiry[pair_offsets[m] + b * (b - 1) / 2 + a] = tenure;
                        value
                    }
                    None => {
                        ds.machine_seq[m].swap(pos, pos + 1);
                        let Some(value) = reload_mirror(&ds, &mut buf, &mut tm, &mut hg, &hm, &sinks) else { break };
                        value
                    }
                };
                cur_mk = value.0; mk_node = value.1; mk_single = value.2;
            }
            continue;
        }
        if stall_stop > 0 {
            if cur_mk < stall_best {
                stall_best = cur_mk;
                stall_last_gain = iter;
            }
            if iter - stall_last_gain >= stall_stop { break; }
        }
        if no_improve >= max_no_improve {
            if kicks_left == 0 { break; }
            ds.machine_seq.clone_from(&best_global_machine_seq);
            no_improve = 0;
            kicks_left -= 1;
            tabu_expiry.fill(0);
            let Some((mk, node, single)) = reload_mirror(&ds, &mut buf, &mut tm, &mut hg, &hm, &sinks) else { break };
            cur_mk = mk; mk_node = node; mk_single = single;
            continue;
        }
        if no_improve > 0 && no_improve % kick_step == 0 && kicks_left > 0 && no_improve / kick_step <= 4 {
            if DUAL_PATH && !dual_path_attempted && iter < dual_path_limit {
                dual_path_attempted = true;
                if let Some(swaps) = super::dual_path_kick::choose_swaps(&ds, &tm.current_pos, cur_mk) {
                    for &(machine, position) in &swaps {
                        ds.machine_seq[machine].swap(position, position + 1);
                    }
                    if let Some((mk, node, single)) =
                        reload_mirror(&ds, &mut buf, &mut tm, &mut hg, &hm, &sinks)
                    {
                        for &(machine, _) in &swaps {
                            machine_last_pick[machine] = iter;
                        }
                        kicks_left -= 1;
                        no_improve += 1;
                        cur_mk = mk;
                        mk_node = node;
                        mk_single = single;
                        continue;
                    }
                    for &(machine, position) in &swaps {
                        ds.machine_seq[machine].swap(position, position + 1);
                    }
                    let Some((mk, node, single)) =
                        reload_mirror(&ds, &mut buf, &mut tm, &mut hg, &hm, &sinks)
                    else {
                        break;
                    };
                    cur_mk = mk;
                    mk_node = node;
                    mk_single = single;
                }
            }
            let Some((node, exact)) = settle_path(&ds, &mut buf, &tm.indeg_full, &job_pred_node, mk_node, mk_single, &hg.head, cur_mk, rank_ties) else { break };
            mk_node = node;
            if exact { for u in 0..n { buf.best_pred[u] = n2u(buf.nd[u].best_pred); } }
            else { for u in 0..n { buf.best_pred[u] = bp_of(&buf.nd, &job_pred_node, u, &hg.head); } }
            let ref_first = &node_local[..];
            let ref_second = &best_global_pos[..];
            collect_guided_kick_moves::<CLONE_FIFO>(&ds, &buf.best_pred, mk_node, &tm.current_pos, &tm.node_machine, ref_first, clone_classes, &mut guided_used_machine, &mut guided_kicks);
            let ref_pos = if guided_kicks.is_empty() {
                collect_guided_kick_moves::<CLONE_FIFO>(&ds, &buf.best_pred, mk_node, &tm.current_pos, &tm.node_machine, ref_second, clone_classes, &mut guided_used_machine, &mut guided_kicks);
                ref_second
            } else {
                ref_first
            };
            if !guided_kicks.is_empty() {
                guided_kicks.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)).then_with(|| a.2.cmp(&b.2)));
                let mut applied = 0usize;
                for &(_, m, pos) in &guided_kicks {
                    if applied >= 3 { break; }
                    if pos + 1 >= ds.machine_seq[m].len() { continue; }
                    let node_a = ds.machine_seq[m][pos];
                    let node_b = ds.machine_seq[m][pos + 1];
                    if ref_pos[node_a] <= ref_pos[node_b] { continue; }
                    ds.machine_seq[m].swap(pos, pos + 1);
                    tm.current_pos[node_a] = pos + 1;
                    tm.current_pos[node_b] = pos;
                    machine_last_pick[m] = iter;
                    applied += 1;
                }
            }
            kicks_left -= 1;
            no_improve += 1;
            let ev = reload_mirror(&ds, &mut buf, &mut tm, &mut hg, &hm, &sinks);
            let Some((mk, node, single)) = ev else {
                if !RESTORE { break; }
                ds.machine_seq.clone_from(&best_global_machine_seq);
                let Some((mk, node, single)) = reload_mirror(&ds, &mut buf, &mut tm, &mut hg, &hm, &sinks) else { break };
                cur_mk = mk; mk_node = node; mk_single = single;
                continue;
            };
            cur_mk = mk; mk_node = node; mk_single = single;
            continue;
        }
        if iter > 0 {
            if cur_mk < best_global_mk {
                if !PROBE && cur_mk < published_mk {
                    publish(&disj_to_solution(pre, &ds, &hg.head))?;
                }
                best_global_mk = cur_mk;
                best_global_machine_seq.clone_from(&ds.machine_seq);
                rebuild_machine_pos_map(&best_global_machine_seq, &mut best_global_pos);
                no_improve = 0;
            } else {
                no_improve += 1;
            }
        }

        crit_cnt.fill(0);
        let try_fused = collect_critical_once && mk_single && mk_node != NONE_USIZE && cur_mk != u32::MAX;
        let mut collected = false;
        if try_fused {
            let mut u = mk_node;
            while u != NONE_USIZE {
                let (jt, mt, jp, mp) = tight_preds(&buf.nd, &job_pred_node, u, &hg.head);
                if jt && mt {
                    // The exact path may choose different nodes. Partial positions are ignored.
                    crit_cnt.fill(0);
                    break;
                }
                store_critical_position(&mut crit_cnt, &mut crit_pos_flat, crit_ml, &tm, u);
                u = if jt { jp } else if mt { mp } else { NONE_USIZE };
            }
            collected = u == NONE_USIZE;
        }
        if !collected {
            let Some((node, exact)) = settle_path(&ds, &mut buf, &tm.indeg_full, &job_pred_node, mk_node, mk_single && !try_fused, &hg.head, cur_mk, rank_ties) else { break };
            mk_node = node;
            let mut u = mk_node;
            if exact {
                while u != NONE_USIZE {
                    store_critical_position(&mut crit_cnt, &mut crit_pos_flat, crit_ml, &tm, u);
                    u = n2u(unsafe { buf.nd.get_unchecked(u) }.best_pred);
                }
            } else {
                while u != NONE_USIZE {
                    store_critical_position(&mut crit_cnt, &mut crit_pos_flat, crit_ml, &tm, u);
                    u = bp_of(&buf.nd, &job_pred_node, u, &hg.head);
                }
            }
        }
        let diversify = ((no_improve.saturating_sub(diversify_threshold) as f64) / (max_no_improve.saturating_sub(diversify_threshold).max(1) as f64)).clamp(0.0, 1.0);
        let mut sel = MoveSel::new();
        for m in 0..ds.num_machines {
            let cnt = unsafe { *crit_cnt.get_unchecked(m) };
            if cnt < 2 { continue; }
            let end = (m + 1) * crit_ml;
            let positions = unsafe { crit_pos_flat.get_unchecked(end - cnt..end) };
            let seq = unsafe { ds.machine_seq.get_unchecked(m) };
            let age = iter.saturating_sub(unsafe { *machine_last_pick.get_unchecked(m) }).min(9) as u32;
            let pair_base = unsafe { *pair_offsets.get_unchecked(m) };
            for_each_block(positions, seq, &hg.head, &ds.node_pt, |run_start, run_end| {
                let block_len = run_end - run_start + 1;
                let num_swaps = 1 + (block_len >= 3) as usize;
                let block_bonus = block_len.saturating_sub(2).min(3) as u32;
                let div_bonus = if diversify > 0.0 {
                    ((diversify_unit as f64) * diversify * (0.35 * (age as f64) + 0.75 * (block_bonus as f64)) / 3.0) as u32
                } else { 0 };
                for k in 0..num_swaps {
                    let pos = if k == 0 { run_start } else { run_end - 1 };
                    let node_u = unsafe { *seq.get_unchecked(pos) };
                    let node_v = unsafe { *seq.get_unchecked(pos + 1) };
                    if CLONE_FIFO && clone_classes[node_u] == clone_classes[node_v] { continue; }
                    let est_mk = estimate_swap_nd(node_u, node_v, &buf.nd, &job_pred_node, &hg.head, &hg.qend);
                    let lu = unsafe { *node_local.get_unchecked(node_u) };
                    let lv = unsafe { *node_local.get_unchecked(node_v) };
                    let a = lu.min(lv);
                    let b = lu.max(lv);
                    let tabu_idx = pair_base + b * (b - 1) / 2 + a;
                    let is_tabu = unsafe { *tabu_expiry.get_unchecked(tabu_idx) } > iter;
                    let aspiration = est_mk < best_global_mk;
                    let adj_mk = est_mk.saturating_sub(div_bonus);
                    sel.offer(m, pos, est_mk, adj_mk, !is_tabu | aspiration, &mut tseed);
                }
            });
        }
        let Some((m, pos, _)) = sel.best.or(sel.relaxed) else { break };
        let (node_a, node_b) = unsafe {
            let seq = ds.machine_seq.get_unchecked_mut(m);
            let node_a = *seq.get_unchecked(pos);
            let node_b = *seq.get_unchecked(pos + 1);
            *seq.get_unchecked_mut(pos) = node_b;
            *seq.get_unchecked_mut(pos + 1) = node_a;
            *tm.current_pos.get_unchecked_mut(node_a) = pos + 1;
            *tm.current_pos.get_unchecked_mut(node_b) = pos;
            *machine_last_pick.get_unchecked_mut(m) = iter;
            let prev = if pos > 0 { *seq.get_unchecked(pos - 1) } else { NONE_USIZE };
            let next = if pos + 2 < seq.len() { *seq.get_unchecked(pos + 2) } else { NONE_USIZE };
            *tm.machine_pred_node.get_unchecked_mut(node_b) = prev;
            *tm.machine_pred_node.get_unchecked_mut(node_a) = node_b;
            buf.nd.get_unchecked_mut(node_b).machine_pred = u2n(prev);
            buf.nd.get_unchecked_mut(node_a).machine_pred = node_b as u32;
            if next != NONE_USIZE {
                *tm.machine_pred_node.get_unchecked_mut(next) = node_a;
                buf.nd.get_unchecked_mut(next).machine_pred = node_a as u32;
            }
            if prev != NONE_USIZE {
                *buf.machine_succ.get_unchecked_mut(prev) = node_b;
                buf.nd.get_unchecked_mut(prev).machine_succ = node_b as u32;
            }
            *buf.machine_succ.get_unchecked_mut(node_b) = node_a;
            buf.nd.get_unchecked_mut(node_b).machine_succ = node_a as u32;
            *buf.machine_succ.get_unchecked_mut(node_a) = next;
            buf.nd.get_unchecked_mut(node_a).machine_succ = u2n(next);
            let first = (pos == 0) as u16;
            let a = tm.indeg_full.get_unchecked_mut(node_a);
            *a = a.saturating_add(first);
            let b = tm.indeg_full.get_unchecked_mut(node_b);
            *b = b.saturating_sub(first);
            (node_a, node_b)
        };
        pseed ^= pseed.wrapping_shl(13); pseed ^= pseed.wrapping_shr(7); pseed ^= pseed.wrapping_shl(17);
        let offset = (pseed % ((2 * tenure_delta + 1) as u64)) as usize;
        let progress = (iter as f64) / (max_iterations as f64);
        let late_bonus = if progress > 0.6 { ((progress - 0.6) * 10.0) as usize } else { 0 };
        let this_tenure = (tenure + offset + late_bonus).saturating_sub(tenure_delta);
        unsafe {
            let la = *node_local.get_unchecked(node_a);
            let lb = *node_local.get_unchecked(node_b);
            let (a, b) = (la.min(lb), la.max(lb));
            let idx = *pair_offsets.get_unchecked(m) + b * (b - 1) / 2 + a;
            *tabu_expiry.get_unchecked_mut(idx) = iter + this_tenure;
        }
        hg.swap_adjacent(node_a as u32, node_b as u32);
        if let Some(ends) = tm.machine_end_sinks.as_mut() {
            if pos + 2 == ds.machine_seq[m].len() {
                ends.set_tail(m, Some(node_a), &ds.job_succ);
            }
        }
        let ev = hg_eval_nd(&mut hg, &ds.node_pt, &sinks, tm.prune_updates, tm.machine_end_sinks.as_ref());
        let (mk, node, single) = match ev {
            Some(value) => value,
            None => {
                if PROBE { return Ok(None); }
                ds.machine_seq.clone_from(&best_global_machine_seq);
                let Some(value) = reload_mirror(&ds, &mut buf, &mut tm, &mut hg, &hm, &sinks) else { break };
                value
            }
        };
        cur_mk = mk; mk_node = node; mk_single = single;
        if PROBE {
            probe.as_deref_mut().expect("probe progress").steps += 1;
        }
    }
    if PROBE && probe.as_deref().expect("probe progress").steps != probe_start::MOVES_PER_START {
        return Ok(None);
    }
    if cur_mk < best_global_mk { best_global_mk = cur_mk; best_global_machine_seq.clone_from(&ds.machine_seq); }
    let improvement_floor = if CLONE_FIFO { initial_mk.max(published_mk) } else { initial_mk };
    if !PROBE && best_global_mk >= improvement_floor { return Ok(None); }
    ds.machine_seq = best_global_machine_seq;
    let Some((mk_final, _)) = eval_disj(&ds, &mut buf) else { return Ok(None) };
    Ok(Some((disj_to_solution(pre, &ds, &buf.start), mk_final)))
}

#[inline]
fn invert_job_bias_guidance(jb: &[f64]) -> Vec<f64> {
    if jb.is_empty() { return Vec::new(); }
    let mean = jb.iter().copied().sum::<f64>() / (jb.len() as f64);
    jb.iter().map(|&v| (mean - v) * 0.75).collect()
}

#[inline]
fn invert_machine_penalty_guidance(mp: &[f64]) -> Vec<f64> {
    if mp.is_empty() { return Vec::new(); }
    let mean = mp.iter().copied().sum::<f64>() / (mp.len() as f64);
    mp.iter().map(|&v| (0.55 * mean + 0.45 * (1.0 - v.clamp(0.0, 1.0))).clamp(0.0, 1.0)).collect()
}




use super::{SBP_NODE_BUDGET, NUM_RESTARTS};

struct SbpBuf {
    msucc: Vec<usize>,
    mpred: Vec<usize>,
    jpred: Vec<usize>,
    deg: Vec<u16>,
    stack: Vec<usize>,
    head: Vec<u32>,
    tail: Vec<u32>,
    nodes: Vec<usize>,
    r: Vec<u32>,
    p: Vec<u32>,
    q: Vec<u32>,
}

impl SbpBuf {
    fn new(n: usize) -> Self {
        Self {
            msucc: vec![NONE_USIZE; n], mpred: vec![NONE_USIZE; n], jpred: vec![NONE_USIZE; n],
            deg: vec![0u16; n + 1], stack: vec![0usize; n + 1],
            head: vec![0u32; n + 1], tail: vec![0u32; n + 1],
            nodes: Vec::new(), r: Vec::new(), p: Vec::new(), q: Vec::new(),
        }
    }

    fn load_machine(&mut self, ds: &DisjSchedule, members: &[usize]) {
        self.nodes.clear();
        self.nodes.extend_from_slice(members);
        self.r.clear();
        self.p.clear();
        self.q.clear();
        for &nd in &self.nodes {
            self.r.push(self.head[nd]);
            self.p.push(ds.node_pt[nd]);
            self.q.push(self.tail[nd]);
        }
    }
}

struct CarlierBuf {
    done: Vec<bool>,
    order: Vec<usize>,
    best_order: Vec<usize>,
    starts: Vec<u32>,
}

impl CarlierBuf {
    fn new() -> Self {
        Self { done: Vec::new(), order: Vec::new(), best_order: Vec::new(), starts: Vec::new() }
    }
}

#[inline(always)]
fn sbp_relax(values: &mut [u32], deg: &mut [u16], stack: &mut [usize], sl: &mut usize, next: usize, value: u32, n: usize) {
    let s = next.min(n);
    unsafe {
        let v = values.get_unchecked_mut(s);
        *v = (*v).max(value);
        let d = deg.get_unchecked_mut(s);
        *d = d.saturating_sub(1);
        *stack.get_unchecked_mut(*sl) = s;
        *sl += (*d == 0) as usize;
        *deg.get_unchecked_mut(n) = u16::MAX;
    }
}

fn sbp_heads_tails_excl(ds: &DisjSchedule, m_excl: usize, b: &mut SbpBuf) -> bool {
    let n = ds.n;
    for u in 0..n { b.msucc[u] = NONE_USIZE; b.mpred[u] = NONE_USIZE; b.jpred[u] = NONE_USIZE; }
    for (m, seq) in ds.machine_seq.iter().enumerate() {
        if m == m_excl || seq.len() < 2 { continue; }
        for w in seq.windows(2) { b.msucc[w[0]] = w[1]; b.mpred[w[1]] = w[0]; }
    }
    for u in 0..n {
        let js = ds.job_succ[u];
        if js != NONE_USIZE { b.jpred[js] = u; }
    }
    let mut sl = 0usize;
    b.deg[n] = u16::MAX;
    for u in 0..n {
        let d = ds.indeg_job[u].saturating_add((b.mpred[u] != NONE_USIZE) as u16);
        b.deg[u] = d;
        b.head[u] = 0;
        unsafe { *b.stack.get_unchecked_mut(sl) = u; }
        sl += (d == 0) as usize;
    }
    let mut processed = 0usize;
    while sl > 0 {
        sl -= 1;
        let u = unsafe { *b.stack.get_unchecked(sl) };
        processed += 1;
        let end_u = b.head[u].saturating_add(ds.node_pt[u]);
        for s in [ds.job_succ[u], b.msucc[u]] {
            sbp_relax(&mut b.head, &mut b.deg, &mut b.stack, &mut sl, s, end_u, n);
        }
    }
    if processed != n { return false; }
    sl = 0;
    b.deg[n] = u16::MAX;
    for u in 0..n {
        let d = (ds.job_succ[u] != NONE_USIZE) as u16 + (b.msucc[u] != NONE_USIZE) as u16;
        b.deg[u] = d;
        b.tail[u] = 0;
        unsafe { *b.stack.get_unchecked_mut(sl) = u; }
        sl += (d == 0) as usize;
    }
    processed = 0;
    while sl > 0 {
        sl -= 1;
        let u = unsafe { *b.stack.get_unchecked(sl) };
        processed += 1;
        let need = b.tail[u].saturating_add(ds.node_pt[u]);
        for p in [b.jpred[u], b.mpred[u]] {
            sbp_relax(&mut b.tail, &mut b.deg, &mut b.stack, &mut sl, p, need, n);
        }
    }
    processed == n
}

#[inline(always)]
fn sbp_eval_order(order: impl Iterator<Item = usize>, r: &[u32], p: &[u32], q: &[u32]) -> u32 {
    let mut t = 0u32;
    let mut value = 0u32;
    for i in order {
        let (ri, pi, qi) = unsafe { (*r.get_unchecked(i), *p.get_unchecked(i), *q.get_unchecked(i)) };
        let s = t.max(ri);
        let e = s.saturating_add(pi);
        let c = e.saturating_add(qi);
        value = value.max(c);
        t = e;
    }
    value
}

#[inline(always)]
fn schrage_pick(r: &[u32], q: &[u32], done: &[bool], t: u32) -> usize {
    let mut pick = usize::MAX;
    let mut best_q = 0u32;
    for i in 0..r.len() {
        let (ri, qi, used) = unsafe { (*r.get_unchecked(i), *q.get_unchecked(i), *done.get_unchecked(i)) };
        let take = (!used) & (ri <= t) & ((pick == usize::MAX) | (qi > best_q));
        let mask = 0usize.wrapping_sub(take as usize);
        pick = (pick & !mask) | (i & mask);
        let mask = 0u32.wrapping_sub(take as u32);
        best_q = (best_q & !mask) | (qi & mask);
    }
    pick
}

fn sbp_schrage(r: &[u32], p: &[u32], q: &[u32], done: &mut Vec<bool>, order: &mut Vec<usize>) -> u32 {
    let k = r.len();
    debug_assert_eq!(q.len(), k);
    debug_assert_eq!(p.len(), k);
    done.clear();
    done.resize(k, false);
    order.clear();
    let mut t = u32::MAX;
    for &ri in r { t = t.min(ri); }
    let mut value = 0u32;
    for _ in 0..k {
        let mut pick = schrage_pick(r, q, done, t);
        if pick == usize::MAX {
            let mut nt = u32::MAX;
            for (&ri, &used) in r.iter().zip(done.iter()) {
                let mask = 0u32.wrapping_sub(used as u32);
                nt = nt.min(ri | mask);
            }
            if nt == u32::MAX { break; }
            t = nt;
            pick = schrage_pick(r, q, done, t);
            if pick == usize::MAX { break; }
        }
        done[pick] = true;
        order.push(pick);
        let e = t.saturating_add(p[pick]);
        let c = e.saturating_add(q[pick]);
        if c > value { value = c; }
        t = e;
    }
    value
}

fn sbp_carlier_with_budget(r0: &[u32], p: &[u32], q0: &[u32], cb: &mut CarlierBuf, node_budget: usize) -> Option<u32> {
    let k = r0.len();
    if k < 2 { return None; }
    cb.best_order.clear();
    let mut ub = u32::MAX;
    let mut nodes = 0usize;
    let starts = &mut cb.starts;
    starts.clear();
    let mut stack: Vec<(Vec<u32>, Vec<u32>)> = Vec::with_capacity(16);
    stack.push((r0.to_vec(), q0.to_vec()));

    while let Some((r, q)) = stack.pop() {
        if nodes >= node_budget { break; }
        nodes += 1;
        let f = sbp_schrage(&r, p, &q, &mut cb.done, &mut cb.order);
        let true_val = sbp_eval_order(cb.order.iter().copied(), r0, p, q0);
        if true_val < ub {
            ub = true_val;
            cb.best_order.clear();
            cb.best_order.extend_from_slice(&cb.order);
        }
        if cb.order.len() != k { continue; }

        starts.clear();
        let mut t = 0u32;
        let mut pos_star = usize::MAX;
        for (pos, &i) in cb.order.iter().enumerate() {
            let (ri, pi, qi) = unsafe { (*r.get_unchecked(i), *p.get_unchecked(i), *q.get_unchecked(i)) };
            let s = t.max(ri);
            starts.push(s);
            t = s.saturating_add(pi);
            let mask = 0usize.wrapping_sub((t.saturating_add(qi) == f) as usize);
            pos_star = (pos_star & !mask) | (pos & mask);
        }
        if pos_star == usize::MAX { continue; }

        let mut a = pos_star;
        while a > 0 {
            let prev = cb.order[a - 1];
            if starts[a] != starts[a - 1].saturating_add(p[prev]) { break; }
            a -= 1;
        }
        let q_star = q[cb.order[pos_star]];
        let mut pos_c = usize::MAX;
        let mut pos = pos_star;
        while pos > a {
            pos -= 1;
            if q[cb.order[pos]] < q_star { pos_c = pos; break; }
        }
        if pos_c == usize::MAX { continue; }

        let c = cb.order[pos_c];
        let mut r_min = u32::MAX;
        let mut q_min = u32::MAX;
        let mut p_sum = 0u32;
        for &i in &cb.order[(pos_c + 1)..=pos_star] {
            let (ri, pi, qi) = unsafe { (*r.get_unchecked(i), *p.get_unchecked(i), *q.get_unchecked(i)) };
            r_min = r_min.min(ri);
            q_min = q_min.min(qi);
            p_sum = p_sum.saturating_add(pi);
        }
        if r_min == u32::MAX || q_min == u32::MAX { continue; }

        let h_j = r_min.saturating_add(p_sum).saturating_add(q_min);
        let r_min2 = if r[c] < r_min { r[c] } else { r_min };
        let q_min2 = if q[c] < q_min { q[c] } else { q_min };
        let h_jc = r_min2.saturating_add(p_sum).saturating_add(p[c]).saturating_add(q_min2);
        let lb = if h_j > h_jc { h_j } else { h_jc };
        if lb >= ub { continue; }
        if stack.len() + 2 > 2 * node_budget { continue; }

        let forced_q = q_min.saturating_add(p_sum);
        if forced_q > q[c] {
            let mut q2 = q.clone();
            q2[c] = forced_q;
            stack.push((r.clone(), q2));
        }
        let forced_r = r_min.saturating_add(p_sum);
        if forced_r > r[c] {
            let mut r2 = r.clone();
            r2[c] = forced_r;
            stack.push((r2, q.clone()));
        }
    }
    if cb.best_order.len() == k { Some(ub) } else { None }
}

fn sbp_reoptimize_mode<const OLD: bool>(pre: &Pre, challenge: &Challenge, sol: &Solution, rounds: usize, node_budget: usize) -> Option<(Solution, u32)> {
    if rounds == 0 { return None; }
    let mut ds = build_disj_from_solution(pre, challenge, sol).ok()?;
    let mut buf = EvalBuf::new(ds.n);
    let (start_mk, mk_node) = eval_disj(&ds, &mut buf)?;
    let mut cur_mk = start_mk;
    let mut b = SbpBuf::new(ds.n);
    let mut cb = CarlierBuf::new();
    let mut saved_seq: Vec<usize> = Vec::new();
    let num_machines = challenge.num_machines.min(ds.machine_seq.len());
    let mut m_order: Vec<usize> = (0..num_machines).filter(|&m| ds.machine_seq[m].len() >= 3).collect();
    let mut load: Vec<u64> = vec![0u64; num_machines];
    for m in 0..num_machines {
        for &nd in &ds.machine_seq[m] { load[m] = load[m].saturating_add(ds.node_pt[nd] as u64); }
    }
    if OLD {
        m_order.sort_by(|&x, &y| load[y].cmp(&load[x]).then(x.cmp(&y)));
    } else {
        let mut critical_load = vec![0u64; num_machines];
        let mut node = if ds.n == 0 { NONE_USIZE } else { mk_node };
        while node != NONE_USIZE {
            let m = ds.node_machine[node];
            if m < num_machines {
                critical_load[m] = critical_load[m].saturating_add(ds.node_pt[node] as u64);
            }
            node = buf.best_pred[node];
        }
        m_order.sort_by(|&x, &y| critical_load[y].cmp(&critical_load[x])
            .then_with(|| load[y].cmp(&load[x])).then(x.cmp(&y)));
    }
    if !OLD {
        m_order.truncate(if ds.n <= 3000 { 8 } else if ds.n <= 8000 { 6 } else { 4 });
    }
    if m_order.is_empty() { return None; }

    for _ in 0..rounds {
        let mut improved = false;
        for &m in &m_order {
            let k = ds.machine_seq[m].len();
            if k < 3 { continue; }
            if !sbp_heads_tails_excl(&ds, m, &mut b) { continue; }
            b.load_machine(&ds, &ds.machine_seq[m]);
            let cur_val = sbp_eval_order(0..k, &b.r, &b.p, &b.q);
            let Some(val) = sbp_carlier_with_budget(&b.r, &b.p, &b.q, &mut cb, if OLD { 600 } else { node_budget }) else { continue };
            if val >= cur_val { continue; }
            saved_seq.clear();
            saved_seq.extend_from_slice(&ds.machine_seq[m]);
            for pos in 0..k { ds.machine_seq[m][pos] = b.nodes[cb.best_order[pos]]; }
            match eval_disj(&ds, &mut buf) {
                Some((new_mk, _)) if new_mk < cur_mk => { cur_mk = new_mk; improved = true; }
                _ => {
                    ds.machine_seq[m].clear();
                    ds.machine_seq[m].extend_from_slice(&saved_seq);
                }
            }
        }
        if !improved { break; }
    }
    if cur_mk >= start_mk { return None; }
    let (final_mk, _) = eval_disj(&ds, &mut buf)?;
    if final_mk >= start_mk { return None; }
    Some((disj_to_solution(pre, &ds, &buf.start), final_mk))
}

fn sbp_construct_seed(
    pre: &Pre, challenge: &Challenge, template: &Solution, reopt_cycles: usize,
    node_budget: usize, two_machine_seed: bool,
) -> Option<(Solution, u32)> {
    let ds = build_disj_from_solution(pre, challenge, template).ok()?;
    if two_machine_seed {
        if let Some(pair) = super::two_machine_seed::propose(&ds) {
            if let Some((solution, mk)) = sbp_construct_from_graph(
                pre, challenge, ds.clone(), reopt_cycles, node_budget, Some(pair),
            ) {
                if super::super::checked_makespan(challenge, &solution).ok() == Some(mk) {
                    return Some((solution, mk));
                }
            }
        }
    }
    sbp_construct_from_graph(pre, challenge, ds, reopt_cycles, node_budget, None)
}

fn sbp_construct_from_graph(
    pre: &Pre, challenge: &Challenge, mut ds: DisjSchedule, reopt_cycles: usize,
    node_budget: usize, pair: Option<super::two_machine_seed::Seed>,
) -> Option<(Solution, u32)> {
    let n = ds.n;
    let num_machines = challenge.num_machines.min(ds.machine_seq.len());
    if num_machines == 0 { return None; }

    let mut members: Vec<Vec<usize>> = vec![Vec::new(); num_machines];
    let mut member_pos = vec![NONE_USIZE; n];
    for u in 0..n {
        let m = ds.node_machine[u];
        if m < num_machines { member_pos[u] = members[m].len(); members[m].push(u); }
    }
    for m in 0..num_machines {
        ds.machine_seq[m].clear();
        if members[m].len() < 2 { ds.machine_seq[m].extend_from_slice(&members[m]); }
    }

    let mut b = SbpBuf::new(n);
    let mut cb = CarlierBuf::new();
    let mut buf = EvalBuf::new(n);
    let mut sequenced: Vec<bool> = (0..num_machines).map(|m| members[m].len() < 2).collect();
    let mut fixed_order: Vec<usize> = Vec::with_capacity(num_machines);
    let mut pending = sequenced.iter().filter(|&&s| !s).count();
    let mut best_seq: Vec<usize> = Vec::new();
    let mut cur_seq: Vec<usize> = Vec::new();
    let mut saved_seq: Vec<usize> = Vec::new();

    if let Some(super::two_machine_seed::Seed { machines, orders, makespan }) = pair {
        for (machine, order) in machines.into_iter().zip(orders) {
            ds.machine_seq[machine] = order;
        }
        // Audit the compressed objective and cycle status in the full
        // partial-order graph before any other machine gets fixed.
        if !sbp_heads_tails_excl(&ds, usize::MAX, &mut b)
            || (0..n).map(|op| b.head[op] + ds.node_pt[op]).max() != Some(makespan)
        {
            return None;
        }
        for machine in machines {
            sequenced[machine] = true;
            fixed_order.push(machine);
        }
        pending -= machines.len();
    }

    while pending > 0 {
        let mut best_m = NONE_USIZE;
        let mut best_val = 0u32;
        for m in 0..num_machines {
            if sequenced[m] { continue; }
            if !sbp_heads_tails_excl(&ds, m, &mut b) { continue; }
            b.load_machine(&ds, &members[m]);
            let Some(val) = sbp_carlier_with_budget(&b.r, &b.p, &b.q, &mut cb, node_budget) else { continue };
            if cb.best_order.len() != b.nodes.len() { continue; }
            if best_m == NONE_USIZE || val > best_val {
                best_val = val;
                best_m = m;
                best_seq.clear();
                for &pos in cb.best_order.iter() { best_seq.push(b.nodes[pos]); }
            }
        }
        if best_m == NONE_USIZE { return None; }

        ds.machine_seq[best_m].clear();
        ds.machine_seq[best_m].extend_from_slice(&best_seq);
        if !sbp_heads_tails_excl(&ds, usize::MAX, &mut b) {
            ds.machine_seq[best_m].clear();
            if !sbp_heads_tails_excl(&ds, best_m, &mut b) { return None; }
            let mut order: Vec<usize> = members[best_m].clone();
            order.sort_by(|&x, &y| b.head[x].cmp(&b.head[y]).then(x.cmp(&y)));
            ds.machine_seq[best_m].clear();
            ds.machine_seq[best_m].extend_from_slice(&order);
            if !sbp_heads_tails_excl(&ds, usize::MAX, &mut b) { return None; }
        }
        sequenced[best_m] = true;
        fixed_order.push(best_m);
        pending -= 1;

        let cap = if reopt_cycles == 0 { num_machines } else { reopt_cycles.min(num_machines) };
        for _ in 0..cap {
            let mut changed = false;
            for i in 0..fixed_order.len() {
                let m2 = fixed_order[i];
                if ds.machine_seq[m2].len() < 3 { continue; }
                if !sbp_heads_tails_excl(&ds, m2, &mut b) { continue; }
                b.load_machine(&ds, &members[m2]);
                cur_seq.clear();
                for &nd in &ds.machine_seq[m2] {
                    let pos = member_pos[nd];
                    if b.nodes.get(pos).copied() != Some(nd) { return None; }
                    cur_seq.push(pos);
                }
                let cur_val = sbp_eval_order(cur_seq.iter().copied(), &b.r, &b.p, &b.q);
                let Some(val) = sbp_carlier_with_budget(&b.r, &b.p, &b.q, &mut cb, node_budget) else { continue };
                if val >= cur_val { continue; }
                if cb.best_order.len() != b.nodes.len() { continue; }
                saved_seq.clear();
                saved_seq.extend_from_slice(&ds.machine_seq[m2]);
                ds.machine_seq[m2].clear();
                for &pos in cb.best_order.iter() { ds.machine_seq[m2].push(b.nodes[pos]); }
                if !sbp_heads_tails_excl(&ds, usize::MAX, &mut b) {
                    ds.machine_seq[m2].clear();
                    ds.machine_seq[m2].extend_from_slice(&saved_seq);
                } else {
                    changed = true;
                }
            }
            if !changed { break; }
        }
    }

    let (mk, _) = eval_disj(&ds, &mut buf)?;
    Some((disj_to_solution(pre, &ds, &buf.start), mk))
}

const CONSTRUCT_POOL_CAP: usize = 15;
const K_HI: usize = 6;

fn record(best_mk: &mut u32, best: &mut Solution, sol: &Solution, mk: u32, save: &dyn Fn(&Solution) -> Result<()>) -> Result<bool> {
    if mk < *best_mk {
        *best_mk = mk;
        *best = sol.clone();
        save(sol)?;
        return Ok(true);
    }
    Ok(false)
}

fn competitive_seed_band(pre: &Pre, makespan: u32) -> u32 {
    ((makespan as f64) * (0.008 + 0.008 * pre.jobshopness)).max(pre.avg_op_min * 2.0) as u32
}

fn pick_competitive_alternative_seed(
    pre: &Pre,
    num_machines: usize,
    top: &[(Solution, u32)],
) -> Option<usize> {
    if top.len() < 2 { return None; }
    let best_mk = top[0].1;
    let quality_band = competitive_seed_band(pre, best_mk);
    let keys: Vec<Vec<u32>> = top.iter().map(|(sol, _)| ts_seed_key(pre, num_machines, sol)).collect();
    let min_distance = ((keys[0].len() / 50).max(4)) as u32;
    let mut chosen: Option<usize> = None;
    let mut chosen_distance = 0u32;
    for i in 1..top.len() {
        if top[i].1 > best_mk.saturating_add(quality_band) { continue; }
        let distance = ts_seed_key_distance(&keys[0], &keys[i]);
        if distance < min_distance { continue; }
        let better = match chosen {
            None => true,
            Some(previous) => {
                distance > chosen_distance
                    || (distance == chosen_distance && top[i].1 < top[previous].1)
            }
        };
        if better {
            chosen = Some(i);
            chosen_distance = distance;
        }
    }
    chosen
}

fn pick_diverse_ts_seeds(
    pre: &Pre,
    num_machines: usize,
    top: &[(Solution, u32)],
    n_best: usize,
    n_diverse: usize,
) -> Vec<usize> {
    let pool_len = top.len();
    if pool_len == 0 { return Vec::new(); }
    let n_best = n_best.min(pool_len);
    let mut picked: Vec<usize> = (0..n_best).collect();
    let want = (n_best + n_diverse).min(pool_len);
    if picked.len() >= want { return picked; }
    let keys: Vec<Vec<u32>> = top.iter().map(|(s, _)| ts_seed_key(pre, num_machines, s)).collect();
    let mut taken = vec![false; pool_len];
    for &i in &picked { taken[i] = true; }
    let mut min_d = vec![u32::MAX; pool_len];
    for i in 0..pool_len {
        if taken[i] { continue; }
        for &p in &picked {
            let d = ts_seed_key_distance(&keys[p], &keys[i]);
            if d < min_d[i] { min_d[i] = d; }
        }
    }
    while picked.len() < want {
        let mut best: Option<usize> = None;
        let mut best_d = 0u32;
        for i in 0..pool_len {
            if taken[i] { continue; }
            if best.is_none() || min_d[i] > best_d {
                best = Some(i);
                best_d = min_d[i];
            }
        }
        let Some(b) = best else { break };
        picked.push(b);
        taken[b] = true;
        for i in 0..pool_len {
            if taken[i] { continue; }
            let d = ts_seed_key_distance(&keys[b], &keys[i]);
            if d < min_d[i] { min_d[i] = d; }
        }
    }
    picked
}

fn apply_sbp_incumbent(
    pre: &Pre,
    challenge: &Challenge,
    best_solution: &mut Solution,
    best_makespan: &mut u32,
    save_solution: &dyn Fn(&Solution) -> Result<()>,
    node_budget: usize, last_input: &mut Option<u32>,
) -> Result<bool> {
    if *last_input == Some(*best_makespan) { return Ok(false); }
    debug_assert!(last_input.map_or(true, |mk| *best_makespan < mk));
    *last_input = Some(*best_makespan);
    let Some((sol, mk)) = sbp_reoptimize_mode::<false>(pre, challenge, best_solution, super::SBP_INC_ROUNDS, node_budget) else {
        return Ok(false);
    };
    if !record(best_makespan, best_solution, &sol, mk, save_solution)? { return Ok(false); }
    Ok(true)
}

fn run_old_final(
    bound: &super::BoundState, pre: &Pre, challenge: &Challenge,
    best_solution: &mut Solution, best_makespan: &mut u32,
    tenure: usize,
    save: &dyn Fn(&Solution) -> Result<()>,
    js_x: usize,
) -> Result<()> {
    let iters = 550_000 * js_x / 100;
    if let Some((sol, mk)) = tabu_search_phase_impl::<false, false, false, false, false>(bound, pre, challenge, best_solution, iters, tenure, 0, save, *best_makespan, 0, 0, None, 0, &[])? {
        record(best_makespan, best_solution, &sol, mk, save)?;
    }
    bound.check_triage()?;
    if let Some((sol, mk)) = sbp_reoptimize_mode::<true>(pre, challenge, best_solution, 2, 600) {
        record(best_makespan, best_solution, &sol, mk, save)?;
    }
    Ok(())
}



fn refine_terminal_incumbent(
    bound: &super::BoundState,
    pre: &Pre,
    challenge: &Challenge,
    save_solution: &dyn Fn(&Solution) -> Result<()>,
    mut incumbent: Solution,
    initial_makespan: u32,
    tenure: usize,
    target: i32,
) -> Result<()> {
    let Some(triage) = bound.triage else { return Ok(()) };
    if !triage.uncertain() || u64::from(initial_makespan) <= bound.lb
        || initial_makespan != triage.best_mk.get()
        || !triage.quality(initial_makespan).is_some_and(|quality| {
            (target - 4_000..target).contains(&quality)
        })
    {
        return Ok(());
    }
    let left = super::super::fuel_left();
    let floor = left.saturating_sub(10_000_000_000).max(super::super::FUEL_STOP);
    if left <= floor {
        return Ok(());
    }
    let best = std::cell::Cell::new(initial_makespan);
    let qualifies = |mk| triage.quality(mk).is_some_and(|quality| quality >= target);
    let publish = |solution: &Solution| -> Result<bool> {
        let Ok(checked) = super::super::checked_makespan(challenge, solution) else { return Ok(false) };
        if checked >= best.get() {
            return Ok(false);
        }
        save_solution(solution)?;
        best.set(checked);
        Ok(true)
    };
    let graph = build_disj_from_solution(pre, challenge, &incumbent)?;
    if graph.node_pt.contains(&0) {
        return Ok(());
    }
    if let Some(justified) = super::terminal_rescue::justify(
        pre, &graph, &incumbent, best.get(), floor, &qualifies,
    ) {
        if publish(&justified)? {
            incumbent = justified;
        }
    }
    if qualifies(best.get()) || u64::from(best.get()) <= bound.lb || super::super::fuel_left() <= floor {
        return Ok(());
    }
    let insertion_floor = super::super::fuel_left().saturating_sub(3_000_000_000).max(floor);
    let graph = build_disj_from_solution(pre, challenge, &incumbent)?;
    if let Some(inserted) = super::terminal_rescue::insert(
        pre, graph, best.get(), insertion_floor, &qualifies,
    ) {
        if publish(&inserted)? {
            incumbent = inserted;
        }
    }
    if qualifies(best.get()) || u64::from(best.get()) <= bound.lb || super::super::fuel_left() <= floor {
        return Ok(());
    }
    let publish_tabu = |solution: &Solution| publish(solution).map(|_| ());
    if let Some((solution, _)) = tabu_search_phase_impl::<true, false, true, false, false>(
        bound, pre, challenge, &incumbent, 20_000, tenure, 0, &publish_tabu,
        best.get(), 0, 0, Some(i128::from(target)), floor, &[],
    )? {
        publish(&solution)?;
    }
    Ok(())
}

fn reflect_schedule(pre: &Pre, solution: &Solution, makespan: u32) -> Option<Solution> {
    let mut reflected = solution.clone();
    for (job, schedule) in reflected.job_schedule.iter_mut().enumerate() {
        let operations = &pre.product_ops[pre.job_products[job]];
        if schedule.len() != operations.len() {
            return None;
        }
        for ((_, start), operation) in schedule.iter_mut().zip(operations) {
            *start = makespan.checked_sub(*start)?.checked_sub(operation.pt)?;
        }
        schedule.reverse();
    }
    Some(reflected)
}

fn refine_terminal_reverse(
    bound: &super::BoundState,
    pre: &Pre,
    challenge: &Challenge,
    incumbent: &Solution,
    makespan: u32,
    tenure: usize,
    target: i32,
) -> Result<Option<(Solution, u32)>> {
    const REVERSE_FUEL: u64 = 4_000_000_000;
    let Some(triage) = bound.triage else { return Ok(None) };
    if !triage.uncertain()
        || u64::from(makespan) <= bound.lb
        || makespan != triage.best_mk.get()
        || !triage.quality(makespan).is_some_and(|quality| {
            (target - 4_000..target + 4_000).contains(&quality)
        })
    {
        return Ok(None);
    }
    let left = super::super::fuel_left();
    let floor = left.saturating_sub(REVERSE_FUEL).max(super::super::FUEL_STOP);
    if left <= floor {
        return Ok(None);
    }
    let Some(seed) = reflect_schedule(pre, incumbent, makespan) else {
        return Ok(None);
    };
    let mut reversed = challenge.clone();
    for route in &mut reversed.product_processing_times {
        route.reverse();
    }
    let reversed_pre = super::preprocess::build_pre(&reversed)?;
    if super::super::fuel_left() <= floor {
        return Ok(None);
    }
    let Some((candidate, reverse_makespan)) = tabu_search_phase_impl::<true, false, true, false, false>(
        bound, &reversed_pre, &reversed, &seed, super::FINAL_ITERS, tenure, 0,
        &|_| Ok(()), makespan, 0, 0, None, floor, &[],
    )? else {
        return Ok(None);
    };
    let Some(solution) = reflect_schedule(&reversed_pre, &candidate, reverse_makespan) else {
        return Ok(None);
    };
    let Ok(checked) = super::super::checked_makespan(challenge, &solution) else {
        return Ok(None);
    };
    Ok((checked < makespan).then_some((solution, checked)))
}

fn refine_terminal_job_shift(
    bound: &super::BoundState,
    pre: &Pre,
    challenge: &Challenge,
    incumbent: &Solution,
    makespan: u32,
    tenure: usize,
    target: i32,
) -> Result<Option<(Solution, u32)>> {
    const SHIFT_FUEL: u64 = 6_000_000_000;
    let Some(triage) = bound.triage else { return Ok(None) };
    if !triage.uncertain()
        || u64::from(makespan) <= bound.lb
        || makespan != triage.best_mk.get()
        || !triage.quality(makespan).is_some_and(|quality| {
            (target - 4_000..target + 4_000).contains(&quality)
        })
    {
        return Ok(None);
    }
    let left = super::super::fuel_left();
    let floor = left.saturating_sub(SHIFT_FUEL).max(super::super::FUEL_STOP);
    if left <= floor {
        return Ok(None);
    }
    let graph = build_disj_from_solution(pre, challenge, incumbent)?;
    let Some((seed, seed_mk)) = super::terminal_job_shift::seed(pre, &graph, floor) else {
        return Ok(None);
    };
    let refined = if super::super::fuel_left() > floor {
        tabu_search_phase_impl::<true, false, true, false, false>(
            bound, pre, challenge, &seed, super::FINAL_ITERS, tenure, 0,
            &|_| Ok(()), makespan, 0, 1, None, floor, &[],
        )?
    } else {
        None
    };
    let (solution, candidate_mk) = refined.unwrap_or((seed, seed_mk));
    if candidate_mk >= makespan {
        return Ok(None);
    }
    let Ok(checked) = super::super::checked_makespan(challenge, &solution) else {
        return Ok(None);
    };
    Ok((checked < makespan).then_some((solution, checked)))
}

fn refine_terminal_joint_swap(
    bound: &super::BoundState,
    pre: &Pre,
    challenge: &Challenge,
    incumbent: &Solution,
    makespan: u32,
    tenure: usize,
    target: i32,
) -> Result<Option<(Solution, u32)>> {
    const SIDE_FUEL: u64 = 4_000_000_000;
    const PROPOSAL_FUEL: u64 = 500_000_000;
    let Some(triage) = bound.triage else { return Ok(None) };
    if !triage.uncertain()
        || u64::from(makespan) <= bound.lb
        || makespan != triage.best_mk.get()
        || !triage.quality(makespan).is_some_and(|quality| {
            (target - 4_000..target + 4_000).contains(&quality)
        })
    {
        return Ok(None);
    }
    let left = super::super::fuel_left();
    let floor = left.saturating_sub(SIDE_FUEL).max(super::super::FUEL_STOP);
    if left <= floor {
        return Ok(None);
    }
    let graph = build_disj_from_solution(pre, challenge, incumbent)?;
    let proposal_floor = super::super::fuel_left().saturating_sub(PROPOSAL_FUEL).max(floor);
    let Some((seed, seed_mk)) = super::terminal_joint_swap::seed(pre, graph, proposal_floor) else {
        return Ok(None);
    };
    let refined = if super::super::fuel_left() > floor {
        tabu_search_phase_impl::<true, false, true, false, false>(
            bound, pre, challenge, &seed, super::FINAL_ITERS, tenure, 0,
            &|_| Ok(()), makespan, 0, 2, None, floor, &[],
        )?
    } else {
        None
    };
    let (solution, candidate_mk) = refined.unwrap_or((seed, seed_mk));
    if candidate_mk >= makespan {
        return Ok(None);
    }
    let Ok(checked) = super::super::checked_makespan(challenge, &solution) else {
        return Ok(None);
    };
    Ok((checked < makespan).then_some((solution, checked)))
}

fn refine_terminal_relink(
    bound: &super::BoundState,
    pre: &Pre,
    challenge: &Challenge,
    incumbent: &Solution,
    makespan: u32,
    earlier: &Solution,
    earlier_makespan: u32,
    tenure: usize,
    target: i32,
) -> Result<Option<(Solution, u32)>> {
    const SEARCH_FUEL: u64 = 4_000_000_000;
    const RELINK_FUEL: u64 = 400_000_000;
    let Some(triage) = bound.triage else { return Ok(None) };
    if u64::from(makespan) <= bound.lb
        || makespan != triage.best_mk.get()
        || earlier_makespan > makespan.saturating_add(makespan.div_ceil(400))
        || !triage.quality(makespan).is_some_and(|quality| {
            (target - 4_000..target + 4_000).contains(&quality)
        })
    {
        return Ok(None);
    }
    let left = super::super::fuel_left();
    let floor = left.saturating_sub(SEARCH_FUEL).max(super::super::FUEL_STOP);
    if left <= floor {
        return Ok(None);
    }
    let graph = build_disj_from_solution(pre, challenge, incumbent)?;
    let relink_floor = left.saturating_sub(RELINK_FUEL).max(floor);
    let Some((seed, seed_mk)) = super::terminal_relink::seed::<false>(
        pre, &graph, incumbent, earlier, makespan, relink_floor,
    ) else {
        return Ok(None);
    };
    let refined = if super::super::fuel_left() > floor {
        tabu_search_phase_impl::<true, false, true, false, false>(
            bound, pre, challenge, &seed, super::FINAL_ITERS, tenure, 0,
            &|_| Ok(()), makespan, 0, 3, None, floor, &[],
        )?
    } else {
        None
    };
    let (solution, candidate_mk) = refined.unwrap_or((seed, seed_mk));
    if candidate_mk >= makespan {
        return Ok(None);
    }
    let Ok(checked) = super::super::checked_makespan(challenge, &solution) else {
        return Ok(None);
    };
    if checked >= makespan {
        return Ok(None);
    }
    if triage.terminal_relink_followup && triage.quality(checked).is_some_and(|quality| {
        (target - 2_000..target + 2_000).contains(&quality)
    }) {
        let left = super::super::fuel_left();
        let floor = left.saturating_sub(SEARCH_FUEL).max(super::super::FUEL_STOP);
        if left > floor {
            if let Some((candidate, _)) = tabu_search_phase_impl::<true, false, true, false, false>(
                bound, pre, challenge, &solution, super::FINAL_ITERS, tenure, 0,
                &|_| Ok(()), checked, 0, 4, None, floor, &[],
            )? {
                if let Ok(candidate_mk) = super::super::checked_makespan(challenge, &candidate) {
                    if candidate_mk < checked {
                        return Ok(Some((candidate, candidate_mk)));
                    }
                }
            }
        }
    }
    Ok(Some((solution, checked)))
}

fn refine_direct_relink(
    pre: &Pre,
    challenge: &Challenge,
    incumbent: &Solution,
    makespan: u32,
    earlier: &Solution,
) -> Result<Option<(Solution, u32)>> {
    const RELINK_FUEL: u64 = 400_000_000;
    let left = super::super::fuel_left();
    let floor = left.saturating_sub(RELINK_FUEL).max(super::super::FUEL_STOP);
    if left <= floor {
        return Ok(None);
    }
    let graph = build_disj_from_solution(pre, challenge, incumbent)?;
    let Some((solution, _)) = super::terminal_relink::seed::<true>(
        pre, &graph, incumbent, earlier, makespan, floor,
    ) else {
        return Ok(None);
    };
    let Ok(checked) = super::super::checked_makespan(challenge, &solution) else {
        return Ok(None);
    };
    Ok((checked < makespan).then_some((solution, checked)))
}

fn refine_terminal_blocks(
    bound: &super::BoundState,
    pre: &Pre,
    challenge: &Challenge,
    incumbent: &Solution,
    makespan: u32,
    target: i32,
) -> Result<Option<(Solution, u32)>> {
    const BLOCK_FUEL: u64 = 600_000_000;
    let Some(triage) = bound.triage else { return Ok(None) };
    if !triage.uncertain()
        || u64::from(makespan) <= bound.lb
        || makespan != triage.best_mk.get()
        || !triage.quality(makespan).is_some_and(|quality| {
            (target - 4_000..target + 4_000).contains(&quality)
        })
    {
        return Ok(None);
    }
    let left = super::super::fuel_left();
    let floor = left.saturating_sub(BLOCK_FUEL).max(super::super::FUEL_STOP);
    if left <= floor {
        return Ok(None);
    }
    let graph = build_disj_from_solution(pre, challenge, incumbent)?;
    let Some((solution, _)) = super::terminal_block_permutation::improve(
        pre, graph, makespan, floor,
    ) else {
        return Ok(None);
    };
    let Ok(checked) = super::super::checked_makespan(challenge, &solution) else {
        return Ok(None);
    };
    Ok((checked < makespan).then_some((solution, checked)))
}

fn refine_terminal_time_window(
    bound: &super::BoundState,
    pre: &Pre,
    challenge: &Challenge,
    incumbent: &Solution,
    makespan: u32,
    quality_band: std::ops::Range<i32>,
    window_used: &mut bool,
) -> Result<Option<(Solution, u32)>> {
    const WINDOW_FUEL: u64 = 2_000_000_000;
    let Some(triage) = bound.triage else { return Ok(None) };
    if *window_used
        || !triage.uncertain()
        || u64::from(makespan) <= bound.lb
        || makespan != triage.best_mk.get()
        || !triage.quality(makespan).is_some_and(|quality| quality_band.contains(&quality))
    {
        return Ok(None);
    }
    let left = super::super::fuel_left();
    let floor = left.saturating_sub(WINDOW_FUEL).max(super::super::FUEL_STOP);
    if left <= floor {
        return Ok(None);
    }
    *window_used = true;
    let graph = build_disj_from_solution(pre, challenge, incumbent)?;
    let Some((solution, _)) = super::terminal_time_window::improve(pre, graph, makespan, floor) else {
        return Ok(None);
    };
    let Ok(checked) = super::super::checked_makespan(challenge, &solution) else {
        return Ok(None);
    };
    Ok((checked < makespan).then_some((solution, checked)))
}

fn clone_fifo_seed(pre: &Pre, incumbent: &Solution) -> Option<(Option<Solution>, Vec<usize>)> {
    if incumbent.job_schedule.len() != pre.job_products.len() { return None; }
    let mut groups = std::collections::BTreeMap::<Vec<(usize, u32)>, Vec<usize>>::new();
    let mut job_offsets = Vec::with_capacity(pre.job_products.len() + 1);
    let mut node_count = 0;
    for (job, schedule) in incumbent.job_schedule.iter().enumerate() {
        let operations = &pre.product_ops[pre.job_products[job]];
        if schedule.len() != operations.len() { return None; }
        job_offsets.push(node_count);
        node_count += operations.len();
        let mut route = Vec::with_capacity(operations.len());
        for (&(machine, _), op) in schedule.iter().zip(operations) {
            if machine != op.machine || op.pt == 0 { return None; }
            route.push((machine, op.pt));
        }
        if !route.is_empty() { groups.entry(route).or_default().push(job); }
    }

    let mut seed = None;
    let mut classes = None;
    for (route, mut jobs) in groups {
        if jobs.len() < 2 { continue; }
        jobs.sort_unstable_by_key(|&job| (incumbent.job_schedule[job][0].1, job));
        let representative = job_offsets[jobs[0]];
        let classes = classes.get_or_insert_with(|| (0..node_count).collect::<Vec<_>>());
        let mut order = jobs.clone();
        for stage in 0..route.len() {
            // Use the representative's operation ID for this route and stage.
            // IDs are disjoint even if routes revisit a machine.
            for &job in &jobs { classes[job_offsets[job] + stage] = representative + stage; }
            if stage == 0 { continue; }
            // The kth finish in the preceding stage is at most the kth start
            // here, since the original jobs pair each finish to a later start.
            order.sort_unstable_by_key(|&job| (incumbent.job_schedule[job][stage].1, job));
            for (&target, &source) in jobs.iter().zip(&order) {
                if target != source {
                    let seed = seed.get_or_insert_with(|| incumbent.clone());
                    seed.job_schedule[target][stage] = incumbent.job_schedule[source][stage];
                }
            }
        }
    }
    Some((seed, classes?))
}

fn solve_opt_tail<const EXTRA: bool>(
    bound: &super::BoundState,
    pre: &Pre,
    challenge: &Challenge,
    save_solution: &dyn Fn(&Solution) -> Result<()>,
    greedy_sol: &Solution,
    mut best_solution: Solution,
    mut best_makespan: u32,
    top_solutions: Vec<(Solution, u32)>,
    js_x: usize,
    js_tx: u64,
    js_xs: u64,
    js_nb: usize,
) -> Result<()> {
    bound.check_triage()?;
    let node_budget = if js_nb == 0 { SBP_NODE_BUDGET } else { js_nb };
    let mut last_sbp_input = None;
    let ts_tenure = ((pre.total_ops as f64).sqrt() as usize * (100 + (pre.load_cv * 60.0) as usize) / 100).clamp(8, 24);
    let mut picked = pick_diverse_ts_seeds(pre, challenge.num_machines, &top_solutions, 2, super::DIVERSE_STARTS);
    if pre.total_ops <= 5000 {
        if let Some(idx) = pick_competitive_alternative_seed(pre, challenge.num_machines, &top_solutions) {
            if !picked.contains(&idx) { picked.push(idx); }
        }
    }
    let use_window_seed = pre.total_ops <= 5000 && bound.triage.is_some_and(|triage| triage.window_seed);
    let mut parents = [None, None];
    for (start, &idx) in picked.iter().enumerate() {
        let initial = &top_solutions[idx];
        let rebuilt = if use_window_seed && start == 2 {
            let first = parents[0].as_ref().unwrap_or(&top_solutions[picked[0]]);
            let second = parents[1].as_ref().unwrap_or(&top_solutions[picked[1]]);
            super::window_seed::construct(pre, challenge, first, second, initial.1)
        } else {
            None
        };
        if let Some((seed, makespan)) = &rebuilt {
            record(&mut best_makespan, &mut best_solution, seed, *makespan, save_solution)?;
        }
        let original = rebuilt.as_ref().unwrap_or(initial);
        let start_iters = super::START_ITERS * js_x / 100;
        let (replacement, reserved_moves) = if start == 2 && bound.probe_start {
            bound.check_triage()?;
            probe_start::choose(
                bound, pre, challenge, original, &top_solutions, &picked, start_iters, ts_tenure,
            )
        } else {
            (None, 0)
        };
        let seed = replacement.as_ref().unwrap_or(&original.0);
        let result = if reserved_moves == 0 {
            tabu_search_phase(bound, pre, challenge, seed, start_iters, ts_tenure, 0, save_solution, best_makespan, 0)?
        } else {
            tabu_search_phase_core::<true, false, false, false, false, false>(
                bound, pre, challenge, seed, start_iters, ts_tenure, 0, save_solution, best_makespan,
                0, 0, None, 0, &[], None, reserved_moves,
            )?
        };
        if let Some((sol, mk)) = result {
            record(&mut best_makespan, &mut best_solution, &sol, mk, save_solution)?;
            if use_window_seed && start < parents.len() {
                parents[start] = Some((sol, mk));
            }
        }
    }
    let mut sbp_seeds: Vec<(Solution, u32)> = Vec::new();
    for cycles in super::SBP_SEED_CYCLES {
        bound.check_triage()?;
        if let Some((sol, mk)) = sbp_construct_seed(
            pre, challenge, greedy_sol, cycles, node_budget, bound.two_machine_seed && cycles == 10,
        ) {
            record(&mut best_makespan, &mut best_solution, &sol, mk, save_solution)?;
            if let Some((_, previous_mk)) = sbp_seeds.last() {
                if mk == *previous_mk {
                    let k0 = ts_seed_key(pre, challenge.num_machines, &sbp_seeds[0].0);
                    let k1 = ts_seed_key(pre, challenge.num_machines, &sol);
                    if ts_seed_key_distance(&k0, &k1) == 0 { continue; }
                }
            }
            sbp_seeds.push((sol, mk));
        }
    }
    for (seed, _) in &sbp_seeds {
        if let Some((sol, mk)) = tabu_search_phase(bound, pre, challenge, seed, super::SEED_ITERS * js_x / 100, ts_tenure, 0, save_solution, best_makespan, 0)? {
            record(&mut best_makespan, &mut best_solution, &sol, mk, save_solution)?;
        }
    }
    bound.check_triage()?;
    apply_sbp_incumbent(pre, challenge, &mut best_solution, &mut best_makespan, save_solution, node_budget, &mut last_sbp_input)?;
    if let Some((sol, mk)) = tabu_search_phase(bound, pre, challenge, &best_solution, super::FINAL_ITERS * js_x / 100, ts_tenure, 0, save_solution, best_makespan, 0)? {
        record(&mut best_makespan, &mut best_solution, &sol, mk, save_solution)?;
    }
    bound.check_triage()?;
    if apply_sbp_incumbent(pre, challenge, &mut best_solution, &mut best_makespan, save_solution, node_budget, &mut last_sbp_input)? {
        if let Some((sol, mk)) = tabu_search_phase(bound, pre, challenge, &best_solution, super::SBP_INC_ITERS * js_x / 100, ts_tenure, 0, save_solution, best_makespan, 0)? {
            record(&mut best_makespan, &mut best_solution, &sol, mk, save_solution)?;
        }
        bound.check_triage()?;
        apply_sbp_incumbent(pre, challenge, &mut best_solution, &mut best_makespan, save_solution, node_budget, &mut last_sbp_input)?;
    }
    bound.check_triage()?;
    if pre.total_ops <= 3000 && challenge.num_machines <= 80 {
        let total_iters = super::DEEP_ITERS * js_x / 100;
        let deep_iters = total_iters;
        debug_assert!(deep_iters > 0);
        let seed = best_solution.clone();
        let deep_result = if bound.triage.is_some_and(|triage| triage.dual_path_kick) {
            tabu_search_phase_impl::<true, false, false, true, false>(
                bound, pre, challenge, &seed, deep_iters, ts_tenure, 300_000 * js_x / 100,
                save_solution, best_makespan, 0, 0, None, 0, &[],
            )?
        } else if let Some((ranked_seed, classes)) = bound.triage
            .filter(|triage| triage.clone_fifo_deep)
            .and_then(|_| clone_fifo_seed(pre, &seed))
            .filter(|(ranked, _)| ranked.as_ref().is_none_or(|solution| {
                super::super::checked_makespan(challenge, solution).ok() == Some(best_makespan)
            }))
        {
            tabu_search_phase_impl::<true, false, false, false, true>(
                bound, pre, challenge, ranked_seed.as_ref().unwrap_or(&seed), deep_iters,
                ts_tenure, 300_000 * js_x / 100, save_solution, best_makespan, 0, 0, None, 0,
                &classes,
            )?
        } else {
            tabu_search_phase(bound, pre, challenge, &seed, deep_iters, ts_tenure, 300_000 * js_x / 100, save_solution, best_makespan, 0)?
        };
        if let Some((sol, mk)) = deep_result {
            record(&mut best_makespan, &mut best_solution, &sol, mk, save_solution)?;
        }
        bound.check_triage()?;
        apply_sbp_incumbent(pre, challenge, &mut best_solution, &mut best_makespan, save_solution, node_budget, &mut last_sbp_input)?;
    }
    bound.check_triage()?;
    if (best_makespan as u64) > bound.lb {
        run_old_final(bound, pre, challenge, &mut best_solution, &mut best_makespan, ts_tenure, save_solution, js_x)?;
    }
    let mut pass_id = 0usize;
    let mut plateau_makespan = None;
    let mut relink_guide = None;
    let mut previous_guide = None;
    let mut window_used = false;
    if let Some(triage) = bound.triage.filter(|t| js_tx > 0 && t.uncertain() && (best_makespan as u64) > bound.lb
        && !(EXTRA && js_xs == 1 && t.window.map_or(false, |(_, whi, _)| {
            let threshold = t.xq.map_or(t.bar as i128 + whi as i128, |xq| xq as i128);
            t.quality(best_makespan).map_or(false, |q| (q as i128) >= threshold)
        }))) {
        let deep = (super::DEEP_ITERS * js_x / 100) as u128;
        let slice = super::FINAL_ITERS * js_x / 100;
        let mut total = (deep * js_tx as u128 / 100).min(usize::MAX as u128) as usize;
        let mut done = 0usize;
        let mut checked = false;
        const EARLY_WINDOW_SLICE: usize = 13;
        let early_window_target = triage.terminal_time_window_quality
            .filter(|_| triage.terminal_time_window_early);
        let mut stalled_full_slices = 0;
        while (best_makespan as u64) > bound.lb {
            if triage.level.map_or(false, |target| {
                triage.quality(best_makespan).map_or(false, |q| q as i128 >= target)
            }) { break; }
            if !checked && total - done < slice {
                let extend = triage.window.map_or(false, |(wlo, whi, tw)| {
                    tw > js_tx && triage.in_window(best_makespan, wlo, whi)
                });
                if extend {
                    let (_, _, tw) = triage.window.unwrap();
                    total = (deep * tw as u128 / 100).min(usize::MAX as u128) as usize;
                }
                checked = true;
            }
            if done == total { break; }
            debug_assert!(done < total && done % slice == 0);
            if pass_id == EARLY_WINDOW_SLICE - 1
                && stalled_full_slices >= 2
                && (total - done) / slice >= 2
            {
                if let Some(target) = early_window_target {
                    let quality_band = (target - 4_000).max(99_012)..(target + 4_000).min(107_012);
                    if let Some((sol, mk)) = refine_terminal_time_window(
                        bound, pre, challenge, &best_solution, best_makespan, quality_band, &mut window_used,
                    )? {
                        record(&mut best_makespan, &mut best_solution, &sol, mk, save_solution)?;
                        stalled_full_slices = 0;
                    }
                }
            }
            if triage.tail_low_quality.is_some_and(|threshold| {
                done >= 4 * slice
                    && stalled_full_slices >= 3
                    && triage.quality(best_makespan).is_some_and(|quality| quality < threshold)
            }) {
                break;
            }
            let iters = (total - done).min(slice);
            done += iters;
            pass_id += 1;
            let previous_makespan = best_makespan;
            if let Some((sol, mk)) = tabu_search_phase_impl::<true, true, false, false, false>(bound, pre, challenge, &best_solution, iters, ts_tenure, 0, save_solution, best_makespan, pass_id, 0, triage.level, 0, &[])? {
                if let Some(target) = triage.terminal_relink_quality.filter(|_| mk < best_makespan) {
                    let replaced = relink_guide.replace((best_solution.clone(), best_makespan, target));
                    if triage.terminal_relink_second_guide {
                        previous_guide = replaced;
                    }
                }
                record(&mut best_makespan, &mut best_solution, &sol, mk, save_solution)?;
            }
            if triage.terminal_joint_quality.is_some() && previous_makespan == best_makespan {
                plateau_makespan = Some(best_makespan);
            }
            if triage.tail_low_quality.is_some()
                || (early_window_target.is_some() && pass_id < EARLY_WINDOW_SLICE)
            {
                if iters == slice && previous_makespan == best_makespan {
                    stalled_full_slices += 1;
                } else {
                    stalled_full_slices = 0;
                }
            }
        }
    }
    bound.check_triage()?;
    bound.check_triage()?;
    bound.check_triage()?;
    save_solution(&best_solution)?;
    if let Some((earlier, earlier_mk, target)) = relink_guide {
        let previous_guide = previous_guide.filter(|(_, guide_mk, _)| {
            *guide_mk <= best_makespan.saturating_add(best_makespan.div_ceil(400))
                && bound.triage.and_then(|triage| triage.quality(best_makespan)).is_some_and(
                    |quality| (target - 4_000..target + 4_000).contains(&quality),
                )
        });
        if let Some((sol, mk)) = refine_terminal_relink(
            bound, pre, challenge, &best_solution, best_makespan, &earlier, earlier_mk,
            ts_tenure, target,
        )? {
            record(&mut best_makespan, &mut best_solution, &sol, mk, save_solution)?;
        }
        if let Some((guide, _, _)) = previous_guide {
            if let Some((sol, mk)) = refine_direct_relink(
                pre, challenge, &best_solution, best_makespan, &guide,
            )? {
                record(&mut best_makespan, &mut best_solution, &sol, mk, save_solution)?;
            }
        }
    }
    if let Some(target) = bound.triage.and_then(|triage| triage.terminal_block_quality) {
        if let Some((sol, mk)) = refine_terminal_blocks(
            bound, pre, challenge, &best_solution, best_makespan, target,
        )? {
            record(&mut best_makespan, &mut best_solution, &sol, mk, save_solution)?;
        }
    }
    if plateau_makespan == Some(best_makespan) {
        if let Some(target) = bound.triage.and_then(|triage| triage.terminal_joint_quality) {
            if let Some((sol, mk)) = refine_terminal_joint_swap(
                bound, pre, challenge, &best_solution, best_makespan, ts_tenure, target,
            )? {
                record(&mut best_makespan, &mut best_solution, &sol, mk, save_solution)?;
            }
        }
    }
    if let Some(target) = bound.triage.and_then(|triage| triage.terminal_shift_quality) {
        if let Some((sol, mk)) = refine_terminal_job_shift(
            bound, pre, challenge, &best_solution, best_makespan, ts_tenure, target,
        )? {
            record(&mut best_makespan, &mut best_solution, &sol, mk, save_solution)?;
        }
    }
    if let Some(target) = bound.triage.and_then(|triage| triage.terminal_reverse_quality) {
        if let Some((sol, mk)) = refine_terminal_reverse(
            bound, pre, challenge, &best_solution, best_makespan, ts_tenure, target,
        )? {
            record(&mut best_makespan, &mut best_solution, &sol, mk, save_solution)?;
        }
    }
    if let Some(target) = bound.triage.and_then(|triage| triage.terminal_time_window_quality) {
        if let Some((sol, mk)) = refine_terminal_time_window(
            bound, pre, challenge, &best_solution, best_makespan, target - 4_000..target + 4_000, &mut window_used,
        )? {
            record(&mut best_makespan, &mut best_solution, &sol, mk, save_solution)?;
        }
    }
    if let Some(target) = bound.triage.and_then(|triage| triage.terminal_rescue_quality) {
        let Some(saved) = bound.route_weights else {
            return refine_terminal_incumbent(
                bound, pre, challenge, save_solution, best_solution, best_makespan, ts_tenure, target,
            );
        };
        // The rescue may publish inside its tabu phase. Keep its actual last
        // improvement to use the same incumbent as the outer save guard.
        let rescued = std::cell::RefCell::new(None);
        let save_rescue = |sol: &Solution| {
            let previous = saved.get();
            save_solution(sol)?;
            let current = saved.get();
            if current < previous {
                rescued.replace(Some((sol.clone(), current)));
            }
            Ok(())
        };
        refine_terminal_incumbent(
            bound, pre, challenge, &save_rescue, best_solution.clone(), best_makespan,
            ts_tenure, target,
        )?;
        if let Some((solution, makespan)) = rescued.into_inner() {
            best_solution = solution;
            best_makespan = makespan;
        }
    }
    if let Some(saved) = bound.route_weights.filter(|saved| {
        saved.get() == best_makespan && u64::from(best_makespan) > bound.lb
    }) {
        if let Some((solution, makespan)) = super::terminal_route_weights::refine(
            pre, challenge, &best_solution, best_makespan,
        ) {
            if makespan < saved.get() {
                record(&mut best_makespan, &mut best_solution, &solution, makespan, save_solution)?;
            }
        }
    }
    Ok(())
}


pub fn solve<const EXTRA: bool>(
    challenge: &Challenge,
    save_solution: &dyn Fn(&Solution) -> Result<()>,
    pre: &Pre,
    js_x: usize,
    js_tx: u64,
    js_xs: u64,
    js_nr: usize, js_nb: usize,
    triage: Option<&super::super::Triage<'_>>,
    route_weights: Option<&std::cell::Cell<u32>>,
    two_machine_seed: bool, probe_start: bool,
) -> Result<bool> {
    let bound = super::BoundState::new(pre, challenge.num_machines, triage, route_weights, two_machine_seed, probe_start);
    let guarded = |sol: &Solution| -> Result<()> {
        save_solution(sol)?;
        if bound.offer(pre, sol) { return Err(anyhow::Error::new(super::BoundReached)); }
        Ok(())
    };
    let result = solve_inner::<EXTRA>(&bound, challenge, &guarded, pre, js_x, js_tx, js_xs, js_nr, js_nb);
    match result {
        Err(e) if e.downcast_ref::<super::BoundReached>().is_some() => Ok(true),
        other => other.map(|()| false),
    }
}

fn solve_inner<const EXTRA: bool>(
    bound: &super::BoundState, challenge: &Challenge,
    save_solution: &dyn Fn(&Solution) -> Result<()>, pre: &Pre,
    js_x: usize,
    js_tx: u64,
    js_xs: u64,
    js_nr: usize, js_nb: usize,
) -> Result<()> {
    let (greedy_sol, greedy_mk) = run_simple_greedy_baseline(challenge, pre)?;
    save_solution(&greedy_sol)?;

    let mut rng = SmallRng::from_seed(challenge.seed);
    let mut best_makespan = greedy_mk;
    let mut best_solution: Solution = greedy_sol.clone();
    let mut top_solutions: Vec<(Solution, u32)> = Vec::new();
    push_top_solutions(&mut top_solutions, &greedy_sol, greedy_mk, CONSTRUCT_POOL_CAP);
    let target_margin: u32 = ((pre.avg_op_min * (0.9 + 0.6 * pre.jobshopness)).max(1.0)) as u32;

    let mut ranked: Vec<(Rule, u32, Solution)> = Vec::with_capacity(RULES.len());
    for &rule in &RULES {
        let (sol, mk) = construct_solution_conflict(challenge, pre, rule, 0, None, &mut rng, None)?;
        record(&mut best_makespan, &mut best_solution, &sol, mk, save_solution)?;
        push_top_solutions(&mut top_solutions, &sol, mk, CONSTRUCT_POOL_CAP);
        ranked.push((rule, mk, sol));
    }
    ranked.sort_by_key(|x| x.1);
    let r0 = ranked[0].0;
    let r1 = ranked.get(1).map(|x| x.0).unwrap_or(r0);
    let r2 = ranked.get(2).map(|x| x.0).unwrap_or(r1);
    let mut rule_best: Vec<u32> = vec![u32::MAX; RULES.len()];
    let mut rule_tries: Vec<u32> = vec![0u32; RULES.len()];
    for (rr, mk, _) in &ranked {
        let idx = rule_idx(*rr);
        rule_best[idx] = rule_best[idx].min(*mk);
        rule_tries[idx] = rule_tries[idx].saturating_add(1);
    }

    let base = &ranked[0].2;
    let mut learned_jb = job_bias_from_solution(pre, base);
    let mut learned_mp = machine_penalty_from_solution(pre, base, challenge.num_machines);
    let mut learn_updates_left = 4usize;
    let mut stuck: usize = 0;
    let num_restarts = if js_nr == 0 { NUM_RESTARTS } else { js_nr };
    for r in 0..num_restarts {
        let late = r >= (num_restarts * 2) / 3;
        let (k_min, k_max) = if stuck > 170 { (4usize, K_HI) } else if stuck > 90 { (3usize, K_HI) } else if stuck > 35 { (2usize, K_HI) } else { (2usize, K_HI.min(4)) };
        let rule = if r < 35 {
            let u: f64 = rng.gen();
            if u < 0.52 { r0 } else if u < 0.80 { r1 } else if u < 0.92 { r2 } else { RULES[rng.gen_range(0..RULES.len())] }
        } else {
            choose_rule_bandit(&mut rng, &rule_best, &rule_tries, best_makespan, target_margin, stuck, late)
        };
        let k = rng.gen_range(k_min..=k_max);
        let learn_base = (0.08 + 0.22 * pre.jobshopness).clamp(0.05, 0.42);
        let learn_boost = (1.0 + 0.35 * ((stuck as f64) / 120.0).clamp(0.0, 1.0)).clamp(1.0, 1.35);
        let learn_p = (learn_base * learn_boost).clamp(0.0, 0.60);
        let use_learn = rng.gen::<f64>() < learn_p;
        let target = if best_makespan >= u32::MAX / 2 {
            None
        } else { Some(best_makespan.saturating_add(target_margin)) };
        let guidance: Guidance = if use_learn { Some((&learned_jb, &learned_mp)) } else { None };
        let (sol, mk) = construct_solution_conflict(challenge, pre, rule, k, target, &mut rng, guidance)?;
        let ridx = rule_idx(rule);
        rule_tries[ridx] = rule_tries[ridx].saturating_add(1);
        rule_best[ridx] = rule_best[ridx].min(mk);
        if record(&mut best_makespan, &mut best_solution, &sol, mk, save_solution)? {
            stuck = 0;
            if learn_updates_left > 0 {
                learned_jb = job_bias_from_solution(pre, &sol);
                learned_mp = machine_penalty_from_solution(pre, &sol, challenge.num_machines);
                learn_updates_left -= 1;
            }
        } else {
            stuck = stuck.saturating_add(1);
        }
        push_top_solutions(&mut top_solutions, &sol, mk, CONSTRUCT_POOL_CAP);
    }

    let mut refine_results: Vec<(Solution, u32)> = Vec::new();
    for (base_sol, _) in top_solutions.iter() {
        let jb = job_bias_from_solution(pre, base_sol);
        let mp = machine_penalty_from_solution(pre, base_sol, challenge.num_machines);
        let anti_jb = invert_job_bias_guidance(&jb);
        let anti_mp = invert_machine_penalty_guidance(&mp);
        let target_ls = if best_makespan >= u32::MAX / 2 {
            None
        } else { Some(best_makespan.saturating_add(target_margin / 2)) };
        for attempt in 0..super::REFINE_TRIES {
            let use_anti = attempt % 2 == 1;
            let rule = match attempt { 0 => r0, 1 => Rule::Adaptive, 2 => Rule::BnHeavy, 3 => Rule::EndTight, 4 => Rule::Regret, 5 => Rule::CriticalPath, 6 => Rule::EarlyEnd, 7 => Rule::MostWork, _ => r1 };
            let k = match attempt % 4 { 0 => 2, 1 => 3, 2 => 4, _ => 2 }.min(K_HI);
            let guidance: Guidance = if use_anti { Some((&anti_jb, &anti_mp)) } else { Some((&jb, &mp)) };
            let (sol, mk) = construct_solution_conflict(challenge, pre, rule, k, target_ls, &mut rng, guidance)?;
            record(&mut best_makespan, &mut best_solution, &sol, mk, save_solution)?;
            refine_results.push((sol, mk));
        }
    }
    for (sol, mk) in refine_results { push_top_solutions(&mut top_solutions, &sol, mk, CONSTRUCT_POOL_CAP); }

    solve_opt_tail::<EXTRA>(bound, pre, challenge, save_solution, &greedy_sol, best_solution, best_makespan, top_solutions, js_x, js_tx, js_xs, js_nb)
}
}

pub mod solver {
use anyhow::Result;
use tig_challenges::job_scheduling::*;

use super::preprocess::build_pre;
use super::job_shop;

pub fn solve_challenge(
    challenge: &Challenge, save_solution: &dyn Fn(&Solution) -> Result<()>,
    js_x: usize, js_tx: u64, js_xs: u64, js_nr: usize, js_nb: usize,
    triage: Option<&super::super::Triage<'_>>, route_weights: Option<&std::cell::Cell<u32>>,
    two_machine_seed: bool, probe_start: bool,
) -> Result<bool> {
    let pre = build_pre(challenge)?;
    if js_xs == 0 {
        job_shop::solve::<false>(challenge, save_solution, &pre, js_x, js_tx, js_xs, js_nr, js_nb, triage, route_weights, two_machine_seed, probe_start)
    } else {
        job_shop::solve::<true>(challenge, save_solution, &pre, js_x, js_tx, js_xs, js_nr, js_nb, triage, route_weights, two_machine_seed, probe_start)
    }
}
}
