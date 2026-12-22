use anyhow::Result;
use tig_challenges::job_scheduling::*;

pub(crate) fn processing_row(
    op: &std::collections::HashMap<usize, u32>,
    num_machines: usize,
) -> Result<Vec<Option<u32>>> {
    let mut row = vec![None; num_machines];
    for (&m, &pt) in op {
        let slot = row
            .get_mut(m)
            .ok_or_else(|| anyhow::anyhow!("machine id out of range"))?;
        *slot = Some(pt);
    }
    Ok(row)
}

pub(crate) fn checked_makespan(challenge: &Challenge, solution: &Solution) -> Result<u32> {
    if solution.job_schedule.len() != challenge.num_jobs {
        return Err(anyhow::anyhow!("invalid job count"));
    }
    let mut rows = Vec::with_capacity(challenge.product_processing_times.len());
    for ops in &challenge.product_processing_times {
        let mut product = Vec::with_capacity(ops.len());
        for op in ops {
            product.push(processing_row(op, challenge.num_machines)?);
        }
        rows.push(product);
    }
    let mut usage = vec![Vec::new(); challenge.num_machines];
    let mut makespan = 0;
    let mut job = 0;
    for (product, &count) in challenge.jobs_per_product.iter().enumerate() {
        let processing = rows
            .get(product)
            .ok_or_else(|| anyhow::anyhow!("invalid product"))?;
        for _ in 0..count {
            let schedule = solution
                .job_schedule
                .get(job)
                .ok_or_else(|| anyhow::anyhow!("invalid product expansion"))?;
            if schedule.len() != processing.len() {
                return Err(anyhow::anyhow!("invalid operation count"));
            }
            let mut ready = 0;
            for (oi, &(machine, start)) in schedule.iter().enumerate() {
                if start < ready {
                    return Err(anyhow::anyhow!("job precedence violation"));
                }
                let pt = processing[oi]
                    .get(machine)
                    .copied()
                    .flatten()
                    .ok_or_else(|| anyhow::anyhow!("ineligible machine"))?;
                let end = start
                    .checked_add(pt)
                    .ok_or_else(|| anyhow::anyhow!("time overflow"))?;
                usage[machine].push((start, end));
                ready = end;
            }
            makespan = makespan.max(ready);
            job += 1;
        }
    }
    if job != challenge.num_jobs {
        return Err(anyhow::anyhow!("invalid product expansion"));
    }
    for machine in &mut usage {
        machine.sort_by_key(|&(start, _)| start);
        if machine.windows(2).any(|w| w[1].0 < w[0].1) {
            return Err(anyhow::anyhow!("machine overlap"));
        }
    }
    Ok(makespan)
}

use super::super::fuel_left;
use std::cell::{Cell, RefCell};

pub(crate) fn donor(hp: &Option<serde_json::Map<String, serde_json::Value>>) -> bool {
    hp.as_ref()
        .and_then(|map| map.get("stage"))
        .and_then(|value| value.as_str())
        == Some("donor")
}

pub(crate) struct Best<'a> {
    challenge: &'a Challenge,
    save: &'a dyn Fn(&Solution) -> Result<()>,
    best: RefCell<Option<Solution>>,
    pub(crate) span: Cell<u32>,
}

impl<'a> Best<'a> {
    pub(crate) fn new(challenge: &'a Challenge, save: &'a dyn Fn(&Solution) -> Result<()>) -> Self {
        Self {
            challenge,
            save,
            best: RefCell::new(None),
            span: Cell::new(u32::MAX),
        }
    }

    pub(crate) fn solution(&self) -> Option<Solution> {
        self.best.borrow().clone()
    }

    pub(crate) fn offer(&self, candidate: &Solution) -> Result<()> {
        if let Ok(span) = checked_makespan(self.challenge, candidate) {
            if span < self.span.get() {
                (self.save)(candidate)?;
                self.span.set(span);
                self.best.replace(Some(candidate.clone()));
            }
        }
        Ok(())
    }

    pub(crate) fn refine(&self, bound: u64, flexible: bool) -> Result<()> {
        if u64::from(self.span.get()) <= bound || fuel_left() < 500_000_000 {
            return Ok(());
        }
        let floor = fuel_left()
            .saturating_sub(if flexible { 1_000_000_000 } else { 400_000_000 })
            .max(200_000_000);
        for _ in 0..2 {
            let Some(seed) = self.solution() else { break };
            let Some(graph) = Network::build(self.challenge, &seed) else {
                break;
            };
            let Some(next) = graph.improve(self.challenge, &seed, self.span.get(), flexible, floor)
            else {
                break;
            };
            let previous = self.span.get();
            self.offer(&next)?;
            if self.span.get() >= previous
                || u64::from(self.span.get()) <= bound
                || fuel_left() <= floor
            {
                break;
            }
        }
        Ok(())
    }
}

const END: usize = usize::MAX;
const WIDTH: usize = 6;

#[derive(Clone, Copy)]
struct Operation {
    job: usize,
    index: usize,
    product: usize,
    machine: usize,
    start: u32,
    duration: u32,
    next_job: usize,
    next_machine: usize,
    tail: u32,
}

struct Network {
    ops: Vec<Operation>,
    queues: Vec<Vec<usize>>,
}

#[derive(Clone, Copy)]
struct Transfer {
    op: usize,
    machine: usize,
    duration: u32,
    prior: usize,
    after: usize,
}

struct Window {
    prior: usize,
    after: usize,
    free: Vec<usize>,
    transfer: Option<Transfer>,
}

impl Network {
    fn build(challenge: &Challenge, seed: &Solution) -> Option<Self> {
        let mut ops = Vec::new();
        let mut queues = vec![Vec::new(); challenge.num_machines];
        let mut job = 0;
        for (product, &count) in challenge.jobs_per_product.iter().enumerate() {
            let route = challenge.product_processing_times.get(product)?;
            for _ in 0..count {
                let row = seed.job_schedule.get(job)?;
                if row.len() != route.len() {
                    return None;
                }
                for (index, &(machine, start)) in row.iter().enumerate() {
                    let duration = *route[index].get(&machine)?;
                    if duration == 0 || duration > 1_000_000 || ops.len() >= 2_000 {
                        return None;
                    }
                    let current = ops.len();
                    let next_job = if index + 1 == row.len() {
                        END
                    } else {
                        current + 1
                    };
                    queues.get_mut(machine)?.push(current);
                    ops.push(Operation {
                        job,
                        index,
                        product,
                        machine,
                        start,
                        duration,
                        next_job,
                        next_machine: END,
                        tail: 0,
                    });
                }
                job += 1;
            }
        }
        for queue in &mut queues {
            queue.sort_unstable_by_key(|&id| ops[id].start);
            for pair in queue.windows(2) {
                ops[pair[0]].next_machine = pair[1];
            }
        }
        let mut order: Vec<_> = (0..ops.len()).collect();
        order.sort_unstable_by_key(|&id| ops[id].start);
        for id in order.into_iter().rev() {
            let op = ops[id];
            ops[id].tail = [op.next_job, op.next_machine]
                .into_iter()
                .filter(|&next| next != END)
                .map(|next| ops[next].duration + ops[next].tail)
                .max()
                .unwrap_or(0);
        }
        Some(Self { ops, queues })
    }

    fn windows(&self, span: u32, flexible: bool) -> Vec<(u32, usize, usize)> {
        let mut windows = Vec::new();
        for (machine, queue) in self.queues.iter().enumerate() {
            let mut i = 0;
            while i < queue.len() {
                let first = self.ops[queue[i]];
                let end = first.start + first.duration;
                if end + first.tail != span {
                    i += 1;
                    continue;
                }
                let mut j = i + 1;
                let mut finish = end;
                while j < queue.len() {
                    let op = self.ops[queue[j]];
                    if op.start != finish || op.start + op.duration + op.tail != span {
                        break;
                    }
                    finish += op.duration;
                    j += 1;
                }
                if j - i >= 2 || flexible {
                    let last = queue.len().saturating_sub(WIDTH);
                    let first_start = i.saturating_sub(1).min(last);
                    let last_start = (j + 1).saturating_sub(WIDTH).min(last);
                    windows.push((finish - first.start, machine, first_start));
                    if last_start != first_start {
                        windows.push((finish - first.start, machine, last_start));
                    }
                }
                i = j;
            }
        }
        windows.sort_unstable_by_key(|&(work, machine, start)| {
            (std::cmp::Reverse(work), machine, start)
        });
        windows
    }

    fn transfers(&self, challenge: &Challenge, free: &[usize], span: u32) -> Vec<Transfer> {
        let mut choices = Vec::new();
        for &id in free {
            let op = self.ops[id];
            if op.start + op.duration + op.tail != span {
                continue;
            }
            let release = if op.index == 0 {
                0
            } else {
                let prev = self.ops[id - 1];
                prev.start + prev.duration
            };
            for (&machine, &duration) in &challenge.product_processing_times[op.product][op.index] {
                if machine == op.machine
                    || machine >= self.queues.len()
                    || !(1..=1_000_000).contains(&duration)
                {
                    continue;
                }
                let queue = &self.queues[machine];
                let pivot = queue.partition_point(|&other| self.ops[other].start < op.start);
                for pos in pivot.saturating_sub(1)..=(pivot + 1).min(queue.len()) {
                    let prior = pos.checked_sub(1).map_or(END, |i| queue[i]);
                    let after = queue.get(pos).copied().unwrap_or(END);
                    let ready = if prior == END {
                        0
                    } else {
                        self.ops[prior].start + self.ops[prior].duration
                    };
                    let tail = if after == END {
                        0
                    } else {
                        self.ops[after].duration + self.ops[after].tail
                    };
                    let estimate =
                        i64::from(release.max(ready)) + i64::from(duration) + i64::from(tail)
                            - i64::from(op.duration);
                    choices.push((
                        (estimate, id, machine, pos),
                        Transfer {
                            op: id,
                            machine,
                            duration,
                            prior,
                            after,
                        },
                    ));
                }
            }
        }
        choices.sort_unstable_by_key(|&(key, _)| key);
        choices
            .into_iter()
            .map(|(_, transfer)| transfer)
            .take(2)
            .collect()
    }

    fn improve(
        &self,
        challenge: &Challenge,
        seed: &Solution,
        span: u32,
        flexible: bool,
        floor: u64,
    ) -> Option<Solution> {
        let mut visited = Vec::new();
        for (_, machine, start) in self.windows(span, flexible) {
            if visited.contains(&(machine, start)) {
                continue;
            }
            if visited.len() == 6 || fuel_left() <= floor {
                break;
            }
            visited.push((machine, start));
            let queue = &self.queues[machine];
            let end = (start + WIDTH).min(queue.len());
            let slice = &queue[start..end];
            let transfers = if flexible {
                self.transfers(challenge, slice, span)
            } else {
                Vec::new()
            };
            for transfer in std::iter::once(None).chain(transfers.into_iter().map(Some)) {
                if fuel_left() <= floor {
                    return None;
                }
                let window = Window {
                    prior: start.checked_sub(1).map_or(END, |i| queue[i]),
                    after: queue.get(end).copied().unwrap_or(END),
                    free: slice
                        .iter()
                        .copied()
                        .filter(|&id| transfer.is_none_or(|t| id != t.op))
                        .collect(),
                    transfer,
                };
                if let Some(next) = self.optimize(seed, &window, span) {
                    return Some(next);
                }
            }
        }
        None
    }
}

type Times = [u32; WIDTH];

#[derive(Clone, Copy, Default)]
struct Label {
    release: u32,
    delay: Times,
}

impl Label {
    fn absorb(&mut self, other: &Self) {
        self.release = self.release.max(other.release);
        for (delay, incoming) in self.delay.iter_mut().zip(other.delay) {
            *delay = (*delay).max(incoming);
        }
    }

    fn start(&self, ends: &Times) -> u32 {
        let mut start = self.release;
        for (&delay, &finish) in self.delay.iter().zip(ends) {
            if delay != 0 {
                start = start.max(finish + (delay - 1));
            }
        }
        start
    }
}

struct Permutations {
    input: [Label; WIDTH],
    duration: Times,
    tail: Times,
    count: usize,
    fixed: u32,
    limit: u32,
    best: Times,
}

impl Permutations {
    fn visit(&mut self, ends: &mut Times, clock: u32, span: u32, left: u32) {
        if span >= self.limit || clock + left >= self.limit {
            return;
        }
        if left == 0 {
            self.best = *ends;
            self.limit = span;
            return;
        }
        for i in 0..self.count {
            if ends[i] != 0 {
                continue;
            }
            let input = self.input[i];
            if (0..self.count).any(|j| input.delay[j] != 0 && ends[j] == 0) {
                continue;
            }
            let finish = clock.max(input.start(ends)) + self.duration[i];
            let candidate = span.max(finish + self.tail[i]);
            if candidate < self.limit {
                ends[i] = finish;
                self.visit(ends, finish, candidate, left - self.duration[i]);
                ends[i] = 0;
            }
        }
    }
}

impl Network {
    fn optimize(&self, seed: &Solution, window: &Window, span: u32) -> Option<Solution> {
        let n = self.ops.len();
        let mut queue = Vec::with_capacity(n);
        let mut incoming = vec![0u8; n];
        let mut labels = vec![Label::default(); n];
        let mut machine: Vec<_> = self.ops.iter().map(|op| op.next_machine).collect();
        let mut duration: Vec<_> = self.ops.iter().map(|op| op.duration).collect();
        let mut index = vec![END; n];
        let mut search = Permutations {
            input: [Label::default(); WIDTH],
            duration: [0; WIDTH],
            tail: [0; WIDTH],
            count: window.free.len(),
            fixed: 0,
            limit: span,
            best: [0; WIDTH],
        };
        for (i, &id) in window.free.iter().enumerate() {
            index[id] = i;
            search.duration[i] = duration[id];
            machine[id] = window.after;
            if window.prior != END {
                incoming[id] += 1;
            }
        }
        if window.prior != END {
            machine[window.prior] = if window.free.is_empty() {
                window.after
            } else {
                END
            };
        }
        if let Some(t) = window.transfer {
            if t.prior != END {
                machine[t.prior] = t.op;
            }
            machine[t.op] = t.after;
            duration[t.op] = t.duration;
        }
        for (id, op) in self.ops.iter().enumerate() {
            for next in [op.next_job, machine[id]] {
                if next != END {
                    incoming[next] += 1;
                }
            }
        }
        queue.extend((0..n).filter(|&id| incoming[id] == 0));
        let mut cursor = 0;
        while cursor < queue.len() {
            let id = queue[cursor];
            cursor += 1;
            let mut finish = labels[id];
            if index[id] != END {
                search.input[index[id]] = finish;
                finish = Label::default();
                finish.delay[index[id]] = 1;
            } else {
                finish.release += duration[id];
                search.fixed = search.fixed.max(finish.release);
                if search.fixed >= span {
                    return None;
                }
                for (i, delay) in finish.delay.iter_mut().enumerate() {
                    if *delay != 0 {
                        *delay += duration[id];
                        search.tail[i] = search.tail[i].max(*delay - 1);
                    }
                }
            }
            let mut propagate = |next: usize| {
                if next != END {
                    labels[next].absorb(&finish);
                    incoming[next] -= 1;
                    if incoming[next] == 0 {
                        queue.push(next);
                    }
                }
            };
            propagate(self.ops[id].next_job);
            propagate(machine[id]);
            if id == window.prior {
                for &next in &window.free {
                    propagate(next);
                }
            }
        }
        if cursor != n {
            return None;
        }
        let work = search.duration.iter().sum();
        search.visit(&mut [0; WIDTH], 0, search.fixed, work);
        if search.limit >= span {
            return None;
        }
        let mut solution = seed.clone();
        for (id, op) in self.ops.iter().enumerate() {
            let start = if index[id] == END {
                labels[id].start(&search.best)
            } else {
                search.best[index[id]] - duration[id]
            };
            let machine = window
                .transfer
                .filter(|t| t.op == id)
                .map_or(op.machine, |t| t.machine);
            solution.job_schedule[op.job][op.index] = (machine, start);
        }
        Some(solution)
    }
}
