macro_rules! define_reference_dispatch {
    () => {
        mod flow_reference {
            use super::{Challenge, DispatchRule};
            use rand::{rngs::SmallRng, seq::SliceRandom, Rng};
            use std::{cmp::Reverse, collections::BinaryHeap};

            pub(super) struct FixedDispatch {
                machine: Vec<usize>,
                duration: Vec<u32>,
                offsets: Vec<usize>,
                terminal: Vec<bool>,
                ranks: [Vec<usize>; 5],
            }

            impl FixedDispatch {
                pub(super) fn new(
                    c: &Challenge,
                    jobs: &[usize],
                    work: &[Vec<f64>],
                    totals: &[f64],
                ) -> Option<Self> {
                    if c.num_machines == 0 || c.num_machines > 64 {
                        return None;
                    }
                    let mut machine = Vec::new();
                    let mut duration = Vec::new();
                    let mut terminal = Vec::new();
                    let mut offsets = vec![0];
                    let mut job_ids = Vec::new();
                    let mut work_left = Vec::new();
                    let mut steps_left = Vec::new();
                    for (j, &product) in jobs.iter().enumerate() {
                        let route = &c.product_processing_times[product];
                        let mut remaining = totals[j];
                        for (k, op) in route.iter().enumerate() {
                            if op.len() != 1 {
                                return None;
                            }
                            let (&m, &pt) = op.iter().next()?;
                            if pt == 0 {
                                return None;
                            }
                            machine.push(m);
                            duration.push(pt);
                            terminal.push(k + 1 == route.len());
                            work_left.push(remaining);
                            steps_left.push(route.len() - k);
                            job_ids.push(j);
                            remaining = (remaining - work[product][k]).max(0.);
                        }
                        offsets.push(machine.len());
                    }
                    // On a fixed route every key, including remaining work, depends only on
                    // the operation. TIG's final random-dispatch tie breaker is job ID.
                    let ranks = std::array::from_fn(|rule| {
                        let mut ids: Vec<_> = (0..machine.len()).collect();
                        ids.sort_unstable_by(|&a, &b| {
                            let cmp = match rule {
                                0 => work_left[b].total_cmp(&work_left[a]),
                                1 => steps_left[b].cmp(&steps_left[a]),
                                2 => std::cmp::Ordering::Equal,
                                3 => duration[a].cmp(&duration[b]),
                                _ => duration[b].cmp(&duration[a]),
                            };
                            cmp.then(duration[a].cmp(&duration[b]))
                                .then(job_ids[a].cmp(&job_ids[b]))
                        });
                        let mut rank = vec![0; ids.len()];
                        for (i, id) in ids.into_iter().enumerate() {
                            rank[id] = i;
                        }
                        rank
                    });
                    Some(Self {
                        machine,
                        duration,
                        offsets,
                        terminal,
                        ranks,
                    })
                }

                pub(super) fn run(
                    &self,
                    rule: DispatchRule,
                    k: usize,
                    rng: &mut SmallRng,
                    work: &[u32],
                    cutoff: u32,
                ) -> Option<(Vec<Vec<(usize, u32)>>, u32)> {
                    let rank = &self.ranks[rule as usize];
                    let nm = work.len();
                    let mut remaining = work.to_vec();
                    let mut queues = vec![Vec::new(); nm];
                    let mut ready = 0u64;
                    let mut idle = u64::MAX >> (64 - nm);
                    let mut starts = vec![0; self.machine.len()];
                    let mut pending = self.machine.len();
                    let mut time = 0u32;
                    let mut makespan = 0;
                    let mut events = BinaryHeap::with_capacity(nm);
                    let push = |node: usize, queues: &mut [Vec<usize>], ready: &mut u64| {
                        let m = self.machine[node];
                        let q = &mut queues[m];
                        let i = q.partition_point(|&other| rank[other] > rank[node]);
                        q.insert(i, node);
                        *ready |= 1u64 << m;
                    };
                    for pair in self.offsets.windows(2) {
                        if pair[0] != pair[1] {
                            push(pair[0], &mut queues, &mut ready);
                        }
                    }
                    let mut available = Vec::with_capacity(nm);
                    while pending > 0 {
                        let active = idle & ready;
                        available.clear();
                        if active.count_ones() <= 1 {
                            // The permutation only affects dispatch order when multiple
                            // machines can start work. Consume the same rand 0.8 draws.
                            for bound in (2..=idle.count_ones()).rev() {
                                let _: u32 = rng.gen_range(0..bound);
                            }
                            if active != 0 {
                                available.push(active.trailing_zeros() as usize);
                            }
                        } else {
                            let mut bits = idle;
                            while bits != 0 {
                                available.push(bits.trailing_zeros() as usize);
                                bits &= bits - 1;
                            }
                            available.shuffle(rng);
                        }
                        for &m in &available {
                            let q = &mut queues[m];
                            if q.is_empty() {
                                continue;
                            }
                            if cutoff < u32::MAX && time.saturating_add(remaining[m]) >= cutoff {
                                return None;
                            }
                            let index = q.len() - 1 - rng.gen_range(0..k.min(q.len()));
                            let v = q.remove(index);
                            if q.is_empty() {
                                ready &= !(1u64 << m);
                            }
                            idle &= !(1u64 << m);
                            starts[v] = time;
                            let finish = time + self.duration[v];
                            remaining[m] -= self.duration[v];
                            makespan = makespan.max(finish);
                            events.push(Reverse((finish, v)));
                            pending -= 1;
                        }
                        if pending == 0 {
                            break;
                        }
                        time = events.peek()?.0 .0;
                        while let Some(&Reverse((finish, node))) = events.peek() {
                            if finish != time {
                                break;
                            }
                            events.pop();
                            idle |= 1u64 << self.machine[node];
                            if !self.terminal[node] {
                                push(node + 1, &mut queues, &mut ready);
                            }
                        }
                    }
                    let schedule = self
                        .offsets
                        .windows(2)
                        .map(|pair| {
                            (pair[0]..pair[1])
                                .map(|v| (self.machine[v], starts[v]))
                                .collect()
                        })
                        .collect();
                    Some((schedule, makespan))
                }
            }
        }

        mod ready_jobs {
            // Index ready jobs by eligible machine. Only a completion releases a new
            // operation, and dispatch removes its job from every eligible machine.
            use super::{better_candidate, Candidate, DispatchRule};
            use rand::{rngs::SmallRng, seq::SliceRandom, Rng};
            use std::cmp::Ordering;
            use tig_challenges::job_scheduling::Challenge;

            pub(super) struct Routes {
                products: Vec<Vec<Operation>>,
                fixed: bool,
            }

            struct Operation {
                machines: Vec<(usize, u32)>,
                time_on: Vec<u32>,
            }

            impl Routes {
                pub(super) fn from_challenge(challenge: &Challenge) -> Option<Self> {
                    if challenge.num_jobs > u64::BITS as usize {
                        return None;
                    }
                    let mut fixed = true;
                    let mut products = Vec::with_capacity(challenge.product_processing_times.len());
                    for ops in &challenge.product_processing_times {
                        let mut route = Vec::with_capacity(ops.len());
                        for machines in ops {
                            if machines.is_empty() || machines.values().any(|&duration| duration == 0) {
                                return None;
                            }
                            fixed &= machines.len() == 1;
                            let mut time_on = vec![0; challenge.num_machines];
                            let mut alternatives = Vec::with_capacity(machines.len());
                            for (&machine, &duration) in machines {
                                time_on[machine] = duration;
                                alternatives.push((machine, duration));
                            }
                            route.push(Operation {
                                machines: alternatives,
                                time_on,
                            });
                        }
                        products.push(route);
                    }
                    Some(Self { products, fixed })
                }

                pub(super) fn dispatch(
                    &self,
                    machine_count: usize,
                    jobs: &[usize],
                    work: &[Vec<f64>],
                    total_work: &[f64],
                    rule: DispatchRule,
                    mut random: Option<(usize, &mut SmallRng)>,
                ) -> (Vec<Vec<(usize, u32)>>, u32) {
                    let mut ready = vec![0u64; machine_count];
                    let mut next = vec![0usize; jobs.len()];
                    let mut work_left = total_work.to_vec();
                    let mut schedule = Vec::with_capacity(jobs.len());
                    let mut remaining = 0;
                    for (j, &product) in jobs.iter().enumerate() {
                        let route = &self.products[product];
                        remaining += route.len();
                        schedule.push(Vec::with_capacity(route.len()));
                        if let Some(op) = route.first() {
                            for &(machine, _) in &op.machines {
                                ready[machine] |= 1 << j;
                            }
                        }
                    }

                    let mut available = Vec::with_capacity(machine_count);
                    let mut busy_until = vec![0u32; machine_count];
                    let mut running: Vec<Option<(u32, usize)>> = vec![None; machine_count];
                    let mut candidates = Vec::with_capacity(jobs.len());
                    let mut time = 0;
                    let mut makespan = 0;

                    while remaining > 0 {
                        available.clear();
                        for (m, busy) in running.iter_mut().enumerate() {
                            if let Some((finish, job)) = *busy {
                                if finish > time {
                                    continue;
                                }
                                if let Some(op) = self.products[jobs[job]].get(next[job]) {
                                    for &(machine, _) in &op.machines {
                                        ready[machine] |= 1 << job;
                                    }
                                }
                                *busy = None;
                            }
                            available.push(m);
                        }
                        // Include idle machines in the shuffle to reproduce TIG's RNG stream.
                        if let Some((_, rng)) = random.as_mut() {
                            available.shuffle(rng);
                        }
                        for &machine in &available {
                            let mut bits = ready[machine];
                            if bits == 0 {
                                continue;
                            }
                            let mut best = None;
                            candidates.clear();
                            while bits != 0 {
                                let job = bits.trailing_zeros() as usize;
                                bits &= bits - 1;
                                let route = &self.products[jobs[job]];
                                let op = &route[next[job]];
                                let duration = op.time_on[machine];
                                if !self.fixed
                                    && op.machines.iter().any(|&(other, length)| {
                                        time.max(busy_until[other]) + length < time + duration
                                    })
                                {
                                    continue;
                                }
                                let priority = match rule {
                                    DispatchRule::MostWorkRemaining => work_left[job],
                                    DispatchRule::MostOpsRemaining => (route.len() - next[job]) as f64,
                                    DispatchRule::LeastFlexibility => -(op.machines.len() as f64),
                                    DispatchRule::ShortestProcTime => -(duration as f64),
                                    DispatchRule::LongestProcTime => duration as f64,
                                };
                                let cand = Candidate {
                                    job,
                                    priority,
                                    machine_end: time + duration,
                                    proc_time: duration,
                                    flexibility: op.machines.len(),
                                };
                                if random.is_some() {
                                    candidates.push(cand);
                                } else if best
                                    .as_ref()
                                    .map_or(true, |b| better_candidate(&cand, b, 1e-9))
                                {
                                    best = Some(cand);
                                }
                            }
                            let choice = if let Some((k, rng)) = random.as_mut() {
                                if candidates.is_empty() {
                                    continue;
                                }
                                candidates.sort_unstable_by(|a, b| {
                                    b.priority
                                        .partial_cmp(&a.priority)
                                        .unwrap_or(Ordering::Equal)
                                        .then(a.proc_time.cmp(&b.proc_time))
                                        .then(a.flexibility.cmp(&b.flexibility))
                                        .then(a.job.cmp(&b.job))
                                });
                                candidates[rng.gen_range(0..candidates.len().min(*k))]
                            } else {
                                let Some(choice) = best else { continue };
                                choice
                            };
                            let job = choice.job;
                            let op = &self.products[jobs[job]][next[job]];
                            for &(eligible, _) in &op.machines {
                                ready[eligible] &= !(1u64 << job);
                            }
                            busy_until[machine] = choice.machine_end;
                            schedule[job].push((machine, time));
                            work_left[job] = (work_left[job] - work[jobs[job]][next[job]]).max(0.);
                            next[job] += 1;
                            running[machine] = Some((choice.machine_end, job));
                            makespan = makespan.max(choice.machine_end);
                            remaining -= 1;
                        }
                        if remaining > 0 {
                            time = running.iter().flatten().map(|&(end, _)| end).min().unwrap();
                        }
                    }
                    (schedule, makespan)
                }
            }
        }
    };
}
define_reference_dispatch!();
use anyhow::{anyhow, Result};
use rand::seq::SliceRandom;
use rand::{rngs::SmallRng, Rng, SeedableRng};
use std::cmp::Ordering;
use std::collections::HashMap;
use tig_challenges::job_scheduling::{Challenge, Solution};

const WORK_MIN_WEIGHT: f64 = 0.3;
// The verifier's scoring reference extends the greedy gate's first ten seeded restarts.
const GREEDY_RESTARTS: usize = 10;
const SCORING_RESTARTS: usize = 200;

fn average_processing_time(operation: &HashMap<usize, u32>) -> f64 {
    if operation.is_empty() {
        return 0.0;
    }
    let sum: u32 = operation.values().sum();
    sum as f64 / operation.len() as f64
}

fn min_processing_time(operation: &HashMap<usize, u32>) -> f64 {
    operation.values().copied().min().unwrap_or(0) as f64
}

fn earliest_end_time(
    time: u32,
    machine_available_time: &[u32],
    operation: &HashMap<usize, u32>,
) -> u32 {
    let mut earliest_end = u32::MAX;
    for (&machine_id, &proc_time) in operation.iter() {
        let start = time.max(machine_available_time[machine_id]);
        let end = start + proc_time;
        if end < earliest_end {
            earliest_end = end;
        }
    }
    earliest_end
}

#[derive(Clone, Copy)]
enum DispatchRule {
    MostWorkRemaining,
    MostOpsRemaining,
    LeastFlexibility,
    ShortestProcTime,
    LongestProcTime,
}

#[derive(Clone, Copy)]
struct Candidate {
    job: usize,
    priority: f64,
    machine_end: u32,
    proc_time: u32,
    flexibility: usize,
}

fn better_candidate(candidate: &Candidate, best: &Candidate, eps: f64) -> bool {
    if candidate.priority > best.priority + eps {
        return true;
    }
    if (candidate.priority - best.priority).abs() <= eps {
        if candidate.machine_end < best.machine_end {
            return true;
        }
        if candidate.machine_end == best.machine_end {
            if candidate.proc_time < best.proc_time {
                return true;
            }
            if candidate.proc_time == best.proc_time {
                if candidate.flexibility < best.flexibility {
                    return true;
                }
                if candidate.flexibility == best.flexibility && candidate.job < best.job {
                    return true;
                }
            }
        }
    }
    false
}

fn run_dispatch_rule(
    challenge: &Challenge,
    job_products: &[usize],
    product_work_times: &[Vec<f64>],
    job_ops_len: &[usize],
    job_total_work: &[f64],
    rule: DispatchRule,
    mut random_top_k: Option<(usize, &mut SmallRng)>,
    routes: Option<&ready_jobs::Routes>,
) -> Result<(Vec<Vec<(usize, u32)>>, u32)> {
    if let Some(routes) = routes {
        return Ok(routes.dispatch(
            challenge.num_machines,
            job_products,
            product_work_times,
            job_total_work,
            rule,
            random_top_k,
        ));
    }
    let num_jobs = challenge.num_jobs;
    let num_machines = challenge.num_machines;

    let mut job_next_op_idx = vec![0usize; num_jobs];
    let mut job_ready_time = vec![0u32; num_jobs];
    let mut machine_available_time = vec![0u32; num_machines];
    let mut job_schedule = job_ops_len
        .iter()
        .map(|&ops_len| Vec::with_capacity(ops_len))
        .collect::<Vec<_>>();
    let mut job_remaining_work = job_total_work.to_vec();

    let mut remaining_ops = job_ops_len.iter().sum::<usize>();
    let mut time = 0u32;
    let eps = 1e-9_f64;
    let mut candidates: Vec<Candidate> = Vec::new();

    while remaining_ops > 0 {
        let mut available_machines = (0..num_machines)
            .filter(|&m| machine_available_time[m] <= time)
            .collect::<Vec<usize>>();
        if let Some((_, ref mut rng)) = random_top_k {
            available_machines.shuffle(*rng);
        }

        let mut scheduled_any = false;
        for &machine in available_machines.iter() {
            let mut best_candidate: Option<Candidate> = None;
            candidates.clear();
            for job in 0..num_jobs {
                if job_next_op_idx[job] >= job_ops_len[job] {
                    continue;
                }
                if job_ready_time[job] > time {
                    continue;
                }
                let product = job_products[job];
                let op_idx = job_next_op_idx[job];
                let op_times = &challenge.product_processing_times[product][op_idx];
                let proc_time = match op_times.get(&machine) {
                    Some(&value) => value,
                    None => continue,
                };
                let earliest_end = earliest_end_time(time, &machine_available_time, op_times);
                let machine_end = time.max(machine_available_time[machine]) + proc_time;
                if machine_end != earliest_end {
                    continue;
                }
                let flexibility = op_times.len();
                let priority = match rule {
                    DispatchRule::MostWorkRemaining => job_remaining_work[job],
                    DispatchRule::MostOpsRemaining => {
                        (job_ops_len[job] - job_next_op_idx[job]) as f64
                    }
                    DispatchRule::LeastFlexibility => -(flexibility as f64),
                    DispatchRule::ShortestProcTime => -(proc_time as f64),
                    DispatchRule::LongestProcTime => proc_time as f64,
                };
                let candidate = Candidate {
                    job,
                    priority,
                    machine_end,
                    proc_time,
                    flexibility,
                };
                if random_top_k.is_some() {
                    candidates.push(candidate);
                } else if best_candidate
                    .as_ref()
                    .map_or(true, |best| better_candidate(&candidate, best, eps))
                {
                    best_candidate = Some(candidate);
                }
            }
            if let Some((top_k, ref mut rng)) = random_top_k {
                if !candidates.is_empty() {
                    candidates.sort_by(|a, b| {
                        let ord = b
                            .priority
                            .partial_cmp(&a.priority)
                            .unwrap_or(Ordering::Equal);
                        if ord != Ordering::Equal {
                            return ord;
                        }
                        let ord = a.machine_end.cmp(&b.machine_end);
                        if ord != Ordering::Equal {
                            return ord;
                        }
                        let ord = a.proc_time.cmp(&b.proc_time);
                        if ord != Ordering::Equal {
                            return ord;
                        }
                        let ord = a.flexibility.cmp(&b.flexibility);
                        if ord != Ordering::Equal {
                            return ord;
                        }
                        a.job.cmp(&b.job)
                    });
                    let k = top_k.min(candidates.len());
                    let pick = rng.gen_range(0..k);
                    best_candidate = Some(candidates[pick]);
                }
            }

            if let Some(candidate) = best_candidate {
                let job = candidate.job;
                let product = job_products[job];
                let op_idx = job_next_op_idx[job];
                let proc_time = candidate.proc_time;
                let start_time = time.max(machine_available_time[machine]);
                let end_time = start_time + proc_time;
                job_schedule[job].push((machine, start_time));
                job_next_op_idx[job] += 1;
                job_ready_time[job] = end_time;
                machine_available_time[machine] = end_time;
                job_remaining_work[job] -= product_work_times[product][op_idx];
                if job_remaining_work[job] < 0.0 {
                    job_remaining_work[job] = 0.0;
                }
                remaining_ops -= 1;
                scheduled_any = true;
            }
        }

        if remaining_ops == 0 {
            break;
        }

        let mut next_time: Option<u32> = None;
        for &t in machine_available_time.iter() {
            if t > time {
                next_time = Some(next_time.map_or(t, |best| best.min(t)));
            }
        }
        for job in 0..num_jobs {
            if job_next_op_idx[job] < job_ops_len[job] && job_ready_time[job] > time {
                let t = job_ready_time[job];
                next_time = Some(next_time.map_or(t, |best| best.min(t)));
            }
        }
        time = next_time.ok_or_else(|| {
            if scheduled_any {
                anyhow!("No next event time found while operations remain unscheduled")
            } else {
                anyhow!("No schedulable operations remain; dispatching rules stalled")
            }
        })?;
    }

    let makespan = job_ready_time.iter().copied().max().unwrap_or(0);
    Ok((job_schedule, makespan))
}

pub(crate) fn greedy_baseline(challenge: &Challenge) -> Result<Solution> {
    fixed_baseline(challenge, GREEDY_RESTARTS, 0)
}

pub(super) fn scoring_baseline(challenge: &Challenge) -> Result<Solution> {
    baseline(challenge, SCORING_RESTARTS, 2, None)
}

pub(super) fn flow_scoring_baseline(challenge: &Challenge) -> Result<Solution> {
    fixed_baseline(challenge, SCORING_RESTARTS, 2)
}

fn fixed_baseline(challenge: &Challenge, restarts: usize, refine: usize) -> Result<Solution> {
    // A job using a machine has at least this much processing left after
    // its last visit. Combining that tail with mandatory machine work is a
    // lower bound even before the rest of a dispatch restart is simulated.
    let mut work = vec![0u32; challenge.num_machines];
    let mut tail = vec![u32::MAX; challenge.num_machines];
    for (ops, &count) in challenge
        .product_processing_times
        .iter()
        .zip(&challenge.jobs_per_product)
    {
        let mut suffix = 0u32;
        for op in ops.iter().rev() {
            if op.len() != 1 {
                return baseline(challenge, restarts, refine, None);
            }
            let (&m, &t) = op.iter().next().unwrap();
            let Some(total) = u32::try_from(count)
                .ok()
                .and_then(|n| t.checked_mul(n))
                .and_then(|load| work[m].checked_add(load))
            else {
                return baseline(challenge, restarts, refine, None);
            };
            work[m] = total;
            tail[m] = tail[m].min(suffix);
            suffix = suffix.saturating_add(t);
        }
    }
    for (w, tail) in work.iter_mut().zip(tail) {
        if *w > 0 {
            *w = w.saturating_add(tail);
        }
    }
    baseline(challenge, restarts, refine, Some(&work))
}

fn baseline(
    challenge: &Challenge,
    restarts: usize,
    refine_best: usize,
    workload: Option<&[u32]>,
) -> Result<Solution> {
    let num_jobs = challenge.num_jobs;
    let mut job_products = Vec::with_capacity(num_jobs);
    for (product, count) in challenge.jobs_per_product.iter().enumerate() {
        for _ in 0..*count {
            job_products.push(product);
        }
    }
    if job_products.len() != num_jobs {
        return Err(anyhow!(
            "Job count mismatch. Expected {}, got {}",
            num_jobs,
            job_products.len()
        ));
    }

    let mut product_work_times = Vec::with_capacity(challenge.product_processing_times.len());
    for product_ops in challenge.product_processing_times.iter() {
        let mut work_ops = Vec::with_capacity(product_ops.len());
        for op in product_ops.iter() {
            let avg = average_processing_time(op);
            let min = min_processing_time(op);
            work_ops.push(avg * (1.0 - WORK_MIN_WEIGHT) + min * WORK_MIN_WEIGHT);
        }
        product_work_times.push(work_ops);
    }

    let mut job_ops_len = Vec::with_capacity(num_jobs);
    let mut job_total_work: Vec<f64> = Vec::with_capacity(num_jobs);
    for &product in job_products.iter() {
        let work_ops = &product_work_times[product];
        job_ops_len.push(work_ops.len());
        job_total_work.push(work_ops.iter().sum());
    }

    let rules = [
        DispatchRule::MostWorkRemaining,
        DispatchRule::MostOpsRemaining,
        DispatchRule::LeastFlexibility,
        DispatchRule::ShortestProcTime,
        DispatchRule::LongestProcTime,
    ];

    let routes = ready_jobs::Routes::from_challenge(challenge);
    let mut best: Option<(Vec<Vec<(usize, u32)>>, u32)> = None;
    for rule in rules.iter().copied() {
        let result = run_dispatch_rule(
            challenge,
            &job_products,
            &product_work_times,
            &job_ops_len,
            &job_total_work,
            rule,
            None,
            routes.as_ref(),
        )?;
        if best.as_ref().map_or(true, |b| result.1 < b.1) {
            best = Some(result);
        }
    }
    let mut best = best.ok_or_else(|| anyhow!("No valid schedule produced"))?;

    let fixed = workload.and_then(|_| {
        flow_reference::FixedDispatch::new(
            challenge,
            &job_products,
            &product_work_times,
            &job_total_work,
        )
    });
    let dispatch = |rule, k, seed, cutoff| {
        let mut rng = SmallRng::seed_from_u64(seed);
        if let (Some(fixed), Some(work)) = (&fixed, workload) {
            return Ok(fixed.run(rule, k, &mut rng, work, cutoff));
        }
        run_dispatch_rule(
            challenge,
            &job_products,
            &product_work_times,
            &job_ops_len,
            &job_total_work,
            rule,
            Some((k, &mut rng)),
            routes.as_ref(),
        )
        .map(Some)
    };
    let mut rng = SmallRng::from_seed(challenge.seed);
    let mut top_restarts: Vec<(u32, DispatchRule, usize, u64)> = Vec::new();
    for _ in 0..restarts {
        let seed = rng.r#gen::<u64>();
        let rule = rules[rng.gen_range(0..rules.len())];
        let k = rng.gen_range(2..=5);
        // The second-best restart determines which refinements TIG runs.
        // Ties with an earlier retained restart cannot displace it.
        let cutoff = if refine_best == 0 {
            best.1
        } else if top_restarts.len() == refine_best {
            top_restarts.last().unwrap().0
        } else {
            u32::MAX
        };
        let Some(result) = dispatch(rule, k, seed, cutoff)? else {
            continue;
        };
        if refine_best > 0 {
            top_restarts.push((result.1, rule, k, seed));
            // TIG preserves discovery order when restart makespans tie.
            top_restarts.sort_by_key(|restart| restart.0);
            top_restarts.truncate(refine_best);
        }
        if result.1 < best.1 {
            best = result;
        }
    }

    for (_, rule, k, seed) in top_restarts {
        for (attempt, local_k) in [k, k - 1, k + 1, k].into_iter().enumerate() {
            let Some(result) = dispatch(
                rule,
                local_k.max(2),
                seed.wrapping_add(1 + attempt as u64),
                best.1,
            )?
            else {
                continue;
            };
            if result.1 < best.1 {
                best = result;
            }
        }
    }

    Ok(Solution {
        job_schedule: best.0,
    })
}
