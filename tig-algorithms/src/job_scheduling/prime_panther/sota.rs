use tig_challenges::job_scheduling::{Challenge, Solution};
use anyhow::{anyhow, Result};
use rand::seq::SliceRandom;
use rand::{rngs::SmallRng, Rng, SeedableRng};
use std::cmp::Ordering;

pub fn sota_makespan(challenge: &Challenge) -> Option<u32> {
    let best = solve_challenge_with_params(challenge, 200, 2, 4).ok()?;
    super::checked_makespan(
        challenge,
        &Solution {
            job_schedule: best.job_schedule,
        },
    )
    .ok()
}

pub fn sota_upper(challenge: &Challenge) -> Option<u32> {
    let best = solve_challenge_with_params(challenge, 0, 0, 0).ok()?;
    super::checked_makespan(
        challenge,
        &Solution {
            job_schedule: best.job_schedule,
        },
    )
    .ok()
}

const WORK_MIN_WEIGHT: f64 = 0.3;

struct OperationTimes {
    times: Vec<Option<u32>>,
    machines: Vec<usize>,
}

fn earliest_end_time(time: u32, machine_available_time: &[u32], operation: &OperationTimes) -> u32 {
    let mut earliest_end = u32::MAX;
    for &machine_id in &operation.machines {
        let start = time.max(machine_available_time[machine_id]);
        let proc_time = operation.times[machine_id].unwrap();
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

struct DispatchBuffers {
    job_next_op_idx: Vec<usize>,
    job_ready_time: Vec<u32>,
    machine_available_time: Vec<u32>,
    job_remaining_work: Vec<f64>,
    available_machines: Vec<usize>,
    ready_jobs: Vec<usize>,
    candidates: Vec<Candidate>,
}

struct ScheduleResult {
    job_schedule: Vec<Vec<(usize, u32)>>,
    makespan: u32,
}

struct RestartResult {
    makespan: u32,
    rule: DispatchRule,
    random_top_k: usize,
    seed: u64,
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
    product_times: &[Vec<OperationTimes>],
    job_products: &[usize],
    product_work_times: &[Vec<f64>],
    job_ops_len: &[usize],
    job_total_work: &[f64],
    rule: DispatchRule,
    random_top_k: Option<usize>,
    rng: Option<&mut SmallRng>,
    buffers: &mut DispatchBuffers,
) -> Result<ScheduleResult> {
    let num_jobs = challenge.num_jobs;
    let num_machines = challenge.num_machines;

    let DispatchBuffers {
        job_next_op_idx,
        job_ready_time,
        machine_available_time,
        job_remaining_work,
        available_machines,
        ready_jobs,
        candidates,
    } = buffers;
    job_next_op_idx.fill(0);
    job_ready_time.fill(0);
    machine_available_time.fill(0);
    let mut job_schedule = job_ops_len
        .iter()
        .map(|&ops_len| Vec::with_capacity(ops_len))
        .collect::<Vec<_>>();
    job_remaining_work.copy_from_slice(job_total_work);

    let mut remaining_ops = job_ops_len.iter().sum::<usize>();
    let mut time = 0u32;
    let eps = 1e-9_f64;
    let random_top_k = random_top_k.unwrap_or(0);
    let mut rng = rng;
    let use_random = random_top_k > 1 && rng.is_some();

    while remaining_ops > 0 {
        ready_jobs.clear();
        ready_jobs.extend(
            (0..num_jobs).filter(|&job| {
                job_next_op_idx[job] < job_ops_len[job] && job_ready_time[job] <= time
            }),
        );
        available_machines.clear();
        available_machines.extend((0..num_machines).filter(|&m| machine_available_time[m] <= time));
        if use_random {
            available_machines.shuffle(rng.as_mut().unwrap());
        }

        let mut scheduled_any = false;
        for &machine in available_machines.iter() {
            let mut best_candidate: Option<Candidate> = None;

            if use_random {
                candidates.clear();

                for &job in ready_jobs.iter() {
                    if job_next_op_idx[job] >= job_ops_len[job] {
                        continue;
                    }
                    if job_ready_time[job] > time {
                        continue;
                    }

                    let product = job_products[job];
                    let op_idx = job_next_op_idx[job];
                    let op_times = &product_times[product][op_idx];
                    let proc_time = match op_times.times[machine] {
                        Some(value) => value,
                        None => continue,
                    };

                    let earliest_end = earliest_end_time(time, machine_available_time, op_times);
                    let machine_end = time.max(machine_available_time[machine]) + proc_time;
                    if machine_end != earliest_end {
                        continue;
                    }

                    let flexibility = op_times.machines.len();
                    let priority = match rule {
                        DispatchRule::MostWorkRemaining => job_remaining_work[job],
                        DispatchRule::MostOpsRemaining => {
                            (job_ops_len[job] - job_next_op_idx[job]) as f64
                        }
                        DispatchRule::LeastFlexibility => -(flexibility as f64),
                        DispatchRule::ShortestProcTime => -(proc_time as f64),
                        DispatchRule::LongestProcTime => proc_time as f64,
                    };

                    candidates.push(Candidate {
                        job,
                        priority,
                        machine_end,
                        proc_time,
                        flexibility,
                    });
                }

                if !candidates.is_empty() {
                    let compare = |a: &Candidate, b: &Candidate| {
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
                    };
                    let k = random_top_k.min(candidates.len());
                    if k < candidates.len() {
                        candidates.select_nth_unstable_by(k, compare);
                    }
                    candidates[..k].sort_unstable_by(compare);
                    let pick = rng.as_mut().unwrap().gen_range(0..k);
                    best_candidate = Some(candidates[pick]);
                }
            } else {
                for &job in ready_jobs.iter() {
                    if job_next_op_idx[job] >= job_ops_len[job] {
                        continue;
                    }
                    if job_ready_time[job] > time {
                        continue;
                    }

                    let product = job_products[job];
                    let op_idx = job_next_op_idx[job];
                    let op_times = &product_times[product][op_idx];
                    let proc_time = match op_times.times[machine] {
                        Some(value) => value,
                        None => continue,
                    };

                    let earliest_end = earliest_end_time(time, machine_available_time, op_times);
                    let machine_end = time.max(machine_available_time[machine]) + proc_time;
                    if machine_end != earliest_end {
                        continue;
                    }

                    let flexibility = op_times.machines.len();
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

                    if best_candidate
                        .as_ref()
                        .map_or(true, |best| better_candidate(&candidate, best, eps))
                    {
                        best_candidate = Some(candidate);
                    }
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
    Ok(ScheduleResult {
        job_schedule,
        makespan,
    })
}

fn solve_challenge_with_params(
    challenge: &Challenge,
    random_restarts: usize,
    top_k: usize,
    local_search_tries: usize,
) -> Result<ScheduleResult> {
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
    let mut product_times = Vec::with_capacity(challenge.product_processing_times.len());
    for product_ops in challenge.product_processing_times.iter() {
        let mut work_ops = Vec::with_capacity(product_ops.len());
        let mut operation_times = Vec::with_capacity(product_ops.len());
        for op in product_ops.iter() {
            let row = super::processing_row(op, challenge.num_machines)?;
            let machines: Vec<_> = row
                .iter()
                .enumerate()
                .filter_map(|(m, t)| t.map(|_| m))
                .collect();
            let sum: u32 = row.iter().flatten().sum();
            let avg = if machines.is_empty() {
                0.0
            } else {
                sum as f64 / machines.len() as f64
            };
            let min = row.iter().flatten().copied().min().unwrap_or(0) as f64;
            let work = avg * (1.0 - WORK_MIN_WEIGHT) + min * WORK_MIN_WEIGHT;
            work_ops.push(work);
            operation_times.push(OperationTimes {
                times: row,
                machines,
            });
        }
        product_work_times.push(work_ops);
        product_times.push(operation_times);
    }

    let mut job_ops_len = Vec::with_capacity(num_jobs);
    let mut job_total_work: Vec<f64> = Vec::with_capacity(num_jobs);
    for &product in job_products.iter() {
        let work_ops = &product_work_times[product];
        job_ops_len.push(work_ops.len());
        job_total_work.push(work_ops.iter().sum());
    }

    let mut buffers = DispatchBuffers {
        job_next_op_idx: vec![0; num_jobs],
        job_ready_time: vec![0; num_jobs],
        machine_available_time: vec![0; challenge.num_machines],
        job_remaining_work: vec![0.0; num_jobs],
        available_machines: Vec::with_capacity(challenge.num_machines),
        ready_jobs: Vec::with_capacity(num_jobs),
        candidates: Vec::with_capacity(num_jobs),
    };

    let rules = [
        DispatchRule::MostWorkRemaining,
        DispatchRule::MostOpsRemaining,
        DispatchRule::LeastFlexibility,
        DispatchRule::ShortestProcTime,
        DispatchRule::LongestProcTime,
    ];

    let mut best_result: Option<ScheduleResult> = None;
    for rule in rules.iter().copied() {
        let result = run_dispatch_rule(
            challenge,
            &product_times,
            &job_products,
            &product_work_times,
            &job_ops_len,
            &job_total_work,
            rule,
            None,
            None,
            &mut buffers,
        )?;
        let is_better = best_result
            .as_ref()
            .map_or(true, |best| result.makespan < best.makespan);
        if is_better {
            best_result = Some(result);
        }
    }

    let mut best_result = best_result.ok_or_else(|| anyhow!("No valid schedule produced"))?;

    let mut top_restarts: Vec<RestartResult> = Vec::new();

    if random_restarts > 0 {
        let mut rng = SmallRng::from_seed(challenge.seed);
        for _ in 1..=random_restarts {
            let seed = rng.r#gen::<u64>();
            let rule = rules[rng.gen_range(0..rules.len())];
            let random_top_k = rng.gen_range(2..=5);
            let mut local_rng = SmallRng::seed_from_u64(seed);
            let result = run_dispatch_rule(
                challenge,
                &product_times,
                &job_products,
                &product_work_times,
                &job_ops_len,
                &job_total_work,
                rule,
                Some(random_top_k),
                Some(&mut local_rng),
                &mut buffers,
            )?;
            let makespan = result.makespan;
            let is_better = makespan < best_result.makespan;
            if is_better {
                best_result = result;
            }

            if top_k > 0 {
                top_restarts.push(RestartResult {
                    makespan,
                    rule,
                    random_top_k,
                    seed,
                });
                top_restarts.sort_by(|a, b| a.makespan.cmp(&b.makespan));
                if top_restarts.len() > top_k {
                    top_restarts.pop();
                }
            }
        }
    }

    if !top_restarts.is_empty() {
        for restart in top_restarts.iter() {
            for attempt in 0..local_search_tries {
                let local_seed = restart.seed.wrapping_add(attempt as u64 + 1);
                let mut local_rng = SmallRng::seed_from_u64(local_seed);
                let local_k = match attempt % 3 {
                    0 => restart.random_top_k,
                    1 => restart.random_top_k.saturating_sub(1),
                    _ => restart.random_top_k.saturating_add(1),
                }
                .max(2);
                let result = run_dispatch_rule(
                    challenge,
                    &product_times,
                    &job_products,
                    &product_work_times,
                    &job_ops_len,
                    &job_total_work,
                    restart.rule,
                    Some(local_k),
                    Some(&mut local_rng),
                    &mut buffers,
                )?;
                if result.makespan < best_result.makespan {
                    best_result = result;
                }
            }
        }
    }

    Ok(best_result)
}

// ---------------------------------------------------------------------------
// Job-shop-only evaluation of the same baseline (used only by the job_shop
// triage; every other caller keeps `sota_makespan` / `sota_upper` above).
//
// With one eligible machine per operation, a ready job is a candidate only for
// the machine of its next operation, and `earliest_end_time` always equals
// `machine_end`. `run_dispatch_rule` still scans every ready job for every free
// machine. The routine below buckets the ready jobs by machine once per event,
// in ascending job order, and visits the free machines in the same (shuffled)
// order with the same RNG draws. It therefore picks the same operation at
// every step and returns the same schedule and makespan, with less work.
// It falls back to the general routine whenever an operation does not have
// exactly one eligible machine or has a zero processing time.
// ---------------------------------------------------------------------------

pub fn sota_makespan_js(challenge: &Challenge) -> Option<u32> {
    let best = match solve_js_with_params(challenge, 200, 2, 4) {
        Some(r) => r.ok()?,
        None => return sota_makespan(challenge),
    };
    super::checked_makespan(
        challenge,
        &Solution {
            job_schedule: best.job_schedule,
        },
    )
    .ok()
}

pub fn sota_upper_js(challenge: &Challenge) -> Option<u32> {
    let best = match solve_js_with_params(challenge, 0, 0, 0) {
        Some(r) => r.ok()?,
        None => return sota_upper(challenge),
    };
    super::checked_makespan(
        challenge,
        &Solution {
            job_schedule: best.job_schedule,
        },
    )
    .ok()
}

struct JsBuffers {
    job_next_op_idx: Vec<usize>,
    job_ready_time: Vec<u32>,
    machine_available_time: Vec<u32>,
    job_remaining_work: Vec<f64>,
    available_machines: Vec<usize>,
    /// Jobs waiting for each machine (ready, unscheduled, next operation on it),
    /// kept in ascending job order across events.
    bucket: Vec<Vec<usize>>,
    /// Job whose operation last started on each machine (`usize::MAX` if none).
    machine_job: Vec<usize>,
    /// Machines whose availability equals the next event time.
    finishing: Vec<usize>,
    candidates: Vec<Candidate>,
}

fn js_priority(rule: DispatchRule, remaining_work: f64, ops_left: usize, proc_time: u32) -> f64 {
    match rule {
        DispatchRule::MostWorkRemaining => remaining_work,
        DispatchRule::MostOpsRemaining => ops_left as f64,
        DispatchRule::LeastFlexibility => -1.0,
        DispatchRule::ShortestProcTime => -(proc_time as f64),
        DispatchRule::LongestProcTime => proc_time as f64,
    }
}

/// Event-driven form of `run_dispatch_rule` for a pure job shop (one eligible
/// machine per operation, positive processing times). At every event it builds
/// the same list of free machines, shuffles it with the same RNG draws, and offers
/// each free machine the same candidates in the same (ascending job) order:
/// - a ready job is a candidate only for the machine of its next operation, so
///   the per-machine buckets are exactly the candidate lists; a job scheduled at
///   this event ends after `time`, so it never reappears in the same event;
/// - a job that is not ready is running an operation that ends when its machine
///   becomes free, so the next event time is the earliest machine availability
///   after `time` (the original also scans job ready times, which adds nothing),
///   and the jobs that become ready then are the ones on those machines.
fn run_dispatch_rule_js(
    num_jobs: usize,
    op_machine: &[Vec<usize>],
    op_time: &[Vec<u32>],
    job_products: &[usize],
    product_work_times: &[Vec<f64>],
    job_ops_len: &[usize],
    job_total_work: &[f64],
    rule: DispatchRule,
    random_top_k: Option<usize>,
    rng: Option<&mut SmallRng>,
    buffers: &mut JsBuffers,
) -> Result<ScheduleResult> {
    let num_machines = buffers.machine_available_time.len();
    let JsBuffers {
        job_next_op_idx,
        job_ready_time,
        machine_available_time,
        job_remaining_work,
        available_machines,
        bucket,
        machine_job,
        finishing,
        candidates,
    } = buffers;
    job_next_op_idx.fill(0);
    job_ready_time.fill(0);
    machine_available_time.fill(0);
    machine_job.fill(usize::MAX);
    for b in bucket.iter_mut() {
        b.clear();
    }
    let mut job_schedule = job_ops_len
        .iter()
        .map(|&ops_len| Vec::with_capacity(ops_len))
        .collect::<Vec<_>>();
    job_remaining_work.copy_from_slice(job_total_work);
    for job in 0..num_jobs {
        if job_ops_len[job] > 0 {
            bucket[op_machine[job_products[job]][0]].push(job);
        }
    }

    let mut remaining_ops = job_ops_len.iter().sum::<usize>();
    let mut time = 0u32;
    let eps = 1e-9_f64;
    let random_top_k = random_top_k.unwrap_or(0);
    let mut rng = rng;
    let use_random = random_top_k > 1 && rng.is_some();

    while remaining_ops > 0 {
        available_machines.clear();
        available_machines.extend((0..num_machines).filter(|&m| machine_available_time[m] <= time));
        if use_random {
            available_machines.shuffle(rng.as_mut().unwrap());
        }

        let mut scheduled_any = false;
        for &machine in available_machines.iter() {
            let jobs = &bucket[machine];
            if jobs.is_empty() {
                continue;
            }
            let machine_start = time.max(machine_available_time[machine]);
            let mut best_candidate: Option<Candidate> = None;
            let mut best_pos = 0usize;
            if use_random {
                candidates.clear();
                for &job in jobs.iter() {
                    let op_idx = job_next_op_idx[job];
                    let proc_time = op_time[job_products[job]][op_idx];
                    candidates.push(Candidate {
                        job,
                        priority: js_priority(
                            rule,
                            job_remaining_work[job],
                            job_ops_len[job] - op_idx,
                            proc_time,
                        ),
                        machine_end: machine_start + proc_time,
                        proc_time,
                        flexibility: 1,
                    });
                }
                let compare = |a: &Candidate, b: &Candidate| {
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
                };
                let k = random_top_k.min(candidates.len());
                if k < candidates.len() {
                    candidates.select_nth_unstable_by(k, compare);
                }
                candidates[..k].sort_unstable_by(compare);
                let pick = rng.as_mut().unwrap().gen_range(0..k);
                let chosen = candidates[pick];
                best_pos = jobs.binary_search(&chosen.job).unwrap_or(0);
                best_candidate = Some(chosen);
            } else {
                for (pos, &job) in jobs.iter().enumerate() {
                    let op_idx = job_next_op_idx[job];
                    let proc_time = op_time[job_products[job]][op_idx];
                    let candidate = Candidate {
                        job,
                        priority: js_priority(
                            rule,
                            job_remaining_work[job],
                            job_ops_len[job] - op_idx,
                            proc_time,
                        ),
                        machine_end: machine_start + proc_time,
                        proc_time,
                        flexibility: 1,
                    };
                    if best_candidate
                        .as_ref()
                        .map_or(true, |best| better_candidate(&candidate, best, eps))
                    {
                        best_candidate = Some(candidate);
                        best_pos = pos;
                    }
                }
            }

            if let Some(candidate) = best_candidate {
                let job = candidate.job;
                let product = job_products[job];
                let op_idx = job_next_op_idx[job];
                let end_time = machine_start + candidate.proc_time;

                bucket[machine].remove(best_pos);
                machine_job[machine] = job;
                job_schedule[job].push((machine, machine_start));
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
        finishing.clear();
        for (m, &t) in machine_available_time.iter().enumerate() {
            if t > time {
                match next_time {
                    Some(best) if t > best => {}
                    Some(best) if t == best => finishing.push(m),
                    _ => {
                        next_time = Some(t);
                        finishing.clear();
                        finishing.push(m);
                    }
                }
            }
        }

        time = next_time.ok_or_else(|| {
            if scheduled_any {
                anyhow!("No next event time found while operations remain unscheduled")
            } else {
                anyhow!("No schedulable operations remain; dispatching rules stalled")
            }
        })?;

        for &m in finishing.iter() {
            let job = machine_job[m];
            let op_idx = job_next_op_idx[job];
            if op_idx < job_ops_len[job] {
                let b = &mut bucket[op_machine[job_products[job]][op_idx]];
                let pos = b.partition_point(|&j| j < job);
                b.insert(pos, job);
            }
        }
    }

    let makespan = job_ready_time.iter().copied().max().unwrap_or(0);
    Ok(ScheduleResult {
        job_schedule,
        makespan,
    })
}

/// `None` when the instance is not a pure job shop (the caller then uses the
/// general routine); otherwise the same result as `solve_challenge_with_params`.
fn solve_js_with_params(
    challenge: &Challenge,
    random_restarts: usize,
    top_k: usize,
    local_search_tries: usize,
) -> Option<Result<ScheduleResult>> {
    let num_jobs = challenge.num_jobs;

    let mut job_products = Vec::with_capacity(num_jobs);
    for (product, count) in challenge.jobs_per_product.iter().enumerate() {
        for _ in 0..*count {
            job_products.push(product);
        }
    }
    if job_products.len() != num_jobs {
        return None;
    }

    let mut product_work_times = Vec::with_capacity(challenge.product_processing_times.len());
    let mut op_machine = Vec::with_capacity(challenge.product_processing_times.len());
    let mut op_time = Vec::with_capacity(challenge.product_processing_times.len());
    for product_ops in challenge.product_processing_times.iter() {
        let mut work_ops = Vec::with_capacity(product_ops.len());
        let mut machines_ops = Vec::with_capacity(product_ops.len());
        let mut times_ops = Vec::with_capacity(product_ops.len());
        for op in product_ops.iter() {
            let row = super::processing_row(op, challenge.num_machines).ok()?;
            let mut eligible = row.iter().enumerate().filter_map(|(m, t)| t.map(|t| (m, t)));
            let (machine, t) = eligible.next()?;
            if eligible.next().is_some() || t == 0 {
                return None;
            }
            // Same arithmetic as the general routine with one eligible machine.
            let avg = t as f64 / 1.0;
            let min = t as f64;
            work_ops.push(avg * (1.0 - WORK_MIN_WEIGHT) + min * WORK_MIN_WEIGHT);
            machines_ops.push(machine);
            times_ops.push(t);
        }
        product_work_times.push(work_ops);
        op_machine.push(machines_ops);
        op_time.push(times_ops);
    }

    let mut job_ops_len = Vec::with_capacity(num_jobs);
    let mut job_total_work: Vec<f64> = Vec::with_capacity(num_jobs);
    for &product in job_products.iter() {
        let work_ops = &product_work_times[product];
        job_ops_len.push(work_ops.len());
        job_total_work.push(work_ops.iter().sum());
    }

    let mut buffers = JsBuffers {
        job_next_op_idx: vec![0; num_jobs],
        job_ready_time: vec![0; num_jobs],
        machine_available_time: vec![0; challenge.num_machines],
        job_remaining_work: vec![0.0; num_jobs],
        available_machines: Vec::with_capacity(challenge.num_machines),
        bucket: (0..challenge.num_machines)
            .map(|_| Vec::with_capacity(num_jobs))
            .collect(),
        machine_job: vec![usize::MAX; challenge.num_machines],
        finishing: Vec::with_capacity(challenge.num_machines),
        candidates: Vec::with_capacity(num_jobs),
    };

    let rules = [
        DispatchRule::MostWorkRemaining,
        DispatchRule::MostOpsRemaining,
        DispatchRule::LeastFlexibility,
        DispatchRule::ShortestProcTime,
        DispatchRule::LongestProcTime,
    ];

    let mut run = |rule: DispatchRule,
                   k: Option<usize>,
                   rng: Option<&mut SmallRng>,
                   buffers: &mut JsBuffers|
     -> Result<ScheduleResult> {
        run_dispatch_rule_js(
            num_jobs,
            &op_machine,
            &op_time,
            &job_products,
            &product_work_times,
            &job_ops_len,
            &job_total_work,
            rule,
            k,
            rng,
            buffers,
        )
    };

    let mut best_result: Option<ScheduleResult> = None;
    for rule in rules.iter().copied() {
        let result = match run(rule, None, None, &mut buffers) {
            Ok(r) => r,
            Err(e) => return Some(Err(e)),
        };
        if best_result
            .as_ref()
            .map_or(true, |best| result.makespan < best.makespan)
        {
            best_result = Some(result);
        }
    }
    let mut best_result = match best_result {
        Some(r) => r,
        None => return Some(Err(anyhow!("No valid schedule produced"))),
    };

    let mut top_restarts: Vec<RestartResult> = Vec::new();
    if random_restarts > 0 {
        let mut rng = SmallRng::from_seed(challenge.seed);
        for _ in 1..=random_restarts {
            let seed = rng.r#gen::<u64>();
            let rule = rules[rng.gen_range(0..rules.len())];
            let random_top_k = rng.gen_range(2..=5);
            let mut local_rng = SmallRng::seed_from_u64(seed);
            let result = match run(rule, Some(random_top_k), Some(&mut local_rng), &mut buffers) {
                Ok(r) => r,
                Err(e) => return Some(Err(e)),
            };
            let makespan = result.makespan;
            if makespan < best_result.makespan {
                best_result = result;
            }
            if top_k > 0 {
                top_restarts.push(RestartResult {
                    makespan,
                    rule,
                    random_top_k,
                    seed,
                });
                top_restarts.sort_by(|a, b| a.makespan.cmp(&b.makespan));
                if top_restarts.len() > top_k {
                    top_restarts.pop();
                }
            }
        }
    }

    for restart in top_restarts.iter() {
        for attempt in 0..local_search_tries {
            let local_seed = restart.seed.wrapping_add(attempt as u64 + 1);
            let mut local_rng = SmallRng::seed_from_u64(local_seed);
            let local_k = match attempt % 3 {
                0 => restart.random_top_k,
                1 => restart.random_top_k.saturating_sub(1),
                _ => restart.random_top_k.saturating_add(1),
            }
            .max(2);
            let result = match run(restart.rule, Some(local_k), Some(&mut local_rng), &mut buffers) {
                Ok(r) => r,
                Err(e) => return Some(Err(e)),
            };
            if result.makespan < best_result.makespan {
                best_result = result;
            }
        }
    }
    Some(Ok(best_result))
}

// ---------------------------------------------------------------------------
// hybrid_flow_shop-only evaluation of the same baseline (used only by the
// hybrid_flow_shop triage; every other caller keeps the routines above).
//
// `run_dispatch_rule` rebuilds the ready-job list at every event and, for every
// free machine, scans every ready job and computes its earliest end over all
// of its eligible machines. The routine below keeps, for every machine, the
// ready jobs whose next operation may run on it (ascending job order), visits
// the free machines in the same (shuffled) order with the same RNG draws, and
// tests "this machine gives the earliest end" by stopping at the first eligible
// machine that would end strictly earlier (the same predicate as
// `machine_end == earliest_end`). It offers the same candidates in the same order
// at every step, so it returns the same schedule and makespan with less work.
// It falls back to the general routine whenever an operation has no eligible
// machine or a zero processing time.
// ---------------------------------------------------------------------------

pub fn sota_makespan_hy(challenge: &Challenge) -> Option<u32> {
    let best = match solve_hy_with_params(challenge, 200, 2, 4) {
        Some(r) => r.ok()?,
        None => return sota_makespan(challenge),
    };
    super::checked_makespan(
        challenge,
        &Solution {
            job_schedule: best.job_schedule,
        },
    )
    .ok()
}

pub fn sota_upper_hy(challenge: &Challenge) -> Option<u32> {
    let best = match solve_hy_with_params(challenge, 0, 0, 0) {
        Some(r) => r.ok()?,
        None => return sota_upper(challenge),
    };
    super::checked_makespan(
        challenge,
        &Solution {
            job_schedule: best.job_schedule,
        },
    )
    .ok()
}

struct HyBuffers {
    job_next_op_idx: Vec<usize>,
    job_ready_time: Vec<u32>,
    machine_available_time: Vec<u32>,
    job_remaining_work: Vec<f64>,
    available_machines: Vec<usize>,
    /// Ready, unscheduled jobs whose next operation may run on each machine,
    /// kept in ascending job order across events.
    bucket: Vec<Vec<usize>>,
    /// Job whose operation last started on each machine (`usize::MAX` if none).
    machine_job: Vec<usize>,
    /// Machines whose availability equals the next event time.
    finishing: Vec<usize>,
    candidates: Vec<Candidate>,
}

/// Operation tables shared by every dispatch run (index `op_base[product] + op_idx`).
struct HyOps {
    op_base: Vec<usize>,
    /// Eligible machines with their processing time, ascending machine order.
    elig: Vec<Vec<(usize, u32)>>,
    /// Processing time per machine (`None` if not eligible).
    row: Vec<Vec<Option<u32>>>,
}

/// Event-driven form of `run_dispatch_rule` for instances whose processing times
/// are all positive. At every event it builds the same list of free machines,
/// shuffles it with the same RNG draws, and offers each free machine the same
/// candidates in the same (ascending job) order:
/// - a ready job can be a candidate on a machine only if its next operation is
///   eligible there, so the per-machine buckets hold every job the original scan
///   could accept, in the same order; the earliest-end test is the same predicate;
/// - a job scheduled at this event ends after `time`, so it never reappears in
///   the same event (it leaves every bucket);
/// - a job that is not ready is running an operation that ends when its machine
///   becomes free, so the next event time is the earliest machine availability
///   after `time` (the original also scans job ready times, which adds nothing),
///   and the jobs that become ready then are the ones on those machines.
fn run_dispatch_rule_hy(
    num_jobs: usize,
    ops: &HyOps,
    job_products: &[usize],
    product_work_times: &[Vec<f64>],
    job_ops_len: &[usize],
    job_total_work: &[f64],
    rule: DispatchRule,
    random_top_k: Option<usize>,
    rng: Option<&mut SmallRng>,
    buffers: &mut HyBuffers,
) -> Result<ScheduleResult> {
    let num_machines = buffers.machine_available_time.len();
    let HyBuffers {
        job_next_op_idx,
        job_ready_time,
        machine_available_time,
        job_remaining_work,
        available_machines,
        bucket,
        machine_job,
        finishing,
        candidates,
    } = buffers;
    job_next_op_idx.fill(0);
    job_ready_time.fill(0);
    machine_available_time.fill(0);
    machine_job.fill(usize::MAX);
    for b in bucket.iter_mut() {
        b.clear();
    }
    let mut job_schedule = job_ops_len
        .iter()
        .map(|&ops_len| Vec::with_capacity(ops_len))
        .collect::<Vec<_>>();
    job_remaining_work.copy_from_slice(job_total_work);
    for job in 0..num_jobs {
        if job_ops_len[job] > 0 {
            for &(m, _) in ops.elig[ops.op_base[job_products[job]]].iter() {
                bucket[m].push(job);
            }
        }
    }

    let mut remaining_ops = job_ops_len.iter().sum::<usize>();
    let mut time = 0u32;
    let eps = 1e-9_f64;
    let random_top_k = random_top_k.unwrap_or(0);
    let mut rng = rng;
    let use_random = random_top_k > 1 && rng.is_some();

    while remaining_ops > 0 {
        available_machines.clear();
        available_machines.extend((0..num_machines).filter(|&m| machine_available_time[m] <= time));
        if use_random {
            available_machines.shuffle(rng.as_mut().unwrap());
        }

        let mut scheduled_any = false;
        for &machine in available_machines.iter() {
            if bucket[machine].is_empty() {
                continue;
            }
            let machine_start = time.max(machine_available_time[machine]);
            let mut best_candidate: Option<Candidate> = None;
            candidates.clear();
            for &job in bucket[machine].iter() {
                let op_idx = job_next_op_idx[job];
                let op = ops.op_base[job_products[job]] + op_idx;
                let proc_time = match ops.row[op][machine] {
                    Some(value) => value,
                    None => continue,
                };
                let machine_end = machine_start + proc_time;
                let elig = &ops.elig[op];
                let mut earliest = true;
                for &(m2, p2) in elig.iter() {
                    if time.max(machine_available_time[m2]) + p2 < machine_end {
                        earliest = false;
                        break;
                    }
                }
                if !earliest {
                    continue;
                }
                let flexibility = elig.len();
                let priority = match rule {
                    DispatchRule::MostWorkRemaining => job_remaining_work[job],
                    DispatchRule::MostOpsRemaining => (job_ops_len[job] - op_idx) as f64,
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
                if use_random {
                    candidates.push(candidate);
                } else if best_candidate
                    .as_ref()
                    .map_or(true, |best| better_candidate(&candidate, best, eps))
                {
                    best_candidate = Some(candidate);
                }
            }
            if use_random && !candidates.is_empty() {
                let compare = |a: &Candidate, b: &Candidate| {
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
                };
                let k = random_top_k.min(candidates.len());
                if k < candidates.len() {
                    candidates.select_nth_unstable_by(k, compare);
                }
                candidates[..k].sort_unstable_by(compare);
                let pick = rng.as_mut().unwrap().gen_range(0..k);
                best_candidate = Some(candidates[pick]);
            }

            if let Some(candidate) = best_candidate {
                let job = candidate.job;
                let product = job_products[job];
                let op_idx = job_next_op_idx[job];
                let end_time = machine_start + candidate.proc_time;

                for &(m, _) in ops.elig[ops.op_base[product] + op_idx].iter() {
                    let b = &mut bucket[m];
                    if let Ok(pos) = b.binary_search(&job) {
                        b.remove(pos);
                    }
                }
                machine_job[machine] = job;
                job_schedule[job].push((machine, machine_start));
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
        finishing.clear();
        for (m, &t) in machine_available_time.iter().enumerate() {
            if t > time {
                match next_time {
                    Some(best) if t > best => {}
                    Some(best) if t == best => finishing.push(m),
                    _ => {
                        next_time = Some(t);
                        finishing.clear();
                        finishing.push(m);
                    }
                }
            }
        }

        time = next_time.ok_or_else(|| {
            if scheduled_any {
                anyhow!("No next event time found while operations remain unscheduled")
            } else {
                anyhow!("No schedulable operations remain; dispatching rules stalled")
            }
        })?;

        for &m in finishing.iter() {
            let job = machine_job[m];
            let op_idx = job_next_op_idx[job];
            if op_idx < job_ops_len[job] {
                for &(m2, _) in ops.elig[ops.op_base[job_products[job]] + op_idx].iter() {
                    let b = &mut bucket[m2];
                    let pos = b.partition_point(|&j| j < job);
                    b.insert(pos, job);
                }
            }
        }
    }

    let makespan = job_ready_time.iter().copied().max().unwrap_or(0);
    Ok(ScheduleResult {
        job_schedule,
        makespan,
    })
}

/// `None` when some operation has no eligible machine or a zero processing time
/// (the caller then uses the general routine); otherwise the same result as
/// `solve_challenge_with_params`.
fn solve_hy_with_params(
    challenge: &Challenge,
    random_restarts: usize,
    top_k: usize,
    local_search_tries: usize,
) -> Option<Result<ScheduleResult>> {
    let num_jobs = challenge.num_jobs;

    let mut job_products = Vec::with_capacity(num_jobs);
    for (product, count) in challenge.jobs_per_product.iter().enumerate() {
        for _ in 0..*count {
            job_products.push(product);
        }
    }
    if job_products.len() != num_jobs {
        return None;
    }

    let mut product_work_times = Vec::with_capacity(challenge.product_processing_times.len());
    let mut ops = HyOps {
        op_base: Vec::with_capacity(challenge.product_processing_times.len()),
        elig: Vec::new(),
        row: Vec::new(),
    };
    for product_ops in challenge.product_processing_times.iter() {
        ops.op_base.push(ops.elig.len());
        let mut work_ops = Vec::with_capacity(product_ops.len());
        for op in product_ops.iter() {
            let row = super::processing_row(op, challenge.num_machines).ok()?;
            let machines: Vec<_> = row
                .iter()
                .enumerate()
                .filter_map(|(m, t)| t.map(|_| m))
                .collect();
            if machines.is_empty() || row.iter().flatten().any(|&t| t == 0) {
                return None;
            }
            // Same arithmetic as the general routine.
            let sum: u32 = row.iter().flatten().sum();
            let avg = sum as f64 / machines.len() as f64;
            let min = row.iter().flatten().copied().min().unwrap_or(0) as f64;
            work_ops.push(avg * (1.0 - WORK_MIN_WEIGHT) + min * WORK_MIN_WEIGHT);
            ops.elig
                .push(machines.iter().map(|&m| (m, row[m].unwrap())).collect());
            ops.row.push(row);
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

    let mut buffers = HyBuffers {
        job_next_op_idx: vec![0; num_jobs],
        job_ready_time: vec![0; num_jobs],
        machine_available_time: vec![0; challenge.num_machines],
        job_remaining_work: vec![0.0; num_jobs],
        available_machines: Vec::with_capacity(challenge.num_machines),
        bucket: (0..challenge.num_machines)
            .map(|_| Vec::with_capacity(num_jobs))
            .collect(),
        machine_job: vec![usize::MAX; challenge.num_machines],
        finishing: Vec::with_capacity(challenge.num_machines),
        candidates: Vec::with_capacity(num_jobs),
    };

    let rules = [
        DispatchRule::MostWorkRemaining,
        DispatchRule::MostOpsRemaining,
        DispatchRule::LeastFlexibility,
        DispatchRule::ShortestProcTime,
        DispatchRule::LongestProcTime,
    ];

    let run = |rule: DispatchRule,
               k: Option<usize>,
               rng: Option<&mut SmallRng>,
               buffers: &mut HyBuffers|
     -> Result<ScheduleResult> {
        run_dispatch_rule_hy(
            num_jobs,
            &ops,
            &job_products,
            &product_work_times,
            &job_ops_len,
            &job_total_work,
            rule,
            k,
            rng,
            buffers,
        )
    };

    let mut best_result: Option<ScheduleResult> = None;
    for rule in rules.iter().copied() {
        let result = match run(rule, None, None, &mut buffers) {
            Ok(r) => r,
            Err(e) => return Some(Err(e)),
        };
        if best_result
            .as_ref()
            .map_or(true, |best| result.makespan < best.makespan)
        {
            best_result = Some(result);
        }
    }
    let mut best_result = match best_result {
        Some(r) => r,
        None => return Some(Err(anyhow!("No valid schedule produced"))),
    };

    let mut top_restarts: Vec<RestartResult> = Vec::new();
    if random_restarts > 0 {
        let mut rng = SmallRng::from_seed(challenge.seed);
        for _ in 1..=random_restarts {
            let seed = rng.r#gen::<u64>();
            let rule = rules[rng.gen_range(0..rules.len())];
            let random_top_k = rng.gen_range(2..=5);
            let mut local_rng = SmallRng::seed_from_u64(seed);
            let result = match run(rule, Some(random_top_k), Some(&mut local_rng), &mut buffers) {
                Ok(r) => r,
                Err(e) => return Some(Err(e)),
            };
            let makespan = result.makespan;
            if makespan < best_result.makespan {
                best_result = result;
            }
            if top_k > 0 {
                top_restarts.push(RestartResult {
                    makespan,
                    rule,
                    random_top_k,
                    seed,
                });
                top_restarts.sort_by(|a, b| a.makespan.cmp(&b.makespan));
                if top_restarts.len() > top_k {
                    top_restarts.pop();
                }
            }
        }
    }

    for restart in top_restarts.iter() {
        for attempt in 0..local_search_tries {
            let local_seed = restart.seed.wrapping_add(attempt as u64 + 1);
            let mut local_rng = SmallRng::seed_from_u64(local_seed);
            let local_k = match attempt % 3 {
                0 => restart.random_top_k,
                1 => restart.random_top_k.saturating_sub(1),
                _ => restart.random_top_k.saturating_add(1),
            }
            .max(2);
            let result = match run(restart.rule, Some(local_k), Some(&mut local_rng), &mut buffers) {
                Ok(r) => r,
                Err(e) => return Some(Err(e)),
            };
            if result.makespan < best_result.makespan {
                best_result = result;
            }
        }
    }
    Some(Ok(best_result))
}
