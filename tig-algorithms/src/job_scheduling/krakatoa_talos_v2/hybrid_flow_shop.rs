use anyhow::{anyhow, Result};
use rand::{rngs::SmallRng, Rng, SeedableRng};
use tig_challenges::job_scheduling::*;
use super::types::*;
use super::infra_shared::*;
use crate::{seeded_hasher, HashMap};

extern "C" {
    #[allow(non_upper_case_globals)]
    static __fuel_remaining: u64;
}
#[inline]
fn fuel_left() -> u64 {
    unsafe { core::ptr::read_volatile(&__fuel_remaining) }
}

const FUEL_STOP: u64 = 100_000_000;
const HFS_RESTART_AFTER: u32 = 40_000;
fn hfs_ra() -> u32 { HFS_RESTART_AFTER }
#[allow(dead_code)]
#[path = "ember_hfs_construct.rs"]
mod hfs_construct;
#[path = "ember_hybrid_engine.rs"]
mod fast_engine;

mod hybrid_products {
    // A shared route lets jobs exchange their places on every machine at once.
    // Processing time depends on both the product and the assigned machine.
    use super::fast_engine::{
        graph::{Graph, GraphState},
        model::Model,
        tabu::{search_round, Budget, TabuCfg},
    };
    use anyhow::Result;
    use rand::{rngs::SmallRng, Rng, SeedableRng};
    use tig_challenges::job_scheduling::{Challenge, Solution};

    mod exchange {
        use super::*;

        fn gap(g: &Graph, op: usize, m: usize, d: u32) -> usize {
            let seq = &g.mseq[m];
            let release = g.ins_rp(g.jprev[op]);
            let tail = g.ins_qp(g.jnext[op]);
            let mut best = u32::MAX;
            let mut at = 0;
            let mut head = release;
            for i in 0..=seq.len() {
                if head + d + tail >= best {
                    break;
                }
                let after = seq.get(i).map_or(0, |&u| g.ins_qend(u as usize));
                let score = head + d + tail.max(after);
                if score < best {
                    at = i;
                    best = score;
                }
                if let Some(&u) = seq.get(i) {
                    head = head.max(g.ins_rend(u as usize));
                }
            }
            at
        }

        // Moving a critical operation may overload the destination. Displace a
        // neighboring operation to another eligible machine, then insert the incoming
        // operation into the newly available space.
        pub(super) fn polish(md: &Model, g: &mut Graph, rng: &mut SmallRng, limit: usize) {
            let mut elite = GraphState::new(md);
            g.snapshot(&mut elite);
            let mut best = g.makespan;
            let mut current = best;
            let mut blocks = Vec::new();
            let mut flex = Vec::new();
            for step in 0..limit {
                if step % 480 == 0 {
                    g.restore_from(&elite);
                    g.evaluate();
                    current = best;
                }
                g.compute_tails();
                g.critical_blocks_flex(md, &mut blocks, &mut flex, true);
                if flex.is_empty() {
                    break;
                }
                let u = flex[rng.gen_range(0..flex.len())] as usize;
                let options = &md.opts[md.opt_lo[u] as usize..md.opt_hi[u] as usize];
                let (m, d) = options[rng.gen_range(0..options.len())];
                let m = m as usize;
                if m == g.mach[u] as usize {
                    continue;
                }
                let first_gap = gap(g, u, m, d);
                let seq = &g.mseq[m];
                let source = g.mach[u];
                let old_pos = g.mpos[u] as usize;
                let mut displaced = None;
                if step % 5 != 0 && !seq.is_empty() {
                    let center = if step % 3 == 0 {
                        seq.partition_point(|&v| g.ins_rend(v as usize) < g.head[u])
                    } else {
                        first_gap
                    };
                    let shift = rng.gen_range(-3i32..=2);
                    let at = (center as i32 + shift).clamp(0, seq.len() as i32 - 1) as usize;
                    let v = seq[at] as usize;
                    let opts = &md.opts[md.opt_lo[v] as usize..md.opt_hi[v] as usize];
                    let (alt, pt) = if step % 2 == 0 {
                        opts.iter()
                            .copied()
                            .find(|v| v.0 == source)
                            .unwrap_or(opts[rng.gen_range(0..opts.len())])
                    } else {
                        opts[rng.gen_range(0..opts.len())]
                    };
                    if alt != m as u32 {
                        let place = if alt == source && step % 4 == 0 {
                            old_pos
                        } else {
                            gap(g, v, alt as usize, pt)
                        };
                        let undo = g.reassign_at(v, alt, place, pt);
                        if g.evaluate().is_none() {
                            g.undo_reassign(v, undo);
                            g.evaluate();
                            continue;
                        }
                        g.compute_tails();
                        displaced = Some((v, undo));
                    }
                }
                let place = if displaced.is_some() {
                    gap(g, u, m, d)
                } else {
                    first_gap
                };
                let undo = g.reassign_at(u, m as u32, place, d);
                let candidate = g.evaluate();
                let ceiling = if step % 480 < 50 { best + 24 } else { current };
                if let Some(ms) = candidate.filter(|&ms| ms <= ceiling) {
                    current = ms;
                    if ms < best {
                        best = ms;
                        g.snapshot(&mut elite);
                    }
                } else {
                    g.undo_reassign(u, undo);
                    g.evaluate();
                    if let Some((v, undo)) = displaced {
                        g.undo_reassign(v, undo);
                        g.evaluate();
                    }
                }
            }
            g.restore_from(&elite);
            g.evaluate();
        }
    }
    mod resource {
        use super::*;
        use rand::seq::SliceRandom;
        use std::cmp::Reverse;

        struct Pool {
            mask: u64,
            first: usize,
            last: usize,
            bound: u32,
        }

        fn strongest_pool(jobs: &Jobs, c: &Challenge) -> Option<Pool> {
            if jobs.machines > 64 {
                return None;
            }
            let masks: Vec<_> = c.product_processing_times[0]
                .iter()
                .map(|row| row.keys().fold(0u64, |x, &m| x | (1 << m)))
                .collect();
            let mut groups = masks.clone();
            for &a in &masks {
                for &b in &masks {
                    if a & b != 0 {
                        groups.push(a | b);
                    }
                }
            }
            groups.sort_unstable();
            groups.dedup();
            let minimum: Vec<Vec<_>> = c
                .product_processing_times
                .iter()
                .map(|row| row.iter().map(|op| *op.values().min().unwrap()).collect())
                .collect();
            let mut best = None;
            for g in groups {
                let inside: Vec<_> = (0..jobs.stages).filter(|&s| masks[s] & !g == 0).collect();
                let (&first, &last) = (inside.first()?, inside.last()?);
                let mut head = u32::MAX;
                let mut tail = u32::MAX;
                let mut work = 0;
                for (p, row) in minimum.iter().enumerate() {
                    head = head.min(row[..first].iter().sum());
                    tail = tail.min(row[last + 1..].iter().sum());
                    work += c.jobs_per_product[p] as u32 * inside.iter().map(|&s| row[s]).sum::<u32>();
                }
                let bound = head + work.div_ceil(g.count_ones()) + tail;
                if best.as_ref().is_none_or(|p: &Pool| bound > p.bound) {
                    best = Some(Pool {
                        mask: g,
                        first,
                        last,
                        bound,
                    });
                }
            }
            best
        }

        pub(super) fn primary_budget(
            jobs: &Jobs,
            challenge: &Challenge,
            span: u32,
            short: bool,
        ) -> (u64, u64, u32) {
            let Some(pool) = strongest_pool(jobs, challenge) else {
                return if short {
                    (60_000_000_000, 23_000_000_000, 0)
                } else {
                    (80_000_000_000, 32_000_000_000, 0)
                };
            };
            let fixed = pool.mask.count_ones() == 1;
            let early = fixed && pool.last < jobs.stages / 4;
            let gap = span.saturating_sub(pool.bound);
            if !short {
                if gap <= span / 100 || (early && gap <= span / 25) {
                    // A nearly saturated fixed machine restricts the remaining gains.
                    return (22_000_000_000, 6_000_000_000, pool.bound);
                }
                if early {
                    return (49_000_000_000, 19_000_000_000, pool.bound);
                }
                if fixed {
                    // Releasing jobs onto a bottleneck deeper in the route depends on
                    // several preceding stages. Allow a second plateau in this case.
                    return (102_000_000_000, 34_000_000_000, pool.bound);
                }
                return (84_000_000_000, 32_000_000_000, pool.bound);
            }
            if gap <= span / 100 || (early && gap <= span / 25) {
                // A nearly saturated fixed machine restricts the remaining gains.
                return (15_000_000_000, 6_000_000_000, pool.bound);
            }
            if early {
                return (40_000_000_000, 16_000_000_000, pool.bound);
            }
            if fixed {
                // Releasing jobs onto a bottleneck deeper in the route depends on
                // several preceding stages. Allow a second plateau in this case.
                return (76_000_000_000, 29_000_000_000, pool.bound);
            }
            // With more substitutes a route change can require several coordinated assignments.
            let cap = if pool.mask.count_ones() >= 4 {
                78_000_000_000
            } else {
                49_000_000_000
            };
            (cap, 23_000_000_000, pool.bound)
        }

        pub(super) fn short_finish(jobs: &Jobs, c: &Challenge, span: u32) -> bool {
            strongest_pool(jobs, c).is_some_and(|pool| {
                pool.mask.count_ones() == 1
                    && pool.last <= jobs.stages / 4
                    && span.saturating_sub(pool.bound) <= span / 25
            })
        }

        pub(super) fn bottleneck_bounds(jobs: &Jobs, c: &Challenge) -> (u32, bool, bool) {
            strongest_pool(jobs,c).map_or((0,false,false),|pool|{
                let fixed=pool.mask.count_ones()==1;
                (pool.bound, fixed && pool.first*3>=jobs.stages*2, fixed && pool.last*4<=jobs.stages)
            })
        }

        pub(super) fn lower_bound(jobs: &Jobs, c: &Challenge) -> Option<u32> {
            strongest_pool(jobs, c).map(|pool| pool.bound)
        }

        pub(super) fn construct(
            jobs: &Jobs,
            c: &Challenge,
            base: &Solution,
            rng: &mut SmallRng,
            trials: usize,
        ) -> Solution {
            let Some(pool) = strongest_pool(jobs, c) else {
                return base.clone();
            };
            let n = jobs.product.len();
            let r = jobs.stages;
            let mut opts = Vec::new();
            let mut prefix = Vec::new();
            let mut tail = Vec::new();
            for route in &c.product_processing_times {
                prefix.push(
                    route[..pool.first]
                        .iter()
                        .map(|op| *op.values().min().unwrap())
                        .sum::<u32>(),
                );
                tail.push(
                    route[pool.last + 1..]
                        .iter()
                        .map(|op| *op.values().min().unwrap())
                        .sum::<u32>(),
                );
                for row in route {
                    let outside = row.keys().any(|&m| (1 << m) & pool.mask == 0);
                    let mut choices: Vec<_> = row
                        .iter()
                        .map(|(&m, &t)| (m, t, outside && (1 << m) & pool.mask != 0))
                        .collect();
                    choices.sort_unstable();
                    opts.push(choices);
                }
            }
            let mut calendars = vec![Vec::<(u32, u32)>::new(); jobs.machines];
            let mut rank: Vec<_> = (0..n).collect();
            rank.sort_by_key(|&j| base.job_schedule[j][pool.first].1);
            let mut walk = rank.clone();
            let mut result = base.clone();
            let mut work = result.clone();
            let mut best = c.evaluate_makespan(base).unwrap();
            let mut seed_score = u32::MAX;
            for attempt in 0..trials {
                if best <= pool.bound {
                    break;
                }
                rank.copy_from_slice(&walk);
                match attempt {
                    0 => {}
                    1 => rank.sort_by_key(|&j| prefix[jobs.product[j]]),
                    2 => rank.sort_by_key(|&j| Reverse(tail[jobs.product[j]])),
                    3 => {
                        rank.sort_by_key(|&j| prefix[jobs.product[j]] as i32 - tail[jobs.product[j]] as i32)
                    }
                    _ if attempt % 32 == 0 => rank.shuffle(rng),
                    _ => {
                        let i = rng.gen_range(0..n);
                        let j = match attempt % 4 {
                            0 => rng.gen_range(0..n.min(5)),
                            1 => n - 1 - rng.gen_range(0..n.min(5)),
                            _ => rng.gen_range(0..n),
                        };
                        if i < j {
                            rank[i..=j].rotate_left(1);
                        } else {
                            rank[j..=i].rotate_right(1);
                        }
                    }
                }
                let reserve = [0, 100, 600, 10000][attempt % 4];
                for cal in &mut calendars {
                    cal.clear();
                }
                let mut span = 0;
                for &j in &rank {
                    let mut t = 0;
                    for (s, row) in opts[jobs.product[j] * r..(jobs.product[j] + 1) * r]
                        .iter()
                        .enumerate()
                    {
                        let mut choice = (u32::MAX, 0, 0, 0);
                        for &(m, d, scarce) in row {
                            let mut start = t;
                            let cal = &calendars[m];
                            let mut at = cal.partition_point(|&(_, end)| end <= t);
                            while at < cal.len() && start + d > cal[at].0 {
                                start = cal[at].1;
                                at += 1;
                            }
                            let item = (start + d + if scarce { reserve } else { 0 }, m, at, start);
                            if item < choice {
                                choice = item;
                            }
                        }
                        let (_, m, at, start) = choice;
                        t = start + jobs.duration(j, s, m);
                        calendars[m].insert(at, (start, t));
                        work.job_schedule[j][s] = (m, start);
                    }
                    span = span.max(t);
                    if span > seed_score {
                        break;
                    }
                }
                if span <= seed_score {
                    seed_score = span;
                    walk.copy_from_slice(&rank);
                }
                if span < best {
                    best = span;
                    result.clone_from(&work);
                }
            }
            result
        }
    }
    mod segments {
        // Exchange portions of two jobs' routes. Machine sequences remain fixed, but
        // the two precedence links at each cut and the operation durations change.
        use super::*;

        pub(super) fn refine(jobs: &Jobs, base: &Solution, rng: &mut SmallRng, limit: usize) -> Solution {
            let n = jobs.product.len();
            let r = jobs.stages;
            if r < 2 {
                return base.clone();
            }
            let size = n * r;
            let mut sorted = Vec::with_capacity(size);
            for (j, row) in base.job_schedule.iter().enumerate() {
                for (s, &(m, t)) in row.iter().enumerate() {
                    sorted.push((t, j, s, m));
                }
            }
            sorted.sort_unstable();
            let mut node = vec![0; size];
            let mut owner = vec![0; size + 1];
            let mut jp = vec![0; size + 1];
            let mut mp = jp.clone();
            let mut machine = jp.clone();
            let mut stage = jp.clone();
            let mut free = vec![0; jobs.machines];
            let mut duration = vec![0; size + 1];
            let mut finish = duration.clone();
            for (idx, (_, j, s, m)) in sorted.into_iter().enumerate() {
                let v = idx + 1;
                node[j * r + s] = v;
                owner[v] = j;
                machine[v] = m;
                stage[v] = s;
                mp[v] = free[m];
                free[m] = v;
                if s > 0 {
                    jp[v] = node[j * r + s - 1];
                }
                duration[v] = jobs.duration(j, s, m);
                finish[v] = finish[jp[v]].max(finish[mp[v]]) + duration[v];
            }
            let mut result = base.clone();
            let mut best = *finish.iter().max().unwrap();
            let mut critical = Vec::new();
            // A segment swap changes processing times and at most four job arcs.
            // Keep a witness path for the incumbent. Whenever all its arcs survive,
            // its updated length is a lower bound on the trial makespan.
            let mut on_path = vec![false; size + 1];
            let mut job_arc = vec![false; size + 1];
            let mut prefix = vec![0u32; size + 1];
            let refresh = |critical: &mut Vec<usize>, end: &[u32], jp: &[usize],
                               on_path: &mut [bool], job_arc: &mut [bool], prefix: &mut [u32]| {
                for v in critical.drain(..) {
                    on_path[v] = false;
                    job_arc[v] = false;
                }
                let mut last = 0;
                for v in 1..=size {
                    // Match max_by_key's last-on-tie choice.
                    if end[v] >= end[last] { last = v; }
                    prefix[v] = end[last];
                }
                let mut v = last;
                while v != 0 {
                    critical.push(v);
                    on_path[v] = true;
                    job_arc[v] = end[jp[v]] > end[mp[v]];
                    v = if job_arc[v] { jp[v] } else { mp[v] };
                }
            };
            refresh(&mut critical, &finish, &jp, &mut on_path, &mut job_arc, &mut prefix);
            let mut trial_end = finish.clone();
            for step in 0..limit {
                let target = critical[rng.gen_range(0..critical.len())];
                let a = owner[target];
                let b = rng.gen_range(0..n);
                if a == b {
                    continue;
                }
                let k = stage[target];
                let (left, right) = match step % 4 {
                    0 => (k, r),
                    1 => (0, k + 1),
                    2 => (k, k + 1),
                    _ => (rng.gen_range(0..=k), rng.gen_range(k + 1..=r)),
                };
                let aa = a * r;
                let bb = b * r;
                let can_cut = |s: usize| {
                    s == 0
                        || s == r
                        || node[aa + s - 1].max(node[bb + s - 1]) < node[aa + s].min(node[bb + s])
                };
                if !can_cut(left) || !can_cut(right) {
                    continue;
                }
                let first = node[aa + left].min(node[bb + left]);
                let allow_tie = step % 13 == 0;
                let reject = |span: u32| span > best || (!allow_tie && span == best);
                if reject(prefix[first - 1]) {
                    continue;
                }
                let breaks_path = |s: usize| s > 0 && s < r
                    && (job_arc[node[aa + s]] || job_arc[node[bb + s]]);
                if !breaks_path(left) && !breaks_path(right) {
                    let mut bound = i64::from(best);
                    for s in left..right {
                        let x = node[aa + s];
                        let y = node[bb + s];
                        if on_path[x] {
                            bound += i64::from(jobs.duration(b, s, machine[x])) - i64::from(duration[x]);
                        }
                        if on_path[y] {
                            bound += i64::from(jobs.duration(a, s, machine[y])) - i64::from(duration[y]);
                        }
                    }
                    if bound > i64::from(best) || (!allow_tie && bound == i64::from(best)) {
                        continue;
                    }
                }
                if left > 0 {
                    jp.swap(node[aa + left], node[bb + left]);
                }
                if right < r {
                    jp.swap(node[aa + right], node[bb + right]);
                }
                for s in left..right {
                    let (x, y) = (node[aa + s], node[bb + s]);
                    duration[x] = jobs.duration(b, s, machine[x]);
                    duration[y] = jobs.duration(a, s, machine[y]);
                }
                trial_end[..first].copy_from_slice(&finish[..first]);
                let mut span = prefix[first - 1];
                for v in first..=size {
                    trial_end[v] = trial_end[jp[v]].max(trial_end[mp[v]]) + duration[v];
                    span = span.max(trial_end[v]);
                    if reject(span) {
                        break;
                    }
                }
                if !reject(span) {
                    for s in left..right {
                        let x = node[aa + s];
                        let y = node[bb + s];
                        owner[x] = b;
                        owner[y] = a;
                        node.swap(aa + s, bb + s);
                    }
                    (finish, trial_end) = (trial_end, finish);
                    refresh(&mut critical, &finish, &jp, &mut on_path, &mut job_arc, &mut prefix);
                    if span < best {
                        best = span;
                        for v in 1..=size {
                            result.job_schedule[owner[v]][stage[v]] = (machine[v], finish[v] - duration[v]);
                        }
                    }
                } else {
                    if left > 0 {
                        jp.swap(node[aa + left], node[bb + left]);
                    }
                    if right < r {
                        jp.swap(node[aa + right], node[bb + right]);
                    }
                    for s in left..right {
                        let x = node[aa + s];
                        let y = node[bb + s];
                        duration[x] = jobs.duration(a, s, machine[x]);
                        duration[y] = jobs.duration(b, s, machine[y]);
                    }
                }
            }
            result
        }
    }
    mod window {
        use super::*;

        #[derive(Clone, Copy)]
        struct Task {
            j: usize,
            s: usize,
            m: usize,
            t: u32,
            d: u32,
            tail: u32,
        }

        fn template(jobs: &Jobs, base: &Solution) -> Vec<Task> {
            let mut tasks = Vec::with_capacity(jobs.product.len() * jobs.stages);
            for (j, row) in base.job_schedule.iter().enumerate() {
                for (s, &(m, t)) in row.iter().enumerate() {
                    tasks.push(Task {
                        j,
                        s,
                        m,
                        t,
                        d: jobs.duration(j, s, m),
                        tail: 0,
                    });
                }
            }
            tasks.sort_unstable_by_key(|op| (op.t, op.j, op.s));
            let mut job = vec![0; jobs.product.len()];
            let mut mach = vec![0; jobs.machines];
            for op in tasks.iter_mut().rev() {
                op.tail = op.d + job[op.j].max(mach[op.m]);
                job[op.j] = op.tail;
                mach[op.m] = op.tail;
            }
            tasks
        }

        // Cut a time interval out of the schedule. The fixed suffix contributes a
        // longest-path tail for each machine and job leaving the interval. These tails
        // let every proposed reconstruction be scored before rebuilding the suffix.
        pub(super) fn search(
            jobs: &Jobs,
            c: &Challenge,
            base: &Solution,
            mk: u32,
            rng: &mut SmallRng,
            rounds: usize,
        ) -> (Solution, u32) {
            let n = jobs.product.len();
            let nm = jobs.machines;
            let mut best = mk;
            let mut result = base.clone();
            let mut tasks = template(jobs, base);
            let mut critical = Vec::new();
            let mut trial_order = Vec::new();
            let mut produced = Vec::new();
            let mut picked = Vec::new();
            let mut offsets = vec![0i32; n];
            let mut cal = vec![Vec::<(u32, u32)>::new(); nm];
            for iter in 0..rounds {
                critical.clear();
                critical.extend(
                    tasks
                        .iter()
                        .enumerate()
                        .filter(|(_, v)| v.t + v.tail == best)
                        .map(|(i, _)| i),
                );
                if critical.is_empty() {
                    break;
                }
                let center = tasks[critical[rng.gen_range(0..critical.len())]].t;
                let width = match iter % 6 {
                    0 => best / 3,
                    1 => best / 6,
                    2 => best / 12,
                    3 => best / 20,
                    _ => best / 35,
                }
                .max(1);
                let lo_time = center.saturating_sub(rng.gen_range(0..width));
                let hi_time = lo_time + width;
                let a = tasks.partition_point(|v| v.t < lo_time);
                let b = tasks.partition_point(|v| v.t < hi_time);
                let window = &tasks[a..b];
                if window.is_empty() {
                    continue;
                }
                let mut jr0 = vec![0; n];
                let mut mr0 = vec![0; nm];
                for op in &tasks[..a] {
                    jr0[op.j] = op.t + op.d;
                    mr0[op.m] = op.t + op.d;
                }
                let mut jt = vec![0; n];
                let mut mt = vec![0; nm];
                for op in tasks[b..].iter().rev() {
                    jt[op.j] = op.tail;
                    mt[op.m] = op.tail;
                }
                let mut jready = jr0.clone();
                let mut mready = mr0.clone();
                let mut bound = best;
                picked.clear();
                for cycle in 0..24 {
                    jready.copy_from_slice(&jr0);
                    mready.copy_from_slice(&mr0);
                    for v in &mut cal {
                        v.clear();
                    }
                    for d in &mut offsets {
                        *d = rng.gen_range(-200..=200);
                    }
                    let flexibility = [1, 3, 9, 20][cycle % 4];
                    let jitter = [0, 1, 3, 6][(cycle / 4) % 4];
                    let slack_factor = [0, 2, 4][cycle % 3];
                    trial_order.clear();
                    produced.clear();
                    for (i, op) in window.iter().enumerate() {
                        let slack = best.saturating_sub(op.t + op.tail) as i32;
                        let rank = op.t as i32 * 4 + slack * slack_factor + offsets[op.j] * jitter;
                        trial_order.push((rank, i));
                    }
                    // Both start and latest start are increasing down each job chain.
                    trial_order.sort_unstable();
                    for &(_, idx) in &trial_order {
                        let op = window[idx];
                        let free = rng.gen_range(0..20) < flexibility;
                        let mut pick = (u32::MAX, usize::MAX, 0, 0);
                        for (&m, &dur) in &c.product_processing_times[jobs.product[op.j]][op.s] {
                            if !free && m != op.m {
                                continue;
                            }
                            let mut t = jready[op.j].max(mr0[m]);
                            let list = &cal[m];
                            let mut gap = list.partition_point(|&(_, end)| end <= t);
                            while gap < list.len() && t + dur > list[gap].0 {
                                t = list[gap].1;
                                gap += 1;
                            }
                            let item = (t + dur, m, gap, t);
                            if item < pick {
                                pick = item;
                            }
                        }
                        let (end, m, gap, t) = pick;
                        jready[op.j] = end;
                        mready[m] = mready[m].max(end);
                        cal[m].insert(gap, (t, end));
                        produced.push((idx, m, t));
                    }
                    let span = jready
                        .iter()
                        .zip(&jt)
                        .chain(mready.iter().zip(&mt))
                        .map(|(&h, &t)| h + t)
                        .max()
                        .unwrap();
                    if span < bound {
                        bound = span;
                        picked.clone_from(&produced);
                    }
                }
                if picked.is_empty() {
                    continue;
                }
                jready.copy_from_slice(&jr0);
                mready.copy_from_slice(&mr0);
                for &(idx, m, t) in &picked {
                    let op = window[idx];
                    let end = t + jobs.duration(op.j, op.s, m);
                    jready[op.j] = end;
                    mready[m] = mready[m].max(end);
                    result.job_schedule[op.j][op.s] = (m, t);
                }
                for op in &tasks[b..] {
                    let t = jready[op.j].max(mready[op.m]);
                    let end = t + op.d;
                    jready[op.j] = end;
                    mready[op.m] = end;
                    result.job_schedule[op.j][op.s] = (op.m, t);
                }
                best = bound;
                tasks = template(jobs, &result);
            }
            (result, best)
        }
    }

    mod stage_assignment {
        use super::Jobs;
        use rand::{rngs::SmallRng, Rng};
        use tig_challenges::job_scheduling::Solution;

        struct Matching {
            row_price: Vec<i64>,
            slot_price: Vec<i64>,
            row_at_slot: Vec<usize>,
            previous_slot: Vec<usize>,
            distance: Vec<i64>,
            used: Vec<bool>,
        }

        impl Matching {
            fn new(jobs: usize) -> Self {
                Self {
                    row_price: vec![0; jobs + 1],
                    slot_price: vec![0; jobs + 1],
                    row_at_slot: vec![0; jobs + 1],
                    previous_slot: vec![0; jobs + 1],
                    distance: vec![0; jobs + 1],
                    used: vec![false; jobs + 1],
                }
            }

            // Shortest augmenting paths for the minimum-cost perfect matching.
            // Slot zero is the root of the alternating tree.
            fn solve(&mut self, cost: &[i64]) {
                let n = self.row_at_slot.len() - 1;
                self.row_price.fill(0);
                self.slot_price.fill(0);
                self.row_at_slot.fill(0);
                for row in 1..=n {
                    self.row_at_slot[0] = row;
                    let mut slot = 0;
                    self.distance.fill(i64::MAX / 4);
                    self.used.fill(false);
                    loop {
                        self.used[slot] = true;
                        let job = self.row_at_slot[slot];
                        let mut delta = i64::MAX / 4;
                        let mut next = 0;
                        for target in 1..=n {
                            if self.used[target] {
                                continue;
                            }
                            let reduced = cost[(job - 1) * n + target - 1]
                                - self.row_price[job]
                                - self.slot_price[target];
                            if reduced < self.distance[target] {
                                self.distance[target] = reduced;
                                self.previous_slot[target] = slot;
                            }
                            if self.distance[target] < delta {
                                delta = self.distance[target];
                                next = target;
                            }
                        }
                        for target in 0..=n {
                            if self.used[target] {
                                self.row_price[self.row_at_slot[target]] += delta;
                                self.slot_price[target] -= delta;
                            } else {
                                self.distance[target] -= delta;
                            }
                        }
                        slot = next;
                        if self.row_at_slot[slot] == 0 {
                            break;
                        }
                    }
                    while slot != 0 {
                        let from = self.previous_slot[slot];
                        self.row_at_slot[slot] = self.row_at_slot[from];
                        slot = from;
                    }
                }
            }
        }

        // On a common route, jobs can trade intervals of consecutive stages. Keep the
        // machine order and require both new job edges to respect the topological order.
        // The matching ranks simultaneous trades. An exact longest path scores each one.
        pub(super) fn refine(jobs: &Jobs, base: &Solution, rng: &mut SmallRng, trials: usize) -> Solution {
            let n = jobs.product.len();
            let stages = jobs.stages;
            let sink = n * stages + 1;
            let mut ordered = Vec::with_capacity(sink - 1);
            for (job, row) in base.job_schedule.iter().enumerate() {
                for (stage, &(machine, start)) in row.iter().enumerate() {
                    ordered.push((start, job, stage, machine));
                }
            }
            ordered.sort_unstable();
            let mut node = vec![0; n * stages];
            let mut owner = vec![0; sink + 1];
            let mut stage_at = owner.clone();
            let mut machine_at = owner.clone();
            let mut job_pred = owner.clone();
            let mut machine_pred = owner.clone();
            let mut job_next = vec![sink; sink + 1];
            let mut machine_next = job_next.clone();
            let mut duration = vec![0u32; sink + 1];
            let mut finish = duration.clone();
            let mut tail = duration.clone();
            let mut last = vec![0; jobs.machines];
            for (i, (_, job, stage, machine)) in ordered.into_iter().enumerate() {
                let x = i + 1;
                owner[x] = job;
                stage_at[x] = stage;
                machine_at[x] = machine;
                node[job * stages + stage] = x;
                if stage > 0 {
                    job_pred[x] = node[job * stages + stage - 1];
                    job_next[job_pred[x]] = x;
                }
                machine_pred[x] = last[machine];
                machine_next[last[machine]] = x;
                last[machine] = x;
                duration[x] = jobs.duration(job, stage, machine);
                finish[x] = finish[job_pred[x]].max(finish[machine_pred[x]]) + duration[x];
            }
            let mut best = *finish.iter().max().unwrap();
            let mut result = base.clone();
            let mut proposed_pred = job_pred.clone();
            let mut proposed_duration = duration.clone();
            let mut proposed_finish = finish.clone();
            let mut old_node = node.clone();
            let mut before = vec![0; n];
            let mut after = vec![sink; n];
            let mut cost = vec![0; n * n];
            let mut matching = Matching::new(n);
            let mut critical = Vec::new();
            let mut refresh = true;
            for attempt in 0..trials {
                if refresh {
                    critical.clear();
                    for x in (1..sink).rev() {
                        tail[x] = duration[x] + tail[job_next[x]].max(tail[machine_next[x]]);
                        if finish[x] - duration[x] + tail[x] == best {
                            critical.push(stage_at[x]);
                        }
                    }
                    refresh = false;
                }
                let stage = if attempt % 4 == 0 {
                    rng.gen_range(0..stages)
                } else {
                    critical[rng.gen_range(0..critical.len())]
                };
                let (lo, hi) = match attempt % 8 {
                    0 | 1 => (stage, stage + 1),
                    2 => (0, stage + 1),
                    3 => (stage, stages),
                    4 => (0, stages),
                    5 => (stage.saturating_sub(1), (stage + 2).min(stages)),
                    _ => (rng.gen_range(0..=stage), rng.gen_range(stage + 1..=stages)),
                };
                for j in 0..n {
                    before[j] = if lo == 0 {
                        0
                    } else {
                        node[j * stages + lo - 1]
                    };
                    after[j] = if hi == stages {
                        sink
                    } else {
                        node[j * stages + hi]
                    };
                }
                let band = [1, 10, 40, 120, 300][(attempt / 3) % 5];
                let threshold = best.saturating_sub(band);
                for job in 0..n {
                    for slot in 0..n {
                        let interval = &node[slot * stages + lo..slot * stages + hi];
                        let edge = &mut cost[job * n + slot];
                        if before[job] >= interval[0] || interval[interval.len() - 1] >= after[job] {
                            *edge = 1i64 << 50;
                            continue;
                        }
                        let mut end = finish[before[job]];
                        let mut cost_sum = 0i64;
                        let mut peak = 0;
                        let mut pressure = 0;
                        for &x in interval {
                            let d = jobs.duration(job, stage_at[x], machine_at[x]);
                            end = end.max(finish[machine_pred[x]]) + d;
                            let excess = (end + tail[machine_next[x]]).saturating_sub(threshold) as i64;
                            cost_sum += excess * excess;
                            peak = peak.max(excess);
                            let near = finish[x] - duration[x] + tail[x] >= threshold;
                            pressure += (i64::from(d) - i64::from(duration[x])) * if near { 10 } else { 1 };
                        }
                        let excess = (end + tail[after[job]]).saturating_sub(threshold) as i64;
                        peak = peak.max(excess);
                        *edge = cost_sum
                            + excess * excess
                            + 3 * peak * peak
                            + if attempt % 3 == 0 { 3 * pressure } else { 0 }
                            + if slot == job { 0 } else { rng.gen_range(0..30) };
                    }
                }
                matching.solve(&cost);
                if (0..n).all(|slot| matching.row_at_slot[slot + 1] == slot + 1) {
                    continue;
                }
                for slot in 0..n {
                    let job = matching.row_at_slot[slot + 1] - 1;
                    let interval = &node[slot * stages + lo..slot * stages + hi];
                    proposed_pred[interval[0]] = before[job];
                    proposed_pred[after[job]] = interval[interval.len() - 1];
                    for &x in interval {
                        proposed_duration[x] = jobs.duration(job, stage_at[x], machine_at[x]);
                    }
                }
                let mut span = 0;
                for x in 1..sink {
                    proposed_finish[x] = proposed_finish[proposed_pred[x]]
                        .max(proposed_finish[machine_pred[x]])
                        + proposed_duration[x];
                    span = span.max(proposed_finish[x]);
                    if span > best {
                        break;
                    }
                }
                if span < best || (span == best && attempt % 4 == 0) {
                    old_node.copy_from_slice(&node);
                    for slot in 0..n {
                        let job = matching.row_at_slot[slot + 1] - 1;
                        let interval = &old_node[slot * stages + lo..slot * stages + hi];
                        let first = interval[0];
                        let end = interval[interval.len() - 1];
                        job_next[before[job]] = first;
                        job_next[end] = after[job];
                        for &x in interval {
                            owner[x] = job;
                            node[job * stages + stage_at[x]] = x;
                        }
                    }
                    job_pred.copy_from_slice(&proposed_pred);
                    duration.copy_from_slice(&proposed_duration);
                    finish.copy_from_slice(&proposed_finish);
                    refresh = true;
                    if span < best {
                        best = span;
                        for x in 1..sink {
                            result.job_schedule[owner[x]][stage_at[x]] =
                                (machine_at[x], finish[x] - duration[x]);
                        }
                    }
                } else {
                    proposed_pred.copy_from_slice(&job_pred);
                    proposed_duration.copy_from_slice(&duration);
                }
            }
            result
        }
    }

    struct Jobs {
        product: Vec<usize>,
        stages: usize,
        machines: usize,
        durations: Vec<u32>,
        products: usize,
    }

    impl Jobs {
        fn new(c: &Challenge) -> Option<Self> {
            let stages = c.product_processing_times.first()?.len();
            if stages == 0 || c.num_jobs < 2 {
                return None;
            }
            let products = c.product_processing_times.len();
            let machines = c.num_machines;
            let mut durations = vec![0; stages * machines * products];
            for (p, route) in c.product_processing_times.iter().enumerate() {
                if route.len() != stages {
                    return None;
                }
                for (s, options) in route.iter().enumerate() {
                    let other = &c.product_processing_times[0][s];
                    if options.len() != other.len() || options.keys().any(|m| !other.contains_key(m)) {
                        return None;
                    }
                    for (&m, &t) in options {
                        durations[(s * machines + m) * products + p] = t;
                    }
                }
            }
            let product = c
                .jobs_per_product
                .iter()
                .enumerate()
                .flat_map(|(p, &count)| std::iter::repeat(p).take(count))
                .collect();
            Some(Self {
                product,
                stages,
                machines,
                durations,
                products,
            })
        }
        fn duration(&self, j: usize, s: usize, m: usize) -> u32 {
            self.durations[(s * self.machines + m) * self.products + self.product[j]]
        }
        fn mirror(&self, sol: &Solution, mk: u32) -> Solution {
            Solution {
                job_schedule: sol
                    .job_schedule
                    .iter()
                    .enumerate()
                    .map(|(j, row)| {
                        row.iter()
                            .enumerate()
                            .rev()
                            .map(|(s, &(m, t))| (m, mk - t - self.duration(j, s, m)))
                            .collect()
                    })
                    .collect(),
            }
        }
    }

    #[derive(Clone, Copy)]
    struct Op {
        slot: usize,
        stage: usize,
        machine: usize,
        row: usize,
        job_pred: usize,
        machine_pred: usize,
    }

    fn reassign(jobs: &Jobs, base: &Solution, rng: &mut SmallRng) -> Solution {
        let n = jobs.product.len();
        let mut timeline = Vec::with_capacity(n * jobs.stages);
        for (j, row) in base.job_schedule.iter().enumerate() {
            for (s, &(m, t)) in row.iter().enumerate() {
                timeline.push((t, j, s, m));
            }
        }
        timeline.sort_unstable();
        let mut last_job = vec![0; n];
        let mut last_machine = vec![0; jobs.machines];
        let mut graph = Vec::with_capacity(timeline.len());
        for (_, j, s, m) in timeline {
            graph.push(Op {
                slot: j,
                stage: s,
                machine: m,
                row: (s * jobs.machines + m) * jobs.products,
                job_pred: last_job[j],
                machine_pred: last_machine[m],
            });
            last_job[j] = graph.len();
            last_machine[m] = graph.len();
        }
        let mut end = vec![0; graph.len() + 1];
        let score = |products: &[usize], end: &mut [u32]| {
            for (i, op) in graph.iter().enumerate() {
                end[i + 1] = end[op.job_pred].max(end[op.machine_pred])
                    + jobs.durations[op.row + products[op.slot]];
            }
            last_job.iter().map(|&v| (end[v], v)).max().unwrap()
        };
        let mut assignment: Vec<_> = (0..n).collect();
        let mut products = jobs.product.clone();
        let (mut best, terminal) = score(&products, &mut end);
        let mut weight = vec![0i32; n * jobs.products];
        let path_weights = |weight: &mut [i32], end: &[u32], mut v: usize| {
            weight.fill(0);
            while v != 0 {
                let op = graph[v - 1];
                for (w, &dur) in weight[op.slot * jobs.products..(op.slot + 1) * jobs.products]
                    .iter_mut()
                    .zip(&jobs.durations[op.row..op.row + jobs.products])
                {
                    *w += dur as i32;
                }
                v = if end[op.job_pred] > end[op.machine_pred] {
                    op.job_pred
                } else {
                    op.machine_pred
                };
            }
        };
        path_weights(&mut weight, &end, terminal);
        let mut elite = assignment.clone();
        let pairs: Vec<_> = (0..n)
            .flat_map(|a| (a + 1..n).map(move |b| (a, b)))
            .collect();
        for epoch in 0..3 {
            for step in 0..pairs.len() + 1600 {
                let (a, b, c) = if step < pairs.len() {
                    let (i, j) = pairs[step];
                    if epoch % 2 == 0 {
                        (i, j, j)
                    } else {
                        (n - 1 - j, n - 1 - i, n - 1 - i)
                    }
                } else {
                    let a = rng.gen_range(0..n);
                    let b = rng.gen_range(0..n);
                    let c = rng.gen_range(0..n);
                    if a == b || a == c {
                        continue;
                    }
                    (a, b, c)
                };
                let (x, y, z) = (products[a], products[b], products[c]);
                if x == y && y == z {
                    continue;
                }
                let w = |slot, p| weight[slot * jobs.products + p];
                let delta: i32 = if b == c {
                    w(a, y) - w(a, x) + w(b, x) - w(b, y)
                } else {
                    w(a, y) - w(a, x) + w(b, z) - w(b, y) + w(c, x) - w(c, z)
                };
                let sideways = step % 7 == 0;
                if delta > 0 || (delta == 0 && !sideways) {
                    continue;
                }
                products[a] = y;
                products[b] = z;
                products[c] = x;
                let (mk, terminal) = score(&products, &mut end);
                if mk < best || (sideways && mk == best) {
                    assignment.swap(a, b);
                    if b != c {
                        assignment.swap(b, c);
                    }
                    if mk < best {
                        best = mk;
                        elite.clone_from(&assignment);
                    }
                    path_weights(&mut weight, &end, terminal);
                } else {
                    products[a] = x;
                    products[b] = y;
                    products[c] = z;
                }
            }
        }
        for (p, &j) in products.iter_mut().zip(&elite) {
            *p = jobs.product[j];
        }
        score(&products, &mut end);
        let mut result = base.clone();
        for (i, op) in graph.iter().enumerate() {
            result.job_schedule[elite[op.slot]][op.stage] = (
                op.machine,
                end[i + 1] - jobs.durations[op.row + products[op.slot]],
            );
        }
        result
    }

    pub(super) fn primary_budget(challenge: &Challenge, span: u32, short: bool) -> (u64,u64,u32) {
        Jobs::new(challenge).map_or((80_000_000_000, 32_000_000_000, 0),
            |jobs| resource::primary_budget(&jobs, challenge, span,short))
    }
    pub(super) fn bottleneck_bounds(challenge: &Challenge) -> (u32, bool, bool) {
        Jobs::new(challenge).map_or((0,false,false),|jobs| resource::bottleneck_bounds(&jobs,challenge))
    }

    pub async fn search(
        c: &Challenge,
        base: &Solution,
        save: &dyn Fn(&Solution) -> Result<()>,
        short: bool,
        clock: &super::fast_engine::tabu::SearchClock,
    ) -> Result<()> {
        let Some(jobs) = Jobs::new(c) else {
            return Ok(());
        };
        let mut backwards = c.clone();
        for route in &mut backwards.product_processing_times {
            route.reverse();
        }
        let reverse_jobs = Jobs::new(&backwards).unwrap();
        let models = [Model::build(c), Model::build(&backwards)];
        let mut rng = SmallRng::from_seed(c.seed);
        let mut incumbent = base.clone();
        let mut best = c.evaluate_makespan(base)?;
        let budget = Budget {
            floor: super::FUEL_STOP,
            last: std::cell::Cell::new(super::fuel_left()),
            stall: 0,
        };

        let lower = resource::lower_bound(&jobs, c).unwrap_or(0);
        let tight = best.saturating_sub(lower) <= best / 25;
        let short = short && resource::short_finish(&jobs, c, best);
        let rounds = if short { 8 } else { 14 };
        let patience = if tight && !short { 9 } else { 5 };
        let mut last_improvement = 0;
        for round in 0..rounds {
            if best == lower || round >= last_improvement + patience || !budget.ok(100_000_000) {
                break;
            }
            clock.checkpoint().await;
            let before = best;
            let dir = round % 2;
            let model = &models[dir];
            let segmented = segments::refine(&jobs, &incumbent, &mut rng, 4500);
            let ranked = reassign(&jobs, &segmented, &mut rng);
            let mk = c.evaluate_makespan(&ranked)?;
            if mk < best {
                save(&ranked)?;
                best = mk;
                incumbent = ranked;
            }
            let mut graph = Graph::new(model);
            let mut seed = if dir == 1 {
                jobs.mirror(&incumbent, best)
            } else {
                incumbent.clone()
            };
            let data = if dir == 1 { &reverse_jobs } else { &jobs };
            let ch = if dir == 1 { &backwards } else { c };
            let routed = if round < 2 {
                resource::construct(data, ch, &seed, &mut rng, 400)
            } else {
                seed.clone()
            };
            let routed_mk = ch.evaluate_makespan(&routed)?;
            let (filled, seed_mk) = window::search(data, ch, &routed, routed_mk, &mut rng, 80);
            seed = filled;
            if seed_mk < best {
                incumbent = if dir == 1 {
                    reverse_jobs.mirror(&seed, seed_mk)
                } else {
                    seed.clone()
                };
                save(&incumbent)?;
                best = seed_mk;
            }
            if !graph.load_schedule(model, &seed.job_schedule) {
                continue;
            }
            if graph.evaluate().is_none() {
                continue;
            }
            exchange::polish(model, &mut graph, &mut rng, 6500);
            let mk = graph.makespan;
            let mut state = GraphState::new(model);
            graph.snapshot(&mut state);
            let cfg = TabuCfg {
                max_assign_moves: 36,
                restart_after: 4000,
                sterile_limit: 1,
                any_restart: true,
            };
            search_round::<true, true>(
                model,
                &mut graph,
                &mut state,
                mk,
                &cfg,
                &mut rng,
                &budget,
                1,
                &mut |_, _| true,
                8500,
            );
            let Some(mk) = graph.evaluate() else { continue };
            if mk < best {
                let result = Solution {
                    job_schedule: graph.to_schedule(model),
                };
                let result = if dir == 1 {
                    reverse_jobs.mirror(&result, mk)
                } else {
                    result
                };
                let verified = c.evaluate_makespan(&result)?;
                if verified < best {
                    save(&result)?;
                    best = verified;
                    incumbent = result;
                }
            }
            if best < before {
                last_improvement = round + 1;
            }
        }

        clock.checkpoint().await;
        let allowance = if tight { 3_000_000_000 } else { 7_000_000_000 };
        let left = super::fuel_left();
        let matching_budget = Budget {
            floor: super::FUEL_STOP.max(left.saturating_sub(allowance)),
            last: std::cell::Cell::new(left),
            stall: 0,
        };
        let mut misses = 0;
        for round in 0..6 {
            if misses == 2 || best <= lower || !matching_budget.ok(200_000_000) { break; }
            let before = best;
            let reverse = round % 2 == 1;
            let (data, challenge, model) = if reverse {
                (&reverse_jobs, &backwards, &models[1])
            } else { (&jobs, c, &models[0]) };
            let start = if reverse { jobs.mirror(&incumbent, best) } else { incumbent.clone() };
            let matched = stage_assignment::refine(data, &start, &mut rng, 360);
            let mut span = challenge.evaluate_makespan(&matched)?;
            let mut improved = matched.clone();
            let mut graph = Graph::new(model);
            if graph.load_schedule(model, &matched.job_schedule) && graph.evaluate().is_some() {
                let mut state = GraphState::new(model);
                graph.snapshot(&mut state);
                let cfg = TabuCfg { max_assign_moves: 36, restart_after: 3500, sterile_limit: 1, any_restart: true };
                search_round::<true, true>(model, &mut graph, &mut state, span, &cfg,
                    &mut rng, &matching_budget, 1, &mut |_, _| true, 9000);
                if let Some(mk) = graph.evaluate() {
                    if mk < span {
                        improved = Solution { job_schedule: graph.to_schedule(model) };
                        span = challenge.evaluate_makespan(&improved)?;
                    }
                }
            }
            if span < best {
                let forward = if reverse { reverse_jobs.mirror(&improved, span) } else { improved };
                let verified = c.evaluate_makespan(&forward)?;
                if verified < best { save(&forward)?; best = verified; incumbent = forward; }
            }
            misses = if best < before { 0 } else { misses + 1 };
        }
        Ok(())
    }
}

type DetCache = HashMap<(u64, usize, usize, usize, u8), Option<(Solution, u32)>>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Rule {
    Adaptive, BnHeavy, EndTight, CriticalPath, MostWork, LeastFlex, Regret, ShortestProc, FlexBalance, Reserve,
}

#[allow(dead_code)]
#[inline]
fn slack_urgency_hfs(pre: &Pre, target_mk: Option<u32>, time: u32, product: usize, op_idx: usize) -> f64 {
    let Some(tgt) = target_mk else { return 0.0 };
    let lb = (time as u64).saturating_add(pre.product_suf_min[product][op_idx] as u64);
    let slack = (tgt as i64) - (lb as i64);
    let scale = (0.70 * pre.avg_op_min).max(1.0);
    let pos = (slack.max(0) as f64) / scale; let neg = ((-slack).max(0) as f64) / scale;
    (1.0 / (1.0 + pos)).clamp(0.0, 1.0) + (0.35 * neg).min(3.0)
}

#[inline]
fn route_pref_bonus_hfs(rp: Option<&RoutePrefLite>, product: usize, op_idx: usize, machine: usize) -> f64 {
    let Some(rp) = rp else { return 0.0 };
    if product >= rp.len() || op_idx >= rp[product].len() { return 0.0; }
    let r = rp[product][op_idx]; let mu = machine as u16;
    if mu == r.best_m { (r.best_w as f64) / 255.0 } else if mu == r.second_m { (r.second_w as f64) / 255.0 } else { 0.0 }
}


#[inline]
fn rule_idx(r: Rule) -> usize {
    match r { Rule::Adaptive=>0, Rule::BnHeavy=>1, Rule::EndTight=>2, Rule::CriticalPath=>3, Rule::MostWork=>4, Rule::LeastFlex=>5, Rule::Regret=>6, Rule::ShortestProc=>7, Rule::FlexBalance=>8, Rule::Reserve=>9 }
}

fn choose_rule_bandit(rng: &mut SmallRng, rules: &[Rule], rule_best: &[u32], rule_tries: &[u32], global_best: u32, margin: u32, stuck: usize, chaos_like: bool, late_phase: bool) -> Rule {
    if rules.is_empty() { return Rule::Adaptive; }
    let mut best_seen = global_best; for &mk in rule_best { if mk < best_seen { best_seen = mk; } }
    let scale = (margin as f64).max(1.0); let s = ((stuck as f64)/140.0).clamp(0.0,1.0); let explore_mix = (0.10+0.55*s).clamp(0.10,0.65);

    let mut weights = [0.0f64; 16];
    let mut sum = 0.0;
    for (i, &r) in rules.iter().enumerate() {
        let mk=rule_best[rule_idx(r)]; let t=rule_tries[rule_idx(r)].max(1) as f64;
        let delta=mk.saturating_sub(best_seen) as f64; let exploit=(-delta/scale).exp(); let explore=(1.0/t).sqrt();
        let mut ww=(1.0-explore_mix)*exploit+explore_mix*explore; ww=ww.max(1e-6);
        if chaos_like{ww=ww.powf(0.70);}else if late_phase{ww=ww.powf(1.18);}
        let w=ww.max(0.0);
        weights[i]=w;
        sum += w;
    }

    if !(sum>0.0) { return rules[rng.gen_range(0..rules.len())]; }

    let mut r=rng.gen::<f64>()*sum;
    for (i, &rule) in rules.iter().enumerate() {
        r-=weights[i]; if r<=0.0 { return rule; }
    }
    rules[rules.len()-1]
}

fn construct_solution_conflict_mode<const HAS_TARGET: bool, const HAS_JOB_BIAS: bool, const HAS_MACHINE_PENALTY: bool, const USE_ROUTE_PREF: bool>(
    challenge: &Challenge, pre: &Pre, rule: Rule, k: usize, target_mk: u32,
    rng: &mut SmallRng, job_bias: &[f64], machine_penalty: &[f64],
    route_pref: Option<&RoutePrefLite>, horizon: f64, time_scale: f64,
) -> Result<(Solution, u32)> {
    let num_jobs=challenge.num_jobs; let num_machines=challenge.num_machines;
    let mut job_next_op=vec![0usize;num_jobs]; let mut job_ready_time=vec![0u32;num_jobs];
    let mut machine_avail=vec![0u32;num_machines]; let mut machine_load=pre.machine_load0.clone();
    let mut job_schedule: Vec<Vec<(usize,u32)>>=pre.job_ops_len.iter().map(|&len|Vec::with_capacity(len)).collect();
    let mut remaining_ops=pre.total_ops; let mut time=0u32;

    let avg_op_min_scale=pre.avg_op_min.max(1.0);
    let horizon_scale=horizon.max(1.0);
    let time_scale_scale=time_scale.max(1.0);
    let max_job_avg_work_scale=pre.max_job_avg_work.max(1e-9);
    let max_job_bn_scale=pre.max_job_bn.max(1e-9);
    let avg_machine_load_scale=pre.avg_machine_load.max(1e-9);
    let flex_factor_nonneg=pre.flex_factor.max(0.0);
    let bn_focus_u=if pre.bn_focus<=0.0{0.0}else{pre.bn_focus/(1.0+pre.bn_focus)};
    let slack_scale=(0.70 * pre.avg_op_min).max(1.0);
    let flex_regime=(pre.high_flex+pre.jobshopness).clamp(0.0,1.5);
    let job_product=&pre.job_products;

    let mut demand: Vec<u16>=vec![0u16;num_machines];
    let mut raw_by_machine: Vec<Vec<RawCand>>=(0..num_machines).map(|_|Vec::with_capacity(12)).collect();
    let chaotic_like=pre.chaotic_like;
    let mut machine_work: Vec<u64>=if chaotic_like{vec![0u64;num_machines]}else{vec![]};
    let mut sum_work: u64=0;

    let mut job_ops_rem=vec![0usize;num_jobs];
    let mut job_op_ptr: Vec<*const OpInfo>=vec![std::ptr::null();num_jobs];
    let mut job_op_flex=vec![0usize;num_jobs];
    let mut job_op_has_machines=vec![false;num_jobs];
    let mut job_op_min_pt=vec![INF;num_jobs];
    let mut job_rem_min_raw=vec![0u64;num_jobs];
    let mut job_rem_min_u=vec![0.0;num_jobs];
    let mut job_rem_avg_u=vec![0.0;num_jobs];
    let mut job_bn_u=vec![0.0;num_jobs];
    let mut job_dens_u=vec![0.0;num_jobs];
    let mut job_next_u=vec![0.0;num_jobs];
    let mut job_flex_inv=vec![0.0;num_jobs];
    let mut job_flex_u=vec![0.0;num_jobs];

    let mut ready_jobs: Vec<usize> = Vec::with_capacity(num_jobs);
    let mut ready_pos: Vec<usize> = vec![usize::MAX; num_jobs];
    let mut in_ready: Vec<bool> = vec![false; num_jobs];
    let mut ready_heap: std::collections::BinaryHeap<std::cmp::Reverse<(u32, usize)>> =
        std::collections::BinaryHeap::new();
    let mut idle_machines: Vec<usize> = (0..num_machines).collect();
    let mut idle_pos: Vec<usize> = vec![0usize; num_machines];
    for (i, p) in idle_pos.iter_mut().enumerate() { *p = i; }
    let mut machine_heap: std::collections::BinaryHeap<std::cmp::Reverse<(u32, usize, u32)>> =
        std::collections::BinaryHeap::new();
    let mut machine_gen: Vec<u32> = vec![0u32; num_machines];
    let mut touched_machines: Vec<usize> = Vec::with_capacity(num_machines);
    let mut touched_gen: Vec<u32> = vec![0u32; num_machines];
    let mut cur_gen: u32 = 0;
    let mut top: Vec<Cand> = if k > 0 { Vec::with_capacity(k) } else { Vec::new() };
    let mut job_op_mask=vec![0u64;num_jobs];

    for j in 0..num_jobs {
        let job_len=pre.job_ops_len[j];
        if job_len == 0 { continue; }
        let product=job_product[j];
        let op=&pre.product_ops[product][0];
        let rem_min_raw=pre.product_suf_min[product][0] as u64;
        let rem_min=rem_min_raw as f64;
        let rem_min_n=rem_min/horizon_scale;
        let rem_avg_n=pre.product_suf_avg[product][0]/max_job_avg_work_scale;
        let bn_n=pre.product_suf_bn[product][0]/max_job_bn_scale;
        let density_n=((rem_min/(job_len as f64).max(1.0))/avg_op_min_scale).clamp(0.0,4.0);
        let next_min_n=(pre.product_next_min[product][0] as f64)/horizon_scale;
        let next_term_raw=(0.55*next_min_n+0.45*pre.product_next_flex_inv[product][0])*(1.0+0.30*density_n*pre.high_flex);
        let flex_inv=1.0/(op.flex as f64).max(1.0);
        let flex_term=flex_inv*flex_factor_nonneg;

        job_ops_rem[j]=job_len;
        job_op_ptr[j]=op as *const OpInfo;
        job_op_flex[j]=op.flex as usize;
        job_op_has_machines[j]=!op.machines.is_empty();
        job_op_min_pt[j]=op.min_pt;
        job_rem_min_raw[j]=rem_min_raw;
        job_rem_min_u[j]=if rem_min_n<=0.0{0.0}else{rem_min_n/(1.0+rem_min_n)};
        job_rem_avg_u[j]=if rem_avg_n<=0.0{0.0}else{rem_avg_n/(1.0+rem_avg_n)};
        job_bn_u[j]=if bn_n<=0.0{0.0}else{bn_n/(1.0+bn_n)};
        job_dens_u[j]=if density_n<=0.0{0.0}else{density_n/(1.0+density_n)};
        job_next_u[j]=if next_term_raw<=0.0{0.0}else{next_term_raw/(1.0+next_term_raw)};
        job_flex_inv[j]=flex_inv;
        job_flex_u[j]=if flex_term<=0.0{0.0}else{flex_term/(1.0+flex_term)};
        let mut mask=0u64;
        for &(m,_) in &op.machines { mask|=1u64<<(m&63); }
        job_op_mask[j]=mask;

        in_ready[j] = true;
        ready_pos[j] = ready_jobs.len();
        ready_jobs.push(j);
    }

    let advance_frontier = |time: &mut u32,
                                    ready_jobs: &mut Vec<usize>,
                                    ready_pos: &mut [usize],
                                    in_ready: &mut [bool],
                                    ready_heap: &mut std::collections::BinaryHeap<std::cmp::Reverse<(u32, usize)>>,
                                    job_next_op: &[usize],
                                    job_ready_time: &[u32],
                                    idle_machines: &mut Vec<usize>,
                                    idle_pos: &mut [usize],
                                    machine_heap: &mut std::collections::BinaryHeap<std::cmp::Reverse<(u32, usize, u32)>>,
                                    machine_avail: &[u32],
                                    machine_gen: &[u32]| -> Option<u32> {
        while let Some(std::cmp::Reverse((t, m, g))) = machine_heap.peek().copied() {
            if t > *time { break; }
            machine_heap.pop();
            if m >= idle_pos.len() || g != machine_gen[m] || machine_avail[m] != t || idle_pos[m] != usize::MAX { continue; }
            idle_pos[m] = idle_machines.len();
            idle_machines.push(m);
        }

        while let Some(std::cmp::Reverse((t, j))) = ready_heap.peek().copied() {
            if t > *time { break; }
            ready_heap.pop();
            if j >= in_ready.len() || in_ready[j] || job_next_op[j] >= pre.job_ops_len[j] || job_ready_time[j] != t { continue; }
            in_ready[j] = true;
            ready_pos[j] = ready_jobs.len();
            ready_jobs.push(j);
        }

        let next_machine_time = loop {
            let Some(std::cmp::Reverse((t, m, g))) = machine_heap.peek().copied() else { break None; };
            if t <= *time || m >= idle_pos.len() || g != machine_gen[m] || machine_avail[m] != t || idle_pos[m] != usize::MAX {
                machine_heap.pop();
                continue;
            }
            break Some(t);
        };

        let next_ready_time = loop {
            let Some(std::cmp::Reverse((t, j))) = ready_heap.peek().copied() else { break None; };
            if t <= *time || j >= in_ready.len() || in_ready[j] || job_next_op[j] >= pre.job_ops_len[j] || job_ready_time[j] != t {
                ready_heap.pop();
                continue;
            }
            break Some(t);
        };

        let nt = match (next_machine_time, next_ready_time) {
            (Some(a), Some(b)) => a.min(b),
            (Some(a), None) => a,
            (None, Some(b)) => b,
            (None, None) => return None,
        };
        *time = nt;

        while let Some(std::cmp::Reverse((t, m, g))) = machine_heap.peek().copied() {
            if t > nt { break; }
            machine_heap.pop();
            if m >= idle_pos.len() || g != machine_gen[m] || machine_avail[m] != t || idle_pos[m] != usize::MAX { continue; }
            idle_pos[m] = idle_machines.len();
            idle_machines.push(m);
        }

        while let Some(std::cmp::Reverse((t, j))) = ready_heap.peek().copied() {
            if t > nt { break; }
            ready_heap.pop();
            if j >= in_ready.len() || in_ready[j] || job_next_op[j] >= pre.job_ops_len[j] || job_ready_time[j] != t { continue; }
            in_ready[j] = true;
            ready_pos[j] = ready_jobs.len();
            ready_jobs.push(j);
        }

        Some(nt)
    };

    while remaining_ops > 0 {
        if idle_machines.is_empty() {
            advance_frontier(
                &mut time,
                &mut ready_jobs,
                &mut ready_pos,
                &mut in_ready,
                &mut ready_heap,
                &job_next_op,
                &job_ready_time,
                &mut idle_machines,
                &mut idle_pos,
                &mut machine_heap,
                &machine_avail,
                &machine_gen,
            ).ok_or_else(||anyhow!("Stalled"))?;
            continue;
        }

        touched_machines.clear();
        cur_gen=cur_gen.wrapping_add(1);
        if cur_gen==0{
            touched_gen.fill(0);
            cur_gen=1;
        }
        let progress=1.0-(remaining_ops as f64)/(pre.total_ops as f64).max(1.0);
        let cap_per_machine=if k==0{12usize}else{(k+6).min(12)};

        let mut idle_mask=0u64;
        for &m in &idle_machines { idle_mask|=1u64<<(m&63); }

        for &job in &ready_jobs {
            if job_op_mask[job]&idle_mask==0{continue;}
            let op_ptr=job_op_ptr[job];
            if op_ptr.is_null(){continue;}
            let op=unsafe{&*op_ptr};
            if !op.machines.iter().any(|&(m,_)| idle_pos[m]!=usize::MAX){continue;}
            let op_flex=job_op_flex[job];
            if op_flex==0||!job_op_has_machines[job]||job_op_min_pt[job]>=INF{continue;}
            let (best_end,second_end,best_cnt_total,best_cnt_idle)=best_second_and_counts(time,&machine_avail,op);
            if best_end>=INF||best_cnt_idle==0{continue;}

            let exact_only=op_flex<2||((flex_regime<0.34)&&!pre.chaotic_like)||(k==0&&progress<0.10&&best_cnt_total>1);
            let near_band=if exact_only{
                0u32
            }else{
                let base=((pre.avg_op_min*(0.35+0.30*pre.high_flex+0.28*pre.jobshopness+0.16*progress)).round() as u32).max(1);
                let regret_cap=if second_end>=INF{base.max(op.min_pt/2)}else{second_end.saturating_sub(best_end).min(base.max(1))};
                regret_cap.max(1)
            };
            let allow_end=best_end.saturating_add(near_band);
            if !op.machines.iter().any(|&(m,pt)| idle_pos[m]!=usize::MAX && time.saturating_add(pt)<=allow_end){continue;}

            let _op_idx=job_next_op[job];
            let _ops_rem=job_ops_rem[job]; let jb=if HAS_JOB_BIAS { job_bias[job] } else { 0.0 };
            let flex_inv=job_flex_inv[job]; let scarcity_urg=1.0/(best_cnt_total as f64).max(1.0);
            let regret=if second_end>=INF{pre.avg_op_min*2.6}else{(second_end-best_end) as f64};
            let regn=(regret/avg_op_min_scale).clamp(0.0,6.0); let rigidity=(0.60*flex_inv+0.40*scarcity_urg).clamp(0.0,2.5);
            let detour_mult=if best_cnt_total<=1{0.72}else if best_cnt_total==2{0.86}else{1.0};

            let flow_term=pre.flow_w*pre.job_flow_pref[job]*(0.65+0.70*(1.0-progress));
            let slack_u=if HAS_TARGET {
                let lb=(time as u64).saturating_add(job_rem_min_raw[job]);
                let slack=(target_mk as i64) - (lb as i64);
                let pos=(slack.max(0) as f64) / slack_scale; let neg=((-slack).max(0) as f64) / slack_scale;
                (1.0 / (1.0 + pos)).clamp(0.0, 1.0) + (0.35 * neg).min(3.0)
            } else { 0.0 };

            let rem_min_u=job_rem_min_u[job];
            let rem_avg_u=job_rem_avg_u[job];
            let bn_u=job_bn_u[job];
            let reg_u=if regn<=0.0{0.0}else{regn/(1.0+regn)};
            let dens_u=job_dens_u[job];
            let next_u=job_next_u[job];
            let end_n=(best_end as f64)/time_scale_scale;
            let end_u=if end_n<=0.0{0.0}else{end_n/(1.0+end_n)};
            let flex_u=job_flex_u[job];
            let sat_scarcity=if scarcity_urg<=0.0{0.0}else{scarcity_urg/(1.0+scarcity_urg)};
            let scarce_slack=scarcity_urg*slack_u;
            let scarce_reg=scarcity_urg*reg_u;
            let prog_gate=if progress<=0.0{0.0}else{progress/(1.0+progress)};
            let base_bias0=jb+flow_term;

            for &(m,pt) in &op.machines {
                if idle_pos[m]==usize::MAX{continue;}
                let end=time.saturating_add(pt); if end>allow_end{continue;}
                if touched_gen[m]!=cur_gen{
                    touched_gen[m]=cur_gen;
                    touched_machines.push(m);
                    demand[m]=0;
                    raw_by_machine[m].clear();
                }
                demand[m]=demand[m].saturating_add(1);
                let mp=if HAS_MACHINE_PENALTY { machine_penalty[m] } else { 0.0 }; let jitter=if k>0{rng.gen::<f64>()*1e-9}else{0.0};
                let load_n=machine_load[m]/avg_machine_load_scale;
                let proc_n=(pt as f64)/avg_op_min_scale;
                let mpen=mp.clamp(0.0,1.0);
                let pop=pre.machine_best_pop[m].clamp(0.0,1.2);
                let pop_pen=if pre.chaotic_like&&op_flex>=2{
                    (0.07+0.15*(1.0-progress)).clamp(0.05,0.24)*pop*pre.flex_factor
                }else{
                    0.0
                };
                let load_u=if load_n<=0.0{0.0}else{load_n/(1.0+load_n)};
                let proc_u=if proc_n<=0.0{0.0}else{proc_n/(1.0+proc_n)};
                let mpen_u=if mpen<=0.0{0.0}else{mpen/(1.0+mpen)};
                let end_gap=end.saturating_sub(best_end);
                let end_gap_n=(end_gap as f64)/avg_op_min_scale;
                let end_gap_u=if end_gap_n<=0.0{0.0}else{end_gap_n/(1.0+end_gap_n)};
                let preserve_pen=if op_flex>=2&&flex_regime>0.35{
                    (0.06+0.12*flex_regime.min(1.0)+0.08*progress)*pop*(1.0-flex_inv)
                }else{
                    0.0
                };
                let detour_pen=if end_gap>0{
                    end_gap_u*(0.55+0.45*rigidity+0.18*sat_scarcity)*detour_mult
                }else{
                    0.0
                };
                let detour_credit=if end_gap>0{
                    (0.08+0.10*pre.jobshopness+0.08*pre.high_flex)*(1.0-load_u)*(1.0-pop.min(1.0))
                }else{
                    0.0
                };
                let scarce_machine_bonus=if op_flex>=2&&flex_regime>0.35{
                    (0.03+0.06*progress)*(1.0-pop.min(1.0))*sat_scarcity
                }else{
                    0.0
                };
                let base_bias=base_bias0+jitter;
                let base0=match rule {
                    Rule::CriticalPath => {
                        let chain=rem_min_u*(1.0+next_u);
                        let urgent=scarce_slack*(1.0+scarce_reg*prog_gate);
                        chain+urgent+base_bias-end_u-pop_pen
                    }
                    Rule::MostWork => {
                        let work=rem_avg_u*(1.0+dens_u);
                        let smooth=work*(1.0+load_u);
                        smooth+base_bias-end_u-pop_pen
                    }
                    Rule::LeastFlex => {
                        let rigid=flex_u*(1.0+sat_scarcity);
                        rigid+rem_min_u+next_u+base_bias-end_u-pop_pen
                    }
                    Rule::ShortestProc => {
                        let short=0.0-proc_u;
                        short+rem_min_u*(1.0+next_u)+sat_scarcity+base_bias-end_u-pop_pen
                    }
                    Rule::Regret => {
                        let regret_focus=reg_u*(1.0+sat_scarcity)*(1.0+prog_gate);
                        regret_focus+rem_min_u+next_u+base_bias-end_u-pop_pen
                    }
                    Rule::EndTight => {
                        let tight=scarce_slack*(1.0+scarce_reg);
                        let chain=rem_min_u*(1.0+prog_gate)*(1.0+next_u);
                        let penal=end_u*(1.0+prog_gate)+proc_u+mpen_u*pre.flex_factor;
                        chain+tight+base_bias-penal-pop_pen
                    }
                    Rule::BnHeavy => {
                        let bn_focus=bn_u*(1.0+dens_u)*(1.0+bn_focus_u);
                        let chain=rem_min_u*(1.0+next_u);
                        let penal=end_u+proc_u+load_u*pre.flex_factor+mpen_u*pre.flex_factor;
                        bn_focus+chain+scarce_slack+reg_u+flex_u+base_bias-penal-pop_pen
                    }
                    Rule::Adaptive => {
                        let js=pre.jobshopness;
                        let fl=1.0-js;
                        if js>=fl{
                            let hard=reg_u*(1.0+scarce_reg)+flex_u+rem_min_u*(1.0+next_u);
                            hard+base_bias-(end_u+mpen_u*pre.flex_factor)-pop_pen
                        }else{
                            let flow=rem_avg_u*(1.0+dens_u)+(0.0-proc_u)+slack_u;
                            flow+base_bias-(end_u+load_u*pre.flex_factor)-pop_pen
                        }
                    }
                    Rule::FlexBalance => {
                        let flexible=flex_u*(1.0+sat_scarcity);
                        let chain=(rem_avg_u+rem_min_u)*(1.0+next_u);
                        let penal=end_u+load_u*pre.flex_factor+mpen_u*(1.0+pre.flex_factor);
                        flexible+chain+base_bias-penal-pop_pen
                    }
                    Rule::Reserve => {
                        let nxt=next_u*(1.0+dens_u);
                        let chain=rem_min_u*(1.0+sat_scarcity);
                        let penal=end_u+load_u*(1.0+pre.flex_factor)+proc_u;
                        nxt+chain+scarce_slack+base_bias-penal-pop_pen
                    }
                };
                let base=base0+scarce_machine_bonus+detour_credit-detour_pen-preserve_pen;
                push_top_k_raw(&mut raw_by_machine[m],RawCand{job,machine:m,pt,base_score:base,rigidity,reg_n:regn},cap_per_machine);
            }
        }

        let denom=(idle_machines.len() as f64).max(1.0);
        let (conflict_w,conflict_scale)=if chaotic_like{(-(0.05+0.08*(1.0-progress)).clamp(0.04,0.14),(0.95+0.20*pre.flex_factor).clamp(0.90,1.20))}else{((0.09+0.26*pre.jobshopness+0.11*pre.high_flex+0.16*(1.0-progress)).clamp(0.05,0.45),(0.90+0.40*pre.flex_factor).clamp(0.85,1.75))};
        let (bal_w,avg_work)=if chaotic_like{((0.030+0.070*(1.0-progress)).clamp(0.025,0.11),(sum_work as f64)/(num_machines as f64).max(1.0))}else{(0.0,0.0)};

        let mut best: Option<Cand>=None; top.clear();
        if touched_machines.len()>1{touched_machines.sort_unstable();}
        for &m in &touched_machines {
            let dem=demand[m] as f64; if dem<=0.0||raw_by_machine[m].is_empty(){continue;}
            let dem_n=((dem-1.0)/denom).clamp(0.0,2.5);
            let bal_pen=if chaotic_like&&bal_w>0.0{let denomw=(avg_work+(pre.avg_op_min*3.0).max(1.0)).max(1.0); let r=(machine_work[m] as f64)/denomw; let done_n=(r/(r+1.0)).clamp(0.0,1.0); -bal_w*done_n}else{0.0};
            let load_factor = (machine_load[m] as f64) / avg_machine_load_scale;
            let cs = conflict_scale * (1.0 - 0.30 * load_factor).clamp(0.40, 1.60);
            for rc in &raw_by_machine[m] {
                let rig=rc.rigidity.clamp(0.0,2.5); let regc=rc.reg_n.clamp(0.0,4.5);
                let mut boost=conflict_w * cs * dem_n * (1.15*rig+0.85*regc);
                if chaotic_like{boost=boost.max(-0.26);}
                let c=Cand{job:rc.job,machine:rc.machine,pt:rc.pt,score:rc.base_score+boost+bal_pen};
                if k==0{if best.map_or(true,|bb|c.score>bb.score){best=Some(c);}}else{push_top_k(&mut top,c,k);}
            }
        }

        let chosen=if k==0{
            match best{
                Some(c)=>c,
                None=>{
                    advance_frontier(
                        &mut time,
                        &mut ready_jobs,
                        &mut ready_pos,
                        &mut in_ready,
                        &mut ready_heap,
                        &job_next_op,
                        &job_ready_time,
                        &mut idle_machines,
                        &mut idle_pos,
                        &mut machine_heap,
                        &machine_avail,
                        &machine_gen,
                    ).ok_or_else(||anyhow!("Stalled"))?;
                    continue;
                }
            }
        }else{
            if top.is_empty(){
                advance_frontier(
                    &mut time,
                    &mut ready_jobs,
                    &mut ready_pos,
                    &mut in_ready,
                    &mut ready_heap,
                    &job_next_op,
                    &job_ready_time,
                    &mut idle_machines,
                    &mut idle_pos,
                    &mut machine_heap,
                    &machine_avail,
                    &machine_gen,
                ).ok_or_else(||anyhow!("Stalled"))?;
                continue;
            }
            if USE_ROUTE_PREF{
                let rp=route_pref.unwrap();
                let mut best_rb: Option<f64>=None;
                let mut best_idx=0usize;
                let mut keep_cnt=0usize;
                for (i,c) in top.iter().enumerate(){
                    let job=c.job;
                    if job_op_ptr[job].is_null(){continue;}
                    let op_idx=job_next_op[job];
                    let product=job_product[job];
                    let rb=route_pref_bonus_hfs(Some(rp),product,op_idx,c.machine);
                    match best_rb{
                        None=>{best_rb=Some(rb);best_idx=i;keep_cnt=1;}
                        Some(b)=>{
                            if rb>b{best_rb=Some(rb);best_idx=i;keep_cnt=1;}
                            else if rb==b{keep_cnt+=1;}
                        }
                    }
                }
                if keep_cnt==0{
                    choose_from_top_weighted(rng,&top)
                }else if keep_cnt==1{
                    top[best_idx]
                }else{
                    let best_rb=best_rb.unwrap();
                    let mut write=0usize;
                    for i in 0..top.len(){
                        let c=top[i];
                        let job=c.job;
                        if job_op_ptr[job].is_null(){continue;}
                        let op_idx=job_next_op[job];
                        let product=job_product[job];
                        if route_pref_bonus_hfs(Some(rp),product,op_idx,c.machine)==best_rb{
                            top[write]=c;
                            write+=1;
                        }
                    }
                    top.truncate(write);
                    choose_from_top_weighted(rng,&top)
                }
            }else{
                choose_from_top_weighted(rng,&top)
            }
        };

        let job=chosen.job; let machine=chosen.machine; let pt=chosen.pt;
        let product=job_product[job]; let _op_idx=job_next_op[job]; let op=unsafe{&*job_op_ptr[job]};
        let end_time=time.saturating_add(pt);

        in_ready[job] = false;
        let pos = ready_pos[job];
        if pos < ready_jobs.len() && ready_jobs[pos] == job {
            ready_jobs.swap_remove(pos);
            if pos < ready_jobs.len() {
                let moved = ready_jobs[pos];
                ready_pos[moved] = pos;
            }
        }
        ready_pos[job] = usize::MAX;

        let machine_pos = idle_pos[machine];
        if machine_pos < idle_machines.len() {
            idle_machines.swap_remove(machine_pos);
            if machine_pos < idle_machines.len() {
                let moved = idle_machines[machine_pos];
                idle_pos[moved] = machine_pos;
            }
        }
        idle_pos[machine] = usize::MAX;

        job_schedule[job].push((machine,time)); job_next_op[job]+=1; job_ready_time[job]=end_time; machine_avail[machine]=end_time; remaining_ops-=1;

        if job_next_op[job] < pre.job_ops_len[job] {
            let new_op_idx=job_next_op[job];
            let next_op=&pre.product_ops[product][new_op_idx];
            let rem_min_raw=pre.product_suf_min[product][new_op_idx] as u64;
            let rem_min=rem_min_raw as f64;
            let rem_min_n=rem_min/horizon_scale;
            let rem_avg_n=pre.product_suf_avg[product][new_op_idx]/max_job_avg_work_scale;
            let bn_n=pre.product_suf_bn[product][new_op_idx]/max_job_bn_scale;
            let ops_rem=pre.job_ops_len[job]-new_op_idx;
            let density_n=((rem_min/(ops_rem as f64).max(1.0))/avg_op_min_scale).clamp(0.0,4.0);
            let next_min_n=(pre.product_next_min[product][new_op_idx] as f64)/horizon_scale;
            let next_term_raw=(0.55*next_min_n+0.45*pre.product_next_flex_inv[product][new_op_idx])*(1.0+0.30*density_n*pre.high_flex);
            let flex_inv=1.0/(next_op.flex as f64).max(1.0);
            let flex_term=flex_inv*flex_factor_nonneg;

            job_ops_rem[job]=ops_rem;
            job_op_ptr[job]=next_op as *const OpInfo;
            job_op_flex[job]=next_op.flex as usize;
            job_op_has_machines[job]=!next_op.machines.is_empty();
            job_op_min_pt[job]=next_op.min_pt;
            job_rem_min_raw[job]=rem_min_raw;
            job_rem_min_u[job]=if rem_min_n<=0.0{0.0}else{rem_min_n/(1.0+rem_min_n)};
            job_rem_avg_u[job]=if rem_avg_n<=0.0{0.0}else{rem_avg_n/(1.0+rem_avg_n)};
            job_bn_u[job]=if bn_n<=0.0{0.0}else{bn_n/(1.0+bn_n)};
            job_dens_u[job]=if density_n<=0.0{0.0}else{density_n/(1.0+density_n)};
            job_next_u[job]=if next_term_raw<=0.0{0.0}else{next_term_raw/(1.0+next_term_raw)};
            job_flex_inv[job]=flex_inv;
            job_flex_u[job]=if flex_term<=0.0{0.0}else{flex_term/(1.0+flex_term)};
            let mut mask=0u64;
            for &(m,_) in &next_op.machines { mask|=1u64<<(m&63); }
            job_op_mask[job]=mask;

            if end_time==time{
                in_ready[job]=true;
                ready_pos[job]=ready_jobs.len();
                ready_jobs.push(job);
            }else{
                ready_heap.push(std::cmp::Reverse((end_time, job)));
            }
        } else {
            job_op_mask[job]=0;
            job_ops_rem[job]=0;
            job_op_ptr[job]=std::ptr::null();
            job_op_flex[job]=0;
            job_op_has_machines[job]=false;
            job_op_min_pt[job]=INF;
            job_rem_min_raw[job]=0;
            job_rem_min_u[job]=0.0;
            job_rem_avg_u[job]=0.0;
            job_bn_u[job]=0.0;
            job_dens_u[job]=0.0;
            job_next_u[job]=0.0;
            job_flex_inv[job]=0.0;
            job_flex_u[job]=0.0;
        }

        machine_gen[machine]=machine_gen[machine].wrapping_add(1);
        if end_time==time{
            idle_pos[machine]=idle_machines.len();
            idle_machines.push(machine);
        }else{
            machine_heap.push(std::cmp::Reverse((end_time, machine, machine_gen[machine])));
        }

        if chaotic_like{machine_work[machine]=machine_work[machine].saturating_add(pt as u64);sum_work=sum_work.saturating_add(pt as u64);}
        if op.min_pt<INF&&op.flex>0&&!op.machines.is_empty(){let delta=(op.min_pt as f64)/(op.flex as f64).max(1.0);if delta>0.0{for &(mm,_) in &op.machines{let v=machine_load[mm]-delta;machine_load[mm]=if v>0.0{v}else{0.0};}}}
    }

    let mk=machine_avail.into_iter().max().unwrap_or(0);
    Ok((Solution{job_schedule},mk))
}

fn construct_solution_conflict(
    challenge: &Challenge, pre: &Pre, rule: Rule, k: usize, target_mk: Option<u32>,
    rng: &mut SmallRng, job_bias: Option<&[f64]>, machine_penalty: Option<&[f64]>,
    route_pref: Option<&RoutePrefLite>, route_w: f64, horizon: f64, time_scale: f64,
) -> Result<(Solution, u32)> {
    let empty: &[f64] = &[];
    let routed = if route_w > 0.0 { route_pref } else { None };

    if let Some(tgt) = target_mk {
        if let Some(jb) = job_bias {
            if let Some(mp) = machine_penalty {
                if let Some(rp) = routed {
                    construct_solution_conflict_mode::<true,true,true,true>(challenge,pre,rule,k,tgt,rng,jb,mp,Some(rp),horizon,time_scale)
                } else {
                    construct_solution_conflict_mode::<true,true,true,false>(challenge,pre,rule,k,tgt,rng,jb,mp,None,horizon,time_scale)
                }
            } else if let Some(rp) = routed {
                construct_solution_conflict_mode::<true,true,false,true>(challenge,pre,rule,k,tgt,rng,jb,empty,Some(rp),horizon,time_scale)
            } else {
                construct_solution_conflict_mode::<true,true,false,false>(challenge,pre,rule,k,tgt,rng,jb,empty,None,horizon,time_scale)
            }
        } else if let Some(mp) = machine_penalty {
            if let Some(rp) = routed {
                construct_solution_conflict_mode::<true,false,true,true>(challenge,pre,rule,k,tgt,rng,empty,mp,Some(rp),horizon,time_scale)
            } else {
                construct_solution_conflict_mode::<true,false,true,false>(challenge,pre,rule,k,tgt,rng,empty,mp,None,horizon,time_scale)
            }
        } else if let Some(rp) = routed {
            construct_solution_conflict_mode::<true,false,false,true>(challenge,pre,rule,k,tgt,rng,empty,empty,Some(rp),horizon,time_scale)
        } else {
            construct_solution_conflict_mode::<true,false,false,false>(challenge,pre,rule,k,tgt,rng,empty,empty,None,horizon,time_scale)
        }
    } else if let Some(jb) = job_bias {
        if let Some(mp) = machine_penalty {
            if let Some(rp) = routed {
                construct_solution_conflict_mode::<false,true,true,true>(challenge,pre,rule,k,0,rng,jb,mp,Some(rp),horizon,time_scale)
            } else {
                construct_solution_conflict_mode::<false,true,true,false>(challenge,pre,rule,k,0,rng,jb,mp,None,horizon,time_scale)
            }
        } else if let Some(rp) = routed {
            construct_solution_conflict_mode::<false,true,false,true>(challenge,pre,rule,k,0,rng,jb,empty,Some(rp),horizon,time_scale)
        } else {
            construct_solution_conflict_mode::<false,true,false,false>(challenge,pre,rule,k,0,rng,jb,empty,None,horizon,time_scale)
        }
    } else if let Some(mp) = machine_penalty {
        if let Some(rp) = routed {
            construct_solution_conflict_mode::<false,false,true,true>(challenge,pre,rule,k,0,rng,empty,mp,Some(rp),horizon,time_scale)
        } else {
            construct_solution_conflict_mode::<false,false,true,false>(challenge,pre,rule,k,0,rng,empty,mp,None,horizon,time_scale)
        }
    } else if let Some(rp) = routed {
        construct_solution_conflict_mode::<false,false,false,true>(challenge,pre,rule,k,0,rng,empty,empty,Some(rp),horizon,time_scale)
    } else {
        construct_solution_conflict_mode::<false,false,false,false>(challenge,pre,rule,k,0,rng,empty,empty,None,horizon,time_scale)
    }
}

#[derive(Clone)]
struct EliteParams {
    jb: Vec<f64>,
    mp: Vec<f64>,
    rp: RoutePrefLite,
    score: u32,
}

fn normalize_elite(elite: &mut Vec<EliteParams>, cap: usize) {
    if elite.is_empty() {
        return;
    }
    if elite.len() <= 1 {
        if elite.len() > cap {
            elite.truncate(cap);
        }
        return;
    }

    #[inline]
    fn elite_sig64(e: &EliteParams) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut hasher = std::collections::hash_map::DefaultHasher::new();

        for (i, v) in e.jb.iter().enumerate() {
            (i as u32).hash(&mut hasher);
            v.to_bits().hash(&mut hasher);
        }
        for (i, v) in e.mp.iter().enumerate() {
            (i as u32).hash(&mut hasher);
            v.to_bits().hash(&mut hasher);
        }
        for (p, ops) in e.rp.iter().enumerate() {
            for (o, r) in ops.iter().enumerate() {
                (p as u32).hash(&mut hasher);
                (o as u32).hash(&mut hasher);
                r.best_m.hash(&mut hasher);
                r.second_m.hash(&mut hasher);
                r.best_w.hash(&mut hasher);
                r.second_w.hash(&mut hasher);
            }
        }

        hasher.finish()
    }

    #[inline]
    fn dist(a: u64, b: u64) -> u32 {
        (a ^ b).count_ones()
    }

    let mut view: Vec<(u32, u64, usize)> = elite
        .iter()
        .enumerate()
        .map(|(idx, e)| (e.score, elite_sig64(e), idx))
        .collect();
    view.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

    let best_sig = view[0].1;

    let cand: Vec<(u32, u32, u64, usize)> = view
        .iter()
        .map(|(s, sg, idx)| (*s, dist(*sg, best_sig), *sg, *idx))
        .collect();

    let mut keep = vec![true; cand.len()];
    for i in 0..cand.len() {
        if !keep[i] {
            continue;
        }
        for j in 0..cand.len() {
            if i == j || !keep[i] {
                continue;
            }
            let (si, di, sgi, _) = cand[i];
            let (sj, dj, sgj, _) = cand[j];

            let no_worse = sj <= si && dj >= di;
            let strictly_better = sj < si || dj > di;
            if no_worse && strictly_better {
                if sj == si && dj == di && sgj > sgi {
                    continue;
                }
                keep[i] = false;
            }
        }
    }

    let mut skyline: Vec<(u32, u64, usize)> = Vec::new();
    for (i, k) in keep.iter().copied().enumerate() {
        if k {
            let (s, _d, sg, idx) = cand[i];
            skyline.push((s, sg, idx));
        }
    }
    skyline.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

    let mut selected: Vec<(u32, u64, usize)> = Vec::new();
    selected.push(view[0]);

    #[inline]
    fn already_selected(selected: &[(u32, u64, usize)], idx: usize) -> bool {
        selected.iter().any(|x| x.2 == idx)
    }

    while selected.len() < cap && selected.len() < elite.len() {
        let mut best_pick: Option<(u32, u64, usize, u32)> = None;
        for &(s, sg, idx) in &skyline {
            if already_selected(&selected, idx) {
                continue;
            }
            let mut md = u32::MAX;
            for &(_ss, ssg, _ii) in &selected {
                md = md.min(dist(sg, ssg));
            }
            match best_pick {
                None => best_pick = Some((s, sg, idx, md)),
                Some((bs, bsg, _bidx, bmd)) => {
                    if md > bmd || (md == bmd && (s < bs || (s == bs && sg < bsg))) {
                        best_pick = Some((s, sg, idx, md));
                    }
                }
            }
        }
        if let Some((s, sg, idx, _)) = best_pick {
            selected.push((s, sg, idx));
        } else {
            break;
        }
    }

    while selected.len() < cap && selected.len() < elite.len() {
        let mut best_pick: Option<(u32, u64, usize, u32)> = None;
        for &(s, sg, idx) in &view {
            if already_selected(&selected, idx) {
                continue;
            }
            let mut md = u32::MAX;
            for &(_ss, ssg, _ii) in &selected {
                md = md.min(dist(sg, ssg));
            }
            match best_pick {
                None => best_pick = Some((s, sg, idx, md)),
                Some((bs, bsg, _bidx, bmd)) => {
                    if md > bmd || (md == bmd && (s < bs || (s == bs && sg < bsg))) {
                        best_pick = Some((s, sg, idx, md));
                    }
                }
            }
        }
        if let Some((s, sg, idx, _)) = best_pick {
            selected.push((s, sg, idx));
        } else {
            break;
        }
    }

    let mut new_elite: Vec<EliteParams> = selected
        .into_iter()
        .map(|(_s, _sg, idx)| elite[idx].clone())
        .collect();
    new_elite.sort_by_key(|e| e.score);

    if new_elite.len() > cap {
        new_elite.truncate(cap);
    }
    *elite = new_elite;
}

fn pick_elite_idx(rng: &mut SmallRng, elite: &[EliteParams]) -> usize {
    let len = elite.len(); if len <= 1 { return 0; }
    let a = rng.gen_range(0..len); let b = rng.gen_range(0..len);
    if elite[a].score <= elite[b].score { a } else { b }
}

fn pick_top_idx(rng: &mut SmallRng, top: &[(Solution, u32)]) -> usize {
    let len = top.len(); if len <= 1 { return 0; }
    let a = rng.gen_range(0..len); let b = rng.gen_range(0..len);
    if top[a].1 <= top[b].1 { a } else { b }
}

#[inline]
fn solution_sig64(sol: &Solution) -> u64 {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    for (j, ops) in sol.job_schedule.iter().enumerate() {
        for (o, (m, _t)) in ops.iter().enumerate() {
            std::hash::Hash::hash(&(j, o, *m), &mut hasher);
        }
    }
    std::hash::Hasher::finish(&hasher)
}

#[inline]
fn pick_diverse_top_solution(best: &Solution, top: &[(Solution, u32)], scan: usize) -> Option<usize> {
    if top.is_empty() || scan == 0 { return None; }
    let sig_best = solution_sig64(best);
    let lim = scan.min(top.len());
    let mut best_idx: Option<usize> = None;
    let mut best_dist: u32 = 0;
    for i in 0..lim {
        let sig_i = solution_sig64(&top[i].0);
        let dist = (sig_best ^ sig_i).count_ones();
        if best_idx.is_none() || dist > best_dist {
            best_idx = Some(i);
            best_dist = dist;
        }
    }
    best_idx
}

#[inline]
fn seed_sig_distance(exact_a: u64, coarse_a: u64, exact_b: u64, coarse_b: u64) -> u32 {
    let d_exact = (exact_a ^ exact_b).count_ones();
    let d_coarse = (coarse_a ^ coarse_b).count_ones();
    d_exact.saturating_add(d_coarse.saturating_mul(2))
}

#[inline]
fn exact_solution_sig64(sol: &Solution) -> u64 {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    for (j, ops) in sol.job_schedule.iter().enumerate() {
        for (o, (m, t)) in ops.iter().enumerate() {
            std::hash::Hash::hash(&(j, o, *m, *t), &mut hasher);
        }
    }
    std::hash::Hasher::finish(&hasher)
}


fn select_seed_portfolio_indices(
    best_sol: Option<&Solution>,
    best_mk: u32,
    top: &[(Solution, u32)],
    scan_limit: usize,
    seed_cap: usize,
    quality_band: u32,
) -> Vec<usize> {
    if top.is_empty() || seed_cap == 0 {
        return Vec::new();
    }
    let scan = scan_limit.min(top.len());
    let best_exact = best_sol.map(exact_solution_sig64);
    let best_coarse = best_sol.map(solution_sig64);
    let mut exact_sigs: Vec<u64> = Vec::with_capacity(scan);
    let mut coarse_sigs: Vec<u64> = Vec::with_capacity(scan);
    for i in 0..scan {
        exact_sigs.push(exact_solution_sig64(&top[i].0));
        coarse_sigs.push(solution_sig64(&top[i].0));
    }

    let build_pool = |limit_mk: Option<u32>| -> Vec<usize> {
        let mut best_by_sig: Vec<(u64, usize)> = Vec::with_capacity(scan);
        for i in 0..scan {
            let keep = match limit_mk {
                Some(lim) => top[i].1 <= lim || best_exact.map_or(false, |sig| exact_sigs[i] == sig),
                None => true,
            };
            if !keep {
                continue;
            }
            let sig = exact_sigs[i];
            let mut found = false;
            for (s, best_i) in &mut best_by_sig {
                if *s == sig {
                    if top[i].1 < top[*best_i].1 {
                        *best_i = i;
                    }
                    found = true;
                    break;
                }
            }
            if !found {
                best_by_sig.push((sig, i));
            }
        }
        let mut pool: Vec<usize> = best_by_sig.into_iter().map(|(_, idx)| idx).collect();
        pool.sort_by(|&a, &b| top[a].1.cmp(&top[b].1).then_with(|| a.cmp(&b)));
        pool
    };

    let mut pool = build_pool(Some(best_mk.saturating_add(quality_band.max(1))));
    if pool.len() < seed_cap.min(4) {
        pool = build_pool(None);
    }
    if pool.is_empty() {
        return Vec::new();
    }

    let mut out: Vec<usize> = Vec::with_capacity(seed_cap.min(pool.len()));
    let incumbent_idx = best_exact
        .and_then(|sig| pool.iter().copied().find(|&i| exact_sigs[i] == sig))
        .unwrap_or(pool[0]);
    out.push(incumbent_idx);

    if out.len() < seed_cap {
        if let Some(idx) = pool.iter().copied().find(|&i| i != incumbent_idx) {
            out.push(idx);
        }
    }

    if out.len() < seed_cap {
        let ref_exact = best_exact.unwrap_or(exact_sigs[incumbent_idx]);
        let ref_coarse = best_coarse.unwrap_or(coarse_sigs[incumbent_idx]);
        let mut best_pick: Option<(usize, u32, u32)> = None;
        for &i in &pool {
            if out.contains(&i) {
                continue;
            }
            let dist = seed_sig_distance(ref_exact, ref_coarse, exact_sigs[i], coarse_sigs[i]);
            match best_pick {
                None => best_pick = Some((i, dist, top[i].1)),
                Some((bi, bd, bmk)) => {
                    if dist > bd || (dist == bd && (top[i].1 < bmk || (top[i].1 == bmk && i < bi))) {
                        best_pick = Some((i, dist, top[i].1));
                    }
                }
            }
        }
        if let Some((idx, _, _)) = best_pick {
            out.push(idx);
        }
    }

    if out.len() < seed_cap {
        let ref_exact = best_exact.unwrap_or(exact_sigs[incumbent_idx]);
        let ref_coarse = best_coarse.unwrap_or(coarse_sigs[incumbent_idx]);
        let close_limit = best_mk.saturating_add((quality_band / 2).max(1));
        let mut best_pick: Option<(usize, u32, u32)> = None;
        for &i in &pool {
            if out.contains(&i) || top[i].1 > close_limit {
                continue;
            }
            let dist = seed_sig_distance(ref_exact, ref_coarse, exact_sigs[i], coarse_sigs[i]);
            match best_pick {
                None => best_pick = Some((i, dist, top[i].1)),
                Some((bi, bd, bmk)) => {
                    if dist > bd || (dist == bd && (top[i].1 < bmk || (top[i].1 == bmk && i < bi))) {
                        best_pick = Some((i, dist, top[i].1));
                    }
                }
            }
        }
        if let Some((idx, _, _)) = best_pick {
            out.push(idx);
        }
    }

    let target_len = seed_cap.min(pool.len());
    while out.len() < target_len {
        let mut best_pick: Option<(usize, u32, u32)> = None;
        for &i in &pool {
            if out.contains(&i) {
                continue;
            }
            let mut min_dist = u32::MAX;
            for &j in &out {
                min_dist = min_dist.min(seed_sig_distance(exact_sigs[i], coarse_sigs[i], exact_sigs[j], coarse_sigs[j]));
            }
            match best_pick {
                None => best_pick = Some((i, min_dist, top[i].1)),
                Some((bi, bd, bmk)) => {
                    if min_dist > bd || (min_dist == bd && (top[i].1 < bmk || (top[i].1 == bmk && i < bi))) {
                        best_pick = Some((i, min_dist, top[i].1));
                    }
                }
            }
        }
        if let Some((idx, _, _)) = best_pick {
            out.push(idx);
        } else {
            break;
        }
    }
    out
}

fn maybe_add_elite(elite: &mut Vec<EliteParams>, cand: EliteParams, cap: usize) {
    if elite.is_empty() { elite.push(cand); return; }
    if elite.len() < cap { elite.push(cand); normalize_elite(elite, cap); return; }
    normalize_elite(elite, cap);
    let worst = elite.last().map(|e| e.score).unwrap_or(u32::MAX);
    if cand.score < worst {
        if let Some(last) = elite.last_mut() { *last = cand; } else { elite.push(cand); }
        normalize_elite(elite, cap);
    }
}

fn commit_best(save_solution: &dyn Fn(&Solution) -> Result<()>, best_mk: &mut u32, best_sol: &mut Option<Solution>, sol: &Solution, mk: u32) -> Result<bool> {
    if mk < *best_mk { *best_mk = mk; *best_sol = Some(sol.clone()); save_solution(sol)?; Ok(true) } else { Ok(false) }
}

fn cached_cbm(pre: &Pre, challenge: &Challenge, sol: &Solution, p1: usize, p2: usize, p3: usize, cache: &mut DetCache) -> Result<Option<(Solution, u32)>> {
    let key = (exact_solution_sig64(sol), p1, p2, p3, 0u8);
    if let Some(hit) = cache.get(&key) { return Ok(hit.clone()); }
    let res = critical_block_move_local_search_ex(pre, challenge, sol, p1, p2, p3)?;
    if cache.len() >= 1024 { cache.clear(); }
    cache.insert(key, res.clone());
    Ok(res)
}

fn cached_gr(pre: &Pre, challenge: &Challenge, sol: &Solution, cache: &mut DetCache) -> Result<Option<(Solution, u32)>> {
    let key = (exact_solution_sig64(sol), 0usize, 0usize, 0usize, 1u8);
    if let Some(hit) = cache.get(&key) { return Ok(hit.clone()); }
    let res = greedy_reassign_pass(pre, challenge, sol)?;
    if cache.len() >= 1024 { cache.clear(); }
    cache.insert(key, res.clone());
    Ok(res)
}

fn maybe_intensify_ls(pre: &Pre, challenge: &Challenge, rng: &mut SmallRng, sol: &Solution, mk: u32, best_mk: u32, target_margin: u32, stuck: usize, late: bool, cache: &mut DetCache) -> Result<Option<(Solution, u32)>> {
    let flex = (pre.high_flex + pre.jobshopness).clamp(0.0, 1.5);
    let near_best = mk <= best_mk.saturating_add((target_margin / 3).max(1));
    let very_near_best = mk <= best_mk.saturating_add((target_margin / 6).max(1));
    let do_ls = if mk < best_mk { late || stuck > 20 || flex >= 0.12 || rng.gen::<f64>() < 0.55 }
        else if very_near_best && (late || stuck > 80) { rng.gen::<f64>() < (0.05 + 0.05 * flex).clamp(0.04, 0.11) }
        else if near_best && stuck > 140 { rng.gen::<f64>() < (0.035 + 0.045 * flex).clamp(0.03, 0.085) }
        else { false };
    if !do_ls { return Ok(None); }
    let (p1, p2, p3) = if mk < best_mk { let bump = if flex > 0.60 { 1.0 } else { 0.0 }; (38 + (6.0 * bump) as usize, 60 + (10.0 * bump) as usize, 12) }
        else if stuck > 180 { (30, 48, 10) } else { (24, 36, 8) };

    let chain_on = flex > 0.52 && (mk < best_mk || (very_near_best && (late || stuck > 110)));
    if chain_on {
        let mut best: Option<(Solution, u32)> = None;

        if let Some((s1, m1)) = cached_gr(pre, challenge, sol, cache)? {
            if m1 < mk && best.as_ref().map_or(true, |b| m1 < b.1) {
                best = Some((s1.clone(), m1));
            }
            if let Some((s2, m2)) = cached_cbm(pre, challenge, &s1, p1, p2, p3, cache)? {
                if m2 < mk && best.as_ref().map_or(true, |b| m2 < b.1) {
                    best = Some((s2, m2));
                }
            }
        }

        let need_cbm_branch = best.is_none() || flex < 0.85;
        if need_cbm_branch {
            if let Some((s1, m1)) = cached_cbm(pre, challenge, sol, p1, p2, p3, cache)? {
                if m1 < mk && best.as_ref().map_or(true, |b| m1 < b.1) {
                    best = Some((s1.clone(), m1));
                }
                if m1 <= mk.saturating_add((target_margin / 8).max(1)) {
                    if let Some((s2, m2)) = cached_gr(pre, challenge, &s1, cache)? {
                        if m2 < mk && best.as_ref().map_or(true, |b| m2 < b.1) {
                            best = Some((s2, m2));
                        }
                    }
                }
            }
        }
        let widen = match best.as_ref() {
            Some((_, bm)) => {
                let gain_min = (pre.avg_op_min.max(1.0) as u32).max(1);
                *bm < mk && mk.saturating_sub(*bm) >= gain_min && (stuck > 60 || mk < best_mk)
            }
            None => false,
        };
        if widen {
            let cur = match best.as_ref() {
                Some((bs, bm)) => Some((bs.clone(), *bm)),
                None => None,
            };
            if let Some((bs, bm)) = cur {
                let p1b = (p1 as f64 * 1.25) as usize;
                let p2b = (p2 as f64 * 1.20) as usize;
                if let Some((s3, m3)) = cached_cbm(pre, challenge, &bs, p1b, p2b, p3, cache)? {
                    if m3 < bm {
                        best = Some((s3, m3));
                    }
                }
            }
        }
        return Ok(best);
    }

    if flex > 0.62 && near_best && late && rng.gen::<f64>() < 0.35 {
        if let Some(res) = cached_gr(pre, challenge, sol, cache)? {
            return Ok(Some(res));
        }
    }

    let first = cached_cbm(pre, challenge, sol, p1, p2, p3, cache)?;
    match first {
        Some((s1, m1)) if m1 < mk => {
            let gain_min = (pre.avg_op_min.max(1.0) as u32).max(1);
            if mk.saturating_sub(m1) >= gain_min && (stuck > 60 || mk < best_mk) {
                let p1b = (p1 as f64 * 1.25) as usize;
                let p2b = (p2 as f64 * 1.20) as usize;
                if let Some((s2, m2)) = cached_cbm(pre, challenge, &s1, p1b, p2b, p3, cache)? {
                    if m2 < m1 {
                        return Ok(Some((s2, m2)));
                    }
                }
            }
            Ok(Some((s1, m1)))
        }
        other => Ok(other),
    }
}

fn maybe_escape_ls(
    pre: &Pre,
    challenge: &Challenge,
    rng: &mut SmallRng,
    top_solutions: &[(Solution, u32)],
    best_sol: &Solution,
    scan: usize,
    stuck: usize,
    flex01: f64,
    cache: &mut DetCache,
) -> Result<Option<(Solution, u32)>> {
    if top_solutions.is_empty() || stuck < 60 {
        return Ok(None);
    }
    let p = (0.040 + 0.060 * flex01 + 0.040 * ((stuck as f64) / 160.0).clamp(0.0, 1.0)).clamp(0.04, 0.14);
    if rng.gen::<f64>() >= p {
        return Ok(None);
    }

    let idx = pick_diverse_top_solution(best_sol, top_solutions, scan)
        .unwrap_or_else(|| pick_top_idx(rng, top_solutions));
    let base = &top_solutions[idx].0;

    let bump = if flex01 > 0.55 { 1.0 } else { 0.0 };
    let p1 = (34.0 + 8.0 * bump) as usize;
    let p2 = (56.0 + 10.0 * bump) as usize;
    let p3 = (10.0 + 2.0 * bump) as usize;
    let base_mk = top_solutions[idx].1;
    let first = cached_cbm(pre, challenge, base, p1, p2, p3, cache)?;
    match first {
        Some((s1, m1)) if m1 < base_mk => {
            let p1b = (p1 as f64 * 1.20) as usize;
            let p2b = (p2 as f64 * 1.15) as usize;
            if let Some((s2, m2)) = cached_cbm(pre, challenge, &s1, p1b, p2b, p3, cache)? {
                if m2 < m1 {
                    return Ok(Some((s2, m2)));
                }
            }
            Ok(Some((s1, m1)))
        }
        other => Ok(other),
    }
}

fn greedy_reassign_try_node(
    pre: &Pre,
    ds: &mut DisjSchedule,
    buf: &mut EvalBuf,
    job_pred_node: &[usize],
    machine_pred_node: &[usize],
    machine_succ_node: &[usize],
    tails: &[u32],
    cur_starts: &mut Vec<u32>,
    current_mk: &mut u32,
    node: usize,
) -> Result<bool> {
    let job=ds.node_job[node]; let op_idx=ds.node_op[node]; let product=pre.job_products[job];
    let op_info=&pre.product_ops[product][op_idx]; if op_info.machines.len()<=1{return Ok(false);}
    let cur_machine=ds.node_machine[node]; let cur_pt=ds.node_pt[node];
    let old_pos=match ds.machine_seq[cur_machine].iter().position(|&x|x==node){Some(p)=>p,None=>return Ok(false)};
    let cur_start=cur_starts[node];
    let mut best_m=cur_machine; let mut best_pt=cur_pt; let mut best_mk=*current_mk; let mut best_ins_pos=0usize;

    {
        let seq=&mut ds.machine_seq[cur_machine];
        seq[old_pos..].rotate_left(1);
        seq.pop();
    }

    for &(new_m,new_pt) in &op_info.machines {
        if new_m==cur_machine{continue;}
        ds.node_machine[node]=new_m; ds.node_pt[node]=new_pt;
        let target_len=ds.machine_seq[new_m].len();
        let mut positions=find_insert_positions_hfs(ds,cur_starts.as_slice(),node,new_m,job_pred_node);
        let mut sorted_pos=target_len;
        for (k,&nd) in ds.machine_seq[new_m].iter().enumerate(){if cur_starts[nd]>=cur_start{sorted_pos=k;break;}}
        for p in [sorted_pos, sorted_pos.saturating_sub(1), target_len] {
            if p<=target_len&&!positions.contains(&p){positions.push(p);}
        }
        if target_len>2 {
            let mid=(sorted_pos+target_len)/2;
            if mid<=target_len&&!positions.contains(&mid){positions.push(mid);}
        }
        if positions.len()>7{positions.truncate(7);}

        for insert_pos in positions {
            let ins=insert_pos.min(ds.machine_seq[new_m].len());
            let est_mk=estimate_reassign_hfs(ds,cur_starts.as_slice(),tails,node,new_m,new_pt,ins,job_pred_node,machine_pred_node,machine_succ_node);
            if est_mk>=best_mk{continue;}
            {
                let seq=&mut ds.machine_seq[new_m];
                seq.insert(ins,node);
            }
            if let Some((test_mk,_))=eval_disj(ds,buf){if test_mk<best_mk{best_mk=test_mk;best_m=new_m;best_pt=new_pt;best_ins_pos=ins;}}
            {
                let seq=&mut ds.machine_seq[new_m];
                seq.remove(ins);
            }
        }
    }

    if best_m!=cur_machine {
        let ins=best_ins_pos.min(ds.machine_seq[best_m].len());
        {
            let seq=&mut ds.machine_seq[best_m];
            seq.insert(ins,node);
        }
        ds.node_machine[node]=best_m; ds.node_pt[node]=best_pt;
        let Some((mk_now,_))=eval_disj(ds,buf) else{return Err(anyhow!("Stalled greedy reassign"))};
        *current_mk=mk_now; cur_starts.clone_from(&buf.start);
        Ok(true)
    } else {
        let seq=&mut ds.machine_seq[cur_machine];
        seq.push(node);
        seq[old_pos..].rotate_right(1);
        ds.node_machine[node]=cur_machine; ds.node_pt[node]=cur_pt;
        Ok(false)
    }
}

fn greedy_reassign_pass(pre: &Pre, challenge: &Challenge, base_sol: &Solution) -> Result<Option<(Solution, u32)>> {
    let mut ds=build_disj_from_solution(pre,challenge,base_sol)?; let mut buf=EvalBuf::new(ds.n); let n=ds.n;
    let Some((mut current_mk,_))=eval_disj(&ds,&mut buf) else{return Ok(None)};
    let initial_mk=current_mk;
    let mut job_pred_node=vec![NONE_USIZE;n];
    for j in 0..ds.num_jobs {
        let base=ds.job_offsets[j];
        let end=ds.job_offsets[j+1];
        for k in (base+1)..end { job_pred_node[k]=k-1; }
    }
    let mut machine_pred_node=vec![NONE_USIZE;n];
    let mut machine_succ_node=vec![NONE_USIZE;n];
    let mut cur_starts=buf.start.clone();
    let flex01=(pre.high_flex+pre.jobshopness).clamp(0.0,1.5);
    let focus_base=((pre.avg_op_min*(1.8+1.2*flex01)).max(1.0)) as u32;
    let max_rounds=if flex01>0.60{12}else{10};
    let mut rounds=0usize;
    let mut improved_any=false;

    while rounds<max_rounds {
        rounds+=1;
        let Some((mk_now,_))=eval_disj_topo(&ds,&mut buf) else{return Ok(None)};
        current_mk=mk_now; cur_starts.clone_from(&buf.start);
        let tails=compute_tails_hfs(&ds,&buf);
        machine_pred_node.fill(NONE_USIZE);
        for seq in &ds.machine_seq {
            for i in 1..seq.len() {
                machine_pred_node[seq[i]]=seq[i-1];
            }
        }
        machine_succ_node.copy_from_slice(&buf.machine_succ);

        let build_order = |focused: bool, ds_ref: &DisjSchedule, cur_starts_ref: &[u32], current_mk_val: u32, tails_ref: &[u32]| -> Vec<usize> {
            let mut order: Vec<(usize,u32,u16,usize,usize)> = Vec::with_capacity(n);
            for node in 0..n {
                let job=ds_ref.node_job[node]; let op_idx=ds_ref.node_op[node]; let product=pre.job_products[job];
                let op_info=&pre.product_ops[product][op_idx];
                let flex=op_info.machines.len();
                if flex<=1{continue;}
                let cur_machine=ds_ref.node_machine[node];
                let path=cur_starts_ref[node].saturating_add(ds_ref.node_pt[node]).saturating_add(tails_ref[node]);
                let slack=current_mk_val.saturating_sub(path);
                if focused && flex01>0.55 {
                    let extra=(flex.saturating_sub(2).min(3) as u32).saturating_mul((pre.avg_op_min.max(1.0) as u32).max(1));
                    if slack>focus_base.saturating_add(extra){continue;}
                }
                let pop=(pre.machine_best_pop[cur_machine].clamp(0.0,1.0)*1000.0) as u16;
                let mach_len=ds_ref.machine_seq[cur_machine].len();
                order.push((node,slack,pop,flex,mach_len));
            }
            order.sort_by(|a,b|a.1.cmp(&b.1).then_with(||b.2.cmp(&a.2)).then_with(||b.3.cmp(&a.3)).then_with(||b.4.cmp(&a.4)).then_with(||a.0.cmp(&b.0)));
            order.into_iter().map(|x|x.0).collect()
        };

        let mut moved=false;

        if flex01>0.55 {
            let mut order=build_order(true, &ds, cur_starts.as_slice(), current_mk, &tails);
            if !order.is_empty() {
                let cap=((n/3).max(24)).min(order.len());
                order.truncate(cap);
                for node in order {
                    if greedy_reassign_try_node(pre,&mut ds,&mut buf,&job_pred_node,&machine_pred_node,&machine_succ_node,&tails,&mut cur_starts,&mut current_mk,node)? {
                        improved_any=true; moved=true; break;
                    }
                }
            }
        }

        if !moved {
            for node in build_order(false, &ds, cur_starts.as_slice(), current_mk, &tails) {
                if greedy_reassign_try_node(pre,&mut ds,&mut buf,&job_pred_node,&machine_pred_node,&machine_succ_node,&tails,&mut cur_starts,&mut current_mk,node)? {
                    improved_any=true; moved=true; break;
                }
            }
        }

        if !moved { break; }
    }

    if !improved_any||current_mk>=initial_mk{return Ok(None);}
    let Some((mk_now,_))=eval_disj(&ds,&mut buf) else{return Ok(None)};
    current_mk=mk_now;
    if current_mk>=initial_mk{return Ok(None);}
    let sol=disj_to_solution(pre,&ds,&buf.start)?; Ok(Some((sol,current_mk)))
}

fn compute_tails_hfs(ds: &DisjSchedule, buf: &EvalBuf) -> Vec<u32> {
    let n = ds.n;
    debug_assert_eq!(buf.topo.len(), n);
    let mut tails = vec![0u32; n];
    for &nd in buf.topo.iter().rev() {
        let mut after = 0u32;
        let js = ds.job_succ[nd];
        if js != NONE_USIZE {
            after = after.max(ds.node_pt[js].saturating_add(tails[js]));
        }
        let ms = buf.machine_succ[nd];
        if ms != NONE_USIZE {
            after = after.max(ds.node_pt[ms].saturating_add(tails[ms]));
        }
        tails[nd] = after;
    }
    tails
}

#[inline]
fn estimate_swap_hfs(
    u: usize,
    v: usize,
    heads: &[u32],
    tails: &[u32],
    pt: &[u32],
    job_pred: &[usize],
    job_succ: &[usize],
    machine_pred: &[usize],
    machine_succ: &[usize],
) -> u32 {
    let mp_u = machine_pred[u];
    let ms_v = machine_succ[v];
    let jp_v = job_pred[v];
    let jp_u = job_pred[u];
    let js_u = job_succ[u];
    let js_v = job_succ[v];
    let r_mp_u = if mp_u != NONE_USIZE { heads[mp_u].saturating_add(pt[mp_u]) } else { 0 };
    let r_jp_v = if jp_v != NONE_USIZE { heads[jp_v].saturating_add(pt[jp_v]) } else { 0 };
    let new_r_v = r_jp_v.max(r_mp_u);
    let r_jp_u = if jp_u != NONE_USIZE { heads[jp_u].saturating_add(pt[jp_u]) } else { 0 };
    let new_r_u = r_jp_u.max(new_r_v.saturating_add(pt[v]));
    let q_js_u = if js_u != NONE_USIZE { pt[js_u].saturating_add(tails[js_u]) } else { 0 };
    let q_ms_v = if ms_v != NONE_USIZE { pt[ms_v].saturating_add(tails[ms_v]) } else { 0 };
    let new_q_u = q_js_u.max(q_ms_v);
    let q_js_v = if js_v != NONE_USIZE { pt[js_v].saturating_add(tails[js_v]) } else { 0 };
    let new_q_v = q_js_v.max(pt[u].saturating_add(new_q_u));
    new_r_v.saturating_add(pt[v]).saturating_add(new_q_v).max(new_r_u.saturating_add(pt[u]).saturating_add(new_q_u))
}

#[inline]
fn estimate_reassign_hfs(
    ds: &DisjSchedule,
    heads: &[u32],
    tails: &[u32],
    node: usize,
    new_machine: usize,
    new_pt: u32,
    insert_pos: usize,
    job_pred: &[usize],
    machine_pred: &[usize],
    machine_succ: &[usize],
) -> u32 {
    let jp = job_pred[node];
    let js = ds.job_succ[node];
    let old_mp = machine_pred[node];
    let old_ms = machine_succ[node];
    let jp_end = if jp != NONE_USIZE { heads[jp].saturating_add(ds.node_pt[jp]) } else { 0 };
    let new_seq = &ds.machine_seq[new_machine];
    let new_mp_end = if insert_pos > 0 && !new_seq.is_empty() {
        let pred = new_seq[(insert_pos - 1).min(new_seq.len() - 1)];
        heads[pred].saturating_add(ds.node_pt[pred])
    } else {
        0
    };
    let new_end = jp_end.max(new_mp_end).saturating_add(new_pt);
    let js_tail = if js != NONE_USIZE { ds.node_pt[js].saturating_add(tails[js]) } else { 0 };
    let new_ms_tail = if insert_pos < new_seq.len() {
        let succ = new_seq[insert_pos];
        ds.node_pt[succ].saturating_add(tails[succ])
    } else {
        0
    };
    let node_path = new_end.saturating_add(js_tail.max(new_ms_tail));
    let old_reconnect = if old_mp != NONE_USIZE && old_ms != NONE_USIZE {
        let old_mp_end = heads[old_mp].saturating_add(ds.node_pt[old_mp]);
        old_mp_end.saturating_add(ds.node_pt[old_ms]).saturating_add(tails[old_ms])
    } else {
        0
    };
    node_path.max(old_reconnect)
}

fn find_insert_positions_hfs(ds: &DisjSchedule, starts: &[u32], node: usize, new_machine: usize, job_pred: &[usize]) -> Vec<usize> {
    let seq = &ds.machine_seq[new_machine];
    let len = seq.len();
    if len == 0 {
        return vec![0];
    }
    let jp = job_pred[node];
    let job_pred_end = if jp != NONE_USIZE { starts[jp].saturating_add(ds.node_pt[jp]) } else { 0 };
    let cur_start = starts[node];
    let mut pos_after_jp = len;
    for (i, &nd) in seq.iter().enumerate() {
        if starts[nd] > job_pred_end {
            pos_after_jp = i;
            break;
        }
    }
    let mut pos_by_cur = len;
    for (i, &nd) in seq.iter().enumerate() {
        if starts[nd] >= cur_start {
            pos_by_cur = i;
            break;
        }
    }
    let mut out: Vec<usize> = Vec::with_capacity(6);
    for p in [pos_after_jp, pos_after_jp.saturating_sub(1), pos_by_cur, pos_by_cur.saturating_sub(1), 0, len] {
        if p <= len && !out.contains(&p) {
            out.push(p);
        }
    }
    if out.is_empty() {
        out.push(len);
    }
    if out.len() > 6 {
        out.truncate(6);
    }
    out
}

#[derive(Clone, Copy)]
enum MoveHfs {
    Swap { machine: usize, pos: usize },
    Reassign { node: usize, new_machine: usize, new_pt: u32, insert_pos: usize },
}

fn bottleneck_bridge_repair(
    pre: &Pre,
    challenge: &Challenge,
    base_sol: &Solution,
    _seed_mk: u32,
    max_machines: usize,
    max_rounds: usize,
) -> Result<Option<(Solution, u32)>> {
    let Ok(mut ds) = build_disj_from_solution(pre, challenge, base_sol) else {
        return Ok(None);
    };
    let mut buf = EvalBuf::new(ds.n);
    let Some((mut current_mk, _)) = eval_disj(&ds, &mut buf) else {
        return Ok(None);
    };
    let initial_mk = current_mk;
    let n = ds.n;
    if n == 0 || ds.num_machines == 0 {
        return Ok(None);
    }

    let mut job_pred_node = vec![NONE_USIZE; n];
    for j in 0..ds.num_jobs {
        let base = ds.job_offsets[j];
        let end = ds.job_offsets[j + 1];
        for k in (base + 1)..end {
            job_pred_node[k] = k - 1;
        }
    }
    let mut node_product = vec![0usize; n];
    let mut node_op_idx = vec![0usize; n];
    let mut node_flex = vec![0usize; n];
    let mut node_op_valid = vec![false; n];
    for node in 0..n {
        let job = ds.node_job[node];
        let product = pre.job_products[job];
        let op_idx = ds.node_op[node];
        node_product[node] = product;
        node_op_idx[node] = op_idx;
        if op_idx < pre.product_ops[product].len() {
            node_op_valid[node] = true;
            node_flex[node] = pre.product_ops[product][op_idx].machines.len();
        }
    }

    let flex01 = (pre.high_flex + pre.jobshopness).clamp(0.0, 1.5);
    let near_slack = ((pre.avg_op_min * (0.80 + 0.75 * flex01)).round() as u32).max(1);
    let swap_limit_per_machine = if flex01 < 0.40 { 8usize } else { 5usize };
    let reassign_node_cap = if flex01 > 0.70 { 8usize } else if flex01 > 0.35 { 6usize } else { 3usize };
    let alt_machine_cap = if flex01 > 0.70 { 3usize } else { 2usize };
    let eval_cap = if flex01 > 0.60 { 84usize } else { 60usize };
    let rounds = max_rounds.max(1);
    let mut improved_any = false;
    let mut crit = vec![false; n];
    let mut near = vec![false; n];
    let mut selected_mask = vec![false; ds.num_machines];

    for _round in 0..rounds {
        let Some((mk_now, mk_node)) = eval_disj_topo(&ds, &mut buf) else {
            return Ok(None);
        };
        current_mk = mk_now;
        let cur_starts = buf.start.clone();
        let tails = compute_tails_hfs(&ds, &buf);

        crit.fill(false);
        near.fill(false);
        let mut u = mk_node;
        while u != NONE_USIZE {
            crit[u] = true;
            u = buf.best_pred[u];
        }
        for node in 0..n {
            let path = cur_starts[node].saturating_add(ds.node_pt[node]).saturating_add(tails[node]);
            if current_mk.saturating_sub(path) <= near_slack {
                near[node] = true;
            }
        }

        let mut machine_scores: Vec<(u32, u32, u32, usize)> = Vec::new();
        for m in 0..ds.num_machines {
            let seq = &ds.machine_seq[m];
            if seq.is_empty() {
                continue;
            }
            let mut crit_cnt = 0u32;
            let mut near_cnt = 0u32;
            let mut adj_cnt = 0u32;
            for i in 0..seq.len() {
                let nd = seq[i];
                if crit[nd] { crit_cnt += 1; }
                if near[nd] { near_cnt += 1; }
                if i + 1 < seq.len() {
                    let nx = seq[i + 1];
                    if (crit[nd] || near[nd]) && (crit[nx] || near[nx]) {
                        adj_cnt += 1;
                    }
                }
            }
            let score = crit_cnt
                .saturating_mul(10)
                .saturating_add(near_cnt.saturating_mul(4))
                .saturating_add(adj_cnt.saturating_mul(5))
                .saturating_add(seq.len().min(6) as u32);
            if score > 0 {
                machine_scores.push((score, crit_cnt, near_cnt, m));
            }
        }
        machine_scores.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)).then_with(|| a.3.cmp(&b.3)));
        if machine_scores.is_empty() {
            break;
        }

        selected_mask.fill(false);
        let top_score = machine_scores[0].0;
        let mut selected_machines: Vec<usize> = Vec::with_capacity(max_machines.min(ds.num_machines));
        for &(score, crit_cnt, near_cnt, m) in &machine_scores {
            if selected_machines.len() >= max_machines.max(1) {
                break;
            }
            if !selected_machines.is_empty() && score.saturating_mul(3).saturating_add(1) < top_score.saturating_mul(2) {
                break;
            }
            if crit_cnt == 0 && near_cnt < 2 {
                continue;
            }
            selected_mask[m] = true;
            selected_machines.push(m);
        }
        if selected_machines.is_empty() {
            break;
        }

        let mut best_move: Option<MoveHfs> = None;
        let mut best_move_mk = current_mk;
        let mut evals = 0usize;

        for &m in &selected_machines {
            if ds.machine_seq[m].len() <= 1 {
                continue;
            }
            let mut ranked_pos: Vec<(u32, usize)> = Vec::new();
            for pos in 0..(ds.machine_seq[m].len() - 1) {
                let a = ds.machine_seq[m][pos];
                let b = ds.machine_seq[m][pos + 1];
                let mut rank = 0u32;
                if crit[a] { rank += 6; }
                if crit[b] { rank += 6; }
                if near[a] { rank += 3; }
                if near[b] { rank += 3; }
                if rank == 0 {
                    continue;
                }
                if pos > 0 {
                    let p = ds.machine_seq[m][pos - 1];
                    if crit[p] || near[p] { rank += 1; }
                }
                if pos + 2 < ds.machine_seq[m].len() {
                    let s = ds.machine_seq[m][pos + 2];
                    if crit[s] || near[s] { rank += 1; }
                }
                ranked_pos.push((rank, pos));
            }
            ranked_pos.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            let lim = ranked_pos.len().min(swap_limit_per_machine);
            for &(_, pos) in ranked_pos.iter().take(lim) {
                ds.machine_seq[m].swap(pos, pos + 1);
                evals += 1;
                if let Some((test_mk, _)) = eval_disj(&ds, &mut buf) {
                    if test_mk < best_move_mk {
                        best_move_mk = test_mk;
                        best_move = Some(MoveHfs::Swap { machine: m, pos });
                    }
                }
                ds.machine_seq[m].swap(pos, pos + 1);
                if evals >= eval_cap {
                    break;
                }
            }
            if evals >= eval_cap {
                break;
            }
        }

        if evals < eval_cap && reassign_node_cap > 0 {
            let mut ranked_nodes: Vec<(u32, usize, usize)> = Vec::new();
            for &m in &selected_machines {
                for &node in &ds.machine_seq[m] {
                    let flex = node_flex[node];
                    if flex <= 1 {
                        continue;
                    }
                    let path = cur_starts[node].saturating_add(ds.node_pt[node]).saturating_add(tails[node]);
                    let slack = current_mk.saturating_sub(path);
                    let pri = if crit[node] { 0 } else if near[node] { slack } else { slack.saturating_add(near_slack) };
                    ranked_nodes.push((pri, flex, node));
                }
            }
            ranked_nodes.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| b.1.cmp(&a.1)).then_with(|| a.2.cmp(&b.2)));

            let node_lim = ranked_nodes.len().min(reassign_node_cap);
            for &(_, _, node) in ranked_nodes.iter().take(node_lim) {
                if !node_op_valid[node] {
                    continue;
                }
                let product = node_product[node];
                let op_idx = node_op_idx[node];
                let op_info = &pre.product_ops[product][op_idx];
                let cur_machine = ds.node_machine[node];
                let cur_pt = ds.node_pt[node];
                let old_pos = match ds.machine_seq[cur_machine].iter().position(|&x| x == node) {
                    Some(p) => p,
                    None => continue,
                };

                {
                    let seq = &mut ds.machine_seq[cur_machine];
                    seq[old_pos..].rotate_left(1);
                    seq.pop();
                }

                let mut alt_machines: Vec<(usize, u32)> = op_info.machines.iter().copied().filter(|(mm, _)| *mm != cur_machine).collect();
                alt_machines.sort_by(|a, b| {
                    let ka = (if selected_mask[a.0] { 1u8 } else { 0u8 }, ds.machine_seq[a.0].len(), a.1, a.0);
                    let kb = (if selected_mask[b.0] { 1u8 } else { 0u8 }, ds.machine_seq[b.0].len(), b.1, b.0);
                    ka.cmp(&kb)
                });

                for &(new_m, new_pt) in alt_machines.iter().take(alt_machine_cap) {
                    ds.node_machine[node] = new_m;
                    ds.node_pt[node] = new_pt;
                    let target_len = ds.machine_seq[new_m].len();
                    let mut positions = find_insert_positions_hfs(&ds, &cur_starts, node, new_m, &job_pred_node);
                    for p in [0usize, target_len / 2, target_len] {
                        if p <= target_len && !positions.contains(&p) {
                            positions.push(p);
                        }
                    }
                    if positions.len() > 6 {
                        positions.truncate(6);
                    }

                    for insert_pos in positions {
                        let ins = insert_pos.min(ds.machine_seq[new_m].len());
                        {
                            let seq = &mut ds.machine_seq[new_m];
                            seq.insert(ins, node);
                        }
                        evals += 1;
                        if let Some((test_mk, _)) = eval_disj(&ds, &mut buf) {
                            if test_mk < best_move_mk {
                                best_move_mk = test_mk;
                                best_move = Some(MoveHfs::Reassign { node, new_machine: new_m, new_pt, insert_pos: ins });
                            }
                        }
                        {
                            let seq = &mut ds.machine_seq[new_m];
                            seq.remove(ins);
                        }
                        if evals >= eval_cap {
                            break;
                        }
                    }
                    if evals >= eval_cap {
                        break;
                    }
                }

                {
                    let seq = &mut ds.machine_seq[cur_machine];
                    seq.insert(old_pos.min(seq.len()), node);
                }
                ds.node_machine[node] = cur_machine;
                ds.node_pt[node] = cur_pt;

                if evals >= eval_cap {
                    break;
                }
            }
        }

        if best_move_mk >= current_mk {
            break;
        }

        match best_move {
            Some(MoveHfs::Swap { machine, pos }) => {
                ds.machine_seq[machine].swap(pos, pos + 1);
            }
            Some(MoveHfs::Reassign { node, new_machine, new_pt, insert_pos }) => {
                let old_machine = ds.node_machine[node];
                if let Some(op) = ds.machine_seq[old_machine].iter().position(|&x| x == node) {
                    ds.machine_seq[old_machine].remove(op);
                }
                let ins = insert_pos.min(ds.machine_seq[new_machine].len());
                ds.machine_seq[new_machine].insert(ins, node);
                ds.node_machine[node] = new_machine;
                ds.node_pt[node] = new_pt;
            }
            None => break,
        }

        let Some((mk_after, _)) = eval_disj(&ds, &mut buf) else {
            return Ok(None);
        };
        if mk_after >= current_mk {
            break;
        }
        current_mk = mk_after;
        improved_any = true;
    }

    if !improved_any || current_mk >= initial_mk {
        return Ok(None);
    }
    let Some((mk_now, _)) = eval_disj(&ds, &mut buf) else {
        return Ok(None);
    };
    current_mk = mk_now;
    if current_mk >= initial_mk {
        return Ok(None);
    }
    let sol = disj_to_solution(pre, &ds, &buf.start)?;
    Ok(Some((sol, current_mk)))
}

fn tabu_ils_hfs(
    pre: &Pre,
    challenge: &Challenge,
    seed_sol: &Solution,
    seed_mk: u32,
    max_iters: usize,
    tenure_base: usize,
    stagnation_limit: usize,
    reassign_every: usize,
) -> Result<(Solution, u32)> {
    let Ok(mut ds) = build_disj_from_solution(pre, challenge, seed_sol) else {
        return Ok((seed_sol.clone(), seed_mk));
    };
    let mut buf = EvalBuf::new(ds.n);
    let n = ds.n;
    let Some((initial_mk, _)) = eval_disj(&ds, &mut buf) else {
        return Ok((seed_sol.clone(), seed_mk));
    };
    let mut best_mk = initial_mk.min(seed_mk);
    let mut best_ds = ds.clone();
    let tenure = tenure_base.max(5);
    let tenure_delta = (tenure / 3).max(2);
    let kick_threshold = (stagnation_limit * 2 / 3).max(50);
    let aspiration_margin = ((pre.avg_op_min * (0.45 + 0.35 * pre.high_flex + 0.25 * pre.jobshopness)).round() as u32).max(1);
    let recent_window_base = (tenure * 2).clamp(8, 64);
    let freq_decay_every = (12usize + tenure).clamp(12, 28);
    let mut tabu_swap: HashMap<(usize, usize), usize> = HashMap::with_capacity_and_hasher(tenure * 8, seeded_hasher(&challenge.seed));
    let mut tabu_reassign: HashMap<(usize, usize), usize> = HashMap::with_capacity_and_hasher(tenure * 4, seeded_hasher(&challenge.seed));
    let mut job_pred_node = vec![NONE_USIZE; n];
    for j in 0..ds.num_jobs {
        let base = ds.job_offsets[j];
        let end = ds.job_offsets[j + 1];
        for k in (base + 1)..end {
            job_pred_node[k] = k - 1;
        }
    }
    let mut node_op_ref: Vec<Option<&OpInfo>> = vec![None; n];
    let mut node_flex = vec![0usize; n];
    for node in 0..n {
        let job = ds.node_job[node];
        let product = pre.job_products[job];
        let op_idx = ds.node_op[node];
        if op_idx < pre.product_ops[product].len() {
            let op_info = &pre.product_ops[product][op_idx];
            node_flex[node] = op_info.machines.len();
            node_op_ref[node] = Some(op_info);
        }
    }
    let mut no_improve = 0usize;
    let mut kicks_left = 5usize;
    let mut pseed: u64 = (challenge.seed[0] as u64).wrapping_mul(0x9E3779B97F4A7C15)
        ^ (initial_mk as u64).wrapping_shl(16)
        ^ (n as u64).wrapping_mul(0x517CC1B727220A95);
    let mut machine_pred_node = vec![NONE_USIZE; n];
    let mut crit_gen = vec![0u32; n];
    let mut cur_crit_gen: u32 = 0;
    let mut job_touch_iter = vec![usize::MAX; ds.num_jobs];
    let mut machine_touch_iter = vec![usize::MAX; ds.num_machines];
    let mut job_freq = vec![0u16; ds.num_jobs];
    let mut machine_freq = vec![0u16; ds.num_machines];

    for iter in 0..max_iters {
        if no_improve >= stagnation_limit {
            if kicks_left == 0 {
                break;
            }
            ds = best_ds.clone();
            if eval_disj(&ds, &mut buf).is_none() {
                break;
            }
            no_improve = 0;
            kicks_left -= 1;
            tabu_swap.clear();
            tabu_reassign.clear();
            continue;
        }

        if no_improve > 0 && no_improve % kick_threshold == 0 && kicks_left > 0 {
            let Some((_, kick_mk_node)) = eval_disj(&ds, &mut buf) else { break };
            cur_crit_gen = cur_crit_gen.wrapping_add(1);
            if cur_crit_gen == 0 {
                crit_gen.fill(0);
                cur_crit_gen = 1;
            }
            let mut u = kick_mk_node;
            while u != NONE_USIZE {
                crit_gen[u] = cur_crit_gen;
                u = buf.best_pred[u];
            }
            let mut kick_swaps: Vec<(usize, usize)> = Vec::new();
            for m in 0..ds.num_machines {
                if ds.machine_seq[m].len() <= 1 {
                    continue;
                }
                for i in 0..(ds.machine_seq[m].len() - 1) {
                    if crit_gen[ds.machine_seq[m][i]] == cur_crit_gen || crit_gen[ds.machine_seq[m][i + 1]] == cur_crit_gen {
                        kick_swaps.push((m, i));
                    }
                }
            }
            if !kick_swaps.is_empty() {
                let kick_strength = 3 + (no_improve / kick_threshold).min(3);
                for _ in 0..kick_strength {
                    pseed ^= pseed.wrapping_shl(13);
                    pseed ^= pseed.wrapping_shr(7);
                    pseed ^= pseed.wrapping_shl(17);
                    let (m, pos) = kick_swaps[(pseed as usize) % kick_swaps.len()];
                    if pos + 1 < ds.machine_seq[m].len() {
                        ds.machine_seq[m].swap(pos, pos + 1);
                    }
                }
            }
            kicks_left -= 1;
            continue;
        }

        if iter > 0 && iter % freq_decay_every == 0 {
            for v in &mut job_freq { *v /= 2; }
            for v in &mut machine_freq { *v /= 2; }
        }

        let Some((cur_mk, mk_node)) = eval_disj_topo(&ds, &mut buf) else { break };
        if cur_mk < best_mk {
            best_mk = cur_mk;
            best_ds = ds.clone();
            no_improve = 0;
            kicks_left = kicks_left.max(3);
        } else {
            no_improve += 1;
        }

        let tails = compute_tails_hfs(&ds, &buf);
        machine_pred_node.fill(NONE_USIZE);
        for seq in &ds.machine_seq {
            for i in 1..seq.len() {
                machine_pred_node[seq[i]] = seq[i - 1];
            }
        }

        cur_crit_gen = cur_crit_gen.wrapping_add(1);
        if cur_crit_gen == 0 {
            crit_gen.fill(0);
            cur_crit_gen = 1;
        }
        let mut u = mk_node;
        while u != NONE_USIZE {
            crit_gen[u] = cur_crit_gen;
            u = buf.best_pred[u];
        }

        let react = (no_improve / kick_threshold).min(3);
        let tenure_eff = tenure + react * tenure_delta;
        let recent_window = recent_window_base + react * 4;

        let age_since = |last: usize| -> usize {
            if last == usize::MAX { recent_window + 1 } else { iter.saturating_sub(last) }
        };

        let mut best_move: Option<MoveHfs> = None;
        let mut best_move_rank = u32::MAX;
        let mut fallback_move: Option<MoveHfs> = None;
        let mut fallback_rank = u32::MAX;

        for m in 0..ds.num_machines {
            if ds.machine_seq[m].len() <= 1 {
                continue;
            }
            let mut i = 0usize;
            while i < ds.machine_seq[m].len() {
                if crit_gen[ds.machine_seq[m][i]] != cur_crit_gen {
                    i += 1;
                    continue;
                }
                let bstart = i;
                let mut bend = i;
                while bend + 1 < ds.machine_seq[m].len() {
                    let x = ds.machine_seq[m][bend];
                    let y = ds.machine_seq[m][bend + 1];
                    if crit_gen[y] != cur_crit_gen {
                        break;
                    }
                    let end_x = buf.start[x].saturating_add(ds.node_pt[x]);
                    if buf.start[y] != end_x {
                        break;
                    }
                    bend += 1;
                }
                if bend > bstart {
                    let block_len = bend - bstart + 1;
                    let swap_positions = if block_len >= 3 { [bstart, bend - 1] } else { [bstart, NONE_USIZE] };
                    let num_swaps = if block_len >= 3 { 2 } else { 1 };
                    for si in 0..num_swaps {
                        let pos = swap_positions[si];
                        if pos == NONE_USIZE || pos + 1 >= ds.machine_seq[m].len() {
                            continue;
                        }
                        let node_u = ds.machine_seq[m][pos];
                        let node_v = ds.machine_seq[m][pos + 1];
                        let job_u = ds.node_job[node_u];
                        let job_v = ds.node_job[node_v];
                        let est_mk = estimate_swap_hfs(node_u, node_v, &buf.start, &tails, &ds.node_pt, &job_pred_node, &ds.job_succ, &machine_pred_node, &buf.machine_succ);
                        let key = (node_u.min(node_v), node_u.max(node_v));
                        let is_tabu = tabu_swap.get(&key).map_or(false, |&exp| iter < exp);
                        let age_ju = age_since(job_touch_iter[job_u]);
                        let age_jv = age_since(job_touch_iter[job_v]);
                        let age_m = age_since(machine_touch_iter[m]);
                        let recent_hits =
                            (if age_ju < recent_window { 1u32 } else { 0u32 }) +
                            (if age_jv < recent_window { 1u32 } else { 0u32 }) +
                            (if age_m < recent_window { 1u32 } else { 0u32 });
                        let freq_pen = ((machine_freq[m] as u32) + ((job_freq[job_u] as u32 + job_freq[job_v] as u32 + 1) / 2)).min(18);
                        let recent_pen = (2 * recent_hits).min(8);
                        let novelty = recent_hits <= 1 || age_ju + age_jv + age_m > recent_window.saturating_mul(2);
                        let aspiration = est_mk < best_mk || (est_mk <= best_mk.saturating_add(aspiration_margin) && novelty);
                        let tabu_pen = if is_tabu && !aspiration { aspiration_margin.min(12) } else { 0 };
                        let rank = est_mk.saturating_add(freq_pen).saturating_add(recent_pen).saturating_add(tabu_pen);
                        if (!is_tabu || aspiration) && rank < best_move_rank {
                            best_move_rank = rank;
                            best_move = Some(MoveHfs::Swap { machine: m, pos });
                        }
                        if rank < fallback_rank {
                            fallback_rank = rank;
                            fallback_move = Some(MoveHfs::Swap { machine: m, pos });
                        }
                    }
                }
                i = bend + 1;
            }
        }

        if iter % reassign_every == 0 {
            for node in 0..n {
                if crit_gen[node] != cur_crit_gen || node_flex[node] <= 1 {
                    continue;
                }
                let Some(op_info) = node_op_ref[node] else {
                    continue;
                };
                let job = ds.node_job[node];
                let cur_machine = ds.node_machine[node];
                for &(new_m, new_pt) in &op_info.machines {
                    if new_m == cur_machine {
                        continue;
                    }
                    let key = (node, new_m);
                    let is_tabu = tabu_reassign.get(&key).map_or(false, |&exp| iter < exp);
                    let positions = find_insert_positions_hfs(&ds, &buf.start, node, new_m, &job_pred_node);
                    for insert_pos in positions {
                        let est_mk = estimate_reassign_hfs(&ds, &buf.start, &tails, node, new_m, new_pt, insert_pos, &job_pred_node, &machine_pred_node, &buf.machine_succ);
                        let age_job = age_since(job_touch_iter[job]);
                        let age_old = age_since(machine_touch_iter[cur_machine]);
                        let age_new = age_since(machine_touch_iter[new_m]);
                        let recent_hits =
                            (if age_job < recent_window { 1u32 } else { 0u32 }) +
                            (if age_old < recent_window { 1u32 } else { 0u32 }) +
                            (if age_new < recent_window { 1u32 } else { 0u32 });
                        let freq_pen = ((job_freq[job] as u32) + (machine_freq[new_m] as u32) + ((machine_freq[cur_machine] as u32 + 1) / 2)).min(20);
                        let recent_pen = (2 * recent_hits).min(8);
                        let novelty = recent_hits <= 1 || age_job + age_old + age_new > recent_window.saturating_mul(2);
                        let aspiration = est_mk < best_mk || (est_mk <= best_mk.saturating_add(aspiration_margin) && novelty);
                        let tabu_pen = if is_tabu && !aspiration { aspiration_margin.min(12) } else { 0 };
                        let rank = est_mk.saturating_add(freq_pen).saturating_add(recent_pen).saturating_add(tabu_pen);
                        if (!is_tabu || aspiration) && rank < best_move_rank {
                            best_move_rank = rank;
                            best_move = Some(MoveHfs::Reassign { node, new_machine: new_m, new_pt, insert_pos });
                        }
                        if rank < fallback_rank {
                            fallback_rank = rank;
                            fallback_move = Some(MoveHfs::Reassign { node, new_machine: new_m, new_pt, insert_pos });
                        }
                    }
                }
            }
        }

        match best_move.or(fallback_move) {
            Some(MoveHfs::Swap { machine, pos }) => {
                let node_a = ds.machine_seq[machine][pos];
                let node_b = ds.machine_seq[machine][pos + 1];
                let job_a = ds.node_job[node_a];
                let job_b = ds.node_job[node_b];
                let age_a = age_since(job_touch_iter[job_a]);
                let age_b = age_since(job_touch_iter[job_b]);
                let age_m = age_since(machine_touch_iter[machine]);
                ds.machine_seq[machine].swap(pos, pos + 1);
                pseed ^= pseed.wrapping_shl(13);
                pseed ^= pseed.wrapping_shr(7);
                pseed ^= pseed.wrapping_shl(17);
                let offset = (pseed % ((2 * tenure_delta + 1) as u64)) as usize;
                let base_tenure = (tenure_eff + offset).saturating_sub(tenure_delta);
                let recent_bonus =
                    (if age_a < recent_window { 1usize } else { 0usize }) +
                    (if age_b < recent_window { 1usize } else { 0usize }) +
                    (if age_m < recent_window { 1usize } else { 0usize });
                let freq_bonus = ((job_freq[job_a] as usize + job_freq[job_b] as usize + machine_freq[machine] as usize) / 5).min(4);
                let this_tenure = base_tenure + 1 + recent_bonus + freq_bonus;
                tabu_swap.insert((node_a.min(node_b), node_a.max(node_b)), iter + this_tenure);
                job_touch_iter[job_a] = iter;
                job_touch_iter[job_b] = iter;
                machine_touch_iter[machine] = iter;
                job_freq[job_a] = job_freq[job_a].saturating_add(1);
                job_freq[job_b] = job_freq[job_b].saturating_add(1);
                machine_freq[machine] = machine_freq[machine].saturating_add(1);
            }
            Some(MoveHfs::Reassign { node, new_machine, new_pt, insert_pos }) => {
                let old_machine = ds.node_machine[node];
                let job = ds.node_job[node];
                let age_job = age_since(job_touch_iter[job]);
                let age_old = age_since(machine_touch_iter[old_machine]);
                let age_new = age_since(machine_touch_iter[new_machine]);
                if let Some(op) = ds.machine_seq[old_machine].iter().position(|&x| x == node) {
                    ds.machine_seq[old_machine].remove(op);
                }
                let ins = insert_pos.min(ds.machine_seq[new_machine].len());
                ds.machine_seq[new_machine].insert(ins, node);
                ds.node_machine[node] = new_machine;
                ds.node_pt[node] = new_pt;
                pseed ^= pseed.wrapping_shl(13);
                pseed ^= pseed.wrapping_shr(7);
                pseed ^= pseed.wrapping_shl(17);
                let offset = (pseed % ((2 * tenure_delta + 1) as u64)) as usize;
                let base_tenure = (tenure_eff + offset).saturating_sub(tenure_delta / 2);
                let recent_bonus =
                    (if age_job < recent_window { 1usize } else { 0usize }) +
                    (if age_old < recent_window { 1usize } else { 0usize }) +
                    (if age_new < recent_window { 1usize } else { 0usize });
                let freq_bonus = ((job_freq[job] as usize + machine_freq[old_machine] as usize + machine_freq[new_machine] as usize) / 4).min(5);
                let this_tenure = base_tenure + 2 + recent_bonus + freq_bonus;
                tabu_reassign.insert((node, old_machine), iter + this_tenure);
                job_touch_iter[job] = iter;
                machine_touch_iter[old_machine] = iter;
                machine_touch_iter[new_machine] = iter;
                job_freq[job] = job_freq[job].saturating_add(1);
                machine_freq[old_machine] = machine_freq[old_machine].saturating_add(1);
                machine_freq[new_machine] = machine_freq[new_machine].saturating_add(1);
            }
            None => break,
        }
    }

    let Some((_, _)) = eval_disj(&best_ds, &mut buf) else {
        return Ok((seed_sol.clone(), seed_mk));
    };
    match disj_to_solution(pre, &best_ds, &buf.start) {
        Ok(s) => Ok((s, best_mk)),
        Err(_) => Ok((seed_sol.clone(), seed_mk)),
    }
}

#[derive(Clone, Copy)]
enum MvEmber {
    Swap { machine: usize, pos: usize },
    Relocate { node: usize, at: usize },
    Assign { node: usize, new_machine: usize, new_pt: u32, at: usize },
}

struct EmberUndo {
    p0: usize,
    p1: usize,
    pt0: u32,
}

#[inline]
fn relocate_within_hfs(ds: &mut DisjSchedule, node: usize, at: usize) -> Option<usize> {
    let m = ds.node_machine[node];
    let seq = &mut ds.machine_seq[m];
    let p = seq.iter().position(|&x| x == node)?;
    if p == at {
        return Some(p);
    }
    seq.remove(p);
    let at = at.min(seq.len());
    seq.insert(at, node);
    Some(p)
}

fn best_insertion_hfs(
    ds: &DisjSchedule,
    heads: &[u32],
    tails: &[u32],
    node: usize,
    new_m: usize,
    new_pt: u32,
    job_pred: &[usize],
) -> (u32, usize) {
    let seq = &ds.machine_seq[new_m];
    let jp = job_pred[node];
    let js = ds.job_succ[node];
    let rj = if jp != NONE_USIZE { heads[jp].saturating_add(ds.node_pt[jp]) } else { 0 };
    let qj = if js != NONE_USIZE { ds.node_pt[js].saturating_add(tails[js]) } else { 0 };
    let mut r = rj;
    let mut best_est = u32::MAX;
    let mut best_at = 0usize;
    for at in 0..=seq.len() {
        if at > 0 {
            let p = seq[at - 1];
            r = r.max(heads[p].saturating_add(ds.node_pt[p]));
        }
        if r.saturating_add(new_pt).saturating_add(qj) >= best_est {
            break;
        }
        let q = if at < seq.len() {
            let sx = seq[at];
            qj.max(ds.node_pt[sx].saturating_add(tails[sx]))
        } else {
            qj
        };
        let est = r.saturating_add(new_pt).saturating_add(q);
        if est < best_est {
            best_est = est;
            best_at = at;
        }
    }
    (best_est, best_at)
}

fn apply_ember_mv(ds: &mut DisjSchedule, mv: MvEmber) -> Option<EmberUndo> {
    match mv {
        MvEmber::Swap { machine, pos } => {
            if pos + 1 >= ds.machine_seq[machine].len() {
                return None;
            }
            ds.machine_seq[machine].swap(pos, pos + 1);
            Some(EmberUndo { p0: 0, p1: 0, pt0: 0 })
        }
        MvEmber::Relocate { node, at } => {
            let old = relocate_within_hfs(ds, node, at)?;
            Some(EmberUndo { p0: old, p1: 0, pt0: 0 })
        }
        MvEmber::Assign { node, new_machine, new_pt, at } => {
            let old_m = ds.node_machine[node];
            let old_pt = ds.node_pt[node];
            let old_pos = ds.machine_seq[old_m].iter().position(|&x| x == node)?;
            ds.machine_seq[old_m].remove(old_pos);
            let ins = at.min(ds.machine_seq[new_machine].len());
            ds.machine_seq[new_machine].insert(ins, node);
            ds.node_machine[node] = new_machine;
            ds.node_pt[node] = new_pt;
            Some(EmberUndo { p0: old_m, p1: old_pos, pt0: old_pt })
        }
    }
}

fn undo_ember_mv(ds: &mut DisjSchedule, mv: MvEmber, undo: EmberUndo) {
    match mv {
        MvEmber::Swap { machine, pos } => {
            if pos + 1 < ds.machine_seq[machine].len() {
                ds.machine_seq[machine].swap(pos, pos + 1);
            }
        }
        MvEmber::Relocate { node, .. } => {
            let _ = relocate_within_hfs(ds, node, undo.p0);
        }
        MvEmber::Assign { node, .. } => {
            let cur_m = ds.node_machine[node];
            if let Some(p) = ds.machine_seq[cur_m].iter().position(|&x| x == node) {
                ds.machine_seq[cur_m].remove(p);
            }
            let ins = undo.p1.min(ds.machine_seq[undo.p0].len());
            ds.machine_seq[undo.p0].insert(ins, node);
            ds.node_machine[node] = undo.p0;
            ds.node_pt[node] = undo.pt0;
        }
    }
}

fn mv_ember_tabu_key(ds: &DisjSchedule, mv: MvEmber) -> (u8, usize, usize) {
    match mv {
        MvEmber::Swap { machine, pos } => {
            let u = ds.machine_seq[machine][pos];
            let v = ds.machine_seq[machine][pos + 1];
            (0, u.min(v), u.max(v))
        }
        MvEmber::Relocate { node, .. } => (1, node, usize::MAX),
        MvEmber::Assign { node, .. } => (2, node, usize::MAX),
    }
}

struct EmberPrep {
    indeg_base: Vec<u16>,
    machine_pred: Vec<usize>,
    dirty: Vec<usize>,
    dirty_mark: Vec<bool>,
    full: bool,
}

impl EmberPrep {
    fn new(ds: &DisjSchedule) -> Self {
        Self {
            indeg_base: vec![0u16; ds.n],
            machine_pred: vec![NONE_USIZE; ds.n],
            dirty: Vec::with_capacity(8),
            dirty_mark: vec![false; ds.num_machines],
            full: true,
        }
    }

    #[inline]
    fn mark(&mut self, m: usize) {
        if !self.dirty_mark[m] {
            self.dirty_mark[m] = true;
            self.dirty.push(m);
        }
    }

    #[inline]
    fn mark_all(&mut self) {
        self.full = true;
    }

    #[inline]
    fn mark_mv(&mut self, ds: &DisjSchedule, mv: MvEmber) {
        match mv {
            MvEmber::Swap { machine, .. } => self.mark(machine),
            MvEmber::Relocate { node, .. } => self.mark(ds.node_machine[node]),
            MvEmber::Assign { node, new_machine, .. } => {
                self.mark(ds.node_machine[node]);
                self.mark(new_machine);
            }
        }
    }

    fn sync(&mut self, ds: &DisjSchedule, buf: &mut EvalBuf) {
        if self.full {
            self.indeg_base.clone_from_slice(&ds.indeg_job);
            buf.machine_succ.fill(NONE_USIZE);
            self.machine_pred.fill(NONE_USIZE);
            for seq in &ds.machine_seq {
                if seq.is_empty() {
                    continue;
                }
                let mut prev = seq[0];
                for &v in &seq[1..] {
                    buf.machine_succ[prev] = v;
                    self.machine_pred[v] = prev;
                    self.indeg_base[v] = self.indeg_base[v].saturating_add(1);
                    prev = v;
                }
                buf.machine_succ[prev] = NONE_USIZE;
            }
            self.full = false;
            for &m in &self.dirty {
                self.dirty_mark[m] = false;
            }
            self.dirty.clear();
            return;
        }
        for &m in &self.dirty {
            self.dirty_mark[m] = false;
            let seq = &ds.machine_seq[m];
            let len = seq.len();
            for k in 0..len {
                let v = seq[k];
                buf.machine_succ[v] = if k + 1 < len { seq[k + 1] } else { NONE_USIZE };
                if k > 0 {
                    self.machine_pred[v] = seq[k - 1];
                    self.indeg_base[v] = ds.indeg_job[v].saturating_add(1);
                } else {
                    self.machine_pred[v] = NONE_USIZE;
                    self.indeg_base[v] = ds.indeg_job[v];
                }
            }
        }
        self.dirty.clear();
    }
}

fn eval_disj_ember(ds: &DisjSchedule, buf: &mut EvalBuf, prep: &mut EmberPrep) -> Option<(u32, usize)> {
    prep.sync(ds, buf);
    let n = ds.n;
    buf.indeg.clone_from_slice(&prep.indeg_base);
    buf.start.fill(0);
    buf.best_pred.fill(NONE_USIZE);
    buf.stack.clear();
    buf.topo.clear();
    for j in 0..ds.num_jobs {
        let i = ds.job_offsets[j];
        if i < ds.job_offsets[j + 1] && buf.indeg[i] == 0 {
            buf.stack.push(i);
        }
    }
    let mut processed = 0usize;
    let mut mk = 0u32;
    let mut mk_node = 0usize;
    while let Some(u) = buf.stack.pop() {
        processed += 1;
        buf.topo.push(u);
        let end_u = buf.start[u].saturating_add(ds.node_pt[u]);
        if end_u > mk {
            mk = end_u;
            mk_node = u;
        }
        let js = ds.job_succ[u];
        if js != NONE_USIZE {
            if buf.start[js] < end_u {
                buf.start[js] = end_u;
                buf.best_pred[js] = u;
            }
            buf.indeg[js] = buf.indeg[js].saturating_sub(1);
            if buf.indeg[js] == 0 {
                buf.stack.push(js);
            }
        }
        let ms = buf.machine_succ[u];
        if ms != NONE_USIZE {
            if buf.start[ms] < end_u {
                buf.start[ms] = end_u;
                buf.best_pred[ms] = u;
            }
            buf.indeg[ms] = buf.indeg[ms].saturating_sub(1);
            if buf.indeg[ms] == 0 {
                buf.stack.push(ms);
            }
        }
    }
    if processed != n {
        return None;
    }
    Some((mk, mk_node))
}


fn kick_swaps(ds: &mut DisjSchedule, prep: &mut EmberPrep, buf: &mut EvalBuf, rng: &mut SmallRng) {
    for _ in 0..8 {
        let m = rng.gen_range(0..ds.num_machines.max(1));
        let len = ds.machine_seq[m].len();
        if len < 2 {
            continue;
        }
        let pos = rng.gen_range(0..len - 1);
        let u = ds.machine_seq[m][pos];
        let v = ds.machine_seq[m][pos + 1];
        if ds.job_succ[u] == v {
            continue;
        }
        ds.machine_seq[m].swap(pos, pos + 1);
        prep.mark(m);
        if eval_disj_ember(ds, buf, prep).is_none() {
            ds.machine_seq[m].swap(pos, pos + 1);
            prep.mark(m);
        }
    }
}

async fn run_incremental_tabu(
    challenge: &Challenge,
    save_solution: &dyn Fn(&Solution) -> Result<()>,
    seed_sol: &Solution,
    seed_mk: u32,
    other_sol: &Solution,
    fuel_floor: u64,
    short: bool,
    clock: &fast_engine::tabu::SearchClock,
) -> Result<(Solution, u32)> {
    let md = fast_engine::model::Model::build(challenge);
    let mut g = fast_engine::graph::Graph::new(&md);
    if !g.load_schedule(&md, &seed_sol.job_schedule) {
        return Ok((seed_sol.clone(), seed_mk));
    }
    if g.evaluate().is_none() {
        return Ok((seed_sol.clone(), seed_mk));
    }
    let mut state0 = fast_engine::graph::GraphState::new(&md);
    g.snapshot(&mut state0);

    let mut two = false;
    let mut state1 = fast_engine::graph::GraphState::new(&md);
    let mut best1 = 0u32;
    if exact_solution_sig64(other_sol) != exact_solution_sig64(seed_sol)
        && g.load_schedule(&md, &other_sol.job_schedule)
    {
        if let Some(ms1) = g.evaluate() {
            g.snapshot(&mut state1);
            best1 = ms1;
            two = true;
        }
    }
    g.restore_from(&state0);
    let Some(best0) = g.evaluate() else {
        return Ok((seed_sol.clone(), seed_mk));
    };

    let mut champ_mk = seed_mk;
    let mut champ = seed_sol.clone();
    {
        let sol = Solution {
            job_schedule: g.to_schedule(&md),
        };
        if let Ok(mk) = super::infra_shared::checked_makespan(challenge, &sol) {
            if mk < champ_mk {
                champ_mk = mk;
                champ = sol.clone();
                save_solution(&sol)?;
            }
        }
    }
    if two {
        g.restore_from(&state1);
        if g.evaluate().is_some() {
            let sol = Solution {
                job_schedule: g.to_schedule(&md),
            };
            if let Ok(mk) = super::infra_shared::checked_makespan(challenge, &sol) {
                if mk < champ_mk {
                    champ_mk = mk;
                    champ = sol.clone();
                    save_solution(&sol)?;
                }
            }
        }
        g.restore_from(&state0);
        let _ = g.evaluate();
    }

    let before_cal = clock.remaining();
    let _ = g.evaluate();
    let per_eval = before_cal.saturating_sub(clock.remaining()).max(1);

    let mut flex_ops = 0usize;
    let mut flex_opts = 0usize;
    for o in 0..md.n_ops {
        let k = md.n_opts(o);
        if k > 1 {
            flex_ops += 1;
            flex_opts += k;
        }
    }
    let avg_flex = (flex_opts / flex_ops.max(1)).max(1);
    let assign_moves = (32 * 2 / avg_flex).max(4);

    let mut rng = SmallRng::from_seed(challenge.seed);
    let (allowance, stall, lower) = hybrid_products::primary_budget(challenge, seed_mk, short);
    // Retain fuel for changes to the machine assignments and job routes.
    let budget = fast_engine::tabu::Budget {
        floor: fuel_floor.max(clock.remaining().saturating_sub(allowance)),
        stall,
        last: std::cell::Cell::new(clock.remaining()),
    };
    let mut on_improve = |gr: &fast_engine::graph::Graph, _ms: u32| -> bool {
        let sol = Solution {
            job_schedule: gr.to_schedule(&md),
        };
        match super::infra_shared::checked_makespan(challenge, &sol) {
            Ok(mk) if mk < champ_mk => {
                champ_mk = mk;
                champ = sol;
                let gap=seed_mk.saturating_sub(lower);
                let plateau=if short && lower>0 && seed_mk.saturating_sub(mk)>=gap.div_ceil(3) {
                    stall.min(12_000_000_000)
                } else { stall };
                budget.last.set(clock.remaining().saturating_add(stall-plateau));
                save_solution(&champ).is_ok()
            }
            _ => true,
        }
    };

    let mut states = [state0, state1];
    let mut bests = [best0, best1];
    if two {
        let cfg = fast_engine::tabu::TabuCfg {
            max_assign_moves: assign_moves,
            restart_after: hfs_ra(),
            sterile_limit: 1,
            any_restart: true,
        };
        let mut cur = 0usize;
        loop {
            if budget.floor >= clock.remaining() {
                break;
            }
            let (stopped, ms, _) = fast_engine::tabu::cooperative_round::<false, true>(
                &md,
                &mut g,
                &mut states[cur],
                bests[cur],
                &cfg,
                &mut rng,
                &budget,
                per_eval,
                &mut on_improve,
                0,clock,
            ).await;
            bests[cur] = ms;
            if !stopped {
                break;
            }
            cur ^= 1;
            g.restore_from(&states[cur]);
            fast_engine::tabu::kick(&mut g, &states[cur], &mut rng);
        }
    } else {
        let cfg = fast_engine::tabu::TabuCfg {
            max_assign_moves: assign_moves,
            restart_after: hfs_ra(),
            sterile_limit: 0,
            any_restart: false,
        };
        let (_stopped, _ms, _) = fast_engine::tabu::cooperative_round::<false, true>(
            &md,
            &mut g,
            &mut states[0],
            bests[0],
            &cfg,
            &mut rng,
            &budget,
            per_eval,
            &mut on_improve,
            0,clock,
        ).await;
    }

    Ok((champ, champ_mk))
}

fn tabu_ember_hfs(
    pre: &Pre,
    challenge: &Challenge,
    seed_sol: &Solution,
    seed_mk: u32,
    other_sol: &Solution,
    fuel_floor: u64,
) -> Result<(Solution, u32)> {
    let Ok(mut ds) = build_disj_from_solution(pre, challenge, seed_sol) else {
        return Ok((seed_sol.clone(), seed_mk));
    };
    let mut buf = EvalBuf::new(ds.n);
    let n = ds.n;
    let Some((initial_mk, _)) = eval_disj(&ds, &mut buf) else {
        return Ok((seed_sol.clone(), seed_mk));
    };
    let mut best_mk = initial_mk.min(seed_mk);
    let mut best_ds = ds.clone();
    let mut prep = EmberPrep::new(&ds);
    let mut job_pred = vec![NONE_USIZE; n];
    for j in 0..ds.num_jobs {
        let base = ds.job_offsets[j];
        let end = ds.job_offsets[j + 1];
        for k in (base + 1)..end {
            job_pred[k] = k - 1;
        }
    }
    let mut node_flex = vec![0usize; n];
    let mut node_opts: Vec<Option<&[(usize, u32)]>> = vec![None; n];
    let mut flex_ops = 0usize;
    let mut flex_opts = 0usize;
    for node in 0..n {
        let job = ds.node_job[node];
        let product = pre.job_products[job];
        let op_idx = ds.node_op[node];
        if op_idx < pre.product_ops[product].len() {
            let machines = pre.product_ops[product][op_idx].machines.as_slice();
            node_flex[node] = machines.len();
            node_opts[node] = Some(machines);
            if machines.len() > 1 {
                flex_ops += 1;
                flex_opts += machines.len();
            }
        }
    }
    let avg_flex = if flex_ops > 0 { flex_opts / flex_ops } else { 1 };
    let assign_moves = if flex_ops == 0 { 0 } else { (32 * 2 / avg_flex.max(1)).max(4) };
    let mut rng = SmallRng::from_seed(challenge.seed);
    let mut tabu: HashMap<(u8, usize, usize), usize> =
        HashMap::with_capacity_and_hasher(64, seeded_hasher(&challenge.seed));
    let mut crit_gen = vec![0u32; n];
    let mut cur_crit_gen = 0u32;
    let mut since_improve = 0u32;
    let restart_after = hfs_ra();
    let mut cur_basin = 0usize;
    let other_ds = if exact_solution_sig64(other_sol) != exact_solution_sig64(seed_sol) {
        build_disj_from_solution(pre, challenge, other_sol).ok()
    } else {
        None
    };
    let mut basins = [
        (best_ds.clone(), best_mk),
        match &other_ds {
            Some(o) => {
                let mut obuf = EvalBuf::new(o.n);
                let omk = eval_disj(o, &mut obuf).map(|(m, _)| m).unwrap_or(u32::MAX);
                (o.clone(), omk)
            }
            None => (best_ds.clone(), best_mk),
        },
    ];
    let two_basins = other_ds.is_some() && basins[1].1 != u32::MAX;
    let mut global_ds = best_ds.clone();
    let mut global_mk = best_mk;
    if two_basins && basins[1].1 < global_mk {
        global_mk = basins[1].1;
        global_ds = basins[1].0.clone();
    }
    let verify_tries = 4usize;
    let tenure_min = 8usize;
    let tenure_span = 8usize;
    let mut pending_eval: Option<(u32, usize)> = None;

    let mut iter = 0usize;
    loop {
        if fuel_left() <= fuel_floor || iter >= 1_000_000 { break; }
        iter += 1;
        let (cur_mk, mk_node) = match pending_eval.take() {
            Some(e) => e,
            None => {
                let Some(e) = eval_disj_ember(&ds, &mut buf, &mut prep) else {
                    ds = best_ds.clone();
                    prep.mark_all();
                    since_improve = since_improve.saturating_add(1);
                    if since_improve >= restart_after {
                        basins[cur_basin] = (best_ds.clone(), best_mk);
                        if two_basins {
                            cur_basin ^= 1;
                            ds = basins[cur_basin].0.clone();
                            best_ds = ds.clone();
                            best_mk = basins[cur_basin].1;
                        } else {
                            ds = best_ds.clone();
                        }
                        prep.mark_all();
                        kick_swaps(&mut ds, &mut prep, &mut buf, &mut rng);
                        tabu.clear();
                        since_improve = 0;
                        pending_eval = None;
                    }
                    continue;
                };
                e
            }
        };
        if cur_mk < best_mk {
            best_mk = cur_mk;
            best_ds = ds.clone();
            since_improve = 0;
            if best_mk < global_mk {
                global_mk = best_mk;
                global_ds = best_ds.clone();
            }
        } else {
            since_improve += 1;
        }
        if since_improve >= restart_after {
            basins[cur_basin] = (best_ds.clone(), best_mk);
            if two_basins {
                cur_basin ^= 1;
                ds = basins[cur_basin].0.clone();
                best_ds = ds.clone();
                best_mk = basins[cur_basin].1;
            } else {
                ds = best_ds.clone();
            }
            prep.mark_all();
            kick_swaps(&mut ds, &mut prep, &mut buf, &mut rng);
            tabu.clear();
            since_improve = 0;
            pending_eval = None;
            continue;
        }

        let tails = compute_tails_hfs(&ds, &buf);
        let machine_pred: &[usize] = &prep.machine_pred;
        cur_crit_gen = cur_crit_gen.wrapping_add(1);
        if cur_crit_gen == 0 {
            crit_gen.fill(0);
            cur_crit_gen = 1;
        }
        let on_longest = |node: usize| {
            (buf.start[node] as u64) + (ds.node_pt[node] as u64) + (tails[node] as u64)
                == cur_mk as u64
        };
        let mut tied = 0usize;
        for node in 0..n {
            if on_longest(node) {
                tied += 1;
            }
        }
        if tied > 0 && tied <= n / 2 {
            for node in 0..n {
                if on_longest(node) {
                    crit_gen[node] = cur_crit_gen;
                }
            }
        } else {
            let mut u = mk_node;
            while u != NONE_USIZE {
                crit_gen[u] = cur_crit_gen;
                u = buf.best_pred[u];
            }
        }

        let mut moves: Vec<(u32, MvEmber)> = Vec::with_capacity(128);
        let mut crit_flex: Vec<usize> = Vec::new();
        for m in 0..ds.num_machines {
            let seq = &ds.machine_seq[m];
            if seq.len() <= 1 {
                continue;
            }
            let mut i = 0usize;
            while i < seq.len() {
                if crit_gen[seq[i]] != cur_crit_gen {
                    i += 1;
                    continue;
                }
                if node_flex[seq[i]] > 1 {
                    crit_flex.push(seq[i]);
                }
                let bstart = i;
                let mut bend = i;
                while bend + 1 < seq.len() {
                    let x = seq[bend];
                    let y = seq[bend + 1];
                    if crit_gen[y] != cur_crit_gen {
                        break;
                    }
                    if buf.start[y] != buf.start[x].saturating_add(ds.node_pt[x]) {
                        break;
                    }
                    if node_flex[y] > 1 {
                        crit_flex.push(y);
                    }
                    bend += 1;
                }
                if bend > bstart {
                    let u = seq[bstart];
                    let v = seq[bstart + 1];
                    if ds.job_succ[u] != v {
                        let est = estimate_swap_hfs(
                            u, v, &buf.start, &tails, &ds.node_pt, &job_pred, &ds.job_succ,
                            machine_pred, &buf.machine_succ,
                        );
                        moves.push((est, MvEmber::Swap { machine: m, pos: bstart }));
                    }
                    if bend - bstart >= 2 {
                        let u = seq[bend - 1];
                        let v = seq[bend];
                        if ds.job_succ[u] != v {
                            let est = estimate_swap_hfs(
                                u, v, &buf.start, &tails, &ds.node_pt, &job_pred, &ds.job_succ,
                                machine_pred, &buf.machine_succ,
                            );
                            moves.push((est, MvEmber::Swap { machine: m, pos: bend - 1 }));
                        }
                        let ri = if bstart > 0 {
                            buf.start[seq[bstart - 1]].saturating_add(ds.node_pt[seq[bstart - 1]])
                        } else {
                            0
                        };
                        let qi = ds.node_pt[seq[bstart]].saturating_add(tails[seq[bstart]]);
                        let rj = buf.start[seq[bend]].saturating_add(ds.node_pt[seq[bend]]);
                        let qjb = if bend + 1 < seq.len() {
                            ds.node_pt[seq[bend + 1]].saturating_add(tails[seq[bend + 1]])
                        } else {
                            0
                        };
                        for t in bstart..=bend {
                            let node = seq[t];
                            let ro = if job_pred[node] != NONE_USIZE {
                                buf.start[job_pred[node]].saturating_add(ds.node_pt[job_pred[node]])
                            } else {
                                0
                            };
                            let qo = if ds.job_succ[node] != NONE_USIZE {
                                ds.node_pt[ds.job_succ[node]].saturating_add(tails[ds.job_succ[node]])
                            } else {
                                0
                            };
                            let d = ds.node_pt[node];
                            if t != bstart {
                                moves.push((
                                    ro.max(ri).saturating_add(d).saturating_add(qo.max(qi)),
                                    MvEmber::Relocate { node, at: bstart },
                                ));
                            }
                            if t != bend {
                                moves.push((
                                    ro.max(rj).saturating_add(d).saturating_add(qo.max(qjb)),
                                    MvEmber::Relocate { node, at: bend },
                                ));
                            }
                        }
                    }
                }
                i = bend + 1;
            }
        }

        if assign_moves > 0 && !crit_flex.is_empty() {
            let take = assign_moves.min(crit_flex.len());
            for i in 0..take {
                let j = i + rng.gen_range(0..(crit_flex.len() - i));
                crit_flex.swap(i, j);
                let node = crit_flex[i];
                let Some(opts) = node_opts[node] else { continue };
                let cur_m = ds.node_machine[node];
                for &(new_m, new_pt) in opts {
                    if new_m == cur_m {
                        continue;
                    }
                    let (est, at) = best_insertion_hfs(&ds, &buf.start, &tails, node, new_m, new_pt, &job_pred);
                    moves.push((est, MvEmber::Assign { node, new_machine: new_m, new_pt, at }));
                }
            }
        }

        if moves.is_empty() {
            kick_swaps(&mut ds, &mut prep, &mut buf, &mut rng);
            continue;
        }

        let tries = verify_tries.min(moves.len());
        let mut applied = false;
        for t in 0..tries {
            let mut bi = usize::MAX;
            let mut bk = u32::MAX;
            for (dx, &(est, mv)) in moves[t..].iter().enumerate() {
                if est >= bk {
                    continue;
                }
                let key = mv_ember_tabu_key(&ds, mv);
                let is_tabu = tabu.get(&key).map_or(false, |&exp| iter < exp);
                if est >= best_mk && is_tabu {
                    continue;
                }
                bk = est;
                bi = t + dx;
            }
            if bi == usize::MAX {
                break;
            }
            moves.swap(t, bi);
            let mv = moves[t].1;
            let key = mv_ember_tabu_key(&ds, mv);
            prep.mark_mv(&ds, mv);
            let Some(undo) = apply_ember_mv(&mut ds, mv) else {
                continue;
            };
            if let Some(e) = eval_disj_ember(&ds, &mut buf, &mut prep) {
                pending_eval = Some(e);
                let tenure = tenure_min + rng.gen_range(0..=tenure_span);
                tabu.insert(key, iter + tenure);
                applied = true;
                break;
            }
            undo_ember_mv(&mut ds, mv, undo);
            prep.mark_mv(&ds, mv);
        }
        if !applied {
            ds = best_ds.clone();
            prep.mark_all();
            kick_swaps(&mut ds, &mut prep, &mut buf, &mut rng);
        }
    }

    best_ds = global_ds;
    let Some((_, _)) = eval_disj(&best_ds, &mut buf) else {
        return Ok((seed_sol.clone(), seed_mk));
    };
    match disj_to_solution(pre, &best_ds, &buf.start) {
        Ok(s) => {
            if let Ok(mk) = super::infra_shared::checked_makespan(challenge, &s) {
                if mk < seed_mk {
                    Ok((s, mk))
                } else {
                    Ok((seed_sol.clone(), seed_mk))
                }
            } else {
                Ok((seed_sol.clone(), seed_mk))
            }
        }
        Err(_) => Ok((seed_sol.clone(), seed_mk)),
    }
}


fn ensure_solution_features(
    pre: &Pre,
    challenge: &Challenge,
    sol: &Solution,
    feature_cache: &mut HashMap<u64, (Vec<f64>, Vec<f64>, RoutePrefLite)>,
) -> Result<u64> {
    let sig = exact_solution_sig64(sol);
    match feature_cache.entry(sig) {
        std::collections::hash_map::Entry::Occupied(_) => {}
        std::collections::hash_map::Entry::Vacant(e) => {
            let jb=job_bias_from_solution(pre,sol)?;
            let mp=machine_penalty_from_solution(pre,sol,challenge.num_machines)?;
            let rp=route_pref_from_solution_lite(pre,sol,challenge)?;
            e.insert((jb,mp,rp));
        }
    }
    Ok(sig)
}


#[allow(dead_code)]
pub fn solve(
    challenge: &Challenge,
    save_solution: &dyn Fn(&Solution) -> Result<()>,
    pre: &Pre,
    effort: &EffortConfig,
) -> Result<()> {
    solve_seeded(challenge, save_solution, pre, effort, None)
}

#[derive(Clone, Copy, PartialEq)]
enum SearchOrder {
    Reverse,
    Workload,
    ReverseWorkload,
    Johnson,
}

struct Trial {
    view: Challenge,
    order: SearchOrder,
    original_jobs: Vec<usize>,
    local_best: std::cell::Cell<u32>,
    clock: fast_engine::tabu::SearchClock,
}

impl Trial {
    fn new(challenge: &Challenge, order: SearchOrder) -> Self {
        let mut view = challenge.clone();
        let mut original_jobs: Vec<_> = (0..challenge.num_jobs).collect();
        if matches!(
            order,
            SearchOrder::Workload | SearchOrder::ReverseWorkload | SearchOrder::Johnson
        ) {
            let mut products: Vec<_> = (0..challenge.jobs_per_product.len()).collect();
            if order == SearchOrder::Johnson {
                // Estimate the busiest resource. Jobs with a short prefix enter it first,
                // and jobs with a short suffix finish last (Johnson's two-machine rule).
                let mut load = vec![0u64; challenge.num_machines];
                for (p, &count) in challenge.jobs_per_product.iter().enumerate() {
                    for op in &challenge.product_processing_times[p] {
                        let dur = u64::from(*op.values().min().unwrap());
                        for &m in op.keys() {
                            load[m] += count as u64 * dur / op.len() as u64;
                        }
                    }
                }
                let busy = (0..load.len()).max_by_key(|&m| load[m]).unwrap();
                let route = &challenge.product_processing_times[0];
                let pivot = route
                    .iter()
                    .enumerate()
                    .filter(|(_, op)| op.contains_key(&busy))
                    .max_by_key(|(_, op)| *op.values().min().unwrap() / op.len() as u32)
                    .map_or(0, |(s, _)| s);
                products.sort_unstable_by_key(|&p| {
                    let row = &challenge.product_processing_times[p];
                    let cut = pivot.min(row.len().saturating_sub(1));
                    let head = row[..cut]
                        .iter()
                        .filter_map(|o| o.values().min())
                        .sum::<u32>();
                    let tail = row[cut.saturating_add(1).min(row.len())..]
                        .iter()
                        .filter_map(|o| o.values().min())
                        .sum::<u32>();
                    if head <= tail {
                        (0, head)
                    } else {
                        (1, u32::MAX - tail)
                    }
                });
            } else {
                products.sort_unstable_by_key(|&p| {
                    std::cmp::Reverse(
                        challenge.product_processing_times[p]
                            .iter()
                            .filter_map(|op| op.values().min())
                            .sum::<u32>(),
                    )
                });
            }
            let mut offset = 0;
            let offsets: Vec<_> = challenge
                .jobs_per_product
                .iter()
                .map(|&n| {
                    let start = offset;
                    offset += n;
                    start
                })
                .collect();
            original_jobs.clear();
            for &p in &products {
                original_jobs.extend(offsets[p]..offsets[p] + challenge.jobs_per_product[p]);
            }
            view.jobs_per_product = products
                .iter()
                .map(|&p| challenge.jobs_per_product[p])
                .collect();
            view.product_processing_times = products
                .iter()
                .map(|&p| challenge.product_processing_times[p].clone())
                .collect();
            view.seed.rotate_left(if order == SearchOrder::Johnson {
                19
            } else {
                11
            });
        }
        if matches!(order, SearchOrder::Reverse | SearchOrder::ReverseWorkload) {
            for row in &mut view.product_processing_times {
                row.reverse();
            }
        }
        Trial {
            view,
            order,
            original_jobs,
            local_best: std::cell::Cell::new(u32::MAX),
            clock: fast_engine::tabu::SearchClock::new(),
        }
    }
    fn restore(&self, s: &Solution, span: u32) -> Solution {
        let mut out = s.clone();
        let reverse = matches!(
            self.order,
            SearchOrder::Reverse | SearchOrder::ReverseWorkload
        );
        let mut j = 0;
        for (p, &count) in self.view.jobs_per_product.iter().enumerate() {
            for _ in 0..count {
                let row = &mut out.job_schedule[self.original_jobs[j]];
                row.clone_from(&s.job_schedule[j]);
                if reverse {
                    for (s, (m, t)) in row.iter_mut().enumerate() {
                        *t = span - *t - self.view.product_processing_times[p][s][m];
                    }
                    row.reverse();
                }
                j += 1;
            }
        }
        out
    }
}

fn refine_original(
    challenge: &Challenge,
    seed: &Solution,
    save: &dyn Fn(&Solution) -> Result<()>,
    allowance: u64,
) -> Result<()> {
    use std::{
        future::Future,
        task::{Context, Poll, Waker},
    };
    let clock = fast_engine::tabu::SearchClock::new();
    clock.begin(allowance);
    let mut context = Context::from_waker(Waker::noop());
    let mut search = Box::pin(hybrid_products::search(
        challenge, seed, save, false, &clock,
    ));
    match search.as_mut().poll(&mut context) {
        Poll::Ready(result) => result,
        Poll::Pending => Ok(()),
    }
}

pub fn solve_seeded(
    challenge: &Challenge,
    save_solution: &dyn Fn(&Solution) -> Result<()>,
    pre: &Pre,
    effort: &EffortConfig,
    seed: Option<(Solution, u32)>,
) -> Result<()> {
    portfolio(challenge, save_solution, pre, effort, seed, 0)
}

// All adaptation of the flexible-job-shop neighborhood lives in the hybrid
// module. Both tracks use the existing source for its graph and tabu moves.
use super::reference;
#[allow(dead_code)]
mod flexible_polish {
    include!("ember_medium.rs");

    pub(super) fn walk(
        challenge: &Challenge, seed: &Solution, span: u32, steps: usize,
        pass: usize, reverse: bool, floor: u64,
    ) -> Option<(Solution,u32)> {
        let mut reversed;
        let inverted;
        let (view,start)=if reverse {
            reversed=challenge.clone();
            for route in &mut reversed.product_processing_times {route.reverse();}
            inverted=reflect_schedule(challenge,seed,span);
            (&reversed,&inverted)
        } else {(challenge,seed)};
        let pre=Pre::build(view);
        if pre.job_nops.contains(&0) {return None;}
        let (lanes,order)=schedule_order(&pre,start);
        let mut graph=Graph::new(&pre,lanes,order);
        let model=HModel::build(view);
        let mut salt=challenge.seed;
        salt[5]=salt[5].wrapping_add(pass as u8);
        let mut rng=SmallRng::from_seed(salt);
        let tenure=8+pre.num_jobs/4;
        let length=tabu_run(&mut graph,steps,tenure,true,2,floor,&mut rng,&model,false,INF,&salt)?;
        if length>=span{return None;}
        let solution=graph.to_solution();
        let original=if reverse {reflect_schedule(view,&solution,length)} else {solution};
        let verified=challenge.evaluate_makespan(&original).ok()?;
        (verified<span).then_some((original,verified))
    }
}

// Remove a finishing job and a job occupying its machines. Their operations may
// interleave when reinserted. This frees slots that a single-job repair keeps blocked.
fn rebuild_job_pair(c: &Challenge, incumbent: &Solution, span: u32, floor: u64) -> Option<Solution> {
    let products: Vec<_> = c.jobs_per_product.iter().enumerate()
        .flat_map(|(product, &copies)| std::iter::repeat_n(product, copies)).collect();
    if products.len() < 2 || incumbent.job_schedule.iter().any(Vec::is_empty) { return None; }
    let end = |job: usize| {
        let route = &incumbent.job_schedule[job];
        let &(m, t) = route.last().unwrap();
        t + c.product_processing_times[products[job]][route.len() - 1][&m]
    };
    let latest = (0..products.len()).max_by_key(|&job| end(job))?;
    let mut occupied = vec![Vec::new(); c.num_machines];
    for (job, route) in incumbent.job_schedule.iter().enumerate() {
        for (stage, &(machine, time)) in route.iter().enumerate() {
            let duration = c.product_processing_times[products[job]][stage][&machine];
            occupied[machine].push((time, time + duration, job));
        }
    }
    for row in &mut occupied { row.sort_unstable(); }
    // Immediate machine predecessors delay this job if the preceding job
    // operation is already ready. Accumulate that waiting time by owner.
    let mut wait = vec![0u32; products.len()];
    let mut ready = 0;
    for (stage, &(machine, time)) in incumbent.job_schedule[latest].iter().enumerate() {
        let row = &occupied[machine];
        let pos = row.partition_point(|&(_, end, _)| end <= time);
        if pos > 0 {
            let (_, end, owner) = row[pos - 1];
            wait[owner] = wait[owner].saturating_add(end.saturating_sub(ready));
        }
        ready = time + c.product_processing_times[products[latest]][stage][&machine];
    }
    let mut partners: Vec<_> = (0..products.len()).filter(|&j| j != latest).collect();
    partners.sort_unstable_by_key(|&j| std::cmp::Reverse((wait[j], end(j))));
    let mut champion = None;
    let mut best = span;
    for partner in partners.into_iter().take(3) {
        let pair = [latest, partner];
        let mut fixed = occupied.clone();
        for row in &mut fixed { row.retain(|&(_, _, owner)| !pair.contains(&owner)); }
        for rule in 0..4 {
            if fuel_left() <= floor { return champion; }
            let mut rows = fixed.clone();
            let mut child = incumbent.clone();
            let mut stage = [0; 2];
            let mut release = [0; 2];
            loop {
                let mut next = None;
                for (side, &job) in pair.iter().enumerate() {
                    let k = stage[side];
                    let route = &c.product_processing_times[products[job]];
                    if k == route.len() { continue; }
                    let mut first = None;
                    for (&m, &duration) in &route[k] {
                        let line = &rows[m];
                        let mut t = release[side];
                        let mut pos = line.partition_point(|&(_, end, _)| end <= t);
                        while pos < line.len() && t + duration > line[pos].0 {
                            t = line[pos].1;
                            pos += 1;
                        }
                        let slot = (t + duration, t, m, pos);
                        first = Some(first.map_or(slot, |old| std::cmp::min(old, slot)));
                    }
                    let (finish, start, m, pos) = first?;
                    let priority = match rule {
                        0 => (start, finish),
                        1 => (incumbent.job_schedule[job][k].1, finish),
                        2 => (side as u32, finish),
                        _ => (1 - side as u32, finish),
                    };
                    let action = (priority, side, start, finish, m, pos);
                    next = Some(next.map_or(action, |old| std::cmp::min(old, action)));
                }
                let Some((_, side, start, finish, m, pos)) = next else { break; };
                let job = pair[side];
                rows[m].insert(pos, (start, finish, job));
                child.job_schedule[job][stage[side]] = (m, start);
                stage[side] += 1;
                release[side] = finish;
            }
            let mk = compact_calendar(c, &mut child, &products);
            if mk < best && c.evaluate_makespan(&child).ok() == Some(mk) {
                best = mk;
                champion = Some(child);
            }
        }
    }
    champion
}

pub(super) fn portfolio(
    challenge: &Challenge,
    save: &dyn Fn(&Solution) -> Result<()>,
    pre: &Pre,
    effort: &EffortConfig,
    seed: Option<(Solution,u32)>,
    reference: u32,
) -> Result<()> {
    use std::cell::{Cell,RefCell};
    if reference==0 {return hybrid_portfolio(challenge,save,pre,effort,seed,reference);}
    let best=Cell::new(reference);
    let incumbent=RefCell::new(None);
    let retain=|s:&Solution|->Result<()>{
        let span=challenge.evaluate_makespan(s)?;
        if span<best.get(){
            save(s)?;
            best.set(span);
            *incumbent.borrow_mut()=Some(s.clone());
        }
        Ok(())
    };
    hybrid_portfolio(challenge,&retain,pre,effort,seed,reference)?;
    let quality=|span:u32| (i64::from(reference)-i64::from(span))*1_000_000/i64::from(reference);
    let raw_score=quality(best.get());
    if !(90_000..=112_500).contains(&raw_score) || fuel_left()<=FUEL_STOP+2_000_000_000 {
        return Ok(());
    }
    let Some(original)=incumbent.into_inner() else {return Ok(())};
    let mut original=original;
    let mut original_span=best.get();
    let pair_floor=fuel_left().saturating_sub(2_000_000_000).max(FUEL_STOP);
    let mut repaired=false;
    if let Some(child)=rebuild_job_pair(challenge,&original,original_span,pair_floor){
        original_span=challenge.evaluate_makespan(&child)?;
        save(&child)?;
        original=child;
        repaired=true;
    }
    if raw_score < 94_000 && !repaired { return Ok(()); }
    let mut champion=original_span;
    let total_floor=fuel_left().saturating_sub(65_000_000_000).max(FUEL_STOP*2);
    // One population follows the incumbent's machine order. Another starts
    // after full-job calendar reinsertion and retiming of neighboring jobs.
    // Keep separate local incumbents so a useful alternative can catch up.
    for rebuilt in [false,true] {
        if fuel_left()<=total_floor+600_000_000 {break;}
        if rebuilt && (quality(champion)>=108_850 || raw_score<97_000) {break;}
        let mut current=if rebuilt {
            reroute_jobs(challenge,&original,6,||fuel_left()>total_floor+650_000_000)
        } else {original.clone()};
        let mut span=challenge.evaluate_makespan(&current)?;
        if span<champion {save(&current)?;champion=span;}
        let steps=if rebuilt {5000} else {4500};
        let count=if raw_score<96_000 || raw_score>110_500 {2} else {4};
        let count=if !rebuilt && repaired {count-1} else {count};
        for pass in 0..count {
            let left=fuel_left();
            if left<=total_floor+700_000_000 {break;}
            let floor=total_floor.max(left.saturating_sub(8_000_000_000));
            if let Some((found,length))=flexible_polish::walk(challenge,&current,span,steps,pass,pass%2==1,floor) {
                current=found;span=length;
                if length<champion {save(&current)?;champion=length;}
            }
            if quality(champion)>=113_000 {break;}
        }
    }
    Ok(())
}

// Reinsert full job routes into machine gaps. After changing assignments,
// compact the other jobs too, keeping their relative machine orders intact.
fn compact_calendar(c: &Challenge, s: &mut Solution, products: &[usize]) -> u32 {
    let mut visits = Vec::new();
    for (j,row) in s.job_schedule.iter().enumerate() {
        for (k,&(m,t)) in row.iter().enumerate() { visits.push((t,j,k,m)); }
    }
    visits.sort_unstable();
    let mut machines = vec![0;c.num_machines];
    let mut jobs = vec![0;c.num_jobs];
    for (_,j,k,m) in visits {
        let t=machines[m].max(jobs[j]);
        let end=t+c.product_processing_times[products[j]][k][&m];
        s.job_schedule[j][k]=(m,t);
        machines[m]=end;jobs[j]=end;
    }
    jobs.into_iter().max().unwrap_or(0)
}

fn reroute_jobs(c:&Challenge, base:&Solution, passes:usize, active:impl Fn()->bool)->Solution {
    let products:Vec<_>=c.jobs_per_product.iter().enumerate()
        .flat_map(|(p,&n)|std::iter::repeat(p).take(n)).collect();
    let mut best=base.clone();
    let mut span=compact_calendar(c,&mut best,&products);
    for pass in 0..passes {
        if !active(){break;}
        let back=pass%2==1;
        let mut plan=best.clone();
        let mut windows=vec![Vec::<(u32,u32,usize)>::new();c.num_machines];
        let mut order=Vec::with_capacity(c.num_jobs);
        for (j,row) in plan.job_schedule.iter_mut().enumerate() {
            let ops=&c.product_processing_times[products[j]];
            let mut completion=0;
            for (k,(m,t)) in row.iter_mut().enumerate() {
                let dur=ops[k][m];
                if back {*t=span-*t-dur;}
                windows[*m].push((*t,*t+dur,j));
                completion=completion.max(*t+dur);
            }
            order.push((std::cmp::Reverse(completion),j));
        }
        for line in &mut windows {line.sort_unstable();}
        order.sort_unstable();
        for (_,j) in order {
            if !active(){break;}
            let ops=&c.product_processing_times[products[j]];
            let row=&mut plan.job_schedule[j];
            let mut new=row.clone();
            let mut ready=0;
            let mut changed=false;
            let mut touched=vec![false;c.num_machines];
            for idx in 0..row.len() {
                let k=if back{row.len()-1-idx}else{idx};
                let (original,t)=row[k];let old_end=t+ops[k][&original];
                let mut choice=(u32::MAX,u32::MAX,usize::MAX,usize::MAX,0u32);
                for (&m,&dur) in &ops[k] {
                    let mut begin=ready;
                    let line=&windows[m];
                    for &(a,b,owner) in &line[line.partition_point(|x|x.1<=ready)..] {
                        if owner==j || b<=begin {continue;}
                        if begin+dur<=a {break;}
                        begin=b;
                    }
                    let end=begin+dur;
                    // Alternate exact finish with packing the shorter operation
                    // into available slack. Never delay the incumbent prefix.
                    if end>old_end {continue;}
                    let primary=if pass%4>=2 {end/(1+(old_end-ready).min(80)/12)} else {end};
                    choice=choice.min((primary,if pass%4>=2{dur}else{end},usize::from(m!=original),m,begin));
                }
                let (_,_,_,m,at)=choice;
                if m==usize::MAX {new.clone_from(row);changed=false;break;}
                ready=at+ops[k][&m];new[k]=(m,at);
                changed|=new[k]!=row[k];touched[original]=true;touched[m]=true;
            }
            if changed {
                for (m,line) in windows.iter_mut().enumerate(){if touched[m]{line.retain(|x|x.2!=j);}}
                for (k,&(m,t)) in new.iter().enumerate(){
                    let item=(t,t+ops[k][&m],j);
                    let at=windows[m].partition_point(|x|*x<item);
                    windows[m].insert(at,item);
                }
                *row=new;
            }
        }
        if back {
            for (j,row) in plan.job_schedule.iter_mut().enumerate(){
                for (s,(m,t)) in row.iter_mut().enumerate(){
                    *t=span-*t-c.product_processing_times[products[j]][s][m];
                }
            }
        }
        let new_span=compact_calendar(c,&mut plan,&products);
        if new_span<=span {best=plan;span=new_span;}
    }
    best
}
// Schedule independent forward search only when the first portfolio leaves
// a small gap. Use a new construction, preserving the best schedule across
// both searches. Compare progress per slice before extending the new walk.
fn hybrid_portfolio(
    challenge: &Challenge,
    save_solution: &dyn Fn(&Solution) -> Result<()>,
    pre: &Pre,
    effort: &EffortConfig,
    seed: Option<(Solution, u32)>,
    reference: u32,
) -> Result<()> {
    use std::{future::Future, task::{Context, Poll, Waker}};
    let best = std::cell::Cell::new(u32::MAX);
    let elite = std::cell::RefCell::new(None);
    let keep = |s: &Solution| -> Result<()> {
        let m = challenge.evaluate_makespan(s)?;
        if m < best.get() {
            save_solution(s)?;
            best.set(m);
            *elite.borrow_mut() = Some(s.clone());
        }
        Ok(())
    };
    race_views(challenge,&keep,pre,effort,seed,reference)?;
    let score = |m:u32| u64::from(m)*10000/u64::from(reference.max(1));
    if reference==0 || !(8000..=9700).contains(&score(best.get())) ||
        fuel_left()<125_000_000_000 { return Ok(()); }
    let (bound,_,forward_first)=hybrid_products::bottleneck_bounds(challenge);
    if forward_first || best.get().saturating_sub(bound)<=best.get()/450 {return Ok(());}
    let first=best.get();
    let local=std::cell::Cell::new(u32::MAX);
    let observe=|s:&Solution|->Result<()>{
        let mk=challenge.evaluate_makespan(s)?;
        if mk<local.get(){local.set(mk);}
        if mk<best.get(){keep(s)?;}
        Ok(())
    };
    let mut context=Context::from_waker(Waker::noop());
    let clock=fast_engine::tabu::SearchClock::new();
    let mut walk=Box::pin(solve_view(challenge,&observe,pre,effort,None,false,&clock));
    let mut previous=u32::MAX;
    for (stage,units) in [11u64,14,17,18,15].into_iter().enumerate() {
        if fuel_left()<units*1_000_000_000+FUEL_STOP*3 {break;}
        clock.begin(units*1_000_000_000);
        let poll=walk.as_mut().poll(&mut context);
        clock.pause();
        if let Poll::Ready(result)=poll{result?;break;}
        let now=local.get();
        if now==u32::MAX || score(best.get())<=8925 {break;}
        let gap=now.saturating_sub(first);
        if stage==0 && gap>first/35 {break;}
        if stage>=1 && score(first)>8975 && gap>first/100 {break;}
        if stage!=0 {
            let gain=previous.saturating_sub(now);
            if gap > gain.saturating_mul(2)+first/220 {break;}
            if stage>=2 && gain==0 && now>=first {break;}
        }
        previous=now;
    }
    drop(walk);
    // Match interchangeable copies again after the forward walk. Invert
    // delivery and release constraints and let the backward search repair
    // the newly formed blocks, then retain only verified reductions.
    if (8938..=8968).contains(&score(best.get())) && fuel_left()>FUEL_STOP*3+30_000_000_000 {
        let state=elite.borrow().clone();
        if let Some(state)=state {
            let packed=pack_hybrid(challenge,&state,best.get());
            keep(&packed)?;
            let trial=Trial::new(challenge,SearchOrder::Reverse);
            let span=challenge.evaluate_makespan(&packed)?;
            let mut inv=packed.clone();
            let mut j=0;
            for (p,&count) in trial.view.jobs_per_product.iter().enumerate() {
                for _ in 0..count {
                    let row=&mut inv.job_schedule[j];
                    row.clone_from(&packed.job_schedule[trial.original_jobs[j]]);
                    row.reverse();
                    for (k,(m,t)) in row.iter_mut().enumerate(){
                        *t=span-*t-trial.view.product_processing_times[p][k][m];
                    }
                    j+=1;
                }
            }
            let save=|s:&Solution|->Result<()>{
                let m=trial.view.evaluate_makespan(s)?;
                if m<best.get(){keep(&trial.restore(s,m))?;}
                Ok(())
            };
            refine_original(&trial.view,&inv,&save,26_000_000_000)?;
        }
    }
    Ok(())
}

fn race_views(
    challenge: &Challenge,
    save_solution: &dyn Fn(&Solution) -> Result<()>,
    pre: &Pre,
    effort: &EffortConfig,
    seed: Option<(Solution, u32)>,
    reference: u32,
) -> Result<()> {
    use std::{future::Future, task::{Context, Poll, Waker}};
    // Phase budgets below were tuned for a large fuel allowance. When the allowance is
    // small (<= 120B, e.g. the 100B test), plan every phase for 85% of it, spend less on
    // warming each search order and more on the order that wins, and stop cleanly instead
    // of being cut off mid-phase.
    let fuel_at_start = fuel_left();
    let small_budget = fuel_at_start <= 120_000_000_000;
    let plan_scale: f64 = if small_budget { 0.85 * (fuel_at_start as f64 / 100_000_000_000f64) } else { 1.0 };
    let BILLION: u64 = (1_000_000_000f64 * plan_scale) as u64;
    let warm_units: u64 = if small_budget { 6 } else { 18 };
    let slice_units: u64 = if small_budget { 30 } else { 8 };
    let total_cap: u64 = if small_budget { (fuel_at_start as f64 * 0.85) as u64 } else { 215 * 1_000_000_000 };
    let (lower, late, upstream) = hybrid_products::bottleneck_bounds(challenge);
    let relative = |span: u32| u64::from(span) * 1000 / u64::from(reference.max(1));
    let adaptive = !small_budget && reference != 0;
    let limited_gain = adaptive && relative(lower) > 919;
    let best = std::cell::Cell::new(u32::MAX);
    let incumbent = std::cell::RefCell::new(None);
    // The reverse ordering starts with workload-ranked products when a fixed
    // resource lies near the end of the route. Otherwise start with Johnson's
    // order, which emphasizes short releases and long remaining routes.
    let mut context = Context::from_waker(Waker::noop());
    let started = fuel_left();
    let seed_span = seed
        .as_ref()
        .map(|(s, _)| challenge.evaluate_makespan(s))
        .transpose()?;
    if upstream {
        // A fixed upstream machine determines when work reaches the rest of
        // the shop. Optimize its forward schedule before trying other orders.
        let collect = |s: &Solution| -> Result<()> {
            let span = challenge.evaluate_makespan(s)?;
            if span < best.get() {
                save_solution(s)?;
                best.set(span);
                *incumbent.borrow_mut() = Some(s.clone());
            }
            Ok(())
        };
        let clock = fast_engine::tabu::SearchClock::new();
        clock.begin(if limited_gain { 9 * BILLION } else { 28 * BILLION });
        let mut forward = Box::pin(solve_view(
            challenge,
            &collect,
            pre,
            effort,
            seed.clone(),
            false,
            &clock,
        ));
        if let Poll::Ready(result) = forward.as_mut().poll(&mut context) {
            result?;
        }
        drop(forward);
        let initial = incumbent.borrow().clone();
        if let Some(initial) = initial {
            if adaptive && (limited_gain || relative(best.get()) <= 888) {
                return Ok(());
            }
            if best.get().saturating_sub(lower) > best.get() / 650 {
                refine_original(challenge, &initial, &collect, 22 * BILLION)?;
            }
            if best.get().saturating_sub(lower) <= best.get() / 12 {
                return Ok(());
            }
        }
    }
    let orders = if late {
        [
            SearchOrder::ReverseWorkload,
            SearchOrder::Workload,
            SearchOrder::Johnson,
        ]
    } else {
        [
            SearchOrder::Johnson,
            SearchOrder::Workload,
            SearchOrder::Reverse,
        ]
    };
    let trials = orders.map(|order| Trial::new(challenge, order));
    let prepared = trials
        .iter()
        .map(|t| super::preprocess::build_pre(&t.view))
        .collect::<Result<Vec<_>>>()?;
    if let Some(((original, _), span)) = seed.as_ref().zip(seed_span) {
        if span < best.get() {
            save_solution(original)?;
            best.set(span);
            *incumbent.borrow_mut() = Some(original.clone());
        }
    }
    let mut tasks = Vec::with_capacity(trials.len());
    for (i, trial) in trials.iter().enumerate() {
        let seed = seed.as_ref().zip(seed_span).map(|((sol, _), span)| {
            let mut view = sol.clone();
            let mut j = 0;
            for (p, &count) in trial.view.jobs_per_product.iter().enumerate() {
                for _ in 0..count {
                    let row = &mut view.job_schedule[j];
                    row.clone_from(&sol.job_schedule[trial.original_jobs[j]]);
                    if matches!(
                        trial.order,
                        SearchOrder::Reverse | SearchOrder::ReverseWorkload
                    ) {
                        row.reverse();
                        for (s, (m, t)) in row.iter_mut().enumerate() {
                            *t = span - *t - trial.view.product_processing_times[p][s][m];
                        }
                    }
                    j += 1;
                }
            }
            (view, span)
        });
        let prepared = &prepared[i];
        let shared_best = &best;
        let stored = &incumbent;
        tasks.push(Box::pin(async move {
            let collect = |sol: &Solution| -> Result<()> {
                let mk = trial.view.evaluate_makespan(sol)?;
                trial.local_best.set(trial.local_best.get().min(mk));
                if mk < shared_best.get() {
                    let restored = trial.restore(sol, mk);
                    let span = challenge.evaluate_makespan(&restored)?;
                    if span < shared_best.get() {
                        save_solution(&restored)?;
                        shared_best.set(span);
                        *stored.borrow_mut() = Some(restored);
                    }
                }
                Ok(())
            };
            solve_view(
                &trial.view,
                &collect,
                prepared,
                effort,
                seed,
                matches!(
                    trial.order,
                    SearchOrder::Workload | SearchOrder::ReverseWorkload | SearchOrder::Johnson
                ),
                &trial.clock,
            )
            .await
        }));
    }
    let mut finished = [false; 3];
    let mut gain_per_billion = [0u64; 3];
    let mut stagnant_slices = [0u32; 3];
    let mut first_round_seed = None;
    let mut inspected_first_round = false;
    let mut previous = u32::MAX;
    let mut recent_gain = 0u32;
    let mut checkpoint_span = u32::MAX;
    let mut checkpoint_cost = 0u64;
    let mut first_sweep = u32::MAX;
    let mut stable = 0u32;
    loop {
        let spent = started.saturating_sub(fuel_left());
        if fuel_left() < FUEL_STOP * 2 || spent >= total_cap {
            break;
        }
        // Use a decaying estimate of the best recent improvement, since
        // different views can alternate between breakthroughs and plateaus.
        let span = best.get();
        if !small_budget && reference != 0 && span != u32::MAX {
            if previous != u32::MAX {
                recent_gain = (recent_gain * 2 / 3).max(previous.saturating_sub(span));
            }
            previous = span;
            let ratio = relative(span);
            if spent >= 4*BILLION && (limited_gain || ratio <= 892) {
                return Ok(());
            }
            if spent >= 4*BILLION && checkpoint_cost == 0 {
                checkpoint_span = span;
                checkpoint_cost = spent;
            }
            // Compare successive horizons instead of spending a full slice on
            // every ordering. Preserve a race when its progress is accelerating.
            if spent >= checkpoint_cost + 12*BILLION && checkpoint_cost != 0 {
                let gain = checkpoint_span.saturating_sub(span);
                let predicted = relative(span.saturating_sub(2*gain.max(recent_gain)));
                if ratio > 925 && predicted > 918 { return Ok(()); }
                if spent >= 30*BILLION && ratio > 918 && predicted > 914 { return Ok(()); }
                if spent >= 30*BILLION && ratio > 908 && predicted > 905 { break; }
                if spent >= 88*BILLION && ratio > 902 && predicted > 901 && stable>=3 { break; }
                if spent >= 70*BILLION && ratio > 905 && predicted > 904 && stable >= 2 { break; }
                checkpoint_span = span;
                checkpoint_cost = spent;
            }
            if spent >= 18*BILLION {
                // A late improvement buys a longer run. A second view must
                // confirm a poor forecast unless the relaxation already did.
                let forecast = relative(span.saturating_sub(3 * recent_gain));
                if (ratio > 953 && forecast > 946) ||
                    (spent >= 36*BILLION && forecast > 920) {
                    return Ok(());
                }
                if span < first_sweep {
                    first_sweep = span;
                    stable = 0;
                } else {
                    stable += 1;
                }
                // Once every order has been sampled, move a long plateau to
                // the original problem for joint assignment and route repair.
                if spent >= 112*BILLION && stable >= 6 && ratio > 909 { break; }
            }
        }
        // When several machine pools compete, an early schedule can have a
        // different sequence of bottlenecks from the eventual best schedule.
        // Keep one such starting point after the first round of all three views.
        if !inspected_first_round && spent >= 62 * BILLION {
            inspected_first_round = true;
            let span = best.get();
            if span != u32::MAX && lower > 0 && span.saturating_sub(lower) > span / 8 {
                first_round_seed = incumbent.borrow().as_ref().map(|s| (span, s.clone()));
            }
        }
        // A near-tight workload bound certifies that further rounds can improve
        // makespan by less than a small fraction of the current schedule.
        if best.get() != u32::MAX
            && lower > 0
            && best.get().saturating_sub(lower) <= best.get() / 700
        {
            break;
        }
        let warm = trials
            .iter()
            .enumerate()
            .position(|(i, t)| !finished[i] && t.clock.spent.get() < warm_units * BILLION);
        if spent >= 18 * BILLION
            && lower > 0
            && best.get().saturating_sub(lower) <= best.get() / 375
        {
            break;
        }
        if warm.is_none() && lower > 0 && best.get().saturating_sub(lower) <= best.get() / 50 {
            break;
        }
        let promise = |t: &Trial| {
            let score = u64::from(t.local_best.get());
            let remaining = 50u64.saturating_sub(t.clock.spent.get() / BILLION);
            score * (10_000 - 40 - 4 * remaining)
        };
        let selected = warm.or_else(|| {
            (0..3)
                .filter(|&i| !finished[i] && stagnant_slices[i] < 3)
                .min_by_key(|&i| {
                    let current = u64::from(trials[i].local_best.get());
                    let predicted_gain = (gain_per_billion[i]*slice_units).min(current/70);
                    promise(&trials[i]).saturating_sub(predicted_gain*10_000)
                })
        });
        let Some(i) = selected else { break };
        if warm.is_none()
            && finished.iter().any(|&f| f)
            && promise(&trials[i]) > u64::from(best.get()) * 10_000
        {
            break;
        }
        let clock = &trials[i].clock;
        let slice = if warm.is_some() {
            (warm_units * BILLION).saturating_sub(clock.spent.get())
        } else {
            slice_units * BILLION
        };
        // Split the first slice at a checkpoint. If the race is close the
        // same future resumes with its RNG, tabu list and graph intact.
        let slice = if adaptive && spent < 4 * BILLION {
            slice.min(4 * BILLION - spent)
        } else { slice };
        let before = trials[i].local_best.get();
        let fuel_before = fuel_left();
        clock.begin(slice);
        let result = tasks[i].as_mut().poll(&mut context);
        clock.pause();
        if before != u32::MAX && warm.is_none() {
            let gain = u64::from(before.saturating_sub(trials[i].local_best.get()));
            let consumed = fuel_before.saturating_sub(fuel_left()).max(1);
            gain_per_billion[i] = (gain_per_billion[i]/2).max(gain*BILLION/consumed);
            if gain == 0 { stagnant_slices[i] += 1; } else { stagnant_slices[i] = 0; }
        }
        if let Poll::Ready(result) = result {
            result?;
            finished[i] = true;
        }
    }
    drop(tasks);
    if let Some(final_seed) = incumbent.into_inner() {
        let finish = |solution: &Solution| -> Result<()> {
            let span = challenge.evaluate_makespan(solution)?;
            if span < best.get() {
                save_solution(solution)?;
                best.set(span);
            }
            Ok(())
        };
        if !small_budget && fuel_left() > FUEL_STOP * 2 && best.get().saturating_sub(lower) > best.get() / 650 {
            let final_span = best.get();
            let refined = std::cell::RefCell::new(None);
            let capture = |s: &Solution| -> Result<()> {
                let before = best.get();
                finish(s)?;
                if best.get() < before { *refined.borrow_mut() = Some(s.clone()); }
                Ok(())
            };
            let reserve = if adaptive && relative(final_span) > 912 { 9 } else { 22 };
            refine_original(challenge, &final_seed, &capture, reserve * BILLION)?;
            if adaptive && (892..=902).contains(&relative(best.get()))
                && fuel_left() > 16 * BILLION + FUEL_STOP {
                // Reverse *after* matching, so release constraints become
                // delivery constraints. Preserve the forward incumbent.
                let mut reverse = challenge.clone();
                for row in &mut reverse.product_processing_times { row.reverse(); }
                reverse.seed.rotate_left(7);
                let reflect = |c: &Challenge, s: &Solution, mk: u32| {
                    let mut result = s.clone();
                    let mut j = 0;
                    for (ops, &count) in c.product_processing_times.iter().zip(&c.jobs_per_product) {
                        for _ in 0..count {
                            let row = &mut result.job_schedule[j];
                            for ((m, time), op) in row.iter_mut().zip(ops) {
                                *time = mk - *time - op[m];
                            }
                            row.reverse();
                            j += 1;
                        }
                    }
                    result
                };
                let latest = refined.into_inner().unwrap_or_else(|| final_seed.clone());
                let backward = reflect(challenge, &latest, best.get());
                let restore = |s: &Solution| -> Result<()> {
                    let mk = reverse.evaluate_makespan(s)?;
                    if mk < best.get() { finish(&reflect(&reverse, s, mk))?; }
                    Ok(())
                };
                refine_original(&reverse, &backward, &restore, 12 * BILLION)?;
                if (893..=898).contains(&relative(best.get())) && fuel_left()>FUEL_STOP+18*BILLION {
                    // Compress interchangeable copies in both directions before
                    // launching a different assignment walk from the same elite.
                    let packed = pack_hybrid(challenge, &latest, challenge.evaluate_makespan(&latest)?);
                    finish(&packed)?;
                    let mut alternate=challenge.clone();
                    alternate.seed.rotate_right(11);
                    refine_original(&alternate,&packed,&finish,14 * BILLION)?;
                }
            }
            if let Some((early_span, early_seed)) = first_round_seed {
                if early_span > final_span
                    && early_span.saturating_sub(best.get()) <= best.get() / 110
                    && fuel_left() > FUEL_STOP * 2
                {
                    refine_original(challenge, &early_seed, &finish, 18 * BILLION)?;
                }
            }
        }
    }
    Ok(())
}

async fn solve_view(
    challenge: &Challenge,
    save_solution: &dyn Fn(&Solution) -> Result<()>,
    pre: &Pre,
    effort: &EffortConfig,
    seed: Option<(Solution, u32)>,
    short: bool,
    clock: &fast_engine::tabu::SearchClock,
) -> Result<()> {
    let (greedy_sol, greedy_mk) = run_simple_greedy_baseline(challenge)?;
    save_solution(&greedy_sol)?;
    let mut cache: DetCache = HashMap::with_hasher(seeded_hasher(&challenge.seed));
    let mut rng = SmallRng::from_seed(challenge.seed);
    let horizon = pre.machine_load0.iter().cloned().fold(0.0f64, f64::max).max(pre.horizon);
    let time_scale = (horizon * (2.65 + 0.15 * pre.load_cv + 0.10 * pre.jobshopness + 0.10 * pre.high_flex)).max(1.0);
    let rules: Vec<Rule> = vec![Rule::Adaptive,Rule::BnHeavy,Rule::EndTight,Rule::CriticalPath,Rule::MostWork,Rule::LeastFlex,Rule::Regret,Rule::ShortestProc,Rule::FlexBalance,Rule::Reserve];
    let flex01 = (pre.high_flex + pre.jobshopness).clamp(0.0, 1.0);
    let mut best_makespan = greedy_mk;
    let mut best_solution: Option<Solution> = Some(greedy_sol.clone());
    let mut top_solutions: Vec<(Solution,u32)> = Vec::new();
    push_top_solutions(&mut top_solutions, &greedy_sol, greedy_mk, 15);
    let mut feature_cache: HashMap<u64, (Vec<f64>, Vec<f64>, RoutePrefLite)> =
        HashMap::with_capacity_and_hasher(64, seeded_hasher(&challenge.seed));
    let target_margin: u32 = ((pre.avg_op_min*(0.9+0.9*pre.high_flex+0.6*pre.jobshopness)).max(1.0)) as u32;
    let route_w_base: f64 = (0.040+0.10*pre.high_flex+0.08*pre.jobshopness).clamp(0.04,0.22);

    if pre.flow_route.is_some()&&pre.flow_pt_by_job.is_some() {
        if let Ok((sol,mk))=neh_reentrant_flow_solution(pre,challenge.num_jobs,challenge.num_machines) {
            commit_best(save_solution,&mut best_makespan,&mut best_solution,&sol,mk)?;
            push_top_solutions(&mut top_solutions,&sol,mk,15);
        }
    }
    let mut ranked: Vec<(Rule,u32,Solution)>=Vec::with_capacity(rules.len());
    for &rule in &rules {
        let (sol,mk)=construct_solution_conflict(challenge,pre,rule,0,None,&mut rng,None,None,None,0.0,horizon,time_scale)?;
        commit_best(save_solution,&mut best_makespan,&mut best_solution,&sol,mk)?;
        push_top_solutions(&mut top_solutions,&sol,mk,15); ranked.push((rule,mk,sol));
    }
    ranked.sort_by_key(|x|x.1);
    let r0=ranked[0].0; let r1=ranked.get(1).map(|x|x.0).unwrap_or(r0); let r2=ranked.get(2).map(|x|x.0).unwrap_or(r1);
    let mut rule_best: Vec<u32>=vec![u32::MAX;10]; let mut rule_tries: Vec<u32>=vec![0u32;10];
    for (rr,mk,_) in &ranked{let idx=rule_idx(*rr);rule_best[idx]=rule_best[idx].min(*mk);rule_tries[idx]=rule_tries[idx].saturating_add(1);}

    let elite_cap: usize = (6usize + (2.0 * flex01).round() as usize).clamp(6, 8);
    let mut elite: Vec<EliteParams> = Vec::new();
    for i in 0..ranked.len().min(3) {
        let sol=&ranked[i].2; let mk=ranked[i].1;
        let sig=ensure_solution_features(pre,challenge,sol,&mut feature_cache)?;
        let cached=feature_cache.get(&sig).unwrap();
        elite.push(EliteParams{jb:cached.0.clone(),mp:cached.1.clone(),rp:cached.2.clone(),score:mk});
    }
    {
        let sig=ensure_solution_features(pre,challenge,&greedy_sol,&mut feature_cache)?;
        let cached=feature_cache.get(&sig).unwrap();
        elite.push(EliteParams{jb:cached.0.clone(),mp:cached.1.clone(),rp:cached.2.clone(),score:greedy_mk});
    }
    normalize_elite(&mut elite, elite_cap);

    if let Some((seed_sol, seed_mk)) = seed {
        commit_best(save_solution,&mut best_makespan,&mut best_solution,&seed_sol,seed_mk)?;
        push_top_solutions(&mut top_solutions,&seed_sol,seed_mk,15);
        let sig=ensure_solution_features(pre,challenge,&seed_sol,&mut feature_cache)?;
        let cached=feature_cache.get(&sig).unwrap();
        maybe_add_elite(&mut elite,EliteParams{jb:cached.0.clone(),mp:cached.1.clone(),rp:cached.2.clone(),score:seed_mk},elite_cap);
    }

    let num_restarts=effort.hybrid_flow_shop_iters;
    let k_hi=6usize;
    let mut stuck: usize=0;
    let mut escape_cooldown: usize=0;

    for r in 0..num_restarts {
        if escape_cooldown > 0 { escape_cooldown -= 1; }

        if escape_cooldown == 0 {
            if let Some((sol2,mk2)) = maybe_escape_ls(pre,challenge,&mut rng,&top_solutions,best_solution.as_ref().unwrap(),top_solutions.len().min(15),stuck,flex01,&mut cache)? {
                escape_cooldown = 14;
                let improved = commit_best(save_solution,&mut best_makespan,&mut best_solution,&sol2,mk2)?;
                if improved {
                    stuck = 0;
                    let sig=ensure_solution_features(pre,challenge,&sol2,&mut feature_cache)?;
                    let cached=feature_cache.get(&sig).unwrap();
                    maybe_add_elite(&mut elite,EliteParams{jb:cached.0.clone(),mp:cached.1.clone(),rp:cached.2.clone(),score:mk2},elite_cap);
                } else { stuck = stuck.saturating_add(1); }
                push_top_solutions(&mut top_solutions,&sol2,mk2,15);
                continue;
            } else if stuck > 150 { escape_cooldown = 6; }
        }

        let late = r >= (num_restarts*2)/3;
        let (k_min,k_max) = if stuck>170{(4usize,6usize)}else if stuck>90{(3usize,6usize)}else if stuck>35{(2usize,6usize)}else{(2usize,4usize)};

        let rule = if r < 35 {
            let u: f64=rng.gen();
            if u<0.11{Rule::FlexBalance}else if u<0.18{Rule::ShortestProc}else if u<0.50{r0}else if u<0.75{r1}else if u<0.90{r2}else{rules[rng.gen_range(0..rules.len())]}
        } else {
            choose_rule_bandit(&mut rng,&rules,&rule_best,&rule_tries,best_makespan,target_margin,stuck,false,late)
        };

        let k = if k_max<=k_min{k_min}else if stuck>120&&rng.gen::<f64>()<0.55{k_max}else{rng.gen_range(k_min..=k_max)}.min(k_hi);
        let learn_base = (0.09+0.24*pre.jobshopness+0.20*pre.high_flex).clamp(0.06,0.44);
        let learn_boost = (1.0+0.38*((stuck as f64)/120.0).clamp(0.0,1.0)).clamp(1.0,1.38);
        let learn_p = (learn_base*learn_boost).clamp(0.0,0.65);

        if stuck > 80 && !top_solutions.is_empty() && rng.gen::<f64>() < 0.04 {
            let idx=pick_top_idx(&mut rng,&top_solutions); let (sref,mkref)=(&top_solutions[idx].0,top_solutions[idx].1);
            let sig=ensure_solution_features(pre,challenge,sref,&mut feature_cache)?;
            let cached=feature_cache.get(&sig).unwrap();
            maybe_add_elite(&mut elite,EliteParams{jb:cached.0.clone(),mp:cached.1.clone(),rp:cached.2.clone(),score:mkref},elite_cap);
        }

        let use_learn = !elite.is_empty() && rng.gen::<f64>() < learn_p;
        let target = if best_makespan<(u32::MAX/2){Some(best_makespan.saturating_add(target_margin))}else{None};

        let (mut sol, mut mk) = if use_learn {
            let mix_p=(0.055+0.10*pre.high_flex+0.09*pre.jobshopness+0.16*((stuck as f64)/160.0).clamp(0.0,1.0)).clamp(0.05,0.40);
            let base_idx=pick_elite_idx(&mut rng,&elite); let mut mp_idx=base_idx; let mut rp_idx=base_idx;
            if elite.len()>1&&rng.gen::<f64>()<mix_p{mp_idx=pick_elite_idx(&mut rng,&elite);}
            if elite.len()>1&&rng.gen::<f64>()<mix_p{rp_idx=pick_elite_idx(&mut rng,&elite);}
            let drop_mp_p=(0.030+0.060*pre.high_flex).clamp(0.03,0.10); let drop_rp_p=(0.030+0.070*pre.jobshopness).clamp(0.03,0.12);
            let mp_opt=if rng.gen::<f64>()<drop_mp_p{None}else{Some(&elite[mp_idx].mp)};
            let rp_opt=if rng.gen::<f64>()<drop_rp_p{None}else{Some(&elite[rp_idx].rp)};
            let jitter=(0.80+0.70*rng.gen::<f64>()).clamp(0.65,1.55);
            let route_w=if rp_opt.is_some(){(route_w_base*jitter).clamp(route_w_base*0.55,0.45)}else{0.0};
            construct_solution_conflict(challenge,pre,rule,k,target,&mut rng,Some(&elite[base_idx].jb),mp_opt.map(|v|&**v),rp_opt,route_w,horizon,time_scale)?
        } else {
            construct_solution_conflict(challenge,pre,rule,k,target,&mut rng,None,None,None,0.0,horizon,time_scale)?
        };

        if let Some((sol2,mk2))=maybe_intensify_ls(pre,challenge,&mut rng,&sol,mk,best_makespan,target_margin,stuck,late,&mut cache)?{sol=sol2;mk=mk2;}

        let ridx=rule_idx(rule); rule_tries[ridx]=rule_tries[ridx].saturating_add(1); rule_best[ridx]=rule_best[ridx].min(mk);
        let improved=commit_best(save_solution,&mut best_makespan,&mut best_solution,&sol,mk)?;

        if improved {
            stuck=0;
            let sig=ensure_solution_features(pre,challenge,&sol,&mut feature_cache)?;
            let cached=feature_cache.get(&sig).unwrap();
            maybe_add_elite(&mut elite,EliteParams{jb:cached.0.clone(),mp:cached.1.clone(),rp:cached.2.clone(),score:mk},elite_cap);
        } else {
            stuck=stuck.saturating_add(1);
            let add_p=(0.075+0.025*flex01).clamp(0.07,0.11);
            if mk<=best_makespan.saturating_add(target_margin/2)&&rng.gen::<f64>()<add_p {
                let sig=ensure_solution_features(pre,challenge,&sol,&mut feature_cache)?;
                let cached=feature_cache.get(&sig).unwrap();
                maybe_add_elite(&mut elite,EliteParams{jb:cached.0.clone(),mp:cached.1.clone(),rp:cached.2.clone(),score:mk},elite_cap);
            }
        }
        push_top_solutions(&mut top_solutions,&sol,mk,15);
    }
    let route_w_ls: f64=(route_w_base*1.40).clamp(route_w_base,0.40);
    let mut refine_results: Vec<(Solution,u32)>=Vec::new();
    let refine_top_len=top_solutions.len();
    let mut refine_phase_exact_sigs: Vec<u64>=Vec::with_capacity(refine_top_len);
    for (sol,_) in top_solutions.iter() {
        refine_phase_exact_sigs.push(exact_solution_sig64(sol));
    }
    for (idx,(base_sol,_)) in top_solutions.iter().enumerate() {
        let sig=refine_phase_exact_sigs[idx];
        match feature_cache.entry(sig) {
            std::collections::hash_map::Entry::Occupied(_) => {}
            std::collections::hash_map::Entry::Vacant(e) => {
                let jb=job_bias_from_solution(pre,base_sol)?;
                let mp_base=machine_penalty_from_solution(pre,base_sol,challenge.num_machines)?;
                let rp_base=route_pref_from_solution_lite(pre,base_sol,challenge)?;
                e.insert((jb,mp_base,rp_base));
            }
        }
        let target_ls=if best_makespan<(u32::MAX/2){Some(best_makespan.saturating_add(target_margin/2))}else{None};
        let mix_ref_p=(0.045+0.10*pre.high_flex+0.09*pre.jobshopness).clamp(0.04,0.22);
        for attempt in 0..10 {
            let rule=match attempt{0=>r0,1=>Rule::Adaptive,2=>Rule::BnHeavy,3=>Rule::EndTight,4=>Rule::Regret,5=>Rule::CriticalPath,6=>Rule::LeastFlex,7=>Rule::MostWork,8=>Rule::FlexBalance,_=>Rule::ShortestProc};
            let k=match attempt%6{0=>2,1=>3,2=>4,3=>5,4=>3,_=>2}.min(k_hi);
            let (mut sol,mut mk)={
                let cached=feature_cache.get(&sig).unwrap();
                let jb:&[f64]=&cached.0;
                let mut mp_ref: Option<&Vec<f64>>=Some(&cached.1);
                let mut rp_ref: Option<&RoutePrefLite>=Some(&cached.2);
                if !elite.is_empty()&&rng.gen::<f64>()<mix_ref_p {
                    let eidx=pick_elite_idx(&mut rng,&elite);
                    if rng.gen::<f64>()<0.62{mp_ref=Some(&elite[eidx].mp);}
                    if rng.gen::<f64>()<0.72{rp_ref=Some(&elite[eidx].rp);}
                    if rng.gen::<f64>()<0.055{rp_ref=None;}
                }
                let rw_j=if rp_ref.is_some(){(route_w_ls*(0.86+0.50*rng.gen::<f64>())).clamp(route_w_ls*0.70,0.45)}else{0.0};
                construct_solution_conflict(challenge,pre,rule,k,target_ls,&mut rng,Some(jb),mp_ref.map(|v|&**v),rp_ref,rw_j,horizon,time_scale)
            }?;
            if let Some((sol2,mk2))=maybe_intensify_ls(pre,challenge,&mut rng,&sol,mk,best_makespan,target_margin,attempt,true,&mut cache)?{sol=sol2;mk=mk2;}
            if commit_best(save_solution,&mut best_makespan,&mut best_solution,&sol,mk)? {
                let sig2=ensure_solution_features(pre,challenge,&sol,&mut feature_cache)?;
                let cached2=feature_cache.get(&sig2).unwrap();
                maybe_add_elite(&mut elite,EliteParams{jb:cached2.0.clone(),mp:cached2.1.clone(),rp:cached2.2.clone(),score:mk},elite_cap);
            }
            refine_results.push((sol,mk));
        }
    }
    for (sol,mk) in refine_results { push_top_solutions(&mut top_solutions,&sol,mk,15); }

    let post_band = target_margin.saturating_mul(3).max(((pre.avg_op_min * (1.0 + 0.80 * flex01)).round() as u32).max(2));
    let ls_base_indices = select_seed_portfolio_indices(best_solution.as_ref(), best_makespan, &top_solutions, 15, 15, post_band);
    for &i in &ls_base_indices {
        let base_sol=&top_solutions[i].0;
        if let Some((sol2,mk2))=cached_cbm(pre,challenge,base_sol,40,64,12,&mut cache)?{
            commit_best(save_solution,&mut best_makespan,&mut best_solution,&sol2,mk2)?;
            push_top_solutions(&mut top_solutions,&sol2,mk2,15);
        }
    }
    if let Some(ref sol)=best_solution.clone() {
        if pre.high_flex+pre.jobshopness > 0.55 {
            if let Some((sol2,mk2))=cached_cbm(pre,challenge,sol,50,80,14,&mut cache)?{
                commit_best(save_solution,&mut best_makespan,&mut best_solution,&sol2,mk2)?;
            }
        }
    }
    if let Some(ref sol)=best_solution.clone() {
        let sig_best_exact=exact_solution_sig64(sol);
        let gr_base_indices = select_seed_portfolio_indices(Some(sol), best_makespan, &top_solutions, 15, 4, post_band);

        let mut best_improved: Option<(Solution, u32)> = None;

        if let Ok(Some((sol2, mk2))) = cached_gr(pre, challenge, sol, &mut cache) {
            if mk2 < best_makespan { best_improved = Some((sol2, mk2)); }
        }

        for &idx in &gr_base_indices {
            let base=&top_solutions[idx].0;
            if exact_solution_sig64(base)==sig_best_exact { continue; }
            if let Ok(Some((sol2, mk2))) = cached_gr(pre, challenge, base, &mut cache) {
                if mk2 < best_makespan && best_improved.as_ref().map_or(true, |x| mk2 < x.1) {
                    best_improved = Some((sol2, mk2));
                }
            }
        }

        if let Some((sol2, mk2)) = best_improved {
            best_makespan = mk2;
            best_solution = Some(sol2.clone());
            push_top_solutions(&mut top_solutions,&sol2,mk2,15);
            save_solution(&sol2)?;
        }
    }
    {
        let bridge_seed_cap = if flex01 > 0.55 { 4usize } else { 3usize };
        let bridge_rounds = if flex01 > 0.60 { 2usize } else { 1usize };
        let bridge_indices = select_seed_portfolio_indices(
            best_solution.as_ref(),
            best_makespan,
            &top_solutions,
            top_solutions.len().min(15),
            bridge_seed_cap,
            post_band,
        );
        let mut bridge_results: Vec<(Solution,u32)> = Vec::with_capacity(bridge_indices.len());
        let mut bridge_sigs: Vec<u64> = Vec::with_capacity(bridge_indices.len());
        for &idx in &bridge_indices {
            let base_sol=&top_solutions[idx].0;
            let base_mk=top_solutions[idx].1;
            let sig=exact_solution_sig64(base_sol);
            if bridge_sigs.contains(&sig) { continue; }
            bridge_sigs.push(sig);
            if let Some((sol2,mk2))=bottleneck_bridge_repair(pre,challenge,base_sol,base_mk,3,bridge_rounds)?{
                commit_best(save_solution,&mut best_makespan,&mut best_solution,&sol2,mk2)?;
                bridge_results.push((sol2,mk2));
            }
        }
        for (sol,mk) in bridge_results {
            push_top_solutions(&mut top_solutions,&sol,mk,15);
        }
    }
    {
        let tenure=((pre.total_ops as f64).sqrt() as usize).clamp(6,16);
        let tabu_seed_cap=effort.hybrid_flow_shop_tabu_seeds;
        let seed_indices = select_seed_portfolio_indices(best_solution.as_ref(), best_makespan, &top_solutions, top_solutions.len().min(15), tabu_seed_cap, post_band.saturating_mul(2));
        let mut seeds: Vec<(Solution,u32)> = Vec::with_capacity(tabu_seed_cap);
        if let Some(ref sol)=best_solution {
            seeds.push((sol.clone(),best_makespan));
        }
        for &idx in &seed_indices {
            if seeds.len()>=tabu_seed_cap{break;}
            let (sol,mk)=(&top_solutions[idx].0, top_solutions[idx].1);
            let sig=exact_solution_sig64(sol);
            if seeds.iter().any(|(s,_)|exact_solution_sig64(s)==sig){continue;}
            seeds.push((sol.clone(),mk));
        }
        for (sol,mk) in top_solutions.iter().take(8) {
            if seeds.len()>=tabu_seed_cap{break;}
            let sig=exact_solution_sig64(sol);
            if seeds.iter().any(|(s,_)|exact_solution_sig64(s)==sig){continue;}
            seeds.push((sol.clone(),*mk));
        }
        for (seed_sol,seed_mk) in seeds {
            let (sol2,mk2)=tabu_ils_hfs(pre,challenge,&seed_sol,seed_mk,effort.hybrid_flow_shop_tabu_iters,tenure,effort.hybrid_flow_shop_tabu_stagnation,effort.hybrid_flow_shop_tabu_reassign_every)?;
            commit_best(save_solution,&mut best_makespan,&mut best_solution,&sol2,mk2)?;
        }
    }
    if let Some(ref sol) = best_solution.clone() {
        if let Some((sol2,mk2))=cached_cbm(pre,challenge,sol,44,70,12,&mut cache)?{
            commit_best(save_solution,&mut best_makespan,&mut best_solution,&sol2,mk2)?;
        }
    }
    if let Some(ref sol) = best_solution.clone() {
        let left = clock.remaining();
        let cap = if effort.hfs_tabu_fuel == 0 { u64::MAX } else { effort.hfs_tabu_fuel };
        let cap = cap.min(left / 5 * 4);
        let spend = cap.min(left.saturating_sub(FUEL_STOP));
        let fuel_floor = left.saturating_sub(spend);
        let other = match pick_diverse_top_solution(sol, &top_solutions, top_solutions.len()) {
            Some(i) if exact_solution_sig64(&top_solutions[i].0) != exact_solution_sig64(sol) => {
                &top_solutions[i].0
            }
            _ => sol,
        };
        let _anchor: fn(&Pre, &Challenge, &Solution, u32, &Solution, u64) -> Result<(Solution, u32)> =
            tabu_ember_hfs;
        let (sol2, mk2) = run_incremental_tabu(challenge, save_solution, sol, best_makespan, other, fuel_floor,short,clock).await?;
        commit_best(save_solution, &mut best_makespan, &mut best_solution, &sol2, mk2)?;
    }

    if let Some(sol)=best_solution {
        save_solution(&sol)?;
        hybrid_products::search(challenge, &sol, save_solution,short,clock).await?;
    }

    Ok(())
}
// Identical jobs are interchangeable at a stage boundary. Match an operation
// to the first ready copy and reuse slack on other eligible machines while
// reserving enough time for every pending operation in the old schedule.
fn pack_hybrid(c:&Challenge,base:&Solution,mut span:u32)->Solution {
    let mut best = base.clone();
    let mut product = Vec::new();
    for (p,&n) in c.jobs_per_product.iter().enumerate() {
        product.extend(std::iter::repeat(p).take(n));
    }
    let stages=best.job_schedule[0].len();
    let mut slots=Vec::with_capacity(stages*product.len());
    let mut queues=vec![Vec::new();c.num_machines];
    let mut waiting=vec![Vec::new();product.len()*stages];
    for pass in 0..6 {
        let back=pass%2==1;
        slots.clear();
        for (j,row) in best.job_schedule.iter().enumerate(){
            let p=product[j];
            for (s,&(m,t)) in row.iter().enumerate(){
                let d=c.product_processing_times[p][s][&m];
                slots.push((if back{span-t-d}else{t},m,p,s));
            }
            waiting[p*stages].push((0u32,j));
        }
        slots.sort_unstable();
        for &(t,m,_,_) in slots.iter().rev(){queues[m].push(t);}
        let mut tails=vec![0u32;c.num_machines];
        let mut next=best.clone();
        for &(t,m,p,s) in &slots {
            queues[m].pop();
            let k=if back{stages-1-s}else{s};
            let idx=p*stages+k;
            let group=&mut waiting[idx];
            let r=group.iter().enumerate().min_by_key(|x|*x.1).unwrap().0;
            let (release,j)=group.swap_remove(r);
            let durations=&c.product_processing_times[p][s];
            let begin=tails[m].max(release);
            let mut pick=(begin+durations[&m],0,m,begin);
            if pass>=2 {
                for (&a,&d) in durations {
                    let start=tails[a].max(release);
                    let end=start+d;
                    if end<=*queues[a].last().unwrap_or(&span) && start<=t {
                        pick=pick.min((end,1,a,start));
                    }
                }
            }
            let (finish,_,machine,at)=pick;
            tails[machine]=finish;
            next.job_schedule[j][s]=(machine,at);
            if k+1<stages { waiting[idx+1].push((finish,j)); }
        }
        let length=*tails.iter().max().unwrap();
        if back {
            for (j,row) in next.job_schedule.iter_mut().enumerate(){
                for (s,(m,t)) in row.iter_mut().enumerate(){
                    *t=length-*t-c.product_processing_times[product[j]][s][m];
                }
            }
        }
        if length<=span{best=next;span=length;}
    }
    best
}
