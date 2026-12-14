// Fast floor construction and bidirectional priority / regret / auction constructors.
use super::*;
use super::graph::Graph;
use rand::{rngs::SmallRng, seq::SliceRandom, Rng, SeedableRng};

/// Reproduces the challenge's effort-0 dispatch baseline so the very first saved
/// schedule always satisfies the active greedy makespan cutoff.
pub(crate) fn floor(data: &Data, seed: [u8; 32], best: &mut Best) -> Result<()> {
    let n = data.n_jobs;
    let nm = data.m;
    let mut outer = SmallRng::from_seed(seed);
    let work: Vec<f64> = data
        .jobs()
        .map(|(a, b)| data.ops[a..=b].iter().map(|x| x.work).sum())
        .collect();

    let use_bits = n <= 64;
    let mut jobs_bits = vec![0u64; nm];
    let mut jobs_vec = if use_bits {
        Vec::new()
    } else {
        vec![Vec::new(); nm]
    };
    let mut idle = Vec::with_capacity(nm);
    let mut opts: Vec<(f64, (u32, usize, usize))> = Vec::with_capacity(n);

    for pass in 0..15 {
        let random = pass >= 5;
        let mut local = SmallRng::seed_from_u64(if random { outer.gen::<u64>() } else { 0 });
        let rule = if random {
            outer.gen_range(0..5usize)
        } else {
            pass
        };
        let top = if random {
            outer.gen_range(2..=5usize)
        } else {
            1
        };

        let mut row: Vec<Vec<u32>> = vec![Vec::new(); nm];
        let mut todo: Vec<usize> = data.starts.clone();
        let mut ready = vec![0u32; n];
        let mut free = vec![0u32; nm];
        let mut rem = work.clone();
        let mut left = data.n_ops;
        let mut t = 0u32;

        while left != 0 {
            idle.clear();
            if use_bits {
                jobs_bits.fill(0);
            } else {
                for b in &mut jobs_vec {
                    b.clear();
                }
            }
            let mut next = u32::MAX;
            for (m, &time) in free.iter().enumerate() {
                if time <= t {
                    idle.push(m);
                } else if time < next {
                    next = time;
                }
            }
            if random {
                idle.shuffle(&mut local);
            }
            for j in 0..n {
                let v = todo[j];
                if v == 0 {
                    continue;
                }
                if ready[j] > t {
                    if ready[j] < next {
                        next = ready[j];
                    }
                    continue;
                }
                if use_bits {
                    for &(m, _) in &data.ops[v].alt {
                        jobs_bits[m] |= 1u64 << j;
                    }
                } else {
                    for &(m, _) in &data.ops[v].alt {
                        jobs_vec[m].push(j);
                    }
                }
            }
            for &m in &idle {
                opts.clear();
                if use_bits {
                    let mut cands = jobs_bits[m];
                    while cands != 0 {
                        let j = cands.trailing_zeros() as usize;
                        cands &= cands - 1;
                        if ready[j] > t {
                            continue;
                        }
                        let v = todo[j];
                        let x = &data.ops[v];
                        let p = x.dur[m];
                        let end_m = t + p;
                        if x.alt.iter().any(|&(l, d)| free[l].max(t) + d < end_m) {
                            continue;
                        }
                        let weight = match rule {
                            0 => -rem[j],
                            1 => -((data.ends[j] + 1 - v) as f64),
                            2 => x.alt.len() as f64,
                            3 => p as f64,
                            _ => -(p as f64),
                        };
                        opts.push((weight, (p, x.alt.len(), j)));
                    }
                } else {
                    for &j in &jobs_vec[m] {
                        if ready[j] > t {
                            continue;
                        }
                        let v = todo[j];
                        let x = &data.ops[v];
                        let p = x.dur[m];
                        let end_m = t + p;
                        if x.alt.iter().any(|&(l, d)| free[l].max(t) + d < end_m) {
                            continue;
                        }
                        let weight = match rule {
                            0 => -rem[j],
                            1 => -((data.ends[j] + 1 - v) as f64),
                            2 => x.alt.len() as f64,
                            3 => p as f64,
                            _ => -(p as f64),
                        };
                        opts.push((weight, (p, x.alt.len(), j)));
                    }
                }
                if opts.is_empty() {
                    continue;
                }
                let (_, (_, _, j)) = if random {
                    opts.sort_unstable_by(|a, b| a.partial_cmp(b).unwrap());
                    opts[local.gen_range(0..top.min(opts.len()))]
                } else {
                    let mut pick = opts[0];
                    for &cand in &opts[1..] {
                        if cand.0 < pick.0 - 1e-9
                            || ((pick.0 - cand.0).abs() <= 1e-9 && cand.1 < pick.1)
                        {
                            pick = cand;
                        }
                    }
                    pick
                };
                let v = todo[j];
                let x = &data.ops[v];
                row[m].push(v as u32);
                todo[j] = x.k as usize;
                rem[j] = (rem[j] - x.work).max(0.0);
                let finish = t + x.dur[m];
                free[m] = finish;
                ready[j] = finish;
                if finish < next {
                    next = finish;
                }
                left -= 1;
            }
            t = next;
        }
        let mk = free.into_iter().max().unwrap_or(0);
        if mk < best.mk {
            if let Some(g) = Graph::new(data, row) {
                best.offer(data, &g)?;
            }
        }
    }
    Ok(())
}

/// Fast bidirectional multi-rule priority dispatcher for `JobShop` (fixed machines).
pub(crate) fn jssp_dispatch(
    data: &Data,
    rng: &mut Random,
    rule: usize,
    back: bool,
    randomized: bool,
) -> Graph {
    let n = data.n_jobs;
    let nm = data.m;
    let mut line: Vec<Vec<u32>> = vec![Vec::new(); nm];
    let mut ready = vec![0u32; n];
    let mut free = vec![0u32; nm];
    let mut todo: Vec<usize> = if back {
        data.ends.clone()
    } else {
        data.starts.clone()
    };
    let mut active: Vec<usize> = (0..n).collect();

    // Remaining machine load for dynamic bottleneck-aware rules
    let mut rem_mload = vec![0i32; nm];
    for v in 1..data.ops.len() {
        let (m, p) = data.ops[v].alt[0];
        rem_mload[m] += p as i32;
    }

    let w_tail = match rule & 7 {
        0 => 14,
        1 => 22,
        2 => 8,
        3 => 18,
        4 => 12,
        5 => 28,
        6 => 16,
        _ => 10,
    };
    let w_proc: i32 = match rule & 7 {
        0 => -4,
        1 => 4,
        2 => -12,
        3 => 10,
        4 => 0,
        5 => -6,
        6 => 6,
        _ => -2,
    };
    let w_bn: i32 = match rule & 7 {
        3 | 4 | 6 => 6,
        5 => 10,
        _ => 2,
    };
    let noise_span: u32 = if randomized {
        64 + (rng.next() & 255)
    } else {
        0
    };

    while !active.is_empty() {
        // Compute earliest completion time across all ready operations (GT active schedule!)
        let mut min_end = u32::MAX;
        let mut crit_m = 0usize;
        for &job in &active {
            let v = todo[job];
            let (m, p) = data.ops[v].alt[0];
            let end = ready[job].max(free[m]) + p;
            if end < min_end {
                min_end = end;
                crit_m = m;
            }
        }

        // Giffler-Thompson conflict set on `crit_m` (or relaxed delay window)
        let delay = if randomized && (rule & 1) == 1 {
            (min_end >> 6).min(18)
        } else {
            0
        };
        let cutoff = min_end + delay;

        let mut best_score = i64::MIN;
        let mut best_idx = 0usize;
        let mut found = false;

        for (idx, &job) in active.iter().enumerate() {
            let v = todo[job];
            let op = &data.ops[v];
            let (m, p) = op.alt[0];
            if m != crit_m {
                continue;
            }
            let s = ready[job].max(free[m]);
            if s >= cutoff {
                continue;
            }
            let tail = if back { op.head } else { op.tail } as i64;
            let next_v = if back { op.j } else { op.k } as usize;
            let next_bn = if next_v != 0 {
                rem_mload[data.ops[next_v].alt[0].0] as i64
            } else {
                0
            };
            let mut sc = (w_tail as i64) * tail
                + (w_proc as i64) * (p as i64)
                + (w_bn as i64) * (next_bn >> 4)
                - (s as i64) * 16;
            if noise_span != 0 {
                sc += rng.pick_u32(noise_span) as i64;
            }
            if !found || sc > best_score {
                best_score = sc;
                best_idx = idx;
                found = true;
            }
        }

        let job = active[best_idx];
        let v = todo[job];
        let op = &data.ops[v];
        let (m, p) = op.alt[0];
        let s = ready[job].max(free[m]);
        let finish = s + p;
        line[m].push(v as u32);
        free[m] = finish;
        ready[job] = finish;
        rem_mload[m] -= p as i32;

        let nxt = if back { op.j } else { op.k } as usize;
        todo[job] = nxt;
        if nxt == 0 {
            active.swap_remove(best_idx);
        }
    }

    if back {
        for seq in &mut line {
            seq.reverse();
        }
    }
    Graph::new(data, line).unwrap()
}

/// Bidirectional regret + bottleneck-load + Lagrangian-price + consensus FJSP/HFS constructor.
/// Uses zero integer divisions in its inner loop.
pub(crate) fn fjsp_regret_construct(
    data: &Data,
    rng: &mut Random,
    back: bool,
    top_k: usize,
    consensus: Option<&[Vec<f32>]>,
    use_prices: bool,
) -> Graph {
    let nj = data.n_jobs;
    let nm = data.m;
    let mut line: Vec<Vec<u32>> = vec![Vec::new(); nm];
    let mut ready = vec![0u32; nj];
    let mut avail = vec![0u32; nm];
    let mut todo: Vec<usize> = if back {
        data.ends.clone()
    } else {
        data.starts.clone()
    };
    let mut load = data.static_load.clone();
    let mut work = vec![0u32; nm];
    let mut total_work = 0u32;
    let mut remaining = data.n_ops;
    let mut time = 0u32;

    let inv_load_scale = 1.0 / data.avg_static_load;
    let inv_scar_scale = 1.0 / data.avg_scarcity;
    let inv_op_scale = 1.0 / data.avg_op_min;
    let inv_horizon = 1.0 / (data.bound.max(1) as f64);
    let inv_n_ops = 1.0 / (data.n_ops.max(1) as f64);
    let flex_base = 1.0 / data.avg_flex;
    let price_w = if use_prices {
        0.15 + 0.35 * ((rng.next() & 255) as f64 * (1.0 / 256.0))
    } else {
        0.0
    };
    let load_sign = if data.high { -0.55 } else { 0.55 };

    let mut cands: Vec<(f64, usize, u32, usize)> = Vec::with_capacity(nj);

    while remaining > 0 {
        // Find current live bottleneck machine
        let mut bn_m = usize::MAX;
        let mut bn_w = 0u32;
        for m in 0..nm {
            if work[m] > bn_w {
                bn_w = work[m];
                bn_m = m;
            }
        }
        if total_work == 0 || (bn_w as u64) * (nm as u64) < (total_work as u64) + ((total_work as u64) >> 3) {
            bn_m = usize::MAX;
        }

        let progress = 1.0 - (remaining as f64) * inv_n_ops;
        let limit = if top_k <= 1 {
            1
        } else {
            let decay = (1.0 - progress).max(0.0);
            let w = 1.0 + ((top_k - 1) as f64) * decay * decay.sqrt();
            (w as usize).clamp(1, 6)
        };
        let end_w = 0.78 + 0.65 * progress;
        let reg_w = 0.72 + 0.18 * (1.0 - progress);
        let route_w = 0.95 * (1.0 - 0.50 * progress);

        for m in 0..nm {
            if avail[m] > time {
                continue;
            }
            cands.clear();
            let start_m = time;
            let load_n = load[m] * inv_load_scale;
            let scar_n = data.scarcity[m] * inv_scar_scale;
            let price_pen = price_w * (data.price[m].min(4.0) - 1.0);
            let bn_pen = if m == bn_m { 0.35 } else { 0.0 };

            for j in 0..nj {
                let v = todo[j];
                if v == 0 || ready[j] > time {
                    continue;
                }
                let op = &data.ops[v];
                let pt = op.dur[m];
                if pt == 0 {
                    continue;
                }
                // Check earliest completion across all eligible machines for op v
                let mut best_end = u32::MAX;
                let mut second_end = u32::MAX;
                for &(k, d) in &op.alt {
                    let e = avail[k].max(time) + d;
                    if e < best_end {
                        second_end = best_end;
                        best_end = e;
                    } else if e < second_end {
                        second_end = e;
                    }
                }
                if start_m + pt != best_end {
                    continue;
                }
                let flex = op.alt.len();
                let inv_f = 1.0 / (flex as f64);
                let regret = if second_end == u32::MAX {
                    data.avg_op_min * 2.5
                } else {
                    (second_end - best_end) as f64
                };
                let reg_n = (regret * inv_op_scale).min(6.0);
                let rem_tail = if back { op.head } else { op.tail } as f64 * inv_horizon;
                let end_n = (best_end as f64) * inv_horizon;
                let proc_n = (pt as f64) * inv_op_scale;
                let mut sc = 1.10 * rem_tail
                    + reg_w * reg_n
                    + 0.55 * inv_f
                    + 0.45 * scar_n * (inv_f - flex_base)
                    + load_sign * load_n
                    - end_w * end_n
                    - 0.14 * proc_n;
                if flex >= 2 {
                    sc -= price_pen + bn_pen;
                }
                if let Some(route) = consensus {
                    sc += route_w * (route[v][m] as f64);
                }
                if limit > 1 {
                    let pos = cands.partition_point(|a| a.0 > sc);
                    if pos < limit {
                        if cands.len() == limit {
                            cands.pop();
                        }
                        cands.insert(pos, (sc, j, pt, v));
                    }
                } else if cands.is_empty() || sc > cands[0].0 {
                    cands.clear();
                    cands.push((sc, j, pt, v));
                }
            }

            if cands.is_empty() {
                continue;
            }
            let (_, j, pt, v) = if limit > 1 {
                cands[rng.pick(cands.len())]
            } else {
                cands[0]
            };
            let end = start_m + pt;
            line[m].push(v as u32);
            avail[m] = end;
            ready[j] = end;
            work[m] += pt;
            total_work += pt;
            let op = &data.ops[v];
            let delta = (op.min as f64) / (op.alt.len() as f64);
            for &(mm, _) in &op.alt {
                load[mm] = (load[mm] - delta).max(0.0);
            }
            todo[j] = if back { op.j } else { op.k } as usize;
            remaining -= 1;
        }

        if remaining == 0 {
            break;
        }
        let mut next = u32::MAX;
        for &t in &avail {
            if t > time && t < next {
                next = t;
            }
        }
        for j in 0..nj {
            if todo[j] != 0 && ready[j] > time && ready[j] < next {
                next = ready[j];
            }
        }
        if next == u32::MAX {
            break;
        }
        time = next;
    }

    if back {
        for seq in &mut line {
            seq.reverse();
        }
    }
    Graph::new(data, line).unwrap()
}

/// Bidirectional Lagrangian-priced auction constructor (especially strong on fjsp_high & fjsp_medium).
/// Uses multiply-high reciprocal instead of integer division!
pub(crate) fn fjsp_auction(
    data: &Data,
    rng: &mut Random,
    pass: usize,
    priced: bool,
    consensus: Option<&[Vec<f32>]>,
) -> Graph {
    let back = (pass & 1) != 0;
    let nj = data.n_jobs;
    let nm = data.m;
    let mut line: Vec<Vec<u32>> = vec![Vec::new(); nm];
    let mut ready = vec![0i32; nj];
    let mut free = vec![0i32; nm];
    let mut todo: Vec<usize> = if back {
        data.ends.clone()
    } else {
        data.starts.clone()
    };
    let mut active: Vec<usize> = (0..nj).collect();
    let mut place: Vec<usize> = (0..nj).collect();

    let price_mix = if priced { rng.pick(101) as i32 } else { 0 };
    let price: Vec<i32> = data
        .price
        .iter()
        .map(|&w| (100 - price_mix + ((price_mix as f64) * w.min(4.0)) as i32).max(6))
        .collect();
    let urgent = if data.high {
        rng.pick(9) as i32 + 1
    } else {
        rng.pick(45) as i32
    };
    // Choose power-of-2 wait or precomputed reciprocal to avoid integer division
    let wait_shift = if data.high {
        4 + (rng.next() & 1) // 16 or 32
    } else {
        5 + (rng.next() & 1) // 32 or 64
    };
    let wait = 1i32 << wait_shift;
    let bias = if data.high {
        rng.pick(900) as i32
    } else {
        rng.pick(4500) as i32
    };
    let short = rng.pick(30) as i32 - 8;
    let noise = rng.pick(if data.high { 800 } else { 5500 }) as u32;
    let cons_w = if consensus.is_some() { 1400.0 } else { 0.0 };

    let use_bits = nj <= 64;
    let mut pending_bits = vec![0u64; nm];
    let mut pending_vec = if use_bits {
        Vec::new()
    } else {
        vec![Vec::new(); nm]
    };
    for j in 0..nj {
        for &(m, _) in &data.ops[todo[j]].alt {
            if use_bits {
                pending_bits[m] |= 1u64 << j;
            } else {
                pending_vec[m].push(j);
            }
        }
    }
    let mut block = vec![0i32; nm];

    while !active.is_empty() {
        let mut m = 0usize;
        let mut t = i32::MAX;
        for l in 0..nm {
            let has = if use_bits {
                pending_bits[l] != 0
            } else {
                !pending_vec[l].is_empty()
            };
            if has {
                let x = free[l].max(block[l]);
                if x < t {
                    t = x;
                    m = l;
                }
            }
        }
        let mut top = i32::MIN;
        let mut job = 0usize;
        let mut soon = i32::MAX;

        if use_bits {
            let mut cand = pending_bits[m];
            while cand != 0 {
                let j = cand.trailing_zeros() as usize;
                cand &= cand - 1;
                let v = todo[j];
                let op = &data.ops[v];
                let p = op.dur[m] as i32;
                let r = ready[j];
                let start = r.max(t);
                let mut other = i32::MAX;
                for &(k, d) in &op.alt {
                    if m != k {
                        let cost =
                            (free[k].max(block[k]) - start).max(0) * wait + price[k] * (d as i32);
                        if cost < other {
                            other = cost;
                        }
                    }
                }
                let regret = other.saturating_sub(price[m] * p).min(8500);
                if regret < -bias && r <= t {
                    let delta = ((-regret - bias) >> wait_shift) + 1;
                    let s = t + delta;
                    if s < soon {
                        soon = s;
                    }
                    continue;
                }
                if r > t {
                    if r < soon {
                        soon = r;
                    }
                    continue;
                }
                let q = if back { op.head } else { op.tail } as i32;
                let cb = match consensus {
                    Some(rt) => (rt[v][m] as f64 * cons_w) as i32,
                    None => 0,
                };
                let rank = regret + ((urgent * q) >> 2) - short * p + cb
                    + if noise > 0 { rng.pick_u32(noise) as i32 } else { 0 };
                if rank > top {
                    top = rank;
                    job = j;
                }
            }
        } else {
            for &j in &pending_vec[m] {
                let v = todo[j];
                let op = &data.ops[v];
                let p = op.dur[m] as i32;
                let r = ready[j];
                let start = r.max(t);
                let mut other = i32::MAX;
                for &(k, d) in &op.alt {
                    if m != k {
                        let cost =
                            (free[k].max(block[k]) - start).max(0) * wait + price[k] * (d as i32);
                        if cost < other {
                            other = cost;
                        }
                    }
                }
                let regret = other.saturating_sub(price[m] * p).min(8500);
                if regret < -bias && r <= t {
                    let delta = ((-regret - bias) >> wait_shift) + 1;
                    let s = t + delta;
                    if s < soon {
                        soon = s;
                    }
                    continue;
                }
                if r > t {
                    if r < soon {
                        soon = r;
                    }
                    continue;
                }
                let q = if back { op.head } else { op.tail } as i32;
                let cb = match consensus {
                    Some(rt) => (rt[v][m] as f64 * cons_w) as i32,
                    None => 0,
                };
                let rank = regret + ((urgent * q) >> 2) - short * p + cb
                    + if noise > 0 { rng.pick_u32(noise) as i32 } else { 0 };
                if rank > top {
                    top = rank;
                    job = j;
                }
            }
        }

        if top == i32::MIN {
            block[m] = soon;
            continue;
        }
        let v = todo[job];
        let op = &data.ops[v];
        if use_bits {
            for &(k, _) in &op.alt {
                pending_bits[k] &= !(1u64 << job);
            }
        } else {
            for &(k, _) in &op.alt {
                if let Some(pos) = pending_vec[k].iter().position(|&x| x == job) {
                    pending_vec[k].swap_remove(pos);
                }
            }
        }
        free[m] = t + op.dur[m] as i32;
        ready[job] = free[m];
        line[m].push(v as u32);
        let nxt = if back { op.j } else { op.k } as usize;
        todo[job] = nxt;
        if nxt == 0 {
            let i = place[job];
            active.swap_remove(i);
            if i < active.len() {
                place[active[i]] = i;
            }
        } else {
            for &(k, _) in &data.ops[nxt].alt {
                if use_bits {
                    pending_bits[k] |= 1u64 << job;
                } else {
                    pending_vec[k].push(job);
                }
                if ready[job] < block[k] {
                    block[k] = ready[job];
                }
            }
        }
    }

    if back {
        for seq in &mut line {
            seq.reverse();
        }
    }
    Graph::new(data, line).unwrap()
}

/// Fast serial dispatch constructor (bidirectional, Lagrangian-priced) for diversity.
pub(crate) fn fjsp_serial_dispatch(
    data: &Data,
    rng: &mut Random,
    pass: usize,
    priced: bool,
    consensus: Option<&[Vec<f32>]>,
) -> Graph {
    let back = (pass & 1) != 0;
    let nj = data.n_jobs;
    let nm = data.m;
    let mut line: Vec<Vec<u32>> = vec![Vec::new(); nm];
    let mut ready = vec![0u32; nj];
    let mut free = vec![0u32; nm];
    let mut todo: Vec<usize> = if back {
        data.ends.clone()
    } else {
        data.starts.clone()
    };
    let mut active: Vec<usize> = (0..nj).collect();

    let weight = if data.high {
        3 + rng.pick(50) as i32
    } else {
        rng.pick(90) as i32
    };
    let exp = if priced {
        (rng.pick(110) as f64) * 0.01
    } else {
        0.0
    };
    let prices: Vec<i32> = data
        .price
        .iter()
        .map(|&w| (100.0 * (1.0 - exp + exp * w.min(5.0))).max(3.0) as i32)
        .collect();
    let noise = if pass < 2 { 0 } else { rng.pick(400) as i32 };
    let work = rng.pick(35) as i32;
    let length = rng.pick(61) as i32 - 30;
    let priority: Vec<i32> = data
        .ops
        .iter()
        .map(|x| {
            let remain = if back { x.head } else { x.tail } as i32;
            let nterm = (noise * (rng.next() & 255) as i32) >> 8;
            let wterm = (work * remain) >> 4;
            let lterm = (length * x.min as i32) >> 4;
            (nterm + wterm + lterm) * 8
        })
        .collect();

    while !active.is_empty() {
        let mut best_rank = i32::MAX;
        let mut best_i = 0usize;
        let mut best_m = 0usize;
        let mut best_p = 0u32;
        let mut best_s = 0u32;

        for (i, &job) in active.iter().enumerate() {
            let v = todo[job];
            let x = &data.ops[v];
            let r = ready[job];
            let mut bm_cost = i32::MAX;
            let mut bm = 0usize;
            let mut bp = 0u32;
            let mut bs = 0u32;
            for &(m, p) in &x.alt {
                let s = r.max(free[m]);
                let cb = match consensus {
                    Some(rt) => -((rt[v][m] as f64 * 1200.0) as i32),
                    None => 0,
                };
                let cost = prices[m] * (p as i32) + weight * ((s - r) as i32) + cb;
                if cost < bm_cost {
                    bm_cost = cost;
                    bm = m;
                    bp = p;
                    bs = s;
                }
            }
            let rank = (bs as i32) * 100 - priority[v];
            if rank < best_rank {
                best_rank = rank;
                best_i = i;
                best_m = bm;
                best_p = bp;
                best_s = bs;
            }
        }
        let job = active[best_i];
        let v = todo[job];
        line[best_m].push(v as u32);
        let finish = best_s + best_p;
        free[best_m] = finish;
        ready[job] = finish;
        let nxt = if back { data.ops[v].j } else { data.ops[v].k } as usize;
        todo[job] = nxt;
        if nxt == 0 {
            active.swap_remove(best_i);
        }
    }

    if back {
        for seq in &mut line {
            seq.reverse();
        }
    }
    Graph::new(data, line).unwrap()
}
