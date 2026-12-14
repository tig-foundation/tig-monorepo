// Flow Shop engine: multi-start NEH (sum, KK1, Palmer, Johnson/CDS, bottleneck),
// Ruiz-Stutzle Iterated Greedy + critical-job insertion LS on exact non-delay bitset decoder,
// followed by zero-noise disjunctive-graph N5/N6 tabu search + Carlier reentrant bottleneck polish.
use super::*;
use super::graph::{Graph, Move};

struct Table {
    p: Vec<Vec<u32>>,
    h: Vec<Vec<u32>>,
    q: Vec<Vec<u32>>,
    buf: Vec<u32>,
    m: usize,
}

impl Table {
    fn new(data: &Data, back: bool) -> Self {
        let n = data.n_jobs;
        let m = data.ends[0] - data.starts[0] + 1;
        let p: Vec<Vec<u32>> = data
            .jobs()
            .map(|(a, b)| {
                let mut row: Vec<u32> = data.ops[a..=b].iter().map(|x| x.min).collect();
                if back {
                    row.reverse();
                }
                row
            })
            .collect();
        Self {
            p,
            h: vec![vec![0; m + 1]; n + 1],
            q: vec![vec![0; m + 1]; n + 1],
            buf: vec![0; m],
            m,
        }
    }

    /// Exact Taillard O(n * m) optimal insertion of a block of 1+ jobs with minimum-idle tie-break.
    fn put(&mut self, seq: &mut Vec<usize>, block: &[usize]) {
        let m = self.m;
        let n = seq.len();
        self.q[n].fill(0);
        for (i, &x) in seq.iter().enumerate() {
            let mut h = 0u32;
            let px = &self.p[x];
            for k in 0..m {
                h = h.max(self.h[i][k]) + px[k];
                self.h[i + 1][k] = h;
            }
        }
        for i in (0..n).rev() {
            let mut q = 0u32;
            let px = &self.p[seq[i]];
            for k in (0..m).rev() {
                q = q.max(self.q[i + 1][k]) + px[k];
                self.q[i][k] = q;
            }
        }
        let mut best_c = u32::MAX;
        let mut best_idle = u32::MAX;
        let mut best_i = 0usize;
        for i in 0..=n {
            self.buf.copy_from_slice(&self.h[i][..m]);
            let mut idle = 0u32;
            for &x in block {
                let mut h = 0u32;
                let px = &self.p[x];
                for k in 0..m {
                    idle += h.saturating_sub(self.buf[k]);
                    h = h.max(self.buf[k]) + px[k];
                    self.buf[k] = h;
                }
            }
            let mut c = 0u32;
            let qi = &self.q[i];
            for k in 0..m {
                let v = self.buf[k] + qi[k];
                if v > c {
                    c = v;
                }
            }
            if c < best_c || (c == best_c && idle < best_idle) {
                best_c = c;
                best_idle = idle;
                best_i = i;
            }
        }
        seq.splice(best_i..best_i, block.iter().copied());
    }
}

/// Blazing-fast non-delay bitset decoder for reentrant flow shops (when n_jobs <= 64, m <= 64, max_dur < 256).
fn decode_fast<const SAVE: bool>(
    data: &Data,
    seq: &[usize],
    back: bool,
    limit: u32,
    lines: &mut [Vec<u32>],
) -> u32 {
    let mut event = [0u64; 256];
    let mut slots = [0u64; 4];
    let mut ready = [0u64; 64];
    let mut job = [0usize; 64];
    let mut idle = u64::MAX;
    let mut load = [0u32; 64];
    let mut time = 0u32;
    let mut t = 0usize;
    let mut hot = 0u64;
    let mut todo = data.n_ops;

    for (k, &j) in seq.iter().enumerate() {
        let v = if back { data.ends[j] } else { data.starts[j] };
        job[k] = v;
        let m = data.ops[v].alt[0].0;
        ready[m] |= 1u64 << k;
        hot |= 1u64 << m;
    }
    for op in &data.ops[1..] {
        load[op.alt[0].0] += op.min;
    }

    loop {
        let mut todo_m = idle & hot;
        while todo_m != 0 {
            let m = todo_m.trailing_zeros() as usize;
            todo_m &= todo_m - 1;
            if ready[m] == 0 {
                continue;
            }
            let j = ready[m].trailing_zeros() as usize;
            ready[m] &= ready[m] - 1;
            let v = job[j];
            let op = unsafe { data.ops.get_unchecked(v) };
            if !SAVE && time + load[m] >= limit {
                return limit;
            }
            load[m] -= op.min;
            if SAVE {
                lines[m].push(v as u32);
            }
            let stop = (t + op.min as usize) & 255;
            event[stop] |= 1u64 << j;
            slots[stop >> 6] |= 1u64 << (stop & 63);
            idle ^= 1u64 << m;
            todo -= 1;
        }
        if todo == 0 && !SAVE {
            let mut end_t = time;
            for s in 0..256 {
                if event[s] != 0 {
                    let cand = time + ((256 + s - t) & 255) as u32;
                    if cand > end_t {
                        end_t = cand;
                    }
                }
            }
            return end_t;
        }
        if todo == 0 {
            break;
        }
        let mut w = t >> 6;
        let mut mask = slots[w] & (u64::MAX << (t & 63));
        while mask == 0 {
            w = (w + 1) & 3;
            mask = slots[w];
        }
        let slot = (w << 6) + mask.trailing_zeros() as usize;
        time += ((256 + slot - t) & 255) as u32;
        t = slot;
        slots[w] &= !(1u64 << (slot & 63));
        let mut jobs = event[t];
        event[t] = 0;
        hot = 0;
        while jobs != 0 {
            let j = jobs.trailing_zeros() as usize;
            jobs &= jobs - 1;
            let x = unsafe { data.ops.get_unchecked(job[j]) };
            let m = x.alt[0].0;
            idle |= 1u64 << m;
            hot |= 1u64 << m;
            let nxt = if back { x.j } else { x.k } as usize;
            job[j] = nxt;
            if nxt != 0 {
                let a = unsafe { data.ops.get_unchecked(nxt) }.alt[0].0;
                ready[a] |= 1u64 << j;
                hot |= 1u64 << a;
            }
        }
    }
    if back {
        for l in lines {
            l.reverse();
        }
    }
    time
}

/// General fallback decoder when n_jobs > 64 or m > 64 or max_dur >= 256.
fn decode_general(data: &Data, seq: &[usize], back: bool) -> Graph {
    let n = data.n_jobs;
    let nm = data.m;
    let mut lines: Vec<Vec<u32>> = vec![Vec::new(); nm];
    let mut todo: Vec<usize> = seq
        .iter()
        .map(|&j| if back { data.ends[j] } else { data.starts[j] })
        .collect();
    let mut ready = vec![0u32; n];
    let mut free = vec![0u32; nm];
    let mut left = data.n_ops;
    let mut t = 0u32;
    while left > 0 {
        let mut next = u32::MAX;
        for m in 0..nm {
            if free[m] > t {
                if free[m] < next {
                    next = free[m];
                }
                continue;
            }
            for k in 0..n {
                let v = todo[k];
                if v == 0 {
                    continue;
                }
                if ready[k] > t {
                    if ready[k] < next {
                        next = ready[k];
                    }
                    continue;
                }
                let op = &data.ops[v];
                if op.alt[0].0 == m {
                    lines[m].push(v as u32);
                    let fin = t + op.min;
                    free[m] = fin;
                    ready[k] = fin;
                    if fin < next {
                        next = fin;
                    }
                    todo[k] = if back { op.j } else { op.k } as usize;
                    left -= 1;
                    break;
                }
            }
        }
        if left == 0 {
            break;
        }
        if next == u32::MAX {
            break;
        }
        t = next;
    }
    if back {
        for l in &mut lines {
            l.reverse();
        }
    }
    Graph::new(data, lines).unwrap()
}

fn build_graph_from_seq(data: &Data, seq: &[usize], back: bool) -> Graph {
    if data.n_jobs <= 64 && data.m <= 64 && data.max_dur < 256 {
        let mut lines = vec![Vec::new(); data.m];
        decode_fast::<true>(data, seq, back, u32::MAX, &mut lines);
        Graph::new(data, lines).unwrap()
    } else {
        decode_general(data, seq, back)
    }
}

/// Generate diverse classic initial job priority orderings for multi-start NEH:
/// 0: Total work descending (classic NEH)
/// 1: Kalczynski-Kamburowski weighted (sum + std-proxy)
/// 2: Palmer slope index
/// 3: Johnson 2-half split
/// 4: Bottleneck-machine weighted sum
fn initial_orders(data: &Data, back: bool) -> Vec<Vec<usize>> {
    let n = data.n_jobs;
    let m = data.ends[0] - data.starts[0] + 1;
    let mut pts: Vec<Vec<u32>> = Vec::with_capacity(n);
    for (a, b) in data.jobs() {
        let mut row: Vec<u32> = data.ops[a..=b].iter().map(|x| x.min).collect();
        if back {
            row.reverse();
        }
        pts.push(row);
    }

    let mut orders = Vec::with_capacity(5);

    // 0: Sum processing time descending
    let mut o0: Vec<usize> = (0..n).collect();
    o0.sort_by_key(|&j| std::cmp::Reverse(pts[j].iter().sum::<u32>()));
    orders.push(o0);

    // 1: Mean + spread (KK-style tie-breaker)
    let mut o1: Vec<usize> = (0..n).collect();
    o1.sort_by_key(|&j| {
        let sum: u64 = pts[j].iter().map(|&x| x as u64).sum();
        let sq: u64 = pts[j].iter().map(|&x| (x as u64) * (x as u64)).sum();
        std::cmp::Reverse(sum * 4 + (sq >> 5))
    });
    orders.push(o1);

    // 2: Palmer slope index (increasing early-to-late slope)
    let mut o2: Vec<usize> = (0..n).collect();
    o2.sort_by_key(|&j| {
        let mut slope: i64 = 0;
        for (k, &p) in pts[j].iter().enumerate() {
            let w = (2 * (k as i64) + 1) - (m as i64);
            slope += w * (p as i64);
        }
        std::cmp::Reverse(slope)
    });
    orders.push(o2);

    // 3: Johnson 2-half rule
    let half = (m >> 1).max(1);
    let mut left_g = Vec::new();
    let mut right_g = Vec::new();
    for j in 0..n {
        let a: u32 = pts[j][..half].iter().sum();
        let b: u32 = pts[j][half..].iter().sum();
        if a <= b {
            left_g.push((a, j));
        } else {
            right_g.push((b, j));
        }
    }
    left_g.sort_unstable();
    right_g.sort_unstable_by(|a, b| b.0.cmp(&a.0));
    let mut o3 = Vec::with_capacity(n);
    for (_, j) in left_g {
        o3.push(j);
    }
    for (_, j) in right_g {
        o3.push(j);
    }
    orders.push(o3);

    // 4: Weighted by static machine load (prioritizes jobs heavy on bottleneck/reentrant machines)
    let mut o4: Vec<usize> = (0..n).collect();
    let mut mach_load = vec![0u32; data.m];
    for op in &data.ops[1..] {
        mach_load[op.alt[0].0] += op.min;
    }
    o4.sort_by_key(|&j| {
        let (a, b) = (data.starts[j], data.ends[j]);
        let score: u64 = data.ops[a..=b]
            .iter()
            .map(|op| (op.min as u64) * (mach_load[op.alt[0].0] as u64))
            .sum();
        std::cmp::Reverse(score)
    });
    orders.push(o4);

    orders
}

/// Zero-noise disjunctive-graph N5/N6 tabu search on the reentrant flow-shop DAG.
/// Breaks out of permutation-only schedules on reentrant machines!
fn reentrant_dag_polish(
    data: &Data,
    g: &mut Graph,
    best: &mut Best,
    rng: &mut Random,
    max_iters: usize,
) -> Result<()> {
    let n = data.ops.len();
    let mut blocks: Vec<(usize, usize, usize)> = Vec::with_capacity(128);
    let mut arc_tabu = vec![0u32; 16384];
    let mut local_best = g.clone();
    let mut local_mk = g.mk;
    let mut stale = 0u32;

    for iter in 1..=(max_iters as u32) {
        if (iter & 255) == 0 && (low_fuel() || best.mk <= data.bound) {
            break;
        }
        g.critical_blocks_fast(&mut blocks);
        if blocks.is_empty() {
            break;
        }

        let mut best_est = u32::MAX;
        let mut best_mv = Move::default();
        let mut fb_est = u32::MAX;
        let mut fb_mv = Move::default();

        for &(m, bi, bj) in &blocks {
            let seq = &g.line[m];
            let len = seq.len();
            let d = &g.d;

            // N5 endpoint adjacent swaps + N6 block-endpoint relocations
            let endpoints: [(usize, usize); 2] = if bj == bi + 1 {
                [(bi, bi + 1), (usize::MAX, usize::MAX)]
            } else {
                [(bi, bi + 1), (bj - 1, bj)]
            };
            for &(p1, p2) in &endpoints {
                if p1 == usize::MAX {
                    continue;
                }
                let u = seq[p1];
                let v = seq[p2];
                let xu = d[u as usize];
                let xv = d[v as usize];
                if xu.k == v {
                    continue;
                }
                let r_v = d[xv.j as usize].c.max(d[xu.a as usize].c);
                let r_u = (r_v + xv.p).max(d[xu.j as usize].c);
                let q_u = d[xu.k as usize].q.max(d[xv.b as usize].q);
                let q_v = (q_u + xu.p).max(d[xv.k as usize].q);
                let est = (r_v + xv.p + q_v).max(r_u + xu.p + q_u);

                let mv = Move {
                    v: u,
                    left: v,
                    right: xv.b,
                    m: m as u16,
                    p: xu.p,
                };
                let key = ((u as usize).wrapping_mul(2654435761) ^ (v as usize).wrapping_mul(2443)) & 16383;
                let is_tabu = arc_tabu[key] > iter;
                let asp = est < best.mk;
                if (!is_tabu || asp) && (est < best_est || (est == best_est && (rng.next() & 3) == 0)) {
                    best_est = est;
                    best_mv = mv;
                }
                if est < fb_est {
                    fb_est = est;
                    fb_mv = mv;
                }
            }

            // Exact N6/N7 intra-block endpoint relocations (Taillard/BV exact prefix/suffix recurrence)
            if bj - bi >= 2 {
                let first = seq[bi];
                let last = seq[bj];
                let x_first = d[first as usize];
                let x_last = d[last as usize];
                let left_bi = if bi > 0 { seq[bi - 1] } else { 0 };
                let right_bj = if bj + 1 < len { seq[bj + 1] } else { 0 };

                let mut finish = d[left_bi as usize].c;
                let mut via = 0u32;
                let mut sum_p = x_first.p;
                let mut exit = x_first.p + d[x_first.k as usize].q;
                for t in (bi + 1)..=bj {
                    let y = seq[t];
                    let xy = d[y as usize];
                    finish = finish.max(d[xy.j as usize].c) + xy.p;
                    via = via.max(finish + d[xy.k as usize].q);
                    if t >= bi + 2 {
                        let y_next = if t + 1 < len { seq[t + 1] } else { 0 };
                        let est_a = via.max(
                            finish.max(d[x_first.j as usize].c)
                                + x_first.p
                                + d[y_next as usize].q.max(d[x_first.k as usize].q),
                        );
                        if est_a < best_est && g.fast_acyclic_ok(first, y, y_next) {
                            let key = ((y as usize).wrapping_mul(2654435761)
                                ^ (first as usize).wrapping_mul(2443))
                                & 16383;
                            if arc_tabu[key] <= iter || est_a < best.mk {
                                best_est = est_a;
                                best_mv = Move {
                                    v: first,
                                    left: y,
                                    right: y_next,
                                    m: m as u16,
                                    p: x_first.p,
                                };
                            }
                        }
                        let r_y = d[left_bi as usize].c.max(d[xy.j as usize].c) + xy.p;
                        let est_b = (r_y + d[xy.k as usize].q).max(
                            r_y.max(d[x_first.j as usize].c)
                                + exit.max(sum_p + d[y_next as usize].q),
                        );
                        if est_b < best_est && g.fast_acyclic_ok(y, left_bi, first) {
                            let key = ((y as usize).wrapping_mul(2654435761)
                                ^ (first as usize).wrapping_mul(2443))
                                & 16383;
                            if arc_tabu[key] <= iter || est_b < best.mk {
                                best_est = est_b;
                                best_mv = Move {
                                    v: y,
                                    left: left_bi,
                                    right: first,
                                    m: m as u16,
                                    p: xy.p,
                                };
                            }
                        }
                    }
                    sum_p += xy.p;
                    exit = exit.max(sum_p + d[xy.k as usize].q);
                }

                let mut tail_acc = d[right_bj as usize].q;
                let mut via_b = 0u32;
                let mut sum_pb = x_last.p;
                let mut enter = x_last.p + d[x_last.j as usize].c;
                let mut t = bj;
                while t > bi {
                    t -= 1;
                    let y = seq[t];
                    let xy = d[y as usize];
                    tail_acc = tail_acc.max(d[xy.k as usize].q) + xy.p;
                    via_b = via_b.max(tail_acc + d[xy.j as usize].c);
                    if t + 2 <= bj {
                        let y_prev = if t > 0 { seq[t - 1] } else { 0 };
                        let est_c = via_b.max(
                            tail_acc.max(d[x_last.k as usize].q)
                                + x_last.p
                                + d[y_prev as usize].c.max(d[x_last.j as usize].c),
                        );
                        if est_c < best_est && g.fast_acyclic_ok(last, y_prev, y) {
                            let key = ((last as usize).wrapping_mul(2654435761)
                                ^ (y as usize).wrapping_mul(2443))
                                & 16383;
                            if arc_tabu[key] <= iter || est_c < best.mk {
                                best_est = est_c;
                                best_mv = Move {
                                    v: last,
                                    left: y_prev,
                                    right: y,
                                    m: m as u16,
                                    p: x_last.p,
                                };
                            }
                        }
                        let q_y = d[right_bj as usize].q.max(d[xy.k as usize].q) + xy.p;
                        let est_d = (q_y + d[xy.j as usize].c).max(
                            q_y.max(d[x_last.k as usize].q)
                                + enter.max(sum_pb + d[y_prev as usize].c),
                        );
                        if est_d < best_est && g.fast_acyclic_ok(y, last, right_bj) {
                            let key = ((last as usize).wrapping_mul(2654435761)
                                ^ (y as usize).wrapping_mul(2443))
                                & 16383;
                            if arc_tabu[key] <= iter || est_d < best.mk {
                                best_est = est_d;
                                best_mv = Move {
                                    v: y,
                                    left: last,
                                    right: right_bj,
                                    m: m as u16,
                                    p: xy.p,
                                };
                            }
                        }
                    }
                    sum_pb += xy.p;
                    enter = enter.max(sum_pb + d[xy.j as usize].c);
                }
            }
        }

        let mv = if best_mv.v != 0 { best_mv } else { fb_mv };
        if mv.v == 0 {
            break;
        }
        let xv = g.d[mv.v as usize];
        let tenure = 7 + (rng.next() & 7);
        if xv.a != 0 {
            let k = ((xv.a as usize).wrapping_mul(2654435761) ^ (mv.v as usize).wrapping_mul(2443)) & 16383;
            arc_tabu[k] = iter + tenure;
        }
        if xv.b != 0 {
            let k = ((mv.v as usize).wrapping_mul(2654435761) ^ (xv.b as usize).wrapping_mul(2443)) & 16383;
            arc_tabu[k] = iter + tenure;
        }

        if let Some(mk) = g.try_apply_move(data, mv) {
            if mk < local_mk {
                local_mk = mk;
                local_best.copy_from_graph(g);
                stale = 0;
                if mk < best.mk {
                    best.offer(data, g)?;
                    if mk <= data.bound {
                        return Ok(());
                    }
                }
            } else {
                stale += 1;
                if stale >= 700 {
                    break;
                }
            }
        } else {
            stale += 1;
            if stale >= 700 {
                break;
            }
        }
    }
    let _ = n;
    g.copy_from_graph(&local_best);
    Ok(())
}

fn search_flow_basin(
    data: &Data,
    table: &mut Table,
    init_seq: Vec<usize>,
    init_val: u32,
    back: bool,
    iters: u32,
    rng: &mut Random,
    best_mk_ref: u32,
) -> (Vec<usize>, u32) {
    let n = data.n_jobs;
    let mut seq = init_seq;
    let mut cur = init_val;
    let mut record = cur;
    let mut elite = seq.clone();
    let mut stale = 0u32;
    let mut ig_cd = 0u32;

    for it in 0..iters {
        if (it & 127) == 0 && (low_fuel() || record <= data.bound || best_mk_ref <= data.bound) {
            break;
        }
        let mut test = seq.clone();
        ig_cd += 1;
        if ig_cd >= 45 {
            ig_cd = 0;
            let d = 3usize.min(n.saturating_sub(2));
            let mut block = Vec::with_capacity(d);
            for _ in 0..d {
                block.push(test.remove(rng.pick(test.len())));
            }
            if block.len() >= 3 {
                table.put(&mut test, &block[..2]);
                table.put(&mut test, &block[2..]);
            } else {
                for &j in &block {
                    table.put(&mut test, &[j]);
                }
            }
        } else {
            let i = rng.pick(n);
            let j = rng.pick(n);
            if i == j {
                continue;
            }
            match rng.pick(6) {
                0 => {
                    let b = (2 + rng.pick(4)).min(n - 1);
                    let s = i.min(n - b);
                    let block: Vec<usize> = test.drain(s..s + b).collect();
                    let ins = j.min(n - b);
                    test.splice(ins..ins, block);
                }
                1 | 2 => test.swap(i, j),
                _ => {
                    let x = test.remove(i);
                    test.insert(j, x);
                }
            }
        }

        let temp = 2 + (stale >> 6).min(14);
        let accept_slack = if rng.pick(7) == 0 {
            rng.pick_u32(temp)
        } else {
            0
        };
        let cap = cur + 1 + accept_slack;
        let score = decode_fast::<false>(data, &test, back, cap, &mut []);
        stale += 1;
        if score < cap {
            seq = test;
            cur = score;
            if cur < record {
                record = cur;
                elite.clone_from(&seq);
                stale = 0;
            }
        }
        if stale > 0 && (stale & 255) == 0 {
            seq.clone_from(&elite);
            cur = record;
        }
    }

    // One fast exhaustive single-job insertion pass around `elite` with tight `limit = best_sc` pruning!
    if record > data.bound && !low_fuel() {
        for i in 0..n {
            let x = elite[i];
            let mut best_pos = i;
            let mut best_sc = record;
            let mut trial = elite.clone();
            trial.remove(i);
            for p in 0..n {
                if p == i {
                    continue;
                }
                trial.insert(p, x);
                let sc = decode_fast::<false>(data, &trial, back, best_sc, &mut []);
                if sc < best_sc {
                    best_sc = sc;
                    best_pos = p;
                }
                trial.remove(p);
            }
            if best_sc < record {
                elite.remove(i);
                elite.insert(best_pos, x);
                record = best_sc;
            }
        }
    }
    (elite, record)
}

pub(crate) fn solve(data: &Data, best: &mut Best, rng: &mut Random, _variant: u64) -> Result<()> {
    let n = data.n_jobs;
    let fast_ok = n <= 64 && data.m <= 64 && data.max_dur < 256;
    let mut top_graphs: Vec<Graph> = Vec::with_capacity(6);
    if let Some(ref g0) = best.g {
        top_graphs.push(g0.clone());
    }

    for back in [false, true] {
        if low_fuel() || best.mk <= data.bound {
            break;
        }
        let mut table = Table::new(data, back);
        let orders = initial_orders(data, back);

        // Classic sum-work descending NEH is the primary basin (consistently strong on reentrant flow shops)
        let mut seq0 = Vec::with_capacity(n);
        for &j in &orders[0] {
            table.put(&mut seq0, &[j]);
        }
        let val0 = if fast_ok {
            decode_fast::<false>(data, &seq0, back, u32::MAX, &mut [])
        } else {
            build_graph_from_seq(data, &seq0, back).mk
        };

        // Also check alternative NEH priority rules (KK1, Palmer, Johnson, Bottleneck) for free diversity
        let mut alt_seq = Vec::new();
        let mut alt_val = val0;
        for ord in &orders[1..] {
            let mut seq = Vec::with_capacity(n);
            for &j in ord {
                table.put(&mut seq, &[j]);
            }
            let val = if fast_ok {
                decode_fast::<false>(data, &seq, back, alt_val, &mut [])
            } else {
                build_graph_from_seq(data, &seq, back).mk
            };
            if val < alt_val {
                alt_val = val;
                alt_seq = seq;
            }
        }

        if fast_ok {
            let (elite, rec0) =
                search_flow_basin(data, &mut table, seq0, val0, back, 3400, rng, best.mk);
            let g = build_graph_from_seq(data, &elite, back);
            best.offer(data, &g)?;
            top_graphs.push(g);

            if !alt_seq.is_empty() && best.mk > data.bound && !low_fuel() {
                // Quick secondary exploration without exhaustive LS if an alt NEH strictly beat classic NEH
                let mut cur_s = alt_seq;
                let mut cur_v = alt_val;
                let mut best_s = cur_s.clone();
                let mut best_v = cur_v;
                for _ in 0..700u32 {
                    let i = rng.pick(n);
                    let j = rng.pick(n);
                    if i == j {
                        continue;
                    }
                    let mut test = cur_s.clone();
                    let x = test.remove(i);
                    test.insert(j, x);
                    let sc = decode_fast::<false>(data, &test, back, cur_v + 1, &mut []);
                    if sc <= cur_v {
                        cur_s = test;
                        cur_v = sc;
                        if sc < best_v {
                            best_v = sc;
                            best_s = cur_s.clone();
                        }
                    }
                }
                if best_v < rec0 {
                    let g1 = build_graph_from_seq(data, &best_s, back);
                    best.offer(data, &g1)?;
                    top_graphs.push(g1);
                }
            }
        } else {
            let chosen = if !alt_seq.is_empty() { alt_seq } else { seq0 };
            let g = build_graph_from_seq(data, &chosen, back);
            best.offer(data, &g)?;
            top_graphs.push(g);
        }
    }

    // 14 fast non-permutation bidirectional dispatch schedules: essential on reentrant flow shops
    // where a job's later visit to a bottleneck machine should overtake another job's earlier visit!
    if best.mk > data.bound && !low_fuel() {
        for pass in 0..14usize {
            if best.mk <= data.bound || low_fuel() {
                break;
            }
            let g = construct::jssp_dispatch(data, rng, pass >> 1, (pass & 1) != 0, pass >= 8);
            if best.offer(data, &g)? || g.mk <= best.mk + (best.mk >> 7) {
                top_graphs.push(g);
            }
        }
    }

    if best.mk <= data.bound || low_fuel() {
        return Ok(());
    }

    // Disjunctive-graph reentrant polish on the best incumbent (plus #2 distinct basin if within 0.3%)
    top_graphs.sort_by_key(|g| g.mk);
    let best_mk0 = top_graphs[0].mk;
    for (idx, g) in top_graphs.iter_mut().take(2).enumerate() {
        if low_fuel() || best.mk <= data.bound {
            break;
        }
        if idx > 0 && g.mk > best_mk0 + (best_mk0 >> 8) {
            break;
        }
        if sbp::sbp_reoptimize(data, g, 8, 2, 400) {
            best.offer(data, g)?;
            if best.mk <= data.bound {
                return Ok(());
            }
        }
        reentrant_dag_polish(data, g, best, rng, if idx == 0 { 3600 } else { 1800 })?;
        if best.mk <= data.bound {
            return Ok(());
        }
        if sbp::sbp_reoptimize(data, g, 6, 2, 400) {
            best.offer(data, g)?;
        }
    }

    Ok(())
}
