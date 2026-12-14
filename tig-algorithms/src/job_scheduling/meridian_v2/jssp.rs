// Job Shop Scheduling engine:
// - Multi-rule bidirectional Giffler-Thompson dispatch portfolio + Exact Carlier SBP seeds
// - Ultra-fast single-path N5 tabu engine with flat triangular pair-tabu & guided critical kicks
// - Surgical N7 intra-block bursts + i-TSAB elite backtracking + Carlier SBP reoptimization.
use super::*;
use super::graph::{Graph, Move};

const JSSP_FUEL_CAP: u64 = 86_000_000_000; // ~0.80x Ember Pinatubo (107G), ~0.57x Krakatoa (150G)

#[inline]
fn jssp_distance(a: &Graph, b: &Graph) -> usize {
    let mut dist = 0usize;
    for v in 1..a.d.len() {
        if a.d[v].a != b.d[v].a {
            dist += 1;
        }
    }
    dist
}

fn pool_insert(pool: &mut Vec<Graph>, cand: Graph, cap: usize, min_dist: usize) {
    let mk = cand.mk;
    for existing in pool.iter_mut() {
        if jssp_distance(existing, &cand) < min_dist {
            if mk < existing.mk {
                *existing = cand;
            }
            return;
        }
    }
    if pool.len() < cap {
        pool.push(cand);
    } else if let Some((idx, worst)) = pool.iter().enumerate().max_by_key(|(_, g)| g.mk) {
        if mk < worst.mk {
            pool[idx] = cand;
        }
    }
    pool.sort_by_key(|g| g.mk);
}

struct PairTable {
    local_id: Vec<usize>,
    base: Vec<usize>,
    expiry: Vec<u32>,
}

impl PairTable {
    fn new(data: &Data) -> Self {
        let n = data.ops.len();
        let nm = data.m;
        let mut local_id = vec![0usize; n];
        let mut counts = vec![0usize; nm];
        for v in 1..n {
            let m = data.ops[v].alt[0].0;
            local_id[v] = counts[m];
            counts[m] += 1;
        }
        let mut base = vec![0usize; nm + 1];
        for m in 0..nm {
            let k = counts[m];
            base[m + 1] = base[m] + ((k.saturating_mul(k.saturating_sub(1))) >> 1);
        }
        let expiry = vec![0u32; base[nm]];
        Self {
            local_id,
            base,
            expiry,
        }
    }

    #[inline(always)]
    fn clear(&mut self) {
        self.expiry.fill(0);
    }

    #[inline(always)]
    fn index(&self, m: usize, u: u32, v: u32) -> usize {
        let lu = unsafe { *self.local_id.get_unchecked(u as usize) };
        let lv = unsafe { *self.local_id.get_unchecked(v as usize) };
        let (lo, hi) = if lu < lv { (lu, lv) } else { (lv, lu) };
        unsafe { *self.base.get_unchecked(m) + ((hi * (hi - 1)) >> 1) + lo }
    }
}

/// Ultra-fast pure-N5 critical-block tabu search!
/// Walks a single critical path (~35 ops, ~300 insts instead of 10k BFS), uses flat pair_tabu,
/// direct `try_swap_adj`, zero score noise, machine-age diversification, and guided kicks!
fn tabu_jssp_n5(
    data: &Data,
    g: &mut Graph,
    best: &mut Best,
    pool: &mut Vec<Graph>,
    pairs: &mut PairTable,
    rng: &mut Random,
    max_iters: u32,
    fuel_floor: u64,
    force_second: bool,
) -> Result<bool> {
    let nm = data.m;
    let base_tenure = ((data.n_ops as f64).sqrt() as u32).clamp(11, 22);
    let tenure_delta = (base_tenure >> 2).max(3);

    pairs.clear();
    let mut mach_last = vec![0u32; nm];
    let mut cpath: Vec<u32> = Vec::with_capacity(256);

    let mut local_best = g.clone();
    let mut local_mk = g.mk;
    let mut improved_global = false;
    let mut stale = 0u32;
    let max_no_improve = (max_iters >> 1).clamp(15_000, 95_000);
    let kick_step = (max_no_improve >> 2).max(5_000);
    let div_start = (max_no_improve / 3).max(4_000);
    let div_unit = (data.avg_op_min * 0.22).max(2.0) as u32;
    let mut kicks_left = 4u32;
    let mut next_kick = kick_step;
    let mut kick_cands: Vec<(usize, usize, bool)> = Vec::with_capacity(64);

    // Save initial machine positions for guided kick reference
    let init_at = g.at.clone();

    for iter in 1..=max_iters {
        if (iter & 255) == 0 && (fuel_left() <= fuel_floor || best.mk <= data.bound) {
            break;
        }

        // Full restart to local_best if stalled past max_no_improve
        if stale >= max_no_improve {
            if kicks_left == 0 {
                break;
            }
            kicks_left -= 1;
            stale = 0;
            next_kick = kick_step;
            g.copy_from_graph(&local_best);
            pairs.clear();
            // Apply a 2-3 swap guided critical-path kick immediately so we don't retrace
            g.critical_path(data, &mut cpath, rng);
            let ref_at: &[u16] = if pool.len() >= 2 {
                &pool[1 + rng.pick(pool.len() - 1)].at
            } else {
                &init_at
            };
            kick_cands.clear();
            for w in cpath.windows(2) {
                let u = w[0];
                let v = w[1];
                let mu = g.mach[u as usize] as usize;
                if mu == g.mach[v as usize] as usize
                    && g.at[v as usize] == g.at[u as usize] + 1
                    && g.d[u as usize].k != v
                {
                    let inv = ref_at[u as usize] > ref_at[v as usize];
                    kick_cands.push((mu, g.at[u as usize] as usize, inv));
                }
            }
            kick_cands.sort_unstable_by(|a, b| b.2.cmp(&a.2));
            let mut applied = 0usize;
            for &(m, p, _) in &kick_cands {
                if applied >= 3 {
                    break;
                }
                if p + 1 < g.line[m].len() && g.try_swap_adj(data, m, p).is_some() {
                    applied += 1;
                }
            }
            continue;
        }

        // Intermediate guided critical kick without resetting to local_best (escapes cycles!)
        if stale >= next_kick && kicks_left > 0 {
            next_kick += kick_step;
            kicks_left -= 1;
            g.critical_path(data, &mut cpath, rng);
            let ref_at: &[u16] = if pool.len() >= 2 {
                &pool[1 + rng.pick(pool.len() - 1)].at
            } else {
                &local_best.at
            };
            kick_cands.clear();
            for w in cpath.windows(2) {
                let u = w[0];
                let v = w[1];
                let mu = g.mach[u as usize] as usize;
                if mu == g.mach[v as usize] as usize
                    && g.at[v as usize] == g.at[u as usize] + 1
                    && g.d[u as usize].k != v
                {
                    let inv = ref_at[u as usize] > ref_at[v as usize];
                    kick_cands.push((mu, g.at[u as usize] as usize, inv));
                }
            }
            kick_cands.sort_unstable_by(|a, b| b.2.cmp(&a.2));
            let mut applied = 0usize;
            for &(m, p, _) in &kick_cands {
                if applied >= 2 {
                    break;
                }
                if p + 1 < g.line[m].len() && g.try_swap_adj(data, m, p).is_some() {
                    mach_last[m] = iter;
                    applied += 1;
                }
            }
            continue;
        }

        // Extract single critical path (~35 ops, ~300 instructions!)
        g.critical_path(data, &mut cpath, rng);
        let plen = cpath.len();
        if plen < 2 {
            break;
        }

        let div_active = stale > div_start;
        let div_scale = if div_active {
            ((stale - div_start) >> 9).min(14)
        } else {
            0
        };
        let asp_bound = best.mk.min(local_mk);

        // Best admissible (and 2nd-best for iter==1 i-TSAB branching) + relaxed fallback
        let mut best_adj = u32::MAX;
        let mut best_tie = 0u32;
        let mut best_mp = (usize::MAX, 0usize);
        let mut sec_adj = u32::MAX;
        let mut sec_mp = (usize::MAX, 0usize);
        let mut fb_adj = u32::MAX;
        let mut fb_mp = (usize::MAX, 0usize);

        let d = &g.d;
        // Walk critical blocks along `cpath` directly in one linear scan!
        let mut s = 0usize;
        while s < plen {
            let mut t = s;
            while t + 1 < plen {
                let u = unsafe { *cpath.get_unchecked(t) } as usize;
                let v = unsafe { *cpath.get_unchecked(t + 1) };
                if unsafe { d.get_unchecked(u).b } == v {
                    t += 1;
                } else {
                    break;
                }
            }
            let blen = t - s + 1;
            if blen >= 2 {
                let first_block = s == 0;
                let last_block = t + 1 == plen;
                let m = unsafe { *g.mach.get_unchecked(*cpath.get_unchecked(s) as usize) } as usize;
                let age = iter.saturating_sub(unsafe { *mach_last.get_unchecked(m) }).min(9);
                let div_bonus = if div_active {
                    ((div_unit * div_scale * (age + (blen.min(5) as u32))) >> 6).min(div_unit * 2)
                } else {
                    0
                };

                // N5 theorem: first swap unless first block; last swap unless last block
                // (Wait: if only 1 block on entire path, allow both!)
                let try_first = !first_block || (first_block && last_block);
                let try_last = (!last_block || (first_block && last_block)) && (blen >= 3 || !try_first);

                let endpoints: [(usize, bool); 2] = [(s, try_first), (t - 1, try_last)];
                for &(idx, ok) in &endpoints {
                    if !ok {
                        continue;
                    }
                    let u = unsafe { *cpath.get_unchecked(idx) };
                    let v = unsafe { *cpath.get_unchecked(idx + 1) };
                    let xu = unsafe { *d.get_unchecked(u as usize) };
                    let xv = unsafe { *d.get_unchecked(v as usize) };
                    if xu.k == v {
                        continue;
                    }
                    let rv = unsafe {
                        d.get_unchecked(xv.j as usize)
                            .c
                            .max(d.get_unchecked(xu.a as usize).c)
                    };
                    let ru = (rv + xv.p).max(unsafe { d.get_unchecked(xu.j as usize).c });
                    let qu = unsafe {
                        d.get_unchecked(xu.k as usize)
                            .q
                            .max(d.get_unchecked(xv.b as usize).q)
                    };
                    let qv = (qu + xu.p).max(unsafe { d.get_unchecked(xv.k as usize).q });
                    let est = (rv + xv.p + qv).max(ru + xu.p + qu);
                    let adj = est.saturating_sub(div_bonus);
                    let pos = unsafe { *g.at.get_unchecked(u as usize) } as usize;

                    let pidx = pairs.index(m, u, v);
                    let is_tabu = unsafe { *pairs.expiry.get_unchecked(pidx) > iter };
                    let adm = !is_tabu || est < asp_bound;
                    let tie = rng.next();

                    if adj < fb_adj {
                        fb_adj = adj;
                        fb_mp = (m, pos);
                    }
                    if adm {
                        if adj < best_adj || (adj == best_adj && tie > best_tie) {
                            sec_adj = best_adj;
                            sec_mp = best_mp;
                            best_adj = adj;
                            best_tie = tie;
                            best_mp = (m, pos);
                        } else if adj < sec_adj {
                            sec_adj = adj;
                            sec_mp = (m, pos);
                        }
                    }
                }
            }
            s = t + 1;
        }

        let chosen = if force_second && iter == 1 && sec_mp.0 != usize::MAX {
            sec_mp
        } else if best_mp.0 != usize::MAX {
            best_mp
        } else {
            fb_mp
        };
        if chosen.0 == usize::MAX {
            pairs.clear();
            stale += 1;
            continue;
        }

        let (m, p) = chosen;
        let u = g.line[m][p];
        let v = g.line[m][p + 1];
        if let Some(mk) = g.try_swap_adj(data, m, p) {
            let ten = (base_tenure + rng.pick_u32(tenure_delta * 2 + 1) + (stale >> 11).min(8))
                .saturating_sub(tenure_delta);
            let pidx = pairs.index(m, u, v);
            unsafe {
                *pairs.expiry.get_unchecked_mut(pidx) = iter + ten.max(5);
                *mach_last.get_unchecked_mut(m) = iter;
            }
            if mk < local_mk {
                local_mk = mk;
                local_best.copy_from_graph(g);
                stale = 0;
                next_kick = kick_step;
                if mk < best.mk {
                    best.offer(data, g)?;
                    improved_global = true;
                    if mk <= data.bound {
                        return Ok(true);
                    }
                }
            } else {
                stale += 1;
            }
        } else {
            // Very rare fallback on cyclic non-N5 edge
            let pidx = pairs.index(m, u, v);
            pairs.expiry[pidx] = iter + base_tenure;
            stale += 1;
        }
    }

    g.copy_from_graph(&local_best);
    let min_dist = (data.n_ops >> 5).max(8);
    pool_insert(pool, local_best, 10, min_dist);
    Ok(improved_global)
}

#[derive(Clone, Copy)]
struct CandMove {
    mv: Move,
    est: u32,
    tie: u32,
}

/// Surgical N5 + N7 critical-block burst (uses fast sequential `critical_blocks_fast` + exact N7)!
/// Escapes basins where pure adjacent N5 swaps cannot break long blocks.
fn tabu_jssp_n7(
    data: &Data,
    g: &mut Graph,
    best: &mut Best,
    pool: &mut Vec<Graph>,
    rng: &mut Random,
    max_iters: u32,
    fuel_floor: u64,
) -> Result<bool> {
    let mut arc_tabu = vec![0u32; 65536];
    let mut blocks: Vec<(usize, usize, usize)> = Vec::with_capacity(128);
    let base_tenure = ((data.n_ops as f64).sqrt() as u32).clamp(11, 22);

    let mut local_best = g.clone();
    let mut local_mk = g.mk;
    let mut improved_global = false;
    let mut stale = 0u32;

    let empty = CandMove {
        mv: Move::default(),
        est: u32::MAX,
        tie: 0,
    };

    for iter in 1..=max_iters {
        if (iter & 255) == 0 && (fuel_left() <= fuel_floor || best.mk <= data.bound) {
            break;
        }
        g.critical_blocks_fast(&mut blocks);
        if blocks.is_empty() {
            break;
        }

        let mut top = [empty; 4];
        let mut top_len = 0usize;
        let mut fb_mv = Move::default();
        let mut fb_est = u32::MAX;
        let asp_bound = best.mk.min(local_mk);

        let arc_banned = |tabu: &[u32], u: u32, v: u32| -> bool {
            if u == 0 || v == 0 {
                return false;
            }
            let idx = ((u as usize).wrapping_mul(2654435761) ^ (v as usize).wrapping_mul(2443)) & 65535;
            unsafe { *tabu.get_unchecked(idx) > iter }
        };

        let mut offer = |mv: Move, est: u32, tie: u32, admissible: bool| {
            if est < fb_est {
                fb_est = est;
                fb_mv = mv;
            }
            if !admissible {
                return;
            }
            let cand = CandMove { mv, est, tie };
            if top_len < 4 {
                top[top_len] = cand;
                top_len += 1;
                let mut k = top_len - 1;
                while k > 0
                    && (top[k].est < top[k - 1].est
                        || (top[k].est == top[k - 1].est && top[k].tie > top[k - 1].tie))
                {
                    top.swap(k, k - 1);
                    k -= 1;
                }
            } else if cand.est < top[3].est
                || (cand.est == top[3].est && cand.tie > top[3].tie)
            {
                top[3] = cand;
                let mut k = 3;
                while k > 0
                    && (top[k].est < top[k - 1].est
                        || (top[k].est == top[k - 1].est && top[k].tie > top[k - 1].tie))
                {
                    top.swap(k, k - 1);
                    k -= 1;
                }
            }
        };

        let d = &g.d;
        for &(m, bi, bj) in &blocks {
            let seq = &g.line[m];
            let len = seq.len();
            let blen = bj - bi + 1;

            // N5 endpoint swaps
            for &p in &[bi, if blen >= 3 { bj - 1 } else { usize::MAX }] {
                if p == usize::MAX {
                    continue;
                }
                let u = seq[p];
                let v = seq[p + 1];
                let xu = unsafe { *d.get_unchecked(u as usize) };
                let xv = unsafe { *d.get_unchecked(v as usize) };
                if xu.k == v {
                    continue;
                }
                let rv = unsafe {
                    d.get_unchecked(xv.j as usize)
                        .c
                        .max(d.get_unchecked(xu.a as usize).c)
                };
                let ru = (rv + xv.p).max(unsafe { d.get_unchecked(xu.j as usize).c });
                let qu = unsafe {
                    d.get_unchecked(xu.k as usize)
                        .q
                        .max(d.get_unchecked(xv.b as usize).q)
                };
                let qv = (qu + xu.p).max(unsafe { d.get_unchecked(xv.k as usize).q });
                let est = (rv + xv.p + qv).max(ru + xu.p + qu);
                let is_tabu = arc_banned(&arc_tabu, v, u);
                offer(
                    Move {
                        v: u,
                        left: v,
                        right: xv.b,
                        m: m as u16,
                        p: xu.p,
                    },
                    est,
                    rng.next(),
                    !is_tabu || est < asp_bound,
                );
            }

            // N7 intra-block relocations
            if blen >= 3 {
                let first = seq[bi];
                let last = seq[bj];
                let x_first = unsafe { *d.get_unchecked(first as usize) };
                let x_last = unsafe { *d.get_unchecked(last as usize) };
                let left_bi = if bi > 0 { seq[bi - 1] } else { 0 };
                let right_bj = if bj + 1 < len { seq[bj + 1] } else { 0 };

                let mut finish = unsafe { d.get_unchecked(left_bi as usize).c };
                let mut via = 0u32;
                let mut sum_p = x_first.p;
                let mut exit = x_first.p + unsafe { d.get_unchecked(x_first.k as usize).q };
                for t in (bi + 1)..=bj {
                    let y = seq[t];
                    let xy = unsafe { *d.get_unchecked(y as usize) };
                    finish = finish.max(unsafe { d.get_unchecked(xy.j as usize).c }) + xy.p;
                    via = via.max(finish + unsafe { d.get_unchecked(xy.k as usize).q });
                    if t >= bi + 2 {
                        let y_next = if t + 1 < len { seq[t + 1] } else { 0 };
                        let est_a = via.max(
                            finish.max(unsafe { d.get_unchecked(x_first.j as usize).c })
                                + x_first.p
                                + unsafe {
                                    d.get_unchecked(y_next as usize)
                                        .q
                                        .max(d.get_unchecked(x_first.k as usize).q)
                                },
                        );
                        if (!arc_banned(&arc_tabu, y, first) || est_a < asp_bound)
                            && g.fast_acyclic_ok(first, y, y_next)
                        {
                            offer(
                                Move {
                                    v: first,
                                    left: y,
                                    right: y_next,
                                    m: m as u16,
                                    p: x_first.p,
                                },
                                est_a,
                                rng.next(),
                                true,
                            );
                        }
                        let r_y = unsafe {
                            d.get_unchecked(left_bi as usize)
                                .c
                                .max(d.get_unchecked(xy.j as usize).c)
                        } + xy.p;
                        let est_b = (r_y + unsafe { d.get_unchecked(xy.k as usize).q }).max(
                            r_y.max(unsafe { d.get_unchecked(x_first.j as usize).c })
                                + exit.max(sum_p + unsafe { d.get_unchecked(y_next as usize).q }),
                        );
                        if (!arc_banned(&arc_tabu, y, first) || est_b < asp_bound)
                            && g.fast_acyclic_ok(y, left_bi, first)
                        {
                            offer(
                                Move {
                                    v: y,
                                    left: left_bi,
                                    right: first,
                                    m: m as u16,
                                    p: xy.p,
                                },
                                est_b,
                                rng.next(),
                                true,
                            );
                        }
                    }
                    sum_p += xy.p;
                    exit = exit.max(sum_p + unsafe { d.get_unchecked(xy.k as usize).q });
                }

                let mut tail_acc = unsafe { d.get_unchecked(right_bj as usize).q };
                let mut via_b = 0u32;
                let mut sum_pb = x_last.p;
                let mut enter = x_last.p + unsafe { d.get_unchecked(x_last.j as usize).c };
                let mut t = bj;
                while t > bi {
                    t -= 1;
                    let y = seq[t];
                    let xy = unsafe { *d.get_unchecked(y as usize) };
                    tail_acc = tail_acc.max(unsafe { d.get_unchecked(xy.k as usize).q }) + xy.p;
                    via_b = via_b.max(tail_acc + unsafe { d.get_unchecked(xy.j as usize).c });
                    if t + 2 <= bj {
                        let y_prev = if t > 0 { seq[t - 1] } else { 0 };
                        let est_c = via_b.max(
                            tail_acc.max(unsafe { d.get_unchecked(x_last.k as usize).q })
                                + x_last.p
                                + unsafe {
                                    d.get_unchecked(y_prev as usize)
                                        .c
                                        .max(d.get_unchecked(x_last.j as usize).c)
                                },
                        );
                        if (!arc_banned(&arc_tabu, last, y) || est_c < asp_bound)
                            && g.fast_acyclic_ok(last, y_prev, y)
                        {
                            offer(
                                Move {
                                    v: last,
                                    left: y_prev,
                                    right: y,
                                    m: m as u16,
                                    p: x_last.p,
                                },
                                est_c,
                                rng.next(),
                                true,
                            );
                        }
                        let q_y = unsafe {
                            d.get_unchecked(right_bj as usize)
                                .q
                                .max(d.get_unchecked(xy.k as usize).q)
                        } + xy.p;
                        let est_d = (q_y + unsafe { d.get_unchecked(xy.j as usize).c }).max(
                            q_y.max(unsafe { d.get_unchecked(x_last.k as usize).q })
                                + enter.max(sum_pb + unsafe { d.get_unchecked(y_prev as usize).c }),
                        );
                        if (!arc_banned(&arc_tabu, last, y) || est_d < asp_bound)
                            && g.fast_acyclic_ok(y, last, right_bj)
                        {
                            offer(
                                Move {
                                    v: y,
                                    left: last,
                                    right: right_bj,
                                    m: m as u16,
                                    p: xy.p,
                                },
                                est_d,
                                rng.next(),
                                true,
                            );
                        }
                    }
                    sum_pb += xy.p;
                    enter = enter.max(sum_pb + unsafe { d.get_unchecked(xy.j as usize).c });
                }
            }
        }

        let mut applied = None;
        for idx in 0..top_len {
            let mv = top[idx].mv;
            let x_old = g.d[mv.v as usize];
            if let Some(mk) = g.try_apply_move(data, mv) {
                applied = Some(mk);
                let ten = base_tenure + (rng.next() & 7);
                for (u, w) in [(x_old.a, mv.v), (mv.v, x_old.b), (mv.left, mv.right)] {
                    if u != 0 && w != 0 {
                        let k = ((u as usize).wrapping_mul(2654435761)
                            ^ (w as usize).wrapping_mul(2443))
                            & 65535;
                        arc_tabu[k] = iter + ten;
                    }
                }
                break;
            }
        }
        if applied.is_none() && fb_mv.v != 0 {
            let x_old = g.d[fb_mv.v as usize];
            if let Some(mk) = g.try_apply_move(data, fb_mv) {
                applied = Some(mk);
                let ten = base_tenure + (rng.next() & 7);
                for (u, w) in [(x_old.a, fb_mv.v), (fb_mv.v, x_old.b)] {
                    if u != 0 && w != 0 {
                        let k = ((u as usize).wrapping_mul(2654435761)
                            ^ (w as usize).wrapping_mul(2443))
                            & 65535;
                        arc_tabu[k] = iter + ten;
                    }
                }
            }
        }

        match applied {
            Some(mk) => {
                if mk < local_mk {
                    local_mk = mk;
                    local_best.copy_from_graph(g);
                    stale = 0;
                    if mk < best.mk {
                        best.offer(data, g)?;
                        improved_global = true;
                        if mk <= data.bound {
                            return Ok(true);
                        }
                    }
                } else {
                    stale += 1;
                    if stale >= 10_000 {
                        break;
                    }
                }
            }
            None => {
                arc_tabu.fill(0);
                stale += 1;
                if stale >= 500 {
                    break;
                }
            }
        }
    }

    g.copy_from_graph(&local_best);
    let min_dist = (data.n_ops >> 5).max(8);
    pool_insert(pool, local_best, 10, min_dist);
    Ok(improved_global)
}

fn relink_jssp(data: &Data, g: &mut Graph, guide: &Graph, steps: usize, rng: &mut Random) {
    let mut cpath = Vec::with_capacity(256);
    let mut used = vec![false; data.ops.len()];
    for _ in 0..steps {
        g.critical_path(data, &mut cpath, rng);
        let mut best_est = u32::MAX;
        let mut best_mv = Move::default();
        for &v in &cpath {
            let vi = v as usize;
            if used[vi] {
                continue;
            }
            let x = g.d[vi];
            let y = guide.d[vi];
            if y.a == x.a {
                continue;
            }
            let m = g.mach[vi] as usize;
            let seq = &g.line[m];
            let pos = if y.a == 0 {
                0
            } else {
                g.at[y.a as usize] as usize + 1
            };
            let left = if pos == 0 { 0 } else { seq[pos - 1] };
            let right = if pos < seq.len() { seq[pos] } else { 0 };
            if left == v || right == v {
                continue;
            }
            if !g.fast_acyclic_ok(v, left, right) {
                continue;
            }
            let est = g.d[x.j as usize].c.max(g.d[left as usize].c)
                + x.p
                + g.d[x.k as usize].q.max(g.d[right as usize].q);
            if est < best_est {
                best_est = est;
                best_mv = Move {
                    v,
                    left,
                    right,
                    m: m as u16,
                    p: x.p,
                };
            }
        }
        if best_mv.v == 0 {
            break;
        }
        used[best_mv.v as usize] = true;
        if g.try_apply_move(data, best_mv).is_none() {
            break;
        }
    }
}

pub(crate) fn solve(data: &Data, best: &mut Best, rng: &mut Random, _variant: u64) -> Result<()> {
    let start_fuel = fuel_left();
    let budget = JSSP_FUEL_CAP.min(start_fuel.saturating_sub(FUEL_RESERVE));
    let fuel_floor = start_fuel.saturating_sub(budget);

    let min_dist = (data.n_ops >> 5).max(8);
    let mut pairs = PairTable::new(data);
    let mut pool: Vec<Graph> = Vec::with_capacity(12);
    if let Some(ref g0) = best.g {
        pool.push(g0.clone());
    }

    // Phase 1: Diverse multi-rule Giffler-Thompson bidirectional dispatch portfolio (64 fast passes)
    for pass in 0..64 {
        if fuel_left() <= fuel_floor || best.mk <= data.bound {
            return Ok(());
        }
        let rule = pass & 7;
        let back = (pass & 8) != 0;
        let randomized = pass >= 16;
        let g = construct::jssp_dispatch(data, rng, rule, back, randomized);
        best.offer(data, &g)?;
        pool_insert(&mut pool, g, 10, min_dist);
    }

    // Phase 2: Exact Shifting Bottleneck Procedure seeds (Carlier 1-machine B&B)
    let mut sbp_seeds: Vec<Graph> = Vec::with_capacity(2);
    for &cycles in &[4usize, 10usize] {
        if fuel_left() <= fuel_floor || best.mk <= data.bound {
            break;
        }
        if let Some(g_sbp) = sbp::sbp_construct(data, cycles, 1200) {
            best.offer(data, &g_sbp)?;
            let dup = sbp_seeds
                .iter()
                .any(|s| s.mk == g_sbp.mk && jssp_distance(s, &g_sbp) == 0);
            if !dup {
                sbp_seeds.push(g_sbp.clone());
            }
            pool_insert(&mut pool, g_sbp, 10, min_dist);
        }
    }

    if best.mk <= data.bound || fuel_left() <= fuel_floor {
        return Ok(());
    }

    // Phase 3: Fast N5 scout runs on top 3 diverse dispatch seeds (35k iters) + SBP seeds (75k iters)
    pool.sort_by_key(|g| g.mk);
    let mut scouts: Vec<Graph> = Vec::with_capacity(3);
    let mut taken = vec![false; pool.len()];
    if !pool.is_empty() {
        scouts.push(pool[0].clone());
        taken[0] = true;
    }
    while scouts.len() < 3 && scouts.len() < pool.len() {
        let mut best_idx = None;
        let mut best_d = 0usize;
        for i in 0..pool.len() {
            if taken[i] {
                continue;
            }
            let d = scouts
                .iter()
                .map(|s| jssp_distance(s, &pool[i]))
                .min()
                .unwrap_or(0);
            if best_idx.is_none() || d > best_d {
                best_idx = Some(i);
                best_d = d;
            }
        }
        if let Some(idx) = best_idx {
            taken[idx] = true;
            scouts.push(pool[idx].clone());
        } else {
            break;
        }
    }

    for mut g in scouts {
        if fuel_left() <= fuel_floor || best.mk <= data.bound {
            break;
        }
        tabu_jssp_n5(data, &mut g, best, &mut pool, &mut pairs, rng, 40_000, fuel_floor, false)?;
    }
    for mut g in sbp_seeds {
        if fuel_left() <= fuel_floor || best.mk <= data.bound {
            break;
        }
        tabu_jssp_n5(data, &mut g, best, &mut pool, &mut pairs, rng, 85_000, fuel_floor, false)?;
    }

    if best.mk <= data.bound || fuel_left() <= fuel_floor {
        return Ok(());
    }

    // Phase 4: Deep alternating Carlier SBP + ultra-fast N5 (240k iters) + surgical N7 bursts + relinking!
    let mut last_sbp_mk = u32::MAX;
    let mut round = 0usize;
    while fuel_left() > fuel_floor && best.mk > data.bound && round < 16 {
        if best.mk < last_sbp_mk {
            last_sbp_mk = best.mk;
            let mut g_inc = best.g.clone().unwrap();
            if sbp::sbp_reoptimize(data, &mut g_inc, 10, 4, 1200) {
                best.offer(data, &g_inc)?;
                pool_insert(&mut pool, g_inc, 10, min_dist);
                if best.mk <= data.bound {
                    return Ok(());
                }
            }
        }

        let mut g = best.g.clone().unwrap();
        if round == 0 {
            // First deep run straight from best incumbent with fast N5 (280k iters!)
            tabu_jssp_n5(
                data,
                &mut g,
                best,
                &mut pool,
                &mut pairs,
                rng,
                280_000,
                fuel_floor,
                false,
            )?;
        } else if (round % 3) == 1 {
            // Surgical N7 burst (32k iters) to break long critical blocks!
            tabu_jssp_n7(data, &mut g, best, &mut pool, rng, 32_000, fuel_floor)?;
        } else {
            // Diversified deep fast-N5 run: alternate i-TSAB 2nd-best branch & critical-path relinking!
            let force_second = (round & 1) == 0;
            if !force_second && pool.len() >= 2 {
                let guide_idx = 1 + ((round >> 1) % (pool.len() - 1));
                let guide = pool[guide_idx].clone();
                relink_jssp(data, &mut g, &guide, 14 + (round & 3) * 6, rng);
                best.offer(data, &g)?;
            }
            tabu_jssp_n5(
                data,
                &mut g,
                best,
                &mut pool,
                &mut pairs,
                rng,
                220_000,
                fuel_floor,
                force_second,
            )?;
        }
        round += 1;
    }

    if best.mk < last_sbp_mk && best.mk > data.bound && !low_fuel() {
        let mut g_inc = best.g.clone().unwrap();
        if sbp::sbp_reoptimize(data, &mut g_inc, 10, 3, 1000) {
            best.offer(data, &g_inc)?;
        }
    }

    Ok(())
}
