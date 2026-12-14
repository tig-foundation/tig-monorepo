// Unified Flexible Job Shop & Hybrid Flow Shop engine:
// - Stage-aware NEH/IG + consensus regret/auction construction
// - Zero-noise Mastrolilli-Gambardella k-insertion + ALL-critical-blocks N5/N6
// - Incremental 2-way & 3-way work-saving slot trades + parallel segment reinsertion
// - Elite crossover, critical-path relinking, bottleneck kicks, and reactive frequency tabu.
use super::*;
use super::graph::{mg_window, Graph, Move, Snap};

const HFS_FUEL_CAP: u64 = 52_000_000_000; // ~0.92x Ember Pinatubo (56.6G), ~0.39x Krakatoa (134.8G)
const FJSP_MED_FUEL_CAP: u64 = 255_000_000_000; // ~0.83x Ember Pinatubo & Krakatoa (306G)
const FJSP_HIGH_FUEL_CAP: u64 = 56_000_000_000; // ~0.44x Ember Pinatubo (127G), ~0.31x Krakatoa (180G)

struct PoolMember {
    g: Graph,
    deep: bool,
}

#[inline]
fn fjsp_distance(a: &Graph, b: &Graph) -> usize {
    let mut dist = 0usize;
    let n = a.d.len();
    for v in 1..n {
        if a.mach[v] != b.mach[v] || a.d[v].a != b.d[v].a {
            dist += 1;
        }
    }
    dist
}

fn pool_insert(pool: &mut Vec<PoolMember>, g: Graph, cap: usize, min_dist: usize) {
    let mk = g.mk;
    let work = g.total_work;
    for existing in pool.iter_mut() {
        if fjsp_distance(&existing.g, &g) < min_dist {
            if mk < existing.g.mk || (mk == existing.g.mk && work < existing.g.total_work) {
                existing.g = g;
                existing.deep = false;
            }
            return;
        }
    }
    if pool.len() < cap {
        pool.push(PoolMember { g, deep: false });
    } else if let Some((idx, worst)) = pool
        .iter()
        .enumerate()
        .max_by_key(|(_, e)| (e.g.mk, e.g.total_work))
    {
        if mk < worst.g.mk || (mk == worst.g.mk && work < worst.g.total_work) {
            pool[idx] = PoolMember { g, deep: false };
        }
    }
    pool.sort_by_key(|e| (e.g.mk, e.g.total_work));
}

fn build_consensus(data: &Data, pool: &[PoolMember]) -> Vec<Vec<f32>> {
    let nm = data.m;
    let n = data.ops.len();
    let mut route = vec![vec![0.0f32; nm]; n];
    if pool.is_empty() {
        return route;
    }
    let best_mk = pool[0].g.mk as f32;
    let scale = (best_mk * 0.03).max(1.0);
    let mut wsum = 0.0f32;
    for (rank, entry) in pool.iter().enumerate() {
        let gap = (entry.g.mk as f32 - best_mk).max(0.0);
        let w = (1.0 / (1.0 + rank as f32)) * (-gap / scale).exp();
        wsum += w;
        for v in 1..n {
            route[v][entry.g.mach[v] as usize] += w;
        }
    }
    if wsum > 0.0 {
        let inv = 1.0 / wsum;
        for r in &mut route[1..] {
            for x in r.iter_mut() {
                *x *= inv;
            }
        }
    }
    route
}

/// Crossover two elite schedules by combining machine assignments and preserving parent machine orders.
fn cross_elite(data: &Data, a: &Graph, b: &Graph, rng: &mut Random) -> Option<Graph> {
    let n = data.ops.len();
    let nm = data.m;
    let mode = rng.next() & 3;
    let mut target_m = vec![0usize; n];
    for v in 1..n {
        let ma = a.mach[v] as usize;
        let mb = b.mach[v] as usize;
        target_m[v] = if ma == mb {
            ma
        } else {
            match mode {
                0 => if (v & 1) == 0 { ma } else { mb },
                1 => if (data.ops[v].job & 1) == 0 { ma } else { mb },
                2 => if (rng.next() & 3) != 0 { ma } else { mb },
                _ => if a.d[v].r + a.d[v].q == a.mk { mb } else { ma },
            }
        };
    }
    let mut lines: Vec<Vec<u32>> = vec![Vec::new(); nm];
    let mut placed = vec![false; n];
    // Preserve parent relative orders (start from secondary then primary, or interleaved)
    let parents: [&Graph; 2] = if (rng.next() & 1) == 0 { [b, a] } else { [a, b] };
    for parent in &parents {
        for m in 0..nm {
            for &v in &parent.line[m] {
                let vi = v as usize;
                if target_m[vi] == m && !placed[vi] {
                    lines[m].push(v);
                    placed[vi] = true;
                }
            }
        }
    }
    Graph::new(data, lines)
}

/// Critical-path relinking: gradually imports machine assignments & relative placements from `guide`
/// onto critical operations of `g`.
fn relink_fjsp(data: &Data, g: &mut Graph, guide: &Graph, steps: usize, rng: &mut Random) {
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
            let ym = guide.mach[vi] as usize;
            let ya = guide.d[vi].a;
            let yp = guide.d[vi].p;
            let cur_m = g.mach[vi] as usize;
            if cur_m == ym && x.a == ya {
                continue;
            }
            let seq = &g.line[ym];
            let pos = if ya == 0 {
                0
            } else if g.mach[ya as usize] as usize == ym {
                g.at[ya as usize] as usize + 1
            } else if cur_m != ym {
                seq.partition_point(|&u| g.d[u as usize].c <= x.r)
            } else {
                continue;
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
                + yp
                + g.d[x.k as usize].q.max(g.d[right as usize].q);
            if est < best_est {
                best_est = est;
                best_mv = Move {
                    v,
                    left,
                    right,
                    m: ym as u16,
                    p: yp,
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

/// Bottleneck-weighted critical-path kick (combines rerouting off overloaded machines + critical swaps).
fn kick_fjsp(data: &Data, g: &mut Graph, strength: usize, rng: &mut Random) {
    let mut cpath = Vec::with_capacity(256);
    g.critical_path(data, &mut cpath, rng);
    if cpath.len() < 2 {
        return;
    }

    // Find current heaviest machine
    let mut bn_m = data.bottleneck_m;
    let mut max_l = 0u32;
    for (m, &l) in g.load.iter().enumerate() {
        if l > max_l {
            max_l = l;
            bn_m = m;
        }
    }

    let mut applied = 0usize;
    let mut attempts = 0usize;
    let max_attempts = strength * 6;
    while applied < strength && attempts < max_attempts {
        attempts += 1;
        let roll = rng.next() & 7;
        if roll < 4 {
            // Reroute a critical flexible op to a lower-load / alternative eligible machine
            let v = cpath[rng.pick(cpath.len())];
            let vi = v as usize;
            let alt = &data.ops[vi].alt;
            if alt.len() < 2 {
                continue;
            }
            let cur_m = g.mach[vi] as usize;
            let &(new_m, new_p) = &alt[rng.pick(alt.len())];
            if new_m == cur_m {
                continue;
            }
            let x = g.d[vi];
            let seq = &g.line[new_m];
            let rj = g.d[x.j as usize].c;
            let pos = seq.partition_point(|&u| g.d[u as usize].c <= rj);
            let left = if pos == 0 { 0 } else { seq[pos - 1] };
            let right = if pos < seq.len() { seq[pos] } else { 0 };
            let mv = Move {
                v,
                left,
                right,
                m: new_m as u16,
                p: new_p,
            };
            if g.try_apply_move(data, mv).is_some() {
                applied += 1;
            }
        } else {
            // Adjacent swap on a critical machine (biased toward bottleneck machine)
            let v = cpath[rng.pick(cpath.len())];
            let mut m = g.mach[v as usize] as usize;
            let mut at = g.at[v as usize] as usize;
            if roll == 7 && g.line[bn_m].len() >= 2 {
                m = bn_m;
                at = rng.pick(g.line[bn_m].len() - 1);
            }
            let len = g.line[m].len();
            if len < 2 {
                continue;
            }
            let p = if at + 1 < len { at } else { at - 1 };
            if g.try_swap_adj(data, m, p).is_some() {
                applied += 1;
            }
        }
    }
}

/// 3-way overlapping work-saving slot cycle (strictly reduces total processing time while keeping mk <= cap).
/// Strictly overlapping execution intervals guarantee cycle-free permutation of slots!
fn triple_trade(data: &Data, g: &mut Graph, ops_slice: &[u32], cap: u32, rng: &mut Random) -> bool {
    if ops_slice.is_empty() {
        return false;
    }
    let d = &g.d;
    let mut best_gain = 0u32;
    let mut choice = (0u32, 0u32, 0u32);
    let len = ops_slice.len();
    let start = rng.pick(len);
    let scan_lim = len.min(96);

    for i in 0..scan_lim {
        let idx = if start + i < len {
            start + i
        } else {
            start + i - len
        };
        let v = ops_slice[idx];
        let vi = v as usize;
        let xv = d[vi];
        let mv = g.mach[vi] as usize;
        let op_v = &data.ops[vi];
        if op_v.alt.len() < 2 {
            continue;
        }
        let rv_j = d[xv.j as usize].c;
        let qv_k = d[xv.k as usize].q;

        for &(m, p) in &op_v.alt {
            if m == mv || p > xv.p + 22 {
                continue;
            }
            let seq = &g.line[m];
            let left = seq.partition_point(|&u| d[u as usize].c <= xv.r);
            for &w in &seq[left..] {
                let wi = w as usize;
                let xw = d[wi];
                if xw.r >= xv.c {
                    break;
                }
                if rv_j.max(d[xw.a as usize].c) + p + qv_k.max(d[xw.b as usize].q) > cap {
                    continue;
                }
                let low = xv.r.max(xw.r);
                let high = xv.c.min(xw.c);
                let rw_j = d[xw.j as usize].c;
                let qw_k = d[xw.k as usize].q;
                for &(k, t) in &data.ops[wi].alt {
                    if k == mv || k == m || p + t > xv.p + xw.p + 12 {
                        continue;
                    }
                    let row = &g.line[k];
                    let a = row.partition_point(|&u| d[u as usize].c <= low);
                    for &u in &row[a..] {
                        let ui = u as usize;
                        let xu = d[ui];
                        if xu.r >= high {
                            break;
                        }
                        let s = data.dur_by_mach[mv][ui];
                        if s == 0 {
                            continue;
                        }
                        let old_sum = xv.p + xw.p + xu.p;
                        let new_sum = p + t + s;
                        if old_sum <= new_sum + best_gain {
                            continue;
                        }
                        let fit_w = rw_j.max(d[xu.a as usize].c) + t + qw_k.max(d[xu.b as usize].q) <= cap;
                        let fit_u = d[xu.j as usize].c.max(d[xv.a as usize].c)
                            + s
                            + d[xu.k as usize].q.max(d[xv.b as usize].q)
                            <= cap;
                        if fit_w && fit_u {
                            best_gain = old_sum - new_sum;
                            choice = (v, w, u);
                        }
                    }
                }
            }
        }
    }

    if best_gain == 0 {
        return false;
    }
    let (v, w, u) = choice;
    let mut lines = g.line.clone();
    lines[g.mach[w as usize] as usize][g.at[w as usize] as usize] = v;
    lines[g.mach[u as usize] as usize][g.at[u as usize] as usize] = w;
    lines[g.mach[v as usize] as usize][g.at[v as usize] as usize] = u;
    if let Some(h) = Graph::new(data, lines) {
        if h.mk <= cap {
            *g = h;
            return true;
        }
    }
    false
}

/// Parallel-machine critical segment reinsertion (especially effective on Hybrid Flow Shop!).
/// Pulls a short contiguous segment of 2..=4 ops from a critical machine and reinserts it on
/// a compatible parallel machine (or different gap on same machine).
fn block_reinsert(data: &Data, g: &mut Graph, rng: &mut Random) -> bool {
    let mut cpath = Vec::with_capacity(256);
    g.critical_path(data, &mut cpath, rng);
    if cpath.is_empty() {
        return false;
    }
    for _ in 0..8 {
        let v0 = cpath[rng.pick(cpath.len())];
        let m0 = g.mach[v0 as usize] as usize;
        let at0 = g.at[v0 as usize] as usize;
        let k = 2 + (rng.next() & 1) as usize + usize::from((rng.next() & 3) == 0);
        if at0 + k > g.line[m0].len() {
            continue;
        }
        let mut lines = g.line.clone();
        let seg: Vec<u32> = lines[m0].drain(at0..at0 + k).collect();
        let mut best_cost = u32::MAX;
        let mut best_m = 0usize;
        let mut best_at = 0usize;
        for &(m, _) in &data.ops[seg[0] as usize].alt {
            if seg.iter().any(|&u| data.dur_by_mach[m][u as usize] == 0) {
                continue;
            }
            let seq = &lines[m];
            for at in 0..=seq.len() {
                if m == m0 && at == at0 {
                    continue;
                }
                let mut time = if at == 0 {
                    0
                } else {
                    g.d[seq[at - 1] as usize].c
                };
                let mut cost = 0u32;
                for &u in &seg {
                    let zu = g.d[u as usize];
                    time = time.max(g.d[zu.j as usize].c) + data.dur_by_mach[m][u as usize];
                    let c = time + g.d[zu.k as usize].q;
                    if c > cost {
                        cost = c;
                    }
                }
                let tail = if at < seq.len() {
                    g.d[seq[at] as usize].q
                } else {
                    0
                };
                let tot = cost.max(time + tail) + (rng.next() & 15);
                if tot < best_cost {
                    best_cost = tot;
                    best_m = m;
                    best_at = at;
                }
            }
        }
        if best_cost == u32::MAX {
            continue;
        }
        lines[best_m].splice(best_at..best_at, seg);
        if let Some(h) = Graph::new(data, lines) {
            if h.mk <= g.mk + 180 {
                *g = h;
                return true;
            }
        }
    }
    false
}

#[derive(Clone, Copy)]
struct TabuConfig {
    max_iters: u32,
    patience: u32,
    max_kicks: u32,
    full_blocks: bool,
    use_n6: bool,
    all_crit_ops: bool,
    dp_tie_break: bool,
    short_re_cooldown: bool,
    use_machine_aspire: bool,
    sweep_cap: usize,
    route_weight: i32,
    use_triple: bool,
    use_block_reinsert: bool,
    economy_swaps: bool,
    abandon_above: u32,
}

#[derive(Clone, Copy)]
enum Action {
    None,
    AdjSwap(u16, u16),            // (m, pos) -> fast O(1) adjacent critical swap!
    Single(Move),
    SlotSwap(u32, u32, u32, u32), // (v, w, pv_new, pw_new)
}

#[inline(always)]
fn make_key(
    est: u32,
    dp: i64,
    rw: i64,
    dp_tie_break: bool,
    tier: i64,
    tie: i64,
    jitter: u32,
) -> i64 {
    if rw > 0 {
        let primary = (est as i64) * 16 + dp * rw;
        let dp_rank = (dp + 512).clamp(0, 1023);
        (primary << 28) + (dp_rank << 18) + ((tie & 0x7FFF) << 3) + (jitter as i64)
    } else if dp_tie_break {
        let dp_rank = (dp + 512).clamp(0, 1023);
        ((est as i64) << 28) + (dp_rank << 18) + ((tie & 0x7FFF) << 3) + (jitter as i64)
    } else {
        // On fjsp_medium: primary = est, secondary = tier (0 = work/load-relieving, 1 = neutral),
        // tertiary = tie (machine gap or reverse tail).
        ((est as i64) << 24) + ((tier & 3) << 20) + ((tie & 0xFFFF) << 4) + (jitter as i64)
    }
}

#[derive(Clone, Copy)]
struct RankedAction {
    act: Action,
    key: i64,
    est: u32,
}

struct Top4 {
    items: [RankedAction; 4],
    len: usize,
    fb_act: Action,
    fb_key: i64,
}

impl Top4 {
    #[inline(always)]
    fn new() -> Self {
        let empty = RankedAction {
            act: Action::None,
            key: i64::MAX,
            est: u32::MAX,
        };
        Self {
            items: [empty; 4],
            len: 0,
            fb_act: Action::None,
            fb_key: i64::MAX,
        }
    }

    #[inline(always)]
    fn offer(&mut self, act: Action, est: u32, key: i64, admissible: bool) {
        if key < self.fb_key {
            self.fb_key = key;
            self.fb_act = act;
        }
        if !admissible {
            return;
        }
        let cand = RankedAction { act, key, est };
        if self.len < 4 {
            self.items[self.len] = cand;
            self.len += 1;
            let mut k = self.len - 1;
            while k > 0 && self.items[k].key < self.items[k - 1].key {
                self.items.swap(k, k - 1);
                k -= 1;
            }
        } else if key < self.items[3].key {
            self.items[3] = cand;
            let mut k = 3;
            while k > 0 && self.items[k].key < self.items[k - 1].key {
                self.items.swap(k, k - 1);
                k -= 1;
            }
        }
    }
}

/// Core Mastrolilli-Gambardella + ALL-Critical-Blocks N5/N6 + Incremental 2-Way Slot Swap Tabu Search.
/// Zero score noise, exact global + per-machine aspiration, frequency-weighted reactive tenure!
fn tabu_fjsp(
    data: &Data,
    g: &mut Graph,
    best: &mut Best,
    rng: &mut Random,
    cfg: &TabuConfig,
    fuel_floor: u64,
) -> Result<bool> {
    let n = data.ops.len();
    let nm = data.m;
    let base_tenure = (8 + (data.n_jobs >> 2)) as u32;

    let mut snap = Snap::new(data.n_ops, nm);
    let mut blocks: Vec<(usize, usize, usize)> = Vec::with_capacity(128);
    let mut crit_ops: Vec<u32> = Vec::with_capacity(256);
    let all_ops: Vec<u32> = if cfg.use_triple || cfg.economy_swaps {
        (1..n as u32).collect()
    } else {
        Vec::new()
    };

    // Tabu memory:
    // 1. Arc hash table for intra-machine swaps/relocations (65536 slots, power-of-2 mask)
    // 2. Per-op reroute cooldown (`re_exp[v]`) AND return-to-old-machine tabu (`old_m[v], ret_exp[v]`)
    // 3. Per-op move frequency for reactive tenure escalation
    let mut arc_tabu = vec![0u32; 65536];
    let mut re_exp = vec![0u32; n];
    let mut ret_mach = vec![u16::MAX; n];
    let mut ret_exp = vec![0u32; n];
    let mut freq = vec![0u32; n];
    let mut aspire = vec![u32::MAX; nm];

    let mut local_best = g.clone();
    let mut local_mk = g.mk;
    let mut local_work = g.total_work;
    let mut improved_global = false;
    let mut stale = 0u32;
    let mut kicks_left = cfg.max_kicks;
    let mut failed_kicks = 0u32;

    let mut triple_cd = 0u32;
    let mut econ_cd = 0u32;
    let mut seg_cd = 0u32;

    for iter in 1..=cfg.max_iters {
        if (iter & 127) == 0 {
            if fuel_left() <= fuel_floor || best.mk <= data.bound {
                break;
            }
            // Early abandon hopeless elite trajectories far behind global best
            if cfg.abandon_above < u32::MAX && local_mk > cfg.abandon_above {
                let over = local_mk - cfg.abandon_above;
                let need = if over > (cfg.abandon_above >> 6) {
                    2_000
                } else {
                    4_500
                };
                if stale >= need {
                    break;
                }
            }
        }

        // Periodic HFS parallel-machine segment reinsertion perturbation on stagnation
        if cfg.use_block_reinsert && stale > 400 {
            seg_cd += 1;
            if seg_cd >= 2800 {
                seg_cd = 0;
                if block_reinsert(data, g, rng) {
                    if g.mk < local_mk || (g.mk == local_mk && g.total_work < local_work) {
                        local_mk = g.mk;
                        local_work = g.total_work;
                        local_best.copy_from_graph(g);
                        stale = 0;
                        if g.mk < best.mk || (g.mk == best.mk && g.total_work < best.work) {
                            if best.offer(data, g)? {
                                improved_global = true;
                            }
                            if best.mk <= data.bound {
                                return Ok(true);
                            }
                        }
                    }
                    continue;
                }
            }
        }

        let cur_mk = g.mk;

        // Periodic 3-way overlapping work-saving slot trade (huge on fjsp_high, helpful on fjsp_medium plateaus)
        if cfg.use_triple {
            triple_cd += 1;
            let period = if data.high { 16 } else { 96 };
            if triple_cd >= period {
                triple_cd = 0;
                let slice: &[u32] = if data.high && (iter & 31) == 0 {
                    &all_ops
                } else {
                    if crit_ops.is_empty() {
                        &all_ops
                    } else {
                        &crit_ops
                    }
                };
                if triple_trade(data, g, slice, cur_mk, rng) {
                    if g.mk < local_mk || (g.mk == local_mk && g.total_work < local_work) {
                        local_mk = g.mk;
                        local_work = g.total_work;
                        local_best.copy_from_graph(g);
                        stale = 0;
                        if g.mk < best.mk || (g.mk == best.mk && g.total_work < best.work) {
                            if best.offer(data, g)? {
                                improved_global = true;
                            }
                            if best.mk <= data.bound {
                                return Ok(true);
                            }
                        }
                    }
                    continue;
                }
            }
        }

        // Periodic all-ops work-economy 2-way swap on fjsp_high
        if cfg.economy_swaps {
            econ_cd += 1;
            let period = if iter < 1000 { 4 } else { 32 };
            if econ_cd >= period {
                econ_cd = 0;
                if economy_slot_swap(data, g, &all_ops, cur_mk, rng) {
                    if g.mk < local_mk || (g.mk == local_mk && g.total_work < local_work) {
                        local_mk = g.mk;
                        local_work = g.total_work;
                        local_best.copy_from_graph(g);
                        stale = 0;
                        if g.mk < best.mk || (g.mk == best.mk && g.total_work < best.work) {
                            if best.offer(data, g)? {
                                improved_global = true;
                            }
                            if best.mk <= data.bound {
                                return Ok(true);
                            }
                        }
                    }
                    continue;
                }
            }
        }

        // Refresh L1 Snap cache (1-pass fused!) + critical blocks & critical ops!
        snap.fill(g);
        if cfg.all_crit_ops {
            g.critical_blocks_and_ops(data, &mut blocks, &mut crit_ops, true);
        } else {
            g.critical_blocks_fast(&mut blocks);
            g.critical_path(data, &mut crit_ops, rng);
        }
        if blocks.is_empty() && crit_ops.is_empty() {
            break;
        }

        let mut top = Top4::new();

        let d = &g.d;
        let global_asp = best.mk.min(local_mk);
        let use_ma = cfg.use_machine_aspire;
        let rw = cfg.route_weight as i64;
        let dpt = cfg.dp_tie_break;

        // --- NEIGHBORHOOD 1: Critical-block intra-machine swaps (+ exact N6/N7 block-endpoint relocations) ---
        for &(m, bi, bj) in &blocks {
            let seq = &g.line[m];
            let len = seq.len();
            let blen = bj - bi + 1;
            let adm_m = if use_ma {
                global_asp.max(unsafe { *aspire.get_unchecked(m) })
            } else {
                global_asp
            };

            // Emit swap positions: up to 3 from each end when full_blocks, else N5 endpoints only
            let mut emit_swap = |p: usize| {
                let u = unsafe { *seq.get_unchecked(p) };
                let v = unsafe { *seq.get_unchecked(p + 1) };
                let xu = unsafe { *d.get_unchecked(u as usize) };
                let xv = unsafe { *d.get_unchecked(v as usize) };
                if xu.k == v {
                    return;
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

                let aidx = ((v as usize).wrapping_mul(2654435761)
                    ^ (u as usize).wrapping_mul(2443))
                    & 65535;
                let is_tabu = unsafe { *arc_tabu.get_unchecked(aidx) > iter };
                let adm = !is_tabu || est < adm_m;
                let tie = 0xFFFFi64 - (xu.q.max(xv.q).min(0xFFFF) as i64);
                let key = make_key(est, 0, rw, dpt, 1, tie, rng.next() & 7);
                top.offer(Action::AdjSwap(m as u16, p as u16), est, key, adm);
            };

            if cfg.full_blocks {
                if blen <= 7 {
                    for p in bi..bj {
                        emit_swap(p);
                    }
                } else {
                    for p in bi..(bi + 3) {
                        emit_swap(p);
                    }
                    for p in (bj - 3)..bj {
                        emit_swap(p);
                    }
                }
            } else {
                emit_swap(bi);
                if blen >= 3 {
                    emit_swap(bj - 1);
                }
            }

            // Exact Taillard/BV recurrence for N6/N7 block-endpoint relocations on blocks of length >= 3
            if cfg.use_n6 && blen >= 3 {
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
                        let aidx_a = ((y as usize).wrapping_mul(2654435761)
                            ^ (first as usize).wrapping_mul(2443))
                            & 65535;
                        let is_tabu_a = unsafe { *arc_tabu.get_unchecked(aidx_a) > iter };
                        if (!is_tabu_a || est_a < global_asp) && g.fast_acyclic_ok(first, y, y_next) {
                            let tie = 0xFFFFi64 - (xy.q.min(0xFFFF) as i64);
                            let key = make_key(est_a, 0, rw, dpt, 1, tie, rng.next() & 7);
                            top.offer(
                                Action::Single(Move {
                                    v: first,
                                    left: y,
                                    right: y_next,
                                    m: m as u16,
                                    p: x_first.p,
                                }),
                                est_a,
                                key,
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
                        let aidx_b = ((y as usize).wrapping_mul(2654435761)
                            ^ (first as usize).wrapping_mul(2443))
                            & 65535;
                        let is_tabu_b = unsafe { *arc_tabu.get_unchecked(aidx_b) > iter };
                        if (!is_tabu_b || est_b < global_asp) && g.fast_acyclic_ok(y, left_bi, first) {
                            let tie = 0xFFFFi64 - (xy.q.min(0xFFFF) as i64);
                            let key = make_key(est_b, 0, rw, dpt, 1, tie, rng.next() & 7);
                            top.offer(
                                Action::Single(Move {
                                    v: y,
                                    left: left_bi,
                                    right: first,
                                    m: m as u16,
                                    p: xy.p,
                                }),
                                est_b,
                                key,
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
                        let aidx_c = ((last as usize).wrapping_mul(2654435761)
                            ^ (y as usize).wrapping_mul(2443))
                            & 65535;
                        let is_tabu_c = unsafe { *arc_tabu.get_unchecked(aidx_c) > iter };
                        if (!is_tabu_c || est_c < global_asp) && g.fast_acyclic_ok(last, y_prev, y) {
                            let tie = 0xFFFFi64 - (xy.q.min(0xFFFF) as i64);
                            let key = make_key(est_c, 0, rw, dpt, 1, tie, rng.next() & 7);
                            top.offer(
                                Action::Single(Move {
                                    v: last,
                                    left: y_prev,
                                    right: y,
                                    m: m as u16,
                                    p: x_last.p,
                                }),
                                est_c,
                                key,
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
                        let aidx_d = ((last as usize).wrapping_mul(2654435761)
                            ^ (y as usize).wrapping_mul(2443))
                            & 65535;
                        let is_tabu_d = unsafe { *arc_tabu.get_unchecked(aidx_d) > iter };
                        if (!is_tabu_d || est_d < global_asp) && g.fast_acyclic_ok(y, last, right_bj) {
                            let tie = 0xFFFFi64 - (xy.q.min(0xFFFF) as i64);
                            let key = make_key(est_d, 0, rw, dpt, 1, tie, rng.next() & 7);
                            top.offer(
                                Action::Single(Move {
                                    v: y,
                                    left: last,
                                    right: right_bj,
                                    m: m as u16,
                                    p: xy.p,
                                }),
                                est_d,
                                key,
                                true,
                            );
                        }
                    }
                    sum_pb += xy.p;
                    enter = enter.max(sum_pb + unsafe { d.get_unchecked(xy.j as usize).c });
                }
            }
        }

        // --- NEIGHBORHOOD 2: Exact Mastrolilli-Gambardella k-Insertion ---
        let n_crit = crit_ops.len();
        let sweep = n_crit.min(cfg.sweep_cap);
        let crit_offset = if cfg.all_crit_ops && n_crit > sweep {
            rng.pick(n_crit)
        } else {
            0
        };
        let mut seen_flex = 0usize;
        for ci in 0..n_crit {
            let idx = if crit_offset + ci < n_crit {
                crit_offset + ci
            } else {
                crit_offset + ci - n_crit
            };
            let v = unsafe { *crit_ops.get_unchecked(idx) };
            let vi = v as usize;
            let alt = &unsafe { data.ops.get_unchecked(vi) }.alt;
            if alt.len() < 2 {
                continue;
            }
            seen_flex += 1;
            if seen_flex > cfg.sweep_cap {
                break;
            }
            let xv = unsafe { *d.get_unchecked(vi) };
            let cur_m = unsafe { *g.mach.get_unchecked(vi) } as usize;
            let gap_cur = unsafe { *snap.min_gap.get_unchecked(cur_m) };
            let rj = unsafe { d.get_unchecked(xv.j as usize).c };
            let qj = unsafe { d.get_unchecked(xv.k as usize).q };
            let op_tabu = unsafe { *re_exp.get_unchecked(vi) > iter };
            let ret_m = unsafe { *ret_mach.get_unchecked(vi) } as usize;
            let ret_banned = unsafe { *ret_exp.get_unchecked(vi) > iter };

            let cur_cap_est = if top.len == 4 {
                (top.items[3].est).saturating_add(if rw > 0 { 256 } else { 1 })
            } else {
                u32::MAX
            };

            for &(k, pk) in alt {
                if k == cur_m {
                    continue;
                }
                let is_tabu = op_tabu || (ret_banned && k == ret_m);
                let adm_k = if use_ma {
                    global_asp.max(unsafe { *aspire.get_unchecked(k) })
                } else {
                    global_asp
                };
                let gap_k = unsafe { *snap.min_gap.get_unchecked(k) };
                let min_est = (rj + pk + qj).max(gap_k + pk);
                if min_est > cur_cap_est {
                    continue;
                }
                if is_tabu && min_est >= adm_k {
                    continue;
                }

                let (pe, qc, len) = snap.slice(k);
                let (first, end) = mg_window(pe, qc, len, rj, qj);
                let dp = (pk as i64) - (xv.p as i64);
                let tier = if dp < 0 || gap_k + 15 < gap_cur {
                    0
                } else {
                    1
                };
                let tie = (gap_k as i64).min(0xFFFF);
                let seq_k = &g.line[k];

                if first > end {
                    let est = rj + pk + qj;
                    let adm = !is_tabu || est < adm_k;
                    let pos = (end + first) >> 1;
                    let left = if pos == 0 { 0 } else { seq_k[pos - 1] };
                    let right = if pos < len { seq_k[pos] } else { 0 };
                    let key = make_key(est, dp, rw, dpt, tier, tie, rng.next() & 7);
                    top.offer(
                        Action::Single(Move {
                            v,
                            left,
                            right,
                            m: k as u16,
                            p: pk,
                        }),
                        est,
                        key,
                        adm,
                    );
                } else {
                    let mut best_l = u32::MAX;
                    let mut best_pos = first;
                    for pos in first..=end {
                        let hv = unsafe { *pe.get_unchecked(pos) }.max(rj);
                        let tv = unsafe { *qc.get_unchecked(pos) }.max(qj);
                        let l = hv + pk + tv;
                        if l < best_l {
                            best_l = l;
                            best_pos = pos;
                        }
                    }
                    let adm = !is_tabu || best_l < adm_k;
                    if !adm && best_l >= cur_cap_est {
                        continue;
                    }
                    let left = if best_pos == 0 { 0 } else { seq_k[best_pos - 1] };
                    let right = if best_pos < len { seq_k[best_pos] } else { 0 };
                    let key = make_key(best_l, dp, rw, dpt, tier, tie, rng.next() & 7);
                    top.offer(
                        Action::Single(Move {
                            v,
                            left,
                            right,
                            m: k as u16,
                            p: pk,
                        }),
                        best_l,
                        key,
                        adm,
                    );
                }
            }
        }

        // --- NEIGHBORHOOD 3: Exact Incremental 2-Way Cross-Machine Slot Swaps ---
        let best_single_est = if top.len > 0 { top.items[0].est } else { u32::MAX };
        if best_single_est >= cur_mk {
            let swap_lim = if cfg.all_crit_ops { 32 } else { cfg.sweep_cap };
            let mut seen_sw = 0usize;
            for ci in 0..n_crit {
                let idx = if crit_offset + ci < n_crit {
                    crit_offset + ci
                } else {
                    crit_offset + ci - n_crit
                };
                let v = unsafe { *crit_ops.get_unchecked(idx) };
                let vi = v as usize;
                let alt = &unsafe { data.ops.get_unchecked(vi) }.alt;
                if alt.len() < 2 {
                    continue;
                }
                seen_sw += 1;
                if seen_sw > swap_lim {
                    break;
                }
                let xv = unsafe { *d.get_unchecked(vi) };
                let mv = unsafe { *g.mach.get_unchecked(vi) } as usize;
                let atv = unsafe { *g.at.get_unchecked(vi) } as usize;
                let rpv = unsafe { d.get_unchecked(xv.j as usize).c };
                let qsv = unsafe { d.get_unchecked(xv.k as usize).q };
                let v_tabu = unsafe { *re_exp.get_unchecked(vi) > iter };
                let (pe_mv, qc_mv, _) = snap.slice(mv);
                let hu_base = unsafe { *pe_mv.get_unchecked(atv) };
                let tu_base = unsafe { *qc_mv.get_unchecked(atv + 1) };
                let dur_mv = &data.dur_by_mach[mv];

                for &(k, pvk) in alt {
                    if k == mv || rpv + pvk + qsv > cur_mk {
                        continue;
                    }
                    let seq_k = &g.line[k];
                    let len_k = seq_k.len();
                    if len_k == 0 {
                        continue;
                    }
                    let (pe_k, qc_k, _) = snap.slice(k);
                    let (first, end) = mg_window(pe_k, qc_k, len_k, rpv, qsv);
                    let (lo, hi) = if first <= end {
                        (first, end.min(len_k - 1))
                    } else {
                        (end, first.min(len_k - 1))
                    };
                    if lo > hi {
                        continue;
                    }
                    for pos in lo..=hi {
                        let w = unsafe { *seq_k.get_unchecked(pos) };
                        let wi = w as usize;
                        let pw_mv = unsafe { *dur_mv.get_unchecked(wi) };
                        if pw_mv == 0 {
                            continue;
                        }
                        let xw = unsafe { *d.get_unchecked(wi) };
                        let lv = unsafe { *pe_k.get_unchecked(pos) }.max(rpv)
                            + pvk
                            + unsafe { *qc_k.get_unchecked(pos + 1) }.max(qsv);
                        if lv > cur_mk {
                            continue;
                        }
                        let rpw = unsafe { d.get_unchecked(xw.j as usize).c };
                        let qsw = unsafe { d.get_unchecked(xw.k as usize).q };
                        let lw = hu_base.max(rpw) + pw_mv + tu_base.max(qsw);
                        let est = lv.max(lw);
                        let dp = (pvk as i64 + pw_mv as i64) - (xv.p as i64 + xw.p as i64);
                        if est > cur_mk || (est == cur_mk && dp >= 0) {
                            continue;
                        }
                        let w_tabu = unsafe { *re_exp.get_unchecked(wi) > iter };
                        let adm_ss = if use_ma {
                            global_asp.max(unsafe { *aspire.get_unchecked(k) })
                        } else {
                            global_asp
                        };
                        let adm = !(v_tabu || w_tabu) || est < adm_ss;
                        let key = make_key(est, dp, rw, dpt, 0, (dp + 512).clamp(0, 1023), 0) - 1;
                        top.offer(Action::SlotSwap(v, w, pvk, pw_mv), est, key, adm);
                    }
                }
            }
        }

        // --- APPLY TOP-1 ACYCLIC ACTION (falling through top-4 then fallback) ---
        let mut applied_mk: Option<u32> = None;
        let t_eff = ((base_tenure * 3) >> 2)
            + rng.pick_u32((base_tenure >> 1) + 1)
            + (stale >> 7).min(base_tenure * 2);

        let try_exec = |g: &mut Graph,
                        act: Action,
                        arc_tabu: &mut [u32],
                        re_exp: &mut [u32],
                        ret_mach: &mut [u16],
                        ret_exp: &mut [u32],
                        freq: &mut [u32]|
         -> Option<u32> {
            match act {
                Action::None => None,
                Action::AdjSwap(m_u16, p_u16) => {
                    let m = m_u16 as usize;
                    let p = p_u16 as usize;
                    if p + 1 >= g.line[m].len() {
                        return None;
                    }
                    let u = g.line[m][p];
                    let v = g.line[m][p + 1];
                    let prev = g.d[u as usize].a;
                    let next = g.d[v as usize].b;
                    let new_mk = g.try_swap_adj(data, m, p)?;
                    let fu = freq[u as usize];
                    let fv = freq[v as usize];
                    freq[u as usize] = fu.saturating_add(1);
                    freq[v as usize] = fv.saturating_add(1);
                    let ten = t_eff + (fu.max(fv) >> 4).min(base_tenure);
                    // Ban the 3 broken directed arcs (prev->u, u->v, v->next)
                    for (a, b) in [(prev, u), (u, v), (v, next)] {
                        if a != 0 && b != 0 {
                            let k = ((a as usize).wrapping_mul(2654435761)
                                ^ (b as usize).wrapping_mul(2443))
                                & 65535;
                            arc_tabu[k] = iter + ten;
                        }
                    }
                    Some(new_mk)
                }
                Action::Single(mv) => {
                    let vi = mv.v as usize;
                    let x_old = g.d[vi];
                    let old_m = g.mach[vi];
                    let new_mk = g.try_apply_move(data, mv)?;
                    let fv = freq[vi];
                    freq[vi] = fv.saturating_add(1);
                    let ten = t_eff + (fv >> 4).min(base_tenure);
                    if old_m != mv.m {
                        let re_t = if cfg.short_re_cooldown {
                            (ten >> 1).max(3)
                        } else {
                            ten
                        };
                        re_exp[vi] = iter + re_t;
                        ret_mach[vi] = old_m;
                        ret_exp[vi] = iter + ten + (ten >> 1);
                    } else {
                        for (u, w) in [(x_old.a, mv.v), (mv.v, x_old.b), (mv.left, mv.right)] {
                            if u != 0 && w != 0 {
                                let k = ((u as usize).wrapping_mul(2654435761)
                                    ^ (w as usize).wrapping_mul(2443))
                                    & 65535;
                                arc_tabu[k] = iter + ten;
                            }
                        }
                    }
                    Some(new_mk)
                }
                Action::SlotSwap(v, w, pv_new, pw_new) => {
                    let vi = v as usize;
                    let wi = w as usize;
                    let mv_old = g.mach[vi];
                    let mw_old = g.mach[wi];
                    let new_mk = g.try_swap_slots(data, v, w, pv_new, pw_new)?;
                    let fv = freq[vi];
                    let fw = freq[wi];
                    freq[vi] = fv.saturating_add(1);
                    freq[wi] = fw.saturating_add(1);
                    let ten_v = t_eff + (fv >> 4).min(base_tenure);
                    let ten_w = t_eff + (fw >> 4).min(base_tenure);
                    let re_tv = if cfg.short_re_cooldown {
                        (ten_v >> 1).max(3)
                    } else {
                        ten_v
                    };
                    let re_tw = if cfg.short_re_cooldown {
                        (ten_w >> 1).max(3)
                    } else {
                        ten_w
                    };
                    re_exp[vi] = iter + re_tv;
                    ret_mach[vi] = mv_old;
                    ret_exp[vi] = iter + ten_v;
                    re_exp[wi] = iter + re_tw;
                    ret_mach[wi] = mw_old;
                    ret_exp[wi] = iter + ten_w;
                    Some(new_mk)
                }
            }
        };

        for idx in 0..top.len {
            let act = top.items[idx].act;
            let est_i = top.items[idx].est;
            let act_m = match act {
                Action::AdjSwap(m, _) => m as usize,
                Action::Single(mv) => mv.m as usize,
                Action::SlotSwap(_, w, _, _) => g.mach[w as usize] as usize,
                Action::None => usize::MAX,
            };
            if let Some(mk) = try_exec(
                g,
                act,
                &mut arc_tabu,
                &mut re_exp,
                &mut ret_mach,
                &mut ret_exp,
                &mut freq,
            ) {
                if use_ma && act_m != usize::MAX && est_i < aspire[act_m] {
                    aspire[act_m] = est_i;
                }
                applied_mk = Some(mk);
                break;
            }
        }
        if applied_mk.is_none() {
            applied_mk = try_exec(
                g,
                top.fb_act,
                &mut arc_tabu,
                &mut re_exp,
                &mut ret_mach,
                &mut ret_exp,
                &mut freq,
            );
        }

        match applied_mk {
            Some(mk) => {
                if mk < local_mk || (mk == local_mk && g.total_work < local_work) {
                    let strictly_better_mk = mk < local_mk;
                    local_mk = mk;
                    local_work = g.total_work;
                    local_best.copy_from_graph(g);
                    if strictly_better_mk {
                        stale = 0;
                        failed_kicks = 0;
                        if use_ma {
                            for a in &mut aspire {
                                if *a != u32::MAX {
                                    *a = (*a + local_mk + u32::from(*a > local_mk)) >> 1;
                                }
                            }
                        }
                    }
                    if mk < best.mk || (mk == best.mk && g.total_work < best.work) {
                        if best.offer(data, g)? {
                            improved_global = true;
                        }
                        if mk <= data.bound {
                            return Ok(true);
                        }
                    }
                } else {
                    stale += 1;
                }
            }
            None => {
                arc_tabu.fill(0);
                re_exp.fill(0);
                ret_exp.fill(0);
                stale += 1;
            }
        }

        if stale >= cfg.patience {
            if kicks_left == 0 || failed_kicks >= 1 {
                break;
            }
            g.copy_from_graph(&local_best);
            let strength = 3 + (cfg.max_kicks - kicks_left) as usize;
            kick_fjsp(data, g, strength, rng);
            arc_tabu.fill(0);
            re_exp.fill(0);
            ret_exp.fill(0);
            if use_ma {
                aspire.fill(u32::MAX);
            }
            stale = 0;
            kicks_left -= 1;
            failed_kicks += 1;
        }
    }

    g.copy_from_graph(&local_best);
    Ok(improved_global)
}

/// All-ops work-economy 2-way overlapping slot swap (keeps mk <= cap, strictly shrinks total_work).
fn economy_slot_swap(
    data: &Data,
    g: &mut Graph,
    ops_slice: &[u32],
    cap: u32,
    rng: &mut Random,
) -> bool {
    let d = &g.d;
    let mut best_gain = 0i32;
    let mut chosen = (0u32, 0u32, 0u32, 0u32);
    let len = ops_slice.len();
    let start = rng.pick(len);
    let scan_lim = len.min(180);

    for i in 0..scan_lim {
        let idx = if start + i < len {
            start + i
        } else {
            start + i - len
        };
        let v = ops_slice[idx];
        let vi = v as usize;
        let xv = d[vi];
        let op = &data.ops[vi];
        if op.min == xv.p {
            continue;
        }
        let mv = g.mach[vi] as usize;
        let rv = d[xv.j as usize].c;
        let qv = d[xv.k as usize].q;
        let dur_mv = &data.dur_by_mach[mv];

        for &(m, p) in &op.alt {
            if m == mv || rv + p + qv > cap {
                continue;
            }
            let seq = &g.line[m];
            let left = seq.partition_point(|&u| d[u as usize].c <= xv.r);
            for &w in &seq[left..] {
                let wi = w as usize;
                let xw = d[wi];
                if xw.r >= xv.c {
                    break;
                }
                let t = dur_mv[wi];
                if t == 0 {
                    continue;
                }
                let gain = (xv.p + xw.p) as i32 - (p + t) as i32;
                if gain <= best_gain {
                    continue;
                }
                let cv = rv.max(d[xw.a as usize].c) + p + qv.max(d[xw.b as usize].q);
                let cw = d[xw.j as usize].c.max(d[xv.a as usize].c)
                    + t
                    + d[xw.k as usize].q.max(d[xv.b as usize].q);
                if cv.max(cw) <= cap {
                    best_gain = gain;
                    chosen = (v, w, p, t);
                }
            }
        }
    }

    if chosen.0 == 0 {
        return false;
    }
    g.try_swap_slots(data, chosen.0, chosen.1, chosen.2, chosen.3)
        .is_some()
}

// ============================================================================
// HYBRID FLOW SHOP STAGE-AWARE PERMUTATION DECODER + ITERATED GREEDY
// ============================================================================

/// Event-driven reentrant-aware HFS priority decoder: jobs follow `seq` priority,
/// choosing earliest-completion + Lagrangian machine-price weighted machines without stage stalls!
fn decode_hfs_perm_impl<const BUILD: bool>(
    data: &Data,
    seq: &[usize],
    back: bool,
    price_weight: f64,
    lines: &mut [Vec<u32>],
) -> u32 {
    let nj = data.n_jobs;
    let nm = data.m;
    let mut free = vec![0u32; nm];
    let mut job_ready = vec![0u32; nj];
    let mut todo: Vec<usize> = seq
        .iter()
        .map(|&j| if back { data.ends[j] } else { data.starts[j] })
        .collect();
    let mut remaining = data.n_ops;
    let mut time = 0u32;

    while remaining > 0 {
        let mut scheduled_any = false;
        // Iterate jobs in priority order `seq` (indices 0..nj in `todo`/`job_ready`)
        for k in 0..nj {
            let v = todo[k];
            if v == 0 || job_ready[k] > time {
                continue;
            }
            let op = unsafe { data.ops.get_unchecked(v) };
            // Pick best eligible machine (earliest finish + price bias); schedule only if idle now!
            let mut best_m = 0usize;
            let mut best_p = 0u32;
            let mut best_cost = f64::INFINITY;
            for &(m, p) in &op.alt {
                let s = time.max(free[m]);
                let end = s + p;
                let cost = (end as f64)
                    + price_weight * (data.price[m].min(4.0) - 1.0) * (p as f64);
                if cost < best_cost {
                    best_cost = cost;
                    best_m = m;
                    best_p = p;
                }
            }
            if free[best_m] <= time {
                if BUILD {
                    lines[best_m].push(v as u32);
                }
                let fin = time + best_p;
                free[best_m] = fin;
                job_ready[k] = fin;
                todo[k] = if back { op.j } else { op.k } as usize;
                remaining -= 1;
                scheduled_any = true;
            }
        }
        if remaining == 0 {
            break;
        }
        if !scheduled_any {
            let mut next = u32::MAX;
            for &t in &free {
                if t > time && t < next {
                    next = t;
                }
            }
            for k in 0..nj {
                if todo[k] != 0 && job_ready[k] > time && job_ready[k] < next {
                    next = job_ready[k];
                }
            }
            if next == u32::MAX {
                break;
            }
            time = next;
        }
    }
    if BUILD && back {
        for l in lines {
            l.reverse();
        }
    }
    free.into_iter().max().unwrap_or(0)
}

fn decode_hfs_perm(data: &Data, seq: &[usize], back: bool, price_weight: f64) -> Graph {
    let mut lines: Vec<Vec<u32>> = vec![Vec::new(); data.m];
    decode_hfs_perm_impl::<true>(data, seq, back, price_weight, &mut lines);
    Graph::new(data, lines).unwrap()
}

fn eval_hfs_perm(data: &Data, seq: &[usize], back: bool, price_weight: f64) -> u32 {
    decode_hfs_perm_impl::<false>(data, seq, back, price_weight, &mut [])
}

/// Stage-aware HFS multi-start construction + fast Iterated Greedy on job order.
fn hfs_stage_seeds(data: &Data, best: &mut Best, pool: &mut Vec<PoolMember>, rng: &mut Random) -> Result<()> {
    let n = data.n_jobs;
    let n_stages = data.ends[0] - data.starts[0] + 1;
    let min_dist = (data.n_ops >> 4).max(8);

    // Compute per-job stage average processing times for Palmer / Johnson / Sum orderings
    let mut avg_pt: Vec<Vec<u32>> = Vec::with_capacity(n);
    for (a, b) in data.jobs() {
        let row: Vec<u32> = data.ops[a..=b].iter().map(|op| op.work as u32).collect();
        avg_pt.push(row);
    }

    let mut orders: Vec<Vec<usize>> = Vec::with_capacity(4);
    // 0: Sum work descending
    let mut o0: Vec<usize> = (0..n).collect();
    o0.sort_by_key(|&j| std::cmp::Reverse(avg_pt[j].iter().sum::<u32>()));
    orders.push(o0);
    // 1: Palmer slope
    let mut o1: Vec<usize> = (0..n).collect();
    o1.sort_by_key(|&j| {
        let mut slope: i64 = 0;
        for (k, &p) in avg_pt[j].iter().enumerate() {
            slope += ((2 * (k as i64) + 1) - (n_stages as i64)) * (p as i64);
        }
        std::cmp::Reverse(slope)
    });
    orders.push(o1);
    // 2: Johnson 2-half
    let half = (n_stages >> 1).max(1);
    let mut lg = Vec::new();
    let mut rg = Vec::new();
    for j in 0..n {
        let a: u32 = avg_pt[j][..half].iter().sum();
        let b: u32 = avg_pt[j][half..].iter().sum();
        if a <= b {
            lg.push((a, j));
        } else {
            rg.push((b, j));
        }
    }
    lg.sort_unstable();
    rg.sort_unstable_by(|a, b| b.0.cmp(&a.0));
    let mut o2 = Vec::with_capacity(n);
    for (_, j) in lg {
        o2.push(j);
    }
    for (_, j) in rg {
        o2.push(j);
    }
    orders.push(o2);

    for back in [false, true] {
        for &pw in &[0.0f64, 0.25, 0.55] {
            let mut best_seq = orders[0].clone();
            let mut best_mk = u32::MAX;
            for ord in &orders {
                let mk = eval_hfs_perm(data, ord, back, pw);
                if mk < best_mk {
                    best_mk = mk;
                    best_seq = ord.clone();
                }
            }
            // Fast 45-step Iterated Greedy perturbation on the best job permutation
            let mut cur_seq = best_seq.clone();
            let mut cur_mk = best_mk;
            for _ in 0..45 {
                let mut cand = cur_seq.clone();
                let i = rng.pick(n);
                let j = rng.pick(n);
                if i == j {
                    continue;
                }
                if (rng.next() & 1) == 0 {
                    let x = cand.remove(i);
                    cand.insert(j, x);
                } else {
                    cand.swap(i, j);
                }
                let mk = eval_hfs_perm(data, &cand, back, pw);
                if mk <= cur_mk {
                    cur_mk = mk;
                    cur_seq = cand;
                    if mk < best_mk {
                        best_mk = mk;
                        best_seq = cur_seq.clone();
                    }
                }
            }
            let g = decode_hfs_perm(data, &best_seq, back, pw);
            best.offer(data, &g)?;
            pool_insert(pool, g, 14, min_dist);
        }
    }
    Ok(())
}

// ============================================================================
// TRACK 1: HYBRID FLOW SHOP (`hybrid_flow_shop`)
// ============================================================================

pub(crate) fn solve_hfs(
    data: &Data,
    best: &mut Best,
    rng: &mut Random,
    _variant: u64,
) -> Result<()> {
    let start_fuel = fuel_left();
    let budget = HFS_FUEL_CAP.min(start_fuel.saturating_sub(FUEL_RESERVE));
    let fuel_floor = start_fuel.saturating_sub(budget);
    let min_dist = (data.n_ops >> 4).max(8);

    let mut pool: Vec<PoolMember> = Vec::with_capacity(16);
    if let Some(ref g0) = best.g {
        pool.push(PoolMember {
            g: g0.clone(),
            deep: false,
        });
    }

    // Phase 1: Stage-aware HFS permutation/IG seeds
    hfs_stage_seeds(data, best, &mut pool, rng)?;
    if best.mk <= data.bound || fuel_left() <= fuel_floor {
        return Ok(());
    }

    // Phase 2: Bidirectional regret + auction + consensus construction portfolio (100 fast passes)
    let mut consensus: Vec<Vec<f32>> = Vec::new();
    let c_floor = fuel_floor + ((budget * 88) >> 7); // ~12% max budget for construction
    for pass in 0..110usize {
        if fuel_left() <= c_floor || best.mk <= data.bound {
            break;
        }
        if (pass & 31) == 0 && pool.len() >= 3 {
            consensus = build_consensus(data, &pool);
        }
        let use_cons = !consensus.is_empty() && (pass & 1) == 0;
        let cons_ref = if use_cons {
            Some(&consensus[..])
        } else {
            None
        };
        let g = match pass & 3 {
            0 | 1 => construct::fjsp_regret_construct(
                data,
                rng,
                (pass & 1) != 0,
                2 + ((pass >> 2) & 3),
                cons_ref,
                true,
            ),
            2 => construct::fjsp_auction(data, rng, pass, true, cons_ref),
            _ => construct::fjsp_serial_dispatch(data, rng, pass, true, cons_ref),
        };
        best.offer(data, &g)?;
        pool_insert(&mut pool, g, 14, min_dist);
    }

    if best.mk <= data.bound || fuel_left() <= fuel_floor {
        return Ok(());
    }

    // Phase 3: Deep alternating Mastrolilli-Gambardella + N5/N6 + 2-Opt + Segment-Reinsert Tabu!
    let mut round = 0usize;
    let mut stall = 0usize;
    while fuel_left() > fuel_floor && best.mk > data.bound {
        let fuel_before = fuel_left();
        pool.sort_by_key(|e| (e.g.mk, e.g.total_work));
        let mut improved = false;

        // Intensify top 2 diverse un-deepened elites
        let top_e = 2.min(pool.len());
        for i in 0..top_e {
            if fuel_left() <= fuel_floor || best.mk <= data.bound {
                break;
            }
            if pool[i].deep {
                continue;
            }
            let rem = fuel_left().saturating_sub(fuel_floor);
            let slice = (rem >> 1).max(4_000_000_000);
            let floor = fuel_left().saturating_sub(slice).max(fuel_floor);
            let cfg = TabuConfig {
                max_iters: 180_000,
                patience: 32_000,
                max_kicks: 4,
                full_blocks: true,
                use_n6: true,
                all_crit_ops: true,
                dp_tie_break: true,
                short_re_cooldown: true,
                use_machine_aspire: false,
                sweep_cap: 64,
                route_weight: 0,
                use_triple: false,
                use_block_reinsert: true,
                economy_swaps: false,
                abandon_above: if i > 0 { best.mk + (best.mk >> 8) } else { u32::MAX },
            };
            let mut g = pool[i].g.clone();
            if tabu_fjsp(data, &mut g, best, rng, &cfg, floor)? {
                improved = true;
            }
            if g.mk < pool[i].g.mk || (g.mk == pool[i].g.mk && g.total_work < pool[i].g.total_work) {
                pool[i].g = g;
                pool[i].deep = false;
            } else {
                pool[i].deep = true;
            }
        }

        // Elite crossover / relinking + kick + deep tabu
        if fuel_left() > fuel_floor && best.mk > data.bound {
            let rem = fuel_left().saturating_sub(fuel_floor);
            let slice = (rem >> 1).max(3_500_000_000);
            let floor = fuel_left().saturating_sub(slice).max(fuel_floor);
            let mut g = best.g.clone().unwrap();
            if pool.len() >= 2 && (round & 1) == 0 {
                let pi = 1 + (round % (pool.len() - 1));
                if stall >= 2 {
                    if let Some(child) = cross_elite(data, &pool[0].g, &pool[pi].g, rng) {
                        g = child;
                    }
                } else {
                    relink_fjsp(data, &mut g, &pool[pi].g, 18 + (round & 7) * 3, rng);
                }
            }
            kick_fjsp(data, &mut g, 3 + stall.min(5), rng);
            let cfg = TabuConfig {
                max_iters: 160_000,
                patience: 28_000,
                max_kicks: 3,
                full_blocks: true,
                use_n6: true,
                all_crit_ops: true,
                dp_tie_break: true,
                short_re_cooldown: true,
                use_machine_aspire: false,
                sweep_cap: 64,
                route_weight: 0,
                use_triple: false,
                use_block_reinsert: true,
                economy_swaps: false,
                abandon_above: u32::MAX,
            };
            if tabu_fjsp(data, &mut g, best, rng, &cfg, floor)? {
                improved = true;
            }
            pool_insert(&mut pool, g, 14, min_dist);
        }

        if improved {
            stall = 0;
        } else {
            stall += 1;
        }
        round += 1;
        if fuel_left() >= fuel_before {
            break;
        }
    }

    // Final quick Carlier 1-machine polish on top critical machines of incumbent
    if best.mk > data.bound && !low_fuel() {
        let mut g_inc = best.g.clone().unwrap();
        if sbp::sbp_reoptimize(data, &mut g_inc, 8, 2, 500) {
            best.offer(data, &g_inc)?;
        }
    }
    Ok(())
}

// ============================================================================
// TRACK 2: FJSP MEDIUM (`fjsp_medium`)
// ============================================================================

pub(crate) fn solve_medium(
    data: &Data,
    best: &mut Best,
    rng: &mut Random,
    _variant: u64,
) -> Result<()> {
    let start_fuel = fuel_left();
    let budget = FJSP_MED_FUEL_CAP.min(start_fuel.saturating_sub(FUEL_RESERVE));
    let fuel_floor = start_fuel.saturating_sub(budget);
    let min_dist = (data.n_ops >> 4).max(8);

    let mut pool: Vec<PoolMember> = Vec::with_capacity(20);
    if let Some(ref g0) = best.g {
        pool.push(PoolMember {
            g: g0.clone(),
            deep: false,
        });
    }

    // Phase 1: Rich bidirectional consensus-guided construction (~12% cap, 480 fast starts)
    let c_floor = fuel_floor + ((budget * 88) / 100);
    let mut consensus: Vec<Vec<f32>> = Vec::new();
    for pass in 0..480usize {
        if fuel_left() <= c_floor || best.mk <= data.bound {
            break;
        }
        if (pass & 31) == 0 && pool.len() >= 3 {
            consensus = build_consensus(data, &pool);
        }
        let use_cons = !consensus.is_empty() && (pass & 1) == 0;
        let cons_ref = if use_cons {
            Some(&consensus[..])
        } else {
            None
        };
        let g = match pass & 3 {
            0 | 1 => construct::fjsp_regret_construct(
                data,
                rng,
                (pass & 1) != 0,
                if pass < 2 { 1 } else { 2 + ((pass >> 2) & 3) },
                cons_ref,
                true,
            ),
            2 => construct::fjsp_auction(data, rng, pass, true, cons_ref),
            _ => construct::fjsp_serial_dispatch(data, rng, pass, true, cons_ref),
        };
        best.offer(data, &g)?;
        pool_insert(&mut pool, g, 16, min_dist);
    }

    if best.mk <= data.bound || fuel_left() <= fuel_floor {
        return Ok(());
    }

    // Phase 2: Deep Elite Pool Intensification + Crossover + Relinking + Bottleneck Kicks!
    let mut stall = 0usize;
    let mut kk = 2usize;
    let mut round = 0usize;

    while fuel_left() > fuel_floor && best.mk > data.bound {
        let fuel_before = fuel_left();
        pool.sort_by_key(|e| (e.g.mk, e.g.total_work));
        let mut improved = false;

        // 2a. Deep tabu on top 3 un-deepened elites
        let top_e = 3.min(pool.len());
        for i in 0..top_e {
            if fuel_left() <= fuel_floor || best.mk <= data.bound {
                break;
            }
            if pool[i].deep {
                continue;
            }
            let rem = fuel_left().saturating_sub(fuel_floor);
            let slice = (rem >> 1).max(8_000_000_000);
            let floor = fuel_left().saturating_sub(slice).max(fuel_floor);
            let cfg = TabuConfig {
                max_iters: 750_000,
                patience: 180_000,
                max_kicks: 6,
                full_blocks: true,
                use_n6: false,
                all_crit_ops: false,
                dp_tie_break: false,
                short_re_cooldown: false,
                use_machine_aspire: true,
                sweep_cap: 64,
                route_weight: 0,
                use_triple: true,
                use_block_reinsert: false,
                economy_swaps: false,
                abandon_above: if i > 0 { best.mk + (best.mk >> 8) } else { u32::MAX },
            };
            let mut g = pool[i].g.clone();
            if tabu_fjsp(data, &mut g, best, rng, &cfg, floor)? {
                improved = true;
            }
            if g.mk < pool[i].g.mk || (g.mk == pool[i].g.mk && g.total_work < pool[i].g.total_work) {
                pool[i].g = g;
                pool[i].deep = false;
            } else {
                pool[i].deep = true;
            }
        }

        // 2b. Elite crossover / path-relinking + bottleneck kick + deep tabu
        if fuel_left() > fuel_floor && best.mk > data.bound {
            let rem = fuel_left().saturating_sub(fuel_floor);
            let slice = (rem >> 1).max(8_000_000_000);
            let floor = fuel_left().saturating_sub(slice).max(fuel_floor);
            let mut g = best.g.clone().unwrap();
            if pool.len() >= 2 {
                let pi = 1 + ((round + stall) % (pool.len() - 1));
                if stall >= 2 && (round & 1) == 0 {
                    if let Some(child) = cross_elite(data, &pool[0].g, &pool[pi].g, rng) {
                        g = child;
                    }
                } else if (round & 1) == 1 {
                    relink_fjsp(data, &mut g, &pool[pi].g, 20 + (round & 7) * 4, rng);
                }
            }
            kick_fjsp(data, &mut g, kk, rng);
            let cfg = TabuConfig {
                max_iters: 650_000,
                patience: 150_000,
                max_kicks: 5,
                full_blocks: true,
                use_n6: false,
                all_crit_ops: false,
                dp_tie_break: false,
                short_re_cooldown: false,
                use_machine_aspire: true,
                sweep_cap: 64,
                route_weight: 0,
                use_triple: true,
                use_block_reinsert: false,
                economy_swaps: false,
                abandon_above: u32::MAX,
            };
            if tabu_fjsp(data, &mut g, best, rng, &cfg, floor)? {
                improved = true;
            }
            pool_insert(&mut pool, g, 16, min_dist);
        }

        // 2c. Consensus-guided fresh seed + fast polish into elite pool (first 60% of budget)
        let rem_now = fuel_left().saturating_sub(fuel_floor);
        if rem_now > (budget >> 2) && best.mk > data.bound {
            consensus = build_consensus(data, &pool);
            let mut g = if (round & 1) == 0 {
                construct::fjsp_regret_construct(data, rng, (round & 2) != 0, 3, Some(&consensus), true)
            } else {
                construct::fjsp_auction(data, rng, round, true, Some(&consensus))
            };
            let cfg = TabuConfig {
                max_iters: 8_000,
                patience: 4_000,
                max_kicks: 0,
                full_blocks: false,
                use_n6: false,
                all_crit_ops: false,
                dp_tie_break: false,
                short_re_cooldown: false,
                use_machine_aspire: true,
                sweep_cap: 56,
                route_weight: 0,
                use_triple: false,
                use_block_reinsert: false,
                economy_swaps: false,
                abandon_above: u32::MAX,
            };
            let floor = fuel_left().saturating_sub(3_000_000_000).max(fuel_floor);
            if tabu_fjsp(data, &mut g, best, rng, &cfg, floor)? {
                improved = true;
            }
            pool_insert(&mut pool, g, 16, min_dist);
        }

        if improved {
            stall = 0;
            kk = 2;
        } else {
            stall += 1;
            if stall >= 2 && (stall & 1) == 0 {
                kk = (kk + 1).min(8);
            }
        }
        round += 1;
        if fuel_left() >= fuel_before {
            break;
        }
    }

    // Final fast Carlier 1-machine bottleneck polish on incumbent
    if best.mk > data.bound && !low_fuel() {
        let mut g_inc = best.g.clone().unwrap();
        if sbp::sbp_reoptimize(data, &mut g_inc, 8, 2, 500) {
            best.offer(data, &g_inc)?;
        }
    }

    Ok(())
}

// ============================================================================
// TRACK 3: FJSP HIGH (`fjsp_high`)
// ============================================================================

pub(crate) fn solve_high(
    data: &Data,
    best: &mut Best,
    rng: &mut Random,
    _variant: u64,
) -> Result<()> {
    let start_fuel = fuel_left();
    let budget = FJSP_HIGH_FUEL_CAP.min(start_fuel.saturating_sub(FUEL_RESERVE));
    let fuel_floor = start_fuel.saturating_sub(budget);
    let min_dist = (data.n_ops >> 4).max(8);

    let mut pool: Vec<PoolMember> = Vec::with_capacity(14);
    if let Some(ref g0) = best.g {
        pool.push(PoolMember {
            g: g0.clone(),
            deep: false,
        });
    }

    // Phase 1: 80 bidirectional Lagrangian-priced auction + regret + serial starts
    let mut consensus: Vec<Vec<f32>> = Vec::new();
    for pass in 0..80usize {
        if fuel_left() <= fuel_floor || best.mk <= data.bound {
            return Ok(());
        }
        if pass == 40 && pool.len() >= 3 {
            consensus = build_consensus(data, &pool);
        }
        let cons_ref = if !consensus.is_empty() && (pass & 1) == 0 {
            Some(&consensus[..])
        } else {
            None
        };
        let g = if (pass % 6) < 4 {
            construct::fjsp_auction(data, rng, pass, true, cons_ref)
        } else if (pass & 1) == 0 {
            construct::fjsp_serial_dispatch(data, rng, pass, true, cons_ref)
        } else {
            construct::fjsp_regret_construct(data, rng, (pass & 2) != 0, 3, cons_ref, true)
        };
        best.offer(data, &g)?;
        pool_insert(&mut pool, g, 12, min_dist);
    }

    if best.mk <= data.bound || fuel_left() <= fuel_floor {
        return Ok(());
    }

    // Phase 2: 3 sharp work-minimizing rounds with 2-way & 3-way overlapping slot trades + relinking!
    let route_weights = [10i32, 17, 13];
    for round in 0..3usize {
        if fuel_left() <= fuel_floor || best.mk <= data.bound {
            break;
        }
        let mut g = best.g.clone().unwrap();
        if round == 2 && pool.len() >= 2 {
            let guide = &pool[1 + (round % (pool.len() - 1))].g;
            relink_fjsp(data, &mut g, guide, 22, rng);
            best.offer(data, &g)?;
        }
        let rem = fuel_left().saturating_sub(fuel_floor);
        let div = (3 - round) as u64;
        let slice = rem / div;
        let floor = fuel_left().saturating_sub(slice).max(fuel_floor);

        let cfg = TabuConfig {
            max_iters: 135_000,
            patience: 45_000,
            max_kicks: 2,
            full_blocks: false,
            use_n6: false,
            all_crit_ops: false,
            dp_tie_break: true,
            short_re_cooldown: true,
            use_machine_aspire: false,
            sweep_cap: 72,
            route_weight: route_weights[round],
            use_triple: true,
            use_block_reinsert: false,
            economy_swaps: true,
            abandon_above: u32::MAX,
        };
        tabu_fjsp(data, &mut g, best, rng, &cfg, floor)?;
        pool_insert(&mut pool, g, 12, min_dist);
    }

    Ok(())
}
