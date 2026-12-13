//! Ironcut. Price-balanced orientation and coordinated changes for TIG c003.
//! Assumes the challenge distribution (n <= 5000, weights 1..=10,
//! symmetric interactions 0..=1000 with zero diagonal, zero item profits).
//! Scaled dual losses are exact integers. Only restricted search is bounded
//! rigorously. Core selection and all search budgets are heuristic.
use anyhow::Result;
use serde_json::{Map, Value};
use tig_challenges::knapsack::{Challenge, Solution};

mod groups;
mod prices;
use prices::*;

struct Item {
    id: usize,
    weight: usize,
    cost: [i64; 2],
    back: Vec<(usize, i32, i32)>,
}

// One bit per free item. Items outside the core are fixed for the
// duration of this search. Offset is needed only for exact refinement.
struct Core {
    fixed: Vec<usize>,
    free: Vec<Item>,
    cap: usize,
    price: i32,
    offset: i64,
}

impl Core {
    fn new(ch: &Challenge, p: &Plane, price: i32, k: usize) -> Self {
        let mut scores: Vec<_> =
            p.g.iter()
                .zip(&ch.weights)
                .enumerate()
                .map(|(i, (&g, &w))| key((g - price * w as i32).abs(), i))
                .collect();
        smallest(&mut scores, k);
        let ids = scores.into_iter().take(k).map(id).collect();
        Self::restricted(ch, p, price, ids, None)
    }

    // Outside the requested set, use either the oriented-price prefix
    // or the incumbent. Track the omitted constant in the exact loss.
    #[inline(never)]
    fn restricted(
        ch: &Challenge,
        p: &Plane,
        price: i32,
        mut ids: Vec<usize>,
        keep: Option<&[bool]>,
    ) -> Self {
        let n = ch.num_items;
        let w = &ch.weights;
        let rc = |i: usize| p.g[i] - price * w[i] as i32;
        let k = ids.len();
        ids = ranked(ids, |i| key(rc(i).abs(), i));
        // Greedily bring strong neighbours together in the elimination order.
        let mut affinity = vec![0; k];
        for a in 0..k {
            if a > 0 {
                let row = &ch.interaction_values[ids[a - 1]];
                let mut best = a;
                for j in a..k {
                    affinity[j] = (affinity[j] >> 1) + row[ids[j]];
                    if affinity[j] > affinity[best] {
                        best = j;
                    }
                }
                ids.swap(a, best);
                affinity.swap(a, best);
            }
        }
        let mut pos = vec![n + 1; n];
        let mut free = Vec::with_capacity(k);
        for &i in &ids {
            let d = rc(i) as i64;
            pos[i] = free.len();
            free.push(Item {
                id: i,
                weight: w[i] as usize,
                cost: [d.max(0), (-d).max(0)],
                back: Vec::new(),
            });
        }
        let mut cap = ch.max_weight;
        let mut fixed = vec![];
        let mut offset = 0i64;
        let mut weight = 0;
        for i in 0..n {
            if pos[i] > n {
                let d = rc(i) as i64;
                if keep.map_or(d > 0, |bits| bits[i]) {
                    fixed.push(i);
                    weight += w[i];
                    pos[i] = n;
                    if keep.is_some() {
                        offset += (-d).max(0);
                    }
                } else if keep.is_some() {
                    offset += d.max(0);
                }
            }
        }
        if weight <= cap {
            cap -= weight;
        } else {
            // Rounding the price down can leave too many positive items.
            // Only in that case is a density order needed outside the core.
            fixed = ranked(fixed, |i| p.density_key(w, i));
            fixed.retain(|&i| {
                if w[i] <= cap {
                    cap -= w[i];
                    true
                } else {
                    pos[i] = n + 1;
                    false
                }
            });
        }
        for e in &p.edges {
            let a = pos[e.i as usize];
            let b = pos[e.j as usize];
            let left = e.left as i64;
            let right = e.value as i64 - left;
            if keep.is_none() && a >= k && b >= k {
                continue;
            }
            if a < k && b < k {
                if a < b {
                    free[b].back.push((a, left as i32, right as i32));
                } else {
                    free[a].back.push((b, right as i32, left as i32));
                }
            } else if a < k {
                if b == n {
                    free[a].cost[0] += right;
                } else {
                    free[a].cost[1] += left;
                }
            } else if b < k {
                if a == n {
                    free[b].cost[0] += left;
                } else {
                    free[b].cost[1] += right;
                }
            } else if a != b {
                offset += if a == n { left } else { right };
            }
        }
        Self {
            fixed,
            free,
            cap: cap as usize,
            price,
            offset,
        }
    }

    fn unpack(&self, bits: u128) -> Vec<usize> {
        let mut x = self.fixed.clone();
        for (i, v) in self.free.iter().enumerate() {
            if bits >> i & 1 != 0 {
                x.push(v.id);
            }
        }
        x
    }

    // One representative per weight. All crossing terms to earlier choices
    // are exact. Merging same-weight prefixes is heuristic unless no edge
    // crosses the prefix boundary.
    fn beam(&self) -> (i64, u128) {
        let cap = self.cap;
        let mut dp = vec![(i64::MAX, 0u128); cap + 1];
        dp[0] = (0, 0);
        let mut hi = 0;
        for (i, v) in self.free.iter().enumerate() {
            hi = cap.min(hi + v.weight);
            if v.back.is_empty() {
                // No interactions with the prefix. A single relaxed sentinel
                // is safe here because all finite losses are nonnegative.
                for w in (0..=hi).rev() {
                    let (x, m) = dp[w];
                    let mut best = (x.saturating_add(v.cost[0]), m);
                    if w >= v.weight {
                        let (y, p) = dp[w - v.weight];
                        let value = y.saturating_add(v.cost[1]);
                        if value < best.0 {
                            best = (value, p | (1 << i));
                        }
                    }
                    dp[w] = best;
                }
                continue;
            }
            // At saturation just one side pays. Ignore zero charges
            // throughout the weight sweep and store the bit tests once.
            let mut off = Vec::with_capacity(v.back.len());
            let mut on = Vec::with_capacity(v.back.len());
            for &(j, a, b) in &v.back {
                if a != 0 {
                    off.push((1u128 << j, a));
                }
                if b != 0 {
                    on.push((1u128 << j, b));
                }
            }
            for w in (0..=hi).rev() {
                let mut best = (i64::MAX, 0);
                if dp[w].0 != i64::MAX {
                    let (mut c, m) = dp[w];
                    c += v.cost[0];
                    for &(bit, s) in &off {
                        if m & bit != 0 {
                            c += s as i64;
                        }
                    }
                    best = (c, m);
                }
                if w >= v.weight && dp[w - v.weight].0 != i64::MAX {
                    let (mut c, m) = dp[w - v.weight];
                    c += v.cost[1];
                    if c < best.0 {
                        for &(bit, s) in &on {
                            if m & bit == 0 {
                                c += s as i64;
                            }
                        }
                        if c < best.0 {
                            best = (c, m | (1 << i));
                        }
                    }
                }
                dp[w] = best;
            }
        }
        dp.into_iter()
            .enumerate()
            .filter(|(_, e)| e.0 != i64::MAX)
            .map(|(w, (c, m))| (c + (cap - w) as i64 * self.price as i64, m))
            .min()
            .unwrap()
    }

    fn can_improve(&self, loss: i64) -> bool {
        // Every feasible assignment pays at least the cheaper unary loss.
        // One objective unit requires SCALE ticks.
        let floor: i64 = self.free.iter().map(|v| v.cost[0].min(v.cost[1])).sum();
        loss - floor >= SCALE as i64
    }

    // Exact loss DP on a relaxation retaining the edges between consecutive
    // variables. The two entries are conditioned on the preceding decision.
    // Nonconsecutive cut penalties are nonnegative, hence omitting them is safe.
    fn polish(&self, initial: (i64, u128), budget: usize) -> (i64, u128) {
        // With only unary costs the beam is already exact at every weight.
        if budget == 0
            || !self.can_improve(initial.0)
            || self.free.iter().all(|v| v.back.is_empty())
        {
            return initial;
        }
        let k = self.free.len();
        let r = self.cap + 1;
        let mut lower = vec![[0i64; 2]; r * (k + 1)];
        for w in 0..r {
            lower[k * r + w] = [self.price as i64 * w as i64; 2];
        }
        for i in (0..k).rev() {
            let v = &self.free[i];
            let (a, b) = lower.split_at_mut((i + 1) * r);
            let dst = &mut a[i * r..];
            let src = &b[..r];
            let (mut miss, mut take) = (0, 0);
            for &(j, off, on) in &v.back {
                if j + 1 == i {
                    miss = off as i64;
                    take = on as i64;
                    break;
                }
            }
            let d = v.weight.min(r);
            for (j, out) in dst.iter_mut().enumerate() {
                let skip = src[j][0] + v.cost[0];
                *out = if j < d {
                    [skip, skip + miss]
                } else {
                    let add = src[j - d][1] + v.cost[1];
                    [skip.min(add + take), (skip + miss).min(add)]
                };
            }
        }
        // A decision contributes to exactly one loss. Merge up to six
        // consecutive bits in one table. Each 32-bit lane sums at most
        // 127 nonnegative terms of at most 32000, so no carries cross lanes.
        let mut tables = Vec::new();
        let mut arcs = Vec::with_capacity(k);
        for v in &self.free {
            let mut row = Vec::new();
            let mut sorted = v.back.clone();
            for a in 1..sorted.len() {
                let mut i = a;
                while i > 0 && sorted[i].0 < sorted[i - 1].0 {
                    sorted.swap(i, i - 1);
                    i -= 1;
                }
            }
            let mut rest = &sorted[..];
            while let Some(&(j, _, _)) = rest.first() {
                let mut stop = 1;
                while stop < rest.len() && rest[stop].0 < j + 6 {
                    stop += 1;
                }
                let bits = rest[stop - 1].0 + 1 - j;
                let start = tables.len();
                tables.push(0u64);
                let mut u = 0;
                for index in j..j + bits {
                    let (a, b) = if index == rest[u].0 {
                        let (_, a, b) = rest[u];
                        u += 1;
                        (a as u64, (b as u64) << 32)
                    } else {
                        (0, 0)
                    };
                    for i in start..tables.len() {
                        let x = tables[i];
                        tables.push(x + a);
                        tables[i] = x + b;
                    }
                }
                row.push((j, (1usize << bits) - 1, start));
                rest = &rest[stop..];
            }
            arcs.push(row);
        }
        let mut bb = Search {
            arcs,
            tables,
            core: self,
            lower,
            best: initial,
            remaining: budget,
        };
        bb.visit(0, self.cap, 0, 0, false);
        bb.best
    }
}
struct Search<'a> {
    core: &'a Core,
    lower: Vec<[i64; 2]>,
    best: (i64, u128),
    remaining: usize,
    arcs: Vec<Vec<(usize, usize, usize)>>,
    tables: Vec<u64>,
}
impl Search<'_> {
    fn visit(&mut self, i: usize, cap: usize, cost: i64, mask: u128, take: bool) {
        let prev = take as usize;
        // Objectives are integral, so a strict improvement saves at least SCALE.
        if self.remaining == 0
            || cost + self.lower[i * (self.core.cap + 1) + cap][prev] > self.best.0 - SCALE as i64
        {
            return;
        }
        self.remaining -= 1;
        if i == self.core.free.len() {
            self.best = (cost + self.core.price as i64 * cap as i64, mask);
            return;
        }
        let v = &self.core.free[i];
        let mut pair = 0u64;
        for &(j, low, offset) in &self.arcs[i] {
            pair += self.tables[offset + ((mask >> j) as usize & low)];
        }
        let skip = cost + v.cost[0] + (pair as u32) as i64;
        let add = cost + v.cost[1] + (pair >> 32) as i64;
        let wt = v.weight;
        let first = cap >= wt && self.best.1 >> i & 1 != 0;
        if first {
            self.visit(i + 1, cap - wt, add, mask | (1 << i), true);
        }
        self.visit(i + 1, cap, skip, mask, false);
        if !first && cap >= wt {
            self.visit(i + 1, cap - wt, add, mask | (1 << i), true);
        }
    }
}

#[derive(Clone, Copy)]
struct Hparams {
    cutoff: i32,
    k: usize,
    rounds: usize,
    passes: usize,
    nodes: usize,
    width: usize,
    finish: usize,
    expand: usize,
}
impl Hparams {
    fn from_map(ch: &Challenge, params: &Option<Map<String, Value>>) -> Self {
        let total = ch.weights.iter().sum::<u32>();
        let low = ch.max_weight * 8 < total;
        let tiny = ch.max_weight * 14 < total;
        // Initial core, iterations, balance passes, induced width, first
        // and second budgets for the joint refinement.
        let defaults = match (ch.num_items, tiny, low) {
            (1000, true, _) => (32, 12, 4, 112, 55000, 0),
            (1000, _, true) => (40, 12, 4, 112, 55000, 0),
            (1000, _, _) => (48, 16, 4, 112, 140000, 90000),
            _ => (48, 14, 4, 112, 180000, 160000),
        };
        let param = |name: &str, default: usize, min: usize, max: usize| {
            params
                .as_ref()
                .and_then(|p| p.get(name))
                .and_then(Value::as_u64)
                .map_or(default, |v| v.clamp(min as u64, max as u64) as usize)
        };
        Self {
            cutoff: param("cutoff", 40, 20, 120) as i32,
            k: param("core", defaults.0, 12, 96),
            rounds: param("rounds", defaults.1, 1, 24),
            passes: param("passes", defaults.2, 4, 32),
            nodes: param("nodes", 0, 0, 50000),
            width: param("width", defaults.3, 24, 128),
            finish: param("finish", defaults.4, 0, 200000),
            expand: param("expand", defaults.5, 0, 500000),
        }
    }
}
pub fn solve_challenge(
    ch: &Challenge,
    save_solution: &dyn Fn(&Solution) -> Result<()>,
    hp: &Option<Map<String, Value>>,
) -> Result<()> {
    let h = Hparams::from_map(ch, hp);
    let (_, mut items) = groups::solve(ch, &h);
    items.sort_unstable();
    save_solution(&Solution { items })
}
pub fn help() {
    println!(
        "Ironcut for c003. Use null on all tracks. Optional unsigned integers: \
        cutoff 20..120, core 12..96, rounds 1..24, passes 4..32, nodes 0..50000, \
        width 24..128, finish 0..200000, expand 0..500000. Zero nodes skips \
        the main branch search. Union work budget is 14 * (finish + expand). \
        Zero expand selects narrow windows. Set both limits to zero to skip refinement. \
        Values outside these ranges are clamped."
    );
}
