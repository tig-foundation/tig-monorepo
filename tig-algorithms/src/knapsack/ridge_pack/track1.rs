// Ridge Pack, C003. Original orientation-based quadratic knapsack engine.
// Starting reference for the public interface was Packsat Talos
// (c003_a162, testing), derived from Satchel and Packrun. Target-aware
// effort allocation was also explored by Vemiral (c003_a164, tilk).
// The baseline scoring policy follows TIG knapsack/baselines/tabu_search.rs.
// Original authors retain their respective rights.
//
// Each non-negative reward is split into oriented shares p_ij + p_ji.
// Any team scores at most the sum of its members' allocated shares.
// A cut loses exactly the share on each edge leaving the team.

use anyhow::Result;
use serde_json::{Map, Value};
use tig_challenges::knapsack::{Challenge, Solution};

pub fn solve(
    challenge: &Challenge,
    save: &dyn Fn(&Solution) -> Result<()>,
    _hp: &Option<Map<String, Value>>,
) -> Result<()> {
    save(&oriented::run(challenge, false))
}

pub(super) mod oriented {
    use super::{Challenge, Solution};

    const SCALE: i32 = 64;

    #[derive(Clone, Copy)]
    struct Link {
        i: u16,
        j: u16,
        // The generator emits 0..=1000. At scale 64 this fits in 16 bits.
        q: u16,
        left: u16,
    }

    // Coordinate descent on sum(load_i^2 / weight_i). A transfer only
    // redistributes one edge. Even a partially balanced split is a valid
    // additive upper bound on every integral solution.
    #[inline]
    fn balance(load: &mut [i32], w: &[u32], edges: &mut [Link]) {
        for e in edges {
            let (i, j) = (e.i as usize, e.j as usize);
            let x = load[i];
            let y = load[j];
            let wi = w[i] as i32;
            let wj = w[j] as i32;
            let diff = x * wj - y * wi;
            if (diff >= 0 && e.left == 0) || (diff <= 0 && e.left == e.q) {
                continue;
            }
            let p = i32::from(e.left);
            let transfer = (diff / (wi + wj)).clamp(p - i32::from(e.q), p);
            load[i] = x - transfer;
            load[j] = y + transfer;
            e.left = (p - transfer) as u16;
        }
    }

    fn price_order(load: &[i32], w: &[u32], capacity: u32) -> (Vec<usize>, i32) {
        let mut idx: Vec<_> = (0..w.len()).collect();
        idx.sort_unstable_by(|&i, &j| {
            (load[j] * w[i] as i32)
                .cmp(&(load[i] * w[j] as i32))
                .then(i.cmp(&j))
        });
        let mut used = 0;
        let mut lambda = 0;
        for &i in &idx {
            used += w[i];
            if used > capacity {
                lambda = load[i] / w[i] as i32;
                break;
            }
        }
        (idx, lambda)
    }

    fn prices(c: &Challenge) -> (Vec<i32>, Vec<usize>, i32, Vec<Link>) {
        let n = c.num_items;
        let w = &c.weights;
        let mut heavy = Vec::with_capacity(2400);
        let mut light = Vec::with_capacity(64000);
        let mut load: Vec<_> = c.values.iter().map(|&v| v as i32 * SCALE).collect();
        for i in 0..n {
            for (offset, &v) in c.interaction_values[i][i + 1..].iter().enumerate() {
                if v == 0 {
                    continue;
                }
                let j = i + 1 + offset;
                let mut e = Link {
                    i: i as u16,
                    j: j as u16,
                    q: (v * SCALE) as u16,
                    left: 0,
                };
                if v >= 24 {
                    e.left = e.q / 2;
                    load[i] += i32::from(e.left);
                    load[j] += i32::from(e.q - e.left);
                    heavy.push(e);
                } else {
                    light.push(e);
                }
            }
        }
        for _ in 0..5 {
            balance(&mut load, w, &mut heavy);
        }
        // Assign weak cross-community terms to the less dense endpoint
        // first. Most of them are already at a coordinate optimum there.
        for e in &mut light {
            let i = e.i as usize;
            let j = e.j as usize;
            if load[i] * w[j] as i32 <= load[j] * w[i] as i32 {
                e.left = e.q;
                load[i] += i32::from(e.q);
            } else {
                load[j] += i32::from(e.q);
            }
        }
        for _ in 0..1 {
            balance(&mut load, w, &mut heavy);
            balance(&mut load, w, &mut light);
        }
        let (_, pilot) = price_order(&load, w, c.max_weight);
        // Freeze weak arcs whose assigned shares are entirely outside
        // the capacity fringe. The frozen shares stay in the upper bound.
        light.retain(|e| {
            let i = e.i as usize;
            let j = e.j as usize;
            let active_i = load[i] * 4 >= 3 * pilot * w[i] as i32;
            let active_j = load[j] * 4 >= 3 * pilot * w[j] as i32;
            (active_i && e.left > 0) || (active_j && e.left < e.q)
        });
        for _ in 0..9 {
            balance(&mut load, w, &mut heavy);
            balance(&mut load, w, &mut light);
        }
        let (idx, lambda) = price_order(&load, w, c.max_weight);
        (load, idx, lambda, heavy)
    }

    // T1 only. Select the crossing item by cumulative weight. Capacity
    // decisions need the set preceding it, not the order within that set.
    // 2520 is a multiple of every generated weight (1..=10). Low key bits
    // preserve the original smaller-index-first tie rule exactly.
    fn crossing(load: &[i32], w: &[u32], capacity: u32) -> (Vec<usize>, i32) {
        let n = w.len();
        let values: Vec<_> = load
            .iter()
            .zip(w)
            .enumerate()
            .map(|(i, (&d, &weight))| ((i64::from(d) * i64::from(2520 / weight)) << 10) - i as i64)
            .collect();
        let mut order: Vec<_> = (0..n).collect();
        let (mut begin, mut end) = (0, n);
        let mut room = capacity;
        let mut rounds = 0;
        while end - begin > 16 && rounds < 16 {
            let a = values[order[begin]];
            let b = values[order[(begin + end) / 2]];
            let d = values[order[end - 1]];
            let pivot = a.min(b).max(d.min(a.max(b)));
            let mut middle = begin;
            let mut sum = 0;
            for j in begin..end {
                let k = order[j];
                if values[k] >= pivot {
                    sum += w[k];
                    order.swap(j, middle);
                    middle += 1;
                }
            }
            if sum <= room {
                room -= sum;
                begin = middle;
            } else {
                end = middle;
            }
            rounds += 1;
        }
        order[begin..end].sort_unstable_by_key(|&i| -values[i]);
        let mut lambda = 0;
        for &i in &order[begin..] {
            if room < w[i] {
                lambda = load[i] / w[i] as i32;
                break;
            }
            room -= w[i];
        }
        (order, lambda)
    }

    // Split a row into strong and weak masks without changing the actual
    // rewards. Saturation at 127 cannot change either threshold test.
    #[cfg(target_arch = "x86_64")]
    #[inline]
    fn tiers(block: &[i32; 16]) -> (u32, u32) {
        use std::arch::x86_64::*;
        // SAFETY: x86_64 includes SSE2. All four unaligned 16-byte loads
        // are within the 64-byte input array.
        unsafe {
            let p = block.as_ptr() as *const __m128i;
            let a = _mm_packs_epi32(_mm_loadu_si128(p), _mm_loadu_si128(p.add(1)));
            let b = _mm_packs_epi32(_mm_loadu_si128(p.add(2)), _mm_loadu_si128(p.add(3)));
            let q = _mm_packs_epi16(a, b);
            let strong = _mm_movemask_epi8(_mm_cmpgt_epi8(q, _mm_set1_epi8(23))) as u32;
            let all = _mm_movemask_epi8(_mm_cmpgt_epi8(q, _mm_setzero_si128())) as u32;
            (all ^ strong, strong)
        }
    }

    #[cfg(not(target_arch = "x86_64"))]
    #[inline]
    fn tiers(block: &[i32; 16]) -> (u32, u32) {
        let (mut weak, mut strong) = (0, 0);
        for (j, &q) in block.iter().enumerate() {
            if q >= 24 {
                strong |= 1 << j;
            } else if q > 0 {
                weak |= 1 << j;
            }
        }
        (weak, strong)
    }

    // A vertex's weak degree fits in i16 (23 * 999). The remaining
    // degrees of inactive vertices are never consulted. Subtract each
    // row at most once, so even these degrees stay nonnegative.
    #[inline]
    fn subtract_weak(degree: &mut [i16], row: &[i32]) {
        let n = degree.len().min(row.len());
        #[cfg(target_arch = "x86_64")]
        let start = {
            use std::arch::x86_64::*;
            let mut j = 0;
            // SAFETY: distinct input/output slices, and at least eight
            // elements remain in both. Unaligned accesses are permitted.
            unsafe {
                let threshold = _mm_set1_epi16(24);
                while j + 8 <= n {
                    let p = row.as_ptr().add(j) as *const __m128i;
                    let d = degree.as_mut_ptr().add(j) as *mut __m128i;
                    let q = _mm_packs_epi32(_mm_loadu_si128(p), _mm_loadu_si128(p.add(1)));
                    let weak = _mm_and_si128(q, _mm_cmpgt_epi16(threshold, q));
                    _mm_storeu_si128(d, _mm_sub_epi16(_mm_loadu_si128(d), weak));
                    j += 8;
                }
            }
            j
        };
        #[cfg(not(target_arch = "x86_64"))]
        let start = 0;
        for j in start..n {
            if row[j] < 24 {
                degree[j] -= row[j] as i16;
            }
        }
    }

    // Peel vertices that cannot reach the pilot price even if they
    // receive every remaining weak reward. Assign those edges wholly
    // to the peeled endpoint. A peeled vertex remains eligible for the
    // team and for strong-edge balancing. This is a dual orientation,
    // never a rule excluding an item from the primal search.
    fn solve_five(c: &Challenge) -> Team {
        let mut sums = Vec::new();
        let n = c.num_items;
        let w = &c.weights;
        let mut load: Vec<_> = c.values.iter().map(|&v| v as i32 * SCALE).collect();
        let mut heavy = Vec::with_capacity(2400);
        let blocks = (n + 15) / 16;
        // Only the upper triangle has to be materialized. One u16
        // mask per 16 columns, plus a row offset.
        let mut weak = Vec::with_capacity(n * (blocks + 2) / 2);
        let mut offsets = Vec::with_capacity(n);
        sums.reserve(n);
        let mut totals = vec![0i32; n];
        for (i, row) in c.interaction_values.iter().enumerate() {
            // Each endpoint debits a strong reward once. Some debits
            // arrive before that row's full degree is added here.
            let full = row.iter().sum::<i32>();
            sums.push(full + c.values[i] as i32);
            totals[i] += full;
            offsets.push(weak.len());
            for b in ((i + 1) / 16)..blocks {
                let first = b * 16;
                let (light, strong) = if first + 16 <= n {
                    tiers((&row[first..first + 16]).try_into().unwrap())
                } else {
                    let mut last = [0; 16];
                    last[..n - first].copy_from_slice(&row[first..n]);
                    tiers(&last)
                };
                let upper = 0xffffu32 << (i + 1).saturating_sub(first);
                weak.push((light & upper) as u16);
                let mut bits = strong & upper;
                while bits != 0 {
                    let j = first + bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    let q = row[j];
                    totals[i] -= q;
                    totals[j] -= q;
                    let half = q * (SCALE / 2);
                    load[i] += half;
                    load[j] += half;
                    heavy.push(Link {
                        i: i as u16,
                        j: j as u16,
                        q: (2 * half) as u16,
                        left: half as u16,
                    });
                }
            }
        }
        for _ in 0..5 {
            balance(&mut load, w, &mut heavy);
        }

        let mut pilot = load.clone();
        let (_, cutoff) = crossing(&pilot, w, c.max_weight);
        let mut degree: Vec<_> = totals.into_iter().map(|q| q as i16).collect();
        let mut live = vec![u16::MAX; blocks];
        for _ in 0..4 {
            let mut removed = 0;
            for i in 0..n {
                let bit = 1u16 << (i & 15);
                if live[i >> 4] & bit == 0 {
                    continue;
                }
                let ceiling = pilot[i] + i32::from(degree[i]) * SCALE;
                if ceiling < cutoff * w[i] as i32 {
                    pilot[i] = ceiling;
                    live[i >> 4] &= !bit;
                    removed += 1;
                    if degree[i] != 0 {
                        subtract_weak(&mut degree, &c.interaction_values[i]);
                    }
                }
            }
            if removed < 8 {
                break;
            }
        }

        // A partially oriented pass often certifies the answer. Otherwise
        // replay all weak edges in canonical order, starting from the saved
        // strong-edge split. Keep both feasible teams for unresolved cases.
        let fast = orient(c, pilot, heavy.clone(), &offsets, &weak, &live);
        let (first, certified) = search(c, false, fast, &sums, true);
        if certified {
            return first;
        }
        live.fill(u16::MAX);
        let full = orient(c, load, heavy, &offsets, &weak, &live);
        let (second, _) = search(c, false, full, &sums, false);
        if first.value > second.value {
            first
        } else {
            second
        }
    }

    type Prices = (Vec<i32>, Vec<usize>, i32, Vec<Link>);

    fn orient(
        c: &Challenge,
        mut load: Vec<i32>,
        mut heavy: Vec<Link>,
        offsets: &[usize],
        weak: &[u16],
        live: &[u16],
    ) -> Prices {
        let n = c.num_items;
        let w = &c.weights;
        let blocks = live.len();
        let mut packed = Vec::with_capacity(n * 72);
        let mut rows = Vec::with_capacity(n);
        for (i, row) in c.interaction_values.iter().enumerate() {
            if live[i >> 4] & (1 << (i & 15)) == 0 {
                continue;
            }
            let begin = packed.len();
            let mut x = load[i];
            let wi = w[i] as i32;
            let first_block = (i + 1) / 16;
            let start = offsets[i];
            let masks = &weak[start..start + (blocks - first_block)];
            for (at, &mask) in masks.iter().enumerate() {
                let b = at + first_block;
                let mut bits = mask & live[b];
                while bits != 0 {
                    let j = b * 16 + bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    let q = row[j];
                    let y = load[j];
                    let left = if x * w[j] as i32 <= y * wi {
                        q * SCALE
                    } else {
                        0
                    };
                    x += left;
                    load[j] = y + (q * SCALE - left);
                    packed.push(((j as u32) << 16) | ((q as u32) << 11) | left as u32);
                }
            }
            load[i] = x;
            if packed.len() != begin {
                rows.push((i, begin, packed.len()));
            }
        }
        balance(&mut load, w, &mut heavy);
        for &(i, begin, end) in &rows {
            let mut x = load[i];
            let wi = w[i] as i32;
            for word in &mut packed[begin..end] {
                let j = (*word >> 16) as usize;
                let wj = w[j] as i32;
                let y = load[j];
                let p = (*word & 2047) as i32;
                let diff = x * wj - y * wi;
                if (diff > 0) == (p > 0) {
                    let q = ((*word & 0xf800) >> 5) as i32;
                    let sum = wi + wj;
                    let transfer = if diff >= sum * p {
                        p
                    } else if diff <= sum * (p - q) {
                        p - q
                    } else {
                        diff / sum
                    };
                    x -= transfer;
                    load[j] = y + transfer;
                    *word = (*word & !2047) | ((p - transfer) as u32);
                }
            }
            load[i] = x;
        }
        let (_, pilot) = crossing(&load, w, c.max_weight);
        let active: Vec<_> = load
            .iter()
            .zip(w)
            .map(|(&x, &wi)| 4 * x >= 3 * pilot * wi as i32)
            .collect();
        let mut light = Vec::with_capacity(packed.len() / 6 + 32);
        for &(i, begin, end) in &rows {
            let eligible = active[i];
            for &word in &packed[begin..end] {
                let j = (word >> 16) as usize;
                let q = ((word & 0xf800) >> 5) as u16;
                let left = (word & 2047) as u16;
                if (eligible && left > 0) || (active[j] && left < q) {
                    light.push(Link {
                        i: i as u16,
                        j: j as u16,
                        q,
                        left,
                    });
                }
            }
        }
        for _ in 0..9 {
            balance(&mut load, w, &mut heavy);
            balance(&mut load, w, &mut light);
        }
        let (order, lambda) = crossing(&load, w, c.max_weight);
        (load, order, lambda, heavy)
    }

    // Combine four selected rows per write to the gain vector. Every
    // interaction appears twice in the selected gains, whereas linear
    // rewards appear once. The instance is symmetric with zero diagonal.
    fn score_prefix(c: &Challenge, selected: &[usize], gain: &mut [i32]) -> i32 {
        let q = &c.interaction_values;
        let mut rows = selected.chunks_exact(4);
        for ids in &mut rows {
            let a = &q[ids[0]];
            let b = &q[ids[1]];
            let d = &q[ids[2]];
            let e = &q[ids[3]];
            for ((((g, &v0), &v1), &v2), &v3) in gain.iter_mut().zip(a).zip(b).zip(d).zip(e) {
                *g += (v0 + v1) + (v2 + v3);
            }
        }
        for &i in rows.remainder() {
            for (g, &v) in gain.iter_mut().zip(&q[i]) {
                *g += v;
            }
        }
        selected
            .iter()
            .map(|&i| gain[i] + c.values[i] as i32)
            .sum::<i32>()
            / 2
    }

    // Same objective, ordering, tabu tenure and tie policy as TIG's
    // knapsack/baselines/tabu_search.rs. Symmetric row updates and the
    // suffix minima by removal weight avoid scanning most swap pairs.
    fn reference(c: &Challenge, sums: &[i32]) -> i32 {
        let batched = !sums.is_empty();
        let n = c.num_items;
        let q = &c.interaction_values;
        let w = &c.weights;
        let mut order: Vec<_> = (0..n)
            .map(|i| {
                let full = if batched {
                    sums[i]
                } else {
                    q[i].iter().sum::<i32>() + c.values[i] as i32
                };
                (i, full as f32 / w[i] as f32)
            })
            .collect();
        order.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        let mut inside = Vec::with_capacity(n);
        let mut outside = Vec::with_capacity(n);
        let mut rem = c.max_weight;
        let mut gain: Vec<_> = c.values.iter().map(|&v| v as i32).collect();
        let mut value = 0;
        for (i, _) in order {
            if rem >= w[i] {
                rem -= w[i];
                inside.push(i);
                if !batched {
                    value += gain[i];
                    for (g, &v) in gain.iter_mut().zip(&q[i]) {
                        *g += v;
                    }
                }
            } else {
                outside.push(i);
            }
        }
        if batched {
            value = score_prefix(c, &inside, &mut gain);
        }
        let mut unlock = vec![0; n];
        for round in 0..100 {
            let mut cheapest = [i32::MAX / 2; 11];
            for &i in &inside {
                if unlock[i] <= round {
                    let t = w[i] as usize;
                    cheapest[t] = cheapest[t].min(gain[i]);
                }
            }
            for j in (0..10).rev() {
                cheapest[j] = cheapest[j].min(cheapest[j + 1]);
            }
            let mut delta = 0;
            let mut pick = (0, 0);
            for (a, &i) in outside.iter().enumerate() {
                let need = w[i].saturating_sub(rem);
                if unlock[i] > round || gain[i] - cheapest[need as usize] <= delta {
                    continue;
                }
                for (b, &j) in inside.iter().enumerate() {
                    if w[j] < need || unlock[j] > round {
                        continue;
                    }
                    let d = gain[i] - gain[j] - q[i][j];
                    if d > delta {
                        delta = d;
                        pick = (a, b);
                        if delta == gain[i] - cheapest[need as usize] {
                            break;
                        }
                    }
                }
            }
            if delta <= 0 {
                break;
            }
            let i = outside.swap_remove(pick.0);
            let j = inside.swap_remove(pick.1);
            inside.push(i);
            outside.push(j);
            rem = rem + w[j] - w[i];
            value += delta;
            unlock[i] = round + 3;
            unlock[j] = round + 3;
            for ((g, &a), &b) in gain.iter_mut().zip(&q[i]).zip(&q[j]) {
                *g += a - b;
            }
        }
        value
    }

    #[derive(Clone)]
    struct Team {
        take: Vec<bool>,
        gain: Vec<i32>,
        free: u32,
        value: i32,
    }

    impl Team {
        fn empty(c: &Challenge) -> Self {
            Self {
                take: vec![false; c.num_items],
                gain: c.values.iter().map(|&v| v as i32).collect(),
                free: c.max_weight,
                value: 0,
            }
        }

        fn add(&mut self, c: &Challenge, i: usize) {
            self.take[i] = true;
            self.free -= c.weights[i];
            self.value += self.gain[i];
            for (g, &v) in self.gain.iter_mut().zip(&c.interaction_values[i]) {
                *g += v;
            }
        }

        fn remove(&mut self, c: &Challenge, i: usize) {
            self.take[i] = false;
            self.free += c.weights[i];
            self.value -= self.gain[i];
            for (g, &v) in self.gain.iter_mut().zip(&c.interaction_values[i]) {
                *g -= v;
            }
        }

        fn fill(&mut self, c: &Challenge) {
            while self.free > 0 {
                let mut best = 0;
                let mut pick = None;
                for (i, &weight) in c.weights.iter().enumerate() {
                    if !self.take[i] && weight <= self.free {
                        let score = self.gain[i] * 256 / weight as i32;
                        if score > best {
                            best = score;
                            pick = Some(i);
                        }
                    }
                }
                if let Some(i) = pick {
                    self.add(c, i);
                } else {
                    break;
                }
            }
        }

        fn seed(c: &Challenge, order: &[usize]) -> Self {
            // Two adjacent integral projections of the fractional optimum.
            let mut team = Self::empty(c);
            let mut excess = 0;
            for &i in order {
                if c.weights[i] > team.free {
                    excess = c.weights[i] - team.free;
                    break;
                }
                team.add(c, i);
            }
            Self::complete_seed(c, order, team, excess)
        }

        fn seed_five(c: &Challenge, order: &[usize]) -> Self {
            let mut team = Self::empty(c);
            let mut count = 0;
            let mut excess = 0;
            for &i in order {
                if c.weights[i] > team.free {
                    excess = c.weights[i] - team.free;
                    break;
                }
                team.take[i] = true;
                team.free -= c.weights[i];
                count += 1;
            }
            team.value = score_prefix(c, &order[..count], &mut team.gain);
            Self::complete_seed(c, order, team, excess)
        }

        fn complete_seed(c: &Challenge, order: &[usize], mut team: Self, excess: u32) -> Self {
            let mut over = Self {
                take: team.take.clone(),
                gain: team.gain.clone(),
                free: team.free + excess,
                value: team.value,
            };
            let next = order.iter().copied().find(|&i| !over.take[i]);
            if let Some(next) = next {
                over.add(c, next);
            }
            while over.free < excess {
                let need = excess - over.free;
                let drop = (0..c.num_items)
                    .filter(|&i| over.take[i])
                    .min_by_key(|&i| over.gain[i] * 256 / c.weights[i].min(need) as i32);
                if let Some(i) = drop {
                    over.remove(c, i);
                } else {
                    break;
                }
            }
            over.free -= excess;
            team.fill(c);
            over.fill(c);
            if over.value > team.value {
                over
            } else {
                team
            }
        }

        // Evaluate only the changed rows, preserving a feasible incumbent.
        // All removals precede additions. The temporary team also catches
        // mistakes in a projected weight before any solution is saved.
        fn offer(&mut self, c: &Challenge, ids: &[usize], bits: u128) {
            let mut trial = Self {
                take: self.take.clone(),
                gain: self.gain.clone(),
                value: self.value,
                free: self.free,
            };
            for (i, &u) in ids.iter().enumerate() {
                if self.take[u] && (bits >> i) & 1 == 0 {
                    trial.remove(c, u);
                }
            }
            for (i, &u) in ids.iter().enumerate() {
                if !self.take[u] && (bits >> i) & 1 != 0 {
                    if c.weights[u] > trial.free {
                        return;
                    }
                    trial.add(c, u);
                }
            }
            trial.fill(c);
            if trial.value > self.value {
                *self = trial;
            }
        }

        fn solution(self) -> Solution {
            Solution {
                items: self
                    .take
                    .iter()
                    .enumerate()
                    .filter_map(|(i, &yes)| yes.then_some(i))
                    .collect(),
            }
        }
    }

    #[derive(Clone, Copy)]
    struct Neighbor {
        j: usize,
        outgoing: i32,
        incoming: i32,
    }

    // residual[j] = linear reward including fixed-in items + outgoing
    // shares to unassigned neighbors - lambda * weight. Only neighbors
    // change at a branch. Moving one endpoint in/out accounts for both
    // shares, so the leaf bound less slack is the exact quadratic value.
    struct Search {
        w: Vec<u32>,
        residual: Vec<i32>,
        adj: Vec<Vec<Neighbor>>,
        direct: Vec<i32>,
        tail: Vec<u32>,
        lambda: i32,
        best: i64,
        mask: u128,
        left: usize,
    }

    impl Search {
        // If the signed residuals prescribe a set far from feasible,
        // charge a lower bound for the capacity correction. Evaluating
        // nearby prices needs no rebalancing of the directed shares.
        fn correction(&self, at: usize, cap: u32, gap: i64) -> bool {
            let mut weight = 0;
            for i in at..self.w.len() {
                if self.residual[i] > 0 {
                    weight += self.w[i];
                }
            }
            let distance = weight.abs_diff(cap) as i64;
            if distance == 0 || self.lambda == 0 {
                return false;
            }
            let tilt = (gap + distance - 1) / distance;
            if weight < cap && tilt > i64::from(self.lambda) {
                return false;
            }
            let tilt = tilt * 2;
            let tilt = if weight < cap {
                tilt.min(i64::from(self.lambda))
            } else {
                tilt
            };
            let mut benefit = tilt * distance;
            for i in at..self.w.len() {
                let r = self.residual[i];
                if (r > 0) == (weight > cap) {
                    benefit -= (tilt * self.w[i] as i64 - i64::from(r.abs())).max(0);
                    if benefit < gap {
                        return false;
                    }
                }
            }
            benefit >= gap
        }

        fn visit(&mut self, at: usize, cap: u32, score: i64, bound: i64, chosen: u128) {
            if self.left == 0 || bound < self.best + SCALE as i64 {
                return;
            }
            self.left -= 1;
            if score > self.best {
                self.mask = chosen;
                self.best = score;
            }
            if at == self.w.len() || cap == 0 {
                return;
            }
            if at % 4 == 2 && self.correction(at, cap, bound - self.best) {
                return;
            }
            let bit = 1u128 << at;
            let w = self.w[at];
            let r = self.residual[at];
            let first = self.mask & bit != 0;
            for take in [first, !first] {
                if self.left == 0 {
                    break;
                }
                if (take && w > cap) || (!take && cap >= self.tail[at]) {
                    continue;
                }
                let mut ub = bound - i64::from((if take { -r } else { r }).max(0));
                if ub < self.best + SCALE as i64 {
                    continue;
                }
                for e in &self.adj[at] {
                    let old = self.residual[e.j];
                    if take {
                        ub -= i64::from((-old).clamp(0, e.outgoing));
                        self.residual[e.j] = old + e.outgoing;
                    } else {
                        ub -= i64::from(old.clamp(0, e.incoming));
                        self.residual[e.j] = old - e.incoming;
                    }
                }
                if ub >= self.best + SCALE as i64 {
                    if take {
                        let add = i64::from(r + self.direct[at]);
                        self.visit(at + 1, cap - w, score + add, ub, chosen | bit);
                    } else {
                        self.visit(at + 1, cap, score, ub, chosen);
                    }
                }
                for e in &self.adj[at] {
                    self.residual[e.j] += if take { -e.outgoing } else { e.incoming };
                }
            }
        }
    }

    // Reprice the actual restricted problem with all fixed-in rewards
    // folded into the unary terms. Completion concerns this neighborhood
    // only. The caller checks whether all unfixed variables were included.
    fn optimize(c: &Challenge, team: &mut Team, mut ids: Vec<usize>, nodes: usize) -> bool {
        let k = ids.len();
        let q = &c.interaction_values;
        let mut cap = team.free;
        let mut fixed = team.value;
        let mut strength = vec![0; c.num_items];
        for (i, &u) in ids.iter().enumerate() {
            if team.take[u] {
                cap += c.weights[u];
                fixed -= team.gain[u];
            }
            for &v in &ids[..i] {
                let vq = q[u][v];
                if team.take[u] && team.take[v] {
                    fixed += vq;
                }
                strength[u] += vq.min(100);
                strength[v] += vq.min(100);
            }
        }
        if cap == 0 {
            return true;
        }
        ids.sort_by_key(|&i| -strength[i]);
        let w: Vec<_> = ids.iter().map(|&u| c.weights[u]).collect();
        let mut edges = Vec::with_capacity(k * 8);
        let mut load: Vec<_> = ids.iter().map(|&u| team.gain[u] * SCALE).collect();
        let mut mask = 0u128;
        for (i, &u) in ids.iter().enumerate() {
            if team.take[u] {
                mask |= 1u128 << i;
            }
            for (j, &v) in ids[..i].iter().enumerate() {
                let value = q[u][v] * SCALE;
                if value > 0 {
                    load[i] += if team.take[v] { -value / 2 } else { value / 2 };
                    load[j] += if team.take[u] { -value / 2 } else { value / 2 };
                    edges.push(Link {
                        i: j as u16,
                        j: i as u16,
                        q: value as u16,
                        left: (value / 2) as u16,
                    });
                }
            }
        }
        for _ in 0..20 {
            balance(&mut load, &w, &mut edges);
        }
        let (_, lambda) = price_order(&load, &w, cap);
        let mut adj = vec![Vec::new(); k];
        let mut direct: Vec<_> = w.iter().map(|&x| lambda * x as i32).collect();
        let mut tail = vec![0; k + 1];
        let mut ub = i64::from(fixed) * SCALE as i64 + i64::from(lambda) * i64::from(cap);
        for i in (0..k).rev() {
            load[i] -= direct[i];
            tail[i] = tail[i + 1] + w[i];
            ub += i64::from(load[i].max(0));
        }
        for e in edges {
            let i = e.i as usize;
            adj[i].push(Neighbor {
                j: e.j as usize,
                outgoing: i32::from(e.left),
                incoming: i32::from(e.q - e.left),
            });
            direct[i] -= i32::from(e.left);
        }
        let before = i64::from(team.value) * SCALE as i64;
        let mut s = Search {
            w,
            residual: load,
            adj,
            direct,
            tail,
            lambda,
            best: before,
            mask,
            left: nodes,
        };
        s.visit(0, cap, i64::from(fixed) * SCALE as i64, ub, 0);
        if s.best > before {
            team.offer(c, &ids, s.mask);
        }
        s.left > 0
    }

    // Reoptimize a wide fringe of items, retaining one team per exact
    // weight. Merge the strongest edges into small enumerable blocks.
    // Each entry is scored with the incumbent's choices in future
    // blocks. On advancing the frontier, subtract the old prediction
    // and add the new cross-block reward using the actual prefix mask.
    fn frontier(c: &Challenge, team: &mut Team, ids: &[usize], reverse: bool, small: bool) -> bool {
        let mut independent = true;
        let k = ids.len();
        let q = &c.interaction_values;
        let mut parent: Vec<_> = (0..k).collect();
        let mut size = vec![1usize; k];
        let mut links = Vec::new();
        let mut cap = team.free as usize;
        for (i, &u) in ids.iter().enumerate() {
            if team.take[u] {
                cap += c.weights[u] as usize;
            }
            for (j, &v) in ids[..i].iter().enumerate() {
                if q[u][v] >= 24 {
                    links.push((-q[u][v], i, j));
                }
            }
        }
        if cap == 0 {
            return small;
        }
        links.sort_unstable();
        for (_, i, j) in links {
            let a = parent[i];
            let b = parent[j];
            if a != b && size[a] + size[b] <= 7 {
                for root in &mut parent {
                    if *root == b {
                        *root = a;
                    }
                }
                size[a] = size[a] + size[b];
            }
        }
        // Move bigger blocks first, so later isolated items can fill.
        let mut seq: Vec<_> = (0..k).collect();
        seq.sort_unstable_by_key(|&i| (7 - size[parent[i]], parent[i], i));
        if reverse {
            seq.reverse();
        }
        let items: Vec<_> = seq.iter().map(|&i| ids[i]).collect();
        let mut prev = vec![(i32::MIN, 0u128); cap + 1];
        let mut next = prev.clone();
        prev[0] = (0, 0);
        let mut begin = 0;
        let mut max_w = 0usize;
        let mut weights = [0usize; 128];
        let mut local = [0; 128];
        let mut bonus = [0; 128];
        while begin < k {
            let n = size[parent[seq[begin]]];
            let end = begin + n;
            let group = &items[begin..end];
            let mut add = [0; 7];
            let mut cross = Vec::new();
            let mut forecast = [0; 7];
            for (a, &u) in group.iter().enumerate() {
                forecast[a] = team.gain[u];
                for (b, &v) in items[..end].iter().enumerate() {
                    let val = q[u][v];
                    if val == 0 {
                        continue;
                    }
                    if team.take[v] {
                        forecast[a] -= val;
                    }
                    if b < begin {
                        cross.push((a, 1u128 << b, val));
                    }
                }
            }
            let count = 1usize << n;
            for mask in 1..count {
                let a = mask.trailing_zeros() as usize;
                let rest = mask & (mask - 1);
                let u = group[a];
                weights[mask] = weights[rest] + c.weights[u] as usize;
                local[mask] = local[rest] + forecast[a];
                let mut bits = rest;
                while bits > 0 {
                    local[mask] += q[u][group[bits.trailing_zeros() as usize]];
                    bits &= bits - 1;
                }
            }
            if small {
                if cross.is_empty() {
                    // Independent blocks have fixed option rewards. Traverse
                    // weights in descending order so updates can stay in
                    // place. On equal scores, the earlier source in the
                    // original ascending scan had the larger added weight.
                    // Prefer that larger weight, then the first subset mask.
                    let prev_max = max_w;
                    max_w = cap.min(max_w + weights[count - 1]);
                    prev[prev_max + 1..max_w + 1].fill((i32::MIN, 0));
                    if n == 1 {
                        let step = weights[1];
                        if step <= cap {
                            for source in (0..=prev_max.min(cap - step)).rev() {
                                let (v, bits) = prev[source];
                                if v != i32::MIN && v + local[1] >= prev[source + step].0 {
                                    prev[source + step] = (v + local[1], bits | (1u128 << begin));
                                }
                            }
                        }
                    } else {
                        for source in (0..=prev_max).rev() {
                            let (v, prefix) = prev[source];
                            if v == i32::MIN {
                                continue;
                            }
                            for mask in (1..count).rev() {
                                let dst = source + weights[mask];
                                if dst <= cap && v + local[mask] >= prev[dst].0 {
                                    prev[dst] =
                                        (v + local[mask], prefix | ((mask as u128) << begin));
                                }
                            }
                        }
                    }
                    begin = end;
                    continue;
                }
                independent = false;
                if n == 1 {
                    // Both decisions use the same exact cross-block sum.
                    // Removing the predicted reward and adding the actual
                    // reward cancels for the incumbent decision.
                    let u = group[0];
                    let step = weights[1];
                    let old = team.take[u];
                    let prev_max = max_w;
                    max_w = cap.min(max_w + step);
                    prev[prev_max + 1..max_w + 1].fill((i32::MIN, 0));
                    for source in (0..=prev_max).rev() {
                        let (s, prefix) = prev[source];
                        if s == i32::MIN {
                            continue;
                        }
                        let mut reward = 0;
                        for &(_, flag, val) in &cross {
                            if prefix & flag != 0 {
                                reward += val;
                            }
                        }
                        let skip = s - if old { reward } else { 0 };
                        prev[source].0 = skip;
                        let take = skip + forecast[0] + reward;
                        if source + step <= cap && take >= prev[source + step].0 {
                            prev[source + step] = (take, prefix | (1u128 << begin));
                        }
                    }
                    begin = end;
                    continue;
                }
            }
            next.fill((i32::MIN, 0));
            for (w, &(score, prefix)) in prev[..=max_w].iter().enumerate() {
                if score == i32::MIN {
                    continue;
                }
                add.fill(0);
                for &(a, flag, val) in &cross {
                    if prefix & flag != 0 {
                        add[a] += val;
                    }
                }
                let mut start = score;
                for (a, &u) in group.iter().enumerate() {
                    if team.take[u] {
                        start -= add[a];
                    }
                }
                bonus[0] = 0;
                for mask in 0..count {
                    if mask > 0 {
                        let a = mask.trailing_zeros() as usize;
                        bonus[mask] = bonus[mask & (mask - 1)] + add[a];
                    }
                    let weight = w + weights[mask];
                    if weight > cap {
                        continue;
                    }
                    let candidate = start + local[mask] + bonus[mask];
                    if candidate > next[weight].0 {
                        next[weight] = (candidate, prefix | ((mask as u128) << begin));
                    }
                }
            }
            (prev, next) = (next, prev);
            max_w = cap.min(max_w + weights[count - 1]);
            begin = end;
        }
        let chosen = prev.iter().max_by_key(|s| s.0).unwrap().1;
        team.offer(c, &items, chosen);
        small && independent
    }

    // Retain the actual signed-bound disagreements before sorting the
    // other items by their objective cost of changing side. If that cost
    // alone exceeds the remaining dual gap, the item can be frozen.
    fn fringe(team: &Team, margin: &[i32], bound: i64) -> Vec<usize> {
        let room = bound - (i64::from(team.value) + 1) * i64::from(SCALE);
        let mut ids: Vec<_> = (0..margin.len())
            .filter(|&i| team.take[i] != (margin[i] > 0) || i64::from(margin[i].abs()) <= room)
            .collect();
        ids.sort_unstable_by_key(|&i| {
            let r = margin[i];
            (if team.take[i] != (r > 0) { 0 } else { r.abs() }, i)
        });
        ids
    }

    // The initial grouped pass reads only a prefix. Keep one additional
    // item as a witness that this prefix is not the entire free set.
    fn first_fringe(team: &Team, margin: &[i32], bound: i64, width: usize) -> Vec<usize> {
        let room = bound - (i64::from(team.value) + 1) * i64::from(SCALE);
        let mut ids = Vec::with_capacity(margin.len());
        for (i, &r) in margin.iter().enumerate() {
            let disagreement = team.take[i] != (r > 0);
            if disagreement || i64::from(r.abs()) <= room {
                let penalty = if disagreement { 0 } else { r.abs() };
                ids.push(((penalty as usize) << 10) | i);
            }
        }
        if ids.len() > width {
            ids.select_nth_unstable(width);
            ids.truncate(width + 1);
        }
        ids.sort_unstable();
        for key in &mut ids {
            *key &= 1023;
        }
        ids
    }

    // A second neighborhood is priced against the actual incumbent.
    // Include cheap pairs even when neither item alone looks attractive.
    // On removing a pair, its shared edge is lost only once.
    fn rerank(
        c: &Challenge,
        team: &Team,
        margin: &[i32],
        lambda: i32,
        heavy: &[Link],
        ids: &mut [usize],
    ) {
        let cost: Vec<_> = c
            .weights
            .iter()
            .enumerate()
            .map(|(i, &w)| {
                let r = SCALE * team.gain[i] - lambda * w as i32;
                if team.take[i] {
                    r
                } else {
                    -r
                }
            })
            .collect();
        let mut rank = cost.clone();
        for e in heavy {
            let i = e.i as usize;
            let j = e.j as usize;
            if team.take[i] != team.take[j] {
                continue;
            }
            let pair = cost[i] + cost[j] - i32::from(e.q);
            rank[i] = rank[i].min(pair);
            rank[j] = rank[j].min(pair);
        }
        ids.sort_unstable_by_key(|&i| (rank[i].min(margin[i].abs() * 2), i));
    }

    // Recondition on vertices outside the current fringe. At fixed price,
    // deciding on i loses its unary slack plus at least the cheaper of
    // severing each arc and switching that neighbor. These are disjoint
    // charges for one forced decision. Never sum charges over decisions.
    fn shrink(c: &Challenge, team: &Team, ids: &mut Vec<usize>) {
        if ids.len() > 440 {
            return;
        }
        for _ in 0..3 {
            let k = ids.len();
            if k < 6 {
                break;
            }
            let mut fixed = team.value;
            let mut cap = team.free;
            let w: Vec<_> = ids.iter().map(|&u| c.weights[u]).collect();
            let mut load: Vec<_> = ids.iter().map(|&u| team.gain[u] * SCALE).collect();
            let mut edges = Vec::with_capacity(k * 10);
            for (i, &u) in ids.iter().enumerate() {
                if team.take[u] {
                    fixed -= team.gain[u];
                    cap += w[i];
                }
                for (j, &v) in ids[..i].iter().enumerate() {
                    let q = c.interaction_values[u][v];
                    if q <= 0 {
                        continue;
                    }
                    if team.take[u] && team.take[v] {
                        fixed += q;
                    }
                    let half = q * (SCALE / 2);
                    load[i] += if team.take[v] { -half } else { half };
                    load[j] += if team.take[u] { -half } else { half };
                    edges.push(Link {
                        i: i as u16,
                        j: j as u16,
                        q: (q * SCALE) as u16,
                        left: half as u16,
                    });
                }
            }
            for _ in 0..24 {
                balance(&mut load, &w, &mut edges);
            }
            let (_, lambda) = price_order(&load, &w, cap);
            let mut gap = i64::from(fixed - team.value - 1) * i64::from(SCALE)
                + i64::from(lambda) * i64::from(cap);
            for (x, &weight) in load.iter_mut().zip(&w) {
                *x -= lambda * weight as i32;
                gap += i64::from((*x).max(0));
            }
            if gap < 0 {
                ids.clear();
                return;
            }
            let mut off: Vec<_> = load.iter().map(|&x| x.max(0)).collect();
            let mut on: Vec<_> = load.iter().map(|&x| (-x).max(0)).collect();
            for e in edges {
                let i = e.i as usize;
                let j = e.j as usize;
                let a = i32::from(e.left);
                let b = i32::from(e.q - e.left);
                on[i] += (-load[j]).clamp(0, a);
                off[i] += load[j].clamp(0, b);
                on[j] += (-load[i]).clamp(0, b);
                off[j] += load[i].clamp(0, a);
            }
            let mut free: Vec<_> = ids
                .iter()
                .enumerate()
                .filter_map(|(i, &u)| {
                    let flip = if team.take[u] { off[i] } else { on[i] };
                    (i64::from(flip) <= gap).then_some((flip, u))
                })
                .collect();
            free.sort_unstable();
            *ids = free.into_iter().map(|(_, u)| u).collect();
            if ids.len() * 5 > k * 4 || ids.len() <= 52 {
                break;
            }
        }
    }

    fn representative(parent: &mut [usize], mut i: usize) -> usize {
        while parent[i] != i {
            let p = parent[i];
            parent[i] = parent[p];
            i = parent[i];
        }
        i
    }

    // Global orientation gives an exact accounting of any team's loss:
    // unused capacity at lambda, unary losses for vertices disagreeing
    // with the sign of their residual, and shares crossing out of the team.
    //
    // For a single forced flip, every neighbor either loses unary credit
    // or incurs a cut charge. These charges are disjoint for that flip.
    // When BOTH possible orientations of a separated pair already cost
    // more than the gap, all improving teams keep the two vertices equal.
    // The union is used only if the incumbent itself is also consistent.
    fn bundled_search(
        c: &Challenge,
        team: &mut Team,
        margin: &[i32],
        bound: i64,
        heavy: &[Link],
        max_units: usize,
        nodes: usize,
    ) -> bool {
        let room = bound - (i64::from(team.value) + 1) * i64::from(SCALE);
        if room < 0 {
            return true;
        }
        let n = margin.len();
        let mut parent: Vec<_> = (0..n).collect();
        let mut charge: Vec<_> = margin
            .iter()
            .enumerate()
            .map(|(i, &r)| if team.take[i] { r.max(0) } else { (-r).max(0) })
            .collect();
        for e in heavy {
            let i = e.i as usize;
            let j = e.j as usize;
            let a = i32::from(e.left);
            let b = i32::from(e.q) - a;
            let pi = margin[i].max(0);
            let ni = (-margin[i]).max(0);
            let pj = margin[j].max(0);
            let nj = (-margin[j]).max(0);
            charge[i] += if team.take[i] { pj.min(b) } else { nj.min(a) };
            charge[j] += if team.take[j] { pi.min(a) } else { ni.min(b) };
            if team.take[i] == team.take[j]
                && i64::from(ni + pj + a) > room
                && i64::from(nj + pi + b) > room
            {
                let x = representative(&mut parent, i);
                let y = representative(&mut parent, j);
                if x != y {
                    parent[y] = x;
                }
            }
        }
        // Each component is homogeneous in the incumbent. If any member
        // cannot flip, the entire component has to stay fixed. Also check
        // the sum of its unary penalties alone, without double-counting.
        let mut penalty = vec![0i64; n];
        let mut fixed = vec![false; n];
        for i in 0..n {
            let id = representative(&mut parent, i);
            parent[i] = id;
            let d = if team.take[i] { margin[i] } else { -margin[i] };
            penalty[id] += i64::from(d.max(0));
            if i64::from(charge[i]) > room || penalty[id] > room {
                fixed[id] = true;
            }
        }
        let mut slot = vec![usize::MAX; n];
        let mut count = 0;
        let mut ids = Vec::new();
        for (i, &p) in parent.iter().enumerate() {
            if fixed[p] {
                continue;
            }
            if slot[p] == usize::MAX {
                if count == max_units {
                    return false;
                }
                slot[p] = count;
                count += 1;
            }
            ids.push(i);
        }
        if count == 0 {
            return true;
        }
        if ids.len() > 230 {
            return false;
        }
        if count == ids.len() {
            return optimize(c, team, ids, nodes);
        }
        let units: Vec<_> = ids.iter().map(|&i| slot[parent[i]]).collect();
        solve_units(c, team, &ids, &units, count, nodes)
    }

    // Keep original inter-component edges as parallel edges so every
    // stored reward fits the same u16 representation as in the input.
    // Aggregate weights can exceed ten. Use wide arithmetic while
    // repricing and keep a checked range for the compact branch state.
    fn solve_units(
        c: &Challenge,
        team: &mut Team,
        ids: &[usize],
        units: &[usize],
        k: usize,
        nodes: usize,
    ) -> bool {
        let mut w = vec![0u32; k];
        let mut present = vec![false; k];
        let mut load = vec![0i64; k];
        let mut strength = vec![0i32; k];
        let mut fixed_value = team.value;
        let mut cap = team.free;
        let mut edges = Vec::with_capacity(k * 6);
        for (i, &u) in ids.iter().enumerate() {
            let a = units[i];
            present[a] = team.take[u];
            w[a] += c.weights[u];
            load[a] += i64::from(team.gain[u]);
            if team.take[u] {
                cap += c.weights[u];
                fixed_value -= team.gain[u];
            }
            for (j, &v) in ids[..i].iter().enumerate() {
                let q = c.interaction_values[u][v];
                if q == 0 {
                    continue;
                }
                let b = units[j];
                if team.take[u] && team.take[v] {
                    fixed_value += q;
                }
                // Remove all within-fringe contributions. An internal
                // reward becomes part of one unit's linear payoff.
                if team.take[v] {
                    load[a] -= i64::from(q);
                }
                if team.take[u] {
                    load[b] -= i64::from(q);
                }
                if a == b {
                    load[a] += i64::from(q);
                } else {
                    strength[a] += q.min(100);
                    strength[b] += q.min(100);
                    edges.push(Link {
                        i: a as u16,
                        j: b as u16,
                        q: (q * SCALE) as u16,
                        left: (q * (SCALE / 2)) as u16,
                    });
                }
            }
        }
        if cap == 0 {
            return true;
        }
        for x in &mut load {
            *x *= i64::from(SCALE);
        }
        for e in &edges {
            load[e.i as usize] += i64::from(e.left);
            load[e.j as usize] += i64::from(e.q - e.left);
        }
        for _ in 0..16 {
            let mut changed = false;
            for e in &mut edges {
                let (a, b) = (e.i as usize, e.j as usize);
                let (wa, wb) = (i64::from(w[a]), i64::from(w[b]));
                let p = i64::from(e.left);
                let shift =
                    ((load[a] * wb - load[b] * wa) / (wa + wb)).clamp(p - i64::from(e.q), p);
                if shift != 0 {
                    changed = true;
                    load[a] -= shift;
                    load[b] += shift;
                    e.left = (p - shift) as u16;
                }
            }
            if !changed {
                break;
            }
        }
        let mut ord: Vec<_> = (0..k).collect();
        ord.sort_unstable_by(|&a, &b| {
            (load[b] * i64::from(w[a])).cmp(&(load[a] * i64::from(w[b])))
        });
        let mut used = 0;
        let mut price = 0;
        for &i in &ord {
            used += w[i];
            if used > cap {
                price = load[i] / i64::from(w[i]);
                break;
            }
        }
        ord.sort_unstable_by_key(|&a| (-strength[a], a));
        let mut pos = vec![0; k];
        let mut residual = vec![0; k];
        let mut direct = vec![0; k];
        let mut tail = vec![0u32; k + 1];
        let mut adj = vec![Vec::new(); k];
        let mut mask = 0u128;
        let mut ub = i64::from(fixed_value) * i64::from(SCALE) + price * i64::from(cap);
        for i in (0..k).rev() {
            let u = ord[i];
            pos[u] = i;
            if present[u] {
                mask |= 1u128 << i;
            }
            tail[i] = tail[i + 1] + w[u];
            let charge = price * i64::from(w[u]);
            if charge > i64::from(i32::MAX) / 3 || load[u] > i64::from(i32::MAX) / 3 {
                return false;
            }
            direct[i] = charge as i32;
            residual[i] = (load[u] - charge) as i32;
            ub += i64::from(residual[i].max(0));
        }
        for e in edges {
            let (a, b) = (pos[e.i as usize], pos[e.j as usize]);
            let (i, j, p) = if a < b {
                (a, b, e.left)
            } else {
                (b, a, e.q - e.left)
            };
            direct[i] -= i32::from(p);
            adj[i].push(Neighbor {
                j,
                outgoing: i32::from(p),
                incoming: i32::from(e.q - p),
            });
        }
        let before = i64::from(team.value) * i64::from(SCALE);
        let mut search = Search {
            w: ord.iter().map(|&i| w[i]).collect(),
            residual,
            adj,
            direct,
            tail,
            lambda: price as i32,
            best: before,
            mask,
            left: nodes,
        };
        search.visit(0, cap, i64::from(fixed_value) * i64::from(SCALE), ub, 0);
        if search.best > before {
            // Expand the unit mask and recompute changed rows using the
            // original interactions. This also supports >128 items.
            let mut trial = Team {
                take: team.take.clone(),
                gain: team.gain.clone(),
                value: team.value,
                free: team.free,
            };
            for (i, &u) in ids.iter().enumerate() {
                if team.take[u] && (search.mask >> pos[units[i]]) & 1 == 0 {
                    trial.remove(c, u);
                }
            }
            for (i, &u) in ids.iter().enumerate() {
                if !team.take[u] && (search.mask >> pos[units[i]]) & 1 != 0 {
                    if c.weights[u] > trial.free {
                        return false;
                    }
                    trial.add(c, u);
                }
            }
            if i64::from(trial.value) * i64::from(SCALE) != search.best {
                return false;
            }
            trial.fill(c);
            if trial.value > team.value {
                *team = trial;
            }
        }
        search.left > 0
    }

    pub(crate) fn run(c: &Challenge, ten_percent: bool) -> Solution {
        if ten_percent {
            search(c, true, prices(c), &[], false).0.solution()
        } else {
            solve_five(c).solution()
        }
    }

    fn search(
        c: &Challenge,
        ten_percent: bool,
        data: Prices,
        sums: &[i32],
        early: bool,
    ) -> (Team, bool) {
        let (load, order, lambda, heavy) = data;
        // (target quality, target radius, gap trigger, DP width,
        // branch width, branch node budget) for T2 and T1.
        let (target, pad, tail_threshold, first_width, core_width, deep_nodes): (
            i64,
            i64,
            i64,
            usize,
            usize,
            usize,
        ) = if ten_percent {
            (235500, 6100, 3400, 80, 120, 265000)
        } else {
            (467500, 10800, 5700, 88, 124, 300000)
        };
        let mut team = if ten_percent {
            Team::seed(c, &order)
        } else {
            Team::seed_five(c, &order)
        };
        let mut bound = i64::from(lambda) * i64::from(c.max_weight);
        let margin: Vec<_> = (0..c.num_items)
            .map(|i| {
                let r = load[i] - lambda * c.weights[i] as i32;
                bound += i64::from(r.max(0));
                r
            })
            .collect();
        let upper = bound / i64::from(SCALE);
        if upper <= i64::from(team.value) {
            return (team, true);
        }
        let ids = if ten_percent {
            fringe(&team, &margin, bound)
        } else {
            first_fringe(&team, &margin, bound, first_width)
        };
        if ids.is_empty() {
            return (team, true);
        }

        // Every instance gets a grouped pass. A dual interval overlapping
        // the target band warrants a wider, more expensive search.
        let width = first_width.min(ids.len());
        let independent = frontier(c, &mut team, &ids[..width], false, !ten_percent);
        if independent && width == ids.len() {
            return (team, true);
        }
        if upper <= i64::from(team.value) {
            return (team, true);
        }
        let mut ids = fringe(&team, &margin, bound);
        if ids.is_empty() {
            return (team, true);
        }
        // A truncated contracted search must not change the starting
        // point of the original search. Compare the two feasible teams
        // on the original objective when both paths have finished.
        let mut reserve = None;
        if !ten_percent && ids.len() > 32 && ids.len() <= 352 {
            let mut trial = team.clone();
            if bundled_search(c, &mut trial, &margin, bound, &heavy, 80, 9600) {
                return (trial, true);
            }
            if trial.value > team.value {
                reserve = Some(trial);
            }
        }
        let first = 44.min(ids.len());
        let done = optimize(c, &mut team, ids[..first].to_vec(), 2200);
        if (done && first == ids.len()) || upper <= i64::from(team.value) {
            return (team, true);
        }

        if early {
            if let Some(better) = reserve {
                if better.value > team.value {
                    team = better;
                }
            }
            // A better packing narrows the set of items which can differ
            // from it. Recondition this entire set while the pilot split is
            // still available. An incomplete search never suppresses replay.
            let mut free = fringe(&team, &margin, bound);
            if free.len() <= 210 {
                shrink(c, &team, &mut free);
                if free.is_empty() || (free.len() <= 128 && optimize(c, &mut team, free, 16_000)) {
                    return (team, true);
                }
            }
            return (team, false);
        }
        // Only compute the reference after cheap certificates and the
        // first integral projection have ruled out early completion.
        let base = i64::from(reference(c, sums));
        let close = upper * 1_000_000 >= base * (1_000_000 + target - pad)
            && i64::from(team.value) * 1_000_000 <= base * (1_000_000 + target + pad);
        let tail = (upper - i64::from(team.value)) * 1_000_000 > base * tail_threshold;
        if close || tail {
            // Reverse the block order to change which cross-community
            // rewards are known when a partial packing is retained.
            if close {
                shrink(c, &team, &mut ids);
                if ids.is_empty() {
                    return (team, true);
                }
            }
            let width = 128.min(ids.len());
            frontier(c, &mut team, &ids[..width], true, !ten_percent);
            if upper <= i64::from(team.value) {
                return (team, true);
            }
            if close {
                let k = core_width.min(ids.len());
                let done = optimize(c, &mut team, ids[..k].to_vec(), deep_nodes);
                if done && k == ids.len() {
                    return (team, true);
                }
            }
            if upper <= i64::from(team.value) {
                return (team, true);
            }
            rerank(c, &team, &margin, lambda, &heavy, &mut ids);
            frontier(c, &mut team, &ids[..width], false, !ten_percent);
            let k = 72.min(ids.len());
            optimize(
                c,
                &mut team,
                ids[..k].to_vec(),
                if close { 90000 } else { 10000 },
            );
        }
        if let Some(other) = reserve {
            if other.value > team.value {
                team = other;
            }
        }
        // Revisit genuinely unresolved borderline cases with the
        // improved gap. A smaller gap can force new equalities.
        if !ten_percent && upper > i64::from(team.value) {
            if close {
                if !bundled_search(c, &mut team, &margin, bound, &heavy, 128, 390000) {
                    // Recompute the fringe after the last improvement. The
                    // original list may have used a much looser dual gap.
                    let mut fresh = fringe(&team, &margin, bound);
                    shrink(c, &team, &mut fresh);
                    if !fresh.is_empty() {
                        rerank(c, &team, &margin, lambda, &heavy, &mut fresh);
                        fresh.truncate(128);
                        optimize(c, &mut team, fresh, 470000);
                    }
                }
            } else if !tail {
                // The first core was ordered by dual slack. Reprice pairs
                // against the actual team to recover hidden joint moves.
                rerank(c, &team, &margin, lambda, &heavy, &mut ids);
                ids.truncate(64);
                optimize(c, &mut team, ids, 5400);
            }
        }
        // In the inexpensive mode the best membership can disagree
        // with the pilot price. Project its current gap again, then
        // bound each possible change using all remaining edges.
        if !ten_percent && !close && upper > i64::from(team.value) {
            let mut residual = fringe(&team, &margin, bound);
            if residual.len() <= 335 {
                shrink(c, &team, &mut residual);
                if !residual.is_empty() {
                    let mut old = residual.clone();
                    old.truncate(112);
                    let done = optimize(c, &mut team, old, 24_000);
                    if done && residual.len() <= 112 {
                        return (team, true);
                    }
                    let complete = residual.len() <= 128;
                    residual.truncate(128);
                    if optimize(c, &mut team, residual, 65_000) && complete {
                        return (team, true);
                    }
                }
            }
        }
        // Project broad unresolved intervals onto the 128 variables
        // with the smallest conditional losses after repricing. In a
        // wide core this step is local and cannot certify termination.
        if !ten_percent && upper > i64::from(team.value) {
            let mut free = fringe(&team, &margin, bound);
            if free.len() > 110 || close {
                if free.len() <= 440 && (free.len() > 335 || close) {
                    shrink(c, &team, &mut free);
                }
                if !free.is_empty() {
                    rerank(c, &team, &margin, lambda, &heavy, &mut free);
                    free.truncate(128);
                    optimize(c, &mut team, free, if close { 310_000 } else { 80_000 });
                }
            }
        }
        (team, false)
    }
}
