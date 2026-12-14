use anyhow::Result;
use serde_json::{Map, Value};
use tig_challenges::knapsack::{Challenge, Solution};

// Independent switches let either track retain the previous search.
const POLISH_T4: bool = true;
const POLISH_T5: bool = true;

pub fn solve(
    challenge: &Challenge,
    save: &dyn Fn(&Solution) -> Result<()>,
    _hp: &Option<Map<String, Value>>,
) -> Result<()> {
    save(&communities::solve(challenge, false))
}

// The 5k instances have dense, high-value communities joined by many weaker
// edges. Keep every edge in the true objective. Only the *proposal* treats
// the edges to other communities as linear terms.
pub(super) mod communities {
    use super::{Challenge, Solution};
    use std::cmp::Reverse;

    const MAX: usize = 32;
    const BAND: usize = 224;
    const WIDTH: usize = 2 * BAND + 1;
    const INVALID: i32 = i32::MIN / 4;

    #[derive(Clone)]
    struct Team {
        taken: Vec<bool>,
        marginal: Vec<i32>,
        value: i64,
        weight: usize,
    }

    impl Team {
        // The DP changes disjoint items. For a batch of insertions
        // or removals, the average of the old and new marginal sums
        // counts the internal pair terms exactly once.
        fn change_batch<const ADD: bool>(&mut self, ch: &Challenge, ids: &[usize]) {
            let mut batches = ids.chunks_exact(4);
            let n = self.marginal.len();
            let q = &ch.interaction_values;
            for batch in &mut batches {
                let before: i64 = batch.iter().map(|&i| i64::from(self.marginal[i])).sum();
                let a = &q[batch[0]][..n];
                let b = &q[batch[1]][..n];
                let c = &q[batch[2]][..n];
                let d = &q[batch[3]][..n];
                for j in 0..n {
                    let value = (a[j] + b[j]) + (c[j] + d[j]);
                    if ADD {
                        self.marginal[j] += value;
                    } else {
                        self.marginal[j] -= value;
                    }
                }
                let after: i64 = batch.iter().map(|&i| i64::from(self.marginal[i])).sum();
                let weight: usize = batch.iter().map(|&i| ch.weights[i] as usize).sum();
                let change = (before + after) / 2;
                self.value += if ADD { change } else { -change };
                if ADD {
                    self.weight += weight;
                } else {
                    self.weight -= weight;
                }
                for &i in batch {
                    self.taken[i] = ADD;
                }
            }
            for &i in batches.remainder() {
                self.toggle(ch, i);
            }
        }

        fn toggle(&mut self, ch: &Challenge, i: usize) {
            let row = &ch.interaction_values[i];
            if self.taken[i] {
                self.value -= self.marginal[i] as i64;
                self.weight -= ch.weights[i] as usize;
                for (v, &q) in self.marginal.iter_mut().zip(row) {
                    *v -= q;
                }
            } else {
                self.value += self.marginal[i] as i64;
                self.weight += ch.weights[i] as usize;
                for (v, &q) in self.marginal.iter_mut().zip(row) {
                    *v += q;
                }
            }
            self.taken[i] = !self.taken[i];
        }
    }

    fn root(parent: &mut [usize], mut i: usize) -> usize {
        while parent[i] != i {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        i
    }

    // Add the 16 pair rewards to both endpoints and emit the strong
    // connections. Saturation at 127 preserves the threshold test.
    #[cfg(target_arch = "x86_64")]
    #[inline]
    fn pair_block(input: &[i32; 16], dest: &mut [u16; 16], own: &mut [u16; 16]) -> u32 {
        use std::arch::x86_64::*;
        // SAFETY: the four unaligned loads fit in input and the two
        // destination vectors fit in each of the disjoint sum arrays.
        // Matrix entries are Jaccard scores in 0..=1000.
        unsafe {
            let p = input.as_ptr() as *const __m128i;
            let lo = _mm_packs_epi32(_mm_loadu_si128(p), _mm_loadu_si128(p.add(1)));
            let hi = _mm_packs_epi32(_mm_loadu_si128(p.add(2)), _mm_loadu_si128(p.add(3)));
            for (k, v) in [lo, hi].into_iter().enumerate() {
                let d = (dest.as_mut_ptr() as *mut __m128i).add(k);
                let o = (own.as_mut_ptr() as *mut __m128i).add(k);
                _mm_storeu_si128(d, _mm_adds_epu16(_mm_loadu_si128(d), v));
                _mm_storeu_si128(o, _mm_adds_epu16(_mm_loadu_si128(o), v));
            }
            let test = _mm_cmpgt_epi8(_mm_packs_epi16(lo, hi), _mm_set1_epi8(44));
            _mm_movemask_epi8(test) as u32
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    #[inline]
    fn pair_block(input: &[i32; 16], dest: &mut [u16; 16], own: &mut [u16; 16]) -> u32 {
        let mut bits = 0;
        for (j, &q) in input.iter().enumerate() {
            dest[j] = dest[j].saturating_add(q as u16);
            own[j] = own[j].saturating_add(q as u16);
            bits |= ((q >= 45) as u32) << j;
        }
        bits
    }

    // The challenge matrix is symmetric, with a zero diagonal. Account
    // for each pair once, accumulating both endpoints. The column sums
    // take 10 kB. A saturated column or lane marks a row for exact
    // recomputation. Nonnegative scores preclude cancellation.
    fn triangle(ch: &Challenge, edges: &mut Vec<(u16, u16, u16)>) -> Vec<(usize, f32)> {
        let mut sums = vec![0u16; ch.num_items];
        for (i, row) in ch.interaction_values.iter().enumerate() {
            let end = i / 16 * 16;
            let mut own = [0u16; 16];
            for (k, (block, col)) in row[..end]
                .chunks_exact(16)
                .zip(sums[..end].chunks_exact_mut(16))
                .enumerate()
            {
                let input: &[i32; 16] = block.try_into().unwrap();
                let dest: &mut [u16; 16] = col.try_into().unwrap();
                let mut bits = pair_block(input, dest, &mut own);
                while bits != 0 {
                    let b = bits.trailing_zeros() as usize;
                    edges.push((input[b] as u16, i as u16, (16 * k + b) as u16));
                    bits &= bits - 1;
                }
            }
            let mut degree = own.iter().map(|&v| i32::from(v)).sum::<i32>();
            for j in end..i {
                degree += row[j];
                sums[j] = sums[j].saturating_add(row[j] as u16);
                if row[j] >= 45 {
                    edges.push((row[j] as u16, i as u16, j as u16));
                }
            }
            sums[i] = degree.min(i32::from(u16::MAX)) as u16;
        }
        sums.into_iter()
            .enumerate()
            .map(|(i, x)| {
                let total = if x == u16::MAX {
                    ch.interaction_values[i].iter().sum::<i32>()
                } else {
                    i32::from(x)
                };
                (
                    i,
                    (total + ch.values[i] as i32) as f32 / ch.weights[i] as f32,
                )
            })
            .collect()
    }

    // Also collect the row sums for the challenge's greedy start. A strong
    // edge gets priority over a weak bridge when a component reaches MAX.
    fn partition(ch: &Challenge, fast_scan: bool, lower: bool) -> (Vec<Vec<usize>>, Vec<usize>) {
        let n = ch.num_items;
        let mut edges = Vec::with_capacity(n * 10);
        let mut order = if lower {
            triangle(ch, &mut edges)
        } else {
            Vec::with_capacity(n)
        };
        if !lower {
            for (i, row) in ch.interaction_values.iter().enumerate() {
                let degree = row.iter().sum::<i32>() + ch.values[i] as i32;
                order.push((i, degree as f32 / ch.weights[i] as f32));
                // Nonnegative Jaccard entries permit a vectorizable rejection
                // of entire sparse runs. Emit the surviving edges in row order.
                let mut scan = |offset: usize, run: &[i32]| {
                    for (j, &q) in run.iter().enumerate() {
                        if q >= 45 {
                            edges.push((q as u16, i as u16, (j + offset) as u16));
                        }
                    }
                };
                if fast_scan {
                    let whole = i - i % 32;
                    for (k, run) in row[..whole].chunks_exact(32).enumerate() {
                        if run.iter().fold(0, |bits, &v| bits | v) >= 45 {
                            scan(32 * k, run);
                        }
                    }
                    scan(whole, &row[whole..i]);
                } else {
                    scan(0, &row[..i]);
                }
            }
        }
        edges.sort_unstable_by_key(|e| Reverse(e.0));
        let mut parent: Vec<_> = (0..n).collect();
        let mut size = vec![1usize; n];
        for (_, i, j) in edges {
            let mut a = root(&mut parent, i as usize);
            let mut b = root(&mut parent, j as usize);
            if a != b && size[a] + size[b] <= MAX {
                if size[a] < size[b] {
                    (a, b) = (b, a);
                }
                parent[b] = a;
                size[a] += size[b];
            }
        }
        let mut groups = vec![Vec::new(); n];
        for i in 0..n {
            groups[root(&mut parent, i)].push(i);
        }
        groups.retain(|g| !g.is_empty());
        order.sort_by(|a, b| b.1.total_cmp(&a.1));
        (groups, order.into_iter().map(|e| e.0).collect())
    }

    // Match the challenge's tabu start and its tie order. The minimum
    // removable marginal by weight is a safe bound for nonnegative edges.
    fn tabu_seed(ch: &Challenge, order: Vec<usize>, grouped: bool) -> Team {
        let n = ch.num_items;
        let cap = ch.max_weight as usize;
        let mut s = Team {
            taken: vec![false; n],
            marginal: ch.values.iter().map(|&v| v as i32).collect(),
            value: 0,
            weight: 0,
        };
        let mut inside = Vec::new();
        let mut outside = Vec::new();
        for i in order {
            if s.weight + ch.weights[i] as usize <= cap {
                if grouped {
                    s.taken[i] = true;
                    s.weight += ch.weights[i] as usize;
                } else {
                    s.toggle(ch, i);
                }
                inside.push(i);
            } else {
                outside.push(i);
            }
        }
        if grouped {
            // The initial choice depends only on order and weight. Accumulate
            // four selected rows at once, preserving tabu tie order. The sum
            // of selected marginals charges each internal edge twice.
            let q = &ch.interaction_values;
            let mut batches = inside.chunks_exact(4);
            for ids in &mut batches {
                let (a, b, c, d) = (
                    &q[ids[0]][..n],
                    &q[ids[1]][..n],
                    &q[ids[2]][..n],
                    &q[ids[3]][..n],
                );
                for j in 0..n {
                    s.marginal[j] += (a[j] + b[j]) + (c[j] + d[j]);
                }
            }
            for &i in batches.remainder() {
                for (v, &x) in s.marginal.iter_mut().zip(&q[i]) {
                    *v += x;
                }
            }
            s.value = inside
                .iter()
                .map(|&i| i64::from(s.marginal[i]) + i64::from(ch.values[i]))
                .sum::<i64>()
                / 2;
        }
        let mut until = vec![0usize; n];
        for step in 0..100 {
            let mut minimum = [(i32::MAX, usize::MAX); 11];
            for (pos, &i) in inside.iter().enumerate() {
                if until[i] <= step {
                    let w = ch.weights[i] as usize;
                    minimum[w] = minimum[w].min((s.marginal[i], pos));
                }
            }
            for w in (0..10).rev() {
                minimum[w] = minimum[w].min(minimum[w + 1]);
            }
            let mut best = (0, 0, 0);
            for (pos, &i) in outside.iter().enumerate() {
                if until[i] > step {
                    continue;
                }
                let req = (ch.weights[i] as usize).saturating_sub(cap - s.weight);
                let (loss, cheap) = minimum[req];
                if s.marginal[i] - best.0 <= loss {
                    continue;
                }
                let row = &ch.interaction_values[i];
                if row[inside[cheap]] == 0 {
                    best = (s.marginal[i] - loss, pos, cheap);
                    continue;
                }
                for (p, &j) in inside.iter().enumerate() {
                    if until[j] <= step && ch.weights[j] as usize >= req {
                        let delta = s.marginal[i] - s.marginal[j] - row[j];
                        if delta > best.0 {
                            best = (delta, pos, p);
                        }
                    }
                }
            }
            if best.0 <= 0 {
                break;
            }
            let i = outside.swap_remove(best.1);
            let j = inside.swap_remove(best.2);
            inside.push(i);
            outside.push(j);
            until[i] = step + 3;
            until[j] = step + 3;
            s.toggle(ch, j);
            s.toggle(ch, i);
        }
        s
    }

    #[derive(Clone, Copy)]
    struct OptionSet {
        score: i32,
        weight: usize,
        mask: u32,
    }

    impl OptionSet {
        fn reduced(self, price: i32) -> i32 {
            self.score - price * self.weight as i32
        }
    }

    struct Block {
        ids: Vec<usize>,
        edges: Vec<[i32; MAX]>,
        weights: [usize; MAX],
        field: [i32; MAX],
        row_sums: [i32; MAX],
        local: [i32; MAX],
        members: u32,
        options: Vec<OptionSet>,
        slot: Vec<usize>,
        current: OptionSet,
        nodes: usize,
        peak: i32,
    }

    impl Block {
        fn new(ch: &Challenge, ids: Vec<usize>) -> Self {
            let mut weights = [0; MAX];
            let mut edges = vec![[0; MAX]; ids.len()];
            for (i, &a) in ids.iter().enumerate() {
                weights[i] = ch.weights[a] as usize;
                for (j, &b) in ids.iter().enumerate() {
                    edges[i][j] = ch.interaction_values[a][b];
                }
            }
            let mut row_sums = [0; MAX];
            for (sum, row) in row_sums.iter_mut().zip(&edges) {
                *sum = row.iter().sum();
            }
            Self {
                edges,
                weights,
                ids,
                row_sums,
                local: [0; MAX],
                members: 0,
                field: [0; MAX],
                slot: vec![usize::MAX; 1 + weights.iter().sum::<usize>()],
                options: Vec::with_capacity(MAX + 4),
                current: OptionSet {
                    weight: 0,
                    score: 0,
                    mask: 0,
                },
                nodes: 0,
                peak: INVALID,
            }
        }

        fn offer(&mut self, item: OptionSet) {
            let pos = self.slot[item.weight];
            if pos == usize::MAX {
                self.slot[item.weight] = self.options.len();
                self.options.push(item);
            } else if self.options[pos].score < item.score {
                self.options[pos] = item;
            }
        }

        // The full-to-empty peeling chain brackets the capacity price even
        // when a previous team is a long way from a good solution.
        fn prepare(&mut self, s: &Team, bias: i32, reuse: bool) {
            self.slot.fill(usize::MAX);
            self.options.clear();
            let m = self.ids.len();
            let mut gains = [0; MAX];
            let mut all = OptionSet {
                weight: 0,
                score: 0,
                mask: 0,
            };
            let mut old = all;
            if reuse {
                // A change elsewhere in the team changes the external
                // field, but does not change this block's internal sums.
                let mut mask = 0u32;
                for (i, &id) in self.ids.iter().enumerate() {
                    mask |= (s.taken[id] as u32) << i;
                }
                let mut diff = self.members ^ mask;
                while diff != 0 {
                    let i = diff.trailing_zeros() as usize;
                    diff &= diff - 1;
                    let row = &self.edges[i];
                    if mask & (1 << i) == 0 {
                        for j in 0..MAX {
                            self.local[j] -= row[j];
                        }
                    } else {
                        for j in 0..MAX {
                            self.local[j] += row[j];
                        }
                    }
                }
                self.members = mask;
            }
            for (i, &a) in self.ids.iter().enumerate() {
                let mut external = s.marginal[a] + bias;
                let mut full = 0;
                if reuse {
                    external -= self.local[i];
                    full = self.row_sums[i];
                } else {
                    for (j, &b) in self.ids.iter().enumerate() {
                        let q = self.edges[i][j];
                        if s.taken[b] {
                            external -= q;
                        }
                        full += q;
                    }
                }
                self.field[i] = external;
                gains[i] = external + full;
                all.weight += self.weights[i];
                all.score += external + gains[i];
                all.mask |= 1 << i;
                if s.taken[a] {
                    old.weight += self.weights[i];
                    old.score += external + s.marginal[a] + bias;
                    old.mask |= 1 << i;
                }
            }
            old.score /= 2;
            all.score /= 2;
            self.current = old;
            self.offer(old);
            self.offer(all);
            while all.mask != 0 {
                let mut left = all.mask;
                let mut worst = left.trailing_zeros() as usize;
                while left != 0 {
                    let i = left.trailing_zeros() as usize;
                    left &= left - 1;
                    if gains[i] * (self.weights[worst] as i32)
                        < gains[worst] * (self.weights[i] as i32)
                    {
                        worst = i;
                    }
                }
                all.mask ^= 1 << worst;
                all.weight -= self.weights[worst];
                all.score -= gains[worst];
                self.offer(all);
                for (gain, &q) in gains[..m].iter_mut().zip(&self.edges[worst]) {
                    *gain -= q;
                }
            }
        }

        // Collapse an initial chain of forced branches without copying
        // two balance arrays per node. Precompute no optional branch.
        // Only the outermost call uses this helper. The next prepare()
        // rebuilds field, so no reverse pass on these forced rows is needed.
        fn forced_prefix(
            &mut self,
            mut left: u32,
            mut fixed: OptionSet,
            price: i32,
            margin: i32,
            mut balance: [i32; MAX],
        ) {
            let mut rejected = 0;
            while self.nodes != 0 && !left.is_power_of_two() && left != 0 {
                let mut upper = fixed.reduced(price) * 2;
                let mut pivot = 0;
                let mut decisive = 0i32;
                let mut scan = left;
                while scan != 0 {
                    let i = scan.trailing_zeros() as usize;
                    scan &= scan - 1;
                    let g = balance[i];
                    upper += g.max(0);
                    if g.abs() >= decisive.abs() {
                        pivot = i;
                        decisive = g;
                    }
                }
                let threshold = 2 * (self.peak - margin);
                if upper < threshold || upper - decisive.abs() >= threshold {
                    break;
                }
                self.nodes -= 1;
                rejected += 1;
                left ^= 1 << pivot;
                let row = &self.edges[pivot];
                if decisive < 0 {
                    for j in 0..MAX {
                        balance[j] -= row[j];
                    }
                } else {
                    fixed.score += self.field[pivot];
                    fixed.weight += self.weights[pivot];
                    fixed.mask |= 1 << pivot;
                    for j in 0..MAX {
                        balance[j] += row[j];
                        self.field[j] += row[j];
                    }
                }
            }
            self.explore::<true>(left, fixed, price, margin, &balance);
            self.nodes = self.nodes.saturating_sub(rejected);
        }

        // Each undecided internal edge contributes half to each endpoint.
        // The sum of positive endpoint scores upper-bounds the remaining
        // reduced gain. Keep several competing weights near the maximum.
        fn explore<const PRUNE: bool>(
            &mut self,
            left: u32,
            fixed: OptionSet,
            price: i32,
            margin: i32,
            balance: &[i32; MAX],
        ) {
            if self.nodes == 0 {
                return;
            }
            self.nodes -= 1;
            if left == 0 {
                self.peak = self.peak.max(fixed.reduced(price));
                self.offer(fixed);
                return;
            }
            let mut upper = fixed.reduced(price) * 2;
            let mut pivot = 0;
            let mut decisive = 0i32;
            let mut todo = left;
            while todo != 0 {
                let i = todo.trailing_zeros() as usize;
                todo &= todo - 1;
                let g = balance[i];
                upper += g.max(0);
                if g.abs() >= decisive.abs() {
                    pivot = i;
                    decisive = g;
                }
            }
            if upper < 2 * (self.peak - margin) {
                return;
            }
            let rest = left ^ (1 << pivot);
            let added = OptionSet {
                weight: fixed.weight + self.weights[pivot],
                score: fixed.score + self.field[pivot],
                mask: fixed.mask | (1 << pivot),
            };
            // Forcing the sign opposite to the current upper bound
            // costs at least |decisive|. A skipped nonleaf would have
            // consumed exactly one search node in the original order.
            let forced = PRUNE && rest != 0 && upper - decisive.abs() < 2 * (self.peak - margin);
            let mut skip = [0; MAX];
            let mut take = [0; MAX];
            let edge = &self.edges[pivot];
            if !forced || decisive < 0 {
                for i in 0..MAX {
                    skip[i] = balance[i] - edge[i];
                }
            }
            if !forced || decisive >= 0 {
                for i in 0..MAX {
                    take[i] = balance[i] + edge[i];
                }
            }
            if decisive < 0 {
                self.explore::<PRUNE>(rest, fixed, price, margin, &skip);
                if forced {
                    self.nodes = self.nodes.saturating_sub(1);
                    return;
                }
            }
            for (h, &q) in self.field.iter_mut().zip(&self.edges[pivot]) {
                *h += q;
            }
            self.explore::<PRUNE>(rest, added, price, margin, &take);
            for (h, &q) in self.field.iter_mut().zip(&self.edges[pivot]) {
                *h -= q;
            }
            if decisive >= 0 {
                if forced {
                    self.nodes = self.nodes.saturating_sub(1);
                } else {
                    self.explore::<PRUNE>(rest, fixed, price, margin, &skip);
                }
            }
        }

        fn favorite(&self, price: i32) -> OptionSet {
            let mut best = self.options[0];
            let mut value = best.reduced(price);
            for &option in &self.options[1..] {
                let new = option.reduced(price);
                if new > value {
                    value = new;
                    best = option;
                }
            }
            best
        }
    }

    fn price_at_capacity(blocks: &[Block], capacity: usize) -> i32 {
        let mut lo = 0;
        let mut hi = 32_000;
        while hi > lo + 1 {
            let mid = (hi + lo) / 2;
            let weight: usize = blocks.iter().map(|b| b.favorite(mid).weight).sum();
            if weight > capacity {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        hi
    }

    // After a small change the crossing price often moves only a few
    // integer ticks. Monotonicity lets us bracket it around the last cut.
    fn reprice(blocks: &[Block], capacity: usize, hint: i32) -> i32 {
        if hint <= 0 {
            return price_at_capacity(blocks, capacity);
        }
        let heavy = |p| blocks.iter().map(|b| b.favorite(p).weight).sum::<usize>() > capacity;
        let mut lo = 0;
        let mut hi = 32_000;
        if heavy(hint) {
            lo = hint;
            for step in [1, 4, 16, 64, 256] {
                let t = hint + step;
                if t >= hi {
                    break;
                }
                if !heavy(t) {
                    hi = t;
                    break;
                }
                lo = t;
            }
        } else {
            hi = hint;
            for step in [1, 4, 16, 64, 256] {
                let t = hint - step;
                if t <= lo {
                    break;
                }
                if heavy(t) {
                    lo = t;
                    break;
                }
                hi = t;
            }
        }
        while hi > lo + 1 {
            let mid = (hi + lo) / 2;
            if heavy(mid) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        hi
    }

    struct Search {
        large_budget: bool,
        price: i32,
        blocks: Vec<Block>,
        path: Vec<[u32; WIDTH]>,
        rng: u64,
        polish: bool,
        settled: Vec<(bool, Vec<bool>)>,
    }

    impl Search {
        fn random(&mut self) -> u32 {
            self.rng ^= self.rng << 13;
            self.rng ^= self.rng >> 7;
            self.rng ^= self.rng << 17;
            (self.rng >> 32) as u32
        }

        fn frontiers(&mut self, s: &Team, cap: usize, noise: i32, deep: bool) -> (i32, i32) {
            for i in 0..self.blocks.len() {
                let bias = if noise == 0 {
                    0
                } else {
                    (self.random() % (2 * noise + 1) as u32) as i32 - noise
                };
                self.blocks[i].prepare(s, bias, self.large_budget);
            }
            let price = if self.large_budget {
                reprice(&self.blocks, cap, self.price)
            } else {
                price_at_capacity(&self.blocks, cap)
            };
            let margin = if deep { 650 } else { 360 };
            let mut work = if deep { 260_000 } else { 120_000 };
            for b in &mut self.blocks {
                if work == 0 || b.ids.len() < 2 {
                    continue;
                }
                b.nodes = work.min(if deep { 4096 } else { 1536 });
                let before = b.nodes;
                b.peak = b.favorite(price).reduced(price);
                let mask = u32::MAX >> (MAX - b.ids.len());
                let mut balance = [0; MAX];
                for (i, row) in b.edges.iter().enumerate() {
                    let degree = if self.large_budget {
                        b.row_sums[i]
                    } else {
                        row.iter().sum::<i32>()
                    };
                    balance[i] = (b.field[i] - price * b.weights[i] as i32) * 2 + degree;
                }
                let empty = OptionSet {
                    weight: 0,
                    score: 0,
                    mask: 0,
                };
                if self.large_budget {
                    b.forced_prefix(mask, empty, price, margin, balance);
                } else {
                    b.explore::<false>(mask, empty, price, margin, &balance);
                }
                work -= before - b.nodes;
            }
            self.price = if self.large_budget {
                reprice(&self.blocks, cap, price)
            } else {
                price_at_capacity(&self.blocks, cap)
            };
            (self.price, margin)
        }

        // Multi-choice knapsack tracks changes around the current team's
        // weight. The zero-change option keeps a feasible path in the band.
        fn propose(&mut self, ch: &Challenge, s: &mut Team, noise: i32, deep: bool) -> bool {
            let cap = ch.max_weight as usize;
            let slack = cap - s.weight;
            let (price, margin) = self.frontiers(s, cap, noise, deep);
            let mut dp = [INVALID; WIDTH];
            dp[BAND] = 0;
            let mut active = Vec::with_capacity(self.blocks.len());
            let (mut low, mut high) = if self.large_budget {
                (BAND, BAND + 1)
            } else {
                (0, WIDTH)
            };
            for (index, b) in self.blocks.iter().enumerate() {
                let old = b.current;
                let floor = b.favorite(price).reduced(price) - margin;
                let mut next = dp;
                let (mut first, mut end) = (low, high);
                let path = &mut self.path[index];
                let mut changed = false;
                for &option in &b.options {
                    if option.mask == old.mask || option.reduced(price) < floor {
                        continue;
                    }
                    let up = option.weight.saturating_sub(old.weight);
                    let down = old.weight.saturating_sub(option.weight);
                    let delta = option.score - old.score;
                    if !changed {
                        path.fill(old.mask);
                        changed = true;
                    }
                    let from = down.max(low);
                    let until = (WIDTH - up).min(high);
                    if from >= until {
                        continue;
                    }
                    first = first.min(from + up - down);
                    end = end.max(until + up - down);
                    for j in from..until {
                        if dp[j] != INVALID {
                            let dest = j + up - down;
                            let score = dp[j] + delta;
                            if next[dest] < score {
                                next[dest] = score;
                                path[dest] = option.mask;
                            }
                        }
                    }
                }
                if changed {
                    active.push(index);
                    low = first;
                    high = end;
                    dp = next;
                }
            }
            let mut pos = BAND;
            for j in 0..=(BAND + slack).min(WIDTH - 1) {
                if dp[j] > dp[pos] {
                    pos = j;
                }
            }
            if dp[pos] <= 0 {
                return false;
            }
            let mut add = Vec::new();
            let mut drop = Vec::new();
            for &index in active.iter().rev() {
                let b = &self.blocks[index];
                let mask = self.path[index][pos];
                let mut diff = mask ^ b.current.mask;
                let mut before = pos + b.current.weight;
                while diff != 0 {
                    let j = diff.trailing_zeros() as usize;
                    diff &= diff - 1;
                    if !self.large_budget {
                        s.toggle(ch, b.ids[j]);
                    } else if mask & (1 << j) == 0 {
                        drop.push(b.ids[j]);
                    } else {
                        add.push(b.ids[j]);
                    }
                }
                let mut used = mask;
                while used != 0 {
                    before -= b.weights[used.trailing_zeros() as usize];
                    used &= used - 1;
                }
                pos = before;
            }
            if self.large_budget {
                s.change_batch::<false>(ch, &drop);
                s.change_batch::<true>(ch, &add);
            }
            true
        }

        fn refine(&mut self, ch: &Challenge, s: &mut Team, rounds: usize, deep: bool) {
            let mut trial = s.clone();
            for _ in 0..rounds {
                // Zero-bias proposals consume no randomness and only depend
                // on the current team and depth. Match exact membership.
                if self.polish
                    && self
                        .settled
                        .iter()
                        .any(|(d, taken)| *d == deep && taken == &s.taken)
                {
                    break;
                }
                if !self.propose(ch, &mut trial, 0, deep) || trial.value <= s.value {
                    if self.polish {
                        self.settled.push((deep, s.taken.clone()));
                    }
                    break;
                }
                s.clone_from(&trial);
            }
        }
    }

    pub(crate) fn solve(ch: &Challenge, large_budget: bool) -> Solution {
        let polish = if large_budget {
            super::POLISH_T5
        } else {
            super::POLISH_T4
        };
        let (groups, order) = partition(ch, polish, large_budget);
        let mut best = tabu_seed(ch, order, large_budget);
        let reference = best.value.max(1);
        let mut search = Search {
            large_budget,
            price: 0,
            polish,
            settled: Vec::new(),
            rng: u64::from_le_bytes(ch.seed[..8].try_into().unwrap()) | 1,
            path: vec![[0; WIDTH]; groups.len()],
            blocks: groups.into_iter().map(|ids| Block::new(ch, ids)).collect(),
        };
        search.refine(ch, &mut best, 10, false);
        search.refine(ch, &mut best, 4, true);

        // Focus extra proposals on instances near the bundle median. This
        // estimate only controls work; the score always uses the true matrix.
        let target = if large_budget { 50_600 } else { 163_800 };
        let window = if large_budget { 1_600 } else { 6_400 };
        for pass in 0..6 {
            let quality = (best.value - reference) * 1_000_000 / reference;
            if pass > 0 && (quality - target).abs() > window {
                break;
            }
            let mut trial = best.clone();
            let strength = [80, 35, 150, 55, 240, 100][pass];
            if search.propose(ch, &mut trial, strength, false) {
                search.refine(ch, &mut trial, 6, true);
                if trial.value > best.value {
                    best = trial;
                }
            }
        }
        if search.polish {
            let quality = (best.value - reference) * 1_000_000 / reference;
            let center = if large_budget { 50_700 } else { 163_800 };
            let distance = (quality - center).abs();
            let radius = if large_budget { 1_500 } else { 5_600 };
            if distance <= radius {
                search.combine(ch, &mut best, distance <= radius / 2);
            }
        }
        if large_budget {
            let mut pool = super::super::track5::Pool::default();
            // An accepted exchange changes the reduced margins. Refresh
            // the shortlist once for this team, preserving the first gain.
            for _ in 0..2 {
                let quality = (best.value - reference) * 1_000_000 / reference;
                let distance = (quality - 50_600).abs();
                let flips = super::super::track5::residual(
                    &mut pool,
                    ch,
                    &best.taken,
                    &best.marginal,
                    search.blocks.iter().map(|b| b.ids.as_slice()),
                    (ch.max_weight as usize - best.weight) as i32,
                    search.price,
                    distance,
                );
                if flips.is_empty() {
                    break;
                }
                let mut trial = best.clone();
                for i in flips {
                    trial.toggle(ch, i);
                }
                if trial.weight <= ch.max_weight as usize && trial.value > best.value {
                    search.refine(ch, &mut trial, 3, true);
                    pool = super::super::track5::Pool::default();
                    best = trial;
                } else {
                    break;
                }
            }
            let quality = (best.value - reference) * 1_000_000 / reference;
            let flips = super::super::track5::coupled(
                &mut pool,
                ch,
                &best.taken,
                &best.marginal,
                search.blocks.iter().map(|b| b.ids.as_slice()),
                (ch.max_weight as usize - best.weight) as i32,
                search.price,
                (quality - 50_600).abs(),
            );
            if !flips.is_empty() {
                let mut trial = best.clone();
                for i in flips {
                    trial.toggle(ch, i);
                }
                if trial.weight <= ch.max_weight as usize && trial.value > best.value {
                    search.refine(ch, &mut trial, 3, true);
                    best = trial;
                }
            }
        }
        Solution {
            items: (0..ch.num_items).filter(|&i| best.taken[i]).collect(),
        }
    }

    // An exchange can flip any subset of one community. Its gain is
    // measured against an unchanged reference team. For two disjoint
    // exchanges the missing correction is exactly d_a' Q_ab d_b, where
    // each changed item's d is +1 on entry and -1 on removal.
    #[derive(Clone, Copy)]
    struct Exchange {
        block: usize,
        flip: u32,
        weight: i32,
        gain: i32,
        reduced: i32,
    }

    impl Exchange {
        fn interaction(&self, other: &Self, ch: &Challenge, blocks: &[Block]) -> i32 {
            let a = &blocks[self.block];
            let b = &blocks[other.block];
            let mut cross = 0;
            let mut left = self.flip;
            while left != 0 {
                let i = left.trailing_zeros() as usize;
                left &= left - 1;
                let row = &ch.interaction_values[a.ids[i]];
                let mut line = 0;
                let mut right = other.flip;
                while right != 0 {
                    let j = right.trailing_zeros() as usize;
                    right &= right - 1;
                    let q = row[b.ids[j]];
                    line += if b.current.mask & (1 << j) == 0 {
                        q
                    } else {
                        -q
                    };
                }
                cross += if a.current.mask & (1 << i) == 0 {
                    line
                } else {
                    -line
                };
            }
            cross
        }
    }

    const LIMIT: usize = 128;
    const HALF: usize = 84;
    const STATES: usize = 2 * HALF + 1;
    const KEEP: usize = 8;

    #[derive(Clone, Copy)]
    struct Path {
        picks: u128,
        gain: i32,
    }

    #[derive(Clone, Copy)]
    struct Beam([Path; KEEP]);

    impl Beam {
        #[inline]
        fn retain(&mut self, candidate: Path) {
            if self.0[KEEP - 1].gain >= candidate.gain {
                return;
            }
            let mut pos = KEEP - 1;
            while pos != 0 && candidate.gain > self.0[pos - 1].gain {
                self.0[pos] = self.0[pos - 1];
                pos -= 1;
            }
            self.0[pos] = candidate;
        }
    }

    impl Search {
        fn exchanges(&self, ch: &Challenge, s: &Team, price: i32, wide: bool) -> Vec<Exchange> {
            let mut moves: Vec<Exchange> = Vec::with_capacity(512);
            let mut local: Vec<Exchange> = Vec::with_capacity(48);
            for (block, b) in self.blocks.iter().enumerate() {
                local.clear();
                let old = b.current;
                let mut offer = |flip: u32, weight: i32, gain: i32| {
                    let reduced = gain - weight * price;
                    if flip != 0 && reduced >= -900 && weight.abs() <= HALF as i32 {
                        local.push(Exchange {
                            block,
                            flip,
                            weight,
                            gain,
                            reduced,
                        });
                    }
                };
                for &candidate in &b.options {
                    offer(
                        old.mask ^ candidate.mask,
                        candidate.weight as i32 - old.weight as i32,
                        candidate.score - old.score,
                    );
                }

                // The original frontier retains only one mask per weight.
                // Restore other one- and two-item choices, including swaps
                // that tie on weight but have different external neighbors.
                for (i, &a) in b.ids.iter().enumerate() {
                    let sign = if s.taken[a] { -1 } else { 1 };
                    let weight = sign * b.weights[i] as i32;
                    let gain = sign * s.marginal[a];
                    offer(1 << i, weight, gain);
                    if wide {
                        for (j, &d) in b.ids[..i].iter().enumerate() {
                            let t = if s.taken[d] { -1 } else { 1 };
                            offer(
                                (1 << i) | (1 << j),
                                weight + t * b.weights[j] as i32,
                                gain + t * (s.marginal[d] + sign * b.edges[i][j]),
                            );
                        }
                    }
                }
                local.sort_unstable_by_key(|x| (Reverse(x.reduced), x.flip));
                local.dedup_by_key(|x| x.flip);
                moves.extend(local.iter().take(if wide { 8 } else { 5 }).copied());
            }
            moves.sort_unstable_by_key(|x| (Reverse(x.reduced), x.block, x.flip));
            let limit = if wide { LIMIT } else { 80 };
            if wide && moves.len() > limit {
                // Admit a pair with strong positive coupling even if one
                // constituent would be excluded by its isolated value.
                moves.truncate(2 * LIMIT);
                let mut priority: Vec<_> = moves.iter().map(|m| m.reduced).collect();
                for (i, a) in moves.iter().enumerate() {
                    for (j, b) in moves[..i].iter().enumerate() {
                        if a.block != b.block {
                            let both = a.reduced + b.reduced + a.interaction(b, ch, &self.blocks);
                            priority[i] = priority[i].max(both);
                            priority[j] = priority[j].max(both);
                        }
                    }
                }
                let mut rank: Vec<usize> = (0..moves.len()).collect();
                rank.sort_unstable_by_key(|&i| (Reverse(priority[i]), i));
                moves = rank[..limit].iter().map(|&i| moves[i]).collect();
            } else {
                moves.truncate(limit);
            }
            moves.sort_unstable_by_key(|x| (x.block, Reverse(x.reduced), x.flip));
            moves
        }

        // Retain several paths per weight to avoid dropping a small early
        // loss that can be repaid by an interaction with a later block.
        // Never combine alternatives belonging to the same community.
        fn beam(
            moves: &[Exchange],
            cross: &[[i32; LIMIT]],
            adjacent: &[u128],
            slack: usize,
            reverse: bool,
        ) -> Path {
            let empty = Beam(
                [Path {
                    picks: 0,
                    gain: INVALID,
                }; KEEP],
            );
            let mut dp = vec![empty; STATES];
            let mut next = vec![empty; STATES];
            dp[HALF].0[0].gain = 0;
            let mut start = 0;
            while start < moves.len() {
                let idx = |j: usize| if reverse { moves.len() - 1 - j } else { j };
                let block = moves[idx(start)].block;
                next.copy_from_slice(&dp);
                while start < moves.len() && moves[idx(start)].block == block {
                    let i = idx(start);
                    let m = moves[i];
                    let up = m.weight.max(0) as usize;
                    let down = (-m.weight).max(0) as usize;
                    for pos in down..STATES - up {
                        let dest = &mut next[pos + up - down];
                        for &state in &dp[pos].0 {
                            if state.gain == INVALID {
                                break;
                            }
                            let mut gain = state.gain + m.gain;
                            let mut links = state.picks & adjacent[i];
                            while links != 0 {
                                gain += cross[i][links.trailing_zeros() as usize];
                                links &= links - 1;
                            }
                            dest.retain(Path {
                                gain,
                                picks: state.picks | (1u128 << i),
                            });
                        }
                    }
                    start += 1;
                }
                (dp, next) = (next, dp);
            }
            dp[..=(HALF + slack).min(STATES - 1)]
                .iter()
                .map(|b| b.0[0])
                .max_by_key(|p| p.gain)
                .unwrap()
        }

        fn combine(&mut self, ch: &Challenge, best: &mut Team, wide: bool) {
            let cap = ch.max_weight as usize;
            let rounds = if wide { 3 } else { 1 };
            for _ in 0..rounds {
                let (price, _) = self.frontiers(best, cap, 0, true);
                let moves = self.exchanges(ch, best, price, wide);
                if moves.is_empty() {
                    break;
                }
                let mut cross = vec![[0; LIMIT]; moves.len()];
                let mut adjacent = vec![0u128; moves.len()];
                for (i, a) in moves.iter().enumerate() {
                    for (j, b) in moves[..i].iter().enumerate() {
                        if a.block == b.block {
                            continue;
                        }
                        let q = a.interaction(b, ch, &self.blocks);
                        if q != 0 {
                            cross[i][j] = q;
                            cross[j][i] = q;
                            adjacent[i] |= 1u128 << j;
                            adjacent[j] |= 1u128 << i;
                        }
                    }
                }
                let slack = cap - best.weight;
                let mut path = Self::beam(&moves, &cross, &adjacent, slack, false);
                if wide {
                    let back = Self::beam(&moves, &cross, &adjacent, slack, true);
                    if back.gain > path.gain {
                        path = back;
                    }
                }
                if path.gain <= 0 {
                    break;
                }
                let mut trial = best.clone();
                while path.picks != 0 {
                    let m = moves[path.picks.trailing_zeros() as usize];
                    path.picks &= path.picks - 1;
                    let mut diff = m.flip;
                    while diff != 0 {
                        let j = diff.trailing_zeros() as usize;
                        diff &= diff - 1;
                        trial.toggle(ch, self.blocks[m.block].ids[j]);
                    }
                }
                if trial.weight > cap || trial.value <= best.value {
                    break;
                }
                *best = trial;
                self.refine(ch, best, 3, true);
            }
        }
    }
}
