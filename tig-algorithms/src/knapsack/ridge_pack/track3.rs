// T3 (1000,25): project weak interactions onto the current team,
// search the induced subproblem with all other choices fixed, then
// price the strong clusters against the improved team and repeat.
use anyhow::Result;
use serde_json::{Map, Value};
use tig_challenges::knapsack::{Challenge, Solution};

const SCALE: i64 = 256;

#[derive(Clone, Copy)]
struct Item {
    original: usize,
    weight: i64,
    credit: i64,
}

#[derive(Clone, Copy)]
struct Edge {
    a: u16,
    b: u16,
    total: i32,
    left: i32,
}

impl Edge {
    #[inline]
    fn split(self) -> (usize, usize, i64, i64) {
        (
            self.a as usize,
            self.b as usize,
            self.left as i64,
            (self.total - self.left) as i64,
        )
    }
}

// For each edge (a,b), assign left to a, and total-left to b.
// For any integral choice its value is exactly the sum of its credits
// minus the shares on the selected ends of edges crossing the cut.
// Nonnegative shares therefore give a linear upper bound at all times.
struct Problem {
    items: Vec<Item>,
    edges: Vec<Edge>,
    cap: i64,
    fixed: i64,
}

#[derive(Default)]
struct Search {
    chosen: Vec<usize>,
    best: Vec<usize>,
    value: i64,
}

struct Cut {
    upper: i64,
    price: i64,
    take: Vec<i8>,
    order: Vec<usize>,
}

impl Search {
    fn record(&mut self, p: &Problem, value: i64, included: impl Fn(usize) -> bool) {
        if value > self.value {
            self.value = value;
            self.best.clone_from(&self.chosen);
            for (i, item) in p.items.iter().enumerate() {
                if included(i) {
                    self.best.push(item.original);
                }
            }
        }
    }
}

impl Problem {
    // Coordinate minimization of sum(credit^2 / weight). Every transfer
    // also weakly decreases the Lagrangian upper bound for *every* price,
    // up to integer rounding. A truncated sweep still gives a valid bound.
    fn balance(&mut self, passes: usize) {
        let v = &mut self.items;
        for _ in 0..passes {
            let mut moved = false;
            for e in &mut self.edges {
                let (i, j, left, right) = e.split();
                let x = v[i];
                let y = v[j];
                let diff = y.credit * x.weight - x.credit * y.weight;
                if (diff >= 0 && right == 0) || (diff <= 0 && left == 0) {
                    continue;
                }
                let delta = (diff / (x.weight + y.weight)).clamp(-left, right);
                moved |= delta != 0;
                v[i].credit += delta;
                v[j].credit -= delta;
                e.left += delta as i32;
            }
            if !moved {
                break;
            }
        }
    }

    // Select the densest fractional prefix, then greedily fill slack.
    // The first item that does not fit supplies the shadow price.
    fn rank(&self) -> (Cut, i64) {
        let mut order: Vec<usize> = (0..self.items.len()).collect();
        order.sort_unstable_by(|&a, &b| {
            let x = self.items[a];
            let y = self.items[b];
            (y.credit * x.weight)
                .cmp(&(x.credit * y.weight))
                .then(a.cmp(&b))
        });
        let mut take = vec![0i8; self.items.len()];
        let mut remaining = self.cap;
        let mut value = self.fixed;
        let mut price = None;
        for &i in &order {
            let x = self.items[i];
            if x.weight <= remaining {
                remaining -= x.weight;
                take[i] = 1;
                value += x.credit;
            } else if price.is_none() {
                price = Some((x.credit + x.weight / 2) / x.weight);
            }
        }
        let price = price.unwrap_or(0);
        let mut upper = self.fixed + self.cap * price;
        for x in &self.items {
            upper += (x.credit - x.weight * price).max(0);
        }
        (
            Cut {
                upper,
                price,
                take,
                order,
            },
            value,
        )
    }

    fn cut(&self, s: &mut Search) -> Cut {
        let (cut, mut value) = self.rank();
        let take = &cut.take;
        for e in &self.edges {
            let (i, j, left, right) = e.split();
            if take[i] != take[j] {
                value -= if take[i] == 1 { left } else { right };
            }
        }
        s.record(self, value, |i| take[i] == 1);
        cut
    }

    // Eliminate fixed vertices, charging a crossing loss or transferring
    // the entire internal profit to the remaining endpoint. A parent
    // solution can be recovered from Search.chosen and the child choice.
    fn reduce(&self, s: &mut Search, pick: &[i8]) -> Option<Self> {
        let mut map = vec![0usize; self.items.len()];
        let mut items = Vec::new();
        let mut fixed = self.fixed;
        let mut cap = self.cap;
        for (i, &x) in self.items.iter().enumerate() {
            match pick[i] {
                -1 => {
                    map[i] = items.len();
                    items.push(x);
                }
                1 => {
                    s.chosen.push(x.original);
                    cap -= x.weight;
                    fixed += x.credit;
                }
                _ => {}
            }
        }
        if cap < 0 {
            return None;
        }
        let k = items.len();
        let mut edges = Vec::with_capacity((k * k / 10).min(self.edges.len()));
        for &e in &self.edges {
            let (i, j, left, right) = e.split();
            let a = pick[i];
            let b = pick[j];
            if a == -1 && b == -1 {
                edges.push(Edge {
                    a: map[i] as u16,
                    b: map[j] as u16,
                    ..e
                });
            } else if a == -1 {
                let gain = if b == 1 { right } else { -left };
                items[map[i]].credit += gain;
                if b == 1 {
                    fixed -= gain;
                }
            } else if b == -1 {
                let gain = if a == 1 { left } else { -right };
                items[map[j]].credit += gain;
                if a == 1 {
                    fixed -= gain;
                }
            } else if a != b {
                fixed -= if a == 1 { left } else { right };
            }
        }
        Some(Self {
            items,
            edges,
            cap,
            fixed,
        })
    }

    // Keep one partial assignment per exact weight. When endpoint i is
    // processed, debit all resolved edges to earlier vertices, for both
    // the skip and take transitions. Edges to the unvisited suffix retain
    // their fractional credit until the other end is reached. Thus the
    // ordering influences pruning, but every final score is exact.
    fn prefix_dp(&self, s: &mut Search, order: &[usize], price: i64) {
        let n = self.items.len();
        if n == 0 || n > 128 {
            return;
        }
        let cap = self.cap as usize;
        let mut pos = vec![0usize; n];
        for (p, &a) in order.iter().enumerate() {
            pos[a] = p;
        }
        let mut prev = vec![Vec::new(); n];
        for e in &self.edges {
            let (i, j, left, right) = e.split();
            if pos[i] < pos[j] {
                prev[j].push((1u128 << i, left, right));
            } else {
                prev[i].push((1u128 << j, right, left));
            }
        }
        let mut val = vec![i64::MIN; cap + 1];
        let mut bits = vec![0u128; cap + 1];
        val[0] = self.fixed;
        let mut end = 0usize;
        // Future crossing losses cannot be negative. Price the unvisited
        // suffix as a fractional knapsack and skip provably stale states.
        let mut suffix = self
            .items
            .iter()
            .map(|x| (x.credit - price * x.weight).max(0))
            .sum::<i64>();
        for &i in order {
            let a = self.items[i];
            let w = a.weight as usize;
            let mark = 1u128 << i;
            for j in (0..=end).rev() {
                let v = val[j];
                if v == i64::MIN {
                    continue;
                }
                if v + suffix + price * ((cap - j) as i64) < s.value + SCALE {
                    val[j] = i64::MIN;
                    continue;
                }
                let mask = bits[j];
                let mut skip = v;
                let mut add = v + a.credit;
                for &(bit, old, new) in &prev[i] {
                    if bit & mask != 0 {
                        skip -= old;
                    } else {
                        add -= new;
                    }
                }
                val[j] = skip;
                if j + w <= cap && add > val[j + w] {
                    val[j + w] = add;
                    bits[j + w] = mask | mark;
                }
            }
            suffix -= (a.credit - price * a.weight).max(0);
            end = (end + w).min(cap);
        }
        if let Some((j, &value)) = val.iter().enumerate().max_by_key(|&(_, v)| *v) {
            s.record(self, value, |i| bits[j] & (1u128 << i) != 0);
        }
    }

    // Visit strong neighbors consecutively in an alternate DP ordering.
    fn linked_order(&self, density: &[usize]) -> Vec<usize> {
        let n = self.items.len();
        let mut affinity = vec![0i64; n];
        let mut used = vec![false; n];
        let mut order = Vec::with_capacity(n);
        let mut adjacent = vec![Vec::new(); n];
        for e in &self.edges {
            let (i, j, left, right) = e.split();
            adjacent[i].push((j, left + right));
            adjacent[j].push((i, left + right));
        }
        for _ in 0..n {
            let mut best = -1;
            let mut next = 0;
            for &i in density {
                if !used[i] && affinity[i] > best {
                    next = i;
                    best = affinity[i];
                }
            }
            for a in &mut affinity {
                *a /= 4;
            }
            for &(j, q) in &adjacent[next] {
                affinity[j] += q;
            }
            used[next] = true;
            order.push(next);
        }
        order
    }
}
// For a given budget price the missing profit of a team consists of
// nonnegative unary penalties, the shares on its cut edges and unused
// capacity. If selecting i and rejecting j already costs more than the
// remaining gap, every improving team containing i must also contain j.
// Propagate these directed implications transitively. Mutual implications
// tie whole groups together, including groups with weak internal edges.
struct Implications<'a> {
    items: &'a [Item],
    price: i64,
    neighbors: Vec<Vec<(usize, i64, i64)>>,
    adjacent: Vec<u128>,
    on: Vec<u128>,
    off: Vec<u128>,
    preferred: u128,
    best: i64,
    solution: u128,
    work: usize,
    dp: Vec<i64>,
    dp_mask: Vec<u128>,
}

impl<'a> Implications<'a> {
    fn solve(p: &'a Problem, cut: &Cut, s: &mut Search, work: usize) -> bool {
        let n = p.items.len();
        let room = cut.upper - s.value - SCALE;
        if room < 0 {
            return true;
        }
        if n == 0 || n > 128 {
            return false;
        }
        let mut margin = [0i64; 128];
        let mut on: Vec<_> = (0..n).map(|i| 1u128 << i).collect();
        let mut adjacent = vec![0u128; n];
        let mut neighbors = vec![Vec::new(); n];
        let mut preferred = 0u128;
        for (i, x) in p.items.iter().enumerate() {
            margin[i] = x.credit - x.weight * cut.price;
            if cut.take[i] != 0 {
                preferred |= 1u128 << i;
            }
        }
        for &edge in &p.edges {
            let (i, j, a, b) = edge.split();
            if a + (-margin[i]).max(0) + margin[j].max(0) > room {
                on[i] |= 1u128 << j;
            }
            if b + (-margin[j]).max(0) + margin[i].max(0) > room {
                on[j] |= 1u128 << i;
            }
            adjacent[i] |= 1u128 << j;
            adjacent[j] |= 1u128 << i;
            neighbors[i].push((j, a, b));
            neighbors[j].push((i, b, a));
        }
        for i in 0..n {
            let mut frontier = on[i] & !(1u128 << i);
            let mut seen = on[i];
            while frontier != 0 {
                let j = frontier.trailing_zeros() as usize;
                frontier &= frontier - 1;
                frontier |= on[j] & !seen;
                seen |= on[j];
            }
            on[i] = seen;
        }
        let mut off = vec![0u128; n];
        for (i, &reachable) in on.iter().enumerate() {
            let mut r = reachable;
            while r != 0 {
                let j = r.trailing_zeros() as usize;
                off[j] |= 1u128 << i;
                r &= r - 1;
            }
        }
        let mut engine = Self {
            items: &p.items,
            price: cut.price,
            neighbors,
            adjacent,
            on,
            off,
            preferred,
            best: s.value,
            solution: 0,
            work,
            dp: Vec::new(),
            dp_mask: Vec::new(),
        };
        let free = u128::MAX >> (128 - n);
        engine.visit(free, 0, p.cap, cut.upper, &margin);
        if engine.best > s.value {
            s.record(p, engine.best, |i| engine.solution & (1u128 << i) != 0);
        }
        engine.work > 0
    }

    #[inline]
    fn offer(&mut self, score: i64, choice: u128) {
        if score > self.best {
            self.solution = choice;
            self.best = score;
        }
    }

    // The independent tail has no pair rewards left. Solve it in one
    // ordinary knapsack pass. Avoid branching on all its filler choices.
    fn linear_tail(&mut self, mut free: u128, choice: u128, cap: usize, base: i64, m: &[i64; 128]) {
        let cost = (cap + 1) * free.count_ones() as usize;
        if self.work < cost {
            self.work = 0;
            return;
        }
        self.work -= cost;
        self.dp.resize(cap + 1, 0);
        self.dp.fill(base);
        self.dp_mask.resize(cap + 1, 0);
        self.dp_mask.fill(choice);
        while free != 0 {
            let i = free.trailing_zeros() as usize;
            free &= free - 1;
            let w = self.items[i].weight as usize;
            let reward = m[i] + self.price * w as i64;
            for j in (w..=cap).rev() {
                let candidate = self.dp[j - w] + reward;
                if candidate > self.dp[j] {
                    self.dp[j] = candidate;
                    self.dp_mask[j] = self.dp_mask[j - w] | (1u128 << i);
                }
            }
        }
        self.offer(self.dp[cap], self.dp_mask[cap]);
    }

    // Only unresolved incident edges need updates. Losing a directed
    // share changes the target's unary penalty. Its common part can
    // immediately be deducted from the bound, even before branching.
    fn extend(
        &mut self,
        mut free: u128,
        choice: u128,
        mut cap: i64,
        mut bound: i64,
        margin: &[i64; 128],
        take: u128,
        skip: u128,
    ) {
        if take & skip != 0 || self.work == 0 {
            return;
        }
        let mut fixed = take | skip;
        let mut m = *margin;
        while fixed != 0 {
            let i = fixed.trailing_zeros() as usize;
            let bit = 1u128 << i;
            fixed &= fixed - 1;
            free &= !bit;
            let present = take & bit != 0;
            if present {
                cap -= self.items[i].weight;
                if cap < 0 {
                    return;
                }
                bound -= (-m[i]).max(0);
            } else {
                bound -= m[i].max(0);
            }
            if bound < self.best + SCALE {
                return;
            }
            if self.adjacent[i] & free == 0 {
                continue;
            }
            for &(j, outgoing, incoming) in &self.neighbors[i] {
                if free & (1u128 << j) == 0 {
                    continue;
                }
                if present {
                    bound -= (-m[j]).clamp(0, outgoing);
                    m[j] += outgoing;
                } else {
                    bound -= m[j].clamp(0, incoming);
                    m[j] -= incoming;
                }
            }
        }
        self.visit(free, choice | take, cap, bound, &m);
    }

    fn visit(&mut self, free: u128, choice: u128, cap: i64, bound: i64, m: &[i64; 128]) {
        let room = bound - self.best - SCALE;
        if room < 0 {
            return;
        }
        let cost = 32 + free.count_ones() as usize * 3;
        if self.work < cost {
            self.work = 0;
            return;
        }
        self.work -= cost;
        let mut take = 0u128;
        let mut skip = 0u128;
        let mut weight = 0i64;
        let mut positive = 0i64;
        let mut negative = 0i64;
        let mut pivot = 0usize;
        let mut priority = 0;
        let mut rest = free;
        while rest != 0 {
            let i = rest.trailing_zeros() as usize;
            rest &= rest - 1;
            let w = self.items[i].weight;
            weight += w;
            positive += m[i].max(0);
            negative += (-m[i]).max(0);
            if m[i] > room {
                take |= self.on[i] & free;
            }
            if -m[i] > room || w > cap {
                skip |= self.off[i] & free;
            }
            let deg = (self.adjacent[i] & free).count_ones();
            if deg != 0 {
                let linked = ((self.on[i] | self.off[i]) & free).count_ones();
                let rank = 2 * deg + 3 * linked;
                if rank > priority {
                    priority = rank;
                    pivot = i;
                }
            }
        }
        // The two extreme assignments have zero remaining cut loss.
        if weight <= cap {
            self.offer(
                bound - negative - self.price * (cap - weight),
                choice | free,
            );
            return;
        }
        let base = bound - positive - self.price * cap;
        self.offer(base, choice);
        if cap == 0 || bound < self.best + SCALE {
            return;
        }
        if take | skip != 0 {
            self.extend(free, choice, cap, bound, m, take, skip);
        } else if priority == 0 {
            self.linear_tail(free, choice, cap as usize, base, m);
        } else {
            let first = self.preferred & (1u128 << pivot) != 0;
            for present in [first, !first] {
                let (yes, no) = if present {
                    (self.on[pivot] & free, 0)
                } else {
                    (0, self.off[pivot] & free)
                };
                self.extend(free, choice, cap, bound, m, yes, no);
                if self.work == 0 || bound < self.best + SCALE {
                    break;
                }
            }
        }
    }
}

// All bounds are local to the induced problem. A complete traversal
// excludes improvements only while the outside assignments remain fixed.
fn settle(p: &Problem, cut: &Cut, s: &mut Search, work: usize, pass: usize) -> bool {
    let room = cut.upper - s.value - SCALE;
    if room < 0 {
        return true;
    }
    let mut pick = Vec::with_capacity(p.items.len());
    let mut free = 0;
    for x in &p.items {
        let m = x.credit - cut.price * x.weight;
        if m.abs() <= room {
            pick.push(-1i8);
            free += 1;
        } else {
            pick.push((m > 0) as i8);
        }
    }
    if free > 320 {
        return false;
    }
    if free >= 8 {
        // Condition on just one endpoint, as in Ridge Pack T1. Each
        // neighbor must either pay its unary penalty or lose the share
        // across this edge. Charges are disjoint for a single endpoint.
        let m: Vec<_> = p
            .items
            .iter()
            .map(|x| x.credit - x.weight * cut.price)
            .collect();
        let mut include: Vec<_> = m.iter().map(|&x| (-x).max(0)).collect();
        let mut exclude: Vec<_> = m.iter().map(|&x| x.max(0)).collect();
        for &e in &p.edges {
            let (i, j, left, right) = e.split();
            include[i] += (-m[j]).clamp(0, left);
            exclude[i] += m[j].clamp(0, right);
            include[j] += (-m[i]).clamp(0, right);
            exclude[j] += m[i].clamp(0, left);
        }
        for i in 0..pick.len() {
            if include[i] > room && exclude[i] > room {
                return true;
            }
            if pick[i] == -1 && (include[i] > room || exclude[i] > room) {
                pick[i] = (exclude[i] > room) as i8;
                free -= 1;
            }
        }
    }
    if free == p.items.len() || pass >= 4 {
        return Implications::solve(p, cut, s, work);
    }
    let saved = s.chosen.len();
    let subproblem = p.reduce(s, &pick);
    let done = if let Some(mut reduced) = subproblem {
        reduced.balance(5);
        let next = reduced.cut(s);
        if reduced.items.is_empty() || next.upper < s.value + SCALE {
            true
        } else {
            settle(&reduced, &next, s, work, pass + 1)
        }
    } else {
        true
    };
    s.chosen.truncate(saved);
    done
}

// Cache the linear marginal vector of the initial integral prefix.
// Its cost includes every selected pair twice, so one row pass supplies
// both the exact primal value and a reference for all later exchanges.
struct Anchor {
    selected: Vec<i8>,
    gain: Vec<i32>,
    value: i64,
}

impl Anchor {
    fn new(ch: &Challenge, selected: &[i8]) -> Self {
        let n = ch.num_items;
        let mut gain: Vec<_> = ch.values.iter().map(|&v| v as i32).collect();
        let chosen: Vec<_> = (0..n).filter(|&i| selected[i] == 1).collect();
        let q = &ch.interaction_values;
        let mut blocks = chosen.chunks_exact(4);
        for row in &mut blocks {
            let a = &q[row[0]][..n];
            let b = &q[row[1]][..n];
            let c = &q[row[2]][..n];
            let d = &q[row[3]][..n];
            for (i, g) in gain.iter_mut().enumerate() {
                *g += (a[i] + b[i]) + (c[i] + d[i]);
            }
        }
        for &i in blocks.remainder() {
            for (g, &x) in gain.iter_mut().zip(&q[i]) {
                *g += x;
            }
        }
        let value = chosen
            .iter()
            .map(|&i| gain[i] as i64 + ch.values[i] as i64)
            .sum::<i64>()
            * (SCALE / 2);
        Self {
            selected: selected.to_vec(),
            gain,
            value,
        }
    }

    fn reprice(&self, ch: &Challenge, present: impl Fn(usize) -> bool) -> Vec<i32> {
        let mut gain = self.gain.clone();
        for (i, &old) in self.selected.iter().enumerate() {
            let now = present(i);
            if now == (old == 1) {
                continue;
            }
            let row = &ch.interaction_values[i];
            if now {
                for (g, &x) in gain.iter_mut().zip(row) {
                    *g += x;
                }
            } else {
                for (g, &x) in gain.iter_mut().zip(row) {
                    *g -= x;
                }
            }
        }
        gain
    }
}

// Starting from a real team, account for all removals and additions.
// Fixed gain = old gain + signed marginals + every signed pair, once.
// Only the free vertices and the modified rows are needed.
fn restrict_team(
    ch: &Challenge,
    anchor: &Anchor,
    pick: &[i8],
    search: &mut Search,
) -> Option<Problem> {
    let mut changes = Vec::<(usize, i32)>::with_capacity(128);
    let mut items = Vec::with_capacity(84);
    let mut fixed = anchor.value / SCALE;
    let mut cap = ch.max_weight as i64;
    for (i, &status) in pick.iter().enumerate() {
        if status == 1 {
            cap -= ch.weights[i] as i64;
            search.chosen.push(i);
        } else if status < 0 {
            items.push(Item {
                original: i,
                weight: ch.weights[i] as i64,
                credit: 0,
            });
        }
        let delta = i32::from(status == 1) - i32::from(anchor.selected[i]);
        if delta != 0 {
            let row = &ch.interaction_values[i];
            let mut gain = anchor.gain[i];
            for &(j, d) in &changes {
                gain += row[j] * d;
            }
            fixed += i64::from(delta * gain);
            changes.push((i, delta));
        }
    }
    if cap < 0 {
        return None;
    }
    let mut edges = Vec::with_capacity(items.len() * 8);
    for i in 0..items.len() {
        let a = items[i].original;
        let row = &ch.interaction_values[a];
        let mut gain = anchor.gain[a];
        for &(j, d) in &changes {
            gain += row[j] * d;
        }
        let mut credit = i64::from(gain) * SCALE;
        for j in 0..i {
            let v = row[items[j].original];
            if v > 0 {
                let total = v * SCALE as i32;
                credit += i64::from(total / 2);
                items[j].credit += i64::from(total / 2);
                edges.push(Edge {
                    a: i as u16,
                    b: j as u16,
                    total,
                    left: total / 2,
                });
            }
        }
        items[i].credit = credit;
    }
    Some(Problem {
        items,
        edges,
        cap,
        fixed: fixed * SCALE,
    })
}
// Separate the persistent clusters from weak project overlaps. The
// saturated bytes are used for thresholding only, never for scoring.
#[inline(always)]
fn heavy(block: &[i32; 16]) -> u32 {
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::*;
        // SAFETY: x86_64 has SSE2. The block has exactly 64 readable bytes.
        unsafe {
            let a = block.as_ptr() as *const __m128i;
            let lo = _mm_packs_epi32(_mm_loadu_si128(a), _mm_loadu_si128(a.add(1)));
            let hi = _mm_packs_epi32(_mm_loadu_si128(a.add(2)), _mm_loadu_si128(a.add(3)));
            _mm_movemask_epi8(_mm_cmpgt_epi8(_mm_packs_epi16(lo, hi), _mm_set1_epi8(31))) as u32
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        block
            .iter()
            .enumerate()
            .fold(0, |mask, (i, &v)| mask | (((v > 31) as u32) << i))
    }
}

fn seed_clusters(ch: &Challenge) -> Problem {
    let n = ch.num_items;
    let mut items = Vec::with_capacity(n);

    let mut edges = Vec::with_capacity(n * 2);
    for (i, row) in ch.interaction_values.iter().enumerate() {
        let sum = row.iter().sum::<i32>();

        items.push(Item {
            original: i,
            weight: ch.weights[i] as i64,
            credit: sum as i64 * (SCALE / 2) + ch.values[i] as i64 * SCALE,
        });
        let mut add = |j: usize| {
            let total = row[j] * SCALE as i32;
            edges.push(Edge {
                a: i as u16,
                b: j as u16,
                total,
                left: total / 2,
            });
        };
        let mut j = i + 1;
        while j + 16 <= n {
            let mut hits = heavy(row[j..j + 16].try_into().unwrap());
            while hits != 0 {
                add(j + hits.trailing_zeros() as usize);
                hits &= hits - 1;
            }
            j += 16;
        }
        for k in j..n {
            if row[k] >= 32 {
                add(k);
            }
        }
    }
    let mut p = Problem {
        items,
        edges,
        cap: ch.max_weight as i64,
        fixed: 0,
    };
    p.balance(5);
    p
}

// Treat the weak contribution of a provisional team as a linear
// marginal. Remove the exact contribution of both ends of every strong
// edge, then restore their shared budget before repricing the clusters.
// This is a predictor. Its prices never serve as global upper bounds.
fn project(p: &mut Problem, gain: &[i32], take: &[i8]) {
    for (x, &v) in p.items.iter_mut().zip(gain) {
        x.credit = v as i64 * SCALE;
    }
    for &e in &p.edges {
        let (i, j, l, r) = e.split();
        p.items[i].credit += l - (l + r) * i64::from(take[j]);
        p.items[j].credit += r - (l + r) * i64::from(take[i]);
    }
    p.balance(6);
}

// Weighted density selection. Partition only the side that contains
// the break item. The greedy prefix is used as a guide, not as a bound.
fn prefix(p: &Problem) -> Cut {
    let mut xs: Vec<_> = p
        .items
        .iter()
        .map(|x| (x.credit / x.weight, x.original))
        .collect();
    let mut budget = p.cap;
    let mut part = xs.as_mut_slice();
    let mut price = 0;
    while !part.is_empty() {
        let half = part.len() / 2;
        let (before, pivot, after) = part.select_nth_unstable(half);
        let used = after.iter().map(|x| p.items[x.1].weight).sum::<i64>();
        if used > budget {
            part = after;
            continue;
        }
        budget -= used;
        if p.items[pivot.1].weight > budget {
            price = pivot.0;
            break;
        }
        budget -= p.items[pivot.1].weight;
        part = before;
    }
    let mut take = vec![0i8; xs.len()];
    let mut capacity = p.cap;
    for &(d, i) in xs.iter().rev() {
        let w = p.items[i].weight;
        if d >= price && w <= capacity {
            take[i] = 1;
            capacity -= w;
        }
    }
    Cut {
        take,
        price,
        order: Vec::new(),
        upper: 0,
    }
}

fn improve(
    ch: &Challenge,
    p: &Problem,
    cut: Cut,
    s: &mut Search,
    anchor: &Anchor,
    limit: usize,
    budget: usize,
) {
    let mut order: Vec<_> = p
        .items
        .iter()
        .map(|x| ((x.credit - x.weight * cut.price).abs(), x.original))
        .collect();
    let width = limit.min(order.len());
    if width < order.len() {
        order.select_nth_unstable(width);
    }
    let mut pick = cut.take;
    for (i, x) in p.items.iter().enumerate() {
        if x.credit < x.weight * cut.price {
            pick[i] = 0;
        }
    }
    for &(_, i) in &order[..width] {
        pick[i] = -1;
    }
    if let Some(mut small) = restrict_team(ch, anchor, &pick, s) {
        small.balance(10);
        let sub = small.cut(s);
        if sub.upper >= s.value + SCALE && !settle(&small, &sub, s, 12000, 1) {
            let ranked = small.linked_order(&sub.order);
            small.prefix_dp(s, &ranked, sub.price);
            if sub.upper >= s.value + SCALE {
                settle(&small, &sub, s, budget, 1);
            }
        }
    }
    s.chosen.clear();
}
pub fn solve(
    ch: &Challenge,
    save_solution: &dyn Fn(&Solution) -> Result<()>,
    _hp: &Option<Map<String, Value>>,
) -> Result<()> {
    let mut p = seed_clusters(ch);
    let mut cut = prefix(&p);
    let anchor = Anchor::new(ch, &cut.take);
    let mut s = Search::default();
    s.record(&p, anchor.value, |i| cut.take[i] != 0);
    project(&mut p, &anchor.gain, &cut.take);
    cut = prefix(&p);
    let mut g = anchor.reprice(ch, |i| cut.take[i] != 0);
    project(&mut p, &g, &cut.take);
    improve(ch, &p, prefix(&p), &mut s, &anchor, 46, 24000);

    // A new team changes the weak marginals and may expose a different
    // set of profitable clusters. Update only the rows whose membership
    // changed, with one final widening if the second search found profit.
    let mut previous = cut.take;
    let mut now = vec![0i8; ch.num_items];
    for (width, effort) in [(84, 55000), (104, 115000)] {
        now.fill(0);
        for &i in &s.best {
            now[i] = 1;
        }
        for (i, &before) in previous.iter().enumerate() {
            let d = i32::from(now[i] - before);
            if d != 0 {
                for (v, &x) in g.iter_mut().zip(&ch.interaction_values[i]) {
                    *v += d * x;
                }
            }
        }
        project(&mut p, &g, &now);
        let before = s.value;
        improve(ch, &p, prefix(&p), &mut s, &anchor, width, effort);
        if s.value == before {
            break;
        }
        (previous, now) = (now, previous);
    }
    save_solution(&Solution { items: s.best })
}
