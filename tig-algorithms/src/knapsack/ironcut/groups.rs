use super::*;

// The pricing model keeps high-affinity edges explicitly. The objective
// and switching gains always include every edge.
struct Blocks {
    p: Plane,
    delta: Vec<i32>,
    selected: Vec<bool>,
    value: i64,
    cutoff: i32,
    initialized: bool,
}

fn share(cap: u32, n: usize) -> i32 {
    let den = n as u32 * 3;
    let mut rem = cap * SCALE as u32;
    if rem >= den * 16 {
        return 16;
    }
    let mut x = 0;
    for bit in [8, 4, 2, 1] {
        let take = bit * (rem >= bit * den) as u32;
        rem -= take * den;
        x += take;
    }
    x as i32
}

#[inline(never)]
fn strong(row: &[i32], w: &[u32], i: usize, j: usize, cutoff: i32, out: &mut Vec<Edge>) {
    for (x, &q) in row.iter().enumerate() {
        if q >= cutoff {
            out.push(Edge::new(w, i, j + x, q));
        }
    }
}

// Read the upper triangle in four-row strips. Row sums get the
// horizontal reductions, column sums get four inputs per vector store.
fn totals(c: &Challenge, cutoff: i32) -> (Vec<i32>, Vec<Edge>) {
    let n = c.num_items;
    let mut sums = vec![0; n];
    let mut edges = Vec::with_capacity(n * 8);
    let mut lists: [Vec<Edge>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    let mut base = 0;
    while base + 4 <= n {
        let rows = &c.interaction_values[base..base + 4];
        let start = base + 4;
        for (r, row) in rows.iter().enumerate() {
            let i = base + r;
            for j in i + 1..start {
                let q = row[j];
                sums[i] += q;
                sums[j] += q;
                if q >= cutoff {
                    lists[r].push(Edge::new(&c.weights, i, j, q));
                }
            }
        }
        let mut acc = [[0i32; 16]; 4];
        let mut j = start;
        while j + 16 <= n {
            let row0 = &rows[0][j..j + 16];
            let row1 = &rows[1][j..j + 16];
            let row2 = &rows[2][j..j + 16];
            let row3 = &rows[3][j..j + 16];
            let cols = &mut sums[j..j + 16];
            for x in 0..16 {
                acc[0][x] += row0[x];
                acc[1][x] += row1[x];
                acc[2][x] += row2[x];
                acc[3][x] += row3[x];
                cols[x] += row0[x] + row1[x] + row2[x] + row3[x];
            }
            // Each nonnegative lane is bounded by its block OR.
            let mut collect = |row: &[i32], r: usize| {
                if row.iter().fold(0, |m, &x| m | x) >= cutoff {
                    strong(row, &c.weights, base + r, j, cutoff, &mut lists[r]);
                }
            };
            collect(row0, 0);
            collect(row1, 1);
            collect(row2, 2);
            collect(row3, 3);
            j += 16;
        }
        for r in 0..4 {
            let i = base + r;
            sums[i] += acc[r].iter().sum::<i32>();
            for k in j..n {
                let q = rows[r][k];
                sums[i] += q;
                sums[k] += q;
                if q >= cutoff {
                    lists[r].push(Edge::new(&c.weights, i, k, q));
                }
            }
            edges.append(&mut lists[r]);
        }
        base = start;
    }
    for i in base..n {
        for j in i + 1..n {
            let q = c.interaction_values[i][j];
            sums[i] += q;
            sums[j] += q;
            if q >= cutoff {
                edges.push(Edge::new(&c.weights, i, j, q));
            }
        }
    }
    (sums, edges)
}

// Compute all dot(row, mask) products in output blocks of 128.
// Symmetry lets us skip zero mask entries and add contiguous slices.
fn dot(rows: &[&[i32]], delta: &mut [i32]) {
    delta.fill(0);
    let mut groups = rows.chunks_exact(4);
    for group in groups.by_ref() {
        let mut chunks = delta.chunks_exact_mut(128);
        for (b, block) in chunks.by_ref().enumerate() {
            let j = b * 128;
            let a = &group[0][j..j + 128];
            let b = &group[1][j..j + 128];
            let c = &group[2][j..j + 128];
            let d = &group[3][j..j + 128];
            for k in 0..128 {
                block[k] += a[k] + b[k] + c[k] + d[k];
            }
        }
        let tail = chunks.into_remainder();
        let len = tail.len();
        for row in group {
            for (d, &q) in tail.iter_mut().zip(&row[row.len() - len..]) {
                *d += q;
            }
        }
    }
    for row in groups.remainder() {
        for (d, &q) in delta.iter_mut().zip(*row) {
            *d += q;
        }
    }
}
impl Blocks {
    fn init(c: &Challenge, cutoff: i32) -> Self {
        let n = c.num_items;
        let part = share(c.max_weight, n);
        let (mut g, edges) = totals(c, cutoff);
        for v in &mut g {
            *v *= part;
        }
        for e in &edges {
            let d = (e.value as i32 >> 5) * (16 - part);
            g[e.i as usize] += d;
            g[e.j as usize] += d;
        }
        Self {
            p: Plane { g, edges },
            delta: vec![0; n],
            selected: vec![false; n],
            value: 0,
            cutoff,
            initialized: false,
        }
    }

    fn apply(&mut self, c: &Challenge, items: &[usize]) -> bool {
        let n = c.num_items;
        let mut next = vec![false; n];
        for &i in items {
            next[i] = true;
        }
        if next == self.selected {
            return false;
        }
        let flips = next
            .iter()
            .zip(&self.selected)
            .filter(|(a, b)| a != b)
            .count();
        let g = &mut self.p.g;
        if !self.initialized || flips > n / 16 {
            let rows: Vec<_> = next
                .iter()
                .enumerate()
                .filter(|&(_, &on)| on)
                .map(|(i, _)| c.interaction_values[i].as_slice())
                .collect();
            dot(&rows, &mut self.delta);
            self.value = items.iter().map(|&i| self.delta[i] as i64).sum::<i64>() >> 1;
            for (x, &v) in g.iter_mut().zip(&self.delta) {
                *x = v * SCALE;
            }
            for e in &self.p.edges {
                let (i, j) = (e.i as usize, e.j as usize);
                let q = e.value as i32;
                let a = e.left as i32;
                g[i] += a - q * (next[j] as i32);
                g[j] += q - a - q * (next[i] as i32);
            }
            self.initialized = true;
        } else {
            // Each flipped row updates every true marginal. Cancel its
            // strong neighbours in g: their shares already live on edges.
            for (i, (&on, &old)) in next.iter().zip(&self.selected).enumerate() {
                if on == old {
                    continue;
                }
                let sign = if on { 1 } else { -1 };
                self.value += (sign * self.delta[i]) as i64;
                let row = &c.interaction_values[i];
                for ((x, d), &q) in g.iter_mut().zip(&mut self.delta).zip(row) {
                    *d += q * sign;
                    *x += if q < self.cutoff { q * sign * SCALE } else { 0 };
                }
            }
        }
        self.selected = next;
        true
    }
}

pub(super) fn solve(c: &Challenge, h: &Hparams) -> (i64, Vec<usize>) {
    let mut z = Blocks::init(c, h.cutoff);
    let mut best = (0i64, Vec::new());
    let mut stall = 0;
    for t in 0..h.rounds {
        z.p.balance_many(&c.weights, if t == 0 { h.passes } else { h.passes >> 2 });
        let price = z.p.price_at(&c.weights, c.max_weight);
        let core = Core::new(c, &z.p, price, if t < 2 { h.k.min(32) } else { h.k });
        let mut opt = core.beam();
        if t >= 2 && h.nodes > 0 && opt.0 >= SCALE as i64 {
            opt = core.polish(opt, h.nodes);
        }
        let items = core.unpack(opt.1);
        if !z.apply(c, &items) {
            break;
        }
        if z.value > best.0 {
            best = (z.value, items);
            stall = 0;
        } else {
            stall += 1;
        }
        if stall >= 3 {
            break;
        }
    }
    if h.finish > 0 || h.expand > 0 {
        z.apply(c, &best.1);
        z.p.balance_many(&c.weights, if c.num_items == 1000 { 5 } else { 2 });
        let (a, b) = if h.expand == 0 {
            (h.width, h.width)
        } else if c.num_items > 1200 {
            (224, 320)
        } else {
            (h.width, 196)
        };
        combined(c, &z, &mut best, a, b, h);
    }
    best
}

// Both original neighbourhoods fix the complement of their union.
// A completed projection tree therefore covers both restricted optima.
// On exhaustion keep all feasible gains and replay the old searches
// from their original common incumbent, never from stale marginals.
fn combined(
    c: &Challenge,
    z: &Blocks,
    best: &mut (i64, Vec<usize>),
    a: usize,
    b: usize,
    h: &Hparams,
) {
    let price = z.p.price_at(&c.weights, c.max_weight);
    let dual = window(c, z, price, b, false);
    let mut ids = dual.clone();
    let mut mark = vec![false; c.num_items];
    for &i in &ids {
        mark[i] = true;
    }
    ids.extend(
        window(c, z, price, a, true)
            .into_iter()
            .filter(|&i| !mark[i]),
    );
    let start = best.clone();
    let budget = 14 * (h.finish + h.expand);
    if certify(c, z, best, &ids, budget, 5) {
        return;
    }
    if best.0 == start.0 {
        // Retry the signed-dual prefix only after a fruitless timeout.
        let retry = if dual.len() >= 112 {
            dual[..112].to_vec()
        } else {
            window(c, z, price, 112, false)
        };
        certify(c, z, best, &retry, 600_000, 5);
    }
    let (work, rounds) = if h.expand > 0 {
        (h.expand, h.rounds + 22)
    } else {
        (h.finish, h.rounds + 8)
    };
    let mut alt = start.clone();
    let mut primary = start;
    refine(c, z, &mut alt, a, work, rounds, true);
    refine(c, z, &mut primary, b, work, rounds, false);
    for x in [primary, alt] {
        if x.0 > best.0 {
            *best = x;
        }
    }
}

// Build the exact projected plane directly from selected marginals.
// An internal selected pair was counted twice in their sum.
fn certify(
    c: &Challenge,
    z: &Blocks,
    best: &mut (i64, Vec<usize>),
    ids: &[usize],
    budget: usize,
    passes: usize,
) -> bool {
    let k = ids.len();
    let mut inside = z.selected.clone();
    let mut cap = c.max_weight;
    let mut old = 0;
    let mut g = Vec::with_capacity(k);
    let mut w = Vec::with_capacity(k);
    let mut bits = Vec::with_capacity(k);
    let mut edges = Vec::with_capacity(k * k / 4);
    for (i, &a) in ids.iter().enumerate() {
        let on = z.selected[a];
        inside[a] = false;
        bits.push(on);
        w.push(c.weights[a]);
        if on {
            old += z.delta[a] as i64;
        }
        let mut load = z.delta[a] * SCALE;
        let row = &c.interaction_values[a];
        for (j, &b) in ids[..i].iter().enumerate() {
            let q = row[b];
            if q == 0 {
                continue;
            }
            let half = q * (SCALE / 2);
            load += if bits[j] { -half } else { half };
            g[j] += if on { -half } else { half };
            if on && bits[j] {
                old -= q as i64;
            }
            edges.push(Edge::new(&w, j, i, q));
        }
        g.push(load);
    }
    for (&bit, &v) in inside.iter().zip(&c.weights) {
        if bit {
            cap -= v;
        }
    }
    let mut plane = Plane { g, edges };
    plane.balance_many(&w, passes);
    let mut search = Opt {
        best: old * SCALE as i64,
        solution: Vec::new(),
        chosen: Vec::new(),
        start: &bits,
        budget,
    };
    Model {
        plane,
        w,
        cap,
        ids: (0..k).collect(),
        fixed: 0,
    }
    .visit(&mut search, 0);
    let value = z.value + (search.best >> 5) - old;
    if value > best.0 {
        best.0 = value;
        best.1 = inside
            .iter()
            .enumerate()
            .filter_map(|(i, &on)| on.then_some(i))
            .collect();
        best.1.extend(search.solution.iter().map(|&i| ids[i]));
    }
    search.budget > 0
}

// Rebuild a restricted problem from the original Q, retaining both ends of
// every interaction inside the core. Assignments outside stay as in best.
fn refine(
    ch: &Challenge,
    z: &Blocks,
    best: &mut (i64, Vec<usize>),
    k: usize,
    work: usize,
    rounds: usize,
    alternate: bool,
) {
    let n = ch.num_items;
    let w = &ch.weights;
    let inside = &z.selected;
    let price = z.p.price_at(w, ch.max_weight);
    let k = k.min(n);
    let project = alternate && n > 1200;
    let ids = window(ch, z, price, k, alternate);
    let mut outside_mask = inside.to_vec();
    for &i in &ids {
        outside_mask[i] = false;
    }
    let outside: Vec<_> = best
        .1
        .iter()
        .copied()
        .filter(|&i| outside_mask[i])
        .collect();
    let cap = ch.max_weight - outside.iter().map(|&i| w[i]).sum::<u32>();
    let mut weights = vec![];
    let mut values = vec![];
    let mut q = vec![vec![0; k]; k];
    let mut old = 0i64;

    for (i, &a) in ids.iter().enumerate() {
        let row = &ch.interaction_values[a];
        weights.push(w[a]);
        values.push(z.delta[a] as u32);
        if inside[a] {
            old += z.delta[a] as i64;
        }
        for (j, &b) in ids[..i].iter().enumerate() {
            let v = row[b];
            q[i][j] = v;
            q[j][i] = v;
            // Remove each internal contribution once from each affected
            // marginal. Summing selected marginals counted this pair twice.
            if inside[b] {
                values[i] -= v as u32;
            }
            if inside[a] {
                values[j] -= v as u32;
            }
            if inside[a] && inside[b] {
                old -= v as i64;
            }
        }
    }
    let sub = Challenge {
        num_items: k,
        weights,
        values,
        interaction_values: q,
        max_weight: cap,
        seed: ch.seed,
    };
    let mut plane = Plane::new(&sub);
    plane.balance_many(&sub.weights, rounds);
    let (lam, ub) = plane.bound(&sub.weights, cap);
    let room = ub - (old + 1) * (SCALE as i64);
    if room < 0 {
        return;
    }
    let bits: Vec<_> = ids.iter().map(|&a| inside[a]).collect();
    if project {
        // Process all eligible vertices. The allowance is charged by active
        // vertices and edges because a projected node varies widely in size.
        let mut search = Opt {
            best: old * SCALE as i64,
            solution: Vec::new(),
            start: &bits,
            chosen: Vec::new(),
            budget: work * 45 / 4,
        };
        Model {
            plane,
            w: sub.weights,
            cap,
            ids: (0..k).collect(),
            fixed: 0,
        }
        .visit(&mut search, 0);
        let gain = (search.best >> 5) - old;
        if gain > 0 {
            best.0 += gain;
            best.1 = outside;
            best.1.extend(search.solution.iter().map(|&i| ids[i]));
        }
        return;
    }
    // Every opposite assignment with unary loss greater than room
    // precludes a one-unit improvement. This test is rigorous *within*
    // this subproblem. The 128-item limit is a separate heuristic.
    let reduced = |i: usize| plane.g[i] - lam * sub.weights[i] as i32;
    let margin = |i: usize| if bits[i] { reduced(i) } else { -reduced(i) };
    // Compare the cost of the opposite bit to the available loss.
    // A disagreement with the sign of the price must always stay free.
    let mut free: Vec<_> = (0..k).filter(|&i| (margin(i) as i64) <= room).collect();
    if free.is_empty() {
        return;
    }
    if free.len() > 128 {
        free = ranked(free, |i| key(margin(i), i));
        free.truncate(128);
    }
    let core = Core::restricted(&sub, &plane, lam, free, Some(&bits));
    let mut initial = (ub - old * SCALE as i64 - core.offset, 0u128);
    for (i, v) in core.free.iter().enumerate() {
        if bits[v.id] {
            initial.1 |= 1 << i;
        }
    }
    if !core.can_improve(initial.0) {
        return;
    }
    let ans = core.polish(initial.min(core.beam()), work);
    let gain = ((ub - core.offset - ans.0) >> 5) - old;
    if gain > 0 {
        best.0 += gain;
        best.1 = outside;
        best.1
            .extend(core.unpack(ans.1).into_iter().map(|i| ids[i]));
    }
}

// Select a union of dual prices and true switching losses; if enabled,
// reopen endpoints on the same side that can participate in a joint flip.
fn window(ch: &Challenge, z: &Blocks, price: i32, k: usize, alt: bool) -> Vec<usize> {
    let n = ch.num_items;
    let w = &ch.weights;
    let side = &z.selected;
    let signed = |i: usize, p: i32| {
        let d = p - price * w[i] as i32;
        if side[i] {
            d
        } else {
            -d
        }
    };
    let dual = |i: usize| signed(i, z.p.g[i]);
    let ground = |i: usize| signed(i, z.delta[i] * SCALE);
    let project = alt && n > 1200;
    let k = k.min(n);
    let mut rank: Vec<_> = (0..n)
        .map(|i| key(if alt { ground(i) } else { dual(i) }, i))
        .collect();
    if alt && k < n {
        // For k <= 5000 this multiplication gives floor(k/3).
        let first = if project { k >> 2 } else { (k * 21846) >> 16 };
        smallest(&mut rank, first);
        let base = if project { k - (k >> 2) } else { k };
        for x in &mut rank[first..] {
            let i = id(*x);
            *x = key(dual(i), i);
        }
        smallest(&mut rank[first..], base - first);
        if project {
            let mut mark = vec![false; n];
            for &x in &rank[..base] {
                mark[id(x)] = true;
            }
            let mut benefit = vec![0; n];
            for e in &z.p.edges {
                let (i, j) = (e.i as usize, e.j as usize);
                if side[i] == side[j] {
                    if mark[i] {
                        benefit[j] += e.value as i32;
                    }
                    if mark[j] {
                        benefit[i] += e.value as i32;
                    }
                }
            }
            for x in &mut rank[base..] {
                let i = id(*x);
                *x = key(dual(i).min(ground(i) - benefit[i]), i);
            }
            smallest(&mut rank[base..], k - base);
        }
        for x in &mut rank[..k] {
            let i = id(*x);
            *x = key(dual(i), i);
        }
    } else {
        smallest(&mut rank, k);
    }
    rank.truncate(k);
    rank.sort_unstable();
    rank.into_iter().map(id).collect()
}

// Projection search on the entire induced graph. Profits and bounds are scaled.
struct Model {
    plane: Plane,
    w: Vec<u32>,
    ids: Vec<usize>,
    cap: u32,
    fixed: i64,
}
struct Opt<'a> {
    best: i64,
    solution: Vec<usize>,
    chosen: Vec<usize>,
    start: &'a [bool],
    budget: usize,
}
impl Model {
    fn visit(&mut self, s: &mut Opt, depth: usize) {
        let n = self.ids.len();
        let m = self.plane.edges.len();
        let cost = 80 + 9 * n + 5 * m;
        if s.budget < cost || depth >= 384 {
            s.budget = 0;
            return;
        }

        s.budget -= cost;
        if self.cap == 0 {
            if self.fixed > s.best {
                s.best = self.fixed;
                s.solution.clone_from(&s.chosen);
            }
            return;
        }
        if self.w.iter().sum::<u32>() <= self.cap {
            let value = self.fixed + self.plane.g.iter().map(|&g| g as i64).sum::<i64>();
            if value > s.best {
                s.best = value;
                s.solution.clone_from(&s.chosen);
                s.solution.extend_from_slice(&self.ids);
            }
            return;
        }
        if depth > 0 {
            self.plane.balance_many(&self.w, 2);
        }
        let (price, ub) = self.plane.bound(&self.w, self.cap);
        let room = ub + self.fixed - s.best - SCALE as i64;
        if room < 0 {
            return;
        }
        // Condition on a single centre. Each neighbour pays its unary
        // loss or the cut penalty to that centre, whichever is smaller.
        // Never sum these bounds over multiple centres.
        let mut loss = Vec::with_capacity(n);
        let mut rg = Vec::with_capacity(n);
        for (&g, &w) in self.plane.g.iter().zip(&self.w) {
            let d = g - price * w as i32;
            rg.push(d);
            loss.push([d.max(0), (-d).max(0), 0]);
        }
        for e in &self.plane.edges {
            let (a, b) = (e.i as usize, e.j as usize);
            let l = e.left as i32;
            let r = e.value as i32 - l;
            loss[a][0] += r.min(rg[b].max(0));
            loss[a][1] += l.min((-rg[b]).max(0));
            loss[b][0] += l.min(rg[a].max(0));
            loss[b][1] += r.min((-rg[a]).max(0));
            loss[a][2] += l + r;
            loss[b][2] += l + r;
        }
        let mut status = vec![0i32; n];
        let mut forced = 0;
        let mut high = -1;
        let mut pivot = 0;
        for i in 0..n {
            status[i] = match (
                (loss[i][0] as i64) <= room,
                (loss[i][1] as i64) <= room && self.w[i] <= self.cap,
            ) {
                (false, false) => return,
                (true, false) => -1,
                (false, true) => 1,
                _ => 0,
            };
            if status[i] != 0 {
                forced += 1;
            } else if loss[i][2] > high {
                high = loss[i][2];
                pivot = i;
            }
        }
        // With few forced bits, branch in the same projection. Both
        // children inherit the forced choices and cover all improvements.
        if forced * 4 >= n || high < 0 {
            self.child(s, &status, depth);
        } else {
            let first = if s.start[self.ids[pivot]] { 1 } else { -1 };
            status[pivot] = first;
            self.child(s, &status, depth);
            if s.budget > 0 {
                status[pivot] = -first;
                self.child(s, &status, depth);
            }
        }
    }
    // Project fixed vertices into the constant and the loads of the
    // remaining graph. For a fixed-on endpoint transfer its share to the
    // surviving endpoint. For a fixed-off endpoint remove the other share.
    fn child(&self, s: &mut Opt, status: &[i32], depth: usize) {
        let mut cap = self.cap;
        for (i, &a) in status.iter().enumerate() {
            if a > 0 {
                if self.w[i] > cap {
                    return;
                }
                cap -= self.w[i];
            }
        }
        let before = s.chosen.len();
        let mut fixed = self.fixed;
        let k = self.ids.len();
        let mut ids = Vec::with_capacity(k);
        let mut w = Vec::with_capacity(k);
        let mut g = Vec::with_capacity(k);
        let mut pos = vec![0u16; k];
        for (i, &a) in status.iter().enumerate() {
            if a > 0 {
                fixed += self.plane.g[i] as i64;
                s.chosen.push(self.ids[i]);
            } else if a == 0 {
                pos[i] = g.len() as u16;
                g.push(self.plane.g[i]);
                w.push(self.w[i]);
                ids.push(self.ids[i]);
            }
        }
        let mut edges = Vec::with_capacity(
            self.plane
                .edges
                .len()
                .min(g.len() * (g.len().saturating_sub(1)) / 2),
        );
        for &e in &self.plane.edges {
            let (i, j) = (e.i as usize, e.j as usize);
            let (a, b) = (status[i], status[j]);
            if a == 0 && b == 0 {
                edges.push(Edge {
                    i: pos[i],
                    j: pos[j],
                    ..e
                });
            } else if a != b {
                let l = e.left as i32;
                let r = e.value as i32 - l;
                if a > 0 {
                    fixed -= l as i64;
                }
                if b > 0 {
                    fixed -= r as i64;
                }
                if a == 0 {
                    g[pos[i] as usize] += if b > 0 { r } else { -l };
                }
                if b == 0 {
                    g[pos[j] as usize] += if a > 0 { l } else { -r };
                }
            }
        }
        Model {
            plane: Plane { g, edges },
            ids,
            w,
            cap,
            fixed,
        }
        .visit(s, depth + 1);
        s.chosen.truncate(before);
    }
}
