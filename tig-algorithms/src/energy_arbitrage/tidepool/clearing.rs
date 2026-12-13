// Separable concave bid clearing in original MW coordinates.
// A nonbasic variable sits on a knot. A basic variable occupies an interval.
// Moving across a knot reprices an interval without growing the dictionary.
// There are always exactly n free columns, irrespective of SOC resolution.

#[derive(Default, Clone)]
pub(super) struct Bid {
    pub knot: Vec<f64>,
    pub slope: Vec<f64>,
}

impl Bid {
    pub fn start(&mut self, lo: f64) {
        self.knot.clear();
        self.slope.clear();
        self.knot.push(lo);
    }

    pub fn push(&mut self, hi: f64, rate: f64) {
        if hi > self.knot[self.slope.len()] + 1e-10 {
            let ceiling = self.slope.last().copied().unwrap_or(f64::INFINITY);
            self.slope.push(rate.min(ceiling));
            self.knot.push(hi);
        }
    }

    fn rates(&self, k: usize) -> [f64; 2] {
        [self.slope.get(k.wrapping_sub(1)).copied().unwrap_or(f64::INFINITY),
         self.slope.get(k).copied().unwrap_or(f64::NEG_INFINITY)]
    }

    fn adjacent(&self, k: usize, right: bool) -> Option<usize> {
        if right {
            (k < self.slope.len()).then_some(k)
        } else {
            k.checked_sub(1)
        }
    }
}

#[inline]
pub(super) fn dot(a: &[f64], b: &[f64]) -> f64 {
    let mut sum = [0.0; 4];
    for (x, y) in a.chunks_exact(4).zip(b.chunks_exact(4)) {
        for j in 0..4 { sum[j] += x[j] * y[j]; }
    }
    let off = a.len() & !3;
    sum[0] + sum[1] + sum[2] + sum[3]
        + a[off..].iter().zip(&b[off..]).map(|(x, y)| x*y).sum::<f64>()
}

#[inline]
fn add(dst: &mut [f64], a: f64, src: &[f64]) {
    for (d, x) in dst.iter_mut().zip(src) { *d += a * x; }
}

struct Edge {
    cost: f64,
    column: usize,
    interval: usize,
    movement: f64,
}

// Keep heap storage between auctions, resetting the basis at every date.
pub(super) struct Market {
    pub result: Clearing,
    seen: Vec<bool>,
    cuts: Vec<(f64, usize, f64)>,
    pub bids: Vec<Bid>,
    x: Vec<f64>,
    index: Vec<usize>,
    fixed: Vec<usize>,
    free: Vec<usize>,
    jac: Vec<Vec<f64>>,
    shadow: Vec<f64>,
    rates: Vec<[f64; 2]>,
    event: Vec<Edge>,
    pivot: Vec<f64>,
    row_id: Vec<usize>,
}

impl Market {
    pub fn begin(bids: Vec<Bid>) -> Self {
        let n = bids.len();
        Self {
            rates: vec![[0.0; 2]; n],
            bids, x: Vec::with_capacity(n * 2), index: Vec::with_capacity(n * 2),
            fixed: (0..n).collect(), free: Vec::new(), jac: Vec::new(),
            shadow: vec![0.0; n], event: Vec::new(), pivot: vec![0.0; n],
            row_id: Vec::new(), seen: Vec::new(), cuts: Vec::new(),
            result: Clearing { action: vec![0.0; n], toll: vec![0.0; n], request: vec![0.0; n] },
        }
    }

    fn reset(&mut self, lines: usize) {
        self.seen.resize(lines, false);
        self.seen.fill(false);
        self.free.clear();
        self.row_id.clear();
        self.x.clear();
        self.index.clear();
        self.shadow.fill(0.0);
        self.result.toll.fill(0.0);
        for (i, (id, b)) in self.fixed.iter_mut().zip(&self.bids).enumerate() {
            *id = i;
            let j = b.slope.partition_point(|&x| x > 0.0);
            self.rates[i] = b.rates(j);
            self.index.push(j);
            self.x.push(b.knot[j]);
        }
        self.result.request.copy_from_slice(&self.x);
    }

    // The active prefix of jac is exactly free.len(). The suffix is scratch.
    fn append(&mut self, a: &[f64], value: f64, limit: f64, id: usize) {
        let k = self.free.len();
        if k == self.jac.len() {
            self.jac.push(vec![0.0; a.len()]);
            self.bids.push(Bid::default());
        }
        let (live, rest) = self.jac.split_at_mut(k);
        let row = &mut rest[0];
        if k == 0 {
            row.copy_from_slice(a);
        } else {
            for (d, &v) in row.iter_mut().zip(&self.fixed) {
                *d = a.get(v).copied().unwrap_or(0.0);
            }
            for (&i, r) in self.free.iter().zip(live) {
                if i < a.len() && a[i] != 0.0 { add(row, a[i], r); }
            }
        }
        let col = self.x.len();
        self.free.push(col);
        self.x.push(value);
        self.index.push(0);
        self.bids[col].start(-limit);
        self.bids[col].push(limit, 0.0);
        self.row_id.push(id);
    }

    // Follow a dual ray corresponding to one infeasible basic interval.
    // Nonbasics may traverse any number of consecutive intervals. The basic
    // bid itself can also change interval before a basis exchange is needed.
    fn repair(&mut self, r: usize, gap: f64) -> bool {
        let sign = gap.signum();
        let out = self.free[r];
        let left = self.index[out];
        let goal = left + usize::from(sign < 0.0);
        let rate = self.bids[out].slope[left];
        let adjacent = self.bids[out].adjacent(goal, sign < 0.0);
        let stop = adjacent.map_or(f64::INFINITY, |k| (self.bids[out].slope[k]-rate).abs());
        let row = &self.jac[r];
        self.event.clear();
        let mut max_cost = stop;
        // Most columns cannot enter. Check the cached adjacent rate
        // before chasing the variable and its piecewise bid in memory.
        for (j, ((&a, &shadow), rates)) in row.iter().zip(&self.shadow).zip(&self.rates).enumerate() {
            let sensitivity = a * sign;
            if sensitivity.abs() < 1e-10 { continue; }
            let right = sensitivity > 0.0;
            let mut cost = (-(shadow + rates[usize::from(right)]) / sensitivity).max(0.0);
            if cost > max_cost || !cost.is_finite() { continue; }
            let id = self.fixed[j];
            let b = &self.bids[id];
            let mut pos = self.index[id];
            let mut cumulative = 0.0;
            while let Some(k) = b.adjacent(pos, right) {
                let movement = (b.knot[k+1] - b.knot[k]) * sensitivity.abs();
                self.event.push(Edge { cost, column:j, interval:k, movement });
                cumulative += movement;
                if cumulative >= gap.abs() { max_cost = cost; break; }
                pos = k + usize::from(right);
                let Some(next) = b.adjacent(pos, right) else { break; };
                cost = (-(shadow + b.slope[next]) / sensitivity).max(0.0);
                if cost > max_cost { break; }
            }
        }
        self.event.retain(|e| e.cost <= max_cost);
        // Equal prices on one bid must cross its knots in physical order.
        self.event.sort_by(|a,b| a.cost.total_cmp(&b.cost));
        let mut need = gap.abs();
        let mut entering = None;
        for e in &self.event {
            let j = e.column;
            let id = self.fixed[j];
            let right = row[j] * sign > 0.0;
            let pivot = e.movement >= need - 1e-11;
            let end = e.interval + usize::from(right);
            let dx = if pivot { need * sign / row[j] }
                     else { self.bids[id].knot[end] - self.x[id] };
            for (&v, jac) in self.free.iter().zip(&self.jac) {
                self.x[v] += jac[j] * dx;
            }
            self.x[id] += dx;
            if pivot {
                self.index[id] = e.interval;
                entering = Some((j,e.cost));
                break;
            }
            self.rates[j] = self.bids[id].rates(end);
            self.index[id] = end;
            need -= e.movement;
        }
        if let Some((j,price)) = entering {
            add(&mut self.shadow, sign*price, row);
            self.shadow[j] = -rate - sign*price;
            let inv = 1.0 / row[j];
            for (v,&a) in self.pivot.iter_mut().zip(row) { *v = -a * inv; }
            self.pivot[j] = inv;
            for (i, other) in self.jac[..self.free.len()].iter_mut().enumerate() {
                if i != r {
                    let a = other[j];
                    if a != 0.0 {
                        other[j] = 0.0;
                        add(other, a, &self.pivot);
                    }
                }
            }
            self.jac[r].copy_from_slice(&self.pivot);
            let tmp = self.free[r];
            self.free[r] = self.fixed[j];
            self.fixed[j] = tmp;
            self.rates[j] = self.bids[out].rates(goal);
            self.index[out] = goal;
            self.x[out] = self.bids[out].knot[goal];
        } else if let Some(k) = adjacent {
            add(&mut self.shadow, sign*stop, row);
            self.index[out] = k;
        } else {
            return false;
        }
        true
    }

    fn clear(&mut self) -> bool {
        for _ in 0..(64 + 12*self.fixed.len() + 8*self.free.len()) {
            let mut worst: f64 = 1e-8;
            let mut r = 0;
            for (i,&id) in self.free.iter().enumerate() {
                let k = self.index[id];
                let b = &self.bids[id];
                let gap = self.x[id].clamp(b.knot[k],b.knot[k+1]) - self.x[id];
                if gap.abs() > worst.abs() { worst=gap; r=i; }
            }
            if worst == 1e-8 { return true; }
            if !self.repair(r,worst) { return false; }
        }
        false
    }
}

pub(super) struct Clearing {
    pub action: Vec<f64>,
    pub toll: Vec<f64>,
    pub request: Vec<f64>,
}

impl Market {
    // Generate only violated rows. Row variables carry signed shadow prices.
    pub fn auction(&mut self, rows: &[Vec<f64>], base: &[f64], limits: &[f64],
                   candidates: &[usize]) -> bool {
        let n = self.fixed.len();
        self.reset(rows.len());
        for _ in 0..=candidates.len() {
            self.cuts.clear();
            for &l in candidates {
                if self.seen[l] { continue; }
                let f = dot(&rows[l], &self.x[..n]) + base[l];
                if f.abs() > limits[l] + 1e-8 {
                    self.cuts.push((f.abs()/limits[l].max(1e-8), l, f));
                }
            }
            if self.cuts.is_empty() {
                for (j, &var) in self.fixed.iter().enumerate() {
                    if var >= n {
                        add(&mut self.result.toll, self.shadow[j], &rows[self.row_id[var-n]]);
                    }
                }
                self.result.action.copy_from_slice(&self.x[..n]);
                return true;
            }
            self.cuts.sort_unstable_by(|a,b|b.0.total_cmp(&a.0));
            for k in 0..self.cuts.len().min(5) {
                let (_, l, f) = self.cuts[k];
                self.append(&rows[l], f, limits[l], l);
                self.seen[l] = true;
            }
            if !self.clear() { break; }
        }
        self.result.action.fill(0.0);
        false
    }
}

// Endgame LPs have a different dimension on each call.
pub(super) fn solve(bids: Vec<Bid>, rows: &[Vec<f64>], base: &[f64],
                    limits: &[f64]) -> Option<Clearing> {
    let mut m = Market::begin(bids);
    let all: Vec<_> = (0..rows.len()).collect();
    m.auction(rows, base, limits, &all).then_some(m.result)
}
