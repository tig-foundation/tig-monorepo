// Tidal. Continuous charge value recursion and a network clearing LP that
// stores a single column per bus, independently of the number of bid steps.
use anyhow::Result;
use serde_json::{Map, Value};
use tig_challenges::energy_arbitrage::*;
const DT: f64 = 0.25;
const TX: f64 = 0.25;
const EC: f64 = 0.95;
const ED: f64 = 0.95;
const CHARGE: f64 = 0.25 * DT * EC / 0.80;
const SELL: f64 = 0.25 * DT / (0.80 * ED);
const G: usize = 13;
const SEG: usize = 16;
const EPS: f64 = 1e-8;

// MW at the knots, and dollars per MWh of net injection in between.
// Knots strictly increase and marginal payoffs weakly decrease.
#[derive(Clone, Copy)]
struct Bid {
    x: [f64; SEG + 1],
    v: [f64; SEG],
    n: usize,
}
impl Bid {
    const EMPTY: Self = Self {
        x: [0.; SEG + 1],
        v: [0.; SEG],
        n: 0,
    };
    fn slack() -> Self {
        let mut q = Self::EMPTY;
        q.n = 1;
        q.x[1] = f64::INFINITY;
        q
    }
    #[inline(always)]
    fn push(&mut self, end: f64, price: f64) {
        if end <= self.x[self.n] + 1e-10 {
            return;
        }
        if self.n > 0 && self.v[self.n - 1] - price < 1e-8 {
            self.x[self.n] = end;
        } else {
            self.v[self.n] = price;
            self.n += 1;
            self.x[self.n] = end;
        }
    }
    #[inline]
    fn unconstrained(&self) -> usize {
        let mut k = 0;
        while k < self.n && self.v[k] > 0. {
            k += 1;
        }
        k
    }
}

#[derive(Clone, Copy, Debug)]
struct Break {
    ratio: f64,
    weight: f64,
    slot: usize,
}
impl Break {
    #[inline(always)]
    fn new(ratio: f64, weight: f64, k: usize, j: usize, positive: bool) -> Self {
        Self {
            ratio,
            weight,
            slot: (j << 5) + if positive { k } else { 31 - k },
        }
    }
    #[inline(always)]
    fn j(&self) -> usize {
        self.slot >> 5
    }
    #[inline(always)]
    fn positive(&self) -> bool {
        self.slot & 16 == 0
    }
    #[inline(always)]
    fn k(&self) -> usize {
        let x = self.slot & 31;
        if x < 16 {
            x
        } else {
            31 - x
        }
    }
    #[inline(always)]
    fn lt(&self, b: &Self) -> bool {
        self.ratio < b.ratio || (self.ratio == b.ratio && self.slot < b.slot)
    }
}
// Each basic variable moves freely in one segment. At every non-basic
// variable the dual price lies between the slopes on either side of a knot.
// Conventional row expansion duplicates a network column for every segment.
// Instead move the knot during the dual ratio test, including a possible
// change of segment for the leaving variable itself.
struct Market {
    m: usize,
    bids: Vec<Bid>,
    x: Vec<f64>,
    pi: Vec<f64>,
    pos: Vec<usize>,
    basic: Vec<bool>,
    rows: Vec<Vec<f64>>,
    ids: Vec<usize>,
    active: Vec<bool>,
    events: Vec<Break>,
    moves: Vec<(usize, f64)>,
    cuts: Vec<(f64, usize, f64)>,
    flow: Vec<f64>,
    last: Vec<f64>,
}
impl Market {
    fn new(m: usize, lines: usize) -> Self {
        let cap = m + lines;
        let mut bids = vec![Bid::EMPTY; m];
        bids.resize(cap, Bid::slack());
        Self {
            m,
            bids,
            x: vec![0.; cap],
            pi: vec![0.; cap],
            pos: vec![0; cap],
            basic: vec![false; cap],
            rows: vec![],
            ids: Vec::with_capacity(m),
            active: vec![false; lines],
            events: Vec::with_capacity(4 * m),
            moves: Vec::with_capacity(4 * m),
            cuts: Vec::with_capacity(lines),
            flow: vec![0.; lines],
            last: vec![0.; m],
        }
    }
    fn reset(&mut self) {
        let n = self.m + self.ids.len();
        self.pi[..n].fill(0.);
        self.basic[..n].fill(false);
        self.ids.clear();
        self.active.fill(false);
        for j in 0..self.m {
            let q = &self.bids[j];
            let k = q.unconstrained();
            self.x[j] = q.x[k];
            self.pos[j] = k;
        }
    }
    fn add(&mut self, line: usize, sg: f64, a: &[f64], rhs: f64) {
        let r = self.ids.len();
        let s = self.m + r;
        if r == self.rows.len() {
            self.rows.push(vec![0.; self.bids.len()]);
        }
        let (prior, new) = self.rows.split_at_mut(r);
        let row = &mut new[0];
        row[self.m..].fill(0.);
        let mut slack = rhs;
        for ((y, coef), x) in row[..self.m].iter_mut().zip(a).zip(&self.x) {
            *y = sg * coef;
            slack -= *y * x;
        }
        row[s] = 1.;
        for (old, &b) in prior.iter().zip(&self.ids) {
            let f = row[b];
            if f.abs() > 1e-15 {
                for (z, w) in row[..s].iter_mut().zip(&old[..s]) {
                    *z -= f * w;
                }
            }
            row[b] = 0.;
        }
        self.active[line] = true;
        self.ids.push(s);
        self.basic[s] = true;
        self.x[s] = slack;
        self.pos[s] = 0;
        self.pi[s] = 0.;
    }
    #[inline]
    fn price_step(&mut self, r: usize, e: usize, shift: f64) {
        let n = self.m + self.ids.len();
        let (prev, next) = self.rows.split_at_mut(r);
        let (pivot, rest) = next.split_first_mut().unwrap();
        let pivot = &mut pivot[..n];
        for (v, &p) in self.pi[..n].iter_mut().zip(pivot.iter()) {
            *v -= shift * p;
        }
        if self.ids[r] == e {
            return;
        }
        let inv = 1.0 / pivot[e];
        for v in pivot.iter_mut() {
            *v *= inv;
        }
        pivot[e] = 1.;
        let m = self.ids.len();
        for row in prev.iter_mut().chain(rest[..m - r - 1].iter_mut()) {
            let f = row[e];
            if f.abs() > 1e-15 {
                for (v, &p) in row[..n].iter_mut().zip(pivot.iter()) {
                    *v -= f * p;
                }
            }
            row[e] = 0.;
        }
        self.basic[self.ids[r]] = false;
        self.basic[e] = true;
        self.ids[r] = e;
    }
    // Locate the weighted price breakpoint without sorting distant offers.
    fn pivot_index(events: &mut [Break], mut need: f64) -> Option<(usize, f64)> {
        let mut lo = 0;
        let mut hi = events.len();
        while hi - lo > 9 {
            let mid = (lo + hi) >> 1;
            let last = hi - 1;
            if events[mid].lt(&events[lo]) {
                events.swap(lo, mid);
            }
            if events[last].lt(&events[mid]) {
                events.swap(mid, last);
            }
            if events[mid].lt(&events[lo]) {
                events.swap(lo, mid);
            }
            events.swap(mid, last);
            let pivot = events[last];
            let mut left = lo;
            let mut mass = 0.;
            for r in lo..last {
                let p = events[r];
                if p.lt(&pivot) {
                    mass += p.weight;
                    events.swap(r, left);
                    left += 1;
                }
            }
            events.swap(left, last);
            if need <= mass + 1e-10 && left > lo {
                hi = left;
            } else if need <= mass + pivot.weight + 1e-10 {
                return Some((left, (need - mass).max(0.)));
            } else {
                lo = left + 1;
                need -= mass + pivot.weight;
            }
        }
        for k in lo..hi {
            let mut j = k;
            for h in (k + 1)..hi {
                if events[h].lt(&events[j]) {
                    j = h;
                }
            }
            events.swap(j, k);
            if need <= events[k].weight + 1e-8 {
                return Some((k, need.max(0.)));
            }
            need -= events[k].weight;
        }
        None
    }
    fn restore(&mut self) -> bool {
        let n = self.m + self.ids.len();
        for _ in 0..(4 * n + 48) {
            let (mut worst, mut row, mut upper) = (EPS, usize::MAX, false);
            for (r, &b) in self.ids.iter().enumerate() {
                let j = self.pos[b];
                let left = self.bids[b].x[j] - self.x[b];
                let right = self.x[b] - self.bids[b].x[j + 1];
                if left > worst {
                    worst = left;
                    row = r;
                    upper = false;
                }
                if right > worst {
                    worst = right;
                    row = r;
                    upper = true;
                }
            }
            if row == usize::MAX {
                return true;
            }
            let l = self.ids[row];
            let sg = if upper { 1. } else { -1. };
            let a = &self.rows[row][..n];
            self.pos[l] += upper as usize;
            self.x[l] = self.bids[l].x[self.pos[l]];
            self.events.clear();
            // Pull successive segments from each offer only up to the amount
            // needed to satisfy this row. The remaining slopes cannot enter.
            let mut limit = f64::INFINITY;
            for j in 0..n {
                let coef = a[j] * sg;
                if coef.abs() < 1e-10 || (self.basic[j] && j != l) {
                    continue;
                }
                let q = &self.bids[j];
                let u = self.pos[j];
                let mut mass = 0.;
                let inv = 1. / coef;
                if coef > 0. {
                    for k in u..q.n {
                        let ratio = ((self.pi[j] - q.v[k]) * inv).max(0.);
                        if ratio > limit {
                            break;
                        }
                        let weight = (q.x[k + 1] - q.x[k]) * coef;
                        self.events.push(Break::new(ratio, weight, k, j, true));
                        mass += weight;
                        if mass >= worst {
                            limit = limit.min(ratio);
                            break;
                        }
                    }
                } else {
                    for k in (0..u).rev() {
                        let ratio = ((self.pi[j] - q.v[k]) * inv).max(0.);
                        if ratio > limit {
                            break;
                        }
                        let weight = (q.x[k] - q.x[k + 1]) * coef;
                        self.events.push(Break::new(ratio, weight, k, j, false));
                        mass += weight;
                        if mass >= worst {
                            limit = limit.min(ratio);
                            break;
                        }
                    }
                }
            }
            let Some((index, rest)) = Self::pivot_index(&mut self.events, worst) else {
                return false;
            };
            let chosen = self.events[index];
            let e = chosen.j();
            self.moves.clear();
            for event in &self.events[..index] {
                let j = event.j();
                let dx = event.weight / (sg * a[j]);
                self.moves.push((j, dx));
                if event.positive() {
                    self.pos[j] += 1
                } else {
                    self.pos[j] -= 1
                }
                self.x[j] += dx;
            }
            let dx = rest / (sg * a[e]);
            self.x[e] += dx;
            self.pos[e] = chosen.k();
            self.moves.push((e, dx));
            for (r, &b) in self.ids.iter().enumerate() {
                if r == row {
                    continue;
                }
                let other = &self.rows[r];
                let mut diff = 0.;
                for &(j, x) in &self.moves {
                    diff += x * other[j];
                }
                self.x[b] -= diff;
            }
            self.price_step(row, e, sg * chosen.ratio);
            self.pi[e] = self.bids[e].v[chosen.k()];
        }
        false
    }
    fn clear(&mut self, grid: &Grid, t: usize, batch: usize) -> bool {
        self.reset();
        let m = self.m;
        let base = &grid.base[t];
        let limits = &grid.limits;
        let l = limits.len();
        let incremental = m >= 14 && 3 * grid.useful[t].len() > l;
        if incremental {
            self.last.fill(0.);
            self.flow.copy_from_slice(base);
        }
        for _ in 0..64 {
            self.cuts.clear();
            let act = &self.x[..m];
            if incremental {
                for ((a, &x), row) in self
                    .last
                    .iter_mut()
                    .zip(act)
                    .zip(grid.transpose.chunks_exact(l))
                {
                    let diff = x - *a;
                    if diff != 0. {
                        for (f, z) in self.flow.iter_mut().zip(row) {
                            *f += diff * z;
                        }
                        *a = x;
                    }
                }
            }
            for &l in &grid.useful[t] {
                if self.active[l] {
                    continue;
                }
                let f = if incremental {
                    self.flow[l]
                } else {
                    base[l] + dot(&grid.pm[l * m..l * m + m], act)
                };
                let diff = f.abs() - limits[l];
                if diff > EPS {
                    self.cuts.push((diff / limits[l], l, f.signum()));
                }
            }
            if self.cuts.is_empty() {
                return true;
            }
            let k = batch.min(self.cuts.len());
            if k < self.cuts.len() {
                self.cuts
                    .select_nth_unstable_by(k, |a, b| b.0.total_cmp(&a.0));
            }
            for p in 0..k {
                let (_, l, sg) = self.cuts[p];
                // The upper bound on the same slack enforces the opposite flow limit.
                self.bids[m + self.ids.len()].x[1] = 2.0 * limits[l];
                self.add(l, sg, &grid.pm[l * m..l * m + m], limits[l] - sg * base[l]);
            }
            if !self.restore() {
                return false;
            }
        }
        false
    }
}
#[inline(always)]
fn dot(a: &[f64], b: &[f64]) -> f64 {
    let (mut v0, mut v1, mut v2, mut v3) = (0., 0., 0., 0.);
    let n = a.len().min(b.len());
    let end = n / 4 * 4;
    for (x, y) in a[..end].chunks_exact(4).zip(b[..end].chunks_exact(4)) {
        v0 += x[0] * y[0];
        v1 += x[1] * y[1];
        v2 += x[2] * y[2];
        v3 += x[3] * y[3];
    }
    let mut acc = (v0 + v2) + (v1 + v3);
    for k in end..n {
        acc += a[k] * b[k];
    }
    acc
}
fn transpose(pm: &[f64], m: usize, l: usize) -> Vec<f64> {
    let mut a = vec![0.; pm.len()];
    for (r, row) in pm.chunks_exact(m).enumerate() {
        for (c, &v) in row.iter().enumerate() {
            a[c * l + r] = v;
        }
    }
    a
}
struct Grid {
    pm: Vec<f64>,
    transpose: Vec<f64>,
    base: Vec<Vec<f64>>,
    limits: Vec<f64>,
    useful: Vec<Vec<usize>>,
}
// Normal stop-loss transform. Tabulate phi(x) - x Phi(-x) for x >= 0.
// Simpson's rule for the cumulative tail and linear interpolation in each interval.
const NOPT: usize = 192;
struct Options([f64; NOPT + 1]);
impl Options {
    fn new() -> Self {
        let mut opt = [0.; NOPT + 1];
        let density = |x: f64| 0.3989422804014327 * (-0.5 * x * x).exp();
        let mut probability = 0.5;
        let mut f = density(0.0);
        opt[0] = f;
        for i in 1..=NOPT {
            let x = i as f64 * (1.0 / 32.0);
            let nf = density(x);
            probability -= (f + 4.0 * density(x - 1.0 / 64.0) + nf) * (1.0 / 192.0);
            opt[i] = (nf - x * probability).max(0.0);
            f = nf;
        }
        Self(opt)
    }
    #[inline(always)]
    fn call(&self, spread: f64, sd: f64, scale: f64) -> f64 {
        let k = spread.abs() * scale;
        let intrinsic = spread.max(0.);
        if k >= NOPT as f64 {
            return intrinsic;
        }
        let j = k as usize;
        intrinsic + sd * (self.0[j] + (self.0[j + 1] - self.0[j]) * (k - j as f64))
    }
}

// For a battery with decreasing future marginal value g(x), charging can
// exercise every put above x up to x+C. Selling can exercise every call
// below x down to x-D. Differentiate those two integrals in x. The only
// terms that survive are at x and the two moving power limits. Averaging
// over a grid cell is exact for a piecewise-constant marginal curve.

#[inline(always)]
fn shift_options(opt: &[f64; G], j: usize, d: usize, w: f64, left: bool) -> f64 {
    if left {
        if j < d {
            return 0.;
        }
        let a = j - d;
        opt[a] * (1. - w) + if a > 0 { opt[a - 1] * w } else { 0. }
    } else {
        let a = j + d;
        if a >= G {
            return 0.;
        }
        opt[a] * (1. - w) + if a + 1 < G { opt[a + 1] * w } else { 0. }
    }
}

#[derive(Clone, Copy)]
struct Tune {
    rounds: usize,
    paths: usize,
    sigma: f64,
    common: f64,
    jumps: f64,
    smooth: usize,
    alpha: f64,
    final_mix: f64,
    damp: f64,
    charge: f64,
    discharge: f64,
    floor: f64,
    sigma_dp: f64,
    jump_dp: f64,
    premium: f64,
    salvage: f64,
    batch: usize,
    rollout: usize,
    decision: usize,
    recalc: usize,
    horizon: usize,
    adjust: f64,
    seed: u64,
    end: usize,
    tail_batch: usize,
    spread: f64,
    future_jump: f64,
    quad: usize,
    stage: usize,
    idio: f64,
    qjump: f64,
    var: f64,
    global: f64,
    local: f64,
    cross: f64,
    tilt: f64,
    slope: f64,
    react: f64,
    gate: f64,
    pred: f64,
    td: f64,
    boot: f64,
    safe: f64,
    orig: f64,
    teacher: f64,
    cap: f64,
    pass: usize,
    post: f64,
    warmup: f64,
    lategain: f64,
    earlygain: f64,
    contour: f64,
    hold: f64,
    focus: usize,
    bidir: f64,
    between: f64,
    blend: f64,
    nearest: f64,
    center: f64,
    window: f64,
    rep: usize,
    repeat: f64,
}
impl Tune {
    fn profile(ch: &Challenge) -> Result<Self> {
        let i = match ch.num_batteries {
            10 => 0,
            20 => 1,
            40 => 2,
            60 => 3,
            100 => 4,
            _ => return Err(anyhow::anyhow!("Unsupported fleet size")),
        };
        Ok(Self {
            rounds: [2usize, 3usize, 3usize, 3usize, 3usize][i].min(32),
            paths: 2usize.clamp(1, 32),
            sigma: [0.9625432, 0.861679, 0.9700912, 0.9700912, 0.9293467][i],
            common: [0.70336, 0.6364182, 0.6999906, 0.6999906, 0.6921113][i],
            jumps: [0.0, 0.0, 1.0, 1.0, 1.0][i],
            smooth: [0usize, 1usize, 2usize, 2usize, 2usize][i].min(18),
            alpha: [0.4566955, 0.2550626, 0.6602394, 0.6602394, 0.6180112][i],
            final_mix: [0.6779885, 0.9352927, 0.7376255, 0.7376255, 0.7976778][i],
            damp: [0.9747154, 0.9624162, 0.9500823, 0.9500823, 0.78][i],
            charge: [1.0349205, 0.9712753, 1.0284097, 1.0284097, 0.8584106][i],
            discharge: [1.0023357, 0.9769186, 0.9884594, 0.9884594, 0.7472278][i],
            floor: [0.7619032, 0.8346481, 0.7590519, 0.7590519, 0.6791387][i],
            sigma_dp: [0.9096149, 0.9530505, 1.03, 0.98, 0.7644527][i],
            jump_dp: [1.0737444, 1.2013318, 0.92, 0.76, 0.846385][i],
            premium: [0.953457, 1.0340325, 0.7007594, 0.7007594, 0.4505059][i],
            salvage: 0.0,
            batch: 3usize.clamp(1, 12),
            rollout: 1usize,
            decision: 0usize,
            recalc: [6usize, 12usize, 0usize, 0usize, 0usize][i],
            horizon: [18usize, 18usize, 24usize, 24usize, 24usize][i],
            adjust: [1.0007592, 0.9922913, 1.0, 0.999, 0.9961813][i],
            seed: 0usize as u64,
            end: [5usize, 4usize, 2usize, 0usize, 0usize][i].min(12),
            tail_batch: 6usize.clamp(1, 32),
            spread: 0.0,
            future_jump: 1.0,
            quad: 2usize,
            stage: 0usize,
            idio: [1.4427476, 1.2148856, 1.3202739, 1.3202739, 1.3165951][i],
            qjump: [0.1477177, 1.3854066, 0.5067963, 0.5067963, 0.3108929][i],
            var: [0.9413793, 1.255164, 0.556378, 0.556378, 0.6170995][i],
            global: 0.0,
            local: 0.0,
            cross: 0.0,
            tilt: 0.0,
            slope: 0.0,
            react: 0.0,
            gate: 0.0,
            pred: [0.0, 0.0, 0.27, 0.0, 0.0][i],
            td: [0.0, 0.0, 0.48, 0.0, 0.0][i],
            boot: 0.0,
            safe: [0.4, 0.4, 0.12, 0.66, 0.66][i],
            orig: 0.0,
            teacher: [0.0, 0.0, 0.14, 0.0, 0.0][i],
            cap: 16.0,
            pass: [2usize, 2usize, 1usize, 1usize, 1usize][i],
            post: [0.8, 0.8, 0.85, 0.96, 1.0][i],
            warmup: 0.0,
            lategain: [1.0, 1.0, 1.0, 1.0, 0.77][i],
            earlygain: 1.0,
            contour: [0.0, 0.0, 0.0, 0.0, -0.0271366][i],
            hold: [0.0, 0.0, 0.0, 0.0, -0.4522697][i],
            focus: [0usize, 0usize, 0usize, 0usize, 62usize][i],
            bidir: 0.0,
            between: 0.5,
            blend: 0.0,
            nearest: 0.0,
            center: [0.56, 0.56, 0.3, 0.3, 0.3][i],
            window: 0.05,
            rep: 1usize.clamp(1, 3),
            repeat: 0.6,
        })
    }
}
#[derive(Clone, Copy, Default)]
struct Bus {
    node: usize,
    power: f64,
}
#[derive(Clone, Copy, Default)]
struct Forecast {
    da: f64,
    prob: f64,
    ac: f64,
    ad: f64,
}
struct Model {
    grid: Grid,
    units: Vec<Bus>,
    mapping: Vec<usize>,
    forecasts: Vec<Forecast>,
    sd: f64,
    jump: f64,
    jump_mean: f64,
    bulk: f64,
    tail: f64,
    h: usize,
    opt: Options,
}
impl Model {
    fn new(ch: &Challenge) -> Self {
        let net = &ch.network;
        let h = ch.num_steps;
        let mut nodes = vec![usize::MAX; net.num_nodes];
        let mut units = vec![];
        let mut mapping = vec![];
        for b in &ch.batteries {
            if nodes[b.node] == usize::MAX {
                nodes[b.node] = units.len();
                units.push(Bus {
                    node: b.node,
                    power: 0.,
                });
            }
            let i = nodes[b.node];
            units[i].power += b.power_discharge_mw;
            mapping.push(i);
        }
        let m = units.len();
        let l = net.flow_limits.len();
        let limits: Vec<_> = net.flow_limits.iter().map(|v| v - 2e-6).collect();
        let mut pm = Vec::with_capacity(m * l);
        let mut bulk = vec![0.; l];
        let mut arm = vec![0.; l];
        let mut reach = vec![0f64; m];
        for (j, row) in net.ptdf.iter().enumerate() {
            for (i, b) in units.iter().enumerate() {
                let p = row[b.node] - row[net.slack_bus];
                pm.push(p);
                reach[i] = reach[i].max(p.abs());
                bulk[j] += p * b.power;
                arm[j] += p.abs() * b.power;
            }
        }
        let mut base = Vec::with_capacity(h);
        let mut useful = Vec::with_capacity(h);
        let mut forecasts = vec![Forecast::default(); h * m];
        let mut quiet = vec![1.; m];
        let mut links = vec![vec![]; l];
        for (k, a) in pm.chunks_exact(m).enumerate() {
            for (i, &v) in a.iter().enumerate() {
                if v.abs() > reach[i] * 0.1 {
                    links[k].push(i);
                }
            }
        }
        let mut dc = vec![1.0f64; m];
        let mut dd = vec![1.0f64; m];
        for t in 0..h {
            let mut flow = Vec::with_capacity(l);
            let mut idx = vec![];
            for (i, b) in units.iter().enumerate() {
                forecasts[t * m + i] = Forecast {
                    da: ch.market.day_ahead_prices[t][b.node],
                    prob: 1. - quiet[i],
                    ac: 1.,
                    ad: 1.,
                };
            }
            quiet.fill(1.);
            dc.fill(1.);
            dd.fill(1.);
            for k in 0..l {
                let f = dot(&net.ptdf[k], &ch.exogenous_injections[t]);
                let lim = limits[k];
                flow.push(f);
                if f.abs() + arm[k] > lim {
                    idx.push(k);
                    let z = bulk[k];
                    if z.abs() > 1e-10 {
                        let r = if z > 0. { f } else { -f };
                        let ac = (lim + r) / z.abs();
                        let ad = (lim - r) / z.abs();
                        if ac < 1. || ad < 1. {
                            for &i in &links[k] {
                                dc[i] = dc[i].min(ac);
                                dd[i] = dd[i].min(ad);
                            }
                        }
                    }
                }
                let x = f / (net.flow_limits[k] * net.congestion_threshold);
                let q = x * x;
                let q2 = q * q;
                let no = (1. - q2 * q2 * q).max(0.);
                let (u, v) = net.lines[k];
                if nodes[u] != usize::MAX {
                    quiet[nodes[u]] *= no;
                }
                if nodes[v] != usize::MAX {
                    quiet[nodes[v]] *= no;
                }
            }
            for i in 0..m {
                forecasts[t * m + i].ac = dc[i];
                forecasts[t * m + i].ad = dd[i];
            }
            base.push(flow);
            useful.push(idx);
        }
        let p = &ch.market.params;
        let jump_mean = p.tail_index / (p.tail_index - 1.);
        let tail = jump_mean * 0.1f64.powf(-1. / p.tail_index);
        let bulk = (jump_mean - 0.1 * tail) / 0.9;
        Self {
            grid: Grid {
                transpose: transpose(&pm, m, l),
                pm,
                base,
                limits,
                useful,
            },
            units,
            mapping,
            forecasts,
            sd: p.volatility,
            jump: p.jump_probability,
            jump_mean,
            bulk,
            tail,
            h,
            opt: Options::new(),
        }
    }
    fn energy(&self, ch: &Challenge, st: &State, s: &mut [f64]) {
        s.fill(0.);
        for (j, b) in ch.batteries.iter().enumerate() {
            s[self.mapping[j]] += st.socs[j] - b.soc_min_mwh;
        }
        for (x, u) in s.iter_mut().zip(&self.units) {
            *x = (*x / (u.power * 3.2)).clamp(0., 1.);
        }
    }
}
const PREM_MEAN: f64 = 7.978845608028654;
type Curve = [f64; G];

fn bellman(model: &Model, cfg: Tune, f: Forecast, shadow: f64, prior: &Curve, out: &mut Curve) {
    let da = f.da;
    let dc = (CHARGE * G as f64) * cfg.charge * (cfg.floor + (1. - cfg.floor) * f.ac);
    let dd = (SELL * G as f64) * cfg.discharge * (cfg.floor + (1. - cfg.floor) * f.ad);
    let (ic, id) = (dc as usize, dd as usize);
    let (wc, wd) = (dc - ic as f64, dd - id as f64);
    let pp = f.prob * cfg.premium;
    let prem = pp * PREM_MEAN;
    let sd = da * model.sd * cfg.sigma_dp;
    let scale = 32. / sd.max(1e-10);
    let mu = da - shadow * cfg.damp;
    let tv = (sd * sd + 200. - PREM_MEAN * PREM_MEAN).sqrt();
    let pscale = 32. / tv;
    let jump = model.jump * cfg.jump_dp;
    let expected = mu + prem + jump * da * model.jump_mean;
    let price_call = |strike: f64| {
        let z = mu - strike;
        let base = model.opt.call(z, sd, scale);
        let normal = if pp < 0.0001 {
            base + prem * (z > 0.) as usize as f64
        } else {
            let high = model.opt.call(z + PREM_MEAN, tv, pscale);
            base + pp * (high - base)
        };
        let spike =
            0.9 * (z + prem + da * model.bulk).max(0.) + 0.1 * (z + prem + da * model.tail).max(0.);
        normal + jump * (spike - normal)
    };
    let (mut sell, mut buy) = ([0.; G], [0.; G]);
    for j in 0..G {
        sell[j] = ED * price_call(prior[j] / ED + TX);
        let k = prior[j] * EC - TX;
        buy[j] = (price_call(k) + k - expected).max(0.) / EC;
    }
    let mut bound = f64::INFINITY;
    for j in 0..G {
        let a = sell[j] - shift_options(&sell, j, id, wd, true);
        let d = buy[j] - shift_options(&buy, j, ic, wc, false);
        bound = (prior[j] + a - d).max(0.).min(bound);
        out[j] = bound;
    }
}
#[inline]
fn bid(b: &mut Bid, price: f64, s: f64, power: f64, g: &Curve, mode: usize, adjust: f64) {
    b.n = 0;
    let p = s * G as f64;
    let c = (p + CHARGE * G as f64).min(G as f64);
    let d = (p - SELL * G as f64).max(0.);
    let pc = power / (G as f64 * CHARGE);
    let pd = power / (G as f64 * SELL);
    b.x[0] = (p - c) * pc;
    let mut x = c;
    for (target, scale, loss, factor) in [(p, pc, TX, EC), (d, pd, -TX, 1. / ED)] {
        let mut area = 0.;
        let start = x;
        while x > target + 1e-10 {
            let j = (x.ceil() as usize).saturating_sub(1).min(G - 1);
            let left = (j as f64).max(target);
            if mode == 0 {
                b.push((p - left) * scale, price + loss - adjust * factor * g[j]);
            } else {
                area += g[j] * (x - left);
            }
            x = left;
        }
        if mode != 0 && start - target > 1e-10 {
            b.push(
                (p - target) * scale,
                price + loss - adjust * factor * area / (start - target),
            );
        }
        x = target;
    }
}
// Pseudorandom scenarios are independent of the hidden real-time path.
#[inline]
fn mix(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58476d1ce4e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}
#[inline]
fn uniform(k: u64) -> f64 {
    ((mix(k) >> 11) as f64 + 0.5) * (1. / 9007199254740992.)
}
#[inline]
fn normal(k: u64) -> f64 {
    let u = uniform(k);
    (-2. * u.ln()).sqrt() * (6.283185307179586 * uniform(k ^ 0xd1b54a32d192ed03)).cos()
}
struct Plan {
    net: &'static Net,
    model: Model,
    cfg: Tune,
    lp: Market,
    zones: Corridors,
    group: Reservoir,
    curves: Vec<Curve>,
    shadow: Vec<f64>,
    state: Vec<f64>,
    scratch: Vec<f64>,
    variance: Vec<f64>,
    vol: Vec<f64>,
    anchor: Vec<f64>,
    expected: Vec<f64>,
}
impl Plan {
    fn new(ch: &Challenge, cfg: Tune) -> Self {
        let model = Model::new(ch);
        let m = model.units.len();
        let h = model.h;
        let mut curves = vec![[0.; G]; (h + 1) * m];
        if cfg.salvage != 0. {
            for i in 0..m {
                let w = h.saturating_sub(24);
                let px =
                    (w..h).map(|t| model.forecasts[t * m + i].da).sum::<f64>() / (h - w) as f64;
                curves[h * m + i].fill(px * cfg.salvage);
            }
        }
        let zones = Corridors::new(ch, &model);
        let group = Reservoir::new(&model, &zones);
        let mut obj = Self {
            net: match ch.num_batteries {
                10 => &NET1,
                20 => &NET2,
                40 => &NET3,
                60 => &NET4,
                100 => &NET5,
                _ => unreachable!(),
            },
            model,
            cfg,
            zones,
            group,
            lp: Market::new(m, ch.network.lines.len()),
            curves,
            shadow: vec![0.; m * h],
            state: vec![0.; m],
            scratch: vec![0.; m * h],
            variance: vec![0.; m * h],
            vol: vec![1.; m * h],
            anchor: vec![0.5; m * h],
            expected: vec![0.; m * h],
        };
        obj.tables(0, h);
        obj
    }
    fn tables(&mut self, t0: usize, end: usize) {
        let m = self.model.units.len();
        let model = &self.model;
        for t in (t0..end).rev() {
            let (a, b) = self.curves.split_at_mut((t + 1) * m);
            for i in 0..m {
                let j = t * m + i;
                let mut c = self.cfg;
                c.sigma_dp *= self.vol[j];
                bellman(
                    model,
                    c,
                    model.forecasts[j],
                    self.shadow[j],
                    &b[i],
                    &mut a[j],
                );
            }
        }
    }
    fn simulate(&mut self, ch: &Challenge, st: &State, stop: usize, rnd: u64, w: f64) {
        let model = &self.model;
        let m = model.units.len();
        let cfg = self.cfg;
        model.energy(ch, st, &mut self.state);
        let common = cfg.common.clamp(0., 1.).sqrt();
        let idio = (1. - cfg.common.clamp(0., 1.)).sqrt();
        let rp = (rnd + cfg.seed).wrapping_mul(0x9e3779b97f4a7c15);
        for t in st.time_step..stop {
            let z = rp ^ (((t + 1) as u64) << 20);
            let zc = if rnd == 0 { 0. } else { common * normal(z) };
            for i in 0..m {
                let k = t * m + i;
                self.expected[k] += w * self.state[i];
                let b = model.units[i];
                let f = model.forecasts[k];
                let mut price = f.da + PREM_MEAN * f.prob;
                if t == st.time_step {
                    price = st.rt_prices[b.node];
                } else if rnd != 0 {
                    let hash = z ^ (b.node as u64 + 1);
                    price += f.da * model.sd * cfg.sigma * (zc + idio * normal(hash));
                    if cfg.jumps > 0. && uniform(hash ^ 0x3ab1d115) < model.jump * cfg.jumps {
                        price += f.da * model.jump_mean;
                    }
                }
                bid(
                    &mut self.lp.bids[i],
                    price,
                    self.state[i],
                    b.power,
                    &self.curves[k + m],
                    cfg.rollout,
                    1.,
                );
            }
            if !self.lp.clear(&model.grid, t, cfg.batch) {
                continue;
            }
            for i in 0..m {
                let b = model.units[i];
                let u = self.lp.x[i] / b.power;
                self.state[i] =
                    (self.state[i] - u * if u >= 0. { SELL } else { CHARGE }).clamp(0., 1.);
                self.scratch[t * m + i] += w * self.lp.pi[i];
            }
        }
    }
    // Conditional on a market-wide shock, integrate private price uncertainty
    // directly into the bus offer. Each branch contributes its probability
    // times its MW increments. The resulting concave bid is the value of
    // dispatch when the network constrains conditional expected net injection.
    fn forecast_clear(&mut self, ch: &Challenge, st: &State, stop: usize, mode: usize) {
        let cfg = self.cfg;
        let model = &self.model;
        let m = model.units.len();
        model.energy(ch, st, &mut self.state);
        let common = cfg.common.clamp(0., 1.).sqrt();
        let ind = (1. - cfg.common.clamp(0., 1.)).sqrt();
        let branches: &[(f64, f64)] = match mode {
            1 => &[(0., 1.)],
            2 => &[(-1., 0.5), (1., 0.5)],
            3 => &[(-1.41421356237, 0.25), (0., 0.50), (1.41421356237, 0.25)],
            _ => &[
                (-2.02018, 0.09),
                (-0.86291, 0.20),
                (0., 0.42),
                (0.86291, 0.20),
                (2.02018, 0.09),
            ],
        };
        let mut delta = vec![0.; m];
        let mut dev = vec![0.; m];
        let mut starts = vec![0.; m];
        let mut sells = vec![[0.; SEG]; m];
        for t in st.time_step..stop {
            let k = t * m;
            for i in 0..m {
                self.expected[k + i] = self.state[i];
                let b = model.units[i];
                let f = model.forecasts[k + i];
                let p = if t == st.time_step {
                    st.rt_prices[b.node]
                } else {
                    f.da + PREM_MEAN * f.prob
                };
                bid(
                    &mut self.lp.bids[i],
                    p,
                    self.state[i],
                    b.power,
                    &self.curves[k + i + m],
                    1,
                    1.,
                );
                let q = &mut self.lp.bids[i];
                let mut merged = [(0.0f64, 0.0f64, 0.0f64); SEG];
                let mut n = 0;
                let sd = cfg.idio * ind * f.da * model.sd;
                let jp = (cfg.qjump * model.jump).clamp(0., 0.2);
                for j in 0..q.n {
                    let width = q.x[j + 1] - q.x[j];
                    let rate = if q.x[j + 1] > 1e-8 { SELL } else { CHARGE };
                    let mut insert = |shock: f64, w: f64| {
                        if w <= 0.0 {
                            return;
                        }
                        let v = q.v[j] + shock;
                        let mut a = n;
                        while a > 0 && merged[a - 1].0 < v {
                            merged[a] = merged[a - 1];
                            a -= 1;
                        }
                        merged[a] = (v, w * width, rate);
                        n += 1;
                    };
                    if t == st.time_step {
                        insert(0., 1.);
                    } else {
                        if sd < 0.00001 {
                            insert(0., 1. - jp);
                        } else {
                            insert(sd * 1.35, 0.25 * (1. - jp));
                            insert(0., 0.5 * (1. - jp));
                            insert(-sd * 1.35, 0.25 * (1. - jp));
                        }
                        if jp > 0. {
                            insert(f.da * model.jump_mean, jp);
                        }
                    }
                }
                let mut x = q.x[0];
                starts[i] = x * CHARGE;
                q.n = 0;
                for &(v, w, g) in &merged[..n] {
                    q.v[q.n] = v;
                    x += w;
                    sells[i][q.n] = g;
                    q.n += 1;
                    q.x[q.n] = x;
                }
                delta[i] = 0.;
                dev[i] = 0.;
            }
            let mut previous = 0.;
            let scenarios = if t == st.time_step {
                &[(0., 1.)][..]
            } else {
                branches
            };
            for &(z, p) in scenarios {
                for i in 0..m {
                    let amp = cfg.sigma * model.sd * model.forecasts[k + i].da * common;
                    let d = (z - previous) * amp;
                    let q = &mut self.lp.bids[i];
                    for v in &mut q.v[..q.n] {
                        *v += d;
                    }
                }
                previous = z;
                if !self.lp.clear(&model.grid, t, cfg.batch) {
                    continue;
                }
                for i in 0..m {
                    let x = self.lp.x[i];
                    let q = &self.lp.bids[i];
                    let mut y = starts[i];
                    for j in 0..q.n {
                        y += (x.min(q.x[j + 1]) - q.x[j]).max(0.) * sells[i][j];
                        if x <= q.x[j + 1] {
                            break;
                        }
                    }
                    delta[i] -= p * y / model.units[i].power;
                    let l = self.lp.pi[i];
                    self.scratch[k + i] += p * l;
                    let shock = z * cfg.sigma * model.sd * model.forecasts[k + i].da * common;
                    dev[i] += p * l * (l - 2. * shock);
                }
            }
            for i in 0..m {
                let v = (model.forecasts[k + i].da * model.sd).max(1.);
                let l = self.scratch[k + i];
                self.variance[k + i] = ((dev[i] - l * l) / (v * v)).clamp(-0.92, 1.);
                self.state[i] = (self.state[i] + delta[i]).clamp(0., 1.);
            }
        }
    }
    fn update(&mut self, ch: &Challenge, st: &State, stop: usize, rounds: usize) {
        let cfg = self.cfg;
        let m = self.model.units.len();
        let start = st.time_step;
        for r in 0..rounds {
            self.scratch[start * m..stop * m].fill(0.);
            self.expected[start * m..stop * m].fill(0.);
            let last = r + 1 == rounds;
            let quad = if last || start != 0 {
                cfg.quad
            } else {
                cfg.stage
            };
            if quad != 0 {
                self.forecast_clear(ch, st, stop, quad);
            } else if !last && start == 0 {
                self.simulate(ch, st, stop, 0, 1.);
            } else {
                for p in 1..=cfg.paths {
                    self.simulate(
                        ch,
                        st,
                        stop,
                        (p + start + r * 17) as u64,
                        1. / cfg.paths as f64,
                    );
                }
            }
            let mix = if start == 0 && r == 0 {
                1.
            } else if last {
                cfg.final_mix
            } else {
                cfg.alpha
            };
            for t in start..stop {
                let a = t.saturating_sub(cfg.smooth).max(start);
                let b = (t + cfg.smooth + 1).min(stop);
                for i in 0..m {
                    let mut sum = 0.;
                    for q in a..b {
                        sum += self.scratch[q * m + i];
                    }
                    let k = t * m + i;
                    if cfg.var != 0. && quad != 0 {
                        let mut v = 0.;
                        for q in a..b {
                            v += self.variance[q * m + i];
                        }
                        let f = (1. + cfg.var * v / (b - a) as f64).clamp(0.06, 2.).sqrt();
                        self.vol[k] += mix * (f - self.vol[k]);
                    }
                    self.anchor[k] += mix * (self.expected[k] - self.anchor[k]);
                    self.shadow[k] += mix * (sum / (b - a) as f64 - self.shadow[k]);
                }
            }
            self.tables(start, stop);
        }
    }
    fn act(&mut self, ch: &Challenge, st: &State) -> Result<Vec<f64>> {
        let t = st.time_step;
        let h = self.model.h;
        let cfg = self.cfg;
        if t == 0 {
            self.update(ch, st, h, cfg.rounds);
        } else if cfg.recalc > 0 && t % cfg.recalc == 0 && t + 2 < h {
            self.update(ch, st, (t + cfg.horizon).min(h), 1);
        }
        let m = self.model.units.len();
        self.model.energy(ch, st, &mut self.state);
        if t + cfg.end >= h && t + 1 < h {
            if let Some(arr) = finish(&self.model, st, &self.state, cfg) {
                let mut u = vec![0.; ch.num_batteries];
                let mut feasible = true;
                for (j, b) in ch.batteries.iter().enumerate() {
                    let i = self.model.mapping[j];
                    let (lo, hi) = st.action_bounds[j];
                    let x = arr[i] * b.power_discharge_mw / self.model.units[i].power;
                    u[j] = x.clamp(lo, hi);
                    if (u[j] - x).abs() > 1e-8 {
                        feasible = false;
                    }
                }
                if feasible {
                    return Ok(u);
                }
            }
        }
        let mut gap = 0.;
        let mut offset = 0.;
        let mut capacity = 0.;
        let mut avg = 0.;
        for (i, b) in self.model.units.iter().enumerate() {
            let k = t * m + i;
            gap += b.power * (self.state[i] - self.anchor[k]);
            offset += b.power * (self.state[i] - 0.5);
            avg += b.power * self.shadow[k];
            capacity += b.power;
        }
        gap /= capacity;
        offset /= capacity;
        avg /= capacity;
        for (i, b) in self.model.units.iter().enumerate() {
            let k = t * m + i;
            let c = &self.curves[k + m];
            let s = self.state[i];
            let d = s - self.anchor[k];
            let shape = c[G / 5] - c[G - 1 - G / 5];
            let urgency = (1. + cfg.gate * ((h - t).min(24) as f64 / 24. - 1.));
            let change = cfg.global * gap
                + cfg.local * d
                + cfg.cross * offset
                + cfg.tilt * (s - 0.5)
                + cfg.slope * shape * (gap - d)
                + cfg.react * (self.shadow[k] - avg);
            bid(
                &mut self.lp.bids[i],
                st.rt_prices[b.node] + urgency * change,
                s,
                b.power,
                c,
                cfg.decision,
                cfg.adjust,
            );
        }
        if t + 1 < h
            && (cfg.pred != 0.
                || cfg.td != 0.
                || cfg.boot != 0.
                || cfg.safe != 0.
                || cfg.orig != 0.
                || cfg.teacher != 0.)
        {
            self.adjust_bids(t);
        }
        let ok = self.lp.clear(&self.model.grid, t, cfg.batch);
        let mut actions = vec![0.; ch.num_batteries];
        if ok {
            for (j, b) in ch.batteries.iter().enumerate() {
                let i = self.model.mapping[j];
                let (lo, hi) = st.action_bounds[j];
                actions[j] =
                    (self.lp.x[i] * b.power_discharge_mw / self.model.units[i].power).clamp(lo, hi);
            }
        }
        Ok(actions)
    }
}
pub fn solve_challenge(
    ch: &Challenge,
    save: &dyn Fn(&Solution) -> Result<()>,
    _hp: &Option<Map<String, Value>>,
) -> Result<()> {
    let cfg = Tune::profile(ch)?;
    let plan = std::cell::RefCell::new(Plan::new(ch, cfg));
    let sol = ch.grid_optimize(&|c, s| plan.borrow_mut().act(c, s))?;
    save(&sol)
}
pub fn help() {
    println!("Tidal energy arbitrage, defaults on all scenarios.");
}
// Clear all remaining intervals together. Storage bounds are additional rows
// with one nonnegative slack for the distance between the two energy limits.
// Future offers can be split into quantiles of the uncertain price.
fn finish(model: &Model, st: &State, soc: &[f64], cfg: Tune) -> Option<Vec<f64>> {
    let m = model.units.len();
    let first = st.time_step;
    let len = model.h - first;
    let n = len * m * 2;
    let lines = model.grid.limits.len();
    let mut lp = Market::new(n, (m + lines) * len);
    for r in 0..len {
        let t = first + r;
        for (i, b) in model.units.iter().enumerate() {
            let j = (r * m + i) * 2;
            let f = model.forecasts[t * m + i];
            let p = if r == 0 {
                st.rt_prices[b.node]
            } else {
                f.da * (1. + model.jump * model.jump_mean * cfg.future_jump) + PREM_MEAN * f.prob
            };
            let spread = cfg.spread * f.da * model.sd;
            let mut buy = Bid::EMPTY;
            let mut sell = Bid::EMPTY;
            if r == 0 || spread < 1e-6 {
                buy.push(b.power, -p - TX);
                sell.push(b.power, p - TX);
            } else {
                for (w, z) in [(0.25, 1.27111), (0.75, 0.), (1., -1.27111)] {
                    buy.push(w * b.power, -p - TX + spread * z);
                    sell.push(w * b.power, p - TX + spread * z);
                }
            }
            lp.bids[j] = sell;
            lp.bids[j + 1] = buy;
        }
    }
    lp.reset();
    let mut coeff = vec![0.; n];
    let mut a = vec![0.; m];
    let mut remaining = vec![0.; m];
    let mut candidates = Vec::<(f64, usize, f64)>::with_capacity(n);
    for _ in 0..72 {
        candidates.clear();
        remaining.copy_from_slice(soc);
        for r in 0..len {
            let t = first + r;
            for i in 0..m {
                let j = (r * m + i) * 2;
                let b = model.units[i];
                a[i] = lp.x[j] - lp.x[j + 1];
                remaining[i] += (CHARGE * lp.x[j + 1] - SELL * lp.x[j]) / b.power;
                let k = r * (m + lines) + i;
                if !lp.active[k] {
                    if remaining[i] < -1e-9 {
                        candidates.push((-remaining[i], k, 1.));
                    } else if remaining[i] > 1. + 1e-9 {
                        candidates.push((remaining[i] - 1., k, -1.));
                    }
                }
            }
            for &line in &model.grid.useful[t] {
                let k = r * (m + lines) + m + line;
                if lp.active[k] {
                    continue;
                }
                let flow =
                    model.grid.base[t][line] + dot(&a, &model.grid.pm[line * m..line * m + m]);
                let lim = model.grid.limits[line];
                if flow.abs() > lim + EPS {
                    candidates.push((flow.abs() / lim - 1., k, flow.signum()));
                }
            }
        }
        if candidates.is_empty() {
            return Some((0..m).map(|i| lp.x[i * 2] - lp.x[i * 2 + 1]).collect());
        }
        let cnt = candidates.len().min(cfg.tail_batch);
        if cnt < candidates.len() {
            candidates.select_nth_unstable_by(cnt, |a, b| b.0.total_cmp(&a.0));
        }
        for &(_, k, sign) in &candidates[..cnt] {
            let r = k / (m + lines);
            let idx = k % (m + lines);
            coeff.fill(0.);
            let rhs;
            let width;
            if idx < m {
                for step in 0..=r {
                    let j = (step * m + idx) * 2;
                    coeff[j] = 1.;
                    coeff[j + 1] = -CHARGE / SELL;
                }
                width = model.units[idx].power / SELL;
                rhs = width * if sign > 0. { soc[idx] } else { 1. - soc[idx] };
            } else {
                let line = idx - m;
                let lim = model.grid.limits[line];
                for i in 0..m {
                    let j = (r * m + i) * 2;
                    coeff[j] = model.grid.pm[line * m + i];
                    coeff[j + 1] = -coeff[j];
                }
                width = 2. * lim;
                rhs = lim - sign * model.grid.base[first + r][line];
            }
            lp.bids[n + lp.ids.len()].x[1] = width;
            lp.add(k, sign, &coeff, rhs);
        }
        if !lp.restore() {
            return None;
        }
    }
    None
}

// These inputs use the committed inventory after a dispatch and only the plan
// formed before the next prices arrive. All MW statistics are capacity weighted.
const NF: usize = 48;
type Inputs = [f64; NF];
#[derive(Clone, Copy)]
struct Fleet {
    total: f64,
    mean: f64,
    expected: f64,
    disp: f64,
    shadow: f64,
    price: f64,
    marg: f64,
    empty: f64,
    full: f64,
    chg: f64,
    dis: f64,
}
fn interpolate(c: &Curve, s: f64) -> f64 {
    let k = (s * G as f64 - 0.5).clamp(0., (G - 1) as f64);
    let j = k as usize;
    c[j] + (k - j as f64) * (c[(j + 1).min(G - 1)] - c[j])
}
impl Plan {
    fn fleet(&self, t: usize, state: &[f64]) -> Fleet {
        let m = self.model.units.len();
        let (mut total, mut avg, mut expected, mut var, mut shadow, mut price, mut marginal) =
            (0., 0., 0., 0., 0., 0., 0.);
        let (mut empty, mut full, mut chg, mut dis) = (0., 0., 0., 0.);
        for (i, b) in self.model.units.iter().enumerate() {
            let k = t * m + i;
            let p = b.power;
            let s = state[i];
            let f = self.model.forecasts[k];
            total += p;
            avg += p * s;
            expected += p * self.anchor[k];
            var += p * s * s;
            shadow += p * self.shadow[k];
            price += p * f.da;
            marginal += p * interpolate(&self.curves[k], s);
            empty += p * (1. - s / SELL).max(0.);
            full += p * (1. - (1. - s) / CHARGE).max(0.);
            chg += p * f.ac;
            dis += p * f.ad;
        }
        let mean = avg / total;
        Fleet {
            total,
            mean,
            expected: expected / total,
            disp: (var / total - mean * mean).max(0.).sqrt(),
            shadow: shadow / total,
            price: price / total,
            marg: marginal / total,
            empty: empty / total,
            full: full / total,
            chg: chg / total,
            dis: dis / total,
        }
    }
    fn hints(&self, t: usize, i: usize, s: f64, fleet: Fleet) -> Inputs {
        let m = self.model.units.len();
        let k = t * m + i;
        let left = self.model.h - t;
        let a = self.anchor[k];
        let f = self.model.forecasts[k];
        let g = &self.curves[k];
        let v = interpolate(g, s);
        let hot = interpolate(g, (s + CHARGE).min(1.));
        let cold = interpolate(g, (s - SELL).max(0.));
        let b = self.model.units[i];
        let mut row = [0.; NF];
        row[..30].copy_from_slice(&[
            v,
            hot - v,
            cold - v,
            g[0] - v,
            g[G - 1] - v,
            g[G / 2] - v,
            s,
            s - a,
            a,
            fleet.mean,
            fleet.mean - fleet.expected,
            s - fleet.mean,
            fleet.disp,
            fleet.empty,
            fleet.full,
            self.shadow[k],
            self.vol[k],
            f.da - v,
            f.prob,
            f.ac,
            f.ad,
            b.power,
            b.power / fleet.total,
            fleet.shadow,
            fleet.price - v,
            fleet.marg - v,
            fleet.chg,
            fleet.dis,
            self.model.sd,
            1. / (left as f64),
        ]);
        for (r, (a1, a2)) in [(0, 4), (4, 14), (14, 32)].iter().enumerate() {
            let lo = (*a1).min(left - 1);
            let hi = (*a2).min(left);
            let mut da = 0.;
            let mut sh = 0.;
            let mut vmax = 0.;
            let mut up = 0.;
            let mut dn = 0.;
            for dt in lo..hi {
                let j = k + dt * m;
                let f = self.model.forecasts[j];
                da += f.da + PREM_MEAN * f.prob;
                sh += self.shadow[j];
                vmax += self.vol[j];
                up += f.ac;
                dn += f.ad;
            }
            let n = (hi - lo) as f64;
            let x = 30 + 6 * r;
            row[x..x + 6].copy_from_slice(&[
                da / n - v,
                sh / n,
                vmax / n,
                up / n,
                dn / n,
                self.anchor[k + (hi - 1) * m] - a,
            ]);
        }
        row
    }
}

// Grid couplings and long-horizon availability. Modelled using line sensitivities,
// explicitly known injections and the planned inventory path, independent of prices yet to arrive.
const F7: usize = 80;
struct Neighbour {
    l: usize,
    sign: f64,
    loading: f64,
    pivot: f64,
    pressure: f64,
    weights: Vec<(usize, f64)>,
}
struct Corridors {
    map: Vec<Neighbour>,
    flow: Vec<(f64, f64)>,
    reserve: Vec<(f64, f64)>,
}
impl Corridors {
    fn new(ch: &Challenge, model: &Model) -> Self {
        let m = model.units.len();
        let grid = &model.grid;
        let total = model.units.iter().map(|b| b.power).sum::<f64>();
        let slack = ch.network.slack_bus;
        let free = model
            .units
            .iter()
            .filter(|b| b.node == slack)
            .map(|b| b.power)
            .sum::<f64>();
        let mut flow = Vec::with_capacity(model.h);
        for base in &grid.base {
            let mut deposit = free;
            let mut export = free;
            for &l in &ch.network.node_incident_lines[slack] {
                let v = if ch.network.lines[l].0 == slack {
                    base[l]
                } else {
                    -base[l]
                };
                deposit += grid.limits[l] - v;
                export += grid.limits[l] + v;
            }
            flow.push(((deposit / total).min(1.), (export / total).min(1.)));
        }
        let mut reserve = vec![(0., 0.); model.h + 1];
        for t in (0..model.h).rev() {
            reserve[t] = (
                reserve[t + 1].0 + flow[t].0 * CHARGE,
                reserve[t + 1].1 + flow[t].1 * SELL,
            );
        }
        let mut map = vec![];
        for (i, b) in model.units.iter().enumerate() {
            let mut best = 0.;
            let mut line = 0;
            let mut loading = 0.;
            for (l, row) in grid.pm.chunks_exact(m).enumerate() {
                let r = b.power * row[i].abs() / grid.limits[l];
                loading += r * r;
                if r > best {
                    line = l;
                    best = r;
                }
            }
            let sign = grid.pm[line * m + i].signum();
            let mut weights = vec![];
            let mut sum = 0.;
            for (j, u) in model.units.iter().enumerate() {
                if j == i {
                    continue;
                }
                let w = grid.pm[line * m + j] * u.power * sign / grid.limits[line];
                if w > 0.0001 {
                    sum += w;
                    weights.push((j, w));
                }
            }
            weights.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
            weights.truncate(10);
            let norm = weights.iter().map(|q| q.1).sum::<f64>().max(1.0e-8_f64);
            for k in &mut weights {
                k.1 /= norm;
            }
            map.push(Neighbour {
                l: line,
                sign,
                loading: loading.sqrt(),
                pivot: best,
                pressure: sum,
                weights,
            });
        }
        Self { map, flow, reserve }
    }
    fn fields(&self, p: &Plan, t: usize, i: usize, state: &[f64], fleet: Fleet) -> [f64; F7] {
        let mut row = [0.; F7];
        let s = state[i];
        let m = p.model.units.len();
        let j = t * m + i;
        let rem = p.model.h - t;
        row[..NF].copy_from_slice(&p.hints(t, i, s, fleet));
        let a = p.anchor[j];
        let nb = &self.map[i];
        let g = &p.curves[j];
        let mut near = 0.;
        let mut shift = 0.;
        let mut diff = 0.;
        let mut cap = 0.;
        for &(u, w) in &nb.weights {
            near += w * state[u];
            shift += w * (state[u] - p.anchor[t * m + u]);
            diff += w * (state[u] - s).abs();
            cap += w * p.shadow[t * m + u];
        }
        let ac = self.flow[t].0;
        let ad = self.flow[t].1;
        let gap = fleet.mean - fleet.expected;
        let room = fleet.mean - self.reserve[t].1;
        let z = p.model.grid.base[t][nb.l] * nb.sign / p.model.grid.limits[nb.l];
        let next = (t + 12).min(p.model.h - 1);
        let h = t + rem.min(36);
        let mut low = f64::INFINITY;
        let mut high = f64::NEG_INFINITY;
        let mut minenergy = 1.0_f64;
        let mut maxenergy = 0.0_f64;
        let mut sp = 0.;
        let mut lead = 0.;
        let mut sell = 0.;
        let mut buy = 0.;
        for u in t..h {
            let q = u * m + i;
            let f = p.model.forecasts[q];
            let mark = f.da - p.shadow[q];
            low = low.min(mark);
            high = high.max(mark);
            let y = p.anchor[q];
            minenergy = minenergy.min(y);
            maxenergy = maxenergy.max(y);
            sell += f.ad;
            buy += f.ac;
            sp += p.shadow[q].abs();
            lead += p.shadow[q];
        }
        let n = (h - t) as f64;
        let strike = row[0];
        let deviation = s - a;
        row[NF..].copy_from_slice(&[
            nb.pivot,
            nb.loading,
            nb.pressure.min(20.),
            z,
            near - s,
            shift,
            diff,
            cap - p.shadow[j],
            ac,
            ad,
            room.clamp(-0.5, 0.8),
            (1. - fleet.mean - self.reserve[t].0).clamp(-0.5, 0.8),
            high - strike,
            low - strike,
            maxenergy - s,
            minenergy - s,
            sell / n,
            buy / n,
            sp / n,
            lead / n,
            (s / SELL).min(1.),
            ((1. - s) / CHARGE).min(1.),
            (a / SELL).min(1.),
            ((1. - a) / CHARGE).min(1.),
            (rem as f64).min(36.),
            (rem as f64 - 96.).abs().min(24.),
            interpolate(g, a) - strike,
            interpolate(g, (s + gap - deviation).clamp(0., 1.)) - strike,
            (gap - deviation) * (g[G / 5] - g[G - 1 - G / 5]),
            (gap - deviation) * (g[0] - g[G - 1]),
            p.curves[next * m + i][G / 2] - strike,
            p.anchor[next * m + i] - a,
        ]);
        row
    }
}

const F10: usize = 96;
// Estimate how much inventory can remain near the end and how tightly the
// different congestion groups are coupled. All windows are from the prior plan.
impl Corridors {
    fn enhanced(&self, p: &Plan, t: usize, i: usize, state: &[f64], fleet: Fleet) -> [f64; F10] {
        let mut x = [0.; F10];
        x[..F7].copy_from_slice(&self.fields(p, t, i, state, fleet));
        let m = p.model.units.len();
        let h = p.model.h;
        let j = t * m + i;
        let s = state[i];
        let strike = x[0];
        let stock = p.anchor[j];
        let mut ask = 0.;
        let mut bid = 0.;
        let mut capacity = 0.;
        let mut conserve = 0.;
        let mut expected = 0.;
        let mut sflow = 0.;
        let mut potential = 0.;
        let mut opportunity = 0.;
        let n = (h - t).min(16);
        for r in 0..n {
            let idx = j + r * m;
            let f = p.model.forecasts[idx];
            let da = f.da + PREM_MEAN * f.prob;
            let v = da - p.shadow[idx];
            let sell = (v - strike / ED - TX).max(0.);
            let buy = (strike * EC - v - TX).max(0.);
            ask += sell;
            bid += buy;
            capacity += f.ad * sell;
            conserve += f.ac * buy;
            sflow += self.flow[t + r].1;
            expected += p.anchor[idx] - stock;
            potential += p.curves[idx][0] - p.curves[idx][G - 1];
            opportunity += p.shadow[idx] * p.shadow[idx];
        }
        let w = 1. / n as f64;
        let a = (p.model.h - t) as f64;
        let g = &p.curves[j];
        let gap = fleet.mean - fleet.expected;
        let available = self.reserve[t].1;
        let relative = gap - s + stock;
        x[F7..].copy_from_slice(&[
            ask * w,
            bid * w,
            capacity * w,
            conserve * w,
            sflow * w,
            expected * w,
            potential * w,
            (opportunity * w).sqrt(),
            (s / (a * SELL)).min(1.5),
            (fleet.mean / available.max(1.0e-6)).min(2.5),
            (fleet.expected / available.max(1.0e-6)).min(2.5),
            (s - available).clamp(-0.5, 0.8),
            gap * (g[0] - g[G - 1]),
            relative * strike,
            s * (1. - s),
            interpolate(g, fleet.mean) - strike,
        ]);
        x
    }
}
// System slack bus capacity puts a second, collective constraint on the
// inventory value. Estimate it on a finer grid than the individual batteries.
const F13: usize = 128;
const AG: usize = 52;
type Group = [f64; AG];
struct Reservoir {
    curve: Vec<Group>,
    sea: Vec<f64>,
    crest: Vec<f64>,
}
fn lookup(q: &Group, x: f64) -> f64 {
    let p = (x * AG as f64 - 0.5).clamp(0., (AG - 1) as f64);
    let k = p as usize;
    q[k] + (p - k as f64) * (q[(k + 1).min(AG - 1)] - q[k])
}
impl Reservoir {
    fn new(model: &Model, zone: &Corridors) -> Self {
        let m = model.units.len();
        let h = model.h;
        let total = model.units.iter().map(|b| b.power).sum::<f64>();
        let mut curve = vec![[0.; AG]; h + 1];
        let mut sea = vec![0.; h + 1];
        let mut crest = vec![0.; h + 1];
        for t in (0..h).rev() {
            let k = t * m;
            let (mut da, mut prob, mut ad, mut ac) = (0., 0., 0., 0.);
            for (i, b) in model.units.iter().enumerate() {
                let f = model.forecasts[k + i];
                let w = b.power / total;
                da += w * f.da;
                prob += w * f.prob;
                ad += w * f.ad;
                ac += w * f.ac;
            }
            let c = (0.66 * zone.flow[t].0 + 0.34 * ac.min(zone.flow[t].0)).clamp(0.009, 1.);
            let d = (0.66 * zone.flow[t].1 + 0.34 * ad.min(zone.flow[t].1)).clamp(0.009, 1.);
            let sd = (da * model.sd * 0.85).max(1.0e-6_f64);
            let expected = da + PREM_MEAN * prob;
            let jump = model.jump;
            let prem = da * model.jump_mean;
            let mut buy = [0.; AG];
            let mut sell = [0.; AG];
            let inc = da * model.sd * 0.54;
            let sell_bonus = inc * (1. - d) * 0.97;
            let buy_bonus = inc * (1. - c) * 0.80;
            let rare = (jump / d.min(1.)).min(0.42);
            let dc = c * (AG as f64 * CHARGE);
            let dd = d * (AG as f64 * SELL);
            let (ic, id) = (dc as usize, dd as usize);
            let (wc, wd) = (dc - ic as f64, dd - id as f64);
            let next = curve[t + 1];
            for j in 0..AG {
                let b = next[j] * EC - TX + buy_bonus - expected;
                let s = expected + sell_bonus - next[j] / ED - TX;
                sell[j] = ED
                    * ((1. - rare) * model.opt.call(s, sd, 32. / sd)
                        + rare * (s + prem - sell_bonus).max(0.));
                buy[j] = (1. - jump) * model.opt.call(b, sd, 32. / sd) / EC;
            }
            let mut last = f64::INFINITY;
            for j in 0..AG {
                let ds = if j < id {
                    0.
                } else {
                    sell[j - id] * (1. - wd) + if j > id { sell[j - id - 1] * wd } else { 0. }
                };
                let db = if j + ic >= AG {
                    0.
                } else {
                    buy[j + ic] * (1. - wc)
                        + if j + ic + 1 < AG {
                            buy[j + ic + 1] * wc
                        } else {
                            0.
                        }
                };
                last = (next[j] + sell[j] - ds - buy[j] + db).max(0.).min(last);
                curve[t][j] = last;
            }
            sea[t] = sea[t + 1] + d * SELL;
            crest[t] = crest[t + 1] + c * CHARGE;
        }
        Self { curve, sea, crest }
    }
    fn metrics(&self, p: &Plan, t: usize, i: usize, state: &[f64], f: Fleet) -> [f64; F13] {
        let mut x = [0.; F13];
        x[..F10].copy_from_slice(&p.zones.enhanced(&p, t, i, state, f));
        let s = state[i];
        let m = p.model.units.len();
        let k = t * m + i;
        let hold = f.mean;
        let expected = f.expected;
        let dx = hold - expected;
        let u = x[0];
        let q = &self.curve[t];
        let v = lookup(q, hold);
        let a = lookup(q, expected);
        let room = self.sea[t] - hold;
        let head = self.crest[t] - (1. - hold);
        let w = p.model.units[i].power / f.total;
        let end = (t + 20).min(p.model.h);
        let g = &p.curves[k];
        let b = p.anchor[k];
        let qlow = lookup(q, hold - 0.10);
        let qhigh = lookup(q, hold + 0.10);
        let group = (s - hold) * w;
        let y = lookup(q, hold + group);
        let front = if hold > 1e-7 {
            (self.sea[t] / hold).min(2.)
        } else {
            2.
        };
        let pre = if hold < 1. - 1e-7 {
            (self.crest[t] / (1. - hold)).min(2.)
        } else {
            2.
        };
        let mut c = 0.;
        let mut d = 0.;
        let mut peak = 0f64;
        let mut slack = 0.;
        let mut below = 0.;
        let mut above = 0.;
        for time in t..end {
            let j = time * m + i;
            let ft = p.model.forecasts[j];
            let px = ft.da - p.shadow[j];
            let a = p.anchor[j] + s - b;
            if a < SELL {
                below += 1.;
            }
            if a > 1. - CHARGE {
                above += 1.;
            }
            c += CHARGE * ft.ac;
            d += SELL * ft.ad;
            peak = peak.max(ft.da);
            slack += (px - v).clamp(-40., 40.);
        }
        let tau = 1. / (end - t) as f64;
        let rem = (p.model.h - t) as f64;
        x[F10..].copy_from_slice(&[
            v - u,
            v - f.marg,
            v - a,
            v - f.price,
            qlow - v,
            qhigh - v,
            q[0] - v,
            q[AG - 1] - v,
            y - v,
            lookup(q, hold + dx) - v,
            (v - u) * s,
            (v - u) * (s - hold),
            room.clamp(-0.9, 0.5),
            head.clamp(-0.9, 0.5),
            front,
            pre,
            (hold - self.sea[t]).max(0.),
            (expected - self.sea[t]).max(0.),
            w * (u - v),
            group,
            c,
            d,
            (d - s).clamp(-1., 0.3),
            (c - 1. + s).clamp(-1., 0.3),
            below * tau,
            above * tau,
            peak - u,
            slack * tau,
            g[0] - g[1],
            g[G - 2] - g[G - 1],
            (rem / 96.).min(1.),
            ((rem - 96.) / 96.).max(0.),
        ]);
        x
    }
}
const HID: usize = 32;
const DEP: usize = 16;
struct Net {
    mean: [f32; F13],
    scale: [f32; F13],
    weight: [[f32; HID]; F13],
    bias: [f32; HID],
    middle: [[f32; DEP]; HID],
    offset: [f32; DEP],
    out: [[f32; 6]; HID + DEP],
    shift: [f32; 6],
}
impl Net {
    fn eval(&self, x: [f64; F13], cfg: Tune) -> f64 {
        let mut z = self.bias;
        for f in 0..F13 {
            let v = ((x[f] as f32 - self.mean[f]) * self.scale[f]).clamp(-6., 6.);
            for j in 0..HID {
                z[j] += v * self.weight[f][j];
            }
        }
        let mut out = self.shift;
        let mut u = self.offset;
        for j in 0..HID {
            let h = z[j] * (0.5 + 0.5 * z[j] / (1. + z[j] * z[j]).sqrt());
            for a in 0..DEP {
                u[a] += h * self.middle[j][a];
            }
            for a in 0..6 {
                out[a] += h * self.out[j][a];
            }
        }
        for j in 0..DEP {
            let h = u[j] * (0.5 + 0.5 * u[j] / (1. + u[j] * u[j]).sqrt());
            for a in 0..6 {
                out[a] += h * self.out[j + HID][a];
            }
        }
        let raw = 4.
            * (out[0] as f64 * cfg.pred
                + out[1] as f64 * cfg.td
                + out[2] as f64 * cfg.boot
                + out[3] as f64 * cfg.safe
                + out[4] as f64 * cfg.orig
                + out[5] as f64 * cfg.teacher);
        raw.clamp(-cfg.cap, cfg.cap)
    }
}
impl Plan {
    fn adjust_bids(&mut self, t: usize) {
        let cfg = self.cfg;
        let m = self.model.units.len();
        let net = self.net;
        let mut y = self.state.clone();
        let front = if cfg.warmup > 0. {
            ((self.model.h - t - 1) as f64 / cfg.warmup).min(1.)
        } else {
            1.
        };
        let h = self.model.h;
        let weight = if cfg.focus == 0 {
            1.
        } else {
            ((h - t - 1) as f64 / cfg.focus as f64).min(1.)
        };
        let gain = cfg.lategain + (cfg.earlygain - cfg.lategain) * weight;
        let originals = if cfg.rep > 1 {
            self.lp.bids[..m].to_vec()
        } else {
            vec![]
        };
        for pass in 0..cfg.rep {
            if cfg.pass != 0 || pass > 0 {
                if cfg.pass == 1 || pass > 0 {
                    if !self.lp.clear(&self.model.grid, t, cfg.batch) {
                        return;
                    }
                } else {
                    self.lp.reset();
                }
                for (i, b) in self.model.units.iter().enumerate() {
                    let u = self.lp.x[i] / b.power;
                    y[i] = (self.state[i] - cfg.post * u * (if u > 0. { SELL } else { CHARGE }))
                        .clamp(0., 1.);
                }
            }
            let f = self.fleet(t + 1, &y);
            for i in 0..m {
                let c = &self.curves[(t + 1) * m + i];
                let s = self.state[i];
                let lo = (s - SELL).max(0.);
                let hi = (s + CHARGE).min(1.);
                let a = y[i].clamp(0., 1.);
                let x = (a + cfg.center * ((lo + hi) * 0.5 - a)).clamp(0., 1.);
                let (w, v) = if cfg.bidir != 0. {
                    (
                        (s + cfg.between * (lo - s)).clamp(0., 1.),
                        (s + cfg.between * (hi - s)).clamp(0., 1.),
                    )
                } else if cfg.blend != 0. {
                    ((x - cfg.window).max(0.), (x + cfg.window).min(1.))
                } else {
                    (x, x)
                };
                let calc = |z: f64, y: &mut [f64]| -> (f64, f64) {
                    y[i] = z;
                    let row = self.group.metrics(self, t + 1, i, y, f);
                    let grad = row[0];
                    let d = front * (gain * net.eval(row, cfg) + cfg.hold * (1. - weight));
                    (grad, d)
                };
                let (g1, d1) = calc(w, &mut y);
                let (g2, d2) = if v != w { calc(v, &mut y) } else { (g1, d1) };
                y[i] = a;
                let q = &mut self.lp.bids[i];
                // Interpolate two slopes evaluated on either side of the projected state.
                let mut demand = f64::INFINITY;
                for j in 0..q.n {
                    let factor = if q.x[j + 1] <= 1e-10 { EC } else { 1. / ED };
                    let mid = (q.x[j + 1] + q.x[j]) * 0.5 / self.model.units[i].power;
                    let new = (s - mid * if mid > 0. { SELL } else { CHARGE }).clamp(0., 1.);
                    let u = if v == w {
                        0.
                    } else {
                        let interp = |r: f64| ((r - w) / (v - w)).clamp(0., 1.);
                        let e = interp(x);
                        let target = cfg.nearest * (if mid > 0. { 0. } else { 1. })
                            + (1. - cfg.nearest) * interp(new);
                        let mix = if cfg.bidir != 0. {
                            cfg.bidir
                        } else {
                            cfg.blend
                        };
                        e + mix * (target - e)
                    };
                    let d = d1 + (d2 - d1) * u;
                    let g = g1 + (g2 - g1) * u;
                    let delta = if cfg.contour != 0. {
                        cfg.contour * (interpolate(c, new) - g)
                    } else {
                        0.
                    };
                    let b = if pass == 0 { q.v[j] } else { originals[i].v[j] };
                    let target = b - (d - delta) * factor;
                    let v = if pass == 0 {
                        target
                    } else {
                        q.v[j] + cfg.repeat * (target - q.v[j])
                    };
                    demand = demand.min(v);
                    q.v[j] = demand;
                }
            }
        }
    }
}

#[rustfmt::skip]
static NET1:Net=Net{
mean:[48.9238472,-1.36074388,1.27699983,7.28029108,-9.77427483,-2.2686379,0.483129263,0.003356067,0.479773194,0.48287791,0.00317941071,0.000251360907,0.0632318258,0.163792297,0.156269535,0.746089756,0.866134286,1.01237869,0.084727101,0.548396945,0.547163367,32.0925293,0.127262607,0.759257019,1.0138365,-0.00393310841,0.545980155,0.545454204,0.100000001,0.0540736616,1.68537974,0.811706066,0.869766951,0.548174858,0.547569156,-0.0179861169,1.55632293,1.04365325,0.888842642,0.547880352,0.547904193,-0.0925035179,-0.0540489815,1.2206192,0.921278417,0.547297359,0.548178494,-0.264858067,0.373419404,0.608961046,0.650342643,0.000843403104,-0.105380125,0.00129386946,0.0600169823,-0.0847463533,0.787755609,0.787751198,-0.474076509,-0.311325669,10.5528898,-13.5444622,0.0530013964,-0.335629106,0.547810256,0.547723055,1.50376034,1.06019473,0.836843431,0.842600167,0.84327656,0.877779305,29.3676109,21.094986,0.169990465,0.06518922,-0.00467182696,-0.00946814381,-7.54578352,-0.0844281688,1.85738587,1.62187111,1.19388032,0.940734744,0.787598431,-0.0493585318,18.3523674,2.13587642,0.115580656,0.155672476,0.148861021,-0.473723561,0.0716577992,0.0238891747,0.100544654,0.0951582119,0.763803303,0.767736375,-0.0857031345,-0.250033259,2.22095251,-2.81205702,9.86666012,-13.3029299,-0.0015643189,-0.165831402,0.419743031,0.0525102913,0.470832139,0.288500726,1.99044955,1.62651789,8.29663713e-06,3.28450824e-06,-0.0979214087,2.02024348e-05,0.73185581,0.811002612,0.13458398,0.017622631,0.339266986,0.189219475,8.90617657,-0.935480118,2.75812125,1.51351547,0.499973655,0.],
scale:[0.0636264086,0.495721757,0.722307265,0.158203572,0.0889196768,0.0989538804,2.58915591,18.1457825,2.60280442,2.64054394,32.4306297,13.1176939,25.2631741,3.6483686,3.44025636,0.265165269,7.42332077,0.172142819,5.37034559,2.96316743,2.96917391,0.0719038919,18.2230854,0.279488862,0.167068124,0.404006004,3.34100032,3.34707689,10000.,8.36676788,0.178958505,0.291010916,9.38331604,4.31755733,4.32688856,14.2295275,0.121903814,0.336832732,10.9115534,4.71892357,4.73007298,4.64283371,0.0599760786,0.378325969,14.3405447,4.5018611,4.50934887,2.89046407,4.1295352,2.90317702,1.22117865,2.10573363,3.56957531,30.8542938,15.0012808,0.553604364,3.7883873,3.8082459,11.0209942,2.66282415,0.0843963251,0.078584291,8.4656105,3.00419664,5.40837765,5.38618803,0.491071135,0.481146276,2.87995434,2.82466626,3.49605775,3.73220515,0.0940810516,0.164237961,0.66511476,0.828973532,1.98660314,1.25771523,0.0492060557,4.89614105,0.356522769,0.365918487,0.513948441,0.593247771,5.52075338,7.59813166,0.112943575,0.362540185,9.80882072,8.49867344,9.51985836,10.8147249,1.77129376,0.397959143,11.4724741,0.630388856,0.325263232,0.54126668,0.953460515,0.20779492,0.574717522,0.210396603,0.123386413,0.0717265978,2.75484872,0.535903931,0.563565195,3.44868255,10.3692923,2.52218699,13.0326319,1.65127099,1786.88916,3352.83936,2.3914969,101.371765,3.10492373,2.80725002,4.51265192,2.73329234,2.39487505,3.08811951,0.116894856,0.131966397,0.344128728,0.592306793,3.50073171,10000.],
weight:[[0.158337697,0.0420355089,0.237127081,-0.0332650393,-0.116716795,0.172992721,-0.207902372,0.15374361,0.095940344,-0.0245012175,-0.2817128,0.153099418,0.0416263826,-0.154935375,0.275502294,0.33637324,-0.0665517226,0.0690955818,0.177464306,-0.0157410484,0.104823567,0.0686074123,0.0989930555,0.153718948,0.217145011,-0.19047536,-0.0365873352,-0.196078658,0.0146641489,0.334222138,-0.00448244531,0.186997041],[-0.134183943,-0.203366295,-0.311380625,-0.0781977028,-0.713888705,0.0740266666,-0.00199297117,-0.152307972,-0.0225505102,-0.114041075,-0.603135347,0.00451354356,0.0760320649,0.862525702,0.122556552,-0.103448585,0.301104665,-0.444186062,-0.0508095026,-0.504807651,-0.35058555,1.25511801,0.29694593,-0.392740756,0.108790264,0.0902401134,-0.423966736,-0.228396356,0.0190475471,0.0988896638,0.00437200721,0.0272050295],[0.0290244836,0.183752313,-0.155140251,0.151859701,-0.946731985,-0.13491182,0.152641028,0.350041419,0.0574878044,-0.276689351,-0.202620104,0.479224533,-0.141474277,0.281947941,0.172304034,-0.187596738,-0.0154858828,-0.545565426,0.0313342959,-0.817917943,-1.20751941,0.759108603,0.188967437,-0.158650607,-0.375214964,0.120340846,-0.119723834,0.432776004,-0.168508068,0.276885927,0.545116663,-0.0239018835],[0.0456402153,-0.0442379937,-0.241856381,0.077324219,-0.208386302,-0.0740196779,0.158797368,0.19405815,0.118136905,0.00196272694,-0.39245379,-0.182267293,-0.0541711636,0.367025405,-0.0542524792,0.0278163385,-0.113918506,0.0350020453,0.0348837078,-0.376051813,-0.0543971099,-0.632758081,0.127110824,-0.016601488,-0.144358635,0.14513132,-0.324363083,-0.145707265,-0.0490414985,-0.0127082299,0.0808386505,-0.177319825],[-0.0510668978,-0.130943835,-0.0403981023,0.0773573816,-0.0352544487,-0.175613642,-0.0247404482,-0.190237507,0.0647290424,-0.100704595,0.252803713,-0.012437149,-0.134065628,0.659751415,0.00566996681,-0.380109698,-0.0234357528,0.00964207388,0.315498561,-0.109823279,-0.0081736017,-0.0327175893,0.0854659677,-0.114478581,0.149753883,-0.196377784,0.138063505,-0.1838568,-0.089019537,0.135734409,0.250532746,-0.172447532],[-0.238407955,-0.0890076682,-0.0991331935,-0.0891568214,-0.197704062,0.140558749,0.0100661721,-0.0186308417,0.0107610701,-0.0544428825,0.0709980652,0.131014898,-0.0680311248,0.484822124,-0.0593527146,-0.0733767226,0.165012971,-0.157347217,-0.0603626855,-0.28234455,-0.0344024785,-0.324997514,-0.102357164,-0.304112256,-0.0499833636,-0.0613244697,0.0733686537,-0.327446043,-0.173477247,-0.141146764,0.0943232253,-0.304959208],[0.153828308,-0.24203451,-0.0845006704,0.201343909,-0.111152664,-0.106504731,0.0406460613,0.186938435,0.0249185823,0.111541912,-0.428859383,-0.226550892,0.0644532219,-0.0340106003,0.00981815159,0.0458724052,0.0966650844,-0.0327987224,0.00705830194,0.00637098914,-0.0134212384,0.00536588393,-0.137411237,0.0949944109,-0.0324664265,0.372320443,-0.0993904173,0.0295112673,0.0849396363,-0.0313860103,-0.102896959,-0.0573724657],[-0.171525806,-0.232086658,-0.0484491698,-0.0287376679,0.180906847,0.0954847485,-0.0810615718,-0.0154014286,0.00904241484,-0.0776934326,-0.153121829,0.16444844,0.327135623,0.22728841,0.0800437778,-0.16804722,-0.0326266028,0.18363063,0.0201991796,-0.227384716,0.0607391484,0.0804656595,-0.0757532716,-0.204416424,-0.042274747,0.296096563,-0.0468966328,-0.000204305717,-0.0665252879,0.107996091,0.0370251909,-0.186809495],[-0.00909851212,-0.0544317178,-0.0972669348,0.0838197917,0.0647982284,-0.0151098976,0.0169122629,0.191418946,0.013836138,0.395696551,-0.207222641,-0.0994484127,0.0643408671,-0.180228382,0.17584376,-0.101760626,0.0136476113,0.0323084146,0.14570865,0.0202797595,0.00883907825,-0.00313252001,-0.1488197,0.154218048,0.0746755376,0.21754086,-0.228146255,0.0715764761,-0.054177966,-0.0537892133,-0.192116022,-0.0634028316],[-0.0855957866,-0.0182072017,-0.0836514682,0.103427961,0.0753887221,-0.183009207,0.128324136,0.17396304,-0.0559249818,0.15421401,-0.35286504,-0.0459276661,0.0682615861,-0.187507421,-0.00684231939,0.0368851982,0.0846651644,0.0574524701,0.146722972,-0.159223452,-0.0304595586,-0.126118019,-0.15820834,0.123241052,-0.00885625463,0.389580935,0.0986510515,0.0957682505,0.0140831005,-0.0466714613,0.112067923,0.06474673],[0.00983503088,-0.107237726,-0.11283762,0.041575253,0.122644842,0.0954276919,-0.234451875,-0.164049193,0.0397327207,-0.0791628957,-0.129604086,0.0602817424,0.0295985136,-0.0977957621,0.0853174031,0.128323495,0.282845259,0.172304317,-0.0148947891,-0.172083065,0.20645377,0.0375858024,-0.185803264,-0.449254751,0.343058228,0.146074772,0.164032549,-0.115779929,-0.0606927089,0.137634292,-0.169751003,0.295995742],[-0.394922286,0.111825816,-0.369113505,0.322824925,-0.0165463258,0.0381959677,0.129054874,-0.020351192,-0.119324498,-0.135248587,0.214577526,0.189336672,-0.318451405,-0.0873908475,0.292722106,-0.000478226837,-0.152007982,0.0560576804,-0.459228724,0.0203834064,0.10876473,-0.178817689,0.161042824,0.271867692,-0.000603572407,-0.14835608,0.0516207591,-0.125811964,-0.0833339244,-0.240329057,0.215007946,0.00330836466],[-0.164332405,-0.136401311,-0.411812365,-0.103840493,0.0478469096,0.205289826,0.0331787243,-0.229848444,0.00138849602,-0.205659404,0.14030984,0.0858132765,0.378045619,0.174216926,0.342577904,-0.155878499,0.0329046957,-0.0914646983,-0.144432515,-0.0835947096,-0.152197689,-0.0778082609,-0.0732588321,0.015255807,0.0107025336,0.110999852,-0.198182836,-0.0538493395,-0.0699397102,-0.284058005,-0.0565899685,-0.41214776],[-0.0352688879,-0.111280352,-0.309505433,0.0926501006,0.0633481517,0.0637257248,0.30793941,0.120168276,0.270583093,0.0956036747,-0.240630776,-0.254482508,-0.124541543,0.0915914997,0.160341755,0.167025387,0.257659405,0.327437341,-0.652701855,0.112423249,-0.034499187,0.162137344,-0.358733833,-0.288178504,-0.0654820278,-0.19096677,-0.0166033525,-0.150902018,-0.106299825,-0.271168381,-0.0358519442,0.139549866],[0.418720484,0.0706664249,0.466371715,0.142203152,0.0645536482,0.00769292656,-0.0557139292,-0.260760427,-0.127690926,-0.0302809421,-0.118195206,0.154316872,-0.167491868,-0.188012615,-0.153218135,0.373722225,0.055691395,0.016865762,-0.108711042,0.122784041,0.14459677,0.23008965,0.0373382866,-0.261199832,0.273159683,0.0575843118,0.14515239,0.0558369048,0.340510905,0.408939034,0.130044267,0.352811038],[0.0930860415,0.10232801,-0.0496486314,0.28490606,-0.137942627,0.150033444,-0.000183616954,0.0809352845,0.00737955421,0.0711490884,0.124952182,0.0778540373,-0.352133483,-0.0804036558,0.267585397,0.0154619263,0.0751067996,0.196406141,-0.0246039499,-0.0954683647,-0.124678396,-0.223301575,-0.057837002,-0.160525337,-0.165396109,0.0166110042,0.183467269,0.13797839,-0.119673193,-0.103837229,-0.0356790759,-0.00788252987],[-0.29589203,0.0204901733,-0.577674747,0.187793046,0.0401905552,-0.197516605,-0.0952290297,-0.303146869,0.248402059,0.0327464864,0.150004342,0.257137179,0.0860044211,0.261244267,0.181283295,-0.0201571323,-0.141930118,-0.177593917,-0.141486868,0.0853247046,0.143471271,-0.0930947214,0.0169730745,-0.083088547,-0.407984644,0.108733065,0.00738866208,0.0700911954,-0.251240879,-0.263976663,-0.14705795,-0.167325363],[-0.217137337,0.184285894,-0.133799985,0.191525862,0.12579079,-0.0175578184,-0.0391510911,-0.284255117,0.116357818,0.114564158,-0.0699894279,0.216960445,0.0370971188,0.0905932561,-0.339565337,0.319758803,0.0531097874,-0.436922163,0.0387651548,-0.00494330842,0.428034037,-0.0994472206,0.0482409224,-0.354202628,0.0617605373,0.108085036,0.336454958,0.0194956586,0.135597095,-0.00768123288,-0.174967661,0.160181835],[0.0754001513,0.227210566,-0.191025138,0.25910759,0.417470753,-0.0510116108,0.170614287,0.214157417,-0.0841816589,0.0659718513,-0.0722048655,0.154413298,-0.0311571229,-0.0340877213,0.0488244668,-0.0444108583,0.136194631,-0.198547885,0.0388563536,0.186080992,0.264532596,0.204267532,0.147209451,0.027712781,-0.296815932,-0.129386351,-0.122127235,0.102233931,-0.0615968816,-0.404357851,-0.339215398,0.0616182871],[0.0226630662,0.0784279406,-0.205504537,0.0824647397,-0.0972960517,-0.0585492328,-0.0590862483,0.0367458239,-0.064378351,-0.137984484,-0.163047791,-0.0979457572,-0.0850344673,-0.230179459,0.0469231382,-0.154032528,0.0166468825,0.0800125375,-0.228635207,0.00995354541,-0.0334988646,0.0944475159,-0.0255434401,-0.1825196,0.0720433295,-0.144168869,0.0383441709,-0.0932397172,0.0372492597,-0.145227402,-0.0639252588,0.0236633047],[-0.225159109,-0.124297529,-0.076067552,-0.173564613,-0.148571089,-0.263244182,-0.0377746113,-0.424165338,0.00945826247,0.247936815,-0.0661088526,0.0286548436,0.398269057,0.144817978,-0.265724868,0.206277281,-0.165301234,-0.0307046529,-0.256305844,0.248895139,0.0423046872,-0.0207786728,0.0673129931,0.155107245,-0.0160041731,-0.0794736519,-0.321166009,0.196979627,-0.168856993,-0.112533577,-0.0397009216,0.00161192648],[-0.306678444,0.130249873,-0.220684379,0.0559830256,-0.0685028806,-0.11007975,0.0660067126,0.0980144888,0.310346305,-0.116691247,0.0261451602,0.164198756,-0.319901973,-0.223557383,0.121764675,0.108779274,0.121364132,0.202633977,-0.205164671,-0.182521269,0.212788597,-0.0348952971,0.0794555619,0.168686301,-0.11277853,-0.0148102259,-0.00110799307,0.00765347434,-0.440356404,-0.0265033022,-0.0250813235,0.131858662],[0.00284677208,0.0432215668,-0.0250032432,0.118133105,0.0482089706,-0.0264472421,-0.280597985,0.12000636,0.146480352,-0.0591070503,0.0717689618,-0.0192466844,-0.258454502,-0.0222213157,0.0466266572,0.0721876621,-0.0291857608,-0.0809055269,-0.0320122354,0.125507012,0.0751267448,-0.00950679369,0.106166333,-0.00102825661,-0.0769146234,-0.0872384533,-0.0727777183,-0.148363769,-0.197450563,-0.189133286,0.09973827,0.124814898],[-0.430111468,-0.0232412964,-0.103864305,-0.146995813,-0.00529229594,-0.0125935851,0.235612884,0.0375162587,0.185556263,-0.349546999,0.159600973,0.359344721,-0.0936852396,-0.0965364277,0.101773381,0.0427510627,-0.164010718,0.154659644,-0.013497795,-0.462813973,-0.198189273,-0.204770386,0.0501815565,-0.0653566644,-0.289272517,0.251717508,0.0227290504,-0.10644269,-0.399956256,-0.485634118,0.160891965,0.0519087091],[0.0670811087,0.0904206038,0.0753272995,0.0191975124,-0.0828897059,-0.0824230313,-0.121290676,0.238806605,-0.227747113,0.331754655,0.0158243459,-0.144037068,0.0763035342,0.0181182977,-0.151255712,0.141523615,-0.105274737,-0.387613177,0.174756959,0.444044709,0.0172729641,0.0555044189,-0.0309647396,0.0256348196,0.135227174,0.039659135,-0.0129170557,0.101062618,0.223684832,0.118456461,-0.199377432,-0.00656341109],[0.229449421,-0.0772449374,0.0266651995,0.0734401494,0.272945672,0.0525602438,-0.148200035,0.110769898,0.0655577183,0.132260323,-0.148869023,-0.199871674,0.0570700131,0.137862727,-0.0734960288,0.0626051724,0.155921027,-0.0137314796,-0.362277925,0.357148856,-0.0146640781,0.0956474096,-0.262571931,-0.0714118183,0.0697501525,-0.0800937042,-0.101097092,0.172573343,0.00909879897,-0.156002685,-0.101756014,0.0646185055],[-0.0959298909,-0.173130661,0.116572835,0.0506676584,0.0248193927,-0.00369011471,-0.0632699579,0.0583814606,0.28867954,0.22544913,0.0370618105,0.149774939,0.0663814619,0.00234289933,-0.206779838,-0.147226304,0.0968725234,0.0717390925,-0.0635301173,0.0185831152,0.126010612,-0.0245012995,0.0383034647,0.128678039,-0.0373446308,0.0162468813,-0.0153046679,-0.0217006244,0.285440892,-0.0435139164,-0.0118627539,0.0537667833],[0.122807056,0.0559118018,-0.419707149,0.333217233,0.0253443308,0.658872902,0.281167805,-0.439715296,-0.0135403024,-0.757083356,0.109033816,0.012202586,0.0622366741,0.369529188,0.0550826453,0.17287685,0.0845845416,0.428288192,-0.665121794,-0.621984422,0.268589944,-0.0205029175,-0.0459374674,-0.502147496,-0.0791994706,0.152485341,0.322076261,-0.0906612203,-0.21606119,-0.361236721,0.102648027,0.141143396],[0.082534492,0.0377817303,-0.0671409741,0.0870909616,0.113528773,-0.104664654,-0.145405978,0.036642842,-0.0486772358,-0.0700239018,-0.00206247042,-0.00518032536,-0.105975106,-0.163270473,0.0893511474,-0.107034162,0.0336012244,-0.0607763901,-0.0163851064,0.0768354163,0.0335839912,0.125307053,0.111273125,-0.0314929411,0.234542251,0.140352502,-0.124777004,0.0917912871,-0.0893337205,-0.0151433349,0.0328287408,-0.0952716991],[-0.0787180141,-0.10042762,0.0472084619,0.0768466964,-0.288057894,0.0450122207,-0.00980152842,0.0809502676,0.108115837,0.170559347,-0.277043313,-0.0219704937,-0.0111316247,-0.194485888,0.0194742624,-0.100981787,-0.274367392,-0.343910724,-0.149540275,0.0133690955,-0.201518074,0.174353987,-0.0692879185,-0.142955571,0.221960634,-0.143010497,-0.023709232,0.0180262439,-0.139112473,0.116363801,0.218710244,0.210908353],[0.0105321994,0.266883552,-0.208753034,0.232835218,-0.172666356,0.303523362,-0.149782687,0.096596539,-0.0265245829,0.0857231393,0.0694805384,-0.423349261,-0.0725917369,0.131559998,0.0770265982,0.382356048,0.0648629665,-0.595887184,0.111377887,-0.340861112,-0.354623497,-0.130492389,0.0894766822,0.00782054663,-0.148362786,0.119141132,0.228049353,-0.25388816,-0.0407774597,0.0119929379,0.0691800788,0.351167262],[0.074240528,0.0682305619,0.012116001,0.086433582,0.475337833,0.140502363,0.0145525904,-0.0958775952,0.030438818,0.0949709117,0.0189462677,0.11312703,-0.380133897,0.0179445092,0.0413195714,-0.112451829,0.111373991,0.304740936,-0.015049045,-0.133734047,-0.0327609219,-0.168831095,-0.0650527775,0.118978687,0.078705214,-0.0557461195,0.253842533,0.1378126,0.0317437649,0.178777412,0.104516082,0.217163771],[-0.158528775,-0.0765355453,0.0287464764,0.0882919803,0.0175486822,-0.116845623,-0.168251529,-0.00188074016,0.0421216078,-0.101628438,0.0375542417,0.0873100907,-0.229419753,0.0546607822,-0.0544492304,-0.167889282,0.00803828426,-0.0979294851,-0.0918570757,-0.0592779554,-0.178115711,-0.212523669,-0.113546379,0.101559155,-0.207956687,-0.0171157308,-0.0514491014,0.158597827,0.0262532402,-0.291501671,-0.0892472714,0.046349097],[-0.00565233408,0.103679098,-0.30619666,0.034651652,0.161451787,-0.0517050102,-0.197953716,-0.0143156834,-0.00810522679,-0.122956961,-0.153551549,0.1148725,0.229069501,0.135608986,0.0677926689,-0.00890911371,-0.246675938,-0.0417012051,-0.0527630337,0.00255618594,0.00968049467,0.0155796781,-0.148705244,0.113295496,-0.310136735,-0.0124115115,-0.0885693282,-0.11136765,0.196897,0.0888448432,-0.10011401,-0.190893471],[-0.143975034,-0.150480121,-0.195161909,0.086615622,-0.0426987857,-0.186661199,-0.145108312,-0.277417988,-0.00868778583,-0.0273632966,-0.25043276,-0.268750578,0.00629448472,-0.315790147,0.382671446,0.01464302,-0.021315217,0.0320230313,-0.53661108,-0.124246664,-0.0177528933,-0.146433964,0.116669223,-0.0484893247,-0.0693483204,-0.267406315,0.0447080247,0.151679814,-0.084703438,-0.315008372,0.175581679,0.40237689],[0.321585894,-0.0792226717,0.0862120613,-0.153318733,0.117128059,0.105737478,-0.11767488,0.0617080405,-0.326960891,-0.0655248985,-0.103072293,-0.348564327,-0.0964705572,0.33368212,-0.100493245,0.193149835,0.0542669483,0.0681798831,0.438412189,0.229860067,-0.0234681144,0.1865955,-0.0111057553,0.0798724666,0.0199854504,0.0869788453,0.0789595246,0.140846983,-0.121926598,0.189803243,-0.0936568677,-0.0834228024],[0.16589646,0.219214499,0.129719868,0.208082795,-0.0371795222,-0.0337461494,-0.11929132,-0.196692333,-0.10467308,-0.0212190356,0.0313541852,-0.543524086,-0.0365156792,0.0211553443,-0.105872273,0.496031135,0.143675283,-0.506265581,0.0598137937,0.389151454,0.2776649,-0.194276318,0.194845185,0.324226469,-0.0251537487,0.0476133786,0.22303991,-0.241461575,-0.00285355886,0.0576661043,-0.00536905741,0.379938751],[-0.00748082204,0.0706616491,-0.147468507,0.10712868,-0.134704366,-0.0180689581,-0.296258211,0.111606643,0.0298566278,0.0811811015,0.13901256,0.00838948879,0.0293446463,0.0460786,-0.125675499,-0.0661178529,0.386593997,0.148716092,0.00883457065,-0.169486433,0.273759544,-0.099879846,0.143722847,-0.175560415,0.117346801,-0.120930143,-0.312027872,0.0472055189,-0.0321285576,0.191480339,-0.379677922,0.1198778],[0.220826343,0.00933001935,0.0903969631,0.108865835,-0.134753704,0.333428621,0.107301407,0.0567726009,-0.278512597,-0.155726686,0.0654492304,-0.0272813402,0.101597436,-0.0747206509,-0.249909043,-0.280360013,0.298572838,0.00897608045,0.151714087,0.0307313055,-0.0461616106,-0.0801344067,-0.315864801,0.228397146,0.0932223722,-0.414746106,0.167494237,-0.09944015,0.0484905764,-0.187962636,-0.152505487,-0.0278757159],[0.141633689,0.0735894293,0.00824269094,0.0447005145,0.0823147222,0.0504280441,-0.168325946,-0.0441326536,0.0208538473,-0.0601137877,-0.0486671887,-0.0926198065,0.165097356,0.00178969186,-0.212754786,0.171724275,-0.176580191,-0.00471314741,0.105364896,-0.043623101,-0.0299418643,-0.0518036895,-0.0474953689,-0.0296273194,-0.155346617,-0.0589437596,-0.162362754,-0.0476986282,0.0228094719,0.202358127,-0.0785817206,-0.145492762],[-0.0333027206,0.0841744691,-0.22355935,-0.0506905429,0.0157607626,-0.276021957,-0.167291328,-0.0109342933,-0.120032467,-0.184798181,-0.13566713,-0.507039666,-0.243075445,-0.143200278,1.09377766,0.207201153,0.0234851167,-0.221757278,-0.623327255,0.0836992636,-0.112815343,-0.181223735,0.158240572,-0.0292724296,0.0584248342,-0.168812677,0.064621076,0.166241482,-0.0669378713,-0.158993676,0.358151108,0.324677348],[0.153367952,-0.0460811816,0.0813383237,-0.0324420929,0.0123772584,0.0268935077,-0.186818704,-0.0824617222,0.101596646,-0.0415714011,0.104508966,0.108410217,-0.160505682,-0.213008076,-0.0827944353,0.0714959353,0.116896369,-0.0686254054,-0.00454585021,0.269559652,0.158130631,-0.0084490953,0.00248083938,0.10896273,0.0131381033,0.0487173796,0.214812607,-0.101075903,0.169780016,-0.0936217681,0.102166578,0.151989311],[0.137506306,0.159441873,-0.0416796729,0.222223997,0.0970375836,-0.152372926,-0.103178412,-0.01475727,0.0502391718,-0.0209567733,0.0188998785,-0.4222579,-0.0323787965,-0.0420823321,0.0292484537,0.197641715,-0.116433457,-0.0249024816,0.161074951,0.224549666,0.251871616,0.0287518129,0.276869208,0.284629941,0.0423325412,-0.251552284,0.0974798203,-0.017686801,-0.0882692039,-0.0951497927,0.0553749725,0.264415354],[-0.0847471729,-0.0783024058,-0.201246276,0.118949778,-0.0897676349,-0.124354236,-0.212154552,0.0442573503,0.0574539155,-0.186576843,-0.184220329,-0.0465305597,-0.240670606,0.150110677,-0.164094657,-0.0766565874,0.223455742,0.0102864411,0.0531397872,-0.201143503,0.132389173,-0.0795150623,-0.0418459289,0.108490579,0.0584215708,-0.308477134,0.177138597,-0.219082192,0.086955905,-0.13296628,-0.139437556,0.169251323],[0.218978629,0.358508885,0.186875165,-0.115738682,0.0725752413,0.300500721,-0.126818642,-0.190885425,-0.222850621,-0.320384949,0.140795976,0.0816492662,0.231226698,0.0727098063,-0.331775546,-0.290635526,0.218228295,0.0144847352,0.0734080821,0.0171685237,0.0081556337,0.130576298,-0.0746434405,-0.0820560977,-0.00337845157,-0.387059122,-0.172767639,-0.190116242,-0.00241987919,-0.0911961198,-0.169777289,-0.362519264],[-0.0439670645,-0.00899181049,-0.0906457826,0.00295454822,0.0480873436,-0.120270804,-0.0937535465,-0.032191705,0.138863161,-0.0768173859,-0.0882448405,0.00374190905,0.038729243,0.163443193,-0.140461862,-0.10879337,-0.0937139615,-0.0496110171,-0.0851771757,0.0684748441,-0.104870297,-0.0945114568,0.0377084911,0.084475942,-0.0744526684,-0.191709638,0.0672084317,0.0872300193,-0.0752029121,0.0425015092,0.107114777,0.0109832138],[-0.00396057591,0.19175683,-0.00343199656,0.00819732714,-0.0102997106,-0.0873338953,-0.314389676,-0.091628924,-0.066211164,-0.133903146,0.133057952,-0.236221716,-0.202290744,-0.22194609,1.04553628,0.104297303,0.0534254164,-0.192825884,-0.494722962,0.114861891,-0.139515623,-0.122807279,-0.0939183757,0.0404770933,0.0478106551,0.0119352592,0.162384287,0.305645734,0.0733425543,-0.127851591,0.207263514,0.424304992],[-0.041576881,0.0637366995,-0.345218688,-0.0459921546,-0.1055151,-0.0665521771,0.0578445941,0.0164246224,-0.164701551,0.0946237743,-0.112595581,-0.24826245,-0.029760737,-0.0755207613,-0.0179193653,-0.0892545581,0.0580803864,-0.123650149,0.021417439,-0.0577592589,-0.094450511,-0.0591112413,-0.10419485,0.128389493,0.0323268548,-0.207648844,0.117678612,-0.132954314,0.0635009557,-0.188844576,0.143118352,-0.168031827],[0.418112397,0.0179935414,-0.173151895,0.0368686728,-0.0645407736,0.361766875,0.335446239,-0.151614442,-1.0949018,-0.575350344,-0.10656786,-0.567523539,0.695762515,0.741832554,-0.238780797,-0.0940621644,0.0708415657,-0.143182755,0.0686612949,-0.071024783,-0.332321465,0.142811492,-0.211004809,0.10453663,-0.24302122,0.244993076,0.134590551,0.0374984667,0.28711623,0.128456295,0.0520762615,-0.373075515],[0.450442404,-0.0417563766,0.321295351,-0.234727293,-0.0713034123,-0.0763905272,0.054627724,-0.202153116,-0.489097595,0.313483536,-0.186599448,-0.403941661,0.462488949,0.18045634,-0.241223633,0.0047270949,-0.17132397,-0.268514305,0.319165468,0.238637224,0.0100161843,0.0209992137,-0.187115178,0.144921556,0.0690229386,0.253853321,-0.172193885,0.313784212,0.356660604,0.224314481,0.023095455,-0.0596212596],[-0.491425574,-0.0152433254,0.140427858,-0.0414780825,0.042591285,0.0197295584,0.330796808,0.234141052,-0.719588697,0.166634232,-0.0191978831,-0.0925776735,-0.140702248,-0.336678803,-0.119764842,-0.212282225,0.0926754698,-0.0262503438,-0.000897291291,0.11836201,-0.00862563867,0.116619639,-0.116953798,0.223820105,0.149739057,-0.160023987,0.0666953921,0.106454484,0.250849634,0.0059611951,-0.0290988367,-0.193517104],[0.916288435,0.54286468,-0.0157079622,-0.0950493515,-0.000193470856,0.376406372,-0.263484001,-0.172711074,-1.73807883,0.0235729609,0.0121615948,-0.276347607,0.790127277,0.580802143,0.0939559564,0.0881158486,-0.186232209,-0.00954052992,0.395530701,-0.0474651828,-0.0752979517,-0.0682576746,-0.0309256408,-0.268011242,-0.221364602,0.154838949,-0.094697237,0.100940004,-0.100719988,0.0165353436,0.0183660276,-0.546751857],[0.335334033,0.206110537,0.0236624964,0.0169595871,0.186745405,-0.0929892138,-0.1547371,-0.135051444,0.00749202957,-0.147612453,-0.0534215234,0.0691029206,0.213883877,0.246199638,0.0743183792,0.210692763,-0.141338527,0.156258509,0.195251584,-0.0343917385,-0.0425776914,0.0557049997,-0.0420681834,0.00123691896,-0.449168861,-0.0155010968,-0.021286739,0.298519373,0.148817673,0.0695180818,-0.0562761612,0.00254396908],[-0.0232063849,-0.0934249833,0.163658991,-0.295767993,-0.0330620892,-0.543477774,-0.490382165,0.152264535,-0.200832233,0.19702211,0.196189359,-0.051096268,0.119995974,-0.194214284,-0.0268513542,-0.136531964,-0.0223853197,-0.16954428,0.579678655,0.124347411,-0.0415746272,-0.00300794141,0.0302346181,0.131061941,0.104523696,0.00835987087,-0.163513377,-0.0960029662,0.191677332,0.18897447,0.0325977579,-0.312052459],[-0.457650453,-0.0278245993,-0.238563389,-0.0267520938,-0.211623713,-0.492234617,-0.0487657525,0.127735212,0.588620842,0.0703650117,-0.0467514545,0.285577923,-0.355429471,-0.195736587,0.179936275,0.0121602844,0.108469538,-0.0534411967,-0.332073271,0.0274410192,0.0595991835,-0.0723681375,0.0607906878,0.233417854,0.00514151854,-0.08193966,0.00138382101,-0.166775957,0.0662238598,-0.106059134,0.0442446768,0.342579395],[-0.0800626054,-0.00733454805,-0.134700239,0.163463399,-0.0649816096,-0.223749757,0.258061409,0.0218577124,0.337837636,-0.232029349,-0.0463980474,0.0270852037,-0.124823868,-0.32162568,0.230886653,-0.0986198857,0.106177352,-0.00723466137,0.0635975003,0.0327424407,0.0918068811,0.0739718825,-0.000726496393,-0.107867308,0.0162645578,0.00143104547,0.0106375646,0.169743925,0.0394955687,-0.0106258681,-0.190739363,0.116851859],[-0.0553326607,-0.1680298,-0.106106013,0.182228178,0.0529716648,-0.195666164,-0.0484053381,0.193789214,0.334198564,0.0715916306,-0.122479558,0.0885975733,-0.012327902,0.277853578,0.112402588,-0.0324316472,-0.211344972,0.0967923477,0.0666907802,-0.0937813967,0.0940620676,-0.033588741,-0.043793302,-0.019292349,-0.0583595932,0.143006757,-0.0197173245,0.0473282114,0.116007313,0.122928783,0.113934651,-0.00301489467],[0.0897556171,-0.00050097832,-0.151602209,-0.0811432451,-0.042727191,0.0480511263,-0.243700951,0.41789633,0.264753193,0.342492133,-0.0548841283,0.204093203,0.0134874396,0.189445183,0.102884106,-0.515349567,-0.0912472382,-0.240525499,0.721261084,0.278500229,-0.000720953685,-0.0591687821,-0.0214257427,0.265941024,-0.0193965305,0.170507148,0.0322929695,-0.190446973,0.00490863156,-0.00111861248,-0.00394119928,-0.518082142],[0.018878486,0.101037048,0.146530598,-0.10750632,0.0288894903,0.151233152,0.170737416,0.0359736308,-0.17680338,-0.243865907,0.0372531191,0.0694342107,-0.00566248968,-0.166575775,0.0567147397,-0.0985670909,-0.446320415,-0.176493198,-0.0789177045,0.121993087,-0.0888510793,-0.133449242,-0.0209891014,-0.0604495071,0.0717283711,-0.0300441105,-0.00694719888,-0.11455252,-0.0287843719,-0.124231614,-0.145430326,0.236128211],[0.041856613,-0.0564926416,-0.0505507886,0.0374047756,0.0689787641,-0.0419375598,0.0165647976,-0.11955981,-0.0149402628,0.0672203749,0.0211606324,0.112141743,0.0318532363,0.144545689,0.00680991728,-0.130251527,-0.379329979,-0.0395862013,-0.107831292,-0.112981454,0.0927569941,-0.128163606,0.0117722712,-0.0170878731,-0.198245272,0.307288736,-0.164149553,-0.0501876399,-0.165401801,0.139596984,-0.127312034,-0.0128602572],[-0.0968678072,-0.0129137281,0.0143421022,0.241908371,-0.0590507612,-0.0439425707,0.0029043688,-0.183803871,0.296748579,0.0849636942,-0.127870008,0.0469593108,0.165043116,0.0776247308,0.0236047693,0.128105864,-0.0752245858,-0.115761414,-0.157577708,0.0577812791,0.210137278,-0.4226484,0.0400259346,-0.127776653,-0.0815596282,-0.0149278678,-0.245468438,0.101399414,-0.130863443,0.129140466,-0.151204795,0.107922554],[-0.185364693,0.176315695,-0.109287977,0.394401789,0.0447775386,-0.160763055,-0.33014375,0.0579466857,0.265548855,0.0453616381,0.00670429971,0.0713293254,-0.138868883,-0.0199225917,-0.00645466801,0.00990990456,0.00557356374,0.0668041632,0.0477083661,-0.0329129472,0.00621877052,0.0873962194,-0.0569880493,-0.215409428,-0.198538989,0.0366621092,-0.13191627,0.0422255024,-0.473026663,-0.0960822105,-0.0454392694,0.0200594645],[-0.0489917435,0.168472305,0.119820215,-0.0993170813,0.0683835447,0.164616898,0.218882203,0.0964082927,-0.0860808045,-0.0779563487,0.0338403098,0.0193913225,-0.209306881,0.0808279365,-0.0192405451,0.0717385337,0.174809188,0.146699637,-0.14314048,0.0980124846,0.066354461,0.0208702758,-0.0331181474,-0.0955211222,-0.359612912,0.137838319,0.235637277,0.0570914447,-0.260264724,-0.0470495559,-0.0277027357,0.169212326],[-0.109688334,0.0720073953,-0.122562908,-0.0900036395,-0.137328759,-0.252765119,0.0323307887,-0.109839678,-0.206490695,0.198511437,-0.140823469,-0.268948466,-0.199001417,0.0441645533,-0.0494200028,0.0404169336,-0.158158123,-0.103377737,0.20445995,0.120243534,0.188288435,-0.0319497623,-0.240607008,0.164184913,0.202169284,-0.197066188,0.282520235,-0.107605509,0.0590161905,-0.105157293,0.0538369603,0.0370694995],[-0.298201501,-0.136056274,-0.156716242,0.200178236,-0.194368929,-0.0713130832,-0.0344601534,-0.463120669,0.00516115176,-0.373627126,-0.0506095625,-0.142355755,-0.121307462,0.0603193454,0.00456154533,0.00924254488,-0.0648888722,0.436894029,-0.795723379,-0.183724061,-0.0885320827,0.121283226,-0.169464812,-0.159217387,0.0049699028,0.0160422884,0.00151681784,0.16009669,-0.422278702,-0.346559644,0.243029505,0.366003573],[-0.103910051,0.132033139,-0.123492971,0.0701390281,-0.0102079948,0.0804079622,-0.181994796,0.174457416,-0.142195657,0.14342618,-0.093066521,0.0623900183,0.0630333498,0.0450823158,0.268993974,-0.174158663,-0.067325972,-0.0479076654,0.0973591059,0.0061770035,0.00252334541,0.0670451224,-0.0396119766,0.177751973,-0.029946737,-0.0233780816,0.108636737,-0.0139594255,0.402332395,0.236884654,-0.0576626398,-0.113272399],[0.0638717711,0.124266505,-0.0792480558,0.0516110137,0.0105957184,0.0142355226,0.203631192,0.0911119729,0.199008152,-0.241100386,-0.0155794946,-0.155096486,-0.418404877,-0.151254609,0.239238456,-0.147471547,0.0803653449,-0.377011091,-0.118240237,0.00636884058,-0.160812348,0.0739023387,0.127893239,-0.00325922994,0.0555774905,-0.150711775,0.0871833488,-0.0187473837,0.299797505,-0.143266872,0.244511634,-0.0365449674],[0.107538402,0.189046636,-0.129913881,-0.0671851113,0.0918031931,0.126238421,-0.255348802,-0.0043181316,-0.0306541771,0.0808975846,0.211747572,-0.142153606,-0.349457115,0.099167794,0.200529784,-0.0865997076,0.161127061,0.270050347,-0.0602549873,0.0187904127,0.0310694706,0.00397703517,0.0900302157,0.228790656,-0.0392958187,-0.0797826648,0.186422467,-0.265278935,-0.0172481705,-0.180138513,-0.20118548,-0.128352225],[0.704932749,0.215215892,-0.0235111732,-0.0908010602,0.765600204,-0.107379042,0.0439831614,-0.0526172407,-0.480113298,0.12025705,0.130946189,1.54800177,-0.239457637,0.179882765,-0.0263784211,-0.0312806442,0.135738716,-0.0542115755,0.183537334,0.183222041,0.201125026,0.5848943,-0.167918637,0.338300139,-0.101651654,0.0144718504,-0.0905857906,1.24992311,0.294964939,0.209163234,-0.563726723,-0.0271536894],[-0.237021148,0.0621423423,-0.0907864273,0.665555835,-0.158160865,0.0723419189,0.00316424854,0.48098737,-0.285748512,-0.175852105,0.19884187,0.000777001202,-0.0386327729,-0.557212174,-0.509304285,-0.0346292853,-0.134103283,0.294666409,0.140370712,-0.183399171,0.0375586413,-0.0795167387,-0.113040693,0.0274694245,-0.345598906,0.160649538,0.0221171323,-0.197066948,-0.20707868,-0.490333289,1.38994956,-0.195466101],[0.107434198,-0.116242841,0.153903231,0.117263086,-0.0256016199,0.321174949,0.0226724241,0.100659609,0.344933659,-0.0161734484,0.0886477008,-0.114535093,0.122881465,-0.0349875018,-0.0520833358,-0.0579146333,-0.0799763948,-0.175612897,-0.0326066054,-0.103643522,-0.144475922,0.0271518994,-0.053561911,0.159338832,-0.0359660797,-0.107661135,-0.112574838,0.100934461,-0.0575137548,0.0418044291,0.366912931,-0.0628847033],[-0.0607159622,-0.142540351,-0.00194296823,0.0481712744,-0.0347185209,-0.268439889,-0.282870352,-0.0448697768,-0.0292129721,0.155919269,-0.0125246467,0.130285561,0.0834975839,0.0336977057,-0.0922274292,0.0437134169,0.0873826817,-0.031932041,-0.0403207392,-0.0239672065,-0.0370796248,-0.0976648033,0.112121068,0.0153976129,0.176032797,-0.161492571,0.0371059328,-0.0487160757,0.0751798451,-0.194202185,-0.0533729009,-0.0869910121],[0.157992572,0.182617709,-0.00904147606,0.123824298,-0.078123495,-0.0280391797,-0.0178557597,-0.0576560423,-0.00732894707,-0.0167409424,0.0803970397,-0.0927821845,-0.0890830904,0.0624979958,-0.104630657,0.24131462,-0.119273551,0.00519115804,-0.0254282616,0.0893615484,0.00636834232,0.0780057907,-0.00966168381,-0.0386773907,-0.099816218,-0.0679364875,0.00705754058,-0.0773555413,-0.282605737,-0.195080057,0.237775862,-0.155474395],[0.17295146,0.0497184619,-0.0668171421,0.176278695,0.0251047611,0.00423094584,-0.35431695,0.0546548516,-0.0421110764,-0.148768306,0.252499014,0.321199656,0.111539774,-0.0147194173,0.191937506,-0.201741502,-0.0243380908,0.1564565,0.124885261,0.0646822602,0.0628931224,0.173426896,0.0260201953,0.362530261,0.163811803,0.0194166228,0.150346786,0.0982046053,0.118890613,0.0107648065,0.0273758341,-0.190368041],[0.142197296,0.191404492,-0.0129458178,-0.137829185,0.028266523,-0.335401863,-0.0645500943,0.0893467665,0.0617321357,-0.0972663462,0.0705794469,0.0402490646,0.138131455,0.0220785812,0.0573388152,-0.00565530593,-0.0752683803,0.136652991,0.209802151,-0.216522902,-0.508301973,0.0629410818,-0.0190168004,-0.00110097695,-0.0209043771,-0.139984816,0.134222075,0.0820126608,-0.0980517864,0.0290182196,0.117116109,-0.0306519996],[0.202037036,0.185744077,-0.100799754,-0.170421734,-0.0471641421,-0.323136955,0.213115945,-0.015183256,0.15094769,-0.104502887,-0.0747216642,0.0870381296,-0.0706491992,0.0249098204,-0.108607784,-0.154674381,0.0498666093,-0.041662965,0.00801578816,0.017284926,0.209524095,0.0222554486,-0.0587996691,0.222528607,-0.0382153578,0.0611504875,0.0485786721,-0.258035451,0.247070238,0.114678934,0.00132056756,-0.0499171838],[0.121504799,0.0524392128,-0.14260821,-0.341177016,0.157010213,-0.117204979,-0.303717494,0.107405782,0.241146132,-0.129662082,-0.0563508049,-0.0369367488,0.124894425,0.238748938,0.0373239741,0.0230248347,0.14637053,0.180793241,0.0531728491,0.0316889025,0.135861188,0.0918571874,0.00472603226,0.0158058107,-0.221247286,-0.227269918,0.11086867,-0.0239223726,-0.0013250995,0.0611905865,0.00729658315,0.0776349753],[-0.0405348539,-0.126319811,0.244682819,0.098494634,-0.217736349,-0.140494674,0.207643807,-0.137885571,0.143862724,0.0117740799,-0.0932846516,0.191281125,-0.104890913,0.0959691182,-0.272963762,-0.276339173,0.0574703589,0.0330549031,0.109252125,-0.0678078011,-0.127089575,0.0106485682,0.0914480016,-0.244629085,0.407375664,0.300606102,0.100889519,-0.00714890892,0.0489960387,0.134591207,0.149355575,-0.0619933233],[-0.184047669,-0.0580732897,-0.0384584963,0.0292293336,0.0243105758,-0.0187711809,0.170150176,-0.0191372707,0.074693799,-0.173951507,0.08623261,0.0113605829,-0.0598799549,0.0738139674,0.0801973864,-0.201078981,0.0170191731,0.0724852309,0.0316240154,-0.0342728272,0.110100493,-0.0875045583,0.0534824207,-0.018815564,-0.121279411,0.108548187,0.0294214897,-0.103809461,-0.305540681,-0.0989504009,-0.0625701472,-0.136771053],[0.178060114,0.220482394,0.096312575,0.0644519404,0.0297782589,0.0425355695,0.0558313616,0.0839318484,-0.0072213565,0.0867206976,0.105148003,-0.0461904556,0.0480389372,-0.0808486938,-0.0127722789,0.0178095829,0.140083089,-0.0118165733,0.0370469093,-0.0612606741,0.276429057,-0.152682975,-0.106654711,0.037020687,0.272452682,-0.198765844,0.228402853,0.211098537,0.0806294829,-0.0453882143,0.0378145278,0.156869531],[0.0323669463,0.35713169,0.191345409,0.224111557,0.25374037,0.546883702,0.256583452,-0.0406498909,0.238086998,-0.0875097662,0.261139452,-0.295339227,-0.145337686,-0.0737526044,0.0654537678,0.193353727,0.143965378,0.118961014,-0.0740975291,-0.0924011916,-0.176291853,0.00912784971,-0.209576294,-0.356434464,-0.0261753332,-0.372169495,0.555017948,-0.125405595,0.179074168,0.334376603,0.20399785,0.12178769],[0.131875515,0.110704444,0.182190254,-0.06868276,0.236831725,-0.083528392,0.102690332,-0.0802570507,0.0274998993,4.47998536e-05,-0.0970248878,-0.187267855,0.0594518147,0.565604329,-0.150768474,0.101446539,0.164404079,0.0410461091,0.312148958,0.305755168,0.362133652,0.179497719,-0.00492509268,0.0826045126,0.133602947,0.109048814,-0.129633874,0.171890482,0.129726544,0.111931756,-0.120323017,0.0184347518],[-0.237783313,0.163541332,-0.0733091533,-0.0270205699,-0.10970892,0.159844756,-0.489616096,0.211343914,0.0965621918,-0.240453884,-0.0732530951,-0.0400513597,-0.262966245,0.311516047,0.125709012,0.0092429053,0.201880231,0.600858152,-0.175273985,-0.313830674,-0.0217899736,0.264161915,-0.225479409,-0.675517321,0.0384721644,-0.119509481,0.257418394,0.224798843,-0.0453048795,-0.0381652452,-0.034444645,-0.0488312095],[-0.0807221532,0.082532309,0.206564665,-0.259915322,-0.0787585154,-0.269312531,-0.00976088364,0.153531492,0.0963272005,-0.0325759463,0.0546966828,0.00741771841,-0.13687256,0.068202354,-0.0958726481,0.00751544908,-0.0335712358,-0.0306430366,0.485454172,0.0511161536,0.117472723,0.00824518688,0.181708366,0.0229019672,0.162813976,0.143193901,0.115247972,-0.0634304062,0.0233819205,-0.0526809618,0.220359445,0.0566358343],[0.269809991,-0.179435268,0.606226802,-0.12842828,-0.134318456,-0.0144486558,-0.198904261,0.547807693,-0.0480548069,0.179261357,-0.124121197,0.0936603695,0.127133593,-0.0318505615,-0.425681204,-0.46561411,-0.22492294,-0.231190652,0.666291893,0.246974304,-0.103339098,-0.0548565835,-0.206144497,0.337886453,0.2838296,0.405672103,-0.21596913,-0.157763809,0.0417216793,0.161544248,-0.0396901146,-0.234532297],[0.183775067,0.023728326,-0.0736102909,0.0910534114,-0.0681302249,0.0709580705,-0.123259582,0.0441948436,0.0787778497,-0.000405875617,-0.0253504366,-0.0245401096,-0.181933135,0.030369347,0.0584330074,0.254395932,0.0885031372,0.337691456,-0.16120699,0.105992772,-0.0549854673,0.0646401569,0.0379122868,-0.0692289174,0.12731567,0.037450362,0.180694029,0.291421086,-0.106909312,0.0555708408,0.0504820868,0.175728381],[0.135781512,0.191364706,-0.0565667823,0.162107185,0.0248023588,0.110424206,0.0203669388,-0.00747019798,0.0872352198,-0.0213279948,0.0591446199,-0.14135623,0.0798449591,0.122997373,0.0304403063,0.472352237,0.209105968,0.0203400552,-0.198243827,0.0831740946,-0.0937050059,-0.0421629399,-0.280170918,0.202485174,-0.0669799596,0.162609026,0.0727808997,0.051967416,-0.0104790172,-0.245356932,0.109412387,0.0627535507],[0.113782309,0.28158018,-0.184782967,-0.0889396444,0.123199478,0.0742204115,0.081201911,-0.0724960566,0.118404157,-0.186016321,0.328049064,0.0172815081,-0.216478765,-0.18148686,0.161021277,0.135377675,-0.0373457447,-0.00568535505,-0.0960452557,0.0894001573,-0.254220694,0.136798859,0.222218767,-0.139703766,-0.141876891,0.333391845,0.22118488,0.0666057914,0.0453196354,0.0381288417,0.292255282,-0.0942190439],[0.155308902,0.00119667023,0.06714122,-0.273837417,0.103093721,-0.499755412,-0.253593534,0.156685621,0.255792469,0.0308589023,0.0234558955,-0.0138172256,-0.0381973088,0.0526604354,0.300294608,-0.173985779,0.0058728708,-0.053478431,0.231235415,0.10126666,0.171702251,-0.17366305,-0.296815813,0.562865078,-0.0305741802,-0.309626937,0.0332158171,-0.165614709,-0.0921753347,-0.145953432,0.0114669139,-0.0877788439],[0.119040944,-0.254419953,0.136290848,-0.216269836,-0.121379383,-0.300551683,-0.295492828,-0.882976115,0.0397776552,-0.0489929169,-0.138535544,0.0314953625,0.0345845297,-0.061214909,-0.0976686105,-0.189083666,0.210614428,0.0455367416,0.388886124,0.0262581836,0.140183344,0.149670914,-0.160034671,-0.0322547592,0.118351042,-0.379310578,-0.0765108764,0.0519539677,0.177696943,0.0333673842,-0.157062173,-0.124708049],[-0.197526261,-0.0219157413,0.0610648841,0.418365598,-0.404073179,0.548575938,0.123077624,0.348113358,-0.0473676249,-0.0934254378,0.111128092,0.0884094462,0.369217753,0.114993662,-0.265661508,-0.0537982248,0.123334475,0.137220219,-0.120972395,-0.151017547,-0.369353592,-0.0195693169,-0.399381667,-0.387331486,0.0780887678,-0.156631976,0.166037947,-0.104851916,-0.413253248,-0.35375464,-0.0110963034,0.0326505303],[0.0125602717,0.117331803,0.0495534092,-0.0906990021,-0.12207403,0.00115801825,0.212786913,-0.0291333683,-0.0403605029,-0.113935016,0.0270086154,0.0781751424,0.158279732,0.0788630918,-0.0476623774,-0.136143208,-0.158841506,0.00322714099,-0.145658359,-0.0483318605,0.116033614,0.145942777,-0.207150698,0.16144596,-0.180277228,0.125755087,0.150490165,-0.199384198,-0.118939698,-0.0377844125,-0.0524294116,0.0603372753],[0.0257233027,0.189786538,-0.0598934926,0.205878153,-0.126237124,-0.114424556,-0.152144954,0.0102568557,-0.129493311,0.0222772751,-0.144945264,-0.00634006923,-0.150949523,-0.0663439333,-0.0343059748,0.0997925699,-0.164583012,-0.114207365,-0.0232755933,-0.0530917272,0.0552570485,0.0186922476,0.110648938,0.0543764904,0.0880837291,0.197856024,0.0939296558,-0.124755271,0.397853255,0.10879156,0.0540942922,0.104609311],[-0.0146846417,0.0289380308,-0.219437018,-0.02381525,0.116555184,-0.0834150016,0.174738482,0.026228087,-0.0462408252,-0.0830581039,-0.0661332384,0.0178887006,-0.159872904,0.170200348,0.0144999372,0.101063512,0.0554480217,0.0898292214,-0.114903651,-0.295388728,0.0303996559,0.116866603,-0.156677306,-0.0949835777,-0.0682535246,-0.182656676,0.129562899,-0.32864517,0.0574086234,-0.176476881,0.0627239272,-0.270285696],[0.158828452,-0.0637212768,0.0565524325,-0.514232159,-0.62510854,-0.00567449583,0.0470354222,-0.491180867,0.148435995,0.101250261,0.0747331977,-0.0802648813,-0.139050007,0.269471794,-0.161512688,-0.0326938927,0.163115755,-0.685447872,0.0354229882,-0.199582547,0.331843466,-0.353738636,0.135815084,0.00209344854,-0.0430913344,-0.00132759253,-0.432808518,-0.249664694,0.0902677402,-0.134776846,-0.29965362,0.11289791],[0.0467161238,0.0904987231,0.189987943,-0.148358792,-0.262334108,-0.145775199,0.51792872,-0.225400329,0.283119082,-0.405567229,-0.0341215543,0.080108732,0.127010286,0.274753571,0.0431177467,-0.301996022,0.178229362,-0.194095477,-0.0611087568,-0.212587789,-0.275694042,-0.184171379,-0.0699063912,-0.398482293,0.0427508019,-0.459069252,0.161504716,-0.125007465,0.11677482,-0.0312666632,-0.0361524783,-0.134395152],[-0.220699459,0.179769278,-0.0924367532,0.0465189144,-0.383868963,-0.058184538,0.111806057,-0.190088958,-0.0417732857,0.027526632,0.0376398712,0.0751487017,-0.0421687402,-0.0633347183,-0.0210215971,-0.052424334,0.00127605267,0.138993964,-0.195879176,-0.291028321,0.0840612948,-0.104932487,0.155234486,0.123707265,-0.292690426,-0.0472442508,0.159664586,-0.225996897,-0.112071894,0.158437923,0.312325209,0.00188673194],[-0.0257371385,0.0454986058,0.0257503111,-0.0580111779,-0.0920270309,0.0457768738,0.0547857285,-0.231717736,-0.0928977132,0.0428278223,0.350427866,0.127199382,-0.0353522636,0.0691601485,-0.126607686,0.0572882891,0.00280506513,-0.0786291659,0.111284435,-0.167953745,-0.214603081,-0.279829562,0.276698709,0.0635128543,0.152403325,-0.125038356,0.278538585,-0.170487836,0.155337378,0.0298221149,0.22672452,-0.0478760079],[0.0164023321,0.00384610775,-0.100231715,-0.0153094204,0.0976902694,-0.158199549,-0.17940554,0.0292091444,0.063323319,-0.0444659144,-0.0178323314,0.0917154253,0.0811831281,-0.0951942503,-0.0332634673,-0.222250313,-0.329375833,0.0740551129,-0.035343308,-0.109243222,-0.0677881166,0.105420366,0.0284707099,-0.115304299,0.0824403986,0.157289371,-0.0841940194,0.112333722,0.266324997,-0.139820099,0.23464188,-0.0277439319],[-0.143889874,-0.00445380621,-0.274760962,-0.0562029481,-0.00875495188,0.232797369,0.1852386,-0.198192284,0.142745003,-0.421336025,0.318389326,-0.0500608385,0.0318015702,-0.243568897,0.0122513836,-0.258258998,-0.0895419642,0.203075707,-0.181058675,-0.289722353,0.218944997,0.0380313359,0.31538868,-0.196532935,-0.125284746,-0.00405231118,0.256049484,-0.194975793,-0.0856681168,-0.227178141,0.344946295,0.284760684],[-0.035841953,0.0383150876,-0.17408216,-0.0992993638,-0.147572979,0.00346132996,0.233067423,0.27783826,-0.00335452473,-0.0743055418,0.194827884,0.12072847,-0.155041605,0.25107193,0.0752148777,-0.00242860359,-0.0861275867,-0.118571475,0.0963929147,0.0156309977,0.077981174,-0.0688037202,0.184217229,0.0191731825,-0.101125769,0.211635798,-0.00908595603,-0.0536099523,-0.173798412,0.110063903,-0.0364129171,0.147912651],[0.184473753,-0.00980185345,0.0030227683,-0.0702178627,0.263148755,-0.0259459261,-0.0447510891,-0.00754414871,-0.00357753341,-0.128695592,0.413373232,0.231271535,-0.0628016889,0.0539608747,-0.0932289958,-0.0152121047,0.0920807943,-0.228490129,-0.143149763,-0.18299596,-0.0975577235,0.0203653891,0.0274847485,-0.121789306,-0.224023789,-0.193270117,0.0207734276,0.0725297853,-0.024278691,0.00793559477,-0.0169568285,0.00186433212],[0.170433447,-0.440778702,0.149756342,-0.430135369,-0.000545547111,-0.353479743,0.427689046,-0.269496739,-0.214924365,0.257415742,0.110364042,0.02297494,0.147016093,0.112731956,0.0818635151,-0.0500425622,0.151797891,0.0740685463,0.211583018,0.423847675,-0.255561143,-0.540399432,0.116271995,0.243883163,0.12030156,0.306873113,-0.407134473,-0.0570246279,0.162108243,0.144748047,-0.0848982781,-0.314810008],[0.106130973,-0.0346550532,0.217673287,-0.00285228924,0.0437590294,-0.0151554737,0.100939848,0.0244281702,-0.0594795719,0.101508491,-0.0725769922,0.10064663,-0.221841455,0.15711315,-0.021640379,-0.130384773,0.1020566,0.0362627506,0.124544017,0.0156941991,-0.0368279591,-0.0567807108,0.0100470241,0.00461202906,0.279109597,-0.126770437,0.0430777743,0.305169761,0.177324608,0.113550097,0.00884786807,0.0686888546],[0.101757549,0.0933645591,-0.169483364,0.126271203,-0.0180011541,0.0635479912,0.0754043311,-0.048777733,0.0774867833,0.133304596,0.000907605281,0.068643555,0.0959073827,0.0407908224,0.0293418337,0.0493907072,0.132326618,0.0461389273,-0.0364866555,-0.0964856669,-0.0588672906,-0.016566949,0.0154299047,0.256644011,0.374703795,-0.159390852,-0.0404218622,0.171019271,0.106272325,0.0350358784,0.135615125,-0.207419381],[-0.0266402978,0.0577485412,0.0427946597,0.0398578197,0.187362015,0.085690178,-0.014534696,0.41004166,-0.03477256,-0.325936466,0.0574380755,0.0180025157,-0.185910836,-0.104204983,-0.0974480733,-0.136669621,-0.164629519,0.0330629945,-0.103726409,-0.00984366331,0.125686944,0.221258253,0.162013292,-0.0834355131,0.246499464,-0.123325646,0.126900449,-0.160411552,-0.0648489594,-0.201294854,0.00477116182,-0.0478121415],[-0.147900566,-0.441076845,0.19219622,-0.105783097,0.0337875225,-0.103808127,0.165148854,0.0167456791,0.166651532,0.0929905772,-0.0431372002,0.269148201,-0.124658123,-0.149210259,0.00220173574,-0.154014677,-0.065724805,0.088398464,0.0470431037,-0.145310849,-0.104688294,-0.0803714916,0.0789511204,0.201792628,0.213395968,0.0401867367,-0.135799155,0.307072312,0.0827583894,0.0222807378,-0.0223334506,-0.138931215],[0.099740319,0.175587267,-0.178187937,-0.0738422275,-0.150206536,-0.0813397318,0.0555927642,0.0572138317,0.170116737,0.00990057085,-0.0356877036,-0.0136903245,-0.23260881,0.171809211,0.0171259325,0.0553714782,-0.0450283848,0.0126938196,-0.0430574678,-0.133010611,0.0299398992,0.0225923173,-0.005383824,0.0125886491,-0.226942584,-0.00503524859,0.0951631293,-0.213821292,0.0652435869,0.0455317982,-0.00967650674,0.118222535],[-0.0653525665,0.0942552313,0.0538133867,0.0955895931,-0.014017703,0.109211706,-0.0340182371,0.157233179,-0.0448235013,0.0534119196,0.00323968008,0.12791054,-0.0622837953,0.0539570265,0.0857487023,0.0181750972,0.431901544,-0.0121433791,-0.0443940163,-0.00844155531,0.013688907,0.0373329706,-0.097443372,0.0647071302,0.033192154,-0.0661760643,0.0952110514,0.0530226044,-0.187616095,-0.0106460415,-0.0836579502,-0.19673866],[0.162018061,-0.0805479288,-0.155759871,-0.036625728,0.00232426031,-0.0584370084,-0.214072675,0.0482880436,0.089531891,0.0383354537,-0.0258003492,-0.174379334,-0.21728009,-0.0675858632,-0.0274162963,0.204251915,0.203857362,-0.0997100249,-0.0702999532,-0.0342811048,-0.175885201,-0.142402083,-0.0779294074,-0.18608509,0.0290827397,-0.28337419,-0.177611277,-0.0444228724,0.343426079,-0.077040635,0.0739262179,0.108571924],[0.0620874353,-0.0430987217,0.0783720091,0.0535794832,0.225200146,-0.0443756245,-0.0510831848,1.47569168,-0.156501904,0.0343407281,0.0314003378,-0.0922067761,0.158322096,-0.0626639798,0.0379573479,-0.0539153107,-0.128470629,0.283619016,-0.192462519,0.0376751497,0.0716239288,-0.0425031744,-0.0911691338,-0.00253734109,-0.115442589,0.294201821,-0.0470290631,0.0281958673,-0.134236649,-0.11774388,0.0835554451,0.150252581],[-0.081393674,-0.0173162911,0.098688893,0.124468744,0.0396428928,0.0159561522,0.0248589739,0.029357139,0.089808926,-0.123639688,-0.0432251208,0.0781375095,0.0504858904,0.00428111712,-0.037943095,0.172004372,0.305099189,-0.0189601239,0.0298657157,0.0935689136,-0.177229062,0.0503027476,0.0397707261,0.0856254324,0.157260522,-0.242160514,-0.0110604661,-0.0115574114,0.326670468,-0.140178517,0.00761292409,-0.0302714501],[0.0963919535,-0.753203332,0.0510274358,-0.594219506,0.0590574667,-1.03909886,-1.26157618,-0.47046712,0.149653658,-0.231494293,0.73218447,0.677278459,0.237325937,-0.28053242,0.301943809,-0.27864641,0.828105509,-1.02625537,0.420094043,0.120911263,0.707132995,-0.0449720658,0.457359791,-0.163810328,0.0806178749,-0.576062858,-0.152685866,0.0998168662,0.0756898448,0.215038225,-1.05290556,0.200593308],[0.265135378,0.2524755,-0.463775516,0.00528382789,0.191537529,-0.0943304375,0.456505567,0.40461579,-0.63087523,-0.250364304,-0.390240937,0.0683985278,0.124774754,0.182148054,0.15703027,-0.050642278,0.168414384,0.231808782,0.362956882,0.0580984764,-0.0686761886,-0.50456953,0.218417168,-0.0498318896,-0.248363718,-0.351539671,0.213909715,0.106129386,0.113040604,0.0998243019,0.370310128,0.128773347],[-0.0357089229,-0.125943512,0.03260874,0.112083599,-0.138578027,0.00436668377,0.147011295,0.208225355,0.0414463319,0.0637258664,-0.0466409922,-0.207147345,-0.0499633141,-0.0819693431,-0.141791761,-0.0766507685,0.107723914,0.0321682058,-0.155983686,0.218079925,-0.014136455,0.113446288,-0.0516209826,-0.0600917451,0.0945333242,-0.0328182057,0.0576151535,0.130703419,-0.113334648,0.0180284865,-0.0372649133,0.0644128174],[0.222010121,-0.083539702,-0.0222141985,0.0512050427,0.0783108547,0.0128047066,-0.014280078,-0.0492383242,-0.0977031216,0.0313766524,0.0488465354,0.00147746713,0.0524911582,0.0519849136,-0.217925936,0.125203148,0.243501097,0.0302200913,0.349063516,0.0230893753,0.0809760243,0.0224432498,-0.0224385969,0.0753749311,0.0160139725,-0.129634678,-0.0743772686,0.179822579,0.146377325,0.395462513,-0.0289955847,-0.213857174],[-0.00252934452,-0.121024951,0.105384484,0.0857832879,0.00764665566,0.292746186,-0.0852524787,0.000105401035,-0.09451776,0.0917107314,-0.0682238266,-0.105058737,0.117505208,0.103919655,0.0147001324,-0.0476510823,0.0696048588,0.00822558254,0.0156457759,-0.046720624,-0.034622401,0.223646149,-0.0315967649,0.156742394,-0.0227156933,0.140400037,-0.0724209175,0.0408043452,-0.120005399,-0.0625152811,-0.0158241149,-0.0760755166],[0.226777464,0.0625353158,0.130008548,0.0345860794,0.0447738245,0.0171391293,0.353383183,-0.00994995795,-0.0989756957,0.289461881,-0.243513942,0.0108121,-0.0411224626,0.0847786665,-0.309206337,-0.0108795529,0.16874595,-0.248757228,0.19005394,0.10370779,0.118344866,0.107734084,-0.0718357861,0.134524673,-0.146743745,0.0911529586,0.0878421739,-0.170634344,0.0578080304,0.408977598,-0.123213232,-0.150970235],[0.161936328,0.516925216,0.128617376,0.185744733,-0.0428452417,0.648590147,0.26022324,-0.0533638708,-0.111554399,-0.144161701,0.419592828,0.128864482,0.0358805694,0.0654568523,-0.313077778,-0.0838836655,0.123576917,-0.040606983,0.0435162745,0.023952974,0.149818957,-0.217424199,0.494065374,-0.137669787,-0.296216041,-0.013897107,-0.181297287,-0.134813592,-0.213422567,0.124738738,-0.233934462,-0.0936064646],[0.0744641945,-0.0862227231,-0.0467967503,-0.0116761718,-0.140944302,-0.144399479,-0.20987387,0.104895689,0.111791708,0.212411225,-0.0752562508,-0.0789221376,0.0261464175,-0.108342767,-0.0968568847,0.254187554,0.0408841744,0.0485422872,0.0276251975,0.0738922805,0.0320901461,-0.102632239,0.0270706434,-0.06232775,-0.242086768,0.0592124239,-0.141113222,-0.027669182,-0.139952347,0.00436567329,-0.0673404783,0.18300958],[0.104752108,0.211635992,0.193185672,0.330506116,0.383051306,-0.204018772,-0.185050339,-0.111600459,0.384272873,-0.0923507288,0.186324328,-0.195468441,-0.184319451,-0.647790909,-0.00390656851,0.361651629,-0.0906597078,0.229148254,0.160395458,0.308506668,0.139955789,0.0466167405,-0.131418154,-0.000118950673,-0.105527364,-0.364164531,0.507763028,0.407297015,0.00679074693,0.216979221,0.00389261637,0.502999842],[-0.00547917373,0.028365517,-0.091473043,0.101033889,0.10269437,0.353928447,0.106942803,-0.0014460145,0.330198586,0.066492863,0.139645129,-0.19473815,0.141718656,-0.155449972,0.454671472,0.248509675,0.104222275,0.108588032,-0.19259204,-0.143105507,-0.0389327109,-0.0726238191,0.0133980978,-0.0220660884,0.0808619559,-0.20142065,-0.032247521,0.0761146843,0.0647653565,0.262634933,-0.146890447,0.144026712],[-0.116420694,0.398783475,-0.010159866,-0.0230980292,-0.157926098,0.0535855554,0.296215355,-0.109542035,-0.0823488683,-0.232262373,0.169194117,-0.0244661905,-0.169681683,-0.154935271,-0.372865885,0.124620728,0.124789633,-0.608540177,-0.15119797,0.0787921473,0.397724599,-0.319007456,-0.112626627,0.108205006,-0.0437342711,0.159368396,0.0100279395,0.0498132743,-0.121276699,-0.0208450872,-0.0577952266,0.0625910386],[0.221008837,-0.147692859,0.297605515,-0.0817610249,-0.0298580602,-0.185144216,0.142658025,-0.0876392797,0.0270876437,0.12998642,-0.0935687721,-0.0513986722,0.0203200523,-0.122072026,-0.346180975,0.213191018,-0.117122889,0.0315213278,-0.180630356,0.172522858,0.126893952,-0.135246843,-0.1966784,0.163756028,0.258343071,0.0130683267,-0.0719946772,0.00190554082,0.348499507,-0.0586358346,0.053613998,0.127739146],[0.0681310222,0.0996282697,0.019250704,0.0207696706,0.198266938,0.180219233,0.057533171,0.395418972,-0.120678127,0.239232972,-0.431588918,0.28019172,0.111264288,0.344500273,-0.21733883,0.18275173,-0.0568130612,0.596907318,0.0362050012,0.288581163,-0.72016418,-0.588263571,-0.582506299,-0.315660506,-0.0410247147,0.0566405766,0.123999499,0.133274481,0.0575099438,0.089010708,-0.0174591634,-0.14589183],[-0.0157387387,-0.0835837796,0.0963842347,0.1118275,-0.0367042385,-0.0573807172,-0.0160287134,0.0893666595,-0.0906595588,-0.00152455759,0.0291191638,-0.0029225254,-0.0414799079,0.0699337944,-0.134381384,0.201492548,0.0672826692,0.0154472962,-0.0751686841,-0.0329714902,0.0626685694,-0.0364118554,0.0459355079,-0.0678124279,0.0671196356,-0.280052185,0.0941224694,0.0232011955,-0.0798368603,0.134511217,0.179463416,-0.0141510451],[-0.0260701235,0.0341431908,-0.0541700795,0.193470195,-0.105735503,0.167048261,0.0333702639,-0.0189698692,-0.00119394262,-0.321433604,0.225436911,-0.121750459,0.0895308405,-0.00563226687,0.189357817,0.317767411,-0.151632458,0.047988642,0.0955641568,-0.213714853,-0.0195385553,-0.144917384,-0.0398616455,0.124214232,0.00781370979,0.0411043093,-0.0139473379,-0.143127844,0.0474176705,-0.102346323,0.0178589784,-0.000313985918],[-0.0297968891,-0.0624173731,0.157636032,-0.237573177,0.240815863,-0.154837593,0.0691622123,0.0340195931,0.0249144435,0.000987856882,0.0601141267,-0.0144800413,-0.081291467,-0.198276475,-0.0377397835,0.11997392,0.0135893701,0.0289254934,0.013795685,0.112582482,0.249588221,-0.0728354231,-0.125159875,0.115348108,-0.15371348,0.121179432,-0.0640819296,0.0860714614,0.0816639811,-0.168838874,0.0310188066,0.0559386387]],
bias:[-1.43657696,-1.17582166,-1.31180322,-1.17561817,-1.39006841,-0.617595375,-0.836260378,-0.405951768,-1.20231628,-1.20093679,-0.758959413,-0.0667965338,-0.645934045,-0.905848205,-0.626192033,-1.11220276,-0.962350488,-0.598989844,-1.12549615,-0.966487169,0.0367498286,-1.48103964,-1.18732524,-1.05320323,-0.678112924,-0.787439585,-0.666878045,-1.38577735,-1.51747072,-0.965565145,-0.382568628,-1.17724097],
middle:[[0.0743336529,-0.439292222,-0.0124950679,-0.438337386,0.416876256,0.153878555,-0.188363299,-0.0355243161,0.146681175,0.140490904,0.375352979,-0.221878499,0.171946853,-0.0560100488,0.167078316,0.0331379473],[-0.0110732336,0.291254878,0.208041593,0.101933867,-0.588865638,-0.488212526,-0.133368134,0.200820997,0.110113956,0.50803566,0.119211413,0.16259861,-0.199244931,-0.106283821,-0.236903757,-0.107092038],[-0.26983133,-0.311815917,0.144380927,-0.00453663804,-0.128615752,0.324568212,0.254515231,0.183902845,-0.323257685,-0.362057954,0.172970891,-0.183405891,0.261734426,0.0596366897,0.399269849,0.0202773232],[-0.333448529,0.171903729,-0.0137425847,0.0221171193,0.00173830055,0.11122109,-0.0863174871,-0.382337987,0.251267612,-0.0203403961,0.00399381295,0.0726571456,0.454999864,-0.0966971666,0.0928339437,-0.61708957],[0.301292509,-0.0832755491,0.234742075,0.294785351,0.0138313603,-0.0306893867,0.0441440009,0.0679714531,0.185693473,0.317260861,0.263193965,-0.945798814,0.207333729,-0.0648866147,-0.542921901,-0.263449937],[0.0707494542,0.0989943296,-0.553731978,0.209955916,-0.306420743,0.040104907,-0.102804862,-0.404310554,-0.235783592,-0.443414867,-0.45403108,0.129517362,-0.137555942,-4.71152598e-05,0.179519907,-0.179526642],[0.0743272975,-0.158801392,-0.0773212835,0.12034218,0.195459664,0.085398823,-0.247298539,-0.649123847,-0.259052008,-0.137237266,-0.592717946,0.0427916199,0.166537732,0.00988554023,-0.143633679,0.0115931416],[0.014889542,-0.0698146746,-0.457481503,0.0355394445,-0.17807506,-0.513990581,0.0138066495,-0.707110763,-0.178108975,-0.12961106,-0.360978574,0.160310522,0.0445201732,-0.0749058276,-0.182951063,-0.480964243],[0.0967918858,-0.191649839,-0.403966188,0.176490605,-0.0321536921,-0.113671944,-0.117506005,-0.359411478,-0.0647248402,-1.00232172,-0.529256165,0.170767516,-0.108244151,0.0250658542,0.00784537848,-0.13700065],[-0.233839348,-0.0836784244,0.150345355,0.144693658,0.327804863,-0.450993419,-0.156303108,0.478007674,0.0357880108,-0.0875068009,-0.423027992,0.0585494824,-0.492788225,0.191725045,-0.0855998397,-0.314275712],[0.148746803,0.0193104744,-0.0431284681,-0.198409468,-0.00669502327,0.0468668826,-0.152662694,-0.0856324285,0.369130075,-0.449290216,-0.0334170088,-0.331980526,-0.354422331,0.0669085532,-0.318537086,-0.331321299],[0.0064201341,-0.458512455,-0.196404606,-0.237171993,-0.228561684,-0.465340912,0.147857398,-0.976030469,-0.379876345,-0.360877901,0.0641955808,0.413032889,-0.04914454,-0.0950803235,0.0800646469,-0.0794302821],[-0.199647099,-0.74994719,-0.125914857,-0.0804083422,0.142380133,0.108846642,0.145598009,-0.116888508,-0.0113678426,0.0559579432,0.197156966,-0.110461578,-0.286475271,-0.114774153,0.0602775589,-0.109772563],[-0.0895397663,-1.00955164,0.118415348,-1.07291436,0.0241298918,-0.464797169,0.031775184,-0.552701414,0.117042094,0.0406880826,-0.228032172,0.157782927,-0.0909256935,0.0948999226,0.249875098,0.0238235984],[0.214635566,-0.29486239,-0.541621208,-0.0309526715,-0.122297905,-0.380453944,-0.153122857,-1.1500566,-0.0712499022,-0.250807196,-0.764400601,0.127789482,-0.0866911858,0.0870655701,-0.376007855,0.151263714],[-0.150827423,0.289000988,-0.115182407,0.197749212,-0.3914904,0.233765781,-0.416514248,0.186236605,0.0100754257,-0.0541648939,-0.357920825,0.151222825,-0.0157738868,0.109270513,-0.0785509273,0.0760042593],[-0.300634772,-0.488589704,-0.146451071,-0.633582234,-0.107296526,-0.0823727325,-0.00777050015,-0.550662935,0.329706401,-0.109352887,-0.149043798,-0.148398578,-0.160401046,-0.129380867,0.247816667,-0.380139202],[0.300333083,-0.381712884,-0.565864921,-0.419972628,-0.393865615,-0.372056842,0.396394104,-0.364619642,-0.463546723,-0.073479481,-0.771330297,-0.735447347,-0.508455634,0.0340710022,-0.1765728,0.114627197],[0.0477864742,-1.08811581,0.321317762,-0.726154268,0.189998657,-0.299373925,0.386813462,0.0807020143,-0.0291148275,0.138769478,-0.0303694848,0.105837226,0.107833773,0.00597024383,0.240869373,0.0871748403],[-0.156670287,-0.601191342,0.334605008,0.201325193,-0.00309934653,0.13456279,0.0235737134,0.377627403,-0.0633146316,-0.11297857,0.106747128,-1.09946287,0.43539235,-0.0160621572,0.157754511,0.184401095],[-0.057530947,-0.398003578,-0.104690731,-0.516867459,0.231630996,-0.486315012,-0.419359624,-0.139963001,-0.0219702981,-0.151260063,-0.00738512212,-0.141439512,-0.258293867,0.164120793,0.164042398,0.0884566084],[-1.41691971,0.0494400077,0.210831031,-0.306803614,-0.17396982,0.274792284,0.0120743867,-0.33879301,0.235095054,-0.228192493,-0.462323755,0.596216321,-0.229142919,-0.119776852,0.234599441,0.143342346],[-0.270685226,-0.464170009,0.025538424,-0.144245505,-0.197040781,-0.0412954688,0.224238858,0.134185821,0.465275139,0.0875135139,0.183941722,-0.140397295,-0.164524481,-0.0296940748,0.145748898,-0.119112432],[-0.334646195,0.0138670253,0.231689796,-0.183089316,-0.054706566,0.333340168,0.0611077733,0.329943717,0.166032851,-0.11235711,-0.0768640116,-0.0980137587,-0.0173006859,0.219641179,0.164911255,0.15556559],[0.0399468467,-0.245432526,0.175139382,-0.00513340626,0.0491085909,0.0984480605,-0.0123778945,0.090700537,-0.161057413,-0.0194834452,0.0752689019,-0.0615989156,-0.327718168,-0.154751286,-0.132888436,-0.284182698],[-0.0324900448,-0.309244752,-0.391435355,0.060885191,0.00182966504,-0.26097092,-0.189646348,-0.507108331,-0.268933713,-0.641394734,-0.161733702,0.240993395,0.113782972,0.192991629,-0.295634389,-0.281325698],[-0.456754744,0.0139737083,0.0870643258,0.410526127,0.067975305,-0.124365255,-0.338874817,0.0555183105,-0.865072727,-0.100666463,0.194120958,-0.433866322,-0.170569092,-0.385022283,-0.161271259,-0.124138743],[-0.35697937,0.185875565,0.52030158,0.249344051,-0.221388921,0.0785386562,0.0467537902,0.272403747,0.173442602,-0.0678584129,0.0863514841,0.474023283,0.06705603,0.0833717585,-0.231921017,0.439952463],[-0.299819052,0.115319394,0.373821229,-0.382362187,-0.130328193,0.228647411,0.286084324,0.194519982,0.0423530042,-0.199661031,-0.0292706992,-0.216785058,-0.421795934,-0.357598364,0.0106388675,-0.0566900522],[0.0744924024,0.260640919,-0.0339410752,-0.0303875096,0.198310524,0.110233754,0.0891261548,0.162076548,0.138425529,0.100019522,-0.119181313,-0.330547869,-0.482026607,0.154193968,-0.149027765,-0.426578939],[-0.124368809,-0.131352544,0.213269562,-0.0457527004,0.165591598,-0.228224501,-0.0018781313,-0.934410036,0.0317526646,0.161578178,-0.415672451,0.000153599874,0.310192168,-0.112422176,0.0527028106,-0.208245829],[-0.396955341,0.352319658,-0.178109601,0.0390099175,0.0787663236,0.349909753,-0.285357535,-0.0564354062,0.111824989,-0.537288189,0.349850684,-0.114262745,0.219774917,-0.0141175743,-0.154575065,0.387854338]],
offset:[-0.0290977173,-0.785049319,-0.91105026,-0.725536585,-0.330528289,-0.674702823,-0.00518609025,-0.711032212,-0.175497085,-0.868075252,-0.590302408,0.0491564274,-0.660831392,-0.0713061765,-0.137612641,-0.129586175],
out:[[-0.10159184,-0.0873751864,-0.0855215564,-0.0910670981,-0.100631572,-0.0258098058],[0.0638819113,0.0539414734,0.0542187318,0.0698527619,0.0617653914,0.0251323003],[-0.0482368506,-0.0548697524,-0.0524613,-0.0486340262,-0.0434362069,0.00329020177],[-0.000165219768,0.0238660946,0.0256259236,-0.00603082869,-0.00487806136,0.00885812007],[-0.00688701868,0.00788283721,0.00887898263,-0.0131734386,0.0139885088,0.00375193823],[0.0653054416,0.0550385751,0.0507718995,0.0733658522,0.0618182607,0.00381596526],[0.0532333627,0.0495611764,0.0452514067,0.0603278354,0.0544383749,0.0118602701],[0.0688610896,0.069065921,0.0671407953,0.0715620592,0.0637249798,0.0151728159],[0.0557360724,0.0477175377,0.0464863144,0.0656545982,0.0513156727,0.00838863291],[-0.0357470214,-0.0414199978,-0.0433391482,-0.038844537,-0.0351147614,-0.0202821381],[0.0426426269,0.0341235735,0.0341943167,0.0485373698,0.044147227,0.0438374802],[0.0970008299,0.0848756433,0.0825287849,0.0863871574,0.0937846825,0.00843568612],[-0.0649933666,-0.0437897705,-0.0407936238,-0.0686887577,-0.0636643618,-0.00972407684],[-0.0284828916,-0.0304141622,-0.0291116238,-0.0211664867,-0.0219087414,-0.00327745872],[0.0517305173,0.0386219211,0.0358320996,0.0566635467,0.0518874712,0.00548359659],[0.0163985621,0.0075784307,0.00718151452,0.0155435679,0.0109304525,-0.000469530409],[-0.0795325041,-0.0592364334,-0.0516706407,-0.106749728,-0.0780185238,-0.014146504],[0.0324318036,0.0264125131,0.0265284684,0.0163084231,0.0292919371,-0.00736894505],[-0.0504152067,-0.0426897556,-0.0375833027,-0.0723565295,-0.0519858152,-0.0216239933],[-0.0449538194,-0.0497403741,-0.0494529903,-0.0415005609,-0.0495912693,-0.0143308705],[-0.0646478832,-0.0574661344,-0.0566648804,-0.0577963591,-0.067737177,-0.00836918037],[-0.0305378381,-0.0110003622,-0.00582619291,-0.0578781366,-0.034131553,-0.0012167102],[-0.00774735399,-0.0442752913,-0.0508986562,0.0958153456,-0.0182000007,-0.0105274906],[-0.0575013347,-0.0648018792,-0.0617444441,-0.0543950461,-0.0571812727,2.2127686e-05],[-0.0255135,-0.0162710436,-0.0156406909,-0.0289990827,-0.0233456511,-0.0207713936],[0.0415775552,0.0411211737,0.0396023467,0.0614956878,0.0441866703,0.0156743322],[0.0208295714,0.0264517367,0.0261337198,0.0345342346,0.0197333619,0.0159260575],[0.0417447984,0.0395892672,0.0394342467,0.0511821918,0.0297444854,0.00954425428],[-0.0982721671,-0.0684519559,-0.0602442212,-0.139279932,-0.0917314589,-0.0293430146],[-0.0939323232,-0.0959457606,-0.0965150595,-0.0878835246,-0.0986767188,-0.0341101773],[0.0377114452,0.0461353846,0.0435701013,0.029431209,0.0363943465,0.00698890956],[-0.0456500985,-0.0469668619,-0.0441823527,-0.0500621013,-0.0411717035,-0.00178931851],[-0.105027325,-0.0719362795,-0.0659401566,-0.118140779,-0.123348303,0.0146847265],[0.440844923,0.427603841,0.422767907,0.445873082,0.428676367,0.0883580297],[-0.193279728,-0.176546484,-0.145994112,-0.337470293,-0.205096111,-0.12329606],[0.260688514,0.2772744,0.275623739,0.241125599,0.271137595,0.095753029],[0.126153752,0.113195807,0.106844015,0.116480015,0.13965632,0.0456590839],[-0.203683451,-0.150909573,-0.167314515,-0.206895992,-0.18461822,-0.0861185044],[0.105082043,0.0761216134,0.0669419616,0.157274768,0.0946971253,0.0466931276],[-0.381093591,-0.392493606,-0.396757513,-0.324999928,-0.375305414,0.0102609172],[0.149227098,0.115587242,0.110867083,0.170349672,0.149312496,0.035572432],[-0.544223011,-0.542156756,-0.565919757,-0.470386088,-0.516271234,0.0273599867],[-0.248835459,-0.248475477,-0.236456633,-0.237608448,-0.246018812,0.00799356028],[-0.162595302,-0.146938846,-0.143495992,-0.170542508,-0.156218424,-0.0278427042],[0.180995956,0.130011901,0.117883451,0.218431443,0.189130634,0.0465631299],[-0.021452032,0.0807975084,0.0835053325,-0.0885922834,-0.0135541931,-0.0172376167],[0.0928771719,0.0926395506,0.0874777064,0.0900473967,0.0985505879,0.0140204178],[0.112218253,0.103262573,0.0968850255,0.121565193,0.116685733,0.0367110111]],
shift:[0.029668875,0.00481670862,0.00432299264,0.0217166636,0.0333621092,0.0610684268]
};

#[rustfmt::skip]
static NET2:Net=Net{
mean:[47.6020737,-1.50687063,1.34877706,7.08691359,-10.1384983,-3.34229136,0.443573892,0.000237995904,0.443335891,0.442361027,-0.000252362603,0.00121285312,0.100509949,0.125351071,0.0576356202,2.46689057,0.745988846,2.46932817,0.0460011512,0.26997298,0.269797862,32.7568398,0.0635078251,2.48939681,2.47117496,-0.000984924613,0.268482536,0.267951787,0.150000006,0.0540684685,2.83215809,2.6855576,0.743495941,0.270000815,0.26960367,-0.0167512521,2.70776081,3.62026787,0.759743333,0.270077199,0.269523114,-0.0662358105,1.1015228,4.95324373,0.788899601,0.269861042,0.269483119,-0.212797239,0.484223247,0.833235025,1.42383647,-0.000304674031,-0.0934606045,-0.000681174919,0.0928478017,-0.376375556,0.432528526,0.432130694,-0.438672006,-0.175207391,6.21764469,-13.0459261,0.0651595592,-0.274134547,0.269573092,0.269928277,5.49925613,4.10640669,0.875697315,0.940313697,0.893894076,0.961354911,29.3680248,21.0951271,0.0890241638,0.0555814356,-0.00927070808,-0.0155571336,-9.36718082,-0.0609590672,0.900663257,1.62429368,0.330520242,0.476538748,0.432144046,-0.0374342576,18.5713654,6.39828682,0.10818392,0.279862493,0.275649548,-0.435493231,0.0185032301,0.0504177548,0.134120822,0.108065203,0.343912989,0.344897896,-0.0324037895,-2.12726188,4.57418537,-5.75711441,17.1856194,-23.0252934,-0.00337992003,-0.184513301,0.399656504,0.128777415,0.42723465,0.139719725,1.94940686,1.41239321,0.000177606053,0.000223107199,-0.0222206172,2.64369046e-05,0.360803932,0.399044514,-0.0816581324,-0.229854241,0.276879281,0.082812205,10.3783054,-1.65516293,3.70874739,1.39731026,0.499978572,0.],
scale:[0.0720481053,0.544617474,0.770548403,0.197253808,0.0908577889,0.107972801,2.97883987,13.1245136,3.01512861,3.17526007,38.6848145,8.63749981,18.9243088,4.41996288,7.00309086,0.107004598,9.80532455,0.0887685791,7.15522528,4.59739304,4.59965467,0.0637084618,33.1101761,0.110071674,0.0883074552,0.304813147,6.05711603,6.06141424,10000.,8.36778164,0.0919953287,0.110155672,10.0038939,5.6913023,5.6953845,16.3941174,0.0953218043,0.125697508,9.80040932,5.92263269,5.93066216,5.54874897,0.0710656792,0.152491152,9.4399271,5.79490328,5.80707216,3.6141963,3.05239129,2.08855033,0.476107359,2.32187724,3.82480526,28.5665398,11.0103865,0.231190532,4.74389029,4.74854612,7.54367447,2.1679244,0.130609185,0.0884068534,7.50458479,3.7287631,6.26165819,6.24630356,0.189477414,0.171995386,3.25736856,4.41965485,4.16920805,6.78016996,0.0940832794,0.164239675,0.599409699,0.660733044,1.55042875,0.854853511,0.0581054352,5.8286767,0.558716357,0.371590585,1.01850176,0.986410916,6.28991699,9.09955978,0.115323104,0.15771243,11.8628845,5.86286306,5.82096004,7.20522404,2.0299859,0.264477134,11.570899,0.494946659,0.192106336,0.246304661,0.515002608,0.0912931487,0.28524223,0.151279822,0.0916388929,0.0604288206,2.07739758,0.402583122,0.361483395,1.30561817,7.0742116,2.07221317,5.92602444,1.38719928,261.067993,218.476639,2.75252676,129.106339,4.14778042,3.74864984,3.39302588,2.55434322,2.50869131,4.6784091,0.103746235,0.144600004,0.362828195,0.657802701,3.50081897,10000.],
weight:[[0.218424037,0.0555959828,0.0874162242,-0.00967719965,-0.23641026,0.368216008,0.205948159,-0.274891555,-0.114513762,0.272979617,-0.139168397,0.26399523,0.0188649725,-0.460935414,0.542101026,0.647824526,0.0459638983,0.285339683,0.26178062,0.474875957,-0.184595704,0.284096271,-0.0199772492,0.000466603728,0.0537095293,-0.536272466,0.529596448,0.0945799947,0.111959942,0.542467892,0.281208724,-0.0187441539],[-0.197981223,-0.112516873,0.109353252,-0.0250443947,-0.299694419,-0.0760162696,-0.225340843,-0.207529724,-0.0695992485,0.258805305,-0.671818972,-0.162183002,-0.168239281,0.207402572,-0.0555128381,0.0699508637,0.318153173,-0.0235545523,-0.0824714303,-0.9684003,-0.199500024,0.104063354,-0.0259250086,-0.0654084682,-0.0231420714,-0.107502371,-0.0858209878,-0.221013784,-0.282524318,-0.111822493,-0.394989729,-0.0938002691],[-0.186727643,-0.116016492,-0.00937319081,0.191306427,-0.0453602858,-0.171707466,0.161209464,-0.0583938882,0.430047601,0.2050706,-0.182951778,-0.291844964,-0.17863518,0.12322481,-0.152528211,-0.0733478069,0.407649159,-0.00839421898,0.119422831,-1.66920245,-0.346005231,0.189485028,0.294055462,-0.130897179,-0.14498274,0.167454824,-0.218053475,-0.471598774,-0.607354283,0.0979079008,-0.133259535,-0.00269643846],[0.148045585,-0.503266454,-0.299675852,0.146347865,-0.000273306039,-0.208236769,-0.00563413091,0.30548647,0.148485675,-0.0335628502,-0.258383721,-0.103330366,-0.310039222,-0.117656462,-0.116653688,-0.162304044,-0.131613642,-0.35592857,-0.286033213,-0.14498879,0.110711083,0.199810743,0.339784831,0.0970620736,0.00995247625,0.660264611,-0.364430636,-0.0196097028,-0.443784833,0.146350875,-0.15622656,-0.30651477],[0.0203378275,-0.0270592291,-0.0759180039,0.108736493,-0.18272385,-0.128490716,0.0150118805,-0.00896975771,0.148096487,-0.0521977432,0.125429749,-0.00180722843,-0.117064208,0.300618172,0.237533271,-0.0158606898,-0.130141795,-0.0705487728,0.0778503716,0.109953538,0.122406572,-0.0712340027,-0.193986237,-0.0712288618,0.00726847351,0.293625742,0.0183699783,0.0125951115,-0.190261364,-0.0502859205,0.0227622241,-0.0410416946],[-0.0908763856,0.00933372136,0.137470022,-0.0817355886,-0.234567329,-0.0758319274,-0.165349618,0.0610884167,0.228822887,0.0692487583,-0.05900383,-0.0452145562,-0.000933510251,-0.046612706,0.0494101606,0.184134498,0.00845748838,-0.16654329,-0.170824498,0.00104071375,0.00715272548,-0.337278932,-0.0898472443,-0.17639859,-0.100536145,0.19404161,-0.0476881191,-0.119259998,-0.290175438,-0.371382445,0.025680067,0.124134935],[0.376271933,-0.30000791,-0.0452947579,-0.026431486,-0.231546178,-0.108096689,-0.105643861,0.0985049978,-0.173430994,0.0664335117,-0.36382249,-0.205796927,-0.0280256812,0.159019947,-0.163389698,-0.161430523,0.170234501,0.0167900492,-0.0122023225,0.142362878,0.0153481876,-0.00174613507,0.256824464,-0.0358809158,0.0179929584,0.0477367193,-0.14528881,0.0481378846,-0.0509051085,0.0929720774,-0.191713899,-0.117588192],[-0.0871663764,0.0279466491,0.241835251,0.107657172,0.0432311408,0.135416418,-0.00430933479,0.0815294683,-0.0800772682,0.127619535,-0.0239122361,-0.0787467659,0.159783259,-0.0247750338,0.0494459793,0.0436144769,0.00212040963,-0.208995774,0.104164481,-0.177166358,-0.126555875,-0.109329112,0.102549106,-0.0920568556,-0.196057573,0.0440779738,0.122295149,-0.325126082,-0.104430854,0.0389683321,0.237922475,-0.0692890361],[0.204643652,-0.138185263,-0.0954115987,-0.146860227,-0.0514080226,-0.0152836218,-0.132392123,0.0926621035,-0.160170406,0.336057276,-0.155849114,-0.0573992394,-0.0153467562,0.0450056009,0.00231961347,-0.332304537,0.0805516392,0.109693676,0.131841943,0.153018057,0.0474040546,0.00981418975,0.217715487,0.0304849967,0.143584669,-0.0807094276,-0.293933809,0.118058741,-0.181587696,0.0682940409,-0.298724353,-0.131057411],[0.164361641,-0.125001654,-0.00937580969,-0.1311277,-0.0458888002,-0.240383506,0.0395189151,0.0674545243,-0.331689835,0.110077448,-0.289278537,-0.0451314934,-0.0430764444,0.0221633203,-0.148172453,-0.211522818,0.130044043,0.0727127343,0.145316407,0.00847534835,-0.0131943272,-0.130294979,0.318200976,-0.00607449841,0.053264264,0.0602080524,0.0248714294,0.050107304,-0.125467002,0.0914532095,0.0208561383,-0.00496396981],[-0.0787477419,0.0205092821,-0.0260989591,0.117413595,-0.10294994,0.0683506131,0.013632169,-0.00656369235,-0.00735679083,-0.0135080079,-0.0323312357,-0.0910552368,0.30803141,-0.189129174,0.16862604,-0.0166536439,0.101185158,0.0355711132,0.115240306,0.180375084,-0.0716399923,-0.0949231535,0.163546696,-0.061500214,0.137541041,-0.142296001,-0.129156306,0.244332179,-0.129192993,0.0120142447,-0.0316095315,-0.0289270673],[-0.267417073,0.335598856,-0.363570005,0.170532137,-0.145426303,0.267036557,-0.272835404,0.213244274,0.166574076,-0.130652547,0.14003779,0.295703501,0.0572521724,-0.104448371,0.067997992,0.172410741,-0.13263981,0.285164028,-0.132129684,-0.156908214,0.095114693,-0.0972620621,-0.284763336,0.0139304781,0.021986261,-0.211665019,0.0626432896,0.471362233,-0.0100185601,-0.269724071,0.164644659,0.0252523422],[0.0109283961,0.0517212711,0.0725917891,0.136176407,0.123824894,0.324795246,-0.0774803013,-0.0995494649,0.0251699947,-0.0245154668,0.187338933,0.0586773418,0.0637869239,0.131142721,0.179765642,0.146075502,0.100547247,0.0588885061,0.18285647,-0.0125937723,-0.186876744,-0.237091124,-0.18039982,-0.0249836463,-0.210857183,0.140008956,0.154615507,0.0125742937,0.122930259,-0.169527039,-0.0149562992,0.0739594549],[-0.497278333,0.119782425,0.0501285754,0.144314677,-0.380044103,-0.0838065371,0.298644304,0.235942557,-0.41383779,-0.274956048,-0.0593669079,-0.332550943,0.044505991,-0.438417852,-0.0539238825,0.114198908,-0.138638541,0.173124269,-0.239717975,0.0696399882,-0.162531078,-0.0556472838,-0.376724571,-0.158899516,-0.359465808,-0.191379145,-0.0266271904,-0.0962613449,-0.191284284,-0.0972660556,0.0264528301,0.153828904],[-0.228966311,-0.098569952,-0.0332826078,-0.134036496,0.0396017991,-0.247371539,0.0372622348,-0.141188815,0.0336873643,0.17384465,-0.0251481887,-0.147027388,-0.0394650437,-0.082630232,-0.0774654225,0.0279690102,0.0559729971,0.367815554,0.0747761726,-0.00638904469,-0.115180336,0.0700078011,-0.11035978,0.066382952,0.0868043005,-0.13993676,0.0197539125,0.276317328,-0.0289030727,0.120701671,0.117799357,-0.165411323],[0.0984266549,0.434833854,-0.042447865,0.273318529,-0.453709036,0.194523677,0.154599741,0.366711378,0.0410381295,-0.347578496,0.215225548,-0.153337702,-0.547159314,-0.208884045,-0.201699063,0.0661261976,-0.243684039,0.150337785,-0.118251756,-0.139440864,-0.279782057,-0.0590277202,-0.130501494,-0.118019685,-0.241472021,-0.00816293992,0.474460691,-0.389134884,-0.341657102,-0.32589227,0.421031505,0.0137258992],[-0.0297542512,-0.113956138,0.0876629874,0.0204432979,-0.106598616,0.0803701133,0.0184766278,-0.0453306101,-0.206555769,-0.27955085,0.175968394,-0.0707223862,0.0969090387,0.0477211177,-0.0639634654,-0.0148832574,-0.0365827084,-0.232039481,0.00181848544,0.0019491557,0.070533663,-0.0388656296,-0.0954471305,0.0602864064,0.0530800298,0.284200966,-0.156483755,-0.00129353232,-0.12560688,-0.148795322,-0.0151868165,0.0563070066],[0.0655617863,-0.014095841,0.174452916,0.24670589,-0.244508684,0.105878793,0.240129501,-0.170889378,-0.0953975469,0.0944530889,-0.0266579185,-0.0275112204,0.0112255141,0.00266580703,-0.0378597453,0.0227880683,-0.0964581296,0.0669513121,0.0471218601,0.11691051,0.0542056151,0.153201506,0.157316163,-0.119156078,-0.0177453347,0.210998446,0.135975122,-0.153919384,0.0931433514,0.211881146,0.128664881,0.22484307],[-0.0497993231,0.0746376663,0.0192670841,-0.125102505,-0.0111592775,-0.0603791289,0.171924576,0.0511363782,-0.168193102,-0.0752518699,0.0835307837,-0.0162545498,-0.168922246,-0.0611287877,0.00369490311,-0.10229817,0.0454120077,0.0668913797,0.00550077716,0.157261953,0.00232302072,0.111316219,0.0666534007,0.0832320675,-0.0960220248,-0.0576904155,0.0456293337,-0.0140327495,0.10301172,-0.0922773778,-0.0784688145,0.1662357],[-0.227057531,0.0595482774,-0.0462320223,-0.00742192566,-0.222711951,-0.0426034592,0.0117455572,-0.270573378,-0.0404908136,-0.0208356678,0.0216178782,-0.0762925148,0.0589238107,-0.242188513,0.0124621131,-0.00612252206,-0.218979344,-0.200836807,-0.137343422,0.015973473,-0.252894878,0.257325321,-0.163809642,-0.10330981,-0.0825820416,-0.16089578,-0.089991577,-0.00238538836,-0.0400124714,0.124241427,-0.0822448209,0.180690631],[-0.0743896812,-0.0397490375,-0.0422377177,-0.0817703009,-0.00559718581,-0.224122703,0.0221028477,-0.425239921,0.0482002497,-0.0969499424,0.0747003555,0.0829362497,0.182020217,-0.275972545,-0.123096988,0.310013056,-0.175565556,-0.116080187,-0.0973130688,0.0831627622,-0.299034268,-0.161733642,0.04167803,0.0397871993,-0.155439243,-0.135036707,-0.167857736,-0.183728799,-0.019559795,-0.0943221599,0.139613122,0.0043779877],[-0.114179574,0.0220758189,-0.133297026,0.133226752,-0.0556900911,-0.121873423,0.197905675,0.0179775078,-0.00235760934,-0.0778831095,0.0375508629,-0.0934476703,0.120627537,0.0472289026,0.00202568225,0.133852556,-0.127428576,0.0110011734,-0.208205372,-0.109697573,0.144227982,0.0677037314,-0.0782482624,-0.123899683,-0.144379839,0.081734769,0.0791386589,0.0146283004,-0.16583924,-0.0280641858,-0.0495935678,-0.0343193896],[0.0696464181,0.049298387,-0.00323833711,0.175301522,-0.035930384,0.176599339,-0.123237059,0.128075287,-0.122454129,-0.017604908,0.240479767,-0.00749433925,0.0080005154,-0.0174965728,0.0312227253,0.0508867428,-0.20782645,-0.0466534831,-0.172209665,0.12765643,-0.0669208393,0.18262589,0.0431384668,-0.300467461,-0.17106232,-0.0184048004,0.0907593518,0.0850329101,0.0431244932,-0.131364554,0.0651292726,0.0447645001],[-0.0834561661,0.107234113,-0.355780989,-0.0370543003,-0.0433687046,0.0171305966,0.138574466,0.343567044,-0.021679163,-0.669015586,0.139735699,0.086203821,-0.466511458,0.050943017,-0.194823384,0.121423617,-0.222405434,-0.0375201739,-0.405260652,-0.667915225,-0.220637083,-0.157282233,-0.204983369,0.0435817912,-0.131733209,0.163217217,0.314033002,-1.00054777,-0.660437942,-0.862672329,0.288835883,-0.0826710984],[0.38564375,-0.279392809,0.186984599,-0.180650294,-0.0133804996,-0.0961120725,-0.296812207,0.0155240512,-0.385336906,0.130900681,-0.0669616312,-0.216269836,0.0782925785,0.0896209404,0.098013863,-0.25620541,0.0440188907,0.00732584856,0.218698978,0.182510585,0.316192001,0.0610731356,0.291552901,0.0669736117,0.383493155,-0.0108288256,-0.218892455,0.382284969,0.306364983,0.425542802,-0.419540763,-0.118076473],[-0.0284219123,-0.0337111503,0.541145146,0.0264827274,0.258293301,0.317641467,0.0896895379,-0.0484456532,-0.0206794795,0.231281519,-0.0330657251,0.0121884858,0.0188288912,-0.450196564,-0.0891936347,0.0470626019,0.00214333134,-0.247296438,-0.00797237456,0.138344377,-0.100188673,0.279885411,0.0169944707,0.08826828,0.0286021791,-0.187750906,-0.276564926,-0.12755248,0.272033364,-0.152123526,0.12176276,0.0405720584],[0.139168426,-0.0741711259,0.123642206,0.445926934,-0.11043708,0.0379755162,0.0414710864,-0.00770893833,0.144477114,0.0108277854,-0.00500380993,0.0328218676,-0.0977278352,0.426199168,0.0359772854,-0.0947896168,0.250903696,0.0794375688,-0.00733819045,0.102021031,0.0241336748,-0.728388786,0.110876545,0.186434284,-0.223852858,-0.0407859199,0.000438956631,-0.0739850774,-0.0744517669,-0.207006246,0.0950959697,0.0584160574],[0.0497278459,0.243439943,0.121002458,0.444497585,-0.361366302,-0.0398229808,-0.0197178852,0.285483301,-0.081897147,-0.0295394957,-0.0616951212,-0.183327481,-0.133765817,0.444700509,0.0998104736,-0.256276935,0.204256684,0.0876387134,-0.077790834,0.139334127,-0.474878967,-0.73134315,0.163010731,0.0784032345,-0.620415866,-0.0903767049,-0.0595784225,-0.258669347,-0.0626383796,-0.219513491,0.133187264,0.397136211],[0.0824191794,0.0377290882,-0.0670492426,0.0869702697,0.113370053,-0.104515262,-0.145204365,0.0365933962,-0.0486100204,-0.0699254721,-0.00205966295,-0.00517302658,-0.105831131,-0.163046226,0.0892260447,-0.10688521,0.0335547365,-0.060691189,-0.0163620822,0.0767316073,0.0335378833,0.125133216,0.11112117,-0.0314490162,0.234216675,0.140156358,-0.124604821,0.0916605443,-0.089208588,-0.0151222087,0.0327818394,-0.0951396227],[0.176404417,-0.175382137,-0.241473839,-0.0270076264,-0.119841695,0.138362989,-0.122332022,0.282223225,0.107754618,0.110015139,-0.215889752,-0.00921406318,-0.098741889,-0.364498317,0.112122953,-0.389414549,-0.336915344,-0.171774551,-0.0658693612,-0.0419756584,0.0636605844,0.213032037,0.29391104,-0.0455795377,0.284931362,-0.0190378819,-0.388377935,0.250561953,0.275338262,0.402164727,0.196386218,0.228484973],[0.136049673,0.0497949086,-0.0225597583,0.166515663,-0.0771260411,0.146900594,-0.200367197,-0.205508962,-0.235947371,0.111432366,0.0834228024,-0.193410471,-0.133782074,0.0589520223,0.0585669428,0.0429820679,0.0198166464,0.00293619349,0.246896341,-0.0578208491,0.104100235,0.122941308,0.20264636,0.0797990635,-0.0339440256,0.0717318952,-0.0287429933,0.0445651561,-0.055480741,0.450979412,0.101858713,0.353706926],[-0.145074502,0.293245465,-0.0962594524,0.0600401387,-0.00766515825,0.248108357,0.109205514,-0.0948433354,0.107181445,-0.176918328,0.0385972448,0.245037243,-0.344772518,-0.00715520838,-0.12521261,-0.0686964393,-0.112139538,0.256012231,-0.191723019,-0.213253364,-0.192483246,0.13256824,-0.203436166,-0.031512145,-0.0184169002,-0.0624611974,0.325502336,0.0906477049,-0.248455256,-0.123419233,0.346423835,0.144047514],[-0.179355845,-0.190955743,-0.462112933,-0.104784615,0.0706370994,-0.0278671756,-0.0759346113,-0.133206308,-0.0222175438,-0.245872527,-0.0120627647,-0.168602377,-0.0990908891,0.00636876887,0.0111795338,0.0575683005,0.0390738025,-0.0286331289,-0.026113173,0.0684643835,0.00108477951,-0.153902665,-0.257401377,0.252808481,0.0933147892,0.241843522,-0.0422024168,-0.0274358205,0.162000954,-0.317544341,-0.0248891134,-0.0156476703],[-0.0530279838,-0.0696311593,-0.0107989935,-0.0949271247,-0.015053642,-0.218080074,-0.0294909421,-0.237605363,-0.0151083125,0.106700189,0.0381864682,0.0324727371,-0.034259636,-0.193436399,-0.0130963959,0.0756295174,-0.260896713,-0.296895593,0.0804476067,0.0428687297,0.0335731469,0.0802695751,-0.0697224587,0.0777374655,-0.10406597,0.00428420212,-0.119268812,-0.189198673,-0.0179492533,0.0837674439,-0.0413137823,0.0786648095],[-0.100271754,0.153403312,-0.101840228,0.239123613,-0.52833432,0.187690377,-0.021770414,-0.270552605,0.103672244,-0.24387984,-0.230674654,-0.108986542,0.574620306,-0.218281955,-0.012927237,0.253659844,-0.130411267,0.0335487723,-0.173136041,-0.103904493,-0.628856122,-0.20110932,-0.168759376,-0.0894205049,-0.532617092,-0.337257326,-0.179033905,-0.0869151726,-0.0354713239,-0.0568744056,0.237818435,0.273720145],[-0.0232490133,-0.277306974,-0.0842859,-0.30090484,-0.026652297,0.0191840809,-0.138145715,-0.0657603666,-0.147881791,0.09778741,-0.0722569302,-0.0208058227,-0.0728595033,0.0240896903,-0.109953262,-0.0748780146,-0.00578201935,-0.023810422,0.0667044818,-0.149323836,0.12363369,0.166934162,0.271803141,0.0538311712,0.0629686937,0.336322784,-0.236719549,0.260461509,-0.0822930187,0.239690915,-0.360382944,-0.115888163],[-0.206638336,0.191173002,-0.341741055,0.232895523,0.14900136,0.21193023,-0.187502265,-0.0816565752,0.138641939,0.00235400908,0.0757047012,0.0409797356,-0.173703894,-0.111121312,-0.11086417,0.34351483,0.110437907,0.0368525162,0.0735312924,0.36353898,0.0328061096,0.208751604,-0.0512081385,0.147936121,-0.0465043336,0.0264571756,-0.128640547,0.337848663,0.0640459955,0.174608424,-0.0482488088,0.287270218],[-0.215859428,0.183365986,-0.508231401,-0.0873099491,0.0593228936,0.104871824,0.0773378313,-0.0650868118,0.0825998709,-0.0481634922,0.176325396,0.00917597767,0.29854387,-0.261553317,-0.0560071394,0.00518658198,0.0124290707,-0.201028645,-0.108036816,-0.0425728746,-0.0436083227,0.166428804,0.121085756,-0.149296239,0.0791604444,0.130686596,-0.369189918,0.602318585,-0.22937806,0.0937391445,-0.126802504,-0.0030159147],[-0.0490925349,0.0813663602,-0.432294458,0.12742801,-0.215043753,-0.0885663405,0.0774988085,-0.15250358,-0.0553345978,-0.229490757,-0.132445082,-0.150454223,-0.0901260898,-0.0879945979,-0.0199496746,0.0341764316,0.201713994,0.409759998,0.0476254858,0.150912002,0.0123164942,0.044211559,0.0429424047,0.078378953,-0.0295305252,-0.165605798,0.0349519029,0.0759474039,0.0019452899,-0.0571142696,0.000942025043,0.258623332],[-0.0723213926,-0.0327279307,0.00721893366,-0.146811917,0.0693239793,-0.123343244,-0.0152205164,-0.203479558,-0.117982365,-0.0990952477,-0.0642208979,-0.226054609,0.0146066155,-0.105360098,-0.221811056,0.14026314,-0.389097929,-0.249102652,0.124849506,0.0232924111,0.0345920958,0.0564106815,-0.00384175288,-0.0875687003,-0.149454206,0.0852941796,-0.200357735,-0.259088904,-0.154455051,0.0546572171,-0.04871336,0.0777011812],[-0.146966681,0.147812903,-0.154091328,0.0592587255,-0.183163285,0.228531659,-0.0555954352,0.104918234,0.100392431,-0.263183177,-0.0694434866,-0.152703747,0.260558218,-0.235946238,0.194354966,0.225324079,-0.1982034,0.14506571,-0.106907181,-0.0731451139,-0.427557051,0.0929459557,-0.0863985941,-0.184321463,-0.364287823,-0.231212601,-0.341470748,0.00958527066,0.0680228397,-0.0250150654,0.0329378061,0.0277087428],[-0.000762216107,0.0521876924,-0.0735114515,0.0234964639,-0.0379312038,0.188039675,-0.380158246,0.0376301371,0.0558295622,-0.0928540379,-0.0227336772,0.188175872,-0.210501388,-0.0123143764,0.01236213,0.0304316822,0.0754106939,0.190471664,-0.0249523763,0.197717324,-0.0948335752,-0.00516510289,-0.110441081,-0.0116454456,-0.0531226248,0.143166244,0.240143344,0.0371227302,0.112719752,-0.110283606,0.191890195,0.0810518041],[-0.267113358,0.0622732304,-0.295530677,0.113928132,0.113675997,0.115849502,0.054737933,0.220165446,0.0384440534,-0.134174109,0.12785399,-0.0944527462,0.0303260386,-0.0985053033,-0.162831798,0.206278846,-0.190004796,-0.113698177,-0.0309769008,0.0124853114,0.171789348,0.570760131,-0.0545340851,-0.250600129,-0.0368801318,0.176782757,-0.186964571,0.136945277,-0.0723322704,-0.0726466477,0.0702685788,0.391401589],[-0.133601263,0.0652922094,-0.21546486,-0.0757499486,-0.0927359909,0.178538367,0.0592951179,-0.295891017,-0.44298768,-0.279346913,-0.0882911012,0.158911899,0.364055008,0.0616842434,0.262236267,-0.0494696647,0.0092427507,0.0215828866,-0.0598626435,-0.114383683,-0.0775054246,0.0848252997,0.0154670766,-0.0782545656,0.0668244287,0.197079182,-0.0282074567,0.135863572,-0.00442420505,-0.203711346,0.00919743534,0.167529941],[-0.168694168,0.215109468,-0.148635492,0.0102744438,0.233422279,0.0580144487,0.197489396,-0.350557983,-0.262227893,0.0150948158,0.0270815138,0.0350902155,0.0114694657,0.208774865,-0.0217380486,0.144861042,0.114316352,0.33509016,0.110506468,-0.129813895,0.100804366,-0.138534859,-0.0167512689,0.120680906,-0.378247261,0.0677542537,-0.126393467,0.104916155,-0.0264079869,-0.035926912,0.0292314198,-0.130845413],[-0.198103473,-0.016816739,0.111547999,-0.0353950113,-0.115525015,-0.13541168,0.105827376,-0.280039698,0.00580713246,-0.164971903,0.0391438641,-0.120361842,0.207156926,-0.282813668,-0.0437142588,-0.142407522,-0.208503097,-0.154766381,-0.0179899465,0.0559586734,-0.187537149,0.163539082,0.0395306572,-0.0756530613,-0.153112456,0.0222121123,-0.0637819245,-0.122104682,-0.16085282,-0.0400803462,0.0093801422,0.404386312],[-0.157852471,0.0138292741,-0.157330498,0.0371589959,-0.146337599,0.0354145169,-0.327345043,0.0241502319,0.0129484888,-0.257602006,0.0228921492,-0.068619363,0.0598311536,-0.0965553671,-0.0717842206,0.14368169,-0.224571854,-0.0875581503,0.0787955076,-0.027636636,-0.448130131,0.00598332286,-0.0717246681,-0.0080571454,-0.285894006,-0.167339623,-0.218286604,0.113500513,0.167597711,0.0932686627,-0.0547561795,-0.0133589776],[0.133094281,0.0263419617,-0.370328903,0.155785739,-0.190781459,-0.211518124,0.0315896533,0.291327,0.0423326045,-0.16745767,0.143641829,0.026449224,-0.225009397,0.0757953599,-0.122553207,-0.338430792,-0.0478695892,0.0200838931,-0.100178801,-0.0875503942,-0.0212004986,-0.0672672689,0.0168094691,-0.0929051936,0.0158157349,0.135961846,-0.13019748,-0.0979928374,-0.0915093049,-0.0711021349,0.0470349602,-0.171797469],[-0.107322954,0.0109656593,0.234410942,-1.05058408,-0.10593953,-0.0231639817,-0.914616585,0.115807123,0.215537369,-0.0769450665,-0.512758434,-0.0341405943,-0.140927777,-0.188674897,-0.042986244,-0.310782284,0.295073956,-0.0679941252,0.821674705,-0.100452095,-0.344879359,-0.137499824,0.497442067,0.501130581,-0.0695157722,0.222061738,-0.129401907,-0.618115425,0.307535052,0.418712527,-0.252488613,0.0102480073],[0.165710643,-0.071772933,-0.0166689083,-0.560919583,0.026967356,-0.150777742,-0.532440245,0.0458218753,0.0201925244,-0.00664759101,-0.155772179,0.0256407522,0.0294565391,0.0593934879,-0.109202623,0.0125982352,0.0223402884,0.0918125212,0.31749317,-0.0755026937,0.192627832,-0.0209816806,0.203657776,0.0349772833,0.153082803,-0.102928877,-0.196258068,0.0872786939,0.275090069,0.07148958,-0.28750509,-0.0866295099],[0.0951632708,-0.0301584546,0.0484445579,-0.231940836,0.0869879648,0.0485114306,-0.267023653,0.14223817,-0.0721735805,-0.15823245,-0.0773902237,0.0602330789,-0.105786264,-0.10548991,-0.0666843578,-0.105735362,0.177185729,0.127944827,-0.434833586,0.00708695268,-0.559816718,0.09927921,0.0930565298,0.673840046,0.0881429166,0.0187695678,-0.0667996258,-0.172721401,0.14144595,-0.0381576642,-0.194479719,-0.036378935],[-0.0399474129,-0.0292214938,0.0185799208,-0.639683425,0.0224933457,-0.0155356377,-0.651756048,-0.120555565,0.00236975215,-0.052755367,0.0414556786,-0.0161666628,-0.0580589697,0.0282945819,0.0766880065,0.0671597347,-0.0835511535,0.0362318754,1.04825974,-0.00348118646,0.056308087,-0.0739691406,0.236717537,-0.0260768998,0.108945474,-0.0126145659,-0.144197702,-0.0104789669,0.0283090491,0.0180412419,-0.11260245,0.09322083],[-0.0842104107,-0.0252366569,-0.0534563586,-0.164766341,-0.143799379,0.0489530638,-0.132342517,-0.0347703658,0.0212895051,0.0248111449,-0.319447547,-0.0816099942,-0.0148626333,-0.0175375622,0.0113601014,-0.0179081857,-0.089427501,0.110081911,0.483260959,-0.0465026945,-0.0175256357,-0.184816182,-0.012772969,0.361347258,-0.0484388433,0.016912546,-0.158485308,-0.267169088,-0.0238592308,0.165644556,-0.118567429,0.0214715693],[0.0831295922,-0.010151186,0.00231339899,-0.308109194,0.0674444139,0.0555112436,-0.253905177,-0.178506657,0.0201063026,-0.0652037263,0.0789890438,-0.0097716162,0.176428556,-0.00167412066,-0.160872787,0.0915767327,-0.133754894,-0.0326023623,0.13021946,-0.0301299691,0.0207212418,0.105588846,0.0163938254,0.0916161388,0.471791923,0.113372564,-0.0644716769,0.0956539139,0.0596739687,-0.013907833,-0.0984998047,-0.288266599],[0.124362327,0.0396438129,0.0187771469,0.150310934,0.0842764974,0.0545185171,-0.030107893,-0.0848539695,0.116652481,-0.0735778213,-0.0225986503,-0.0323560163,0.0562440418,-0.0226805266,0.00387747353,0.0449265875,-0.0151797011,-0.0378454737,-0.283672094,0.0117153088,-0.00189709524,-0.0681837276,-0.0534445718,-0.0737377107,0.0753710493,0.0573843792,-0.0112574231,0.0332955495,-0.13844575,-0.0470663384,-0.0594583005,-0.0010113538],[-0.0687418208,-0.0493168756,-0.0446351282,0.375538021,-0.0620799437,-0.0433216617,0.132733062,0.00668935571,-0.0498435684,0.0327686146,0.0996790007,-0.0791150331,0.0452292897,0.0570344403,-0.065483503,-0.0931560844,-0.100029066,-0.0229427759,-0.0105645442,-0.0355729684,-0.0811640918,-0.118507996,-0.145855948,-0.203613535,0.0183179211,0.0694408044,0.0322093442,-0.149161398,-0.105455965,-0.114015572,0.0329877064,-0.0568676554],[0.37095508,-0.243783712,-0.0828030631,0.0438122526,0.242490545,0.0433056578,-0.0453504436,0.541461706,0.12110585,0.178060427,-0.101138778,-0.107682943,-0.312241703,0.124677435,0.213150695,-0.75168705,0.226666853,-0.0441566743,0.0140686892,-0.0697782338,0.0727441236,0.00293950015,0.135704279,0.211484149,0.271013618,0.051609233,-0.0197125562,0.112556487,-0.0329478458,0.161959216,0.00623963214,-0.332879364],[0.414736092,-0.380604535,-0.245500505,-0.458851546,0.348154217,0.10937953,0.0501454473,0.467052519,0.159964561,0.178030044,-0.0770123675,-0.0797759891,-0.450376868,0.116524577,0.155643791,-0.861542225,0.0894154087,-0.139515251,0.0705075786,-0.168729544,0.240274817,0.136402145,0.274101406,0.0893331021,0.562753141,0.35435459,0.0336171947,0.267576247,0.148383155,-0.0562450066,-0.102579005,-0.462097645],[-0.12346369,0.220089585,0.00877571572,-0.0424844585,-0.00610693218,0.0572759174,0.0308767837,0.113977648,-0.147880048,-0.0277214963,0.0261099972,0.0451080017,0.00445529306,-0.00979295373,0.042433776,0.138205722,-0.175385147,-0.0987346023,-0.116655849,0.0554457903,-0.258015573,-0.328975469,-0.19597438,-0.0903128982,-0.0535467155,-0.284214705,0.0531959832,-0.109360844,0.00202593207,-0.165199518,-0.146664962,0.113471553],[-0.196870536,-0.00196662499,-0.0789819434,0.0693359002,0.0696224868,-0.111141458,-0.0614308566,-0.209133118,-0.0459022485,0.0146657946,0.146566227,0.0595606491,0.142285988,-0.122440793,-0.0913231224,0.175441444,-0.21883972,-0.235616311,0.0193831753,0.0509872288,-0.0114499554,-0.0340167657,-0.075508669,-0.187297553,-0.200799435,-0.00900926348,0.0094590541,0.00061765447,-0.0736786053,0.0647552907,-0.0471333265,-0.0347100161],[-0.168986246,-0.307068855,-0.443448454,0.343677849,0.0969908386,-0.311645359,0.00173786655,0.229744926,0.282883912,-0.109691121,0.0920784771,-0.157665521,-0.105052494,-0.175657868,-0.156600311,-0.205880269,0.0853009224,0.451788247,-0.311599046,0.131967977,0.0114013907,-0.121687561,0.111441925,0.221411958,-0.382540256,0.112902865,-0.686184227,0.389915019,-0.0327458046,-0.00788821932,-0.0481633991,0.198553339],[-0.103178151,-0.0981980562,-0.125421509,0.274030447,-0.260565341,-0.388812512,0.284797817,-0.0378369726,-0.0953556597,-0.152850524,0.193065986,-0.0593112186,-0.166927606,-0.113672033,0.0800488293,0.0477438867,-0.346414506,-0.499221981,0.0923438743,-0.0731301829,-0.0509168878,0.825574577,-0.117188103,-0.149201646,-0.012434666,0.935644507,-0.495706856,0.0718402267,-0.297553778,0.101455025,-0.0206936002,0.54574573],[-0.0588935353,0.228251398,-0.00824065227,0.259950876,0.0338515565,0.371127427,-0.093733944,0.000670488749,-0.0799396634,-0.133168548,0.0416851081,-0.0506550334,0.136993214,0.123374134,0.09720283,0.186107472,0.0188157111,0.151007861,0.0313280299,-0.0393220596,0.0244902093,-0.194794163,-0.321235418,-0.131124437,-0.190235868,0.103895426,0.338472605,0.181982592,-0.116103791,0.00704618637,-0.0233861208,0.331220329],[0.131073877,-0.133243844,-0.0881592184,0.104514115,-0.177960023,-0.471565068,-0.0337296613,0.0496700741,-0.014433478,-0.0350536257,-0.0781393349,-0.124560386,-0.25902155,0.198628128,-0.101833433,-0.356810272,-0.0921570733,0.0899972916,0.116899304,0.136173829,0.359738797,0.0482930616,0.0322083645,0.0802596584,0.18283622,-0.0482043028,-0.210348994,-0.16124323,0.0419329293,-0.060943868,-0.0388348401,-0.0916810855],[-0.632658124,0.233687416,-0.109358609,0.370355785,-0.777771115,0.314746708,0.16083245,-0.228631571,0.00996797625,-0.509548008,0.110080339,-0.107564658,0.356407732,-0.259137154,0.19686836,0.437677383,-0.445012808,0.103298761,-0.290517211,-0.0654785112,-0.760574996,-0.274435371,-0.439402133,-0.291702896,-0.753023326,-0.0809139907,-0.132092789,-0.282619178,-0.348659307,-0.404718637,0.145462304,0.37793985],[-0.0350230932,-0.0566187128,-0.0290604234,-0.082430236,0.314453632,-0.19960852,-0.16550751,-0.410356551,-0.066217415,-0.055193428,0.0564038791,0.198027477,0.00392671814,0.108923502,-0.315404624,-0.372637004,-0.0741869658,-0.153878033,0.202633217,-0.0150392465,0.196529493,0.491729498,0.0584267788,0.210448787,0.291405022,0.0131395748,0.142427623,-0.109541081,0.0491758697,0.174907744,-0.0290966462,-0.074501045],[0.384475231,0.357126117,0.289666951,0.0613745041,-0.0674099922,0.0323262438,-0.0951352268,-0.00480755745,-0.0222166143,0.262034118,-0.0624934025,-0.0919368491,-0.421592474,0.456008255,-0.585883498,-0.159445733,0.33549276,0.175056532,0.0347291715,0.0118417172,0.221652314,-0.174394995,-0.0022992508,-0.00744218053,0.167709708,-0.380128622,-0.299055457,-0.369744122,0.442401528,0.048298195,-0.0345566422,0.150123119],[0.132061318,0.468094796,-0.330270678,-0.104129426,-0.125118881,0.204936236,-0.0421483368,-0.0720548481,-0.250846207,0.0289335363,0.102474794,0.179949969,-0.0751485974,0.47015509,0.00292370352,-0.000416912895,0.172587022,0.390727758,-0.129497021,0.166293964,-0.00136301666,-0.105462372,0.071365267,0.0226787124,-0.0884454548,0.053630013,0.0892476514,-0.141249418,-0.0651548281,-0.125365749,0.0975876153,0.0704585761],[0.295179695,0.0552402139,0.189314529,0.12282674,0.16832301,-0.0253829136,0.976336122,0.0511726514,-0.714247346,0.108349815,1.07324624,0.380790204,-0.12757051,-0.0361497328,0.0201734602,0.129169643,0.189439282,-0.0109443944,1.01289678,0.249695271,0.173720777,0.0179675408,0.581264377,0.180715457,-0.00849749707,-0.154404879,-0.175931334,-0.129465953,0.104743302,0.330393463,-0.0380340926,0.174972177],[0.0710836351,0.0827430189,0.0693997219,0.0486811213,-0.0765633583,0.0157501046,-0.173085839,0.00369215012,0.2242257,-0.120292865,0.136104494,-0.117762618,-0.454701185,-0.0257053245,0.223999932,0.177745149,-0.00819538906,-0.0244743954,-0.255177826,0.114809662,0.104263514,0.151064813,0.0264304876,-0.130785361,0.100223757,0.0204426236,0.0696718544,-0.206658259,0.106933869,-0.287955672,0.749712348,-0.0667579323],[-0.084279187,-0.00221474632,0.0821185783,0.190578207,0.00618076511,0.151175633,-0.0286999941,-0.0819594562,0.206669614,-0.0117434636,-0.104694821,-0.140817389,0.166835725,-0.0127247851,0.0165799875,0.0172127094,0.135614216,0.0584143512,-0.00393394567,-0.0612249784,-0.0867283046,-0.153519049,0.0717376694,-0.152725056,-0.240833014,-0.0970324427,-0.000493901898,-0.0461295731,-0.140486136,-0.163896635,0.0539129116,-0.0179414377],[-0.010413033,-0.0773380175,-0.13458766,0.0523418449,0.0141058359,-0.0653870478,0.0621935986,-0.0320303328,-0.126179025,0.00864021294,-0.0494753756,-0.009554944,0.0041082711,0.0426497199,-0.145134255,-0.0249004997,-0.0174025875,-0.0472390838,-0.0274251774,-0.0383144766,-0.0619451366,-0.000243349845,0.286003858,0.0281897187,-0.0614435971,0.0817832723,-0.0751882643,-0.0756641403,0.0524163134,0.0118546784,-0.108717434,0.0916167572],[0.119258516,0.241622463,-0.0720676407,0.0066032717,-0.104597189,-0.0324279629,-0.136651546,-0.0348204263,0.0161854103,-0.192814723,0.0244488623,0.217821509,-0.218508661,0.362894416,-0.137932301,0.281946063,-0.0233559087,0.376357526,0.042005267,0.0496169403,0.0870067328,0.0155921895,-0.320328921,0.0944755524,0.0781492367,0.0872903913,0.0599106029,-0.0519131459,-0.256648093,-0.203484088,0.219675481,-0.0157062132],[-0.0154612958,-0.112598576,0.0748200938,-0.0767179728,0.117594726,0.207445875,-0.10218668,0.136406973,-0.0220144372,0.163733184,0.00663836813,0.297319025,-0.141343564,-0.134162173,-0.133595675,-0.160876364,-0.0203837547,0.124135159,0.0115258247,0.116651818,-0.249030292,-0.27674529,0.113076374,0.239260375,-0.242088601,-0.0939805955,-0.0169715881,-0.0728347227,0.21660246,0.27963382,0.28303647,0.176578805],[0.117246121,-0.0388811827,0.153295889,0.0987333357,-0.00900864042,-0.154065862,-0.0366250761,-0.170029148,0.0502383672,0.0234319102,0.149006903,0.0512077995,0.179811969,0.0999088511,0.0618255995,0.15447706,0.0815085396,-0.194020331,0.0682749003,-0.168627575,-0.13735114,-0.0633929819,-0.113788553,-0.0101913363,-0.0210630894,-0.230056033,-0.0383099653,-0.250882268,-0.111065716,-0.158445507,-0.00295947399,0.123681292],[-0.0231654029,0.0601771474,-0.0122905402,-0.10838417,0.0807903334,0.0162485745,-0.0852530152,0.0029864125,0.178482279,-0.0179560967,0.0826469734,-0.0612914525,-0.0663568303,-0.0582574345,0.0140880207,0.0321682245,-0.0680945665,0.158596873,0.0538123213,0.104312733,0.0599106289,-0.00942195673,0.179688334,0.0468233302,0.0816118419,0.00827993266,0.267183125,0.03955644,0.0762171671,0.0386296473,-0.118486263,-0.174501747],[0.0152322641,0.0159639344,0.00293584378,0.0328542814,0.0203149635,0.0973552167,-0.444994539,0.0222405698,-0.240935653,0.0549934432,0.145249978,-0.0480065309,0.0709754899,0.0421730913,0.236835882,-0.000277274987,0.119429961,0.122657336,0.0823430344,-0.0512546971,-0.125673562,0.20496057,0.0840816498,0.109847397,-0.273059994,-0.00497465022,0.000516137574,-0.105234638,-0.0615249462,0.00544839306,0.0503767729,0.205871776],[0.0653436631,-0.0590786003,0.0625808388,-0.0193363726,-0.0360314921,-0.101909451,0.127389073,-0.0251178369,0.120323382,0.199200958,-0.157355726,0.129030511,-0.189858735,0.0515291654,-0.18944259,-0.120998375,-0.0222902801,-0.132241964,-0.152254507,-0.107095487,-0.112456411,-0.174587131,0.188308194,-0.132229656,0.248962447,0.140924826,0.110414475,0.160908416,-0.0524997674,-0.167437419,-0.120646954,-0.230509788],[-0.483470112,0.0935477465,-0.0279296134,-0.0798302814,-0.0887148529,-0.172324196,0.15105471,0.0438195691,0.171474561,-0.124966294,0.0210016947,-0.240168795,-0.107645355,-0.424206197,-0.0873874724,0.124878392,-0.292563885,-0.220687255,-0.0306705981,-0.00340466155,0.160327062,-0.0183815882,-0.179801211,-0.0868265927,-0.200033307,0.669892848,-0.0148287816,0.0257401336,-0.248724952,0.00597109413,-0.287746459,-0.0436942317],[0.0530243404,0.105899215,-0.0215089601,0.116457909,-0.0767791048,0.129695654,-0.0651164725,0.218996987,-0.00805475283,0.0342495479,-0.0244770218,-0.0339515172,0.0299125109,-0.110031232,0.0230385475,-0.077028729,0.0350733139,0.019145323,-0.0126723535,-0.128820106,-0.0241520777,0.0402631089,-0.0203886367,-0.0726946667,0.199557513,-0.136887819,0.0637059212,0.145405486,0.0222359411,-0.107910953,-0.0151106101,-0.107387245],[0.0628227592,-0.0653934702,-0.125434175,0.1825708,0.0517574213,-0.0994122848,0.0801100731,0.176114678,0.0974013582,-0.0641685948,0.294352084,0.056030605,-0.455183715,0.119503833,0.0710674748,-0.0775178149,0.347177058,0.351831764,-0.00911188405,0.0389970168,0.136764437,-0.123510659,-0.184393883,0.0299075991,0.0923500285,-0.119309321,-0.0604769401,0.0142341265,0.127005562,-0.00484093465,0.329690337,0.0936252549],[-0.0940831751,-0.0730005652,-0.00199960615,0.230427176,0.186129585,-0.0245732814,0.2540057,-0.116920389,-0.0254727304,0.238444567,0.0572064705,0.131160364,0.13778466,0.161846921,-0.180938855,0.111847207,-0.13420558,0.0198210441,0.019807918,0.330946088,0.267345071,0.0329282135,0.135891795,0.0817754194,-0.0625533685,0.28126514,-0.245127663,0.315280348,0.0812137797,0.0893721581,0.0407041013,-0.039045725],[0.00370287383,0.0440673977,-0.125952125,-0.058074668,-0.458619475,0.109225877,-0.163902059,-0.0992819071,-0.354230255,-0.0529967062,-0.0852205902,0.072302483,-0.0384256616,0.254564673,0.11423707,0.195320234,0.30591768,0.219978005,0.016600823,0.0752486289,-0.276022881,0.0725500435,-0.128785133,0.0354945064,0.184555396,0.0227432661,0.106412046,0.0328543857,-0.127063945,0.0372345559,0.234469727,-0.00394359697],[-0.0438450687,-0.110580698,0.0745680258,0.234255761,-0.23521778,-0.0277626012,0.299999803,-0.0019016593,-0.0886809304,0.313392848,-0.0435192734,-0.019515574,-0.174773693,0.0614868477,-0.0914149284,-0.0156808794,0.130581394,-0.0662601814,0.0844641104,-0.0971378163,0.379789501,-0.138908267,0.15010263,0.121484108,0.117556781,0.158693358,0.0460401066,0.0423590653,0.241782412,-0.0857906565,0.302040398,-0.0023630911],[0.316845447,-0.328327119,0.0273053665,-0.299774379,0.161977038,0.0175946951,-0.008134095,0.403661847,-0.13898468,0.0509496555,-0.101927973,-0.211226806,-0.3177118,-0.162231505,0.169866771,-0.58889693,-0.130266294,-0.00810230337,0.119611405,-0.0811378136,0.0785069242,-0.198382631,0.186037004,0.0369905569,0.428542316,0.274153024,-0.330009162,0.227839977,0.257296562,0.204609081,-0.0739659071,-0.343919754],[0.2034024,0.0269705057,-0.134568587,0.106531218,-0.309304535,-0.15059343,-0.185077339,0.05499373,-0.0918587446,-0.0162194148,-0.0766723454,-0.0908663273,0.0601560771,-0.0182443541,-0.0551952049,-0.158851802,0.14217332,0.748674512,-0.0301306173,0.246161759,-0.201257959,-0.109504193,0.235452265,0.0557096936,0.156735063,-0.408483535,-0.29128325,0.428912252,-0.0713430196,-0.0692279264,0.150604516,0.139931113],[0.16377233,-0.0812396482,0.0412223488,0.183532938,0.185890824,0.139159992,-0.253826827,0.0788151845,0.124698982,-0.156566367,0.0166940708,-0.0387228057,-0.0458584949,-0.126240402,-0.263227969,0.052934736,0.437463641,0.490515918,-0.0866852254,-0.000344157073,0.0501582064,-0.0209029634,0.0189108066,0.139606759,-0.0858842954,-0.695842087,0.098904103,0.0135445837,-0.0740839541,0.0714880601,0.0334867872,-0.0257599782],[0.136769205,0.460101545,-0.126716375,0.184324041,0.248824641,0.091658622,-0.0895195082,0.00167875981,0.465330511,0.138867795,0.428124338,-0.343804091,-0.388812155,-0.0747224018,-0.557884455,0.158887357,0.0741298273,0.178345963,-0.130482823,-0.287721336,-0.0166561566,0.284827888,-0.0756482333,0.0784863904,-0.0365759581,0.0107861664,-0.0965574831,-0.268012971,0.104592681,-0.136505023,0.0576290525,0.0358524062],[0.282151878,-0.133038685,0.0288028624,-0.0410446189,0.247439876,-0.00507808477,0.137177005,0.0342982672,0.0916438103,-0.0112015558,0.0384978056,0.00285648857,-0.0723088235,-0.0914973915,0.320104122,-0.0759557635,-0.148665667,-0.0973119289,0.353767395,0.0612108149,0.276667714,-0.0339652412,0.109146401,0.114120349,0.273083121,-0.0369150117,0.151285529,-0.123184539,0.138002932,0.0789708123,-0.106031373,0.0515689924],[0.419482827,-0.0243429821,0.0131143993,-0.341260046,0.115021072,-0.68453294,0.109484591,-0.656585515,0.123951301,0.136093736,-0.171280324,0.220448777,-0.17120181,0.0253988486,-0.674376428,0.118124664,-0.263021052,0.0144943129,-0.0157559812,0.0667693391,0.347601235,-0.0930850655,0.224959254,-0.163440228,0.0733812451,0.00646403106,0.059125226,0.179542333,0.00844939798,-0.120272785,-0.1920591,-0.0953732505],[0.133725628,0.0384490266,-0.29692176,0.148107305,-0.141773239,0.181176096,-0.0729427785,-0.0634437352,-0.272375166,0.106478982,-0.152524352,0.204767391,0.356608778,0.19825767,0.0451991595,0.0619654506,-0.138386026,-0.00186117832,-0.0522992313,-0.17903623,-0.209230557,0.0994829535,0.0947908908,-0.149404705,-0.158251196,-0.0781636387,0.164351568,-0.154894814,-0.242596596,-0.0712006763,0.054470703,0.0891928449],[-0.0874422714,0.17318286,0.0293117277,-0.0298121572,-0.164042994,0.00659220479,0.0486802608,0.0526937544,-0.0759351701,0.141422316,-0.116208464,0.041472517,0.243360788,0.0999951214,-0.0529787987,0.08296635,0.041485548,0.00580613641,-0.156807259,-0.0479838923,-0.0712201297,-0.0783457085,-0.349690825,0.0189987049,-0.231066883,-0.0587899014,0.19256565,-0.10213349,-0.139688179,-0.0574249737,-0.042646192,-0.0556764156],[-0.0464485399,-0.0886794329,0.0657568276,0.147857159,0.00444441335,0.0326290205,0.187549293,-0.113815375,-0.064168416,0.119458631,0.0820795596,0.0482744798,0.0650106966,0.21202074,-0.0210082848,0.0341621526,-0.0205238629,0.101372756,-0.145561397,-0.109213494,0.268972099,0.147724912,-0.0350338519,-0.0405557714,0.0787051991,-0.210597664,-0.0411194675,0.0193651486,0.215535432,-0.0435993522,0.00329866447,0.114223473],[-0.0344597176,-0.0562020577,-0.026564898,0.192676961,-0.10615769,0.0208602827,0.034208674,0.152321026,0.0711244494,0.0898168311,0.0462745279,-0.0384517349,0.0713953227,-0.182012588,-0.060513515,-0.0368841924,0.0367207043,0.0485447831,0.130759791,-0.138522759,-0.0889766365,-0.0270771142,-0.072683841,-0.12528947,-0.00969437044,-0.171834409,0.0924459398,-0.131148934,-0.167207152,-0.0270048846,0.145372376,-0.125564113],[-0.0051784832,-0.207085833,0.0233907532,0.00833643507,0.16699487,0.26676023,-0.238250718,-0.335488468,0.0928916186,-0.0575056635,0.0313950814,0.163335904,0.308179885,0.0535988808,0.154608205,0.0643690601,-0.188386112,-0.255330205,-0.042346783,0.0119420467,0.215722054,-0.0160001013,-0.172438428,0.113068238,-0.0976469442,0.148957476,-0.110416919,-0.0305451211,0.0695175305,-0.241718665,-0.53750056,0.0125866048],[-0.188433573,0.104893193,-0.0473513305,0.157364249,-0.253278404,0.0942523703,-0.0476254225,-0.0322367847,0.229794979,0.0520724319,-0.155938819,-0.12489441,0.215282589,0.22285971,0.0109804813,-0.00972531177,0.412151664,0.343119949,0.00598120363,-0.286562681,-0.212845296,0.133530661,-0.016896043,-0.248333082,-0.0264402106,-0.128247708,0.257748753,-0.102456167,-0.140611142,0.0389005505,-0.105030827,0.0241479352],[-0.0205573514,0.157665908,-0.189108461,-0.0367125683,-0.167294025,0.00950448867,0.150508687,-0.026483262,0.297567785,-0.0791420713,-0.00859308429,0.286396027,0.0263620894,-0.00611077575,-0.0717962682,0.00224611047,0.022573825,0.241936609,-0.210491002,-0.113981262,0.206969559,0.198701769,-0.0550855771,0.092152968,-0.0392076671,-0.0561374761,0.0566746369,-0.0909258425,0.0164798349,0.0646234751,0.295319527,-0.00328268833],[0.107597902,0.00764669944,-0.378202856,-0.159925669,0.0676091313,-0.00990145374,0.0262367446,-0.0717452839,0.432364225,-0.0195624772,0.328748554,0.464281291,-0.00154179696,0.126052767,0.117516585,0.134139314,-0.0391181782,-0.0494844206,0.00955792423,-0.140330032,0.00921397004,-0.259826362,-0.127394646,-0.0899453461,0.101607494,-0.029217463,0.204960793,-0.0780430734,-0.0223784186,-0.253053486,0.0702523366,-0.00214477],[0.0342178382,-0.154872239,-0.105192468,-0.00748537295,0.143421873,-0.374988616,-0.184243858,0.0515293218,0.00490078889,-0.0435270146,0.0695823058,0.0745960698,0.0372342467,0.192209855,-0.117375746,-0.0708411634,-0.224732921,-0.110851787,0.119298801,-0.147630841,0.103377171,0.188733503,0.0500531346,0.0288890861,0.0281193033,-0.0602554306,-0.151786104,-0.00208609505,0.0639210939,-0.322379142,0.0411514528,0.0745904297],[-0.279845178,0.337106705,-0.449039757,-0.0132715171,-0.0885598511,0.279854625,0.486511618,0.186560407,0.454376638,-0.290305525,0.288139194,0.236972168,0.112375468,-0.146619529,-0.0781241432,0.15517424,-0.228169233,-0.183257639,-0.362441659,-0.0296228286,-0.298059642,0.180286169,-0.270765424,-0.205614462,-0.226709247,0.0133873699,0.280091763,-0.352283984,-0.0628846437,-0.398843527,0.637649,0.225224942],[-0.11832159,0.056361407,-0.417277187,-0.257116437,-0.178786352,-0.419432312,-0.0313575119,0.119921267,0.303854793,-0.282062918,-0.050777059,-0.34151125,-0.181163833,0.0254745968,-0.417820811,0.0999640822,-0.387434006,0.0388714857,-0.144027546,-0.160487294,-0.0202087276,-0.171573594,0.161881626,-0.342836261,0.0731005669,0.164982036,0.240673155,0.250665396,-0.065115273,0.108436428,-0.0974158272,0.254711539],[0.158869103,-0.0919499099,-0.0921117291,-0.035840936,-0.017393183,0.253497988,-0.0391920544,0.117569096,0.175163895,0.00231098384,0.0624785088,0.968812168,-0.07998804,-0.240214899,0.240162671,-0.244242311,0.144236043,-0.030915739,-0.0942521244,-0.158212841,0.0682255849,-0.0988339484,0.115239799,-0.23060137,0.0400312953,0.233634844,-0.0593734533,-0.0478947163,-0.10927467,-0.0575822182,0.0994092226,-0.0237327442],[0.00320174941,-0.348899245,-0.046740327,-0.610920191,0.240164563,-0.495739013,0.169092745,-0.014695568,0.314202875,-0.0520468205,0.103826806,-0.233953893,-0.231639832,-0.0647635758,-0.30726105,-0.0604530275,0.227356136,-0.188741997,0.0647190884,-0.086966984,0.0236809235,-0.41987142,0.149214387,0.0579199828,0.160054654,0.245327026,-0.116934367,-0.178749293,0.0635304675,-0.0797766522,-0.506489336,-0.379913777],[-0.0855150521,0.0502413809,-0.0650023893,0.0154398773,0.00224739756,-0.27807036,-0.0746735483,0.0332994014,-0.0981139913,-0.0854287371,-0.13708955,0.00790215936,-0.155984119,-0.210545689,0.0494226851,-0.253301412,0.128057733,0.0127185732,-0.098112233,0.0769112557,0.13027674,-0.0872630179,0.312282711,-0.135991126,0.182827324,0.168150455,0.0595898777,0.0768980458,-0.160463139,0.170559198,0.0118937986,0.0746340677],[0.0461394526,-0.0765810236,-0.136306956,-0.0786384866,0.00440742308,-0.0245304815,-0.153008997,-0.0180226304,0.123925805,0.0539171882,0.0454863645,0.174258307,-0.172458187,-0.0443363525,0.228774399,0.115902863,-0.006054556,-0.0129025104,-0.169787601,-0.00655648578,0.166370034,0.0196039714,-0.0440337621,0.00412746612,0.0714465454,-0.0605460033,0.00486763334,0.246414095,0.0216528345,-0.142663211,0.030767845,0.0166376233],[-0.172391623,-0.111550584,-0.102837913,0.0659799054,-0.31668359,0.0661140978,0.119416572,0.0928946808,-0.0318787023,-0.0791374892,0.157794178,-0.128185391,1.38911273e-05,0.0910284892,0.372297555,-0.0360743776,-0.070166491,0.0817460194,0.0395156518,0.111020491,-0.0298636146,-0.238663107,-0.108570732,-0.0422097147,0.00298132561,-0.122851923,0.0694982037,-0.0453488193,0.00738424249,-0.213775635,0.01610744,0.0965135768],[-0.00261185993,-0.301721662,-0.0316904597,-0.179396614,-0.00393602345,-0.203379095,-0.284804434,0.124079213,-0.168346941,-0.0065923715,-0.218673661,0.0540742725,-0.103501149,0.130031213,0.180899173,0.0237602983,-0.0160171241,-0.04820491,0.0393057168,-0.0838420242,0.219271675,-0.201775894,-0.180169418,0.0618608557,0.203985944,0.0861595944,0.0617686622,0.210361227,-0.0606124587,0.0585281067,-0.344924927,-0.0373312198],[0.0517467707,0.0867000371,0.158946157,-0.0436422862,-0.057785552,0.0385025702,0.0734502822,0.0544784702,-0.0333679579,-0.0422747694,0.177587405,0.0527703054,-0.0527024865,-0.0996307209,0.00120211451,0.120644026,0.0417502634,-0.00208115065,0.0817629918,-0.0395551659,-0.10874854,0.0775130242,0.118432567,0.0594572425,-0.0413561687,0.0182821881,0.0143011212,-0.016219439,-0.0156268142,-0.106708243,0.0961618796,-0.0543564186],[-0.0422475375,0.10723947,0.261043787,0.0418782271,-0.0551422313,0.0301739257,0.0244493447,0.0791714564,-0.201646745,-0.203638688,0.058550261,0.0390431993,-0.102496639,-0.061110381,0.0911812708,-0.0502591021,0.0497689582,0.0863305256,0.0453522541,0.0280716941,0.194523737,0.244856864,0.000264440896,0.0262846928,0.128670886,0.0501134396,0.033106789,0.0876990482,-0.225321546,0.153139591,-0.137182131,0.0718863904],[0.371648371,-0.127322495,-0.116591953,-0.0546636954,-0.0318710245,-0.0157819036,-0.136245251,0.041948583,0.0877926946,0.0889824033,-0.173015714,-0.133673295,-0.312481046,0.165999219,0.0376647711,-0.0520016514,0.0690843761,-0.0246437099,-0.171987385,-0.167178854,-0.0166203324,-0.134673133,-0.0331251658,-0.0287327673,0.0652488172,-0.00337971514,-0.319895744,-0.12727049,0.22995092,0.0167434234,-0.0189117305,0.128919482],[-0.28661868,0.0383078083,0.389516652,0.335935354,-0.0143527426,0.185173318,-0.118591659,0.534595132,-0.206398636,-0.022071844,0.0396756344,-0.256016642,0.400563806,0.103561506,0.459880799,0.0473497324,0.220163539,-0.0786072761,0.0688110739,0.114420056,-0.232865557,-0.239486486,-0.0710591301,-0.0700415373,-0.286727548,-0.383410513,-0.0250769537,-0.245367259,-0.262073755,-0.101445429,0.340229899,-0.0211537909],[0.0228126813,-0.00229194039,0.0456606261,0.132891372,-0.0346663408,0.0779003277,0.172056794,-0.0663108528,0.135645449,-0.190390483,0.0412459299,0.190471679,-0.0199738983,0.0759459659,0.0291220807,-0.0377332456,0.0649863929,-0.0117138252,-0.0755336136,0.00222620717,-0.00860718731,0.269676,0.0753293037,0.144851387,0.173830643,0.052459646,-0.0871585608,-0.0982336029,0.188118234,0.00441516656,-0.0514336489,0.00667400705],[0.0247756019,-0.0272136424,0.134585753,-0.0627640933,0.358329296,-0.502274632,0.192396969,-0.192303389,0.282209009,0.188378066,-0.0301939882,0.106515229,-0.18708539,-0.471932888,1.02309537,0.068730101,0.110949673,0.0209392812,-0.0104538156,-0.0740529224,0.04341444,-0.181890458,-0.138347745,0.105212919,0.160437927,0.00947275199,0.144402221,0.171031982,0.0648143366,0.10730736,-0.813769102,0.0332723446],[0.0707694665,-0.134242579,-0.150270984,0.214133069,0.214966312,0.102565005,0.2004859,0.303795576,-0.535815477,0.194626614,0.0603481345,0.0818295777,-0.0124076959,-0.151896894,0.657990396,0.276472986,0.0639000088,0.00914620608,-0.111994393,0.264819652,0.298529744,0.152092159,0.133492425,-0.121614888,0.145372808,0.113963403,0.103302211,0.199229106,-0.0194149967,-0.466551572,0.139610827,0.262357324],[-0.0458092801,-0.0618034005,0.118106224,0.293858469,0.0771105886,0.0684071705,-0.0977312997,0.103038818,-0.0789289847,0.014739071,-0.0531474613,-0.124858722,0.138452858,-0.00266866945,-0.0641109124,-0.0924006402,0.141939715,-0.00842756592,-0.002867501,-0.0226621348,0.0383881517,-0.0246228483,-0.0342860967,-0.00957357325,-0.0564206354,0.0330127999,-0.052938249,0.136259243,-0.0181294065,0.0690606236,-0.0609823875,-0.0627949983],[-0.079178974,-0.12198741,-0.0236857757,-0.30472374,-0.0258842725,-0.0587412715,-0.0477842502,-0.0701914877,-0.060839612,-0.0773220509,0.139653698,0.0503277816,-0.188629061,-0.0456304438,0.033638414,0.0552725606,-0.117600277,0.0809473917,0.111230299,-0.0177693162,0.106386997,-0.0855939984,0.0523781255,0.3185637,-0.0368359946,0.135419279,0.00756863412,0.263479561,0.124131531,0.0934291333,-0.17516917,-0.188878432],[-0.336982369,-0.000263215712,0.12208619,-0.191743791,0.0433601551,0.247107908,-0.213257864,-0.178591847,-0.282071292,-0.173016876,-0.246706754,0.035037078,0.322826475,-0.219556317,0.0882508308,0.00898050889,-0.339340359,-0.067753762,-0.00768256141,-0.146692038,-0.0514239408,0.00210208492,0.256858021,0.196423396,-0.213470295,0.359622985,0.165459156,0.240817592,0.0649800599,0.140339747,-0.0359076187,-0.100449279],[-0.171818495,0.0498674661,0.058838807,-0.302650779,-0.125904068,-0.225033298,-0.0568980612,0.0326507874,0.0125213983,0.0955587849,-0.299147874,0.189305335,-0.0555244088,0.0391924493,-0.311355561,0.0660056844,-0.258836716,0.102415368,-0.0203715619,-0.0521489866,0.308585078,0.279902011,0.179152146,0.0781544447,-0.183625653,0.180647001,0.104441881,0.0985822678,-0.266601175,0.102444351,-0.190970495,-0.231933087],[-0.423871547,0.475025088,0.140720353,0.181559876,-0.2016415,0.393193126,-0.00887059886,-0.118138961,0.317402661,-0.189581782,0.246121004,0.200005442,0.357593894,-0.375806957,0.118489951,0.489965945,-0.293020248,-0.162732869,0.102138318,-0.0478934981,0.109347284,0.121161118,0.0374027938,-0.0687690973,-0.546709597,0.0280852932,0.326136798,0.222361416,-0.339393556,0.1249654,0.00942764524,0.21917516],[0.0150416279,-0.0735397935,-0.0306259058,-0.0858053118,-0.114177115,-0.0555085838,-0.239129275,0.0193583183,0.0734724179,-0.0463294908,0.0174270142,-0.0221357383,0.0452434048,-0.155584395,-0.135117188,0.0658793524,-0.419812709,0.0256845839,0.0636343956,0.153272346,-0.0208843704,0.0276777279,0.2331976,-0.106287576,-0.331059575,0.0304634608,-0.102476604,0.064310208,-0.0340221077,0.18470104,0.0484061353,0.205546871],[-0.103703491,0.0762507245,0.047439754,0.279261082,0.00274090888,0.0251417831,0.0508154929,0.148847595,-0.0823466033,-0.123334952,0.301614553,-0.0342842229,-0.304041266,-0.00977258477,0.0757524446,0.00790198892,-0.00293358718,0.11414057,0.128094763,0.137674704,0.0914052278,0.150782168,-0.14564918,-0.111955851,-0.0363973901,-0.0655854419,0.136103481,0.196146354,0.0699135289,0.129718482,0.0688979626,0.216320515],[-0.0414169952,-0.051769834,0.0860062838,-0.264241576,0.0646735057,-0.0181738436,0.221108586,0.0470743775,-0.0910747796,0.0951374769,-0.0609975457,-0.0627679825,0.09603405,-0.0751905143,-0.038063772,-0.0761213303,0.122540541,-0.081246905,0.130599916,-0.0760388896,-0.0167954862,-0.154192567,0.135724917,0.116314054,-0.0998572037,-0.0305306204,0.205921292,0.121456645,0.0734051391,0.164865851,0.21243538,-0.0347891413],[-0.161932051,0.353841543,0.0683725327,0.0911851451,-0.0416608974,-0.0651096553,0.358466774,0.0203915052,-0.263694108,-0.425301343,0.275191933,-0.383433491,-0.392908335,-0.239905983,-0.411336273,-0.0535857081,0.371274084,-0.156988025,-0.260574788,0.156764537,0.00570944324,0.173311502,-0.180649728,0.188343182,-0.0498271994,0.259726316,-0.158627272,0.120150529,-0.117066078,0.0334770717,0.0475751981,0.109223284],[0.114657566,-0.139594585,0.266991407,0.322989315,-0.103632398,0.00869725086,-0.0889699683,0.234873757,-0.102361456,0.235333666,0.0674987808,-0.266539484,-0.143798977,-0.173949376,-0.121779583,0.0801471695,0.119447716,0.145207122,0.0254836865,0.0856603682,-0.0240692943,0.0672833622,-0.0397232138,0.212693647,0.00763376849,-0.123883083,-0.173508257,-0.0564005077,0.268238306,-0.144822568,0.18357788,0.283974737],[0.231564716,-0.0228630435,-0.146820575,-0.123104222,-0.186482385,0.333986014,-0.0472032204,0.450868845,-0.38612482,0.0569352582,-0.0985330269,0.364879996,0.0292292535,0.177765325,0.171947509,0.0523321368,-0.0702780858,0.270291865,0.00713637052,-0.239521161,0.0387439094,-0.165853143,-0.0493628643,-0.0156768151,0.00379628269,0.16030921,0.10677848,-0.095322229,0.0405196249,0.150996491,0.25315246,0.00529464846],[0.0161184222,-0.110051878,0.167623132,0.036935214,-0.0958315134,0.0581198819,-0.184674352,0.166089028,0.0260416474,-0.153634235,-0.0146317361,0.00645306287,0.0160089545,-0.160644174,0.161068693,-0.122820549,-0.00981391501,-0.0896254927,0.0489030182,0.0758828521,0.0865480229,-0.0433806889,-0.0824183971,0.0768299997,0.142101333,0.108384453,0.00897481106,0.0879709423,-0.0845695734,-0.0243857168,0.121386118,0.0736622885],[0.0108034499,0.0833356902,-0.223033711,0.138384953,-0.158037171,-0.0744645819,-0.0465125963,-0.0994019732,-0.0857648998,-0.312438309,0.102757215,-0.262987196,-0.00421505328,0.0723095238,0.0705286786,0.170155406,-0.0177569035,0.366324723,0.18860133,-0.049819164,-0.0065871845,-0.0630294383,-0.230098233,0.200401798,0.180616081,0.207053423,-0.102966174,-0.0586029552,0.00384033658,-0.131789997,0.0367685333,-0.0313329324],[-0.0297550727,-0.0623316169,0.15741165,-0.23724772,0.240483537,-0.154619604,0.0690677091,0.0339724347,0.0248799101,0.000986470259,0.0600310788,-0.0144601502,-0.0811775774,-0.198001206,-0.0376874208,0.119808272,0.0135711981,0.0288858525,0.0137766274,0.112427816,0.249244466,-0.0727335811,-0.124992505,0.115191258,-0.153504789,0.12101046,-0.0639939234,0.0859514549,0.081551455,-0.168605879,0.0309753921,0.0558603778]],
bias:[-0.869021058,-0.353587657,-0.406003475,-1.05093753,-0.915223897,-0.375375658,-0.817548513,-0.779490173,-0.302731037,-0.457361698,-0.617063701,-0.329499185,0.0626192465,-0.915904522,-0.482552409,-0.254909247,-0.786359072,-0.691308379,-1.43931413,-0.47197929,-1.22842264,-0.888872743,-0.548044324,-1.28657186,-1.09810305,-0.185147643,-0.32896629,-0.67384398,-0.555308342,-0.628834128,-0.561537206,-0.742938876],
middle:[[0.416534215,-0.548485637,-0.113703556,-0.257861972,0.317205787,-0.0774372369,-0.424895197,0.151386291,0.0833839253,0.0982130095,0.379224688,-0.131469965,0.107263274,0.267543107,-0.146043256,0.189611122],[0.0918470249,0.240802735,0.104966506,0.0264379065,-0.656665206,-0.189909473,0.378862172,0.0746686533,0.107360207,0.425512195,-0.215644404,0.126692727,-0.210255384,-0.0978484899,-0.274814904,-0.221235141],[-0.0769682899,-0.134581327,-0.234005019,-0.00550438371,-0.116424464,0.0651773512,-0.0390318558,0.107669964,-0.0142734386,-0.3405523,0.127753794,-0.18912597,0.162368,0.0911541134,0.223724797,-0.365470111],[-0.30797267,0.259588689,-0.363323152,0.022865383,-0.0232318621,-0.462900281,-0.194350794,0.164812267,0.261487573,0.0994394347,-0.226841658,0.0455283262,0.265868247,0.0864665583,0.0164597258,-0.795514822],[-0.32813713,-0.575221896,0.197490498,0.132137209,-0.073737368,0.136913866,-0.109103888,-0.089998357,0.273308724,0.341832399,-0.0672384501,0.182365909,0.141869187,-0.0398280211,0.0501176529,0.059813872],[-0.191701859,0.0168981105,-0.554130912,-0.0117837377,-0.174444541,-0.13937436,-0.201180562,-0.0783661157,-0.306324393,0.00904603302,0.341010243,0.221839324,-0.171630055,-0.344386697,0.358448625,-0.261844248],[0.0540755689,-0.0685099512,-0.191614836,0.025750028,0.0155591844,0.0793990567,0.0712645054,-0.0477574356,-0.346249402,-0.140977263,-0.0844002813,-0.0930663496,0.19371134,0.0144398632,0.237296104,-0.731466353],[-0.277025819,0.0840548277,-0.177963421,-0.0614316352,-0.0803423598,-0.0964183733,-0.164446652,-0.080311425,-0.0207164939,0.0655024424,-0.140714467,0.23399289,0.282417327,-0.10888233,0.0823278949,-0.128712416],[0.216380373,0.0280908458,-0.024627801,-0.0497482009,-0.175285116,0.035857521,-0.192670926,0.128991961,-0.0671404824,-0.175774127,-0.0276599471,0.405171812,0.0806216523,-0.155933008,-0.0437619127,-0.0911322087],[-0.0471697934,0.109307721,-0.0247327201,-0.107290015,-0.00753298029,-0.0710660592,-0.606317461,0.149088696,0.00936789345,0.0501704738,-0.313261241,-0.168283984,-0.298572928,0.294155121,0.0981015936,-0.476684242],[0.236357421,-0.065538764,0.161592975,-0.163619593,0.0956819206,-0.0690753311,0.0234481655,-0.102045983,0.0203774255,-0.00293467729,-0.188895941,-0.263989329,0.33945632,0.258176953,-0.239942133,0.363621771],[0.0372319557,-0.221030399,-0.188254699,-0.148261234,0.0409540758,-0.462651432,0.197023258,-0.120798461,-0.267084599,0.20746021,-0.186283454,0.273070633,-0.724012136,-0.0669586882,-0.0307516642,0.00629352871],[-0.0345453173,-0.432880372,-0.651215851,-0.0142400991,0.335203737,-0.378799051,-0.140199572,-0.00775081618,-0.178366214,-0.41426006,-0.333502412,-0.202575952,-0.465489715,-0.327658802,-0.306723446,-0.242959827],[0.118259624,-0.0589236431,0.19779551,-0.648747623,0.0943640172,0.0623416007,-0.180905759,0.15312168,0.289176106,0.145303652,-0.281727672,0.0546009056,0.387531817,0.156407431,-0.605418265,-0.0679057539],[-0.31956169,-0.337815255,-0.674153507,-0.0424574725,0.168395415,-0.46768561,0.105235443,-0.109188594,-0.434048206,-0.327203661,-0.74357295,-0.414601177,-0.356495321,-0.384580284,-0.298330873,-0.14421241],[-0.600540996,0.0250015762,-0.550400555,0.181267038,-0.254858702,-0.662931442,-0.0212968122,0.0268529523,-0.307568341,-0.0974846631,-0.345240593,-0.0624742731,-0.159806713,-0.135841355,0.100203574,-0.217805848],[0.0971474349,-0.0375426859,-0.141718596,-0.144293353,-0.0626228526,-0.467439055,0.074244,0.043759495,0.489178151,-0.236154169,-0.204491928,-0.0910152718,0.322181195,0.0270745717,-0.385814399,-0.112813964],[0.342278123,0.132336855,-0.210344568,0.01035205,-0.230627567,0.193925515,0.409335375,-0.202351809,0.275277764,0.205705076,-0.0253000315,-0.556879818,-0.343129754,0.136523083,0.157399908,0.243880272],[-0.178543314,-1.21746218,0.0903677121,0.0278052781,0.178489268,0.0700291023,-0.209433943,0.367219597,-0.110647365,-0.0910631716,-0.0738702491,0.382701993,0.0109705348,-0.0902128965,-0.415935516,0.50704056],[-0.298079163,0.101918153,-0.0681124926,-0.129327014,-0.309785396,-0.36085391,-0.300898671,0.468361676,-0.0642902255,-0.00194424193,0.0217373427,-0.161944956,-0.0981235653,-0.0836059824,0.144529015,-0.114363469],[-0.191962034,-0.522078753,-0.000494496548,-0.269427419,0.574593663,-0.368576795,-0.342605174,0.0353345834,0.376679748,0.200347558,-0.396118164,0.0384375751,0.0664950609,0.101242743,-0.168895066,0.236255124],[-0.0203053262,0.249905407,0.501742125,0.0460861363,-0.0462776572,0.320018947,-0.147306517,0.0733768493,-0.645887196,-0.200758547,0.285654306,0.141334713,0.259849429,-0.616370738,0.0525898449,0.236550465],[0.0685800686,-0.51641345,0.0138910841,0.160577834,0.119086929,0.098676458,-0.165192336,0.0355472565,-0.11552041,0.013093696,0.191357389,-0.0394036099,0.00521850539,-0.307855994,0.0427499302,-0.26714462],[-0.0264838506,0.31265077,0.219972059,0.569785953,0.17703037,0.158875406,-0.0786001161,-0.0808963925,0.498039275,0.18398267,0.434143752,-0.353182375,-0.251818329,0.418427855,0.118358351,0.104973398],[0.142476201,-0.754587889,0.401449144,-0.116226584,0.42520234,0.164681852,-0.528715432,-0.139029697,0.140319929,-0.289393663,-0.0938058868,-0.0876793414,0.0302454755,0.113067612,-0.00903355889,0.0829145312],[-0.126578957,-0.890536427,-0.558761239,0.0926045626,0.0937675461,-0.344012648,-0.728789449,0.0869234055,-0.274831623,-0.770370901,-0.0600082874,0.106730156,0.0148365404,-0.447621256,0.0990043804,-0.412268102],[-0.319283843,-0.310920626,0.0907291099,0.0512286127,0.0822292268,0.180443063,-0.0106975678,-0.42508781,-0.704405189,-0.549527347,-0.0911044925,-0.489305913,-0.40457046,-0.471698672,0.0934681743,-0.640172362],[0.167057708,0.0701709315,0.342860073,0.076690793,0.250413179,0.185205266,0.0287299454,-0.0252784397,-0.404185861,0.113407843,-0.231187284,-0.485551447,-0.373760402,-0.169320703,-0.267442882,0.194480702],[0.138514161,0.070238255,0.215485275,0.111728989,-0.110803209,0.187521368,0.0678181797,-0.0408955105,0.217892274,-0.27308315,0.247992992,-0.067572929,-0.27877295,0.283572108,-0.607151091,0.0788055882],[0.231204584,0.286694527,0.0610175282,0.0138956094,-0.0409501866,0.26747489,0.220459521,-0.0276479628,-0.303638816,-0.172681928,0.218588099,-0.441676587,0.0330943055,-0.594866395,-0.1117156,0.240559965],[-0.20457226,0.0592523217,-0.0944798514,-0.0743633956,0.0901143178,-0.157339111,0.0853312016,-0.334650815,0.0147861848,-0.0928126723,-0.21843712,-0.480078042,0.125053585,0.16439794,-0.200451627,0.0456861295],[-0.0395627357,0.368132442,-0.0195627082,5.32311678e-05,0.030790586,0.0965482742,0.105521575,-0.343899697,-0.152566969,-0.303851575,-0.164339408,0.163229257,0.0454450026,-0.363850534,-0.308772355,0.294704646]],
offset:[-0.446252435,-0.431102842,-0.630566657,-0.0777591169,-0.368341058,-0.397653729,-0.34452787,-0.318242639,-0.733937144,-0.228022277,-0.331494391,-0.0916404501,-0.395222932,-0.662233055,0.321206957,-0.759509683],
out:[[-0.13373293,-0.133689135,-0.122677699,-0.11514844,-0.139664888,-0.0757509544],[0.10636045,0.0843845606,0.0813382715,0.189185634,0.112064764,0.0710720196],[-0.0615956299,-0.0407960974,-0.0391678177,-0.0802105069,-0.0592609309,-0.0270645879],[-0.00960304961,-0.0107833613,-0.00815429259,-0.0135706738,-0.0078237839,0.00617270079],[0.0407473892,0.0126257809,0.0313374922,-0.13610211,0.045588281,0.00557131739],[0.07332775,0.0440915599,0.0357075259,0.11189843,0.0695437863,0.0143300528],[0.0402730927,0.0364442766,0.036011789,0.0427705199,0.0465804152,-0.00376973441],[0.056142766,0.0675206035,0.0642015338,0.0659211352,0.0571582951,0.0343654305],[0.102581002,0.0969094262,0.0777415782,0.142764643,0.102733746,0.034649305],[-0.063098751,-0.0566425659,-0.0513951294,-0.128835917,-0.0613389574,-0.0469010621],[0.0735713989,0.0596702062,0.0576201268,0.0901869312,0.0692448467,0.0652880892],[0.0320639908,0.0265267268,0.0171147101,0.164704368,0.0334705524,0.00883526262],[-0.0632619187,-0.0464402288,-0.0408078656,-0.102699444,-0.0608074814,-0.0197033752],[-0.10802146,-0.0748576,-0.0626637638,0.0893802494,-0.104823209,-0.00431193784],[-0.016359536,-0.0177224949,-0.017229395,-0.0136279687,-0.0117811095,-0.0175916012],[0.0688027367,0.0226923097,0.0182001181,0.0931587964,0.0658970326,0.00193420204],[-0.0663637146,-0.0402568579,-0.0392046981,-0.07877855,-0.0682513639,-0.0185970403],[0.0270029865,0.00716096442,0.013350701,0.0612279363,0.0235109404,-0.00627175253],[-0.127872273,-0.121525973,-0.116988212,-0.126583681,-0.132435754,-0.0307090487],[-0.113451339,-0.101200059,-0.108473286,-0.0645845532,-0.112498008,-0.0247416161],[-0.0997744054,-0.073226817,-0.0676956102,-0.130261138,-0.098573409,-0.0217357855],[0.00630229386,0.00853763707,0.0114555927,-0.0142367063,0.00997241307,0.0103003494],[-0.034466356,-0.0467060246,-0.0408798791,-0.0548782796,-0.0316925719,-0.0387044884],[0.0438340455,-0.036568895,-0.0224628262,-0.0803563818,0.0524467938,-0.0216687415],[-0.051098302,-0.0399908833,-0.0312045701,-0.104965128,-0.0467144847,-0.045717366],[0.0137850484,0.00732389558,0.00743088778,-0.00034122169,0.00937533844,0.00387537107],[0.0666446611,0.062328171,0.0595169067,0.0413212925,0.0583855137,0.00449816464],[-0.0740097761,-0.0794471502,-0.075942345,-0.0853486136,-0.0706838891,-0.0291983187],[-0.0673235953,-0.0594824925,-0.054413747,-0.0735584125,-0.0654889941,-0.0206494182],[-0.0560472831,-0.0634004474,-0.0690072849,-0.00941094663,-0.0556128845,-0.0322265401],[0.0701165646,0.0805286095,0.0799841583,0.0510476828,0.0671228692,0.0176647715],[0.00823958125,0.00448679086,0.00491359644,0.0149207478,0.0106424019,0.000880971842],[-0.153215498,-0.0971540213,-0.0947064683,-0.225714862,-0.152741954,-0.0381552801],[0.424257159,0.438124001,0.445804238,0.346305668,0.427181125,0.121554561],[-0.143899813,-0.230101019,-0.127568737,-0.447576225,-0.15228352,-0.0759481192],[-0.121954754,0.0532659516,0.0401309952,-0.0125226229,-0.127277732,0.0269186255],[0.122964047,0.101746179,0.08208628,0.228025123,0.121372268,0.0550058372],[-0.126339301,-0.208485678,-0.103204533,-0.287917823,-0.117897831,0.000110278059],[0.133385196,0.216791198,0.141125023,0.149579033,0.12847203,0.0344170071],[0.0382478088,0.170419693,0.161068439,-0.0221881215,0.0328467824,-0.00989507698],[-0.0955370292,-0.0799176022,-0.0644569322,-0.478459477,-0.0926991329,-0.113547519],[-0.0252672117,-0.0726704299,-0.0550542846,0.334289014,-0.00701136468,-0.0717590079],[-0.149756357,-0.00924490858,-0.0110961925,-0.248395517,-0.137806252,-0.000881717366],[0.168035075,0.0594409332,0.0529488362,0.204164386,0.162070245,0.0457842201],[0.103090204,0.110860586,0.107639775,0.117134549,0.102602966,0.0443602279],[-0.148595884,-0.162812009,-0.202138633,-0.120183013,-0.147725463,-0.207093254],[-0.131797254,-0.124219254,-0.114439651,-0.14209491,-0.134096026,-0.0489005595],[-0.441943973,-0.342876613,-0.492010355,-0.0724120364,-0.431322813,0.0150027117]],
shift:[0.0256745797,-0.0170997269,-0.0128864823,0.0222732164,0.0235973969,-0.0565336831]
};

#[rustfmt::skip]
static NET3:Net=Net{
mean:[48.8600693,-1.34079134,1.41068721,7.76128054,-9.19478703,-2.81655526,0.397507995,0.00194041035,0.395567566,0.38982138,-0.00439000316,0.00768661639,0.151616603,0.0644433275,0.010153342,1.38645649,0.86318469,1.11185229,0.0248827655,0.11575681,0.115613595,34.0781441,0.0317480713,1.38339996,1.10856462,0.106302947,0.11503385,0.114881821,0.200000003,0.030535955,1.30738711,1.59806859,0.86372,0.115805604,0.115610547,-0.00750719197,1.24965262,2.57077956,0.867068112,0.115826234,0.115595773,-0.0356523395,0.438847214,4.02586174,0.873667657,0.115826257,0.115587473,-0.0938390419,0.668632448,1.18659675,2.86276388,0.00104082807,-0.0907819569,-0.00665873382,0.138586149,-0.234508753,0.176990822,0.176868081,-0.391510814,-0.174278691,4.32917595,-10.3665037,0.0864879712,-0.188194439,0.115547374,0.115866147,11.8001223,3.29847288,0.937996268,0.988347232,0.97015655,0.998731494,32.7014122,20.984148,-0.304407954,-0.0425250344,-0.053680256,-0.113567702,-6.102386,-0.0325330906,0.507342458,1.37779856,0.101221502,0.170322314,0.176810592,-0.0195546057,17.4235172,12.616293,0.0623693503,0.384227842,0.422547251,-0.380621374,-0.213456258,-0.121080942,0.175447792,-0.0344613045,-4.66629028,-4.7725935,1.38936365,-5.77485514,6.85335636,-7.02800369,32.8749733,-25.2345333,0.000278458116,1.42099845,-1.67788935,0.219691128,0.368376821,0.140194878,1.83806634,1.39179015,0.000999639276,0.00330976094,0.151960358,9.18632395e-06,0.163486347,0.180785686,-0.229443565,-0.450034112,0.173370034,0.0205941778,9.4393692,2.97565889,4.15341139,1.72066951,0.751297295,0.248661339],
scale:[0.0773042291,0.77996856,0.799568295,0.202422082,0.134344146,0.159339204,3.95137811,6.82679176,4.69659901,5.2275219,18.0859241,6.09085941,18.5175724,6.57534218,33.7092896,0.0666021928,33.3412437,0.0601914898,9.74758625,7.35062838,7.35948706,0.0544105805,58.8503799,0.0677020326,0.0601689294,0.275306076,13.8481073,13.8332663,10000.,11.4311323,0.0616433173,0.0671303496,32.2430382,8.04082108,8.04708672,21.4093132,0.068329066,0.0700285807,27.9686565,8.19098091,8.17847538,7.08759594,0.0772433504,0.0749033466,23.181778,8.19007778,8.18579865,4.14152336,2.04212594,1.3737123,0.206528187,2.58579159,4.03355122,13.6955681,8.63437366,0.148338497,11.4701252,11.4378614,6.00847721,2.20439744,0.216694042,0.115801699,5.32120705,4.71056175,8.32035351,8.32708073,0.159795031,0.0865490362,4.52851057,9.96243763,7.9140954,42.2165031,0.122000195,0.159718797,0.391972899,0.430503219,0.9411304,0.434180021,0.0893160999,7.50021267,0.858481169,0.436467618,1.62633848,1.91351163,15.4418344,11.9356222,0.148282677,0.129469872,17.2901363,4.06859732,2.93060589,5.39286327,1.06307125,0.139830649,13.4401073,0.374137431,0.116387464,0.127937883,0.176666811,0.0586402044,0.142053455,0.12983577,0.0548565425,0.0683342293,2.31084824,0.165243134,0.273493111,0.603867292,5.6150589,2.13484502,3.27937579,1.4067843,113.302643,55.1522369,3.06834769,175.820572,5.68585587,5.1259551,4.02428818,3.4809947,2.94725657,8.94760323,0.0760020763,0.110316448,0.478777438,1.11868274,3.11459541,3.11484408],
weight:[[0.0860329196,0.176876083,0.0359096378,-0.444307178,-0.396276534,0.0689825267,0.163577303,-0.135626376,-0.428291649,-0.280162483,0.0127111627,0.0642196909,-0.518332243,-0.42990455,0.207384214,0.34297815,0.0970050842,-0.0278838929,0.0899277851,0.236126751,-0.0520538166,-0.130373001,-0.00404382776,-0.0922925621,0.319951445,0.333007514,0.315156519,0.068594411,0.084517993,-0.174669698,0.216572344,0.206493974],[0.159453526,-0.084247373,-0.0111339232,-0.513431787,-0.406108648,0.0954258367,0.121448211,-0.127490088,-0.0591389984,0.256418526,-0.47928226,0.274766654,0.159110814,0.0130275115,0.452384353,0.0428534336,-0.0715560317,-0.130914524,-0.172798365,-0.16905345,-0.328979015,-0.104095951,-0.131429181,0.313156486,0.0281091258,0.530530512,-0.232302323,-0.0822674185,0.254089326,-0.224162638,-0.400342703,-0.164653912],[0.0298926979,-0.101543039,0.182599381,0.219307393,-0.33405292,-0.108050652,-0.0514419712,-0.0147513831,0.266800672,0.300731421,-0.0554117896,-0.075571157,0.150017545,0.295791388,0.0127269821,-0.19055748,-0.212255746,0.061033994,-0.0594668798,-0.044173453,0.0256559085,0.0820310935,0.132151812,0.100349292,-0.1423278,0.0912110358,0.0935046375,-0.142830506,-0.299839407,-0.124926798,0.0271664411,0.0460752957],[0.148596913,-0.365578324,-0.0788526163,0.146698013,0.192274138,-0.0381373316,-0.0862449408,-0.0718238428,-0.114711024,-0.288377404,-0.214337319,0.100806788,-0.00606331462,0.449545383,-0.1063326,-0.358583897,-0.240212962,-0.339305133,-0.0630313158,0.17052941,0.00468240445,0.154888734,0.232760713,-0.164608389,0.058899574,0.0607602149,-0.194604337,-0.297840059,-0.386380583,-0.080852747,-0.0888612941,-0.0768574178],[0.138432249,0.0996848568,0.00984695181,0.216194123,-0.0702629685,-0.241040289,0.347009689,-0.0888496786,-0.0154356277,0.0468973294,0.133428484,0.00466303714,-0.133294389,0.301972449,-0.136850819,-0.0953804404,-0.299626827,0.172485068,0.303338885,0.149238929,0.0577442795,0.062691547,0.114722975,0.157672957,0.216916785,-0.178462267,0.0356168337,0.0105961123,-0.0347247608,0.10696511,0.215017855,-0.119852558],[0.19539763,0.0715133399,0.0661054477,0.126084477,-0.189724237,-0.057273306,0.0298794787,-0.0782080367,0.010209579,-0.151280552,0.0784963146,-0.128595442,0.0443429053,0.114524886,-0.0990459174,0.179956555,-0.0434348024,-0.0614780337,-0.142015457,-0.0632516742,-0.109409466,-0.12052846,-0.0127194589,-0.0470402241,-0.113058291,-0.0373541415,-0.0181862544,-0.00910796318,-0.143660724,-0.222604379,0.0963233262,0.0555822328],[0.225121439,-0.310921699,0.0135870632,0.0189848319,-0.170790166,-0.090532735,-0.0368569642,-0.152478755,-0.1862192,-0.025190983,-0.365027159,-0.158792898,0.0421099737,0.0844964534,0.0076787346,-0.19665283,0.209031954,-0.32961154,-0.0195550062,0.111250512,-0.0209116135,0.039495714,0.120142341,0.108133398,0.0229198448,0.277943015,-0.256930202,-0.0564131103,0.0718238056,-0.113091558,-0.26013276,-0.0413750261],[-0.0843395889,-0.0641803592,0.0590215884,0.0624628328,-0.0787768587,0.122071818,0.184502319,0.0527439751,-0.0940803885,0.116674758,-0.155810818,-0.0721896961,0.115142301,-0.0625306591,0.0621198304,-0.0884272158,0.0763400719,-0.0361117721,-0.0449803993,-0.0335288681,-0.141038582,-0.0586980209,0.0313187949,0.00687965192,-0.0668655708,0.0503623933,0.0622906499,0.00598595571,0.0460421778,0.154383406,0.0161741562,-0.101034276],[0.0993581042,-0.22980985,-0.0245711245,-0.113130569,0.0911603644,-0.0157668591,-0.223209977,-0.208548948,-0.163490921,0.225742847,-0.123485006,0.085877642,0.0533835441,0.13741298,0.19812116,-0.416794598,0.140373632,-0.366997719,0.192559823,0.108624704,0.0527825952,0.0909657255,0.126154318,0.214728877,0.184858188,0.243675783,-0.494717777,-0.0532719828,-0.0540853925,-0.198738769,-0.381057084,-0.0646451786],[0.0972012058,-0.123359159,0.146816373,-0.0408031717,0.0601908043,-0.249910563,0.238263294,-0.224142253,-0.35017857,0.110837117,-0.323878676,0.0279318634,0.122631289,0.0200340506,-0.0126910619,-0.320049912,0.329511493,-0.265294909,0.204602018,0.0162275173,-0.188730255,-0.163315848,0.121254325,0.119459532,0.0984262154,0.228172004,-0.103186786,-0.0238658916,0.0429814383,-0.164333925,-0.11452911,0.0359468795],[0.234483004,-0.135247156,-0.0197492447,-0.138081118,0.0603897199,0.0841740444,-0.294996291,-0.0380698554,-0.280923843,0.00746088615,-0.33888182,-0.281749725,0.0717452019,0.0315245874,0.307154149,-0.271947175,-0.0586695746,0.0465990156,-0.00818277523,0.21112299,-0.0734394267,0.00526614161,0.29597342,0.0802512094,0.286067605,0.131486163,-0.240811139,0.075919807,-0.0661010146,0.318217278,0.00538657885,0.239850312],[-0.273812681,0.0868508965,-0.443345755,-0.0258812737,-0.0419605337,0.105481118,-0.283837289,0.291508973,-0.0176671017,-0.227679297,0.196540609,0.19578056,-0.341144204,-0.230025202,0.291463673,0.342984676,-0.482231706,0.0764367953,-0.157565027,-0.202538878,0.340427011,0.134417564,-0.00184625306,0.101582408,0.0472660102,-0.00182028406,0.00398790883,0.0179985501,-0.0816997737,-0.117647432,0.336720943,0.263166279],[0.0977266729,0.135246724,-0.0532345623,-0.150471389,-0.0192145482,0.229520723,0.310495585,0.0487987176,0.115871139,-0.22630392,0.139969721,0.167021692,-0.114959821,0.175022289,0.269774407,-0.0602804609,-0.0590334795,0.158700541,0.101389401,0.348896533,0.0612399802,-0.235408753,0.0205272324,0.152180493,-0.0440578982,-0.0635189489,0.295032561,-0.0970030576,0.250171989,0.017010754,0.0891946629,0.0598807484],[-0.14417626,0.157052666,0.20471701,-0.0399993733,-0.301771045,-0.0205672458,0.344422519,0.184285492,0.0314803198,-0.301178038,-0.0897118151,0.1453325,-0.143740982,-0.639438331,0.284261376,0.264278114,0.0848600492,-0.0487703569,0.0122437552,-0.134838477,-0.217655525,-0.225597873,-0.383325726,0.0380672924,-0.179317519,0.151639089,-0.0489138477,0.141689271,0.0326183215,-0.221501365,1.14742652e-05,0.101083748],[0.0396068618,0.0989051908,-0.111695275,-0.00174094841,-0.146475956,-0.0564663075,-0.0803054348,0.103418648,-0.0278336126,0.0797480345,-0.0199987087,0.0836225301,-0.0229448695,-0.171084255,-0.0463840477,0.0783305988,-0.0184593163,0.204991639,-0.0274672359,-0.0605063066,0.136350006,-0.0324737355,-0.133875683,0.0151083283,0.101330891,0.0224981196,-0.0452829823,-0.105855718,0.0204867776,0.0928837433,0.0624969862,0.125660121],[0.105937846,0.440758377,-0.414506882,0.339158088,-0.572876632,0.0892049447,0.0787393302,0.357751578,0.203903541,-0.1624576,0.394727051,-0.268036991,-0.110487595,-0.260254771,-0.325571984,0.247198164,-0.0905093029,0.230054379,-0.0933942795,0.078937158,-0.2982409,-0.192325339,-0.126995325,-0.125244811,-0.11671868,0.186648145,0.25951004,0.317091227,-0.0719550326,-0.128597036,0.105468035,0.0895223618],[-0.0590132065,-0.284996986,-0.283176988,0.0191026162,-0.0263238493,0.0898064598,0.0111922864,0.0786678642,-0.211196095,-0.114883095,0.0431428775,0.0886134431,-0.0438489802,-0.159803748,-0.0084196711,-0.0950059593,-0.255725592,0.221778363,0.0319631323,-0.114926435,-0.185725406,0.0145388097,0.202010214,-0.0938973948,0.240090519,-0.171424761,0.019513756,0.0223574918,-0.0553518012,0.193553552,-0.338087142,-0.371413201],[-0.0353832506,0.098973766,-0.176139787,-0.0596833676,-0.128153712,0.157410696,0.231016338,-0.0557530336,0.0534346104,0.0769600496,0.0596190579,0.00230006292,0.0188723691,-0.115388691,-0.257344514,0.088197425,-0.0527744256,0.235294804,0.0587435365,-0.0750420168,-0.147065952,0.0117849791,0.0963801965,-0.124640927,0.00412794016,0.0472105853,0.220890611,-0.00815111957,0.145069569,-0.0146380179,0.127342954,0.0890924931],[0.0615787841,0.0612977408,-0.0896402225,0.0184328835,-0.146158382,0.024526041,0.0113616725,0.0212318711,-0.0268726889,-0.0421377383,-0.039180778,-0.0596834458,0.0453074388,-0.00590058416,-0.0507419035,0.0312926918,-0.0123365698,0.0496482737,0.0573832318,0.0349643454,-0.0550807901,-0.00275467406,-0.0167494863,0.0698254257,-0.0933723822,0.050783325,0.0245424192,0.0304261502,0.11026834,-0.0821997151,-0.039508909,-0.015415865],[-0.200280547,0.0495654643,-0.0239374321,0.0750384778,-0.364368856,-0.311997771,0.00634311931,-0.177228078,0.0902559385,0.0182380192,-0.189622477,-0.105557241,-0.363602638,-0.140693724,0.165281236,-0.0453147814,0.0214970913,-0.00409680652,-0.0696693063,-0.0505221151,-0.100434549,-0.271044046,-0.272191793,-0.473952055,-0.14771685,-0.0193096157,0.0983319059,-0.303864092,-0.16743429,0.28961882,-0.187892675,0.22676523],[-0.17139715,0.00240065786,-0.115268007,-0.0135690719,-0.394714117,-0.245343417,0.0211378913,-0.214868575,-0.0438560881,0.0835566446,-0.254670829,-0.0719233379,-0.437196791,-0.261401325,0.0270194784,0.16223602,0.240279421,-0.0761799589,-0.00240627676,-0.132074893,-0.11401011,-0.597151875,-0.246760204,-0.0737506673,-0.322071582,0.1115961,0.0349615999,-0.269394189,-0.277219117,0.0825257301,-0.0922300741,0.137122542],[-0.0823725238,0.156948626,0.028829325,0.0414664112,-0.180499718,-0.0903876349,0.142683014,0.0599866398,-0.0180905741,0.159450322,-0.0212947428,0.0230918899,0.112493649,-0.139885396,0.00918806158,0.0193332974,0.25881806,0.0138499225,0.052447997,0.00896590203,0.00734418724,-0.116183132,-0.0647877753,0.314564168,0.155606464,-0.0920579359,0.172867551,-0.0904004574,0.146019414,0.249114364,-0.174720794,-0.0876499861],[-0.177377999,-0.0144895408,-0.0354844779,0.0893079564,-0.0507911406,-0.122879617,-0.0592759848,-0.0530674718,-0.0043681399,-0.223300964,0.190399379,0.339350671,-0.0639434233,0.017832702,-0.0157617629,0.0774384439,-0.348443568,-0.155646846,0.123577639,0.0474566221,-0.339159727,-0.108130716,-0.108855434,-0.131288543,-0.133963779,-0.159971714,0.228833765,-0.190027669,-0.217577353,0.093517825,0.179260641,0.314165771],[-0.0125805549,0.135474309,-0.206365064,0.0329376981,-0.148086235,0.0331318416,0.132955521,0.102843881,0.0346604288,-0.318775028,0.369740009,-0.108639523,-0.0500572175,-0.0926870033,-0.438469559,0.152589276,0.0474052653,0.0131020611,-0.0752538964,-0.534399152,-0.552087426,-0.0408180468,-0.0827007741,0.0710549653,-0.207889244,0.237801075,0.114466831,0.105361111,-0.271610141,-0.181861609,-0.142283499,0.0682075173],[0.397912413,-0.334473878,0.224631771,-0.400785655,0.251544654,-0.223908916,-0.191987887,-0.108705632,-0.462921232,0.330877364,-0.0627976358,-0.0756404623,0.237285584,0.242387816,0.301454395,-0.397842199,0.173940346,-0.10970182,0.358798712,0.298364013,0.166872069,0.166169807,0.283071429,0.326885164,0.347396672,-0.282413483,-0.301972181,-0.221945241,0.402064949,-0.0209871344,-0.477680653,-0.233227044],[-0.067139864,0.05766204,0.518045723,0.090177834,0.0961938202,-0.211475447,-0.0735370517,-0.225166902,-0.196702465,-0.014698118,-0.280407608,-0.277888387,0.0304686315,-0.201812103,-0.0603053309,0.370887816,0.378553927,0.128315955,-0.146251872,0.206712112,-0.0229098257,-0.193090975,-0.141198054,-0.321166039,0.334908158,0.0719960108,-0.22162123,0.0822768286,0.199685812,0.446125418,0.148754895,0.216322914],[0.109644368,-0.065107666,-0.00767537253,-0.12616913,0.209306538,0.29633078,0.0609293394,0.253049612,0.100143343,0.107590392,0.217591733,0.0359635241,0.0511008427,0.19899863,-0.194855183,-0.0386532843,-0.0558578931,0.077484332,0.0761391371,0.138058022,-0.0452883057,0.150399297,0.198383749,0.246986628,0.116023041,-0.0998232514,-0.214235768,0.00161353673,0.15742895,-0.277511686,-0.074726373,-0.325541437],[0.110848814,0.100840613,0.0994432792,-0.0324551165,0.20612517,0.224857658,-0.0336920768,0.502777874,0.0405460075,-0.000978191267,0.139376998,0.00925349258,0.0371359177,0.165537983,-0.123181745,-0.126437336,-0.122177802,0.0161155555,0.100935243,0.162634134,0.121615641,0.268623859,-0.020615194,0.224817276,0.0846571773,-0.107110135,-0.287633628,-0.0375511162,0.175806239,-0.291260391,-0.117653735,-0.305023253],[0.082807146,0.0379068591,-0.0673665106,0.0873805955,0.113910384,-0.105014384,-0.145894527,0.036763411,-0.0488380194,-0.0702584162,-0.00206906418,-0.00519774808,-0.106329657,-0.163815826,0.0896461383,-0.107394904,0.0337143056,-0.06097636,-0.0164413881,0.0770878047,0.0336969309,0.125725821,0.111644126,-0.0315993093,0.235323831,0.140815452,-0.125181496,0.0920932889,-0.0896291956,-0.0151941031,0.0329403058,-0.0955870077],[-0.185011595,-0.363924503,0.198711097,-0.0643345863,0.181703284,-0.151094824,0.273536474,0.068697691,0.301893651,0.23218374,-0.204079121,-0.234987751,-0.0499446504,-0.469732523,0.235066131,-1.08647442,-0.00171459408,0.23581849,-0.0074453447,-0.0348686799,0.159761876,0.237354368,0.497707933,-0.0760708153,0.402129352,-0.257236421,-0.514257252,-0.111420333,0.186163262,0.449088782,0.0354071073,-0.130283222],[0.06810911,0.0929701105,-0.223603874,-0.072899878,0.0640827343,0.13226068,0.042932488,-0.0987893045,-0.112579957,0.164574683,0.166756645,-0.105082758,0.117244311,0.0562734008,-0.21166651,0.0872406811,-0.036689721,0.0615692362,0.169280231,0.0157982148,0.0427619442,-0.0760197416,0.14509508,0.0451099202,-0.0235092528,-0.0648141503,0.0128277401,0.057663206,-0.0117414054,0.0263424534,-0.0100929961,0.166500717],[-0.129982919,0.296401769,-0.320204586,0.19028154,-0.167219251,0.181704849,0.127173364,0.0956390128,0.218333378,-0.141843736,0.0708571821,0.116176873,-0.144565627,-0.0959349498,-0.305659354,0.112082884,-0.0122307958,0.292390972,-0.199945286,-0.251075536,-0.293337226,-0.00905716792,-0.261092454,-0.119872831,-0.0290040281,0.104278728,0.251614809,0.289273828,-0.162950233,-0.098483339,0.27432391,0.263420045],[-0.239989921,-0.29663685,-0.235835403,-0.0216172468,0.0634517968,-0.0400405563,-0.00989065971,0.0189638659,-0.178601623,-0.0497231893,-0.0705601573,-0.291643858,0.00836222433,-0.153428167,0.0424512625,0.148997068,-0.297770888,0.233096957,0.0307788085,-0.193466917,-0.157851338,-0.0735436529,-0.0564205833,-0.207645848,0.233960822,-0.0461468212,-0.0142436381,-0.0650674999,0.10904526,0.0725204945,-0.297805429,-0.265857071],[-0.056401819,-0.128524616,-0.133009151,0.0300526228,-0.441487253,-0.223381281,-0.0315787494,-0.34064424,0.0205001961,0.0099145202,-0.0736837909,0.0434983522,-0.345769227,-0.0638774112,-0.0279735588,-0.00962319411,0.0510692485,-0.100259051,0.0904545337,-0.0606798492,-0.146237746,-0.43449524,-0.2323277,-0.260914177,-0.341860652,-0.0677803084,-0.028945975,-0.514367819,-0.0797950849,0.301072985,-0.151521057,0.0210726336],[-0.0934021547,0.169776365,-0.0439428426,0.0616285242,-0.452699959,0.139651269,-0.183077455,0.205645099,0.0472537875,0.012176143,-0.25537464,0.0270526316,-0.537867844,-0.190906078,0.470378608,0.0969373137,-0.0571089685,0.0850480497,-0.0247848779,-0.284390062,0.0565152168,-0.614453554,-0.443817079,-0.0601830371,-0.443170488,0.0750418752,0.0899343193,-0.408351302,-0.0249251388,-0.163870856,0.117515728,0.473180175],[0.0277696978,-0.162383124,-0.0376590975,-0.0483171977,0.217708617,0.0575211383,0.0815410614,-0.113045081,0.215235129,0.120584168,-0.00286632357,0.0219784155,-0.0455838367,0.11427711,0.0271106325,-0.018526433,-0.1040323,-0.0230299626,-0.0346712507,0.182844147,0.304334641,0.0013135036,0.235892415,-0.176251605,0.031109523,0.049342256,-0.0759925395,-0.0034984441,-0.0891774595,-0.0872285888,-0.0402361155,0.100313649],[-0.146827698,0.0666497201,-0.068753548,0.241196096,0.0932106376,0.0956114158,0.223772243,-0.113997184,0.116510764,0.0920020565,-0.069079183,-0.0221740808,0.10292919,0.0476759002,-0.198995948,0.212994993,0.0344522037,0.0495511703,-0.0327426381,0.257706702,0.253445059,-0.0907632262,-0.0111040585,-0.0931280777,-0.0873858556,-0.242262289,-0.00532627851,0.118858017,-0.194300905,0.0589474589,-0.0721625313,0.00575207639],[-0.182489127,0.0981290862,-0.203993201,0.244940072,-0.0344755873,0.0554987527,0.494718611,0.225878999,0.310130894,-0.209046587,0.0756450966,-0.178272814,0.164876327,-0.233843669,-0.143577963,0.0137531599,-0.0178533196,-0.154286057,-0.188574612,-0.21776104,-0.135611877,-0.0504522435,-0.0521783456,-0.509321749,-0.187555566,-0.0317292921,-0.224261522,0.35856697,-0.422970325,0.219733581,-0.0189435929,-0.0335737802],[-0.198406473,0.0255963355,-0.118341096,-0.028738793,-0.121035904,0.0712723359,0.136468992,0.144670919,-0.10564056,0.00311333244,0.0446195826,-0.226975858,-0.122216485,-0.197346061,0.153039917,0.257517159,-0.180441111,0.305718184,0.0464942567,0.171597838,0.208768204,0.0306931194,-0.185208499,-0.168247089,0.226448759,-0.036221765,0.07304959,0.385429233,0.0768704414,-0.117632955,0.0196131784,0.0660970435],[-0.0857399032,0.00239174697,0.0132341785,-0.0118642226,-0.286432564,-0.130876288,0.10273464,-0.144899771,0.0284899957,-0.0810428411,-0.0102429138,-0.240080968,-0.413638532,-0.137223199,-0.180758521,-0.0663173571,-0.193596661,-0.0914966315,0.102846824,-0.0678530037,0.121973999,-0.563001335,-0.152945831,-0.352848381,-0.445962012,0.11547292,-0.169231117,-0.324305952,-0.331696719,0.128470525,-0.174860671,-0.160590604],[-0.260976315,0.088974975,-0.0739148185,-0.00292992708,-0.284407496,0.19551827,-0.12872459,0.215548426,-0.0213569906,-0.16183798,-0.161138073,0.0489941873,-0.797645688,-0.233068481,0.365394652,0.217090547,-0.112370946,0.122097179,-0.0908096805,-0.130021363,-0.200279996,-0.520030499,-0.461258501,-0.367767811,-0.2864815,0.0490480103,0.0099474648,-0.648988128,-0.073910147,-0.237852544,0.0898995474,0.418440372],[0.0812290311,-0.0174185727,0.058988288,0.0529297628,0.0227665715,-0.0356796719,-0.382094711,-0.0891159549,0.0422288999,0.0209073368,-0.0431344658,0.0240449123,-0.140299976,0.0381586924,-0.243633568,-0.0638069287,0.117218927,-0.0874056444,0.0696469918,0.277823478,0.318650931,0.145487577,0.110724062,0.195224434,0.106297918,0.12401899,-0.0994258672,-0.0852749348,0.182192907,0.00617964054,0.0925531015,0.111605667],[-0.0651514977,0.282952607,-0.0464500971,0.16100882,0.0540983267,0.211491346,0.338969678,0.0727144852,0.239504606,0.0325952731,0.131261587,0.130132884,0.0792813823,0.179499403,-0.082797952,0.0593462288,-0.305301815,-0.0503646657,-0.076818414,0.00874872319,0.260068446,0.0601397008,-0.216303244,-0.0682925805,0.0940372348,-0.115967907,-0.0711405501,0.153879449,-0.0814903602,0.0355431065,-0.12282519,0.216039136],[-0.0998894349,0.0143301468,0.0800027698,-0.377516389,0.368053466,0.0939385518,0.459324479,-0.37024489,0.193987757,-0.225273505,-0.0969272405,0.120467998,-0.115027592,0.155110136,-0.174178898,-0.202915385,-0.346562326,-0.156203613,-0.0309258811,-0.254349232,-0.0127170729,0.0345801227,-0.0430450737,-0.0133787217,0.0213510804,0.160560474,-0.0691448972,-0.0848700702,-0.104218677,-0.0559696369,-0.0686611757,-0.0836450234],[-0.433656752,0.237506956,0.0964957103,-0.179074436,-0.0139763337,-0.0278480072,0.16560559,-0.145175636,-0.0482041538,-0.148349449,0.0225638617,-0.180249467,0.191480204,-0.309043139,0.0809546933,0.238107353,0.141481251,-0.032806959,0.169765979,0.20364891,0.129913002,-0.116486698,-0.067949228,-0.332785189,-0.253934115,0.11964307,-0.0136811798,0.094528608,0.11026518,-0.297332317,-0.0407459587,-0.1768668],[-0.345204413,0.0139412181,0.0712395981,-0.00556228217,-0.316021532,-0.0449100882,-0.0337388553,-0.0566728227,0.151731223,-0.195905328,-0.0530911013,-0.102546155,-0.471521735,-0.49933663,-0.127427354,-0.172965392,-0.323454708,-0.124353483,-0.0702481568,0.0517496578,-0.147273451,-0.556690037,-0.379494965,-0.345855922,-0.381375998,0.173398733,0.239207789,-0.316346228,-0.303576648,0.115127765,-0.109930351,0.133660868],[-0.255554706,0.0386459045,-0.111952588,0.0789072663,-0.469799101,0.000706360035,-0.0956520066,-0.00999299623,0.120252155,-0.195057169,0.131398797,0.236288548,-0.720641613,0.0853936002,0.0139382761,-0.000266333111,0.0221807398,0.0419659652,-0.0550229028,0.0224476587,0.00627734419,-0.57616353,-0.379929543,-0.346535772,-0.334132284,-0.00416964013,-0.0398640148,-0.414687485,-0.1698291,-0.261212081,0.144221067,0.426992476],[0.153129146,0.109714314,-0.426378876,0.0747554749,-0.182578802,-0.00199041399,0.0633258298,0.302812278,-0.0574438013,0.117772259,-0.0627287403,0.220722452,-0.247968033,-0.0787230209,-0.00233657332,-0.202562347,0.0412739143,0.159973577,0.0666684806,-0.00127376895,-0.238885581,0.122929506,-0.0405508168,0.121823646,0.208763868,0.0440197587,-0.0720329881,0.334641755,0.192303121,-0.0281578787,0.0877335593,0.0324794874],[0.205766574,-0.0992178991,0.459040731,0.071582295,0.0481119007,0.161422685,0.00725200213,-0.132053763,0.124583684,-0.573932648,-0.509372294,-0.207379639,-0.249282554,0.0807869211,0.108444586,0.0586599596,0.192968458,0.00601267209,0.723688006,-0.131538898,-0.31926325,-0.178855687,0.130605996,-0.249020576,-0.153109983,0.456558645,-0.735056877,0.159950748,-0.0818490312,-0.141837895,-0.0489465334,0.0382797308],[0.136408344,-0.120325051,0.0406336673,-0.216894582,0.164184362,0.183726326,-0.26526773,0.000395896233,0.111544669,0.283844382,-0.0959702879,-0.214277178,0.167945817,0.104431838,-0.113448836,-0.207850739,-0.0250638016,-0.0682842806,0.319277078,-0.0440566577,0.278997421,0.189549491,0.0870375112,-0.0694473758,0.160296932,0.218107641,-0.415932149,0.256597877,0.0910557881,0.0314940922,0.0516612157,-0.207525685],[0.0316798538,-0.0817968622,0.0194690302,-0.0160280894,-0.0104548354,0.159907848,0.0325715765,-0.150433496,0.0117516555,-0.211958528,-0.159723163,-0.0327903964,-0.0480778255,-0.00635588262,-0.053804677,0.0450417548,0.0683092326,0.0524635687,-0.365150899,0.0842434093,-0.139419436,-0.0544911548,0.0188155286,0.220102623,0.0631965622,0.092120558,-0.0603030026,0.208580136,-0.0239707511,-0.48983112,-0.0189701635,-0.0130501203],[-0.08157745,-0.0483621806,0.048748944,-0.0241979901,0.165387467,0.022475671,-0.0748681575,-0.110512018,0.068391636,0.0478318036,-0.0722432211,-0.0164498091,-0.0683257356,0.0113395825,0.0222198162,0.00322381151,0.0171327852,-0.0412045382,0.393868893,-0.0115022892,0.211093128,-0.0792107135,0.0601913631,-0.253927022,0.0215977337,0.0377159864,-0.140629917,0.0128864478,-0.0370624065,0.0229447484,-0.0193633474,-0.00445919158],[-0.205189586,-0.0222689901,0.0247321147,-0.0141943889,-0.165572718,0.0217701457,-0.0483973064,-0.00856740307,-0.0649791285,0.0252079088,-0.194844082,-0.0625985041,0.0652004108,0.0369006917,-0.0959356427,-0.0185035001,0.022042634,0.278041929,0.0497973599,0.034103781,-0.154328659,0.00552107301,-0.0666661635,0.140221015,0.088466689,0.237592146,-0.209351584,-0.00314759626,-0.0563261844,0.00603589043,-0.128740251,-0.103531949],[0.0569120869,-0.176836997,0.118469663,0.0270916875,0.214641422,-0.104851425,0.0617728271,-0.0763915852,0.0344458148,-0.123659939,-0.0623311028,0.0301710889,0.0836334601,0.0334845036,0.100208059,-0.0523488522,-0.172002196,-0.114437342,0.0199276358,0.144047841,0.0959755406,0.00128714403,0.0984592736,-0.128750116,-0.0278519914,-0.157413647,0.0181808323,0.0603320822,-0.0184011031,0.040146254,0.0108945919,0.128219485],[-0.0916351154,-0.0132347355,-0.029968759,-0.0200544819,-0.0620794185,0.00673414767,-0.00789447967,0.0579977967,0.0897102132,-0.00412825169,-0.0617194586,-0.0437627956,0.0218949337,0.054774072,-0.0824813172,-0.0450577922,0.00788481068,-0.0682273284,-0.107181333,0.00130357803,-0.0356215313,0.067869328,0.0541121103,0.0378617942,0.0606010817,-0.000218019763,-0.0497201085,0.0467377566,0.0397475846,-0.103624925,0.0020969871,0.17736128],[0.138415396,-0.086347267,0.0364715047,0.0668974668,0.0852751285,-0.0757655203,0.0328958184,-0.00501789851,0.0205861703,-0.106557153,0.0455703959,0.0215898547,0.03795553,0.00701392721,-0.063979134,-0.038906645,-0.0885287225,0.0206447914,-0.113845423,-0.0391361006,-0.19609724,0.03031113,-0.0576491393,0.0456530191,-0.147814617,-0.14180021,0.0881429389,0.0262881946,0.0749728456,-0.168421224,-0.0500598885,-0.125082567],[0.217960015,-0.0971958712,0.0242266953,0.110365674,0.124419518,-0.339513093,-0.0999679044,-0.016471481,-0.0956271142,0.164112955,-0.0508515723,-0.478591144,0.325018287,0.00431071268,-0.101750009,-0.431782812,0.346849412,-0.167480141,0.0683877915,0.0210158415,0.190546915,0.409834951,0.172391683,0.0852091983,0.266167402,0.0662282929,-0.136332288,0.306526661,0.0758163333,0.0973833054,-0.499514818,-0.482768774],[0.142458841,-0.23601076,-0.0451957658,0.0146192629,0.184153408,-0.29213807,-0.0440877974,-0.24379386,0.0602355413,0.198481068,0.107958771,-0.552566946,0.369302452,0.070284158,-0.130373985,-0.358131081,0.292124838,-0.0604679063,0.0747656301,0.0410500094,-0.0017186607,0.500233352,0.379016608,-0.0654984266,0.378507376,-0.0109387077,-0.0463535115,0.357888639,0.155184537,0.224970505,-0.426462114,-0.550013185],[0.152424738,0.127704933,0.0354219712,0.0566917732,0.109509476,0.0865702182,-0.0745880231,0.0674074739,-0.31554994,-0.170670778,0.195631862,-0.0754266977,-0.252701879,0.220811486,0.163428932,0.015536109,-0.351453364,-0.0685879514,-0.0146112852,0.388205707,-0.0901645347,-0.0483530611,-0.00574820815,0.140674219,0.0712010637,-0.0420655608,-0.0595296584,-0.185811132,0.0972691327,-0.172050819,-0.0667056143,0.139835492],[-0.173469603,0.115032047,0.0273349266,0.137115732,-0.143956125,-0.00536995474,-0.0663110241,-0.147884294,0.150317803,-0.0116713056,-0.0133456057,0.0568722188,-0.052305501,-0.0490419194,-0.0118104415,0.140040457,0.0921066776,-0.146387339,-0.249418408,0.0174060836,-0.0260611009,-0.221165031,-0.103474803,-0.154602662,-0.246115103,-0.00755464053,-0.0179871116,-0.245436549,-0.12632826,0.0135696093,-0.0223729052,0.0468649305],[-0.00922909938,-0.281256884,0.0269927271,0.460363388,0.0496557429,-0.0469259322,-0.00665235333,0.117800944,0.325694621,0.072466962,0.167482793,0.110655658,0.0839270055,-0.123592123,0.149867117,-0.034946613,0.00990262721,0.00579137169,-0.25481984,0.399185508,0.144678086,0.0725127831,0.0850912631,-0.137453824,0.143847436,-0.395659685,-0.183542117,0.0372733884,0.11222703,0.220318615,-0.190368578,0.127613664],[-0.0638830289,0.158641741,-0.0608090349,0.660482645,-0.257966101,-0.0436066203,0.306720048,0.173171088,0.140296802,0.0783840567,0.0290342774,-0.0697658062,-0.151601806,-0.209496692,0.000167308361,0.064138256,0.436250776,-0.0787249953,-0.0326231979,-0.112832017,-0.218255028,-0.023537349,-0.300189972,-0.01213085,-0.10073074,0.0307365581,-0.184569031,0.318467855,-0.185257733,0.221743122,-0.251377314,0.0892102048],[-0.188462779,0.132879511,-0.360096753,-0.00581494858,-0.0957278311,0.0114661641,-0.110476382,-0.180234179,-0.0428393073,0.083837688,-0.000255258696,0.0882524326,-0.241058961,-0.164394066,0.102731854,-0.0509725735,-0.0196450688,-0.0879777521,0.0833487287,-0.014436977,0.174983725,0.134770185,-0.190867245,-0.00707425876,-0.159239069,-0.0303298458,0.299126267,-0.147784889,-0.0510869473,0.265648961,-0.280518174,0.0837117359],[0.0752505139,-0.167614117,-0.106817566,-0.0375319682,0.0425294116,-0.0643031672,0.180350333,0.166939765,0.00864687096,0.109556273,-0.129668593,0.0471854173,-0.144692659,0.123565271,-0.119528495,-0.326020688,-0.0463596582,0.0281632096,0.269371629,-0.190227538,-0.136830553,0.169465557,-0.0796574652,0.0257760808,0.146959066,0.136641786,-0.381379396,0.22671625,0.199606612,-0.229993746,0.056931071,-0.191798002],[-0.531391621,0.270309627,-0.159965426,0.258941442,-0.888969362,0.488001496,0.151791379,0.43886283,0.173928395,-0.396956146,0.242187053,0.155615538,-0.972275674,-0.172491357,0.0801403075,0.0440174304,-0.248100132,0.241005421,-0.38328895,-0.159883156,-0.247385204,-0.681925654,-0.834853351,-0.499479562,-0.657607377,0.165758863,0.333177686,-0.640163958,-0.606159389,-0.235761374,0.154997647,0.470057786],[-0.214788496,-0.144112691,0.00825646054,-0.0714191869,-0.0386614949,-0.236752167,-0.0951993018,-0.582003057,-0.13576898,0.0382842682,-0.107424475,0.106313236,-0.355012923,0.0148989214,0.0505109653,-0.284292251,-0.0839075446,-0.0258126874,0.272650391,0.0335447788,0.0773609579,-0.275116205,-0.183321252,-0.0784127861,-0.0839398876,0.0336254984,-0.0219052043,-0.337312371,0.0149488244,0.147450283,-0.0951675922,-0.00985631254],[0.337294489,0.305375338,-0.00571588939,-0.0393164754,-0.0851832256,0.143296659,0.0244504046,0.144429535,0.15950416,0.216336027,-0.129184783,0.344142795,0.156283736,0.305965453,-0.429343194,0.0859988853,0.218507782,0.579149306,0.153817803,-0.36512062,0.0333546475,0.210689977,0.115627766,0.284125358,0.344225734,-0.393195659,-0.207632631,0.332619905,0.613753259,0.257943332,0.130243748,0.165087402],[0.261691123,0.313481212,-0.000714328839,-0.334097564,0.0898578987,0.167923957,0.128055543,-0.111360468,0.0688152239,0.171065494,0.0433506779,0.120780267,0.020402981,0.51651299,-0.125143483,-0.0732586086,-0.14537178,0.409342915,0.0137736462,0.0872217566,0.123652838,0.0161387082,0.00485394569,0.199538514,0.0852439106,0.0284793712,-0.0533913299,-0.049168732,-0.0905167684,-0.108664237,-0.0150286565,-0.0678486973],[0.34221369,-0.00572048035,0.130730256,0.0541645437,-0.0874491483,-0.188782811,0.234285817,0.0107472381,-0.136537895,0.258757502,1.06185973,0.0383346938,-0.0418614075,0.0221555624,0.0397263952,0.132947221,0.126471758,-0.207496479,0.83325249,0.0648942068,-0.119015306,-0.111529261,-0.028159406,0.0303385928,-0.112180606,-0.695946872,0.311385304,0.0427260213,0.135345802,0.100298375,-0.0613749847,0.0645219907],[0.0166282523,0.121892773,-0.0586591884,0.265265584,-0.0986209214,0.14038001,0.0567672439,-0.155201375,-0.0819850489,-0.0391113572,-0.0423469134,-0.0348287374,0.0240149349,-0.101066433,-0.0804865211,0.0275289267,0.0192046873,0.141015455,-0.130727336,0.0370931923,-0.240606591,0.0136720277,-0.143569544,0.166011125,-0.0706082508,0.241218165,0.181126148,-0.125404701,0.148586363,-0.101885282,-0.109877348,0.0765443593],[-0.0472501107,0.0511807725,-0.270932853,0.0393275619,0.0587949045,0.176993087,-0.0484823994,0.0877499506,-0.00129995192,0.281555414,-0.106916092,0.18547228,0.0141325183,-0.128880575,0.0771816745,-0.0492634885,0.109461084,-0.0811738148,0.0729467273,0.0481605344,-0.0602407381,-0.0579746924,0.0431113243,0.242175713,0.08346764,0.0913165733,0.0469672307,0.255081177,0.0798724592,-0.0200759396,-0.0715871677,-0.0950773731],[0.148812637,-0.00744450185,0.161030844,0.136275545,-0.171146899,-0.122021705,0.108578824,-0.0780773237,0.112168714,0.390153319,0.0433519185,-0.0190740135,0.10731823,-0.0332558043,-0.0918222889,-0.0218203999,0.0595079511,0.00870763324,-0.0198503397,0.039038796,-0.0454312377,-0.165690839,0.043703422,-0.264771163,0.0336073525,-0.12421307,-0.28803739,-0.0189997461,0.0704353005,-0.0267543085,-0.0174819604,0.072083734],[0.288283288,0.0387609787,-0.100961633,0.0450337641,-0.0599497072,-0.293876767,-0.0817813873,-0.0980195701,0.00220011524,0.0645562261,-0.049256634,0.208427459,-0.140604451,0.436064005,-0.312993079,0.191824436,-0.0637151971,0.149945423,0.0074168467,0.321324259,0.223510355,0.0117136287,-0.0933645889,0.0989441872,0.169073224,-0.00373625476,0.0194644723,-0.0430187993,-0.174375147,-0.252291054,0.296861261,0.070499517],[0.06928242,0.0851249099,-0.0184619613,-0.0162833259,-0.0813477486,-0.202654198,0.00270641269,0.0760913119,0.172374845,-0.0501644537,-0.0585941449,-0.106511034,-0.00867502764,0.0780704767,-0.0621269532,0.0771736577,-0.0314583331,0.0425310545,0.0129877059,-0.183148131,0.000116358307,-0.0220120717,-0.132176638,0.127732277,-0.00328062079,0.109162495,-0.000995085225,-0.0168667901,-0.0914944261,0.00126447319,0.0224833526,0.0361786634],[0.212490126,-0.0762565061,0.136247844,0.105000086,0.0723373145,-0.0194412787,-0.0732375085,0.14561519,0.279393554,-0.0178580824,0.120398641,-0.0164134223,0.214916438,0.113379687,-0.137063295,-0.0152317882,0.00706694229,-0.107522532,0.139942616,-0.343368292,-0.270991862,0.116727218,0.0360496305,-0.0751257241,-0.178991437,-0.14965184,-0.0211199336,0.30022186,-0.0979856923,0.102306664,-0.0392419621,-0.0627979264],[0.0638496876,0.129000545,-0.139695391,-0.0955066234,-0.130457148,-0.0790684298,-0.0832638517,-0.0871020705,0.0589931384,-0.176003084,0.0671067461,0.222491086,-0.110062979,-0.101025142,0.157668471,0.0624382384,-0.186164141,-0.126338929,0.113881901,-0.0356504656,-0.209168732,-0.0640298203,-0.053615801,0.166157618,-0.112856954,0.0498058051,0.305615515,-0.156763002,0.212172255,-0.0572527461,-0.252877027,-0.253888369],[0.226484701,0.104615442,-0.0423183069,0.147060469,-0.171351492,0.314192206,-0.033283975,-0.0387475081,-0.0733193457,0.225723296,0.0974844843,-0.13621074,0.198853657,0.0958865359,0.1837551,-0.0291259717,0.00731203472,-0.0332841724,-0.135055125,-0.171455815,0.0439784192,-0.0722840428,-0.00913558621,0.263926923,-0.0616669618,0.00501478044,-0.086115554,-0.231488675,0.170283273,-0.230776757,-0.211539969,-0.0406480245],[0.116407521,0.0343244746,0.163873866,-0.00199590484,0.00655814027,0.0386827253,0.0262841806,-0.0785075128,0.0643477291,0.0816658512,-0.168019891,0.186178237,0.0563100725,0.1853697,0.0573077612,-0.0948774368,-0.157143742,0.0912184417,-0.0793742836,0.0625478551,-0.106125884,0.029038582,0.157068864,0.146446481,0.187413752,0.195718914,-0.144278631,0.186730713,0.00647934387,-0.096234791,-0.0358330049,0.0287552606],[-0.559737742,0.16985403,-0.384571552,0.701660335,-0.0526833609,-0.0585138798,0.874706566,0.177860573,0.973041475,-0.513874292,0.144464359,-0.374589503,-0.0285297669,-0.44013083,-0.0735091344,0.304840088,-0.142332748,-0.0387380011,-0.395272225,-0.220697314,-0.0462540798,-0.217558444,-0.302340865,-0.599929631,-0.315832376,0.531044781,0.0512108877,0.150464341,-0.529711843,-0.0264870618,-0.0652027503,0.15974772],[-0.0480866395,0.199665785,-0.0384626761,0.120176613,-0.212519959,0.038247373,0.0211052131,0.0719961077,0.00282150344,-0.0475785546,0.0766052678,-0.117682926,0.0121014202,0.0562961809,-0.0590405874,-0.038221702,0.0681427345,-0.103832148,-0.00473649567,-0.273925424,0.233686656,-0.0485273115,-0.0547901951,-0.054942973,0.128200144,-0.0259377398,-0.153762326,0.0620019622,-0.0509655997,-0.107545547,0.0202137884,0.0891708657],[0.112679109,-0.0685937032,-0.0665568411,0.0335310921,-0.170245007,0.271187723,0.0624244213,-0.123950787,-0.21246849,0.173747703,0.0740560517,0.283052415,0.0808054432,-0.12849474,-0.268218696,-0.329435617,0.0971333981,0.262098998,0.128205776,-0.114203371,0.00860401988,-0.142831802,0.0871981457,0.221933335,-0.00068381615,0.156852901,-0.0731695443,-0.289025635,0.124002308,-0.144187018,-0.0227615163,-0.0403467566],[-0.00430830661,-0.0371446721,0.0621189401,0.292111784,0.157077819,-0.0556476638,0.229212344,-0.0260137469,0.0371563025,-0.225441828,0.0910085961,-0.0911383703,0.0986925066,0.113593213,0.0156020513,0.289319485,-0.196280673,0.0231993441,-0.0127120232,-0.429843575,-0.197891846,0.0487718955,0.0143169006,-0.0744198486,-0.52973634,0.141953051,-0.106674477,0.00156638026,-0.206772998,0.0124522187,-0.103233486,-0.107950717],[0.0767736584,0.171496332,-0.110112831,0.235203207,-0.068033509,0.175464675,-0.261082411,-0.0145600429,-0.219110161,0.0292492788,-0.158190742,-0.219812974,0.0549479686,0.0730341077,-0.235137954,-0.3187159,0.133625209,-0.162731558,0.168360755,0.115752876,0.210073933,-0.0454321355,-0.269486547,-0.0668768287,-0.0460149013,0.028430162,-0.0155459614,0.564352155,-0.0993867666,-0.119237542,-0.0113509623,0.121137746],[-0.119961366,0.0189912356,0.0889488906,0.0479022637,0.048595801,-0.0144391572,-0.0611285828,-0.0261222124,-0.298149109,-0.00738037843,0.262205243,0.0433021225,-0.0639510006,-0.0270416811,0.0830346197,0.2526474,-0.00922749471,-0.000732852903,0.218651116,-0.435874611,-0.0801194459,0.189779297,0.225473851,-0.049814105,-0.18436107,-0.0427394062,0.138911515,0.110698186,0.294645607,-0.1046637,-0.0478609018,-0.20477207],[-0.0332747549,-0.0725274161,0.0999008864,0.0344338119,0.0934946537,-0.110100448,-0.0821610317,0.1184332,-0.0117128342,-0.0820310861,0.142830968,-0.384655863,0.1431337,-0.258282691,-0.0489617698,-0.0292792674,-0.0763877556,-0.048907306,-0.00279234583,-0.0295018293,0.0168640539,0.257608265,0.110419251,-0.0671574622,0.310453951,0.140508816,-0.121205911,0.139669076,0.0982860997,0.110259272,-0.305883586,-0.324287593],[0.16922228,-0.292104781,-0.105008021,-0.195517018,-0.0643139258,-0.126379877,-0.292064995,-0.118810095,-0.138836563,0.0370868817,-0.26216653,-0.0502612144,0.0112394635,0.161162674,0.330358922,-0.204135716,-0.0394138694,-0.246510044,0.0404660292,0.238143876,-0.0440867059,0.0251352359,0.273517936,0.142806634,0.0420465544,0.143438399,-0.465127528,-0.189746812,-0.0585671254,-0.242817298,-0.073640205,-0.00565641653],[0.19921945,0.0713393018,0.169590324,0.415650904,0.0773727521,0.287433773,-0.846962392,0.0519595109,0.124811277,-0.100646719,0.0586214028,0.011070556,0.0534124114,0.290362775,-0.18727313,0.106185503,0.274793208,0.0268331487,-0.0324203372,0.429581016,0.394411623,0.164063379,-0.160140947,0.016106382,0.113621339,-0.209101975,0.145395234,0.297990859,-0.0508307256,-0.0195152331,0.0202762391,0.192968041],[0.226883888,0.335644871,0.1295055,0.134042636,-0.00160587661,0.347709328,-0.0138575332,0.0455230251,0.309233755,0.0783002898,0.184843853,-0.401533514,0.032360822,-0.0041041784,-0.65568918,0.27728343,-0.100542463,0.379812419,-0.00516164815,-0.249610022,0.0748179108,0.294228345,0.23967804,-0.0145375226,0.0489294454,0.102934301,0.0541991033,-0.20093061,0.17261149,0.217325687,0.392190069,0.055794742],[0.127766222,-0.112373009,0.16369237,-0.139322773,0.043243587,-0.0637734905,0.00160436099,0.039568603,-0.000924965541,0.133857086,0.116522811,-0.0408628695,-0.101827376,-0.0517455302,0.0546418279,-0.227677777,0.349788308,0.0196341332,0.341952503,-0.0836026296,-0.0560222343,-0.0401878618,0.126459956,0.0592233092,0.253378928,-0.415144831,0.164838448,-0.0763244256,0.0822676867,-0.325071096,-0.0370841771,-0.31257689],[0.0371028595,-0.45218724,0.0141719598,-0.294297338,0.20265466,-0.914563119,0.0304055177,-1.1630156,0.0613211952,-0.145329043,-0.188661441,0.143942967,-0.168493614,-0.0864235163,-0.105718598,0.0973531529,-0.320668161,0.0465501994,-0.0532524735,0.257968873,0.334847927,0.134395018,0.128989682,-0.0858140066,0.0902155265,0.128724217,-0.0863063931,-0.194931403,0.0335179605,-0.248440892,-0.167088538,0.136179686],[-0.133438393,0.0625776947,-0.329710484,0.247195482,-0.1145043,-0.0819958895,0.0375131667,-0.125160173,0.08365307,-0.0740285441,-0.000777840032,-0.0369667374,-0.110247269,-0.106661499,-0.0556399375,0.00415581418,-0.0567552634,-0.0522704571,-0.17352289,0.0288895983,-0.236318707,-0.0730647221,-0.171545297,-0.224585772,-0.0230833199,0.0530550592,0.0944715813,0.0691258162,-0.153335407,-0.00146604213,-0.000403860875,0.102693811],[0.0802475065,0.187404916,0.018585043,-0.0203210469,-0.0948348194,-0.0643474758,-0.0784681588,-0.0156227946,-0.123823173,-0.10735403,0.0688517839,-0.23666878,-0.0521005429,0.197082207,0.0228664801,0.0406852476,0.0480878204,0.0414628424,-0.0401350334,0.0332817174,-0.214110523,0.166588664,-0.225942239,0.0946191326,-0.169987753,0.273519158,0.154996261,-0.06847395,-0.0310404003,-0.11951042,0.0625643134,-0.0137986271],[0.073186323,-0.0121381609,0.0933402255,-0.0987496004,0.103053235,0.022808617,0.097095795,0.0222457014,0.0623586103,0.0508874319,-0.0050984975,-0.0643062815,0.0775181428,0.147575557,0.0752120987,-0.132779434,-0.0165228676,0.306181431,-0.129497811,-0.319345683,0.128198132,0.148389235,0.264282554,0.0558162183,0.0893383622,-0.0119180745,-0.114317864,0.321168244,0.250964135,0.282729596,-0.0831771716,-0.0904490054],[-0.0323715545,-0.170977607,-0.190415055,-0.0152726667,0.0129678035,-0.225142151,-0.15473713,0.12832506,0.20006673,-0.230173036,-0.0118426178,-0.111164369,-0.0778628364,-0.0913995802,0.0261770785,0.084122397,0.0303521752,-0.322015196,0.00284711318,-0.0333557464,0.0525021553,-0.0311677959,0.0157212336,-0.0651667342,0.0440437905,-0.0498781092,0.0386907123,0.177439094,-0.20002915,-0.348908901,0.243317619,0.075319089],[-0.0114656687,-0.409872085,0.00537471613,0.0662796125,0.11496152,0.0124311801,-0.0423127636,-0.0853737667,0.546062887,0.00415201159,0.0626188889,-0.094794862,0.0672276542,0.0912032947,0.0336415991,-0.333781928,0.0435103104,-0.0233792979,0.126919746,0.102353029,-0.186176181,-0.0952121094,-0.00225917017,0.090482749,-0.132728696,-0.0414613076,-0.300819814,-0.0873322785,0.144759417,-0.0395451896,-0.100480869,0.214146107],[-0.254546672,0.447769523,-0.227796018,-0.166747198,-0.364910245,0.0201102346,-0.249648541,0.0251615774,0.483234942,-0.186738774,0.152056053,-0.239689812,-0.0239616334,-0.148463339,-0.0683596134,0.0827353969,-0.236198381,0.0911452249,-0.095252037,-0.383265018,-0.0591750033,0.13243562,-0.0649103671,0.0558710322,-0.271068811,0.249674305,0.265515745,0.133528054,-0.0458354838,-0.357117265,0.0636236072,0.190435454],[-0.0139813088,0.127932861,-0.177523509,-0.128164709,-0.146053001,0.243909553,0.0151041243,0.0628667101,-0.122795239,-0.185053959,0.205014005,0.299944401,-0.175927177,0.0701330006,-0.0872174278,-0.0741674155,-0.241186976,0.211027101,-0.112966336,0.0670406818,0.0777921379,0.0926898643,0.0778823569,0.262653708,-0.127998814,-0.0741357878,0.0850816518,-0.186747536,-0.102336556,0.0434131064,0.339680195,0.075290136],[0.106872514,-0.0383662917,-0.27356568,-0.216588065,0.060557276,0.429504037,-0.0516288728,0.0869334862,0.0113707734,-0.0985166356,0.658652961,0.479069948,-0.158384085,0.0641425103,0.0629824102,0.0136686862,-0.342642784,-0.106258057,0.0970548466,0.093180418,-0.146406621,-0.218018845,0.072837241,0.123175442,-0.0366285592,-0.0842555016,0.20735237,-0.142309502,-0.106354751,-0.320637017,0.163967654,0.022440061],[0.0427628495,0.0656241551,-0.450559497,0.0893648192,-0.00508413557,-0.180659667,-0.218234479,0.00250327401,-0.19963257,0.113931522,-0.118673131,0.361371994,-0.0254760813,0.0793367922,0.324036062,0.00685275625,0.0199890025,0.173130944,-0.0593507811,-0.225318432,-0.143386111,0.00259131868,0.0967113152,-0.00223815977,0.0594336428,0.00663858373,-0.162443131,0.145324305,0.076435037,0.112954475,0.210590973,0.223770559],[-0.179667592,0.434917539,-0.422268569,0.123828635,-0.0640975907,0.587088585,0.174241275,0.428429872,0.319100112,-0.398259133,0.471168518,0.0229675043,-0.203155681,-0.119480275,-0.329098254,0.129387885,-0.408013999,-0.071759738,-0.19851996,0.0527824685,-0.155006215,0.0145565812,-0.15723294,-0.274061501,-0.113784902,0.290670186,0.280758619,0.107019193,-0.134838387,-0.0214310642,0.641277313,0.371178448],[-0.0468388461,0.0780665576,-0.163320839,0.118002348,0.0908601806,-0.162960157,0.0656476244,-0.188462168,0.0280673932,-0.209660336,-0.0814962164,-0.0341264755,-0.0201716218,-0.0529193543,-0.032201238,0.167950585,-0.518796444,0.0746334568,0.0415366255,0.02240544,-0.106282145,-0.136958092,-0.0632156432,-0.113567002,-0.141585231,0.0746337026,0.183194607,0.147043884,-0.25936079,0.170419484,0.0372861512,0.331720442],[0.035415601,-0.0866651535,0.133930072,-0.392117023,-0.097079657,0.172993556,0.348409563,-0.0776709616,0.170985803,0.142740458,0.0873710513,0.109241255,-0.177419096,-0.247537509,-0.421678066,-0.0724663734,0.279672354,-0.0613062121,-0.132708654,0.0528714173,0.0829538181,0.12263497,0.0432004742,-0.165595129,0.155052334,-0.179845318,-0.0842187703,-0.00287856045,0.0888422504,0.112574473,-0.0519355908,-0.170712322],[-0.0758340657,-0.334010005,0.0675744861,-0.0227885898,0.182416126,-0.333747447,0.202364594,-0.564468086,-0.0460186303,-0.122287072,0.0466063954,0.259516358,0.124508552,0.298928618,-0.0915461034,0.0809239447,-0.0229345802,0.0321441367,0.00863713492,-0.0562044531,-0.101944044,-0.0236187279,0.138300389,-0.0341716036,0.123696208,-0.0635413453,0.042681016,-0.0489089563,0.024918694,-0.0403329395,-0.208106518,0.099533841],[-0.0919254869,-0.170470372,0.158753514,0.0944919586,0.117273957,-0.0232150089,-0.0389194377,-0.284501523,0.100450397,0.0866305754,0.0786539614,-0.282080323,-0.115170442,-0.254096866,-0.103591353,-0.208679363,0.125038981,-0.00439674314,-0.0678060874,-0.136396155,-0.248844713,0.053413745,0.135253668,-0.123786077,-0.161052495,-0.248719066,-0.170638248,-0.214297131,-0.229594067,0.230319858,-0.0280167069,-0.139995486],[0.0604234263,0.0581700914,0.0285201091,0.047159601,0.0165129099,0.0525274016,0.0286620799,-0.125496283,-0.0799974129,-0.0760223046,-0.035073299,0.043276649,-0.0338911116,0.103583932,-0.0852996856,-0.107859619,-0.0243247338,-0.0914548561,-0.32770288,0.142148331,-0.00769151468,-0.0453387722,-0.0313440301,-0.0157809295,-0.069690302,0.0876844749,-0.0853931829,-0.0202849749,0.136769161,0.20377335,-0.111051597,0.0129505266],[-0.0310514327,0.0203690939,-0.385879844,-0.13976939,-0.105539069,-0.0996631086,-0.0432617217,0.195901588,0.085988462,0.0467773229,-0.158914387,0.152412549,-0.284892082,0.148620233,0.0765925273,0.016704062,-0.188663557,0.123362191,0.0679705441,0.0466529541,0.0387460068,-0.0300372653,-0.176183939,0.129487559,0.100767866,-0.0958155915,0.184357643,0.0892594829,-0.00624090945,0.00687906658,-0.177359059,0.0342161991],[-0.176665291,-0.284620464,-0.234367669,-0.177757308,0.119501695,0.382753611,-0.236320764,0.0528772958,-0.0337015167,-0.0810219198,0.289465874,0.135974601,-0.112280294,0.140006363,0.152688459,0.0651493892,-0.217102855,-0.0530401058,-0.200577572,0.0584274419,-0.00184404082,-0.0240243338,-0.05096782,-0.0913896561,-0.0001458919,-0.0495217592,-0.0807592198,-0.0222368147,-0.231724262,-0.0927786082,0.312001675,0.0575911961],[0.323189229,0.020274302,0.0146123264,0.118842073,0.120049372,-0.013691158,0.170517176,0.0456725359,-0.0782763362,0.18133454,-0.0273901876,-0.0871771798,0.108697221,-0.126509756,-0.0657404736,0.10882163,0.0342035182,0.0663051829,0.00520378491,-0.0502538234,0.00102652539,0.113338798,0.0691305399,-0.232500181,0.143297136,0.0314898491,0.104509406,0.0102081746,0.0314093977,0.0889109746,-0.0127975391,-0.0158522353],[-0.0954802483,0.10666281,0.29816401,-0.0937373713,-0.0665839836,0.153888673,-0.00963263772,0.266072631,-0.0577270202,0.0156948809,-0.033382725,0.413122833,-0.000211587118,-0.183364466,-0.00959385559,-0.0123760989,0.203621253,0.0923274457,-0.0465102755,-0.0923047215,0.143646762,-0.0217551589,-0.0825880766,0.0328169987,0.122790337,-0.102260999,0.197950915,-0.0295655243,-0.250250489,0.211904988,-0.0447042882,0.00898395479],[0.385777533,-0.194426909,-0.180469707,-0.0825809464,0.152115956,-0.0793161914,-0.214043111,0.0346201919,-0.0923819542,0.111325487,0.0333422683,-0.117725201,-0.151713103,0.155661881,-0.0576627366,-0.00544105982,-0.116846122,-0.0333886594,0.0753140226,-0.0566140451,0.0384204052,0.0589804985,0.00294344802,-0.0426877365,0.132462859,-0.013453288,-0.269999027,0.12418168,0.34268117,0.0581403412,-0.0214156266,0.0815278366],[-0.0333828144,0.331133008,0.109676912,0.372040391,-0.165778682,0.410297751,-0.180448309,0.719591141,-0.107999742,-0.0745426789,0.0212298371,0.0705043077,0.0950829014,-0.033137314,0.593955278,-0.0331194066,0.181469396,-0.250613868,0.0329723246,-0.0168840084,-0.233558238,-0.270281345,-0.245166257,-0.040710222,-0.476213008,0.000285406772,-0.00371727534,-0.175874352,-0.302517354,-0.340726912,-0.0956607461,0.0186115634],[-0.0235041995,-0.0334577449,0.133567527,0.15602234,0.0973227024,-0.0450748429,0.190865278,-0.0591798909,-0.00221884111,-0.189920574,0.169475168,0.0694648847,0.118708342,-0.0258332007,0.0262120068,0.0727868229,0.147997752,-0.0518914275,0.10056521,-0.0716628134,-0.0696466193,0.298853785,0.0254054125,0.012975323,0.147510439,0.102007762,0.0432145223,0.207522333,0.25004831,0.0488806814,-0.0699270964,0.00818518549],[-0.0879788101,-0.145537406,0.0552373417,0.039136786,0.0768901035,0.161688343,-0.26504764,0.0499607995,-0.0940081701,-0.151297063,-0.0439624041,0.329735309,0.152616739,-0.0526119396,0.156989753,-0.0918311477,-0.181200087,0.0164945573,-0.12026535,-0.312654465,-0.149587721,-0.00264482643,0.0601387285,0.152514279,-0.100369684,0.279768586,-0.0450167358,-0.140301362,-0.0373747237,0.0737611726,0.046897456,-0.124572761],[0.140590101,-0.000157393355,-0.0914843455,0.0649918541,-0.0789440349,-0.00694732554,-0.0883960575,-0.0340250395,-0.00778562715,0.0378408283,-0.0813485533,-0.257851392,-0.144603655,-0.0158249941,0.0835034624,0.0220630914,-0.0234930627,-0.0457412489,0.127472252,-0.333755374,-0.228343889,-0.0603578724,0.0191706885,-0.0722014159,-0.0365579315,-0.0671026856,0.0114626242,-0.250053912,0.0343308486,0.125311583,0.048214227,0.164341643],[-0.0186083969,0.0457077585,0.0919256359,0.0960244611,-0.0388856046,-0.105040707,0.0839208737,0.000299621839,-0.102061845,0.0551439971,-0.019875668,-0.145609647,-0.016291501,0.0570643358,0.0916172192,-0.0591093227,0.168864653,0.149685487,0.0393556878,0.123680189,0.0933532342,-0.0212397072,-0.0229715127,-0.160394683,-0.0373043492,0.0117896693,0.0301376972,-0.0732520968,0.0053381389,0.0759211257,-0.00430536456,-0.0477495641],[-0.0560156144,0.0326994695,-0.0561121516,0.0245427564,-0.0955730751,-0.00916092377,0.0521733724,0.0603845045,-0.116652451,-0.0372726955,-0.00434331503,0.0589410961,-0.15926142,0.114975803,0.0608954728,0.014012536,-0.0249939263,-0.0868423283,0.0242957976,0.00150227477,0.0579293668,-0.000785089796,0.0204613749,-0.0255961455,-0.0573411584,-0.056971211,-0.0998032317,0.107627138,0.033117272,0.0720060617,-0.0899902806,-0.0139672384],[0.0224123858,-0.168110624,0.175937086,-0.189453393,-0.0762286037,-0.010709458,0.168192089,0.032309562,-0.313940883,-0.0201561488,-0.173486635,-0.0613478087,-0.215840057,0.0142648015,0.200903535,-0.260005504,0.00768635888,0.00827045832,-0.10423179,0.104301006,0.237795949,-0.447915882,-0.31122759,-0.0875009522,-0.275850177,0.109073289,-0.0837761238,-0.329858452,-0.0767690539,-0.0637463406,0.260175735,-0.042981144],[-0.112558931,-0.00902629551,0.00341867795,-0.205549672,-0.288668483,-0.284307986,-0.118112922,-0.264374226,-0.189660758,0.176269203,-0.391271085,0.208875984,-0.447056085,0.048323866,0.316344529,0.0198283363,-0.08001367,-0.181698084,0.0707271472,0.121021941,0.0784899369,-0.259407997,-0.296514601,0.107279845,-0.327373803,0.095671393,0.0742497221,-0.692644835,-0.152895719,0.0777097121,-0.211668417,0.153923303],[-0.100704342,0.288822025,0.169461101,0.0659874231,-0.186477378,0.085675694,-0.0214987062,0.0152316177,0.0241098665,0.031782981,0.199247107,0.0082765948,-0.134484708,-0.232430086,0.160526484,0.21862264,-0.170256868,-0.0288253613,-0.0391434915,0.0394669734,0.118358165,-0.44743222,-0.131415829,-0.0612085462,-0.453119457,-0.283803135,0.288366795,-0.29309696,-0.172838047,0.175550953,0.146460235,0.282506287],[0.182573289,-0.252883375,0.0404688828,-0.0647666454,-0.0886176154,-0.251161456,-0.0329734534,-0.098013863,-0.000393400784,-0.0125038764,-0.0954144299,0.00501254667,-0.0799466372,0.0575797968,-0.0631713495,-0.130777508,0.121110797,-0.103209421,-0.0359813869,0.139169499,0.0484621488,-0.197269291,-0.042089276,-0.0831514522,-0.274203211,0.193278834,-0.304031521,-0.263817638,0.047379829,-0.103365317,0.047786437,0.198371843],[-0.0377697572,0.0165041331,-0.0307765249,0.10872642,0.0603926145,0.0503889583,-0.156679645,0.121982798,0.0315279774,-0.0763986409,0.0881453529,-0.14461948,-0.0101737017,-0.0411830507,-0.024840368,-0.0469694547,-0.0722241998,0.0416097678,0.0398445427,-0.209624112,0.112758666,0.0522439927,-0.128699049,-0.056662865,-0.0453927219,0.00616696663,0.162577108,0.0177724883,-0.326464146,-0.0746047422,0.040327549,0.0315028131],[-0.00637905439,-0.0867410898,-0.0141497944,-0.0509538613,0.0477463976,-0.315279782,-0.0683321282,0.0962956175,-0.207046106,0.0339721628,0.193669885,0.0314514339,-0.0531618819,-0.110518366,0.0565020703,0.00772152841,0.0711995587,0.098036848,-0.0695747659,0.00690972805,0.216047943,-0.0819213614,0.0351732746,0.013939728,-0.0300771222,0.0475012511,0.194066808,-0.00250426005,0.0182715282,-0.0206921268,0.079726018,-0.0651214644],[-0.0667412207,0.399631172,0.0258263387,-0.257213503,-0.145188108,0.0157165937,0.533460915,0.0378112271,-0.0505124927,-0.125915781,0.168853998,-0.276918948,-0.118132003,-0.134059206,-0.100182779,-0.0130089708,0.258066535,0.155748919,-0.265279025,-0.134416923,0.269748062,-0.0176504981,-0.0170778763,0.160410881,0.0792721286,0.0275620781,0.0123640355,0.00282734237,-0.035289105,0.107208304,0.123311087,-0.0653792322],[0.0949923098,-0.0937117264,0.353251308,0.0919534266,-0.194105029,-0.247636288,-0.142891243,-0.176528469,-0.306844652,0.347959131,-0.213335246,-0.058564201,0.0622994676,-0.0991974249,-0.10805466,0.0382221565,0.23913449,0.0710173175,0.0472485833,-0.0548830666,0.325535774,-0.00162338838,-0.0184106957,0.190827623,0.124463007,-0.28290987,-0.0468905158,-0.0449709669,0.343060255,-0.086175032,-0.122224607,0.0856232271],[0.050568033,-0.0908009857,-0.00737769343,-0.121023767,-0.169921994,0.0232178625,0.227334663,0.0788070932,-0.0606880747,-0.0506098382,-0.083696261,0.0895833373,-0.401782095,-0.109258696,-0.0757743865,0.0346678346,0.122260734,0.388512909,-0.0752937049,0.215882838,0.0526870042,-0.0681732595,-0.0558386482,-0.179310739,-0.0185913183,0.0947761983,0.121740229,-0.071780026,-0.0163115859,0.0652903095,0.145926371,0.0189836603],[-0.00977920461,-0.162981674,-0.142068937,-0.0833074078,0.00842528697,-0.123495214,-0.00273414375,-0.0552769676,0.0614431575,-0.0810508728,-0.0400210023,-0.187728122,-0.111313932,-0.236196011,-0.113392204,-0.0128727537,0.202882677,-0.0819423199,-0.019505145,-0.358805209,-0.233423725,0.0344154909,0.00598330842,-0.0959477201,0.0234444812,0.115023032,-0.00145902124,0.05232298,-0.0135196708,0.0834926292,0.0508927032,-0.0233498812],[-0.4484137,-0.0320254602,-0.397251904,0.427725524,-0.188619792,0.269280881,0.360393971,0.165582553,0.205831692,-0.273120254,0.26396817,0.109014347,-0.106220603,-0.102896132,0.140962616,0.372141153,-0.438816488,0.246988297,-0.0346741453,-0.285091668,-0.0969140157,-0.206864312,-0.363171607,-0.121367864,-0.0762137249,0.271037191,0.174265742,0.240659669,-0.227487385,0.0846691057,0.0807385147,0.122350462],[-0.455198854,0.0839039832,-0.0156347919,-0.0757107064,0.0534226932,-0.124334931,0.0387709066,0.0529684313,-0.17250891,0.0316424742,0.0769756809,-0.108371586,-0.371207535,-0.413900822,0.218952715,0.649242222,-0.27365765,0.212681413,-0.221526846,0.186504498,0.503831923,-0.38785404,-0.53209734,0.0824154392,-0.236072034,0.372264028,0.24069722,0.00261033117,-0.310101181,0.191155776,0.106490187,0.40574947]],
bias:[-0.236158103,-0.25293678,-0.103302598,-0.828644633,-0.607772648,-0.374520302,-0.377526551,-0.404578328,-0.445540428,0.0942802876,0.00112787005,-0.532611251,-0.560680568,-0.470969945,0.0975960121,-0.307240874,-0.220852643,-0.477022886,-0.692057192,-0.411753237,-0.589431882,-0.842398524,-0.469259471,-0.43925488,-0.285226792,-0.812754512,-0.180060565,-1.03311813,0.005465094,-0.652405381,-0.390077144,-0.388012081],
middle:[[0.113914073,-0.267289698,-0.00616009533,-0.117401898,0.209845454,0.170610681,-0.525149405,0.117821984,-0.320217162,0.0860272422,0.320115954,0.123293333,0.147964135,-0.131264091,0.0699477196,0.120031103],[-0.0135436701,0.378821552,-0.16571641,0.0613730736,-0.317101091,-0.173360869,0.248905852,-0.360137433,0.0159958992,0.0996067375,0.172504768,-0.237965375,-0.193770289,-0.0853571221,0.106424406,-0.451096058],[0.248395592,0.246456787,-0.0523268096,0.0419911928,-0.666374147,-0.129107177,-0.0500824004,-0.00581064215,0.1310018,0.167775467,0.216618687,0.113615215,0.0792498216,-0.0793001726,0.168423459,0.123711452],[0.038357392,0.266113579,-0.115288846,-0.444990456,-0.0209842604,-0.0805992261,-0.1866225,-0.130965009,0.381934494,0.363013208,0.0937897786,0.302735209,0.162634656,0.263787597,0.434875607,0.0686572492],[-0.126838952,-0.239797086,0.224212304,0.0978877619,-0.111843385,0.114652447,-0.0687049553,-0.0161390491,0.539435446,0.346390307,-0.291527033,-0.120218933,-0.271936268,-0.0783727393,-0.493943095,-0.00677761249],[-0.290485561,-0.0302634109,-0.101055689,0.19812806,0.298497826,-0.248012349,0.0411110781,-0.276864797,0.13530533,-0.259091407,-0.13220638,0.0263911337,-0.108122773,0.0140694231,0.600979626,-0.559284568],[-0.0197841953,-0.196138695,-0.735442042,-0.0350741856,-0.440521359,-0.287687451,-0.289700627,-0.0529996082,-0.176459879,-0.221286267,-0.292212099,0.288689524,0.468921036,0.270815998,-0.307093769,-0.221162871],[-0.595218956,0.0218285006,-0.479325026,-0.0868988037,-0.269828111,-0.671723545,0.0306012165,-0.0140513517,0.212459877,-0.70962888,-0.0212635808,0.0602211058,0.0149609456,0.255220741,0.12227162,-0.268600255],[0.297877103,-0.0692431331,-0.106602728,-0.0579961911,0.0378899015,0.166069955,-0.357439846,0.136413112,-0.208268851,-0.0565577,-0.655190945,0.394430041,-0.196945027,-0.0349622108,0.115370177,-0.269948661],[-0.383277953,-0.0134229157,-0.0242481995,-0.123066947,0.155295163,-0.315018058,-0.598711133,-0.0506426506,-0.0790807083,0.0926049501,0.0657243058,-0.18713887,-0.2043401,0.377163768,0.270932138,-0.126791075],[-0.0355281457,-0.168914542,0.0751874298,-0.0136643313,0.262784898,0.108660504,0.163596272,-0.27486828,-0.0799775422,-0.112022638,-0.274533451,-0.253910124,-0.13387084,-0.0757967979,-0.194335565,-0.0501826443],[0.00795132108,-0.0740937367,-0.216948077,-0.286727786,0.0365430564,-0.0783975273,0.251036614,0.0455513708,-0.144317508,0.0359734669,0.214456335,0.339083403,-0.413496107,-0.121563628,-0.196123064,-0.0736059099],[-0.119761728,-0.417148858,0.160220727,-0.00465639494,0.121284932,-0.172580361,-0.400635242,-0.0976383388,-0.419719487,0.109586254,-0.175392151,-0.0257902555,-0.349895686,-0.14659217,0.281445831,-0.273414105],[-0.244768277,0.0378543437,0.136776686,0.149051026,0.00329990569,0.0233264714,-0.231975451,0.133623496,-0.364068657,-0.0997294784,-0.400484324,0.224300504,-0.202391937,-0.159256369,-0.313375443,-0.254417896],[-0.330430657,-0.459184855,-0.31946817,-0.0843823701,-0.254125923,-0.520346701,-0.232922927,-0.0398781523,-0.100662954,-0.288678229,-0.343860507,-0.190004408,-0.14594762,-0.0129029956,-0.541985869,-0.337908357],[-0.730097592,0.23540175,-0.0828628391,-0.15224579,-0.223572031,-0.328635871,-0.095880717,-0.0855583325,0.186395213,-0.151961058,-0.046152886,0.354149908,0.0725670159,0.189269871,0.0113351122,-0.453864932],[0.0577813648,-0.28926909,0.0453595184,-0.0356846377,-0.517933547,-0.205489844,-0.308793008,0.0848016217,0.0369776413,-0.593490064,-0.131959468,-0.245129317,0.246725902,0.0202076063,0.0983356461,-0.37128067],[0.317766577,0.154966816,-0.0617172271,-0.305461556,0.0145167019,0.343012214,0.524603367,-0.303783804,-0.0520038269,0.267214715,-0.839049816,-0.187804773,-0.192797288,-0.294217348,-0.0208744034,0.379697353],[0.023470765,-0.248253912,0.039255105,-0.329709619,-0.0720329136,0.158004105,-0.167771071,0.204829514,0.425153613,0.0972090885,0.0149041452,-0.184528455,0.0486926772,-0.627738416,-0.0862445757,0.134487703],[-0.139635101,-0.280744672,-0.112637572,0.189575955,-0.514974117,0.00325705414,-0.22945796,-0.0476466678,0.0301997513,-0.260848254,-0.23293905,-0.287706196,0.407366365,0.0658821613,-0.379950196,0.112948507],[-0.0764687434,-0.191283882,-0.247400269,-0.0412510037,0.347519457,-0.342109889,-0.000975238509,-0.155509681,0.189491779,0.292318523,-0.148730114,-0.0560126491,0.148530662,-0.495955914,-0.00690130331,0.173646912],[-0.369065732,0.0466984063,0.369272679,0.134900302,0.0380251892,0.301540196,-0.242761433,0.104139425,-0.478020787,0.147901237,-0.210207462,-0.285910785,0.189613208,-0.525546551,0.0602286272,-0.0843574256],[-0.163247094,-0.266937703,0.110208742,0.303432256,-0.0634003952,0.226141348,-0.438440055,-0.183138862,0.174164996,0.0428913236,-0.0196887627,-0.388020664,-0.0131269079,-0.0775730088,-0.363842398,-0.399789125],[-0.105136603,0.0570720769,0.186748683,0.160309732,0.128941745,0.0565471537,-0.298228979,-0.0490943417,0.0117731029,0.0836301222,0.0898092017,-0.185761854,-0.112135053,-0.264382094,-0.200800762,0.155987158],[0.0985712931,-0.292189121,0.153970301,-0.0103386557,0.0942567959,0.30530566,-0.539766073,0.0645918921,-0.455848277,-0.0557283759,-0.00576622365,0.197830811,-0.0422971286,-0.103970051,0.153302297,0.221706331],[-0.111073963,-0.296255589,-0.560175538,0.17335318,0.176879287,-0.349889427,0.319170862,-0.2471793,-0.809895039,-0.144157678,0.150467813,0.153473511,0.144687623,0.0332067944,-0.425829679,-0.185005859],[-0.466423124,-0.153087407,-0.352275431,0.0850662664,-0.338610917,-0.271808982,-0.0744142532,-0.25088653,-0.274322957,-0.214139417,0.421018749,-0.190965086,0.0251415633,0.00952227414,-0.0917354301,-0.169764027],[0.023938641,0.133825779,0.831406713,0.405190289,0.0922200605,0.108469591,0.158890709,0.228427097,-0.139838979,0.150027111,-0.419496238,0.253278583,0.0360853672,-0.0799450353,0.0957404599,0.294933707],[-0.00363624399,-0.149736285,0.227318943,-0.0856660977,0.178650573,-0.0320663266,-0.318029732,0.207073405,-0.0875712931,-0.809022069,0.183817014,0.0137764681,-0.523797929,0.276620597,-0.0452728346,0.083213754],[0.111013927,0.104379587,-0.441461533,-0.228728831,0.112009801,0.336737961,0.137493655,0.0669966042,-0.228189498,0.346175551,0.143607125,0.14925313,0.153984368,-0.118592709,0.0263463333,-0.0865052789],[0.213916317,0.0193304345,0.14675191,0.387778282,0.39890334,0.0746480897,-0.071406357,-0.224893466,0.171110511,0.0677055344,-0.722013772,-0.33386299,0.359138995,-0.211947545,-0.103458546,-0.572807312],[0.170583591,0.279675841,-0.398777425,0.00821994245,0.00266536558,0.0641188323,-0.11530754,-0.134437084,-0.0156248175,-0.427395225,0.344954848,0.0468707494,0.0144082895,0.0481093191,0.156403854,0.0529441722]],
offset:[-0.609811783,-0.149851814,-0.470353961,-0.78172189,-0.38790226,-0.373908758,-0.0718886629,0.0514978841,-0.406822205,-0.411653042,0.0745346472,-0.452856779,0.0214732736,0.212524042,-0.205930844,-0.30424124],
out:[[-0.105430156,-0.105105415,-0.103277758,-0.0821985155,-0.10251601,-0.0850775391],[0.103645079,0.126110151,0.123003922,0.0558784939,0.112260208,0.122349299],[-0.0881841034,-0.0859817341,-0.0834398344,-0.141417146,-0.0888776183,-0.0795808658],[0.136255309,0.150361896,0.150475785,0.00512608234,0.135408893,0.117232099],[-0.028334979,-0.0251731742,-0.0287306998,0.0051781591,-0.0375871472,-0.0567434728],[0.0564593598,0.00791521929,0.0117057608,0.206259966,0.0442980714,-0.0158991665],[0.141009942,0.115790635,0.121422045,0.0560130067,0.138426378,0.107869156],[0.0662690029,0.0806424394,0.080241479,0.0422635861,0.0664374828,0.0687400252],[0.0988699868,0.0917701647,0.0971516222,0.0697944015,0.108696342,0.102089874],[-0.0788098574,-0.0526709408,-0.0571982078,-0.0850002021,-0.0793614537,-0.0385909267],[0.0930964574,0.0705832914,0.0690950826,0.206512511,0.0975270569,0.060462907],[-0.058364857,-0.0426719673,-0.0435280092,0.172519088,-0.0533600785,-0.0136709148],[-0.0687315464,-0.0381775126,-0.0415652022,-0.249477535,-0.0608471408,-0.00302693108],[-0.130908296,-0.13484773,-0.137690768,0.0653890595,-0.132500365,-0.108793169],[-0.0501230732,-0.0329063982,-0.0342733599,-0.0992214978,-0.0428246595,-0.0187491998],[0.0895991251,0.0800723284,0.0786442608,0.134807646,0.0908651054,0.0823469087],[-0.0285652969,0.00460922625,0.0018022462,-0.166591272,-0.0392974839,0.0128122028],[0.0296841189,0.0371698849,0.0333506986,0.0845935792,0.0244411752,0.00636345474],[-0.0723846629,-0.0711580142,-0.0710611343,-0.0890628099,-0.0811945572,-0.0646338761],[-0.0424939245,-0.049422022,-0.0466152057,-0.0281998944,-0.0496083349,-0.0430208743],[-0.0742116719,-0.0653336123,-0.0655683652,-0.136156723,-0.0746517554,-0.0501423106],[0.000894733123,0.0106204636,0.0126310792,-0.108137585,0.00228380458,0.0309539568],[-0.0215081181,-0.0318359435,-0.0369959474,-0.0998650342,-0.0277258158,-0.0722981691],[-0.0713523254,-0.0714960322,-0.0780070424,-0.00158023019,-0.0686561093,-0.0690813735],[-0.0784873143,-0.0770634934,-0.0756414458,-0.0513252616,-0.0752513185,-0.0731738135],[0.093317166,0.0815477148,0.0836336687,0.0366394371,0.08342769,0.0635354966],[0.106307752,0.101600863,0.103042871,0.0471073538,0.0981308669,0.0657572374],[0.0503490083,0.0200532731,0.0370735638,-0.134149075,0.0544259101,0.0403509587],[-0.124991857,-0.107673623,-0.105583206,-0.124984436,-0.120141521,-0.0866112337],[0.0264912024,0.00345318858,0.00902628899,-0.120767094,0.0303444602,0.015343179],[0.0925400406,0.0698678866,0.065417245,0.208956972,0.0835528746,0.00447906461],[0.0285821464,0.00440608989,0.00572179863,0.14938806,0.0288022403,-0.00665827561],[-0.251730621,-0.216982067,-0.236460984,-0.21745792,-0.253451198,-0.0965543762],[0.147958294,0.186445743,0.163300335,0.223900035,0.150847659,0.162498981],[0.00593101513,-0.0297398884,-0.00562757207,-0.514256895,0.0029131996,-0.00513816904],[0.00478358474,0.104958937,0.066515252,-0.236501798,-0.000396050484,0.0348393247],[-0.102523655,-0.0800931752,-0.0795025006,-0.178554147,-0.0917900279,-0.0447876267],[-0.183511704,-0.14709565,-0.14306736,-0.17214112,-0.185242325,-0.0815676376],[0.145450026,0.169528902,0.15480566,0.0786473528,0.142351031,0.0991364717],[-0.136812672,0.079676941,0.0344103202,-0.0931092352,-0.132559031,0.0380799212],[-0.191762313,-0.137124389,-0.140756235,-0.24651894,-0.182899043,-0.0472916588],[-0.114320077,-0.146936372,-0.131318152,-0.0326688252,-0.120894894,-0.0845602676],[-0.100617863,-0.0731219649,-0.0770588294,-0.192401633,-0.0923248753,-0.0187294856],[0.144871444,0.0915717632,0.0912451819,0.0549975336,0.141867802,0.0409718342],[-0.157475829,-0.104922667,-0.112525299,-0.112718076,-0.151947498,-0.0670530871],[-0.0995769724,-0.0799194276,-0.0826210007,-0.231858864,-0.0963004306,-0.0606889389],[0.170963183,0.153923124,0.148966759,0.183410496,0.168615043,0.0542205907],[-0.20510076,-0.298886418,-0.237851962,-0.197830409,-0.197875381,-0.121826783]],
shift:[-0.0472251251,-0.0851527825,-0.0812718272,0.117417678,-0.0546556637,-0.106319346]
};

#[rustfmt::skip]
static NET4:Net=Net{
mean:[48.5517426,-1.49216771,1.64456928,8.67594051,-10.2211666,-3.23622441,0.374543279,-0.00714318966,0.381686479,0.364606649,-0.0160181466,0.00993665121,0.152340844,0.0544835366,0.00414624624,2.19354415,0.859125316,1.71892858,0.0204491317,0.0812406316,0.0815039799,37.6585922,0.0221027061,2.19008112,1.7163614,0.167034104,0.0814467221,0.0817006156,0.25,0.0305322334,1.87973571,2.43857026,0.85969317,0.0813581571,0.0814136416,-0.00717279688,1.823964,3.5752914,0.863196969,0.0813504755,0.0813968629,-0.0328875631,1.02907121,5.35218382,0.87018317,0.0814140663,0.0813057348,-0.0833989307,0.622876227,1.23469114,3.73921227,0.000384712446,-0.0448327251,-0.0198448338,0.161819145,-0.135551751,0.116022244,0.116238497,-0.314006478,-0.0371587425,3.81092787,-11.0631485,0.0715767965,-0.146693394,0.0814217329,0.0813451037,13.7083797,4.59826326,0.948812783,0.995091856,0.983538032,0.999846458,32.7014351,20.9840508,-0.57946229,-0.072262466,-0.0837865174,-0.177730694,-6.60141516,-0.0302222781,0.455967635,1.58466864,0.0685407519,0.131525204,0.116179787,-0.0182877257,19.2446995,14.3956032,0.0616081506,0.560066223,0.62812233,-0.297980368,-0.443409801,-0.156526998,0.181871936,-0.0899588615,-10.4875126,-10.6545467,2.62310386,-12.2038736,10.7746468,-8.91631603,49.1954422,-26.6574249,0.000344666245,3.36865234,-3.6085763,0.190990239,0.287367791,-0.00490356376,1.63893759,1.12692189,0.00372459809,0.0103105558,0.235703632,-1.25167531e-07,0.114676572,0.127289072,-0.255132556,-0.517838478,0.157170594,0.00787488278,10.0839825,8.20431805,4.7690773,1.97665524,0.751293123,0.248647928],
scale:[0.0745510757,0.727690101,0.683266222,0.187267095,0.146298468,0.166190758,4.36899233,6.52969742,5.70177126,6.30428028,22.0733433,6.09769011,20.3717976,7.92866421,82.010437,0.0608639047,37.0134888,0.0561556518,10.6516714,9.24791908,9.25273132,0.0428415909,73.3860626,0.0614904761,0.0561218448,0.270879805,19.037653,18.9720974,10000.,11.4345131,0.057608176,0.0613233522,35.2528114,9.93156338,9.94508457,25.7654514,0.0648226589,0.0638765544,29.0990887,10.0704412,10.0871181,9.05524158,0.0778682083,0.0683755055,23.1733322,10.0734596,10.0862064,5.58244419,1.89508748,1.19256473,0.163634852,2.68853951,4.8412075,13.9049921,9.28933334,0.220859483,16.6342316,16.6013889,4.95722294,2.17971992,0.223081484,0.111766227,5.70359898,5.1882453,10.2161598,10.2095318,0.161127299,0.0776842907,5.03655434,15.4503326,11.1360826,132.992218,0.122001961,0.159716576,0.32652536,0.355126768,0.788273275,0.353811651,0.0962038487,9.53421497,0.864213169,0.386897981,1.80667984,2.41726947,23.9256134,15.2049494,0.148813412,0.129083976,15.5358419,2.89764929,2.20000601,4.37886,1.05195785,0.129989251,14.2306976,0.329171538,0.0894387141,0.0941632092,0.148620263,0.0508550256,0.0940907151,0.126585305,0.0418955535,0.0728945658,2.26935983,0.115326971,0.212933943,0.395558774,4.7820816,2.15909362,2.27001143,1.43361032,67.8378296,33.8654366,3.00812101,247.071548,7.02597523,6.34282637,4.42223072,3.95439816,3.05816913,14.4822741,0.0719299167,0.0901410058,0.453864396,1.06284237,3.1146028,3.11490989],
weight:[[-0.0284339637,0.0653121844,-0.0822789744,-0.136128023,-0.1840785,-0.0640786961,-0.0491718687,-0.0552616194,-0.100978397,-0.468036354,-0.0273671802,-0.0737677142,-0.32703054,-0.264627486,0.298315197,0.0772833079,-0.267863691,0.236779436,0.118235074,0.00414123293,-0.0593656041,0.369846016,0.0326113999,-0.0209760889,0.182028994,0.424221039,0.0728461966,0.0786010176,0.108439185,0.27187708,0.0439713337,-0.0703543052],[0.12690042,-0.124971412,-0.157763138,-0.412054867,-0.427646548,-0.0731886849,-0.266736954,-0.434222639,0.0111705549,0.173945665,-0.253462851,0.10801439,-0.0217471849,0.0333375707,0.990223765,0.0601621456,-0.121638365,0.273161888,0.169495642,-0.776163876,-0.298047096,-0.141869426,-0.292230755,0.622125268,-0.173442423,0.0357760377,-0.256580114,0.312865168,0.0398122631,0.110191129,-0.357830673,-0.0160426442],[0.0174235664,-0.098374486,-0.129022941,0.228654772,-0.061223831,-0.0774709061,-0.135630697,-0.0959013253,0.013950292,0.124226578,0.0216928888,-0.0949747637,-0.0552145801,0.140497908,0.0123135438,-0.063401632,0.0112003786,-0.152167633,0.102550298,-1.10107601,0.0210168771,-0.209735364,-0.220050931,0.252574921,-0.128452629,-0.0521476381,-0.137728557,-0.19225885,-0.409175515,-0.173309579,0.142855555,0.0160738882],[0.118542448,-0.245626539,-0.228658706,0.0807169303,0.151750073,-0.0731108859,-0.383850336,-0.0827593282,-0.287595004,-0.0417447239,0.0414393134,0.0732365772,0.0803394094,0.130109727,-0.0826201886,-0.363092929,-0.193660975,-0.201974496,-0.218763009,-0.140517369,0.329915673,-0.018436294,0.149184272,-0.152785838,0.0611623302,0.0680870935,-0.313517362,-0.428272754,-0.364359349,-0.196235627,-0.26593703,-0.0520277955],[0.0771055743,0.0938922614,0.0918570608,0.39832747,-0.314090252,-0.0674651787,-0.270510346,-0.0445904434,0.151478261,-0.0678729564,0.0886903405,0.191482738,-0.162343904,0.310796916,-0.124923453,-0.0739431158,-0.160156816,0.0506133661,0.231682628,-0.0178098716,0.12131682,0.0583408177,-0.0320568606,-0.0788726583,0.103480846,0.0926243216,-0.0581008345,-0.099260062,0.00348745915,0.0429138951,0.167477027,0.103006184],[0.0414595418,0.0362312943,-0.0228337608,0.141351968,-0.278525263,-0.0138539691,-0.1718923,-0.218114063,-0.0176245011,-0.125481188,0.0332566276,0.0651098266,0.167120591,-0.00528491894,0.0341422632,0.175335795,0.102947071,-0.110831566,-0.173337117,-0.274997354,-0.058449816,-0.264411271,-0.220190898,-0.0274258871,-0.219087154,-0.0961513072,-0.105088845,-0.136527121,-0.230937168,-0.326943368,0.0216067545,0.235886678],[0.188163668,-0.319166243,0.0791928172,-0.126726761,-0.151421696,-0.173770115,0.0226148069,-0.144287229,-0.0540586635,0.0135210967,-0.251372278,-0.168401107,-0.0240330733,-0.0225760881,-0.152300194,-0.218121275,0.18100585,-0.114350013,-0.0548454262,0.0313602872,-0.060798455,0.150412932,0.108911127,0.0354364291,0.0747071505,0.0739670917,-0.255517304,0.0093406504,-0.118857406,0.0462167747,-0.258323282,-0.00738800177],[-0.15606375,-0.170228988,0.15905346,0.11733146,-0.0740894079,0.0324712172,0.119735263,0.00180418999,0.131350309,0.0882569849,-0.0771642327,-0.292322189,0.0998487324,0.0610442758,-0.0363933258,-0.0577884763,-0.00678788451,0.00546784513,0.0461009592,-0.0427136198,-0.0516940989,0.0806051642,-0.0550570227,0.0232028291,-0.128091842,0.0926015303,-0.000667098444,0.00298981904,-0.0844445303,0.0404839516,0.0122083584,-0.152304202],[0.153827623,-0.209805906,-0.0443544723,-0.341413796,0.109853238,-0.0816916823,-0.0696882457,-0.216687784,-0.156975389,0.292959571,-0.027547406,0.140117511,-0.0275949016,-0.111098304,0.0456973054,-0.466852248,0.162700146,-0.141279608,0.0499612913,-0.0234626457,-0.042174235,0.127731711,0.169482276,0.0920721218,0.300892234,-0.0816648901,-0.482830346,0.00470631802,-0.239977747,0.0279312078,-0.377882242,-0.00705905305],[0.0894684866,-0.217059225,-0.0357549414,-0.210949719,0.0241993517,-0.312010318,0.104448542,-0.240381747,-0.139367446,0.15882355,-0.261331201,-0.0554496422,0.0624032319,-0.223655552,-0.240004748,-0.378832936,0.269062608,-0.109867565,0.18578428,-0.0130625758,-0.0134737063,0.171100199,0.240557149,0.100717716,0.206660986,-0.0124543793,-0.0592320748,0.0451349355,-0.104621984,-0.0415468104,-0.129420355,0.0182593167],[0.167869404,-0.261527032,0.137688875,-0.266620994,0.0969007537,-0.0959203318,-0.0478423126,-0.152593732,-0.117547445,-0.0303339511,-0.0533578098,-0.53257966,-0.0117201731,-0.0698133186,0.0553426594,-0.213831559,-0.11121472,-0.0823270008,0.0795178413,0.237990201,0.0963823572,-0.152713045,0.0973813087,0.0615480915,0.300591737,-0.195828319,-0.181070119,0.10295964,-0.0527499914,0.13884671,-0.228151217,-0.143144906],[-0.279676259,0.372275203,0.0268747658,0.0193169396,0.13380295,0.0884563476,0.115274146,0.323759288,-0.226359531,-0.233949542,0.290635735,0.425229937,-0.350984573,0.0167102087,0.419263095,0.361196429,-0.393558145,0.240787253,-0.179588079,-0.240596369,-0.13827391,-0.274052233,-0.327374786,-0.0385710075,-0.00736831874,0.0255204067,-0.187699333,0.00607176824,-0.229756549,-0.0114719057,0.427870661,0.398465723],[0.164635569,0.104713261,0.601087987,0.0257101711,-0.00890413672,0.337794006,-0.109778099,0.0384860858,0.0923016965,-0.167921066,0.116849378,0.212189183,0.057380531,0.186467022,0.120465301,0.0535842404,-0.0458654687,0.0712641403,0.150201812,0.0973532498,-0.184452116,0.302537143,0.154433638,0.187530681,-0.0962413028,0.16926007,0.113574632,0.0572290383,0.302724987,0.432706624,0.114141874,-0.00135240494],[-0.241010413,0.161249191,-0.0568669923,0.0928566158,-0.292300493,-0.0625864342,0.245991051,0.147119552,-0.118203163,-0.303739429,-0.0930368751,-0.358966649,0.125888675,-0.620798349,0.250811666,0.0135837663,-0.123374663,0.101510338,-0.012168969,-0.0536758155,0.0629873201,-0.0294917226,-0.330358833,-0.10632205,-0.247815311,0.0156717096,-0.0778584331,0.209092855,0.213044032,-0.209295645,0.12214534,0.218343586],[-0.0731954575,0.0879802331,0.0594755113,-0.152353376,0.0124974977,0.0433416106,0.0442492217,-0.0334442481,-0.0257549956,-0.0267020781,0.0191930179,0.0547504351,0.0257511996,-0.010915556,0.0815363526,-0.00606858078,0.0774289444,0.229773507,-0.0104985284,-0.0778273046,0.00327823823,0.0421350822,-0.0209122691,-0.010882562,0.0489370935,-0.0122691626,0.0272987764,0.00096711301,0.0701434612,0.0950267985,0.178250656,0.120172523],[0.0801695958,0.469826102,0.000502055278,0.38694346,-0.485301435,0.108973734,0.21777679,0.345833749,0.200293839,-0.164581165,0.242221922,-0.265010118,-0.0897215307,-0.199524343,-0.234541193,0.181759685,-0.062069539,0.258568734,-0.00672758184,0.0318593793,-0.435635507,-0.0304779727,-0.155322284,-0.142577901,-0.167169228,0.0630597621,0.371811479,0.527576387,-0.221184507,-0.0352900065,0.178497985,0.0548527315],[-0.322507381,-0.118988432,-0.225067839,0.328554571,0.117243536,0.224901155,-0.0328593366,-0.0399967283,-0.0114320237,-0.166485518,0.104612082,0.204651684,-0.286931098,-0.119422622,0.0962540507,0.0145933786,-0.0213341601,0.0336881876,-0.0655835867,0.0437592119,-0.109146208,0.0927114338,0.176474169,-0.00463527674,0.243565574,-0.189204872,-0.076985687,0.120205462,-0.149446949,-0.0111007458,-0.164182022,-0.283400685],[-0.0739517808,0.153523535,-0.0109424293,0.0599928237,-0.128005803,0.247028947,0.183083698,0.0676240921,0.12294779,0.105879188,-0.0717584938,-0.062153101,0.00815477781,-0.138970166,-0.263898373,0.0893188044,-0.105854608,0.123357281,0.00480036065,-0.0844281316,-0.216200277,0.126426622,0.0834152028,-0.219181597,-0.0583394766,0.113983832,0.35547176,0.161255524,0.00596670853,0.0928738341,0.152674958,0.0799891278],[-0.0227852501,0.00240196334,0.043884933,-0.0588174015,-0.0327898376,-0.0116324602,0.0289975442,-0.0260413624,0.0358979404,-0.00532623241,-0.034237586,0.051640477,-0.0237604361,-0.0433863997,0.0410586335,0.0176318511,0.00246901298,0.110402711,0.0875299945,-0.244303316,-0.00223705941,0.0685283765,0.0618884377,0.0631918162,-0.0512934811,0.011662405,0.115111448,0.0305865742,-0.00257119467,-0.103050344,0.0360648446,0.0766842961],[-0.439869612,0.0403810441,-0.587662578,0.169933692,-0.584483027,-0.0738586336,0.0394361466,0.193909317,-0.185966223,-0.515047133,-0.151169106,-0.00683926884,-0.47891593,0.179511026,0.277716547,-0.0249116048,-0.224910304,-0.0328057185,-0.230467111,-0.0993874744,-0.182164311,0.00515225576,-0.450007826,-0.666070104,-0.218870044,0.147695988,0.0716133118,-0.223208159,-0.18171379,0.023200091,-0.00574525306,0.172791362],[-0.487854719,0.0862602368,-0.341728479,0.067595996,-0.465865493,-0.0472529158,0.0923959613,0.101303324,-0.214974895,-0.46430251,-0.080615826,0.226700947,-0.62694329,0.0886040479,0.15600504,0.210467547,-0.169378936,0.054164324,-0.124653973,-0.00911933091,-0.169149041,-0.186747804,-0.431261539,-0.335136801,-0.412505537,0.127972946,-0.0261376146,-0.0885302722,-0.223183736,-0.199841902,0.181788296,0.071284093],[0.0761576742,-0.0707298964,-0.0355796888,-0.0237209424,0.0986392945,-0.387873799,0.262219518,-0.244840592,0.264012754,0.275300771,-0.414991617,-0.5953601,0.276050597,-0.397660613,0.0476908199,-0.0299145393,0.728046179,-0.130223155,0.0137437517,-0.270609051,-0.0902719125,0.0519710705,-0.0440031998,0.475762486,0.271865845,-0.223803744,0.00557443313,0.00943467673,0.160808802,0.174876779,-0.181822002,-0.181240827],[-0.191736639,0.224122033,-0.340807229,0.170631662,-0.221441254,0.39192751,-0.115049988,0.427533448,-0.326256156,-0.20575501,0.325430393,0.544157565,-0.38515231,0.605894744,0.20171544,0.0962772667,-0.958619535,0.0787736326,-0.0671330765,0.0231556576,-0.385769278,-0.0659757257,-0.311708599,-0.397750825,-0.172065467,0.32456544,0.165137738,-0.216838315,-0.12749961,-0.0651246086,0.238900647,0.168029442],[0.0734300911,0.173470616,0.208127841,0.00523894047,-0.132562712,0.0841600746,-0.00569920661,0.00288886018,0.28169933,-0.18284148,0.0802125558,0.0140182981,-0.0776119232,0.111550637,-0.39027372,0.0914522782,0.014012659,-0.0105821453,0.0598899685,-0.176642984,-0.342643678,-0.0868482143,-0.0159745887,0.130771846,-0.105779067,0.0870113224,0.00603457401,0.0607512854,-0.372015744,-0.152977541,-0.0738606676,0.145570397],[0.452921748,-0.355081946,0.116408393,-0.415908545,0.237410635,-0.141651198,-0.364926815,-0.0974302143,-0.424551785,0.379602939,-0.219341636,0.0390236638,0.00818153471,0.190363377,0.218118206,-0.481949776,-0.109380327,-0.355237007,0.417598903,0.35240069,0.341016352,0.472046882,0.356648266,0.307513237,0.37640357,-0.330875814,-0.417062968,-0.31414935,0.318158805,0.34633258,-0.546782553,-0.267408043],[-0.0153531218,-0.138385728,0.0712037385,-0.111071795,0.5095191,-0.0195727646,0.187648758,-0.170181558,-0.0344670638,0.187541828,-0.311685711,-0.127738357,-0.0418535732,-0.326460421,-0.163208425,0.309762239,0.131048799,-0.126112834,-0.154325202,0.0109239528,0.217656747,0.219697282,0.169470489,-0.0903077871,0.0881525427,0.243674606,0.0107438872,0.297724545,0.248350337,-0.00254858215,0.376971692,-0.199285686],[0.260812938,0.033045616,0.323283851,-0.0542179234,0.279355556,0.161696747,-0.257950544,-0.0316630974,0.137339041,0.212676212,0.135210052,-0.258872837,0.350443363,-0.440555573,-0.460949719,-0.129778743,0.222611159,-0.0932715088,0.0992029905,0.00852208957,-0.137189269,-0.237762064,0.382383615,0.425246894,0.363301158,-0.351572752,-0.101519741,0.132033095,0.181734726,0.0120148212,-0.0553137101,-0.367099196],[0.26950267,0.0683524087,0.256255627,-0.0630534366,0.356293321,-0.0512584932,-0.178087518,0.0482262969,0.125595108,0.0727552176,0.16900894,-0.208225086,0.383423567,-0.408693254,-0.290166408,-0.229703635,0.149642482,-0.190143481,0.0940397009,-0.047404822,-0.0504622161,-0.112824909,0.259204119,0.336263537,0.345460832,-0.403683215,-0.0529789329,0.138687894,0.177570134,0.0582046583,-0.115432262,-0.410478175],[0.082720682,0.0378666893,-0.0672952309,0.0872878432,0.113794826,-0.104903199,-0.145739689,0.0367279872,-0.0487872548,-0.0701828375,-0.00206694007,-0.00519217551,-0.106222212,-0.163640842,0.0895531699,-0.107282735,0.0336787924,-0.0609120391,-0.0164248552,0.0770108402,0.0336613804,0.125625923,0.111526512,-0.0315619633,0.235085711,0.140671581,-0.125058278,0.0919919759,-0.0895357057,-0.015178157,0.032905478,-0.0954861864],[-0.0366590284,-0.321293056,0.0525995456,-0.10580451,0.0362135321,-0.443771005,-0.904494047,-0.157130197,0.532094002,0.130803972,0.0956394598,-0.269725144,-0.0960519686,-0.230530828,-0.0939117372,-1.14966357,-0.197621197,-0.336812556,0.142658249,-0.205391377,0.0168346725,0.345753551,0.489634216,-0.127522111,0.397837698,-0.605828226,-0.716136336,-0.227814451,0.0706961825,0.565051556,-0.129582882,0.11979939],[-0.0142289074,0.110307254,-0.16701664,-0.00175561826,0.0292681344,0.169066608,-0.0144587914,0.00538049638,-0.123317085,0.112445109,0.0598551519,-0.120481625,0.0355590321,0.000710613385,-0.0472998507,0.0901740715,-0.109134279,-0.0665620267,0.0950406119,-0.151610926,-0.039194949,0.0304192565,0.0920003504,-0.0527912043,-0.114735924,0.0483493321,0.1357245,0.209270045,-0.165515006,0.0433756113,-0.00782624073,0.141427517],[-0.159175023,0.313165128,0.0262434743,0.272327244,-0.159197778,0.225904286,0.270520329,0.115597725,0.210146785,-0.175378919,-0.0833557844,0.098737061,-0.151590914,-0.027192954,-0.27518326,0.0548155867,0.0176766608,0.329201251,-0.161304787,-0.318171918,-0.448046446,0.144984439,-0.306517154,-0.142290831,-0.085990116,0.0212869663,0.336686313,0.460413784,-0.315230131,-0.0332992189,0.348370045,0.229455203],[-0.359664768,-0.207716674,-0.207774431,0.0558961183,0.174638301,-0.0288119614,-0.155375853,-0.161471352,0.206333458,-0.0275634862,0.113244399,-0.105107374,-0.171801537,-0.0780451074,0.0526040941,0.112447239,0.0244109966,0.00908428617,0.00986944139,-0.0798128173,-0.220413536,-0.0651322529,-0.00814746507,0.0212436244,0.235017523,-0.107394978,-0.108318433,-0.179069459,0.173091739,-0.0497627258,-0.147305205,-0.190236628],[-0.0680203959,-0.182084814,-0.413305551,0.0164943077,-0.328441232,-0.222440377,-0.0947016478,-0.1448621,-0.0148385642,-0.277561009,-0.325272948,0.152341396,-0.138788685,0.0409241021,0.270535201,-0.0814483464,-0.0904195383,-0.105350867,0.0738625303,-0.154200837,0.0911190435,-0.221866399,-0.0923510641,-0.190893471,-0.290141851,-0.184446648,-0.155783802,-0.218646362,-0.11145822,0.0230760574,-0.0352752469,0.119962342],[-0.243113935,0.0748522133,-0.412184864,0.102877364,-0.357378125,0.0522871912,-0.0385706462,0.147675395,-0.247587681,-0.359721124,-0.301682025,-0.1646844,-0.619439244,-0.0946364701,0.270758033,0.0896926299,0.0108857583,0.0523784384,0.0132066347,-0.184530511,-0.205178827,0.0604542904,-0.414219141,-0.225885406,-0.268215477,0.0538590848,0.106594257,0.0236804802,0.182152301,-0.0308667943,0.123078659,0.0730811879],[-0.00632849894,-0.0156238591,-0.048409462,0.0590674132,0.145613909,0.198416308,0.0418091193,-0.0190129653,-0.00753903203,0.068136178,0.0697069913,-0.0616246052,-0.00769443996,0.0269568842,0.0238293689,0.0194022693,-0.026620429,-0.180462033,0.0211055633,0.16656588,0.122604616,-0.0209422,-0.0576173849,-0.0297410004,0.212541163,0.112337321,-0.229621515,-0.184116691,-0.132288605,-0.00834807009,-0.0378545672,0.137731254],[-0.236972898,-0.00914396159,-0.157889396,0.211531878,-0.124206029,0.0826892331,0.0674462244,-0.0838094726,-0.073059082,-0.021465119,-0.214096576,-0.0219995361,-0.0514329821,0.020064719,-0.110001922,0.220933199,0.0151815601,-0.127995059,-0.148559064,0.102729812,0.152240425,-0.0620136596,-0.106500424,-0.104431875,-0.146678358,-0.0253228042,-0.02670075,-0.0154792089,-0.218797103,-0.198363915,-0.0574345291,-0.0298126806],[-0.194442064,0.0673420057,-0.125919342,0.232603416,-0.250655144,0.138328746,0.313025981,0.221653923,0.409937084,-0.156219244,-0.0271777101,-0.205515891,0.127626851,-0.232581913,-0.118928745,0.0422579199,0.123390704,-0.138954312,-0.309289187,-0.0676296651,-0.255546391,-0.25864315,-0.0880978629,-0.468212873,-0.169284686,0.0395094268,-0.306542009,0.0812261552,-0.460039526,-0.148006663,0.00926438533,-0.0257121436],[-0.140595213,0.0166857596,0.0716448575,0.00292007206,0.0114640212,-0.0151865715,0.235007852,0.069397077,0.0635402575,-0.269511938,0.0765754431,0.249243006,0.0204930734,0.0808867365,-0.0259993989,0.120603725,-0.0410418548,0.165026143,0.0190200862,-0.121335804,-0.105336726,0.158437863,-0.0506471209,-0.104764573,0.0963145643,-0.147610918,0.158930659,0.40227282,0.231438264,0.0406873412,-0.0367529206,0.0565215647],[0.0143080363,-0.00956308562,-0.189958662,0.0191223659,-0.219573736,-0.0949364826,0.0773534179,0.0522274561,-0.0780304298,-0.316797137,-0.225869238,-0.197186455,-0.352902621,-0.0208578371,0.048627831,-0.146701589,-0.163930118,-0.0898644701,0.128865138,-0.0759277865,0.160670772,-0.407285154,-0.136333659,-0.244682878,-0.394728869,-0.339743197,-0.0585405752,0.00953074731,-0.28661418,-0.0466096438,-0.0823207349,0.0817389265],[-0.376745611,0.0508047417,-0.295713007,0.0522618704,-0.12644963,0.111971334,-0.117298692,0.20034954,-0.220100224,-0.487485975,-0.208311737,-0.29461056,-0.564572453,-0.14882125,0.207895994,0.234457001,0.0366226509,0.163649306,-0.00379980844,-0.105613023,-0.160373986,0.125752002,-0.285934865,-0.490167141,-0.27008298,0.257756889,-0.104379177,-0.0204198994,0.115637146,-0.161104858,0.0739792958,-0.1039574],[0.0657012239,-0.0347051583,0.0714479908,-0.0714135841,0.145814508,-0.165069684,0.0373822525,-0.00722780684,-0.1998633,-0.0808218345,0.0397753157,0.0990972966,-0.060521286,0.0843899772,-0.216116965,-0.112781152,0.0352431461,-0.0357030742,-0.0907213315,-0.0245612785,0.0895788223,0.059174329,-0.0104817636,0.174842104,0.0880773291,-0.0829530135,0.102722146,-0.0503828302,0.0441355295,-0.00186301721,0.160369575,0.0810454637],[0.0798026696,0.0502821207,-0.0306520965,0.117989995,0.053187374,0.265818834,0.189273655,0.0771416351,-0.0025011336,-0.0293382872,-0.0598527081,0.0950598717,-0.0891290754,0.263056517,0.0561521649,0.123943292,-0.297100127,-0.0967337489,-0.00737872813,0.0860980153,0.454637468,-0.0444320031,0.00277614803,-0.1101515,0.325780421,-0.0921331868,0.0064205192,0.440921456,0.0439524837,-0.302839398,0.0428719409,0.278107017],[-0.030573532,-0.109459907,-0.0532357693,-0.280673981,0.352923393,0.185691372,0.0208497029,-0.200833246,0.342584521,-0.164158195,-0.0715705827,0.0367472209,-0.219243079,0.205468163,0.017430447,-0.166523814,-0.294335723,-0.243926466,-0.119634129,-0.100030713,-0.111088999,-0.505610168,-0.0170206185,-0.0746289343,0.216539204,0.323954374,-0.120708637,-0.0489706211,-0.049387645,-0.36957556,-0.187592626,-0.122477293],[-0.339634597,0.274839014,-0.0310936123,-0.0112599283,0.0436689369,-0.0449850336,-0.0212474577,-0.0764377043,0.17942746,-0.121667974,-0.283604443,0.0917617977,0.237347513,-0.2910797,0.089715533,0.263935298,0.025322983,0.105953395,0.079840675,0.0933085456,0.0191138741,0.00303759961,-0.128304094,-0.11021173,-0.384721875,0.0985945091,0.211595356,0.16126062,0.221717715,-0.0130707612,0.0830410942,0.0358327031],[-0.39586696,0.179024518,-0.20820345,0.000599362073,-0.145662397,-0.119809516,-0.177924201,-0.0029612158,-0.0211902093,-0.297549307,-0.0549461469,-0.148514271,-0.761100948,-0.223207682,0.0143266125,-0.260587394,0.088455528,0.0502625182,-0.012021618,-0.354439586,-0.118906848,-0.138083979,-0.464682907,-0.276712745,-0.263361096,-0.156957448,0.0707627535,0.130498558,0.0782703906,0.151246339,0.0995051861,0.378908813],[-0.124300838,-0.167650372,-0.221262783,0.20132865,-0.330450684,0.0378144905,-0.0218520258,0.0400568619,-0.0355644599,-0.453990161,-0.162005231,-0.0274000913,-0.0102049112,0.146224439,0.238657936,-0.0214110687,-0.104805164,-0.0519067496,-0.0235671401,0.31020087,-0.0989185348,-0.168854117,-0.106462091,-0.295593858,-0.405991971,0.104152977,0.0235959608,0.245981798,-0.228550389,-0.338100731,-0.196126238,-0.0810909346],[0.144576162,0.0278606042,-0.0289232675,-0.0485410579,-0.191805229,-0.0840901807,0.314189434,0.190757111,-0.0373756103,-0.0944641456,0.115345605,0.155299485,-0.248759985,0.0184936933,0.0226599313,-0.0260993186,0.0647275001,0.0623266622,-0.0602636337,0.00475350535,-0.312718868,0.121455155,0.0268935729,0.0885926038,0.0236062147,-0.293879271,0.161105916,0.387036741,-0.107683033,0.0126514249,0.0782535374,0.132405728],[-0.0682685077,-0.415818542,0.389102846,-0.259343863,0.0273242909,-0.0264868457,-0.156669363,-0.619197786,0.050247293,-0.447686344,0.207441106,0.111917153,-0.267607808,-0.0850940123,-0.213326797,0.130611524,0.0911436155,0.496316314,0.855816722,0.27611801,0.613381624,-0.0927568972,0.603960395,-0.813573897,-0.21125555,-0.0802954137,-0.391503304,0.250766605,-0.0926042497,-0.108013824,-0.249925032,0.266355544],[0.151830092,-0.183098659,0.371843398,-0.0442533568,0.172258839,-0.0832323283,-0.0813404322,-0.0780530795,0.09452454,0.168894082,0.0813590065,-0.132592723,0.328689337,-0.0716616362,-0.396992028,-0.0195265673,0.213789791,-0.149135008,0.399805963,-0.0717433915,0.303819269,0.0582275055,0.289878309,-0.157063708,0.134442747,-0.290727735,-0.323050201,0.158299819,0.0370904692,-0.0683998019,0.0236863941,0.0275010616],[-0.0828128979,-0.0979115963,0.074850142,2.66001734e-05,-0.0541526414,0.0183149874,0.00222446956,-0.230187073,0.0145532852,-0.0793716609,0.1666774,0.0622230023,-0.0429881848,-0.153945178,-0.064492777,0.0353394598,0.163692862,0.0520392358,0.0647402331,-0.32737115,-0.197807401,-0.0486574583,0.0126101412,0.0994862318,0.0190956332,-0.0563391,-0.0685641691,0.128520012,0.0907335952,-0.0951536447,-0.0537803024,0.161756694],[-0.0156855248,-0.177322522,-0.00145761843,0.064213261,0.0815113559,0.0142393028,0.0619200431,-0.0781518966,-0.0178581644,-0.0282401275,0.0186485089,0.0358677916,-0.00135122635,0.0622376129,0.0289565306,0.00269494276,0.041014567,-0.152044117,0.230541676,0.405519724,0.264000803,-0.0136414375,0.0809771344,-0.132541686,-0.0239122026,0.0324728414,-0.109124459,0.0824480355,-0.0516854301,0.088617675,0.0641022101,-0.0356920846],[0.0677924603,-0.108488202,0.0375113823,-0.135960743,-0.0319601074,-0.101656005,-0.0327580534,0.000199605318,-0.0489458404,0.00608157925,-0.115276963,0.0513316579,-0.0924428031,-0.11315351,-0.000796810142,-0.118308149,0.0522701889,0.107407264,0.0723416731,-0.0631165802,0.00216574478,0.0638153106,-0.211319804,0.0344604589,-0.0793668628,0.0906731561,-0.0535861328,0.112572685,-0.215140522,-0.0519097485,-0.10382165,0.0821840614],[-0.0867350399,-0.117881306,0.0567540415,0.0400978178,0.0881517008,-0.00924598705,0.0428747609,-0.00113033666,-0.000390238652,-0.0404579118,0.0747960135,-0.040394105,0.123780437,0.0941680595,0.0295821354,0.0751206428,-0.0300470814,-0.0813511461,0.0121672051,0.0711915866,0.234965757,-0.00926732644,0.150156066,-0.0382317938,0.0455671437,0.0522636399,-0.0874385536,-0.162947834,0.0047358484,0.0172384083,-0.0823947117,-0.13972038],[0.136595026,-0.00960942265,0.15012069,0.03661336,0.0742521808,0.0487647317,0.0170441549,0.0297959447,0.0825673193,0.179186627,-0.0549064949,-0.00823152903,0.0104080746,-0.0104703158,0.00670111971,-0.0658161789,-0.0715594143,0.0569586381,-0.133681238,0.0835342854,0.00189611746,0.118022218,-0.0365052558,-0.155239835,-0.0201935675,-0.0383216403,0.0343010984,0.0715851188,-0.0861268789,-0.116743781,0.0262085069,0.0943380669],[0.0701640546,-0.0922788605,-0.191377193,0.0690333545,-0.0458186604,0.000444656675,0.00111794972,0.210265741,-0.00360330241,-0.148592949,-0.0330583379,-0.0267737899,-0.0147197265,-0.0689677969,0.0918760374,-0.139308318,0.0033778979,-0.160088256,-0.0619255006,0.0431238227,-0.124824837,-0.192908078,0.118149415,-0.0143334446,-0.154743522,0.0416446105,0.0571650192,-0.117121041,0.17533572,-0.130801693,-0.052474197,-0.0876812413],[0.268979937,-0.0459870212,-0.0289240032,-0.114645079,0.0979573429,-0.082820192,-0.0475713983,-0.143670604,-0.0561196692,0.251408368,0.160501808,-0.038528122,0.206175983,-0.173197657,-0.0412702896,-0.333739549,0.241135344,0.0270730015,0.0443171971,-0.129115149,0.155726358,-0.036723759,0.0749919638,0.141474992,0.18490468,-0.33584249,-0.0403291471,0.169710353,-0.162945345,0.139159754,-0.190667495,-0.339707047],[0.270017147,-0.0839739963,-0.124981508,-0.0997048095,0.0296155605,0.107861735,-0.136402786,-0.116898276,-0.00267643994,0.373480707,0.105542123,-0.182485372,0.301475525,-0.0931657851,-0.0580185503,-0.328772336,0.235121369,-0.0979362428,0.0746483877,-0.121917404,-0.0236155242,-0.0253964085,0.247695357,0.0334992968,0.258970082,-0.286382437,-0.0620755851,0.093938902,-0.108892947,0.196184829,-0.0780496076,-0.32647562],[0.185691282,0.150054485,0.359602749,0.0653598532,0.0637272671,0.0773828924,0.107825622,0.00834596436,-0.206559449,-0.13688916,0.0980861261,-0.159439266,-0.0443205051,-0.12074811,0.021359846,0.0174137577,-0.0488811992,-0.196023613,0.0445656441,0.0685906559,-0.0786868483,-0.157986701,-0.0123076215,0.101229548,0.0921268091,-0.152984113,0.0154802967,0.0357263535,0.0738257095,-0.0142928604,-0.140947714,0.100990757],[-0.0978904739,0.0706943721,-0.0423102193,0.252470702,-0.0846972093,-0.0296682026,-0.1582288,-0.0942725018,-0.146710962,0.00521670748,0.0256460905,0.0803503692,-0.0429575481,0.183611125,0.0497553013,0.128744766,-0.251631081,-0.0492661968,-0.232824713,-0.1624109,-0.0305573419,-0.111794867,-0.194844753,-0.151754558,-0.251190633,0.0546733961,-0.0669421777,-0.131004617,-0.175677091,0.00348375412,0.107016638,0.179215819],[0.0206871089,-0.303163379,0.000819434295,0.527816594,0.212948278,0.0173809286,0.253451884,0.19930692,0.234962597,-0.0783402398,0.111019664,0.0226135254,0.103536099,0.0491135418,0.152100727,-0.0875190124,0.241938666,-0.0568926483,-0.124034673,0.049356252,0.109041132,-0.0199173912,-0.000153892208,-0.123690628,0.282941908,-0.197840437,-0.320610225,-0.0956286117,0.113653436,-0.0194440894,-0.0758206397,0.283562094],[-0.26049456,0.0780970678,-0.0716091394,0.265830606,-0.389209986,0.0780861452,0.380304724,0.0568449385,0.312056959,0.0781587213,-0.0891154334,0.145019025,0.0520337634,-0.236396238,-0.212455839,0.081397891,0.274904817,-0.00812313892,-0.0563503504,0.0512397699,0.143598855,0.775461793,-0.123769693,-0.103246421,-0.137191102,-0.0435983576,-0.0764174312,0.534716189,-0.0920298919,-0.00214127242,0.0244695414,0.191707134],[-0.113744803,0.15984571,-0.160260439,0.192707181,-0.0233050212,0.120170459,-0.0351403691,-0.0202894527,-0.151522949,-0.136547521,-0.232119322,-0.0281503368,-0.109112248,-0.102089576,0.030642027,-0.136536121,0.175427496,-0.03373551,-0.0832556486,-0.08187107,-0.130675375,0.0332410894,-0.239285126,0.132533148,-0.0329061821,0.0629133284,0.205498159,0.0140465833,-0.0931820124,0.106992967,-0.0603529885,-0.107964374],[0.111919314,-0.175740749,0.137989238,-0.293528795,-0.0710156411,-0.226288527,0.158541426,-0.0486796275,0.123275541,-0.012044712,0.107670099,0.347243667,-0.0775667801,0.117633834,0.027454691,-0.114759333,0.0484641232,0.00200342759,0.164355606,-0.140931964,-0.054149054,0.143719599,0.00947022252,-0.13946338,0.00105190603,-0.384621471,-0.040116109,0.00372924632,-0.0654137135,-0.0270582493,0.0536024533,0.193062708],[-0.51172936,-0.142237246,-0.357589364,0.213762373,-0.375563502,0.326316714,-0.148092225,-0.0842295289,-0.0348476283,-0.573914886,0.208128586,-0.02375165,-0.432181299,-0.00436206488,0.138769984,-0.133025602,-0.257959425,0.351189256,-0.219148219,-0.0356754251,-0.197322249,0.0521741286,-0.478126258,-0.463800848,-0.457810193,0.232904211,-0.00279300683,0.0507904552,-0.25720799,-0.15669556,0.0377661213,-0.025268387],[-0.227967396,0.093372874,-0.194474965,0.0743197277,-0.252157241,-0.250484109,0.0636027604,-0.135568455,-0.213471606,-0.249603927,-0.509713769,-0.0238430481,-0.529065609,0.122270621,0.120003462,-0.246871561,0.17223984,-0.110144936,0.208672747,-0.0590641908,0.0873233005,-0.00441745808,-0.210875958,-0.0815367475,0.0115857348,-0.207153678,0.148694679,0.0212251022,0.0586276166,0.095381856,-0.10070014,0.141507372],[0.236679599,0.0472230539,0.0803494304,0.0993997902,-0.16055277,0.230674908,0.246424079,0.318548292,0.26538983,-0.0778129473,-0.0329474434,0.192685306,-0.0845891908,0.396129012,-0.358879626,0.0594139881,0.0324608535,0.281553864,0.23987335,0.0362364538,-0.220361605,-0.00392224314,0.0178416725,0.177788749,0.288651526,-0.214703381,0.0272278357,0.475164771,0.343688726,0.402635217,0.254243046,0.110567078],[0.253358036,0.141820461,-0.117801301,-0.275928378,0.0627159178,0.144795209,-0.145885348,-0.0125467246,0.0528577119,0.137504816,-0.0314071998,0.11567279,-0.154137269,0.46327126,0.126052782,-0.0929711908,-0.204216555,0.151063204,-0.100778438,0.0446263365,0.0790857375,-0.252498537,0.0175353177,0.100317962,0.14920646,0.138034806,0.0438495241,0.0460942835,-0.108042404,-0.21515514,-0.151316479,-0.10686601],[-0.0405938216,0.141849935,0.435273528,-0.088033177,-0.0394012742,-0.0221335981,0.406994998,0.494356662,0.0814661533,0.0526679158,0.194048688,0.0301187094,-0.144671842,-0.030860398,0.218031853,0.174006581,-0.0453675799,-0.534802437,1.47454143,0.549321651,-0.206217453,-0.0644767582,-0.295680135,1.05375743,-0.20943284,0.00514777377,0.176114097,-0.258888125,0.0180524774,0.284631222,-0.117264055,-0.147377953],[0.00307886116,0.146610036,-0.183165044,0.568807125,-0.0979395062,-0.0317498371,-0.0642250404,-0.0419986248,-0.00785446167,-0.064808093,-0.119914792,0.0319205709,0.117778495,0.0369636044,0.165118828,0.003296179,-0.0564879254,0.126751855,0.0186933447,-0.127754226,-0.149355277,0.180555344,0.076316148,0.083002083,-0.157075748,0.0228673723,-0.21934171,0.0056756353,0.0324684493,-0.163624838,-0.0886911899,0.412558138],[0.0686277822,-0.0993007496,-0.329907745,-0.0419871472,0.0117800692,0.019461181,-0.0740513429,-0.0207495876,0.169229344,-0.0831639022,-0.0325438865,-0.34495464,0.0816422179,-0.109618336,-0.0379436798,0.0888273194,-0.192443058,-0.0759378746,0.00618721917,0.0196606256,-0.183217615,0.132609576,-0.00448401412,-0.0447368734,-0.0271345712,-0.116091393,0.0125836693,0.158860311,0.0572535582,-0.122256406,0.0776730329,-0.223159283],[-0.0984279439,-0.102062322,-0.0239735898,-0.120998301,-0.267883658,0.353827387,0.0879936218,-0.021691218,0.107749142,0.103276119,-0.171627998,-0.358872145,-0.322555929,-0.0842915177,-0.0405962393,0.156167865,-0.0372334532,-0.324202508,-0.144747511,-0.0678939819,0.185859054,0.0523531027,0.0257846657,0.0340955816,-0.174601659,0.519459784,-0.0564839207,-0.243922561,0.0857751667,0.207834572,-0.051577583,-0.113512263],[-0.0107426988,0.179939389,-0.228016421,0.102133423,-0.207050949,-0.0565113053,-0.207744613,0.122706436,-0.0352991521,-0.155374274,-0.00982838776,0.518442452,-0.318886369,0.677687943,-0.262041569,0.222853318,-0.176283941,0.383949012,-0.314853013,0.0578033514,-0.0629080832,0.0377053171,-0.208818465,-0.037409056,0.0833800137,0.521496475,0.0229671746,0.0316481255,-0.348126203,-0.301761657,0.262515396,-0.0464707017],[-0.0370434262,0.0486275665,-0.143998682,0.147123903,0.0802273154,-0.107790835,0.0542310476,-0.0486214608,0.209633276,-0.0814620927,-0.166933015,-0.0258173887,-0.0124989534,-0.0570994057,0.00588379754,-0.128897056,-0.0973965824,-0.0171879195,-0.0480207317,-0.118418865,0.0250174571,-0.0665428489,-0.0536415689,0.106764734,-0.20092392,0.0273774695,0.083675921,0.0856533349,-0.0147623206,0.0110728145,-0.0293674152,-0.0272470228],[0.159467086,-0.0198140666,-0.0686158612,-0.00631718338,0.121534102,0.0145045193,-0.0696638301,0.0632574111,0.16341345,0.149771273,0.0239610057,-0.0515454262,-0.056451153,0.015224522,-0.252978951,0.00894485135,0.190073133,-0.244273007,0.0907975137,-0.319405824,-0.187617093,-0.164324045,-0.0355629995,0.0890161917,-0.179935306,-0.127460703,-0.00802204665,0.0720751211,-0.00406612689,-0.0557330884,-0.121140204,-0.104090631],[0.0477258377,0.208239824,-0.283704549,-0.0257729013,-0.0927384347,0.0701923966,0.0155226663,0.0261466336,0.181273177,-0.134090722,-0.13671875,0.0159832519,-0.00204181019,-0.104389571,-0.0567965321,0.0364322923,0.115273409,-0.102669179,0.0716949627,-0.123757206,-0.0992767885,-0.076360777,0.118959405,0.207397789,-0.0450734645,0.184385985,0.0500361621,-0.0608656779,0.0871493444,-0.0510509387,-0.203464404,-0.220014498],[0.280953288,0.0583338998,-0.0434269756,-0.0701780394,-0.051395189,0.132164061,-0.179205805,-0.020096926,-0.143012911,0.222784564,0.0889197066,-0.0271471068,0.0219146609,0.145788893,-0.122324221,-0.0859324262,-0.171995923,-0.0210377984,0.0859748274,-0.34826389,0.0684644431,0.116848409,-0.128563941,0.298143357,-0.0540389605,-0.335319549,-0.176911503,-0.0869829878,0.0617213845,0.265048385,-0.102759913,0.25964269],[0.224653468,-0.00354156829,0.089968279,0.0633668751,0.0958467871,-0.0082933791,0.244336382,-0.0718391314,0.150130123,-0.0414616689,-0.154804066,0.0800905824,0.0731574818,0.159457743,-0.18504703,-0.0269483607,-0.183761001,-0.0230433065,-0.0151196904,-0.142066538,-0.0938911662,-0.0176762138,0.071083717,0.148710474,0.126290783,0.0624104999,-0.128334403,0.122182332,0.00760779483,0.0266092829,0.0118107237,0.170519277],[-0.38919726,0.170159936,-0.0404703841,0.501906812,-0.22491765,0.047697477,0.416377544,0.0384009629,1.39262354,-0.427114606,0.180810481,-0.164879039,-0.0028407448,-0.332819879,-0.0680560693,0.233206108,0.368769139,0.0406982377,-0.261029482,-0.153844893,-0.0508324206,-0.340587497,-0.35467422,-0.30748111,-0.304097503,0.402805328,-0.0915725678,-0.0819773674,-0.369652539,-0.272167981,-0.0316087082,0.421618551],[-0.0303741377,0.182965353,-0.000149504514,-0.00334509742,-0.00820919592,-0.0422163568,0.198048592,0.0987684205,-0.0431736633,-0.0948392823,0.0790258422,-0.0574282967,0.195010081,0.114441752,-0.0075547481,-0.0852246806,-0.00629934296,-0.0700857118,-0.0305902921,-0.322619498,0.0632358044,-0.125946939,-0.0860610381,-0.0144865857,0.111941032,-0.149091169,-0.028020164,0.124118,-0.0998784304,0.0630228221,0.030232871,0.0586453006],[0.106397204,-0.197402745,-0.172807261,-0.0704517066,-0.056707155,0.0838080645,-0.313209832,-0.0946650952,-0.175926626,0.0546406396,0.103084013,0.15684934,0.0671666861,0.152228594,-0.0302107763,-0.170322061,-0.220805019,0.173989892,0.1895172,-0.144606277,-0.0480602868,-0.128893673,-0.061535053,0.206646174,0.00195142208,-0.0185878724,0.205130056,0.0700393692,-0.0979836807,0.37438938,-0.146937698,0.203078419],[-0.0356085151,-0.0457699038,-0.0767555535,0.00983770192,0.0771930218,0.0369686857,0.368342817,-0.0035084174,0.496935129,0.0627715513,0.0685945749,0.0854257196,0.0775374994,-0.133112431,0.113391623,0.181281313,0.167688355,0.257754356,-0.0793015957,-0.0132345166,0.0480799414,-0.607892156,0.0557931848,-0.123968892,-0.280499667,0.125536308,-0.0902326033,-0.208332166,-0.336227238,-0.238571301,-0.151595518,-0.0130035784],[-0.0296008065,-0.187251523,0.303604066,0.290299803,0.266211212,-0.373437285,0.134468928,0.178774819,0.248103976,-0.0962231383,-0.182729974,0.0259610415,0.123353511,0.0269744284,-0.256076097,-0.0976016223,-0.187836736,-0.0314990357,0.00191671913,0.182988733,0.0373968892,-0.00758364098,0.246755391,-0.215886861,0.157452285,-0.307864696,-0.403650105,0.152456209,-0.0725066662,-0.0510197766,0.0169586595,0.371407956],[0.0114724841,0.0300153363,-0.165630057,-0.174138933,-0.152421966,-0.224399984,0.0940729603,-0.0970415026,-0.0818882659,-0.143458143,0.0833103135,-0.206256703,-0.191570655,-0.134538889,-0.0855512097,0.202145815,0.172238871,-0.0239589829,0.139341131,0.100281328,0.0979031995,0.301529765,0.268973857,0.148625836,-0.184782356,0.0120065073,0.141272426,-0.0320758335,-0.0764403716,0.251377881,-0.0198496878,-0.0932369977],[0.0573532172,-0.052069515,0.0146333994,0.014806292,0.0854616538,0.14636068,-0.124104306,0.0473765507,-0.0883844569,0.131307274,0.245242402,-0.159936309,0.206412256,-0.413686544,-0.0933008343,-0.0475987382,-0.0664397031,-0.0665113851,0.026521273,-0.0800372809,-0.0166337453,0.0262154788,0.0284676272,-0.0679747686,0.196732759,0.0213344451,-0.221277639,0.00601138081,-0.062348783,0.285728961,-0.0205166042,-0.339169592],[0.126398057,-0.187149361,-0.189060032,-0.266041309,0.0797101334,-0.204294086,-0.221723706,-0.209760532,-0.134674102,-0.0629976019,-0.0517874546,0.00130586769,0.145179406,0.09257254,0.167603835,-0.193288147,-0.16896452,-0.11319875,0.0367007554,-0.0411645956,-0.190815642,0.0635121241,0.163147792,0.144091964,0.0952792764,-0.106550239,-0.472059697,-0.0719124079,-0.154726952,0.211586893,-0.117690764,-0.0251824521],[0.21121408,0.0736328289,0.235022292,0.105933867,0.451605916,0.0841033384,0.17229788,0.143634945,-0.460399508,-0.171141252,0.184715942,-0.210811093,0.000442048564,0.100261986,-0.104503341,0.154604137,0.1196675,0.262143433,-0.0690270215,0.0122102182,0.568619072,-0.244409159,-0.102515288,0.159243867,0.117016889,-0.291612446,0.292644829,0.263480246,-0.0301537756,-0.573839486,0.0636669844,0.0286123287],[0.189428911,0.168050319,0.0329990536,0.235574275,-0.114437729,0.0733702257,-0.02355358,0.137137532,-0.139043376,0.0594446994,0.213850066,-0.0438422859,0.00730051706,0.0623151548,-0.52174747,0.271476746,-0.0800681338,0.411207765,-0.00801163539,-0.202788025,-0.159998417,0.0496616103,0.0303707831,0.131715596,0.0998554677,-0.0834440663,0.185076281,0.0730874315,-0.0412401035,0.116696477,0.503509343,-0.0371975899],[0.172799438,0.168281674,0.162669972,-0.0398747995,0.0196570661,-0.317833245,-0.420568734,-0.160023347,-0.109784298,-0.0744085684,0.0866415873,-0.445704758,0.281834424,-0.14540638,-0.0676500201,-0.380961001,0.0618795417,-0.19707337,0.365191102,0.018232733,0.0156552549,-0.183085755,0.166737184,0.0866490155,0.252811641,-0.764689147,-0.0136868758,-0.0504182018,0.127049819,0.120866545,-0.121015407,0.103800856],[0.13163209,-0.225581273,0.0487820245,-0.199992672,0.0512826927,-0.829051375,0.0750017613,-0.605378807,0.363004923,-0.23527126,-0.078779459,-0.0628257245,-0.166511551,-0.32074526,-0.218082219,0.0142268017,-0.162639424,-0.354779065,-0.0173803028,0.270907819,0.00742883189,0.486977398,0.19416517,-0.0239623077,0.104825146,0.132386416,-0.568738222,-0.0956469998,0.0909748301,0.0859819204,-0.266684651,0.161232799],[-0.0117531912,0.118593842,-0.128818452,0.246180922,-0.0531506613,-0.0408928394,0.17769748,-0.00296326308,-0.0615248494,-0.0608510263,-0.0852982998,-0.180429056,0.193239734,-0.249739453,-0.14470765,0.0107107572,0.00557558239,-0.0886658505,-0.117410414,0.00477089966,-0.180002853,0.193628505,-0.0990088806,-0.203361183,0.0661001354,0.168334603,0.0964133665,0.172373787,-0.175278828,0.105936497,0.0483491607,0.0317862071],[0.0799287409,0.189620003,0.081972532,0.00636718189,-0.160073414,-0.0727814585,0.078042604,-0.0295055155,-0.209526241,-0.126081541,-0.0653237328,-0.102205329,0.0937840194,0.093535766,-0.127159625,0.0048897611,0.0185483098,-0.0403210074,-0.0661157146,-0.00788292103,0.0327787101,0.181912646,-0.223279923,0.136974007,-0.161193565,0.0974830166,0.311829984,-0.0488302149,-0.166709796,0.050111033,0.0455276333,0.00562366983],[0.0526943281,-0.0525041111,0.0332344063,0.0584478676,-0.00635548029,0.0150976982,0.290814519,0.13281706,-0.102462657,0.0842370093,-0.026049247,-0.370252222,-0.144778371,0.152516782,-0.0902047306,-0.0249342825,-0.0646582469,0.0641520992,-0.0986669585,-0.052853398,0.399810046,0.00250336016,0.0706740022,0.0475722291,0.0821759775,-0.105644628,0.100160867,0.121140502,0.32722345,0.186272681,-0.0816781446,-0.180159763],[-0.174751997,-0.0261141211,-0.0892318562,0.0621314831,-0.0359427929,-0.173296303,0.217234537,0.217551425,0.102878511,-0.411219925,0.155528665,-0.276980489,0.0113051655,-0.0885343328,-0.00281039067,0.0479960553,-0.132404953,-0.173406407,-0.201826841,-0.131570876,0.0403316654,-0.18665348,-0.322431773,-0.113282993,0.0235371962,0.00535205286,0.156276911,0.119088538,-0.285061121,-0.00624657422,0.217403039,-0.156602859],[0.181333944,-0.209728718,-0.0639452562,0.0601701178,0.0139203891,0.0166378133,-0.0338628851,-0.130510643,0.189535752,0.0678488463,0.103254445,0.0485093221,0.0548933148,0.187074736,-0.0954856426,-0.225084811,-0.0448757298,-0.203062773,0.0824241787,-0.00308512757,0.034495011,-0.0829686821,-0.0114119425,-0.0253429301,-0.0368410759,-0.0543356426,-0.29772082,-0.192738771,-0.0836947337,-0.048435472,-0.110928118,0.115943812],[-0.177148551,0.532633424,-0.0140848598,0.0525608249,-0.237243906,0.0729143918,0.217706859,0.221282333,0.0557485297,-0.211532876,0.135675952,-0.182399601,0.214418992,-0.0883828178,-0.0431559458,0.108830206,-0.0561388209,-0.0293823704,-0.09773314,-0.423149645,-0.220497057,-0.247260571,-0.228273913,-0.000315423153,-0.187375978,0.0366698466,0.13064535,-0.0682353452,-0.0443771929,-0.0756800175,0.306192011,0.274557054],[-0.0758096129,0.0251172874,-0.0987750143,-0.0600514151,-0.272640854,0.200713009,-0.0896231011,-0.126551151,-0.2791242,-0.207116514,0.267317653,0.156104594,-0.21419163,0.0755280033,-0.148337722,-0.064596884,-0.363812357,0.151067987,-0.180985808,0.0920926407,0.0753678307,0.206208885,0.0331804305,0.155947492,-0.174470603,-0.0156435817,-0.0526133105,-0.180277348,-0.147185102,0.16779153,0.120190397,0.163205832],[0.0425706245,-0.104863659,-0.107788064,-0.0981395692,-0.108139172,0.341005832,-0.167536393,-0.105787165,-0.224538371,-0.155373633,0.706179738,0.287891746,-0.189788565,0.102923565,0.0287257712,0.0185892787,-0.442532063,-0.119791187,0.040659178,0.141637966,-0.180194765,-0.151147857,-0.0151562756,-0.0238513891,-0.064134568,-0.0495645888,0.0202778336,-0.167450488,-0.16719307,-0.104557142,-0.111824006,0.162919074],[0.00974198803,0.00459152693,0.159003437,0.0479147471,0.0591962561,0.0264808591,-0.291598439,-0.116615608,-0.172468424,-0.13834922,-0.00756853726,0.370792001,0.197020113,0.0242510233,0.023513196,-0.0159251653,-0.0882182121,-0.0628759339,0.141350999,0.121983603,-0.0200293884,-0.00819363259,0.125494182,0.0482959524,0.0718442276,-0.0103292782,-0.0350978673,0.188909084,-0.141804114,-0.172777534,0.0656052232,0.149804994],[-0.184658945,0.334424555,-0.261051774,0.266289532,-0.126179948,0.463645995,0.25115636,0.26883626,0.128295317,-0.390540838,0.636024594,-0.0952111334,-0.00372952456,-0.106710114,-0.307992011,0.217515364,-0.227084905,0.144062519,-0.250255972,0.0473924652,-0.31277132,-0.289271772,-0.236449465,-0.277594864,-0.127755269,0.263462484,0.338485241,0.182971463,-0.0760293752,-0.295394063,0.528122783,0.431277722],[-0.270160049,0.118137993,-0.199385047,-0.103532933,0.146097779,-0.0119101135,0.164729744,0.206173971,0.208119556,0.0408243835,-0.1629944,0.160940692,0.0525222458,0.273595333,0.0613868684,0.126234487,-0.395083278,0.0410090238,-0.0416287519,0.286452919,-0.0822905675,-0.364831477,0.0491655245,-0.258052468,-0.187361509,0.433914155,0.300274044,0.00683642272,-0.122865431,0.0289547611,0.102808058,0.105735756],[-0.0555405058,0.0490324385,-0.0772208944,-0.189221472,0.201315567,-0.0345255323,0.026281666,-0.112557106,0.207198188,0.246397793,0.0989360586,-0.048309885,-0.311411142,-0.117599353,-0.0866391957,-0.0489805527,0.523071289,-0.0121214269,-0.0700292215,-0.0592954867,-0.222599924,0.299047619,-0.0833005533,-0.239202097,0.0976400152,-0.213505909,-0.211372301,0.23259683,0.0663099661,0.157565758,0.0794523507,0.00265523],[-0.0601833127,-0.202541932,0.0421154834,0.101102479,-0.0185842812,-0.287460804,0.121476367,-0.256380528,0.128883243,-0.0677270815,-0.0736221895,0.113459975,0.00630034972,0.216400728,0.0378153063,0.0264460836,0.100156546,-0.0992011055,-0.0171610396,-0.198447108,0.0352462083,-0.37321505,0.116220519,-0.0481415391,0.0698200911,-0.0342263319,-0.0437328182,-0.325119615,-0.110395819,0.0701760799,-0.201965258,-0.0346890278],[-0.186097264,-0.0635618791,-0.0846850201,0.113464914,-0.0812154412,-0.271798164,0.0901936665,-0.193872869,-0.132885203,0.163199499,-0.2096228,-0.307179511,-0.216663733,-0.0535558835,-0.0410481766,-0.240692869,0.173274577,-0.1837091,-0.138035387,0.11226134,0.0593523271,-0.243792459,0.0283668712,-0.0289946645,-0.087544024,0.0428551361,-0.0872240886,-0.238135472,-0.169337869,-0.091411829,-0.0840042382,-0.147981897],[0.0635767803,0.136202082,0.0524621718,-0.0636701882,0.0306506939,0.00631308323,-0.154104993,-0.163706079,0.0896470621,0.16564469,0.124129228,-0.176201925,0.0526155271,-0.0616529733,-0.0239471979,0.0135619109,-0.0182571355,0.285895556,-0.0955982432,-0.269280761,-0.0809842348,-0.0853279755,-0.113286316,0.0621033087,0.0392559022,0.0311531108,-0.154157132,0.0334936082,0.00516639184,-0.114063524,-0.191098347,0.0936180428],[-0.289748549,0.0719647855,-0.0561546907,-0.0670807362,-0.0985270739,-0.193741471,0.194959998,0.102826789,0.100806668,-0.104945086,-0.406021744,0.234618261,-0.0951970071,0.0661153197,0.0658766106,0.166118667,-0.30046773,0.0392788276,-0.0401790626,-0.108763851,0.0503780767,0.125538245,-0.0475677736,0.113356583,0.184143394,0.332097977,0.119253963,0.148768678,0.100570798,-0.121180929,-0.0350719579,0.0646117255],[-0.347084284,0.121496513,-0.0569066294,-0.122575819,0.154470906,0.193566263,-0.0285619088,0.15878284,-0.161756217,-0.159591153,0.372524738,0.0314290337,-0.0923062786,0.164702043,0.136021674,0.244521424,-0.349981964,0.169565916,-0.408883572,0.0498149432,-0.0251071677,0.0213567801,-0.224646926,-0.111898631,-0.032328546,0.260362834,0.045029141,-0.320137233,-0.20026195,-0.0538682789,0.204341128,0.146930993],[0.229887187,-0.22470507,0.128688276,0.205739781,-0.0580566749,-0.136784926,-0.116016634,0.0531487316,0.179874629,0.114792585,-0.0901593864,-0.0421850756,0.0476027504,-0.0349500328,-0.210494563,-0.108713135,0.346107274,0.087412186,0.185826451,0.0581869893,0.176942259,0.0506512374,0.000920881692,-0.0445154272,0.116943359,0.0487367921,0.0217607338,0.0304933693,0.0492255948,0.16298303,-0.173285231,0.110162251],[-0.14915742,0.0199775621,-0.0297471136,-0.110345028,-0.0134191681,0.0362715721,-0.100233793,0.210364178,-0.213940576,0.00560793048,-0.11152523,0.306853503,-0.0365946293,0.0302811377,0.203730911,-0.17678304,0.0417644754,-0.0571850091,-0.0205931496,0.148472667,0.0815814435,0.283974975,-0.0385298952,0.114994429,0.161065146,0.00155226339,0.0416980982,-0.117793545,-0.110630751,0.03758635,-0.171253577,-0.169723436],[0.286013693,-0.172443822,-0.094921492,-0.204584777,0.120779231,-0.0897317305,-0.0521600954,-0.0469005145,0.276637971,0.119700968,-0.0119208386,-0.19801487,-0.113773525,-0.115161434,-0.112458065,-0.0471458659,0.211438924,-0.181434914,0.049034629,0.0261551421,0.019457737,-0.0993430838,0.0970546454,-0.0418317169,0.14822948,-0.0728904456,-0.236263797,0.0391051695,0.351533771,0.0783375651,-0.180071518,-0.120931581],[-0.0223412514,0.101453893,0.0969814286,0.288458735,-0.0184956267,0.0699814782,-0.298141479,0.216276661,-0.0740618929,0.0954589322,0.149611786,-0.0645059496,0.0664094612,0.0289117005,0.246430874,-0.11145483,-0.097273834,0.154272825,0.199510366,0.0369597636,0.176727951,-0.383853734,-0.176492512,-0.0341357142,-0.430314451,-0.0847456008,0.125520796,-0.0492925495,-0.0946372375,-0.577256262,0.160465389,0.117201403],[-0.133613721,-0.0029928803,0.164203256,0.0720362291,0.0960967764,0.0569864251,0.321303129,-0.0579432137,0.2965267,-0.155559763,0.194761679,-0.0193750933,0.188578457,-0.184993401,-0.144159839,-0.0131195812,0.335817754,-0.117324591,0.0533258431,0.171820641,0.00740623334,0.119504705,0.14969945,0.0610540323,0.179530755,0.0748720393,0.0990358964,0.0678508133,0.289194614,-0.0569785126,-0.135270834,-0.225889087],[-0.0675614923,-0.0796812698,0.257027358,-0.129459143,0.2797589,-0.137663111,-0.260883093,-0.349974543,-0.0340756923,-0.0240350384,0.502827942,0.348720342,0.10241802,-0.450789452,-0.132474035,-0.0434255637,-0.0295316949,-0.0114534013,-0.0230035223,0.135112181,-0.398810297,-0.330964744,0.1903539,0.0384760946,-0.142341733,0.0366559774,-0.365757525,0.0937582776,-0.105344988,0.096635282,0.0363166146,0.0722170472],[0.156315282,0.0074408818,-0.261396945,-0.0788969398,-0.0192498956,-0.0339810699,-0.0377055407,0.145711601,-0.44987154,0.047830075,0.0206173714,0.284727991,-0.174266383,-0.0343112238,0.251101643,0.0826194882,-0.192913249,0.285300404,0.113925427,-0.163214564,0.00592803443,-0.426926076,-0.0374225415,-0.0501421951,-0.0678091198,-0.0374614783,-0.0186489839,-0.24958843,-0.196106061,-0.0222768467,0.144108444,0.308320493],[-0.0295774173,-0.0469467901,-0.153662011,0.0314663276,0.0722675622,-0.0509218536,0.113804609,0.302801251,-0.0594298206,0.00666948128,-0.206559643,0.0679785535,-0.131483644,-0.0106886122,0.193305537,-0.0388970114,0.0813219249,-0.110671669,0.122762024,0.121136777,0.154593423,-0.0137489522,0.115872793,-0.136075094,-0.069392018,0.229255691,0.177655622,-0.171101555,0.00389843388,0.160791948,0.152431265,-0.0909653008],[0.0127207786,0.0386868306,-0.108415194,-0.111819357,0.0546053909,-0.026098242,0.191544086,-0.0654394031,-0.035503827,0.0256302077,0.148631856,0.000577100902,-0.0453765057,-0.119277038,0.187515825,-0.020634884,0.00367093598,0.0489963517,-0.0531520583,-0.175293237,-0.135355845,-0.0567616746,-0.036674533,0.1062987,0.0548314601,0.0547990873,0.0148910014,0.0899227187,-0.0220665447,0.043710243,0.00984849781,-0.142551765],[-0.132853627,-0.319549382,-0.304814816,-0.263624877,0.071019046,0.0743962824,-0.137831211,-0.342650533,-0.0250150748,-0.355893105,-0.429967433,0.0426562503,-0.148582101,-0.022591738,0.0253849123,-0.30733335,0.142971501,-0.051152125,-0.00445145229,0.277812988,0.289655894,0.283106595,-0.178422108,-0.15000385,-0.13498795,-0.163593695,0.0794934183,-0.0942033008,0.0531566478,0.178613618,0.203366056,-0.409275293],[-0.133442402,-0.0466613546,-0.238298714,-0.157213554,-0.243077561,-0.121864021,-0.0777645707,-0.48973152,-0.221227929,-0.211620256,-0.561307132,-0.121955186,-0.165244982,0.0251865741,0.172487542,0.0571832173,-0.0411543809,0.053240139,-0.0504430123,0.0289356168,0.291785002,0.278209776,-0.329377294,0.101513676,-0.312704504,0.25011149,0.035675168,-0.0345085226,0.0160067435,-0.00633615721,-0.16035226,-0.18579568],[-0.0224610195,0.276218295,-0.133779243,0.30562982,-0.137198135,0.257533997,-0.150678515,-0.0201830212,-0.0939190835,-0.110643931,0.0333967321,-0.130388662,0.10219688,-0.104598597,0.163090125,0.221733749,-0.14234373,-0.123049892,0.0364363603,0.0339613855,0.248728245,-0.117040053,-0.0459400229,0.070621036,-0.396862268,0.0603919923,0.24947615,0.0794684142,0.07682506,-0.0290639754,0.161404595,0.0195252635],[0.138950229,-0.308305144,-0.0862092599,-0.289233863,-0.028772654,-0.301004678,-0.179698646,-0.169410467,0.0704567358,-0.0464490131,-0.0935410485,-0.0880401284,-0.0846505463,-0.0234546866,-0.204056293,-0.229002327,0.130224362,0.0209223032,0.0224626642,0.0976956412,0.0154388137,0.186979949,0.0186277516,-0.058974728,-0.139429688,-0.0903660655,-0.293977022,-0.0475220792,-0.0407149643,0.119166218,0.00233923062,0.0968206748],[-0.109917894,-0.0186600387,0.0554747544,0.047237318,-0.00420595752,-0.152832195,-0.148720816,0.153634757,0.0223975331,-0.0801158547,0.0968682021,-0.167852655,-0.0672734752,-0.0541883074,0.0221984126,0.0137160411,-0.0237552002,0.192433685,-0.046467904,-0.103658378,0.0970543921,-0.241342157,-0.16730167,0.111016206,-0.0492165498,-0.0834606886,0.0509611741,0.0197981969,-0.100875713,-0.0642064437,-0.0315856636,0.127876237],[-0.007241379,-0.0812625661,-0.113406725,-0.146468833,0.107485026,-0.179756597,-0.177624926,0.121345378,-0.0275668316,-0.0525865778,0.0550771877,0.0385761149,0.0820851699,-0.0380772799,-0.00931588002,0.0110274702,0.0897953212,-0.0571461171,-0.0296341255,0.119838148,0.109729037,-0.148256242,-0.0685490519,-0.0315036513,0.141596586,0.0765363276,0.0896602869,-0.24393186,0.0216049943,0.201963589,-0.0355054289,-0.498308957],[-0.147582754,0.444347352,0.0527650081,-0.0956549942,-0.216409832,0.320499152,-0.0803621858,0.291371554,0.132852465,-0.181067303,0.0908009931,-0.0182132218,-0.360005766,0.0298145488,-0.232054353,-0.0209681317,0.159146205,0.0296829809,-0.288363248,-0.100805387,0.123902082,0.0498886555,-0.121635474,0.185055524,0.153177381,-0.101172097,0.189007223,0.355495632,0.00773870107,0.231275305,0.126921222,-0.110072426],[0.0595223904,-0.0859438702,0.0372232869,0.0781878754,-0.095705457,-0.268090725,-0.057224784,-0.0997013301,-0.383796811,0.244327411,-0.470247418,-0.0148417447,0.108146034,-0.102548189,-0.0441252217,-0.0162323751,0.219854102,-0.0918063149,0.0512536615,-0.114791974,0.322381675,0.391913533,0.0265027806,0.194633022,0.135179892,-0.0245205127,-0.0718690008,0.0710160807,0.372528404,-0.0454483069,-0.00436839182,-0.101540707],[0.0203364547,-0.135125071,-0.0508940928,0.0523779877,0.00773289474,0.162095502,-0.14488177,0.219741583,0.136799797,-0.124766514,-0.116499141,-0.1336364,-0.162767351,-0.0693387315,-0.464202911,-0.03523333,-0.0712182671,0.342956454,-0.128197595,-0.064012222,0.0364857502,0.24049595,0.0398228578,-0.313745469,0.0442189872,0.240632445,0.138537601,-0.000806641008,-0.294536382,-0.093141675,0.0861383453,-0.0886281282],[-0.257635176,-0.0407275185,0.224570766,-0.0427352451,-0.00435296353,-0.0258634444,-0.00071103248,-0.0511602201,0.119393803,-0.180902228,-0.00200899178,-0.130749181,-0.0727314726,-0.395841956,-0.00124080421,0.0291657764,0.143414065,-0.020811623,-0.167043686,0.0203733705,-0.100517608,0.19475022,-0.013039615,-0.0204894505,-0.0809706524,0.187856033,-0.128423348,-0.0483143367,-0.0621991195,0.112925209,0.0755069703,-0.0511052869],[-0.395163089,0.00873430073,-0.191451445,0.230930954,-0.380250841,0.23013854,0.222781494,0.174601704,0.482498646,-0.385330647,0.358838588,0.295388073,-0.131721348,0.264868408,-0.0179319214,0.348722637,-0.195416942,0.25922671,-0.131261632,-0.205579937,-0.204785794,-0.14009513,-0.261384577,-0.14648363,-0.0798521638,0.543268144,0.0440109186,0.0571064837,-0.127281532,-0.17149511,0.0474736392,0.0811678991],[-0.434736878,0.113763392,0.0865730345,-0.0343274698,-0.0462307669,-0.290866345,0.351511925,0.220156252,-0.175042987,-0.0576439053,0.357546866,0.355125904,-0.502019525,-0.116960242,-0.0872607157,0.403322935,-0.323960871,0.224133298,-0.248296231,-0.202171415,0.295231909,-0.247909129,-0.432605952,0.0393241011,-0.271145642,0.491903543,0.139521733,0.195393533,-0.142013475,-0.450842023,0.146610886,0.427326769]],
bias:[-0.232305795,-0.0964112282,-0.814968407,-0.301184058,-0.559788644,0.00753641082,-0.650527358,-0.166134089,-0.221578673,-0.031100275,-0.42695716,-0.708566248,-0.483624637,-0.451930642,-0.169707581,-0.155553028,-0.246458739,-0.615931451,-0.266947776,-0.955723524,-0.122408465,0.0725793689,-0.406245589,-0.0114245676,-0.0781908482,-0.241160661,-0.210346907,-0.740426719,0.0184812117,-0.367988557,-0.255432069,-0.574047267],
middle:[[0.252807289,-0.392395407,-0.029244896,-0.292685628,0.242855936,0.065755561,-0.116436899,-0.0358201452,0.0476302169,-0.249352843,0.519731879,0.077905573,0.205946058,0.0536960773,-0.0729344264,-0.0354165472],[0.0103986608,0.179367974,0.265887469,-0.0341419168,-0.382843733,-0.353535175,0.135400444,-0.151674673,0.317450911,0.164042324,0.0761142224,0.0665746927,-0.257910907,-0.0736163035,0.0230658334,-0.179865152],[0.193312421,0.183612332,0.120126121,-0.0290328935,-0.642938673,-0.0736849904,0.522231162,0.163967833,-0.1720891,0.322335154,0.267675489,0.238187298,0.555494428,-0.046588622,0.125136271,-0.206149206],[-0.331609309,0.151965007,0.0349109918,-0.0990452841,0.015280352,0.191077232,0.176732168,0.0879588798,0.209251925,0.112208389,-0.181506678,0.105030082,0.284635454,-0.243821442,0.0534690581,-0.544270694],[0.343393624,-0.348400801,0.283771068,0.205285415,-0.120965943,0.184803888,0.125799462,-0.29282856,0.397700459,0.20460625,-0.276263416,-0.375550121,-0.375337154,-0.0238076355,-0.370177746,0.180570975],[-0.95888257,-0.270596772,-0.338749141,-0.0504480563,-0.391560465,-0.0702242702,-0.168966413,0.0616540238,0.0976990312,-0.201037899,0.128665015,0.00608034665,-0.0045021656,-0.0418043807,0.501545548,-0.158143163],[0.404508978,0.150510326,-0.108741373,0.320009917,0.0145271076,0.269984514,0.0967582688,-0.104543559,-0.133383021,-0.0739599094,-0.319573581,0.0436335653,0.476978123,0.540595233,0.314133167,-0.263049364],[-0.424453139,0.047529988,0.148522913,0.130286619,-0.0886931792,-0.142958611,0.182071552,0.0275614988,0.120816544,-0.0215969197,0.0277484581,0.0837185681,0.225880206,0.221409306,0.0135874171,-0.886015117],[0.547189236,-0.308613867,-0.174733102,-0.369373351,-0.842753768,-0.29354924,-0.535889983,0.171715796,-0.775740445,0.353411496,-0.675486803,0.487730473,-0.152905747,-0.319106609,0.10283079,-0.254596412],[-0.0307699181,-0.341498166,-0.187371522,-0.331922382,0.285543025,-0.322135955,-0.372655869,0.00761312013,0.309820563,-0.23797603,0.0347732529,-0.279034883,-0.0493648425,0.468435824,-0.368125707,-0.176522195],[-0.153393522,-0.451100945,-0.264745325,-0.0548054874,0.149432659,-0.163809568,0.186895549,-0.289862931,0.0268942397,-0.166716605,-0.129292503,-0.0460635498,0.0555687957,-0.076991275,0.175256804,-0.0654439926],[-0.330636024,0.0463643633,-0.0698606297,-0.326902807,0.197914898,-0.311891675,-0.0222274754,0.292757571,-0.178427473,0.0712298974,0.242498323,0.0693266764,-0.0592176653,0.0889780372,0.0729143471,-0.172109812],[-0.00216124905,-0.402190864,-0.217685357,-0.3345716,-0.139768526,-0.229005992,-0.307882935,-0.0119805401,-0.0690234825,0.0831274241,-0.00545843504,-0.662189722,-0.103427537,-0.0644076839,-0.0997625291,-0.136239201],[-0.0410011001,-0.00387655385,0.0902324989,0.0940416306,-0.3983576,-0.207478359,-0.2264622,0.108697362,-0.0392816141,-0.343511075,-0.101561993,0.288060784,-0.315209091,0.033031676,-0.079526335,-0.118128963],[-0.0318786204,-0.548957527,-0.646817744,-0.306929469,-0.0648272485,-0.307200015,-0.397911102,0.0197446048,-0.294008404,-0.633412302,-0.0585311204,0.188824654,-0.534629226,-0.219839528,-0.770740032,0.346508354],[-0.229363456,0.154808313,-0.242569894,-0.0685622469,-0.25456959,-0.40894869,-0.0627665594,-0.179051936,-0.453293145,-0.412470788,-0.0593352728,0.155019656,-0.0057902555,-0.0993193239,0.240756452,0.066563651],[0.00988026056,0.181922823,-0.0719952807,0.119645499,-0.155750275,-0.20313251,0.151232123,-0.156824425,0.0233146567,-0.0774002299,-0.0773348957,-0.3632496,0.143986657,0.0192637574,-0.610363603,-0.00365747791],[0.172958136,0.278466672,-0.224017069,-0.441289842,0.171169877,-0.0992431194,0.595435083,-0.0307343155,0.174956039,0.0578215234,-0.0973010436,-0.245494828,-0.0704391077,0.0282325577,0.0271861106,0.521335483],[0.0706777796,-0.316472322,0.265424252,-0.481183857,0.178530365,0.405452847,-0.465201914,0.206131354,-0.0061396067,0.0572598018,0.0475638323,0.0729185268,0.224223554,-0.0120746642,-0.119696222,-0.162757292],[0.137377545,-0.48461464,0.236263648,0.445921868,-0.914966702,-0.196387276,-0.46087876,0.116423458,0.125524044,0.163619086,-0.818034112,0.369003981,0.118388206,-1.10725176,0.0191411991,-0.500402927],[-0.286509871,0.0358967185,-0.493387997,-0.313465804,0.134123996,-0.143108889,0.0837031752,-0.193928793,-0.0599093996,-0.108674221,-0.188361079,0.0859150961,0.00405457336,-0.0330002978,-0.475639611,0.162333474],[-0.116037712,-0.0747150779,0.120923646,-0.145594612,-0.289316386,0.0757821649,-0.74803102,0.273739278,-0.0528386123,0.45325318,-0.17979762,-0.152485281,-0.952900112,-0.481111556,-0.446645081,0.0705500841],[0.0392992012,0.05574077,0.0824094117,-0.289828777,-0.114475362,0.153584167,-0.193690017,0.0511138439,-0.0856451988,-0.0398102589,0.235263988,0.0421294309,0.0290664695,-0.546577334,-0.490196615,0.144218221],[0.0861377716,0.0565967038,0.197269306,-0.0970288441,-0.0365030095,-0.0907604471,-0.53928411,0.0521512479,0.0369732231,-0.0699565634,0.143289432,0.151992649,0.150656715,-0.0342500135,0.27213788,0.258437127],[-0.175615758,-0.204450324,0.194785208,-0.111063816,-0.0564163141,0.117201962,-0.212432638,0.16239582,-0.281894267,-0.100824051,0.177356437,0.0513513945,-0.3863208,-0.113990277,-0.184969053,-0.199024081],[-0.22300069,-0.162621543,-0.468684286,-0.141355395,0.0102126934,-0.260334164,0.0627323389,-0.0263153892,-0.119006291,-0.145760238,-0.134068504,-0.00681476155,0.152527332,-0.0257101767,-0.350238889,-0.190064162],[-0.295099765,-0.191401377,-0.193010688,0.320132345,0.14185141,-0.218294308,0.0265326407,-0.347294211,-0.585973799,-0.355562627,0.16593352,-0.63122648,-0.418086618,0.257878751,-0.132844642,-0.17482087],[-0.537594795,-0.169716865,0.542869627,0.270657271,-0.212032899,0.240519106,0.325953841,-0.113904707,-0.0435043983,0.453947276,-0.279919058,0.152825475,0.182331011,-0.208748519,-0.0284437463,0.431088865],[-0.0690321177,-0.15684697,0.152161837,-0.036572136,-0.400431603,-0.393923342,-0.557908893,-0.0744362921,-0.0754036754,-0.211152151,0.216121122,-0.00917373039,-0.0409572199,0.0926062167,-0.458117127,-0.18822737],[0.240276173,0.112494558,-0.268938601,-0.00990676973,0.102462076,-0.0690058693,-0.0474504344,0.0891569927,-0.474603087,0.399177194,-0.412802666,-0.50541389,-0.539883614,-0.127987951,-0.44708544,-0.236272201],[-0.208563909,0.0329318196,0.0773007274,0.179405585,0.384189963,0.263431549,-0.0535190031,-0.203313321,0.332770914,-0.0783658326,-0.276756316,-0.416537017,0.297969788,-0.440024614,0.114467159,-0.0541690215],[-0.259340793,0.17280677,-0.0518407226,0.186448351,0.404099941,-0.112932175,-0.0771564022,-0.40483579,0.0100664189,-0.381784439,-0.179605573,-0.0134281898,0.148638517,0.0308209788,0.02868535,0.168850735]],
offset:[0.0244788341,-0.148720205,-0.336145908,-0.0866044313,-0.111884445,-0.225063309,-0.329364181,-0.0766944587,-0.138229713,-0.178192377,-0.139383093,-0.171016842,-0.550445676,-0.183263242,-0.174616888,-0.362454414],
out:[[-0.123231158,-0.102593742,-0.108887419,-0.115989365,-0.128300563,-0.119209722],[0.115646183,0.120241866,0.12690632,0.0919935182,0.118562229,0.147558212],[0.0102821281,-0.0397006795,-0.0225302428,-0.123670973,-0.00378838042,-0.0498191342],[0.0906294286,0.0834635049,0.0889758766,0.0418919586,0.091888614,0.0856928974],[-0.074860774,-0.081351757,-0.073323749,-0.141489953,-0.0800363794,-0.0741784424],[0.0945046619,0.0683972463,0.0657659024,0.163802922,0.0962679163,0.0638818517],[0.0953402594,0.0644617975,0.0751287341,-0.0700261742,0.0889127553,0.0561518669],[0.0496777184,0.0542846024,0.0570063889,0.148204207,0.0459327735,0.0503689386],[0.114444599,0.104179777,0.110928766,-0.0716196373,0.125260666,0.116663337],[-0.0377175026,-0.0238145441,-0.0277410112,-0.140029505,-0.0380642563,-0.0147945173],[0.102276094,0.0786516219,0.0790699795,0.199727207,0.101598464,0.0472604185],[-0.0206845105,-0.0264088139,-0.020568138,0.250328839,-0.0196104515,-0.00995303225],[0.0507553369,0.0604273006,0.0657759756,-0.139542446,0.0583378486,0.0601889417],[-0.0455054268,-0.0683255866,-0.0707566217,0.18310684,-0.0492184982,-0.0806409493],[-0.0823720545,-0.0598015636,-0.0657116547,-0.0361356772,-0.0783124939,-0.0507702343],[0.0882770717,0.0929343849,0.082142815,0.089446716,0.0941270962,0.0815344229],[-0.0105660884,0.0584444664,0.0429753289,-0.190650076,-0.00403655367,0.0450534634],[0.0105411457,-0.000770107843,0.00671593938,0.115822718,-0.00298161409,0.00786154717],[-0.122904807,-0.093562223,-0.0967561826,-0.134357467,-0.121078074,-0.0831683427],[-0.0765124783,-0.0656464323,-0.0726724565,-0.0329203457,-0.0944004282,-0.0662299469],[-0.11105106,-0.0877489299,-0.0942329988,-0.0972832814,-0.112507947,-0.069518283],[-0.0967319906,-0.0896272287,-0.0889893919,-0.108898059,-0.0972550139,-0.0833827108],[-0.0897797123,-0.0676046312,-0.0750231743,-0.120356157,-0.0955425054,-0.0476285107],[-0.114417262,-0.0990060642,-0.107355475,-0.156434417,-0.114328064,-0.0900201797],[-0.0967028663,-0.0867938995,-0.0879507437,-0.06965781,-0.0928412452,-0.0776404068],[0.0978420451,0.0772336498,0.0750486478,0.212470457,0.0958219543,0.0526159257],[0.16151689,0.157043204,0.149427131,0.0836649165,0.14772068,0.0884128809],[0.0410117283,0.0497310832,0.0566069297,-0.078109324,0.0419418104,0.0783588514],[-0.0862053409,-0.0871043131,-0.0797393173,-0.138569161,-0.0839161277,-0.0806587115],[-0.0470646769,-0.0675328374,-0.0572970882,-0.0897401869,-0.0523684435,-0.0536843389],[0.0785264894,0.0925727412,0.0779817402,0.129376516,0.0876577571,0.0661111698],[0.0285204593,0.040013738,0.0269398466,0.165641949,0.0237891898,0.0088364128],[-0.0815711543,-0.0583963282,-0.0678447038,-0.267436117,-0.0786184818,-0.0381728113],[0.111128472,0.133696318,0.143594563,-0.104683958,0.108955391,0.158078402],[-0.112026043,-0.194483355,-0.111360811,-0.30994758,-0.113495708,-0.0042844913],[0.163914815,0.167361468,0.166406497,0.115575172,0.159258574,0.0931200609],[-0.0717327446,-0.0745386556,-0.0590168089,-0.345922321,-0.0680575669,-0.0203918442],[-0.169650257,-0.0999860913,-0.146750972,-0.195325702,-0.15341495,-0.0958345234],[0.172733679,0.214632839,0.182876766,0.205821425,0.152935117,0.0352870002],[-0.0240350906,0.116751574,0.087349087,0.00734620867,-0.018054748,0.128529519],[0.136481076,0.146714658,0.140405923,-0.189921394,0.152574033,0.0571720265],[-0.0567412414,-0.0743668079,-0.0890562236,0.210558772,-0.0589226745,-0.0945554078],[-0.136098862,-0.105763614,-0.111657292,-0.145963505,-0.130584598,-0.0753669888],[0.188275442,0.103276491,0.113018036,0.0160544142,0.186864063,0.0704498217],[0.15635857,0.0880747437,0.0979636759,0.359844685,0.145155981,0.035199184],[-0.159745663,-0.133009598,-0.136644334,0.00913427956,-0.15898326,-0.0484391414],[0.0708885193,0.066076152,0.0522927195,0.302987039,0.0676414222,-0.000885477581],[0.20930092,0.157800063,0.177124843,0.102880917,0.209426686,0.123870172]],
shift:[0.044978112,-0.0534097403,-0.0186376218,0.0932792053,0.0220221635,-0.0504333749]
};

#[rustfmt::skip]
static NET5:Net=Net{
mean:[46.2354851,-1.70094383,1.96011126,9.1668911,-11.1848593,-4.17421961,0.3430264,-0.00170965563,0.344736069,0.321647465,-0.0214844253,0.0213789493,0.143569887,0.0465025678,0.00170294009,4.27181911,0.842317998,3.59135342,0.0142404232,0.0413199253,0.0412262529,41.5588264,0.0137136346,4.27102566,3.58066297,0.344196469,0.0407049693,0.0406345427,0.300000012,0.0305304732,3.70448089,4.55052662,0.842548072,0.0412916429,0.0412566252,-0.00680759922,3.63401318,5.83458185,0.844608843,0.0412853807,0.0412423536,-0.0301966351,2.80378222,7.84671926,0.848908544,0.0412613936,0.0412533768,-0.0723741576,0.856850624,1.70743299,4.49008799,1.68096813e-05,-0.0584365912,-0.0316249132,0.155933976,-0.266409159,0.0566025972,0.0565239973,-0.114677094,0.27213794,3.07499909,-11.3851328,0.0444521941,-0.119959384,0.0412521586,0.0412739478,15.4626522,7.0857296,0.953918815,0.997473419,0.988629997,0.999857485,32.7014236,20.9840145,-0.625518858,0.00245725317,-0.177331254,-0.391051322,-7.38823414,-0.0278228298,0.41239655,1.97837663,0.0384960584,0.0810135677,0.0565511249,-0.017011214,20.4827805,15.761692,0.0588115975,0.997601748,1.09311831,-0.0886667892,-0.528829455,-0.624808431,0.181106582,-0.034418501,-25.0233135,-25.3675098,2.51862717,-28.6039753,17.4805374,-8.635499,70.8383942,-20.0333405,0.000692183618,4.62698174,-8.19815159,-0.207778111,0.0784770697,-0.314306885,1.11686289,0.616765499,0.0280087795,0.042720858,0.348326653,3.03389561e-06,0.0583013147,0.0645570531,-0.284186184,-0.603140116,0.147627905,0.00339198182,11.8747988,21.0078831,5.46626234,1.76147842,0.751290262,0.248640686],
scale:[0.0690615475,0.646331012,0.554969132,0.178146914,0.12845318,0.157632053,4.75368118,6.66934586,6.7559433,7.51503944,41.6235199,6.2590704,21.8962669,9.99719429,199.074783,0.0584693365,43.8040657,0.0584122054,12.6847572,11.715209,11.7340298,0.0344437286,104.767754,0.0588159934,0.0583926812,0.261063546,37.9222832,37.8924866,10000.,11.4358997,0.060334567,0.0588800795,42.1208267,12.053443,12.0617027,32.3541832,0.0698374137,0.0610721745,34.9906349,12.1182575,12.1291342,11.9505033,0.0825413093,0.0644564107,27.5949116,12.1073561,12.1350689,7.82434082,1.24649799,0.774444222,0.144839913,2.86669564,5.19399548,15.9364529,9.02706242,0.212860584,34.0718918,34.0071411,5.30936337,2.69910407,0.199884579,0.0941270664,6.11084461,5.65968323,12.1859121,12.1709785,0.150832415,0.0717803761,5.4446106,21.5313683,13.7603931,124.473541,0.122002602,0.159715429,0.297706544,0.311518133,0.720871985,0.329825401,0.0969399959,12.5186415,0.884422004,0.296773851,2.25648928,2.95256305,49.1379852,19.9895229,0.119442075,0.12729615,13.5360327,1.89310634,1.66058743,4.25359488,1.45959544,0.133581564,14.594945,0.298705012,0.0659603924,0.0676593035,0.237001002,0.0445008576,0.0732395947,0.152884275,0.035823334,0.0668973699,3.05882215,0.126780346,0.141365737,0.215149522,5.79638529,2.77674317,2.08274293,2.00678563,23.8225193,17.9864445,2.76661706,420.01123,8.41083908,7.59557247,4.74144745,4.42328739,3.11830878,21.425415,0.0776112378,0.0804432631,0.416042894,1.33904469,3.11460209,3.11494756],
weight:[[0.0557945669,-0.0352961719,-0.156121284,-0.151871428,-0.272623569,0.166131452,0.316889703,0.209341347,0.191337481,-0.324423015,-0.0156847835,-0.057106141,-0.454713672,-0.341375619,0.0291076284,-0.138504922,0.00611567497,0.128495604,0.140134394,0.0486222133,-0.21701847,-0.346950233,0.0391624644,-0.123085357,0.0556498915,0.158401787,0.230605572,0.147241503,0.101896971,-0.131771192,0.32587719,0.246163085],[0.17605862,0.0500627831,0.160671189,0.188097224,-0.528851926,0.0500601605,0.00747940503,-0.107896559,-0.263215572,0.0978443921,-0.5024333,0.537045538,-0.30543375,-0.203738883,1.05294311,-0.195990041,0.0428033173,0.390247703,-0.119600363,-0.523811936,-0.179035679,-0.128714204,-0.221217364,0.102461569,-0.159060448,0.338787079,-0.0531964079,0.0797692835,-0.0334660448,-0.0256146938,-0.108883649,0.0893502682],[-0.196704343,0.0930882171,-0.199989542,0.232324645,-0.102587111,-0.0677575842,-0.174678877,0.170831561,0.0267400388,-0.137924418,-0.0324899666,0.69785893,0.12112505,-0.113470651,-0.155766115,-0.0234418958,-0.0642434657,0.277133673,0.0450044498,-0.174381092,0.0879209489,0.136742204,0.0855195075,-0.0328617506,-0.750575125,-0.024848599,-0.0340431109,-0.288043737,-0.273584694,-0.117779844,0.134180516,0.0964719504],[0.0859416723,-0.108307548,-0.083037369,-0.0347524025,0.172157884,0.0273079127,-0.0115161287,0.0919486731,0.0344575681,-0.195925012,0.108004123,0.232322365,-0.060479559,-0.0828885362,-0.153260067,0.0881227627,-0.12545906,-0.207073256,0.0986494347,0.0788033903,0.296947896,0.204250723,0.157609597,0.069441624,0.0265168622,0.10068915,-0.00973378494,-0.0903742835,-0.145776361,-0.0811643004,-0.196405664,0.061362166],[0.0154031646,-0.035848029,0.0157514215,0.235409647,-0.29780525,-0.195960835,-0.0120642055,-0.0605522878,0.031840045,-0.149884284,0.164807096,-0.0262435861,-0.266685247,0.140340045,-0.156295791,-0.107873827,-0.171690688,-0.0328180343,0.113158002,-0.0536300465,-0.0631828755,-0.0302041844,-0.0714448988,-0.0911329389,0.041988492,-0.0132108787,-0.109772392,-0.110913441,-0.0654001012,0.0808038712,-0.0393751785,-0.154321849],[0.12361344,0.180095777,0.198799685,0.224978969,-0.345438838,0.0686542839,-0.0385651141,-0.0389963612,0.0131669119,-0.255605042,-0.154909477,-0.0657642037,-0.0469768867,-0.153570354,-0.0714472979,0.0283119883,0.0259899423,-0.177868456,-0.185254067,-0.375559092,-0.237235561,-0.0778226107,-0.316368103,-0.0914393738,-0.206285417,-0.0464602783,-0.111020289,-0.214398727,-0.304514498,-0.478253573,-0.0435139351,0.0993502736],[0.190458834,-0.226524174,0.136172146,-0.0868333802,-0.122287355,-0.168345928,-0.0492010489,-0.107211031,-0.209308341,0.123603411,-0.170136675,-0.114895873,0.108265877,0.133676723,0.0323960334,0.00508073298,0.135868594,-0.068781279,-0.00612745294,0.149648324,-0.0176802501,0.0797931254,0.0506202206,0.145006359,0.0408041999,0.133383542,-0.191826791,0.112199515,-0.0151982289,0.077301316,-0.275364608,-0.0354958102],[-0.166087151,-0.0780136138,0.0976065546,0.0156355612,0.0471499749,0.0482451059,-0.056269072,-0.0703635514,0.0776723921,0.14593266,-0.0717678666,0.0441457964,0.0485315919,0.190671459,0.0365949459,-0.132549301,0.0675907731,-0.0309690237,0.121910676,-0.0612055995,-0.0658942163,0.0298672672,-0.0726772398,0.0873294324,-0.0950837508,0.0988602713,-0.0738693252,-0.211861223,-0.0518303439,-0.0295731053,0.00857631769,-0.107797779],[0.142730072,-0.118444271,0.113909066,-0.249050796,0.10951411,-0.0890160203,-0.0857914463,-0.127181724,-0.305782735,0.406227618,0.0770076662,0.0287676975,0.175052434,0.0368989594,0.235185191,-0.140768021,0.0896633565,-0.0470299125,0.120663561,0.184353694,0.00499452883,0.0924658105,0.0847623423,0.16743122,0.265020758,-0.019410586,-0.393763602,0.232936695,-0.0853090063,0.100306332,-0.414459318,-0.0618705079],[0.213560134,-0.119788066,0.411414146,-0.35485971,0.103577517,-0.370717883,-0.111919537,-0.218400151,-0.387147695,0.39836216,0.0664015934,0.318311006,0.261477053,0.287536472,0.3146438,0.0985989794,0.284726739,-0.185107306,0.334808737,0.162235275,0.101560064,-0.00180510851,0.150110587,0.449731201,0.160138488,0.0150545277,-0.0298274513,0.168244839,0.088983871,0.141157359,-0.233208477,0.0121565498],[0.110866763,-0.240273714,-0.00999650452,-0.137544602,0.102177612,-0.141711161,-0.103043236,-0.0635421276,-0.0447017327,-0.0384009518,0.0179511104,-0.0910639614,0.285758704,0.108344756,0.187710375,0.000102538434,-0.0749082193,-0.0200200509,0.114938386,0.265922129,-0.168980718,0.127150595,0.174089074,0.0628654584,0.125861138,-0.219089776,-0.108119436,0.2476307,0.0638926402,0.308407396,-0.112736061,-0.0705187097],[-0.344065785,0.309543341,-0.29078123,0.277072906,0.0465530716,0.201490775,0.349707663,0.26260215,-0.0708607957,-0.359649807,-0.28116861,-0.144073546,-0.240888998,-0.255871743,-0.0275432467,-0.135819674,-0.364612103,0.391336799,-0.271378785,-0.299385995,-0.183201849,-0.126794204,-0.207819849,-0.28053239,0.0430019423,0.0458894074,-0.148235366,0.0310114846,-0.206176087,-0.288706332,0.322535813,0.182995737],[0.321344882,-0.00314662769,0.0989385247,0.0774475038,-0.0274803713,0.0861003324,-0.0116584077,0.0900465697,0.246668756,-0.184101969,-0.0930580646,-0.154221505,-0.0448602848,0.547611952,0.455398917,0.0128424577,-0.160053372,-0.0767101571,0.229302749,-0.0473149978,0.148140967,-0.435679674,0.165572032,-0.00572734885,-0.0934853256,0.0660957471,0.0155416364,-0.0243028961,0.311590821,0.259190857,-0.0917964056,0.145408481],[-0.301853895,0.11842683,-0.488703132,-0.169494063,-0.239369482,0.196437821,0.405846775,0.0877780095,0.0346853845,-0.101883002,-0.0670542344,-0.184072152,0.0322616659,-0.0951039121,0.175849065,-0.0687674284,0.110813476,0.00682861591,-0.126823023,0.00887787063,-0.158629954,-0.100222819,-0.331683427,-0.216754526,-0.154052675,0.275104314,0.00138686644,-0.100269198,0.0197375901,-0.119665474,0.220297366,0.192366704],[-0.0426555909,-0.0464758314,0.0043649557,0.0553745478,0.0129962023,0.041690819,-0.100254506,-0.0340552814,0.00848299731,0.0196715333,-0.0898874402,-0.0420774743,-0.00489323912,-0.00160235481,0.00534717832,0.0122348377,0.112272061,0.0350835733,0.042027209,0.109984063,-0.0444768518,-0.0712246671,-0.0190484002,-0.116258703,-0.0713685974,-0.000561144785,-0.0758411065,-0.029557215,0.0233280361,0.105325393,-0.0332242623,0.00515087415],[0.0932936817,0.244006813,-0.100657612,0.248029187,-0.310658872,0.119581521,0.0935795829,0.190436959,0.168369666,-0.037651293,-0.0225217156,-0.229190037,-0.125163391,-0.120247096,0.0114595061,-0.182757959,-0.177557319,0.159299493,-0.0430207551,0.177172378,-0.22539264,-0.095182471,-0.163710684,-0.11246895,-0.105396107,0.10153944,0.161362186,0.306890309,-0.144524574,-0.152039737,0.015514262,-0.0698328093],[-0.14040041,0.0413467214,0.0981463939,0.234072953,0.00521513028,0.0810939223,-0.22112672,-0.00554509973,0.0237475932,-0.0332317464,0.0248644557,0.0735865235,-0.0517948009,-0.708145678,-0.0283108875,-0.0347160846,0.0363331065,0.0247415081,-0.076650843,0.202625543,0.0149873346,-0.376319498,0.135985747,-0.147084057,0.123440742,0.0137230447,-0.0365540795,0.158458829,0.0207904708,0.0696818754,-0.159450963,-0.256458431],[-0.0634055212,0.00928275008,0.00366867683,-0.00896625686,-0.0500771962,0.221064523,0.15888384,0.000630676572,0.161494717,0.135946602,-0.158468038,0.0258513987,-0.0596770458,-0.0445079207,0.0246930886,0.00929280464,-0.0828282088,0.0196287669,0.0619481206,-0.0044794241,-0.0720743388,0.068201378,-0.0289604999,-0.121594362,-0.0419706181,0.0803001449,0.234504625,0.0960994884,0.0386104323,-0.076458551,0.0859352723,0.0478112027],[0.0523019806,-0.0245336592,-0.0356645882,-0.0739208236,0.0784883499,0.0780839399,-0.0600129291,0.180877224,-0.122286625,0.0808091387,-0.0931075886,0.0412096381,-0.068129003,0.0882462189,0.0759363398,-0.135876641,-0.056671299,0.0267133079,0.143172592,-0.078479737,0.119554251,-0.023283802,-0.0740442649,-0.0585768037,-0.0272073131,0.00570193632,0.233082592,-0.00740332063,-0.00767964777,-0.424906045,0.134026229,-0.0798675343],[-0.47357139,0.102263689,-0.398006707,-0.0414120257,-0.299909234,0.0305909254,0.191879347,0.21662502,0.128430054,-0.187442586,-0.182885855,-0.407287627,-0.331053078,-0.257322371,0.208693907,-0.250026286,0.146640122,0.209360436,-0.26692149,-0.168799236,-0.28454718,-0.212946787,-0.524950922,-0.925702751,-0.313676417,-0.0133266766,0.239669263,-0.0629903376,-0.267358243,-0.0175394136,0.0554014891,0.0800313726],[-0.528076231,0.122413479,-0.172793537,-0.0528713465,-0.104696766,0.136632696,0.242762402,0.0769916326,0.269210398,-0.138663486,-0.222422779,-0.0941835046,-0.359344333,-0.34106043,-0.0476768576,-0.116301037,0.068988651,0.32412383,-0.240717173,-0.250987113,-0.234279379,-0.532805979,-0.517365813,-0.473237664,-0.393858612,0.0103339497,0.175751582,-0.0385718048,-0.297141016,-0.236895427,0.178969398,0.100865774],[0.0639338419,-0.0185792353,0.16684863,-0.339793265,0.204034641,-0.121942952,-0.0262268167,-0.382096857,-0.0947355554,0.505867481,0.0270381533,0.0734493062,0.0656343102,0.0240689889,-0.249885783,0.0496494398,0.324179381,-0.0446806625,0.201112956,-0.161751479,0.149386913,0.316908985,0.0480926894,0.517302692,0.571355045,-0.409477085,0.121146239,0.187393397,0.173958197,0.223648772,-0.226944804,-0.694405854],[-0.433508188,0.221787348,-0.192367539,0.312567323,-0.180902004,0.389819622,0.37577197,0.474144042,0.462398529,-0.589258313,-0.133507639,-0.0464065,-0.472021341,-0.000600251602,0.212692738,-0.29997772,-0.270822078,-0.0828312635,0.0228765644,-0.0545717217,-0.261157066,-0.563765943,-0.311188072,-0.57883662,-0.12640886,0.202334151,0.181889787,-0.110705718,-0.39331907,-0.317628801,0.383811921,0.598069966],[0.0640014857,-0.0818051249,0.118367948,-0.168916389,0.132019714,-0.0764444247,-0.243372589,-0.161555499,-0.0746346265,-0.149528578,0.092238456,0.0627972558,-0.0898393616,0.190710247,-0.159034044,-0.0353769436,-0.128776237,-0.168514535,-0.0191461723,-0.102390103,-0.106264941,0.0685286969,-0.00852245372,0.212468103,0.00887320284,0.0112950029,-0.187448382,-0.0656232536,-0.346255124,-0.160767376,-0.155307323,0.111980349],[0.257176548,-0.42548421,0.217919439,-0.267437011,0.274490446,-0.252312899,-0.21830228,-0.113142565,-0.402680278,0.16809091,0.480193406,0.165338725,0.294053495,0.313701391,0.163031489,0.188258246,0.0317869335,-0.404903382,0.241622642,0.460536778,0.205622002,0.203012854,0.225099534,0.241627648,0.315604299,-0.253644496,-0.42342034,-0.10753236,0.21625258,0.134406492,-0.499693334,-0.110885233],[-0.205675989,-0.269229144,0.0301782973,-0.283451736,0.165449262,0.388202101,0.429762065,-0.229901657,-0.0991659462,0.0937171057,0.0660351291,0.10178104,0.0176979564,-0.0259894989,-0.106001653,0.222009242,0.218462557,0.158031389,-0.087857917,0.206361383,-0.0962885022,-0.0946137831,0.148776129,-0.0761083812,0.185284093,0.22415255,-0.0630676374,0.269610435,0.298289359,0.123783164,0.124508232,-0.0233914312],[0.29541707,-0.0885499492,0.166219845,-0.0501250215,-0.0483578555,0.0830435827,-0.33546564,0.0207739174,0.0107483631,0.148569837,-0.168138072,-0.093338713,0.00251174741,0.0104658054,-0.150153577,-0.00412005465,0.207728028,-0.0498846434,0.203060508,-0.0541286059,0.0351744443,-0.28541401,0.297695905,0.392270476,0.162190437,-0.155391321,-0.156691626,0.0987506583,0.126669288,-0.425984949,-0.112701572,-0.28938511],[0.288543016,0.059286274,0.13906832,0.0889146775,0.114695817,-0.16739355,-0.341932923,0.0316277705,-0.0649298728,-0.0205882378,-0.0637948364,0.0207721386,0.00229888828,0.0285615027,-0.154930174,-0.0707321838,0.0192361306,-0.0583195873,0.194498494,-0.0687987134,0.162691846,-0.173290044,0.0761078671,0.410682231,0.212352097,-0.230150461,-0.0876029357,0.0996713713,0.198388726,-0.363544762,-0.183905676,-0.311124712],[0.0840475261,0.0384743251,-0.0683708936,0.0886847749,0.115609974,-0.106576569,-0.148060486,0.0373113267,-0.0495662838,-0.0713086501,-0.00210000062,-0.00527524762,-0.107915014,-0.166258022,0.0909829363,-0.108999141,0.0342162177,-0.0618851557,-0.0166862234,0.0782456249,0.034198869,0.127615973,0.113308243,-0.0320713297,0.238845065,0.14292568,-0.127059743,0.0934671313,-0.0909650698,-0.015420191,0.0334277004,-0.0970157385],[-0.234937981,-0.193401054,0.0526665375,0.222025096,-0.102632843,-1.05183864,-0.628600359,0.0541093089,-0.328735918,0.00876545999,-0.211954474,-0.0656867176,-0.128146544,-0.187162161,-0.160247579,-0.0696653798,-0.281924665,-0.791882157,-0.190375835,-0.0205819607,-0.141565382,-0.425337136,0.24728407,-0.41201216,0.162302181,-0.669559598,-0.931614578,-0.286381721,0.0281137358,0.0434051044,-0.468749225,0.0810720846],[-0.0757955909,-0.00181832223,-0.163586989,-0.022836091,0.0832442343,0.129805505,0.0280071124,-0.0671717227,0.00332867727,0.114440836,0.0317406729,-0.0822885931,0.0545241572,-0.011363524,0.161362454,0.0863816813,-0.0657708049,-0.197369382,0.102392688,-0.0505538657,-0.0175724849,-0.0614766255,-0.0315613672,-0.013303359,-0.185087338,0.0541032851,0.032231655,0.15211606,-0.135487869,-0.0655037016,-0.0582974143,0.122736588],[-0.124130458,0.151709974,-0.0377006158,0.131855309,0.0346596278,0.251293391,0.0910786316,-0.0147575932,0.198078081,-0.0460823551,-0.314825743,0.179513872,-0.190250903,0.0710443184,0.01024995,-0.290490657,-0.108014964,0.279738903,-0.156359673,-0.160096377,-0.2758452,0.104949236,-0.314838082,-0.0713855103,-0.0219768938,0.0177982505,0.1613601,0.299179941,-0.193480015,-0.102139167,0.209311858,0.111909732],[-0.167481512,-0.0499994643,-0.0144181028,-0.0232607424,0.178564101,-0.0420543477,-0.138342425,-0.116426043,0.136102811,-0.0400170833,0.00317819836,-0.603216112,-0.284362525,-0.648655593,-0.0868579522,0.1246773,0.00411553541,0.0395180993,0.0177254397,0.0505616777,0.0129137319,-0.36919865,-0.00923748966,-0.219045386,0.174438894,0.0245546643,0.0243448764,0.0419810079,0.280834705,-0.00275473529,-0.258488625,-0.0365892649],[-0.0946682692,-0.0601767786,-0.120178565,-0.272314966,-0.093389824,-0.176624581,-0.0782315135,-0.0117456289,0.100630581,-0.0809554979,-0.0181197356,0.11660289,-0.00181163813,-0.0206475686,0.177482218,-0.0153586064,0.128906384,-0.0704258606,0.0960156396,-0.366182625,0.0271521602,-0.438333988,-0.415622592,-0.284008533,-0.260973752,-0.309270978,0.0571281984,0.0425159074,-0.0359109901,-0.0636896789,0.118012652,-0.096915856],[-0.264881939,-0.0543010086,-0.166332364,0.0795379132,-0.117181808,0.0454847962,0.00205061678,0.03427862,0.0703079328,0.0570449457,-0.196879417,-0.0610376596,-0.192044273,-0.145668224,0.284014642,0.0523740761,0.127805918,0.203941882,-0.184040472,-0.242539272,-0.1490715,-0.194946304,-0.372983783,-0.453689754,-0.502127349,-0.121187538,0.251965523,-0.0706935972,0.0650977939,0.146360174,-0.0452007242,0.213671073],[-0.137262881,-0.148913205,-0.0463946722,0.0925544575,0.240497053,0.0474323519,0.0591889843,-0.229333937,0.126135767,-0.0410334952,0.196624264,-0.0990328267,0.191483527,-0.00783208385,-0.127268896,0.0466169119,-0.0212590117,0.0134395454,-0.0798024833,0.1453868,0.112796061,0.0643503293,0.0766296014,-0.0834258646,-0.122769281,0.0249919239,-0.34811464,0.061854247,0.0470309034,0.0217004046,-0.169863284,-0.0688368827],[-0.206314862,0.0719242319,-0.100291587,0.160781965,-0.0731183216,0.0351796895,-0.0345984176,-0.146102473,0.0840811282,0.0104539292,-0.16684407,0.186985195,-0.000819620502,0.0295672789,0.151034206,0.434104145,-0.107023492,-0.0581737161,-0.125294119,0.406963527,0.00791304652,-0.0878498778,-0.116442733,0.0749776512,-0.189561129,-0.0622989461,0.00922916457,0.0980762243,-0.0280383304,0.0183362663,-0.134095341,-0.0979744941],[-0.101881906,0.180297673,-0.145567611,0.153995618,-0.21745117,0.108145617,0.0747524798,0.171354443,0.147979513,-0.0932215378,-0.11860849,0.0138563411,-0.0477000549,-0.113869682,0.0773020536,-0.0750292242,-0.0681783706,0.0375769399,-0.172190517,0.151017293,-0.190641746,0.0375744887,-0.136453927,-0.249366522,-0.0903488398,-0.108015925,-0.192333341,0.163186535,-0.208861411,0.0525665805,0.0364661105,-0.0103418538],[-0.0397578068,-0.0501899719,-0.18570365,0.0581032373,0.0953803957,-0.0308890454,0.0991261378,-0.0153236678,-0.0535710491,-0.149414822,-0.241069347,-0.272278666,0.0197681561,-0.555483282,0.282097518,-0.0338769257,0.0987290964,-0.0667184517,0.0752386302,-0.0651403666,-0.0383645371,0.0375490449,0.0474399887,-0.486569226,0.0690908656,0.10177625,0.0861360803,0.142992884,0.124629945,0.024217695,-0.197348282,0.0613029189],[-0.0931550488,0.118823871,0.0186600666,-0.178828195,-0.00513742864,-0.280924499,-0.215119973,0.0168635249,-0.106384113,0.0116962912,0.0942280442,-0.117288336,0.172589347,0.0593800955,0.13199462,0.0777359977,-0.127619043,-0.069169715,0.120664656,-0.326589137,0.0174907483,-0.401946157,-0.118424028,-0.266616523,-0.229768232,-0.14675875,-0.0422381349,-0.12993671,-0.27522698,-0.0139692053,-0.186169147,-0.3693555],[-0.173352197,-0.151404276,-0.00558331097,-0.209823772,0.182046711,0.0885371864,0.117499843,0.097530596,0.0310224965,-0.00367796724,-0.145948187,-0.211716473,-0.57909447,-0.131817609,0.077252619,0.0605794489,0.171637148,0.247335956,-0.164656058,0.0105229486,-0.0257835519,-0.168729544,-0.31905815,-0.669828236,-0.180280447,-0.249201372,0.164288074,0.0180587862,0.239867911,0.197361574,0.000782471034,0.157593578],[0.0986360312,0.0246526971,0.0676067472,-0.121944241,0.112672716,-0.0860758126,-0.0604114532,0.0101547567,-0.0443686545,0.0270162579,0.0497008935,0.153896719,-0.134264886,-0.0168209765,-0.051510144,-0.0381987169,0.0406437516,-0.024220407,0.0221573226,0.223014295,0.0476737842,0.0436325409,-0.0433232486,0.11671605,-0.1011099,-0.0283161141,0.0505433232,-0.148393646,0.120756134,-0.0391743071,0.0534384251,-0.00778241502],[-0.0574265458,0.312006593,-0.36428684,0.0995856449,-0.137248859,0.171088487,-0.067094408,0.0591965728,0.180798814,-0.10491588,-0.123797007,-0.12287759,-0.151711091,-0.458317965,-0.363884479,-0.105091311,-0.0731399879,-0.00586579042,-0.133387938,-0.0292732324,0.00250278111,0.00320113357,0.0198365916,0.0223629214,0.0912200063,-0.0116210245,0.156928003,-0.162675351,-0.0417483784,0.0097841192,-0.0524891093,-0.14851965],[-0.0904546604,-0.167076781,-0.248380274,-0.0922589302,0.230233967,-0.131643295,-0.0160274245,-0.246915504,0.226469159,-0.305867463,0.106017217,0.00364119723,-0.0625051558,-0.170811832,-0.376927763,-0.230582967,0.0169848483,-0.165529236,-0.0173394531,-0.193985805,-0.00538722007,0.0788539425,0.09153153,0.0588981472,0.0590991266,0.133143306,-0.139724761,-0.475336164,-0.167172015,-0.187051043,-0.110588685,-0.141997606],[-0.255006224,0.227123097,0.131671324,0.106124096,0.12605916,0.160199106,-0.300592452,0.0495369248,-0.0576610155,0.0775030404,-0.101342849,0.0136336936,0.0252319183,0.0151266707,0.190180019,0.143082753,0.0478104539,0.0997195467,0.140663669,0.0862777978,-0.0385348611,-0.0477085337,-0.0227310527,-0.512651145,-0.344228536,0.0239719562,0.0362264216,-0.0681126416,-0.0285411011,0.0727281943,0.0248069838,-0.191392437],[-0.0213046093,0.0606917292,0.277222306,-0.174166203,-0.335794419,-0.230727911,0.0567668304,-0.00901621114,0.101539649,0.30663842,-0.0813088566,0.0137231443,-0.441890627,0.0150051704,0.212099656,-0.139069498,0.0510364138,0.195988759,0.0240461417,-0.158986688,-0.176208541,-0.585550249,-0.41085282,-0.0951066017,0.0339172184,-0.212276354,0.317686707,0.222842038,0.295345157,0.123607785,0.116395079,0.308800548],[-0.372946411,-0.126886889,-0.173695728,-0.0856621414,0.306593478,-0.100988768,-0.269981951,-0.0995667353,0.0101417266,-0.225574017,0.199939266,-0.200213999,0.115953863,-0.116372019,-0.0784191415,-0.0770251602,0.154984832,-0.132548109,-0.0427861065,0.151383325,0.00155489729,0.0957979187,-0.110186659,-0.673844576,-0.345168024,-0.243339002,0.0445426106,-0.0626160279,-0.272590846,-0.0488469712,-0.288182676,-0.260793954],[0.155113682,0.12782079,-0.0154124098,-0.167640254,-0.14583832,-0.0012997,0.0488054864,0.204294518,-0.10683018,0.0627547875,-0.0706019625,-0.0465793982,-0.125884742,0.0577874817,0.0366559587,-0.0529610105,0.0180482138,0.0743333101,0.0550124869,-0.100344062,-0.110618882,-0.148183674,-0.182598308,0.0675078183,0.161041796,-0.0702610761,0.238331184,0.0505319498,0.122259416,-0.114408188,-0.106702477,-0.00188910426],[-0.233287111,-0.236039013,0.348837644,0.321621448,0.213006154,-0.390610814,-0.105388552,-0.50297159,-0.962103486,-0.142670974,0.766889393,-0.354976028,-0.0751011148,-0.101699762,-0.268193722,1.05242598,0.345621616,0.521344781,0.637219965,0.22760047,0.814724207,0.120291956,-0.132065609,-0.115129493,-1.0390234,0.495541036,-0.622605205,0.254518747,-0.141942918,-0.337974787,-0.0536903813,0.137951747],[0.243751675,-0.285406083,0.163245633,0.06204319,0.249449864,-0.228761882,-0.449200809,-0.471337765,-0.44452396,0.0758554041,0.226940379,0.037665315,0.113348477,0.0196080264,-0.0280161854,0.430691451,0.0309360232,0.168758422,0.485602707,0.114143848,0.590151668,0.384781152,0.267785221,0.143950194,0.0451256335,0.133365929,-0.692031264,0.162269413,0.207184225,-0.0525913239,-0.325758755,-0.197692215],[-0.124671906,0.00251046801,-0.0367935374,-0.329117984,0.0968351141,-0.047245048,0.00418436294,0.0352463201,-0.332372993,-0.0336420126,0.069021672,0.0222999137,-0.194576427,0.0341640264,-0.0531914011,-0.725005805,0.283822954,0.0280308649,0.178292125,-0.378300488,-0.489757955,0.0284402817,-0.0681969747,0.12303859,-0.0290631354,0.189086199,-0.131206736,0.231570497,0.0322202072,-0.0953885615,0.188332349,-0.137456656],[0.0487675555,0.0315703489,-0.00630746363,0.00885048416,0.202267632,-0.0158661362,0.119196862,-0.156099215,-0.0146554746,-0.0170318559,0.0606093667,-0.0483735427,0.271111786,0.0464679748,-0.127114922,0.44686237,-0.037180014,-0.100170195,-0.0208188314,0.18002744,0.393516392,-0.00881226826,-0.0210753102,-0.0945296064,-0.0193131436,0.0663415119,-0.247462153,0.00839467626,0.012163165,-0.0738548413,-0.0555340089,-0.12495444],[0.0755528882,0.0190038085,-0.0783509538,-0.236653402,-0.0295780711,0.00918506645,-0.062107183,-0.0313054994,-0.331801683,0.0636482835,0.0356137455,0.0839227736,0.0639687404,-0.040498808,-0.0382935777,-0.0836224928,-0.00321588269,0.0386104174,-0.108944207,0.0209426302,-0.130050138,0.0546101741,-0.0689038709,-0.0768433809,-0.00626987172,0.0290522184,-0.102999434,0.0617898218,-0.0986915603,0.118652433,-0.0986878797,0.0196218155],[-0.038029097,-0.0718326271,0.00494115939,0.228951737,0.190649733,-0.171854779,0.123914003,-0.18812862,-0.00577049842,-0.0790333599,0.112738147,-0.0110090338,0.0697158054,0.0208773334,-0.0731961653,0.0756104514,-0.017525075,-0.169267669,-0.0160175115,0.0292476323,0.167337492,0.0894020051,0.0993215516,-0.0399012677,-0.148768291,0.0416034758,-0.179811686,0.0370529145,0.0686450601,-0.0385721959,0.065472357,-0.0726094991],[0.115630008,0.0407647118,-0.0287684556,-0.0381265692,-0.0618603788,0.0364455804,0.0625590384,0.110796697,0.0396167524,-0.0647855103,0.0477442928,-0.179772481,-0.144487128,0.0254752859,0.0713409185,0.0877645686,-0.281249017,0.0692028552,-0.127191857,0.106649838,-0.103519045,0.00162502064,-0.0155017022,0.029936675,-0.0116211781,-0.0266613886,0.0454735979,-0.118917763,-0.0301136393,-0.0384041332,-0.0423602574,-0.0165585168],[-0.0364289656,-0.0196093768,0.0290790405,-0.0192919616,0.0533592962,-0.186672091,-0.0453366898,0.139259279,0.0391539633,-0.0438382216,0.020442497,-0.0233837888,-0.289068997,0.0358194783,-0.00544570573,-0.0671545938,-0.00473667355,-0.0619165637,-0.0811443552,-0.240923077,-0.00362737034,0.0886195302,0.0260992292,0.0189862028,-0.114038907,-0.0455581956,-0.0915693045,-0.280087084,0.118634619,-0.0535746887,-0.0428692698,-0.0318363234],[0.244756177,0.0956375077,0.0616734847,0.0191029329,0.00232911995,-0.245551452,-0.39200756,-0.0866170004,-0.196518734,0.30692333,0.244961187,0.118328318,0.117616549,0.23395969,-0.160887346,0.00602909504,0.0998496637,-0.0412907153,0.134404838,-0.0507739633,0.162056342,0.129557833,0.168013662,0.305606127,0.0892310068,-0.363241464,-0.0579398647,-0.0516161732,0.0316841453,0.0837331414,-0.301700294,-0.474432409],[0.223386839,0.0298025757,0.0118274027,-0.0562278181,0.00905414671,-0.105233707,-0.391950458,-0.199073225,-0.0787780061,0.404487312,0.243524238,-0.0724231303,0.127773121,0.28879863,-0.122835509,-0.0914837644,0.172800317,-0.0830411389,0.282887161,-0.0392878763,-0.00525561627,0.147562996,0.318694711,0.126933709,0.121307895,-0.355323792,-0.124656163,-0.0817779079,0.00297350832,0.20152843,-0.288883179,-0.447731495],[0.162759632,-0.0347175524,0.210054547,-0.147389039,0.100513361,-0.0876325741,0.0990049839,-0.0775534287,-0.206386685,-0.130865946,0.209832653,0.0024664565,0.0304567348,0.0740243718,0.092283152,-0.0157503821,-0.0480586924,-0.139762089,0.0890973657,0.0547481105,-0.0947085544,-0.116460957,0.0296951905,0.0401566066,0.107563287,-0.0626423582,-0.114534408,0.0799346939,0.026597647,-0.119900525,-0.319144636,0.0474772453],[-0.0504790656,0.00085684075,-0.202908158,0.402131617,-0.0564576499,0.0634208992,0.0358647257,0.000955712923,0.187226996,-0.156534716,-0.0607067272,0.0744591728,-0.0482304953,-0.0165008921,-0.0596630909,-0.10979183,-0.132584199,-0.0439496785,-0.135411054,-0.30485338,-0.0109073101,-0.0916018635,0.033374697,-0.187992871,-0.180552945,0.0819069743,-0.0934337005,-0.147325367,-0.234459206,-0.0168818887,0.0550303236,0.145905346],[0.084917441,0.013238484,-0.0517811924,0.100166589,0.258766651,-0.0890414938,-0.0583526418,0.0928015485,-0.0317120627,0.0318793245,-0.0832858682,-0.126613513,-0.0476724617,-0.27839905,-0.120713912,0.077262193,0.137145579,0.0330662355,0.0963144079,0.090959169,0.0541577898,0.215816677,0.132733762,-0.0949750468,-0.00987181626,-0.0396477245,-0.136492074,-0.193499655,0.131556556,-0.0338692777,-0.0328221098,0.134066388],[-0.197965294,0.278080434,-0.137782574,0.0105602574,-0.298266023,0.105653971,0.02209251,0.0975728333,-0.0825511515,0.331283003,0.0481452532,0.0547989346,-0.293367893,-0.192115605,0.0874228776,0.00401169015,0.162018329,0.021441374,-0.00590215344,0.144535646,-0.226569787,-0.000382282306,-0.353590727,-0.00271128584,-0.0998924747,-0.108042568,0.029192524,0.270282239,0.0659010261,0.073031202,-0.00829811208,0.00737026939],[0.0585108958,-0.0472719967,0.00295391842,-0.0898770764,-0.102239311,0.295982152,-0.0372600704,-0.0111870952,-0.0514228307,0.0224411581,-0.226524085,0.0122174928,0.0987725183,-0.0958971828,0.101033628,-0.06039894,-0.103910401,0.010657968,-0.104073912,-0.152550116,-0.0655113608,0.0444704033,-0.368284494,-0.0658452585,-0.151486099,-0.0735554919,0.123874493,-0.0637198463,0.010165479,-0.0202506501,-0.0193401724,0.0472929329],[0.0184546486,-0.0378537662,-0.0169894379,-0.0656440631,-0.0958533362,-0.239626601,0.025277609,0.0735305995,-0.232804805,0.0478521325,-0.0743147731,-0.0144018633,-0.147040948,0.138432369,0.11793378,0.0511865541,-0.202330172,0.0585717484,0.064933382,0.148006529,0.16717349,-0.0877766013,-0.0437568091,-0.0133547857,0.131950587,0.0122135468,0.145298004,0.209375054,0.0890795141,0.109120078,-0.0323403403,-0.0263149254],[-0.474441469,-0.294401824,-0.240276918,0.20300287,0.115449622,-0.106681474,0.0568750836,-0.0768109038,-0.0750082508,-0.280856699,0.0527633913,-0.0195728336,-0.270111054,-0.0874485001,-0.116807342,-0.249653861,-0.020326443,0.312053561,-0.174732506,-0.070426628,-0.0460789502,0.0224891677,-0.255858988,-0.691550732,-0.207523018,-0.0655421913,0.168888196,-0.0154810771,-0.452820718,0.106186993,-0.088735491,0.0122152977],[-0.169078544,0.292592615,0.300076306,-0.257575035,-0.282433122,0.0633626506,-0.100481942,-0.149148554,0.0316808224,0.315204084,-0.0116447126,0.0782833695,-0.177571222,0.202728465,0.230231181,-0.0992003605,0.181840211,0.0979943573,0.0532149337,-0.270725667,-0.0951343626,-0.349191099,-0.614443779,-0.0671793744,-0.19247818,-0.280265391,0.390162498,0.127370566,0.316957086,-0.06155397,0.0293096546,-0.000951860624],[0.330656409,0.386333287,0.167873397,0.0569023043,0.0129594384,0.106189854,-0.00580276921,0.209452286,-0.182078823,-0.0296393745,-0.0999068841,0.0177924242,-0.115178622,0.254574746,0.270736128,0.033554621,0.183795378,0.0288348179,0.14110215,0.0350157693,0.167231932,-0.193922207,0.287550658,0.239490554,0.361573368,-0.10079468,-0.180889785,0.306169987,0.392123878,0.299096763,0.0786624923,0.0556531549],[0.0340043902,0.171948835,-0.269726038,-0.0731581897,-0.00444602687,0.0892923176,-0.105657101,0.0657371506,0.238602817,-0.00821549445,0.102996752,-0.0264872853,0.0740089193,0.066279538,-0.105353922,-0.13482289,0.0612386242,0.232514635,-0.130948469,-0.0431233533,-0.0699729249,0.0106529444,0.00281309173,0.0519308634,-0.0522710718,0.0718815848,0.0432567596,-0.17018342,-0.195519656,-0.105450399,-0.0955611169,-0.171207473],[0.184591904,-0.0349600688,0.0525782108,-0.168660671,0.0714193881,0.109762743,0.338451028,0.256609112,0.966801941,0.00108189904,0.0863229036,2.9674809,-0.147514015,0.193324551,0.368865669,0.165803745,0.0967198312,-0.590537846,0.543449283,0.0775687248,0.470011055,-0.201014414,-0.0824579373,0.229905739,-0.181732625,-0.177537099,0.0245439634,-0.0665474832,-0.11288476,-0.196978942,-0.296976686,-0.0280085187],[-0.149685144,0.119402938,0.110155948,0.0590542965,-0.119355805,0.0119199771,0.385645211,0.063177824,0.104429267,0.0772368163,-0.00331464713,-0.210844591,0.031485647,0.0302622467,-0.298630357,-0.0755514428,-0.31388694,-0.0414834619,0.0856875405,-0.153893694,-0.299636751,-0.0390586406,-0.0100607565,0.145632416,-0.198171839,0.214211106,0.0720276833,-0.199980855,0.114846997,0.122449927,0.0230040718,-0.0684524775],[-0.136738002,-0.190578237,0.0419248529,-0.0552078523,-0.000557681604,0.138703838,-0.229401439,-0.00692894636,-0.00369990524,0.0896890908,0.0728573203,-0.0867379978,0.103606932,-0.256724626,0.0915480629,0.0328686386,-0.0530455709,0.0492166989,-0.0774104297,-0.017442733,0.034560971,0.230754361,0.0608788207,-0.0171646103,-0.043563433,0.117507912,-0.0443874151,0.474350184,-0.0106086601,0.0498459041,0.0571848676,-0.42854622],[-0.388161272,0.11084608,0.167561099,-0.0446714424,0.0387287736,-0.0230858922,0.230452374,-0.00847742613,-0.0442680232,0.184298977,0.0695154071,0.104531191,-0.21498093,0.0042870366,-0.132758424,-0.303088188,0.0385866426,-0.26570037,-0.00312401168,-0.245472386,-0.201086849,-0.213391006,-0.047656361,0.139972121,-0.229342937,-0.111727744,-0.0932485163,-0.0243295413,0.112193786,0.00118638761,-0.393167019,-0.0299994368],[0.0486652963,0.185137063,-0.0448356606,0.282060146,-0.164447501,0.0107678957,0.0996374935,0.252181828,0.203206494,-0.121893182,-0.178000838,-0.129363149,-0.22273767,-0.378040642,-0.327340782,-0.139309675,-0.0371449515,0.329583853,-0.237180695,-0.123965718,-0.0715461895,0.16405727,-0.190075234,-0.107371747,-0.0850504488,0.130319461,0.104605444,-0.0501750819,-0.395852894,-0.286990285,0.41680181,-0.0799862444],[0.0483190604,0.378377616,-0.188884705,0.0844149217,-0.118947141,0.154722571,-0.0813835934,0.0276941843,-0.258421689,0.0408984721,-0.113907032,-0.057106033,0.0838202909,-0.0129217189,-0.19506897,-0.114128947,-0.0132115427,0.0490657799,0.0687666312,0.0573072471,-0.0264699049,0.109988555,-0.0719288066,0.0732075125,0.0630058497,0.212661892,0.231862873,-0.0278926659,0.00629087724,-0.00163880223,-0.0421964861,0.143408209],[0.132968321,0.0592154674,-0.0184836388,-0.0118506029,0.048139371,-0.0805177018,0.0187434908,0.0160961505,0.00072350679,0.0745300129,-0.0186329074,0.217799157,0.157103479,-0.0432603136,-0.0671197772,0.0116922176,0.118014425,-0.114410661,0.15682894,-0.268101722,0.0129196523,0.0658423975,-0.0441012345,0.0690196157,-0.155306056,-0.103441261,0.0760210007,0.0267329458,-0.198182717,-0.0858764052,0.0322801583,0.100844376],[0.0478621833,0.158575341,-0.13604109,-0.181961447,-0.061202243,0.145950913,-0.0958981439,-0.068552345,0.158269748,-0.145492971,0.00591187971,0.14083156,-0.112165287,-0.143162847,-0.0109031051,0.00108200591,0.0814199001,0.0740429088,0.194591656,0.00120033382,0.210743591,-0.0558069274,0.0768179223,0.109503515,-0.00919827167,-0.0267267153,0.113498256,-0.0621212497,0.0234309565,-0.0023114495,-0.0668812022,-0.0441127904],[0.290735781,0.110547744,0.112187207,-0.143713728,0.0635759234,0.0690738484,-0.200117439,-0.101808205,-0.0919623598,0.233656123,0.153490394,0.162958011,0.00561298197,0.100079484,0.23780337,0.030575864,-0.141879395,0.0215152837,0.0538248383,-0.279073745,0.113953285,-0.0769519135,0.137569815,0.212010056,-0.244034901,-0.0959045738,-0.216124579,0.102729015,0.16342546,-0.0687635839,-0.330767602,-0.101703763],[0.120572776,0.0793336406,0.0924403071,-0.0425727256,0.171709552,0.00697857235,0.117710538,-0.150504425,0.0809983909,-0.0924056023,-0.0143117402,0.114296347,0.0899649709,0.0908094198,-0.198591322,-0.0491558015,-0.132279053,0.0973714739,0.0151640289,-0.0543178171,-0.0530702844,-0.117286965,0.257603973,0.0683547631,-0.041318886,0.200008765,-0.155645698,0.0162687395,0.0416413322,-0.0207333546,-0.18468301,-0.0384562835],[-0.163248986,0.0563352592,-0.218808964,0.197914973,-0.119592808,-0.0951480791,0.152505443,-0.0347456783,-0.0321076885,-0.200532094,-0.0338158458,-0.104516089,-0.111661561,-0.191140115,-0.366904974,-0.09094432,-0.0377450027,-0.00911429618,-0.19177033,0.0706435964,0.0290063769,-0.195874259,-0.234571666,-0.135981917,-0.0415592603,0.227215782,-0.0411286652,-0.231496334,-0.21677193,-0.0543971434,-0.308103949,-0.0275078956],[0.0556791984,0.16537787,-0.0271385536,0.0257052165,-0.0162758473,0.0156192472,0.154658139,0.218689173,-0.123861678,-0.0147310542,-0.0161271263,-0.122300312,-0.052629739,-0.00195820839,0.0567444079,-0.177166343,0.0220368896,-0.0287717041,0.0882069468,-0.212965742,0.0823711604,-0.0880280733,-0.106000841,-0.0441751108,0.0426938124,-0.142334968,0.0217753146,0.0243405253,-0.0141907213,-0.114032015,0.0131724821,-0.00244660326],[0.179327637,0.134451941,0.215934172,0.246305972,-0.0696204752,0.0532994419,-0.0263707247,-0.0287637431,-0.0290724188,-0.0778057501,0.122424051,-0.203380749,0.0977106169,-0.17155689,0.0400995389,-0.0305139255,-0.241439521,-0.11870876,0.112892032,-0.0118612759,-0.0990912169,0.094367817,0.0806400776,0.102537468,-0.13034749,0.0115714977,-0.00132349285,-0.0349582061,-0.0688396245,0.0746268407,-0.0477577932,-0.0214245338],[-0.0425584465,0.206417605,-0.0204380229,-0.088298589,0.0266289599,0.231877178,0.283020437,-0.031397678,0.143346444,0.00199550157,0.0595818236,-0.156262726,-0.0648567826,0.0833154842,-0.0274180807,-0.0521232411,-0.0580437668,0.260605007,-0.00487678358,-0.147945508,0.0139028793,0.117523961,-0.143760189,-0.0289856363,-0.144187957,0.0363370702,-0.0430479422,-0.0586594678,-0.248680532,-0.225038379,0.0489240177,0.0241519734],[0.121322393,0.171215862,0.121175766,0.0620299838,-0.038459029,-0.313766062,-0.172483817,0.0636561811,0.0981546566,-0.18475394,0.273812652,-0.276807874,0.0500482246,0.0576347448,0.212228492,-0.216113806,0.0187801328,-0.120631404,0.128997356,-0.218124986,-0.209329888,0.181498617,0.00978541002,-0.173080146,-0.0586852692,0.0724997967,0.131646365,0.105137102,-0.348621428,-0.176014706,-0.0668589175,0.432792068],[-0.0348688439,0.172910228,0.199487105,0.214703798,-0.20900771,-0.126911893,0.176884174,-0.339387834,-0.156090319,-0.0046789078,0.14506267,-0.16390191,0.0372850783,0.0251888763,0.017782297,-0.0960950553,0.1007239,-0.0349715948,0.111729495,-0.224877104,0.040848311,-0.0434075892,-0.0505113937,0.0913885012,-0.241120875,0.538659632,0.0188101809,0.14720799,-0.242162123,-0.353103727,0.143948421,0.131098434],[-0.0157059375,0.015026086,0.0610455126,0.139313519,0.0313067771,-0.0292353723,-0.190752372,0.0419222303,-0.0467113405,0.12062335,0.167600274,-0.105961718,-0.171020716,-0.114231296,-0.0526089482,0.0594551563,-0.0601889379,0.0647326484,0.0679995939,-0.116590403,-0.0550035983,0.0759180561,0.098545514,-0.108474173,0.100474834,-0.162372544,-0.103265531,-0.0780322999,-0.0282311719,0.238171041,-0.12521717,-0.239361063],[0.176850975,-0.119890429,-0.0187659003,-0.0116333971,-0.0296528675,-0.219401121,-0.104932845,0.0123971738,-0.204934329,-0.0407445058,-0.0935356393,0.000313199096,0.0764410719,0.0439283662,0.166841134,0.0805707648,-0.182924137,0.0198506266,-0.0440102033,0.246989891,-0.197645009,-0.0104969461,0.239673108,0.0740645453,0.0381097794,0.00428340817,-0.307504922,0.15542239,0.0247386508,0.111447327,-0.0392077528,0.0124355229],[0.252065867,-0.0127988048,0.0405537002,0.094561249,0.33176738,0.0978126377,-0.258601397,0.115808912,0.0419524461,-0.169251397,0.0251563471,0.0690620095,-0.00488179689,0.17978321,0.0762142465,0.100669891,0.149940148,0.167958468,0.0247461386,-0.0105734542,0.284829706,-0.0502493829,0.0346625708,0.234527498,0.073608093,-0.185495511,0.162976906,0.0705609843,0.0724671111,-0.0356728248,0.0842090249,0.0681120083],[0.171644852,0.42758882,0.0760244578,0.2632761,0.0521170236,0.163301736,-0.0111382715,0.176488832,-0.232817084,-0.115140475,0.0184545275,-0.0151564237,-0.318690032,-0.168990344,0.11680878,0.0468857847,0.069960244,0.262063116,0.0293147191,-0.129634202,-0.116053194,0.174283415,0.281585246,0.114306502,0.00280327094,0.288338751,-0.0243013948,-0.000443106517,-0.204081759,0.175014243,0.152968407,-0.023475213],[0.261799127,0.184465304,0.321002215,-0.0973569825,-0.0632181615,-0.651302695,-0.37776044,0.254503161,-0.120243542,0.0572256148,0.0913363174,-0.0280844495,0.0419051647,0.339428872,0.0886347964,-0.0170885269,0.108171947,-0.455689579,0.346287429,0.0395866483,0.334155977,-0.273064494,0.0627391487,0.320319861,-0.355244219,-0.88543725,-0.420420557,-0.0118768103,0.00037523068,-0.108836561,-0.491851836,-0.414822966],[0.177953854,-0.0445777886,0.113130629,-0.369786471,0.129723415,-0.168003485,-0.0311756171,-0.426257163,0.131941676,-0.0903123245,0.030166341,-0.14001812,-0.146987483,-0.0827877671,-0.00961665064,0.108575344,-0.141549438,-0.0838082656,0.164847851,0.306738675,0.0386353396,0.161529481,0.185196444,-0.0126311835,0.14835985,-0.103250541,-0.0306353085,0.0453202315,0.28137362,0.0123877292,0.169584379,0.00639848225],[0.113387704,0.119497746,-0.0531777628,-0.0862323493,0.00398292905,0.283943653,0.105478011,-0.103266403,-0.000360043632,0.11625123,-0.0782831088,-0.0478685945,-0.0766358003,-0.00258463132,0.0515055768,-0.00240519061,0.0621515736,-0.0769364461,-0.0869236439,0.167999208,0.0104458323,-0.0232105609,-0.111805357,-0.0459282659,0.115875408,0.00340815051,0.154796124,0.0450383835,0.0268242639,-0.0517428257,0.0875504911,-0.00719695911],[0.0517982878,0.0767348036,0.102201574,-0.135974169,-0.0882810205,-0.153023839,0.192814052,-0.182817802,-0.120057702,-0.0029037334,-0.0304756407,-0.046957925,0.177492484,0.213464648,-0.0509260446,-0.0246995054,0.128588676,0.242879122,0.0324681997,-0.0819835439,0.0843449086,0.138550341,-0.255222023,0.212915212,-0.0854144096,0.156090543,0.115292966,-0.00469328882,-0.12624152,-0.0671626255,0.0141345644,-0.0334475823],[-0.0635067075,-0.0962107629,-0.0682915226,-0.0725605935,0.0639872774,-0.0960624591,0.0839039311,0.0357992686,0.0434646308,0.123676181,-0.0372069888,-0.0247539598,0.138506517,0.212377921,0.0549935251,-0.0882634893,-0.0878900811,0.154925227,-0.146177098,-0.0716322884,0.117105998,0.187386632,0.152566865,0.0702737868,0.0709205866,-0.00242211903,0.0573214702,0.0504224077,0.453835666,0.398741812,-0.0926740319,-0.137386367],[-0.0762292892,0.163221806,-0.110641241,0.0917458236,-0.113062926,0.0598661192,0.294200242,0.269345909,0.207540795,-0.335475475,0.149297476,-0.0988593474,0.11350584,-0.123089433,-0.130008712,0.0115986317,-0.1269245,0.0159963816,-0.0875058398,0.0875042602,0.12260104,-0.0344424918,-0.114336915,0.0588920973,-0.17601575,-0.127815843,0.185839698,-0.24093914,-0.0902058184,-0.0959090739,0.273867548,-0.0179265644],[0.0674182549,-0.00991612859,0.0893630981,-0.00700196903,0.148029909,-0.018447388,0.045804508,-0.187486678,0.292069823,-0.00520597771,0.217279837,-0.182608753,0.0735206753,-0.175896809,0.134463161,-0.236916944,0.175246611,0.0184184425,0.276810825,-0.139495254,0.166350067,0.0464655682,0.0660311133,0.0685355589,-0.00176056661,-0.00305567542,-0.247728527,0.00570682157,-0.0120403785,-0.00841328409,-0.268908322,0.0720865503],[-0.081079863,0.521601498,-0.0875112042,0.0753063709,-0.186451212,0.179560423,0.245031342,-0.0198913608,0.246982917,-0.0650454834,-0.25149408,-0.0723022521,0.133998647,-0.185777143,0.225134879,-0.208534569,0.0450488366,0.20674026,-0.0157836471,-0.457657635,-0.167156741,0.0682455748,0.074857153,-0.230103478,-0.0907258317,0.108867273,0.0719963685,0.228721291,0.160688937,-0.0520859137,0.0988730118,-0.0182346292],[-0.081679754,0.0633487925,0.0131319202,0.242609292,-0.157745853,-0.0315751024,-0.0424273051,0.105050407,0.00305626565,-0.276929229,-0.0358859375,-0.032034725,-0.017817514,-0.0412322506,-0.0190330073,0.00393000571,0.0616315193,0.154225558,-0.143735558,0.051373437,0.138586774,0.196325734,-0.00153989298,0.0726940706,-0.119857743,-0.00432942854,-0.142710656,-0.0857916847,-0.192410812,0.0702808499,0.0737556443,-0.0455507338],[0.0664823651,-0.028369261,0.0208004098,0.203962058,0.0552099273,0.0176474713,-0.145476997,0.142526105,0.0933246985,-0.205821738,0.293162733,0.0982831493,-0.00806106906,-0.0447965227,0.140342698,0.0674236193,-0.0462425128,-0.195030108,0.0813890398,0.09900143,-0.0492950156,-0.11135719,-0.0332521982,-0.099453494,-0.00978192221,-0.0464953333,-0.0716829449,-0.0685597211,-0.201699615,-0.23019588,-0.123033851,-0.06872572],[0.05300292,0.0678787902,0.0910792947,-0.023595605,-0.0565010309,-0.0993633419,0.176472887,-0.0764908046,-0.0494611859,0.0753734335,-0.0105100283,0.0828530043,0.0409356393,0.00608483097,-0.0892843008,-0.0382218212,-0.0201634355,0.0964001939,-0.100119442,-0.217773274,-0.240784675,-0.0489249639,0.0158497114,0.00833526347,0.065479733,-0.0522182733,0.048339799,0.283596009,0.00749841379,-0.193337366,0.0280588176,0.235842124],[-0.0495788641,0.32303673,-0.248994276,0.229177579,-0.0550205186,0.279500157,0.14369905,0.313325197,0.213835835,-0.276567638,-0.194730967,-0.257846743,-0.0958341286,-0.199662,-0.0594514422,-0.226196095,-0.0543433428,0.0464530438,-0.121580102,-0.0282554459,-0.115192488,0.0438028425,-0.139317364,-0.237950906,-0.0398837812,0.205214977,0.10873051,0.0646215454,-0.0154964356,-0.169710115,0.272737324,0.128999263],[-0.366383642,0.14488332,-0.627043486,0.0458760299,-0.066660881,0.117125317,0.208861619,-0.0147795528,0.0627448037,-0.301344514,0.0411982648,-0.0578663051,-0.10804376,-0.244070873,0.231857374,-0.0904966593,-0.328496337,0.0301889647,-0.107824355,0.12482322,-0.0936822072,-0.267451406,-0.00608028192,-0.380292803,-0.0750253797,0.216270477,0.214131102,-0.000132792789,-0.225244865,-0.277930707,0.147268668,0.281416446],[0.0300338175,-0.160009995,-0.0878626183,-0.0962749422,0.193525225,-0.000895114266,-0.0421593189,-0.159058392,0.00955378078,-0.106242754,0.0294204894,0.0495754108,-0.131634638,-0.104379751,-0.115437083,0.102963902,0.0326461717,-0.226897791,-0.197329134,0.0227592979,-0.0592245907,0.0818001404,-0.0370436497,-0.216286168,-0.0514302403,-0.0256619491,-0.0696923211,0.0442879647,-0.00567289954,0.471783131,-0.0321878493,-0.0237764567],[-0.0450259298,-0.215444222,0.0939173475,0.114114746,0.0112616224,-0.0704265162,0.180421546,-0.105086386,0.0203096196,-0.0284859184,0.184913322,0.127086267,0.013060173,0.0944035202,-0.0692964941,-0.0193548445,0.170105591,0.132621229,0.0115675796,0.138373017,-0.0654436126,-0.0958174691,0.149400502,0.0864063427,0.0951159,-0.0906607136,0.124121338,-0.0627282634,0.0768214911,-0.0088025853,0.024682302,0.200211316],[-0.109679878,0.184236154,-0.0625590235,0.00957184751,-0.0375619233,0.0976890847,-0.0391943343,-0.209837422,-0.0758187473,-0.0139776859,-0.0157635231,-0.159841597,0.092412509,-0.0308050066,-0.161169991,-0.179754034,0.0549852028,0.0949479416,0.00262942538,-0.160693794,-0.0311180297,-0.082372278,0.152617395,-0.0708777979,-0.0759135634,0.308799475,-0.114827633,-0.0815327317,-0.0606608503,0.213160276,-0.133006364,-0.195309892],[-0.0287253466,0.0927385464,0.0869589373,0.124824479,0.0223453548,-0.104184404,-0.114439398,-0.0497801267,-0.0322719403,0.00507330056,-0.171583503,0.0337616913,-0.015023428,0.0162882805,0.0626268461,-0.0037368855,-0.081094332,0.0409670174,-0.138613418,0.0320506655,0.0327826254,0.0228441339,-0.0964773074,0.110929526,-0.215770334,0.227978438,0.126582295,-0.168373302,0.0564737655,-0.0285211597,-0.0127491578,0.0202581044],[0.0359567627,0.117177226,0.00910099316,-0.0117055792,-0.0123852408,0.122443832,0.203871444,0.0912130475,0.15673995,-0.0769661739,0.0630742684,-0.0484339744,-0.226078406,0.0222829022,-0.0418251641,0.150384709,0.334307969,0.145248532,0.157270476,0.0804315284,0.0915223658,0.0261830762,-0.0736349821,0.0342583507,0.178958923,-0.0472056046,0.0627898723,0.123016402,0.118857808,-0.045337487,-0.0681453794,-0.00544716045],[-0.247249588,-0.0220103171,-0.0938076749,0.13936305,0.0837082565,0.179306522,-0.0404693447,0.395140916,0.141108513,-0.21008344,-0.162620887,-0.151525602,-0.159187153,-0.0557989478,0.0901626199,-0.103044927,-0.0947260782,0.0132197971,-0.308842689,-0.101104945,-0.0872436017,-0.11368113,-0.0726025999,-0.198155597,0.0169021729,0.248862013,0.00721921586,0.0737707391,-0.244346559,-0.149832562,0.277980924,0.0459106863],[0.247659937,0.0102672782,0.0906756148,-0.0919547379,-0.111465685,-0.331537485,0.0972987637,-0.153732389,-0.0629075319,0.107160486,-0.0270235222,0.00920999516,-0.0480009578,0.109884195,-0.25390929,-0.024809869,-0.0016380169,0.0136030065,0.191805124,-0.134374857,-0.010715222,0.156860933,0.0907053947,0.272086859,0.0258969516,0.0765248984,-0.0766901448,0.0771559477,0.043588452,0.0367977768,-0.361367315,0.0223687962],[-0.236742631,0.269218236,-0.0774230137,0.274339736,-0.114746243,0.430122435,0.00903397612,0.510550261,0.0225008633,-0.229862288,-0.239499986,0.161422446,-0.179929033,-0.306244016,0.00914327987,-0.170967951,-0.00650993967,0.0762002394,-0.186862051,0.0540828295,0.0118807722,-0.0931620672,-0.117529884,-0.101573266,0.0508165658,0.147210345,0.183144331,-0.0665473565,-0.25410682,-0.0675148517,0.128797665,0.0114190597],[0.284940213,-0.164693296,-0.00687527377,-0.381461203,0.0635769293,-0.20614551,-0.258055836,-0.16869013,-0.142950892,0.263566405,0.0431338288,-0.137329549,-0.104446232,0.136958003,0.0246511661,0.188119173,0.0382368006,-0.218458563,-0.0444759764,0.151343957,-0.0161801074,-0.0936040729,-0.112519778,-0.0173972435,0.0762847289,-0.0352754705,-0.270714402,0.00254701148,0.389083207,0.0497112684,-0.16680719,-0.0337542109],[-0.129329622,0.0978510976,0.0645775944,0.246642038,-0.146652088,0.100858852,-0.0744570792,0.182982266,0.0424532294,0.0404519364,-0.046592012,-0.0264223665,-0.016050484,-0.0879449174,0.321875364,-0.0159317087,-0.219943076,0.0510714576,-0.132106125,-0.0502345748,-0.0665166676,-0.0974119753,-0.136242598,-0.206322283,-0.251165509,0.12262322,-0.0410934277,0.068552807,-0.172206879,-0.313677102,0.0753252283,0.12726374],[-0.0727557465,0.00132287689,0.1529603,-0.215205416,0.0780021921,-0.0415510461,-0.00399732403,-0.266488165,-0.128835231,0.0189864319,0.161792159,0.114280067,0.183555558,0.184933379,-0.0251162276,0.177157328,0.186795965,-0.121473275,0.0263083205,0.299617589,-0.0254724249,0.28552115,-0.0411737598,0.163914815,0.150766879,0.0863333493,0.0123253679,0.0308237802,0.267477304,-0.00528499065,-0.135349378,-0.16131632],[0.118525021,-0.0948577002,0.172984451,0.0784834921,0.214050442,-0.108899273,-0.203937486,0.130040973,-0.0453086011,-0.124753319,0.0393418074,0.0151561657,-0.0254803803,-0.0124732591,0.0157323871,-0.233024985,0.0352529399,0.193695933,-0.0724659562,-0.268618554,-0.243190631,0.155171856,0.148191318,0.0989008546,-0.0702551603,0.171039537,0.0603557117,-0.0815225765,-0.201928288,0.0876429379,-0.198100403,-0.053325776],[0.218266547,-0.109256454,-0.166738674,0.169972956,0.0324734524,-0.0650546178,0.0729427561,-0.0176025964,-0.339321315,-0.15743722,-0.0200131256,-0.0382377505,-0.120340608,-0.0426395573,0.111469582,0.0702111796,-0.0117523652,-0.157809392,0.157114893,-0.134027615,0.107834645,-0.0542628579,0.0932027176,-0.139515132,-0.127717823,-0.0435159877,-0.0160257947,-0.222993106,-0.268505931,-0.0194594879,-0.187394023,0.187954992],[-0.0324788317,-0.00316768838,-0.0203003623,0.00459193997,-0.0346646309,-0.0193250086,0.307457447,0.125501528,0.121138461,0.0789179876,0.168196619,0.0177812222,-0.0245940313,0.0125919208,0.273206949,-0.124998823,0.0564548597,-0.111625604,0.0871511251,0.0989805609,0.154817328,-0.192148834,0.0868453905,0.0491827577,-0.0534310639,-0.109780326,0.0703063831,-0.145992771,0.0785774663,0.0873941407,0.0427788794,0.104570292],[-0.0806419179,0.0202943254,-0.0631453171,-0.107488699,0.168749854,0.014948383,-0.052643016,0.0810210109,0.0675487369,-0.138734728,0.194610864,-0.0856539533,0.0998396724,0.0347464085,0.0117700379,-0.0327200033,0.0433187969,0.193616718,-0.0386658385,0.00416320749,0.0671396181,-0.200512767,-0.0281431992,-0.0367960334,0.13137491,-0.0408366434,0.00957132597,0.118653595,0.0988596901,0.0253318846,0.0663860291,0.161920056],[-0.0488798097,-0.347162992,-0.0959166363,-0.234576553,0.0681697726,0.0534940511,-0.109328635,-0.368166268,-0.244034827,0.0338939354,0.154827908,-0.0571523532,0.196570098,0.00899762474,0.157989845,0.0234209746,0.161056682,-0.0290763397,0.0442532673,-0.218026519,0.181185931,-0.117874898,-0.354435086,-0.00687224651,-0.246248275,-0.292491853,0.0284494292,-0.183219761,0.0757673234,0.0540949479,0.0333226509,-0.207847148],[-0.168122903,-0.153389096,0.102738298,-0.0391446128,-0.16546984,0.175900638,0.155741349,-0.181633279,0.0324012935,0.188465446,-0.150564328,0.10839244,-0.269735008,-0.0871231854,0.0314034186,-0.0491811261,0.0150848441,0.162537187,-0.0477386191,-0.212255076,0.0483379066,0.0747556612,-0.554611623,-0.282467455,-0.472674727,-0.163301826,0.197833449,-0.0585119687,-0.172867239,0.012148656,-0.0854276195,0.0223799068],[0.00203000894,0.115787528,-0.050470829,0.229717001,-0.103793964,0.273556232,0.0364712588,-0.00263690064,0.141034529,-0.0930764601,0.0800832883,-0.098709695,-0.0281435456,-0.285377175,0.0716712549,-0.10274177,-0.0915492401,-0.135395125,0.0395542569,-0.145091072,0.132738069,-0.121166833,0.0324776769,-0.102724411,-0.341163546,-0.207700029,0.175608665,-0.0510869697,-0.117752068,-0.0898123831,0.159062907,0.128939494],[0.168816358,-0.224047929,0.0743355826,-0.255610615,-0.00794047303,-0.342779011,-0.223233536,-0.147446498,-0.0744032636,0.122652806,0.075758338,-0.0329020955,0.0918937102,0.126572877,-0.162801713,0.00179061492,0.0438174531,0.0297062527,0.0537527576,0.124892235,0.0252865832,0.0392151289,-0.0558727793,0.0890157074,-0.175120384,-0.0900780782,-0.249039307,0.0332284383,0.0564637408,0.0587932467,-0.0364500694,0.0730941966],[-0.051601544,-0.0387509093,-0.0311285239,0.0965571254,-0.0438333452,-0.0958587378,-0.201301739,0.194976687,-0.0264551025,-0.112571694,0.0765066668,-0.061693497,-0.109728321,0.257421404,-0.310194075,0.0216581132,-0.233832672,-0.00923064537,-0.0361211076,-0.0402976088,-0.0471672453,0.0535923168,-0.0939899459,-0.159406319,-0.0401080139,0.167440787,0.0672404319,-0.200079307,-0.0702351257,-0.0712675974,-0.0545668118,-0.0337414555],[0.215707988,0.0912546739,0.031049002,-0.0312497299,0.01353007,-0.0968039557,-0.112205371,0.000303343171,0.010499021,0.0772259012,-0.151023388,-0.0380798727,0.218224153,-0.0593895279,0.0499884561,-0.0531565994,0.218497992,0.0189474169,-0.26799646,0.0956472233,0.0352222323,-0.0311902836,-0.0249412656,-0.0270038042,0.0602708608,-0.00366181973,-0.0258683767,-0.30951491,-0.118729182,-0.129588515,0.0975904018,0.208611816],[-0.117638469,0.358483374,-0.0043665343,0.0399936773,0.0480519682,0.259482622,0.0382831953,0.272789687,0.128913984,-0.110928938,0.028224973,0.0667168126,-0.0357641689,-0.172405303,-0.0159118827,-0.148459509,0.272954077,-0.0634952411,-0.11208833,0.200461015,0.139764115,0.102081232,-0.0204237457,0.224247292,0.0426068939,-0.110348612,-0.0873278305,0.145242408,-0.0173057038,0.235657528,0.00253102952,-0.0876238197],[0.0647404492,-0.106040619,0.152818277,-0.181867898,-0.118325636,-0.104499176,-0.026380891,-0.320572108,-0.0367558226,0.393454939,-0.0149981696,0.0264743418,0.118357219,-0.112001926,-0.136868194,0.23171559,0.0117056351,-0.147653565,-0.00892952736,0.0269888844,0.0793977901,0.0337991342,0.0898731723,0.285063714,0.114965372,-0.268778056,0.011348322,0.03175053,0.493296891,0.05839229,-0.00713264383,-0.131865546],[0.0193085726,-0.142660007,-0.0210956447,-0.109811068,-0.068397522,0.0590523891,0.0183030218,0.327466846,0.130793571,-0.00669125421,-0.133619532,-0.124666162,-0.180358723,-0.0807565898,-0.0574715957,0.145919159,0.17607668,0.000234742445,-0.011016177,0.336650252,0.0357616879,-0.16212374,-0.126023263,-0.156035781,-0.0737591162,0.115870453,0.183718786,0.0843659118,-0.0135329906,-0.129501581,0.119358845,0.134507135],[0.179177493,-0.126529664,0.200542048,0.0293101538,-0.0112146139,-0.15288046,0.0650678426,-0.0288611073,-0.163378999,-0.164482072,-0.119107991,-0.0527791232,0.0742081925,-0.047918193,-0.0675119758,-0.0637294129,-0.0436870605,-0.290527582,-0.141338587,-0.167231694,-0.173316821,-0.0560556054,-0.196373925,-0.158155262,0.161792696,0.171585083,-0.20861657,-0.138885289,-0.0608220808,-0.149497807,0.0354123749,0.220085979],[-0.37425375,0.0171299186,-0.369692296,0.221277401,-0.306093693,0.160602167,0.286595047,0.114128672,0.190718308,-0.405235767,-0.103930645,-0.216312945,-0.154735148,-0.223961219,0.259009093,-0.0360507779,-0.366842955,0.180650607,-0.105788544,-0.250530332,-0.208847001,-0.306669414,-0.391985118,-0.2123321,-0.143606544,0.625449359,0.129555508,-0.0186201502,-0.107668504,-0.230146766,0.202160373,0.308857709],[-0.468356282,0.0104386983,-0.268174291,-0.0884894431,-0.0681164488,-0.136269704,0.374926239,0.162229091,0.0683113188,-0.482484132,-0.0193978548,0.112208106,-0.136312172,-0.609302878,-0.0222163741,-0.0946843326,-0.252201259,0.074449636,-0.255816787,0.0941735581,0.0276586097,-0.39322567,-0.527595878,-0.228963479,-0.382104427,0.960828006,-0.0712670684,-0.000414449343,-0.342755169,-0.570454538,0.074318029,0.622240365]],
bias:[-0.243768722,-0.419125885,-0.2297111,-0.340189248,-0.420658052,-0.0585642569,0.0178827606,-0.23706153,0.066692546,0.0708552524,-0.389333367,0.113423496,-0.391567588,-0.0640577227,-0.251219362,-0.543046892,-0.848718643,-0.746950626,-0.233672693,-0.286409318,-0.467479706,-0.357391268,-0.375372261,-0.0165974088,-0.450979143,-0.336829305,-0.116995722,-0.745255947,-0.0811931565,-0.134204522,-0.167655677,-0.336378306],
middle:[[0.390352458,-0.0869351402,0.150462881,0.0923274085,0.224526837,0.354058295,-0.0140623311,-0.171307176,0.113589108,0.270859867,0.448528439,-0.184068114,0.213196829,0.217077732,-0.0956904367,0.141654029],[-0.0367733873,0.0472072922,-0.225438073,-0.0574343391,-0.556016803,-0.258038342,-0.103202581,0.106172569,0.280982226,0.333150536,0.0197784565,-0.369137585,-0.299737781,-0.509383798,0.0160686765,-0.192833647],[0.286690801,-0.391258299,0.144189626,0.0454923175,-0.358027428,-0.109469086,0.335158527,-0.382230639,0.251544923,0.0832277909,0.320270121,0.285520136,0.0938915908,0.00403812109,0.133929059,-0.126571611],[-0.369241774,0.100433439,-0.0618308447,-0.104589514,0.211029157,-0.635892689,-0.402355731,-0.440956771,0.0798532963,-0.0118029304,-0.206285954,-0.0985281616,0.372995794,-0.109029792,0.162702113,-0.447698861],[0.12491788,0.0703366771,0.172020301,0.195579946,-0.022323722,0.0362545252,0.0808071643,0.157627434,0.243280396,0.263427675,-0.287213743,-0.456709266,-0.129969046,-0.416424572,-0.0789276809,0.411967665],[-0.327644855,0.0633189082,-0.256152183,0.0998730808,-0.365437716,-0.136157006,-0.0734602287,-0.166941091,-0.0548173822,-0.259556472,0.197140038,0.133131802,-0.13696456,-0.183715001,0.533594012,0.11467801],[0.0763546601,-0.306818902,-0.131002367,0.0504647195,-0.192808092,-0.00537402835,-0.410210222,-0.189290985,-0.425772548,-0.482805848,-0.31885621,0.132573336,0.332719803,0.0813183039,0.032597445,-0.168936148],[-0.217314571,0.167521372,-0.142723382,0.21954006,-0.0949212164,-0.0644447058,0.114032261,-0.717594683,-0.137953401,-0.0534045026,0.0212286953,0.205394641,0.248485938,0.0304769371,0.17983979,-0.013753172],[0.280198604,0.0455426686,-0.121838234,0.0211005993,0.0193013642,-0.230921313,-0.524929047,-0.349184126,-0.395344257,-0.850291789,-0.1039377,-0.0253072437,0.0799470097,-0.376760215,0.0435963161,0.0100965789],[-0.186782956,-0.105282582,-0.0667033345,-0.0514668934,-0.101748005,-0.34334743,-0.32442078,0.113357395,0.138520122,-0.178441048,-0.147632003,-0.0347185135,-0.590461552,0.31075561,-0.322684705,-0.0908446983],[0.172118053,-0.159672305,-0.0782714263,-0.0541709624,0.238282204,-0.148176223,0.254130065,0.0879285261,0.232245758,0.249411091,-0.238098428,0.0999324173,0.124657892,0.152840108,-0.0407750607,-0.0675266013],[-0.0715428591,-0.511400044,0.129114717,-2.47724199,-0.775602579,-0.329217494,0.0744165033,0.10737662,-0.170973599,-0.128812343,0.152537286,0.066214025,-0.205128759,-0.0976952463,-0.180394307,-0.287240654],[-0.0628091618,0.334034234,-0.222779498,-0.1303204,-0.249673977,-0.244212314,0.128760085,-0.244025379,-0.245249182,0.134804681,-0.102503069,-0.0197331756,-0.191115096,0.0427528434,-0.306514472,-0.167704731],[0.201184094,-0.587084472,0.13362965,0.2827411,-0.105787776,-0.251364887,-0.100606903,-0.162119105,0.0160760656,0.0630992502,-0.075926967,0.13099812,-0.15119116,-0.222386777,0.0661071017,-0.517207563],[0.203508168,-0.26918301,0.0173664745,-0.492341369,-0.210291758,-0.586686075,-0.790479898,-0.74388665,-0.0101471236,-0.365937531,-0.345930845,-0.0887733325,-0.0221634023,-0.143497869,-0.282753617,0.263801128],[-0.119413882,-0.210059568,-0.227186263,-0.399044663,-0.113348804,0.0786793232,-0.166094571,0.0196087398,-0.118297815,0.0252846871,-0.664573073,0.312690675,0.115928471,0.00907947775,-0.25284037,-0.0386026129],[0.0579833277,0.190817475,-0.0643129572,-0.0948188677,-0.389459938,-0.0368030854,0.438330919,-0.0153060742,0.421124846,0.25581494,0.0737597123,0.0319950916,-0.292768419,0.120332539,0.398574561,0.31236124],[0.496228784,0.343617797,-0.194058686,-0.06987492,0.0476226956,0.313483357,0.305198818,-0.626048326,-0.128140494,-0.14989534,-0.787481725,-0.352306426,-0.477627337,-0.125704437,-0.18977882,0.291855901],[0.0169661753,-0.214140579,0.129647851,-0.295275658,0.0442271121,0.244412914,0.403549731,-0.00454559177,0.282629669,-0.147379562,-0.167239994,-0.0675836056,0.206286296,0.0743931308,-0.243811384,0.127868891],[-0.356390953,-0.326645941,0.0882482603,0.173699602,0.0366573445,-0.0522163175,-0.0526990183,0.390694857,0.0150876185,0.244269028,0.00854851492,0.0375398658,0.00136586011,-0.00285355747,0.0115699545,-0.0452943668],[-0.134765789,0.207741752,-0.375812173,-0.449813336,0.252492964,0.0353105478,-0.0362698436,0.0109519511,-0.280260712,0.11968863,-0.643641651,-0.261719942,0.00328241428,-0.0732398704,-0.168667033,0.327710003],[-0.25074324,0.0618187785,0.329112619,-0.0881877169,-0.218387693,-0.101396106,-0.10213536,0.0894304141,-0.66436106,0.0893005878,-0.083461985,0.0281315688,-0.0447579734,-0.000866594724,0.0922288448,-0.421425402],[-0.051208768,-0.76918596,0.0564818531,0.0453694239,0.109736875,0.326945126,0.03161994,0.0608158596,-0.25773561,-0.118434042,0.271757573,-0.612309575,0.0608794428,-0.266513973,-0.496207118,-0.313953698],[-0.14365077,0.0810571238,0.188297778,0.101848714,-0.0501538143,0.0231194962,-0.0829925984,-0.510486543,0.0806915015,-0.125046954,-0.00193394127,-0.145444855,-0.427116275,0.201687664,-0.264578909,-0.220442683],[-0.151464611,-0.490611792,0.10464482,-0.485990256,-0.278567433,0.217412621,-0.476367474,-0.156438172,-0.531150281,0.00263969088,0.186922014,-0.114376888,0.157391891,0.169081464,-0.177805871,-0.780705988],[-0.0831859931,-0.55159688,-0.41137448,-0.0123583963,0.0790705159,-0.602846026,-0.570109367,-0.260750324,-0.1708529,-0.751978755,-0.416415066,0.381623238,0.185452908,-0.421013325,-0.580604196,-0.374095798],[-0.12319205,0.0349320136,-0.153340712,0.254806161,0.210590199,-0.158614829,-0.194856212,-0.178708211,-0.580634952,-0.191586345,0.228910372,0.0220839158,-0.373850554,-0.206807703,-0.143311918,-0.0623129271],[0.233245358,-0.400593072,0.347558498,0.39781183,-0.275657624,0.499319673,0.314120084,0.250375032,0.130122587,-0.0516836569,0.0566915274,0.235526919,0.16295363,-0.150095418,0.046529904,0.109399423],[-0.190709844,-0.261061579,0.116336398,-0.0698104724,-0.246101886,0.0452251658,0.0787005574,0.0375112481,-0.115776055,-0.330703169,0.0411876664,-0.190258652,-0.302242249,-0.0106584672,-0.445244253,-0.172318012],[0.134474903,-0.281840444,-0.2763502,-0.0423170663,0.0114462413,0.12528643,-0.0054327012,0.0572450235,-0.113930903,0.199275777,-0.248419225,-0.155058697,0.00217113155,0.00172583084,-0.481584966,0.00856131781],[-0.450493246,0.0871741176,0.0973916948,0.0859473944,0.285662621,-0.460952818,-0.010032272,-0.69627279,0.135703117,0.492918938,-0.019100586,-0.0698294342,0.073689796,-0.384313256,-0.035458412,0.217134356],[-0.304754972,-0.126233727,-0.244325265,-0.0474403873,-0.0986457914,0.0558977462,-0.159400001,-0.310307115,-0.0489388406,-0.38253656,0.027808737,-0.010893805,-0.0875409842,-0.256211698,-0.429918468,0.34223637]],
offset:[-0.297877461,-0.169018298,-0.210615739,-0.0794272572,-0.216508925,-0.365497202,-0.535874963,-0.116652764,-0.278783619,-0.330265343,-0.288655102,0.185574636,-0.24050644,0.0208221935,-0.0556068979,-0.363665819],
out:[[-0.100023396,-0.0937268734,-0.0995440185,-0.130493551,-0.106132858,-0.0735011995],[0.135954306,0.127611846,0.130968943,0.0274195243,0.137715518,0.0832103193],[0.0631254464,-0.0269315597,-0.000841219618,-0.119746238,0.0572882444,-0.121422775],[0.0187485926,0.0266144238,0.0168225002,0.153801098,0.0182060208,0.0375305749],[-0.0445268005,-0.0517597198,-0.0434101298,-0.179209828,-0.048120454,-0.048922047],[0.0784601718,0.129490197,0.112733766,0.102539644,0.0817246065,0.195186988],[0.0702360198,0.0546189509,0.0554102324,0.166236788,0.0689822137,0.0337404087],[0.0540480427,0.0523615181,0.055098433,0.122453406,0.0445729047,0.0114803407],[0.103635691,0.0752343684,0.0817453414,0.131087735,0.0981739759,0.0488808304],[-0.0818699002,-0.0261426717,-0.0346373543,-0.258843631,-0.0721446425,0.00726424158],[-0.111834824,-0.0218430106,-0.0497882254,-0.0463558771,-0.140317485,0.0452693477],[-0.0634705201,-0.0314498618,-0.0358441845,-0.0172866061,-0.0609609485,0.000163503573],[-0.0362141244,-0.0379546471,-0.0393154062,-0.106536679,-0.0345752314,-0.0511479601],[-0.0965958685,-0.107236035,-0.104328044,-0.0822120234,-0.109580517,-0.048250027],[-0.0247833095,-0.0937782526,-0.0924919695,0.0254518334,-0.0185405798,-0.0821912512],[-0.0667889565,-0.0359606072,-0.0440792069,-0.149490699,-0.0770802572,-0.0327798389],[-0.0116414847,0.0153012993,0.0165591929,-0.0572060347,-0.00873260014,0.034952607],[0.133913741,0.145428732,0.151304543,0.165320113,0.108876303,0.137401491],[-0.0592022091,-0.0820179582,-0.0766007751,-0.0810168013,-0.0552267767,-0.074590005],[-0.0925722569,-0.0718571395,-0.0724174976,-0.0617784485,-0.0956458151,-0.040255744],[-0.0950335339,-0.0733241066,-0.0736164078,-0.0668837205,-0.0987306535,-0.0949828029],[-0.0104576927,0.0199933816,0.0232233629,-0.226765111,0.00565027632,0.0853066519],[-0.0649465024,-0.114466608,-0.0984296128,-0.140576079,-0.0782219619,-0.160722896],[-0.144285381,-0.105840303,-0.112292893,-0.187908173,-0.147730902,-0.0747083724],[-0.0151518406,-0.0286735538,-0.0243039168,-0.0731419921,-0.021812778,-0.0338916667],[0.0801220313,0.0946588442,0.0895638838,0.250614643,0.0770907179,0.0645814389],[0.0964912549,0.0673591718,0.0754897743,0.0517917052,0.090359211,0.0187379643],[0.0982682034,0.0127578881,0.0113054076,0.0167824626,0.0915649459,-0.0146805933],[-0.110046282,-0.120441198,-0.111031391,-0.15027304,-0.107325748,-0.118467107],[-0.0797376931,-0.0532139912,-0.0559038706,-0.133099928,-0.0782078281,-0.0465676934],[0.100907095,0.0954415798,0.0833562836,0.145757154,0.0938014016,0.0826054513],[0.0477119684,0.0140133761,0.0146247605,0.226744145,0.0457617864,0.0162408203],[-0.108100891,-0.0913571492,-0.0937824026,-0.169798106,-0.0852830112,-0.0719800964],[-0.0933912024,-0.0675559193,-0.109672889,0.184679136,-0.0689628646,-0.174208343],[0.00752762612,0.00885914359,0.00718755228,-0.217004791,0.0208279397,-0.0560780987],[0.280367821,0.292138964,0.292821139,0.280415893,0.250712067,0.102289714],[0.101058401,0.0895351097,0.108644933,0.111267917,0.0237812623,-0.0468224026],[-0.150411382,-0.105723701,-0.120461345,-0.349180371,-0.152401835,-0.0909933448],[-0.354673713,0.050145328,0.0138370581,-0.140930966,-0.329111338,0.0288919918],[-0.101815999,-0.198321447,-0.148380846,-0.00551041216,-0.0982997492,-0.0904420838],[-0.237721339,-0.144107059,-0.136793479,-0.306006908,-0.20590581,-0.0698073059],[-0.139384121,-0.123293966,-0.134008095,-0.0127698081,-0.137315825,0.0120251589],[-0.0676494911,-0.0501715951,-0.0540223531,-0.156170145,-0.0710641071,-0.0275810007],[-0.0609311983,-0.170072466,-0.153658152,-0.0557252765,-0.0563391782,-0.118119627],[0.167344913,0.00655210949,0.035331592,0.231607988,0.164537027,0.0338020884],[0.0309228562,0.133092061,0.11152225,-0.0996705219,0.0217981916,0.121903151],[0.116290063,0.101551712,0.0958288908,0.290537894,0.118585482,0.0979973525],[-0.180392519,-0.0741347894,-0.0890926197,-0.255313307,-0.182314113,0.0287290458]],
shift:[-0.0440894328,-0.0577064306,-0.0598352775,0.0661374852,-0.0599396788,-0.124694943]
};
