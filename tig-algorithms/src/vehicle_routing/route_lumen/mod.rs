// route_lumen - vehicle routing with time windows.
// A hybrid genetic search runs on the whole instance: offspring are made by exchanging runs of routes
// between two parents and improved by a granular local search that prices capacity and time-window
// excess with penalties adapted to the share of feasible offspring. The best plan is then improved in
// phases: neighbouring routes are grouped, each group is searched as a smaller instance of its own, and
// the joined result goes back into the whole-instance population. The effort per group grows in tiers.
// On x86-64 with AVX2 the local search sifts neighbours eight at a time; the result is the same without.
// A stop rule ends a run once the target quality is reached, or gives it up when the gain that usually
// remains at that point cannot reach the target.
use anyhow::{anyhow, Result};
use rand::{rngs::SmallRng, Rng, RngCore, SeedableRng};
use serde_json::{Map, Value};
use tig_challenges::vehicle_routing::*;

// Effort of the group searches over a run of phases.
struct Tier {
    phases: usize,
    // population kept and offspring added before the population is cut back
    mu: usize,
    lambda: usize,
    // fresh plans at the start, offspring, and offspring without a new best before the search ends
    fresh: usize,
    iters: usize,
    stall: usize,
    // customers per group
    group: usize,
    // the current routes of the group join the population late
    hold: bool,
}

const fn tier(phases: usize, mu: usize, lambda: usize, fresh: usize, iters: usize, stall: usize, group: usize, hold: bool) -> Tier {
    Tier { phases, mu, lambda, fresh, iters, stall, group, hold }
}

// Built-in settings of one instance size.
struct Track {
    nodes: usize,
    // target quality: saving against the greedy plan, in millionths of its length
    target: u32,
    phases: usize,
    // further phases at the last tier's effort for plans that are still in reach of the target after the last phase
    extra: usize,
    tiers: &'static [Tier],
    // gain that usually remains: after the fresh plans, after the whole-instance search, after each phase
    gains: &'static [u32],
}

// One entry per instance size; other sizes use the nearest one.
// Tier columns: phases, mu, lambda, fresh, iters, stall, group, hold.
const TRACKS: [Track; 5] = [
    Track {
        nodes: 600,
        target: 202533,
        phases: 40,
        extra: 29,
        tiers: &[tier(8, 12, 6, 5, 400, 5000, 120, false), tier(18, 10, 5, 10, 1280, 320, 200, true), tier(14, 10, 5, 10, 2000, 480, 200, true)],
        gains: &[
            69129, 28878, 18673, 14059, 12613, 10700, 10454, 9716, 8982, 8845, 7462, 6992, 6324, 5652, 5343, 4657, 4205, 4072, 4020, 3678, 3535,
            3304, 3029, 3016, 2824, 2824, 2750, 2385, 2071, 1685, 1608, 1559, 1365, 1308, 1095, 1074, 968, 800, 800, 800, 800, 800,
        ],
    },
    Track {
        nodes: 800,
        target: 189833,
        phases: 40,
        extra: 14,
        tiers: &[tier(8, 12, 6, 5, 400, 5000, 120, false), tier(18, 10, 5, 10, 1280, 320, 200, true), tier(14, 10, 5, 10, 2000, 480, 200, true)],
        gains: &[
            74567, 34965, 22290, 17617, 13935, 12523, 11002, 10258, 9340, 8983, 8355, 7733, 7084, 6330, 6181, 5530, 5188, 4920, 4697, 4350, 4217,
            3952, 3886, 3655, 3520, 3501, 3267, 3267, 2991, 2895, 2402, 2130, 1722, 1604, 1470, 1323, 1200, 1200, 1200, 1200, 1200, 1200,
        ],
    },
    Track {
        nodes: 1000,
        target: 181624,
        phases: 40,
        extra: 14,
        tiers: &[tier(8, 12, 6, 5, 400, 5000, 120, false), tier(18, 10, 5, 10, 1280, 320, 200, true), tier(14, 10, 5, 10, 2000, 480, 200, true)],
        gains: &[
            71659, 41827, 26203, 19254, 16524, 15956, 13065, 11885, 10033, 9492, 8393, 7229, 7229, 7229, 7016, 6756, 6635, 6013, 5641, 5074, 4926,
            4786, 4768, 4768, 3551, 3477, 3449, 3430, 3272, 2553, 2349, 1906, 1906, 1853, 1853, 1817, 1413, 1413, 1073, 1073, 1000, 1000,
        ],
    },
    Track {
        nodes: 2000,
        target: 151171,
        phases: 40,
        extra: 29,
        tiers: &[tier(8, 12, 6, 5, 400, 5000, 120, false), tier(18, 10, 5, 10, 1280, 320, 200, true), tier(14, 10, 5, 10, 2000, 480, 200, true)],
        gains: &[
            66695, 46181, 27223, 20165, 15699, 13659, 12399, 11271, 10707, 10213, 8826, 7986, 7221, 6283, 5734, 5521, 5226, 5006, 4923, 4642, 4497,
            4221, 4062, 3881, 3665, 3582, 3392, 3152, 2975, 2843, 2709, 2404, 2074, 1855, 1693, 1580, 1500, 1500, 1500, 1500, 1500, 1500,
        ],
    },
    Track {
        nodes: 3000,
        target: 138407,
        phases: 40,
        extra: 14,
        tiers: &[tier(8, 12, 6, 5, 400, 5000, 120, false), tier(18, 10, 5, 10, 1280, 320, 200, true), tier(14, 10, 5, 10, 2000, 480, 200, true)],
        gains: &[
            66036, 48992, 29925, 22765, 18361, 16233, 14516, 12542, 11813, 10972, 10016, 9112, 8420, 7230, 6950, 6576, 6227, 5765, 5677, 5527, 5366,
            5244, 5087, 4861, 4461, 4348, 4143, 3699, 3512, 3054, 2524, 2176, 2022, 2000, 2000, 2000, 2000, 2000, 2000, 2000, 2000, 2000,
        ],
    },
];

// Whole-instance search: population, fresh plans and offspring.
const MU: usize = 12;
const LAMBDA: usize = 6;
const FRESH: usize = 20;
const ITERS: usize = 600;
// Solutions that count as elite in the biased fitness, and nearest solutions in the diversity measure.
const ELITE: usize = 2;
const CLOSE: usize = 2;
// Neighbours per customer in the local search.
const NEIGHBOURS: usize = 20;
// Exchange partners per customer, taken from this share of the customers closest in demand.
const PARTNERS: usize = 15;
const PARTNER_POOL: f64 = 0.3;
// Penalties are adapted every so many offspring towards this share of offspring without excess.
const ADAPT_EVERY: usize = 20;
const FEASIBLE_SHARE: f64 = 0.4;
const PENALTY_UP: f64 = 1.3;
const PENALTY_DOWN: f64 = 0.7;

impl Track {
    fn nearest(nodes: usize) -> &'static Track {
        TRACKS.iter().min_by_key(|t| t.nodes.abs_diff(nodes)).unwrap()
    }
    fn tier(&self, phase: usize) -> &Tier {
        let mut end = 0;
        for t in self.tiers {
            end += t.phases;
            if phase < end {
                return t;
            }
        }
        &self.tiers[self.tiers.len() - 1]
    }
}

// Stop rule: the target quality, the margin above it that ends the run, and the track's remaining gains.
struct Stop {
    target: f64,
    above: f64,
    gains: &'static [u32],
}

impl Stop {
    fn reached(&self, q: f64) -> bool {
        q >= self.target + self.above
    }
    // the usual gain from this stage on does not reach the target
    fn out_of_reach(&self, stage: usize, q: f64) -> bool {
        self.gains.get(stage).map_or(false, |&g| q + f64::from(g) < self.target)
    }
}

// A vector indexed without bounds checks.
#[derive(Clone, Default)]
struct Arr<T>(Vec<T>);

impl<T> core::ops::Deref for Arr<T> {
    type Target = Vec<T>;
    #[inline(always)]
    fn deref(&self) -> &Vec<T> {
        &self.0
    }
}

impl<T> core::ops::DerefMut for Arr<T> {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut Vec<T> {
        &mut self.0
    }
}

impl<T, I: core::slice::SliceIndex<[T]>> core::ops::Index<I> for Arr<T> {
    type Output = I::Output;
    #[inline(always)]
    fn index(&self, i: I) -> &I::Output {
        unsafe { self.0.get_unchecked(i) }
    }
}

impl<T, I: core::slice::SliceIndex<[T]>> core::ops::IndexMut<I> for Arr<T> {
    #[inline(always)]
    fn index_mut(&mut self, i: I) -> &mut I::Output {
        unsafe { self.0.get_unchecked_mut(i) }
    }
}

struct Inst {
    n: usize,
    d: Vec<i32>,
    dem: Arr<i32>,
    ready: Arr<i32>,
    due: Arr<i32>,
    svc: i32,
    cap: i32,
    fleet: usize,
    nbr_flat: Arr<u32>,
    nbr_k: usize,
    segs: Vec<Seg>,
    xy: Vec<(f64, f64)>,
    // distances are the rounded straight-line distances between the stops, so a detour is never shorter than
    // the direct leg by more than 1
    plane: bool,
    // dist(a, b) == dist(b, a) for all stops
    sym: bool,
}

impl Inst {
    fn new(c: &Challenge) -> Self {
        let n = c.num_nodes;
        let mut d = vec![0i32; n * n];
        for i in 0..n {
            d[i * n..(i + 1) * n].copy_from_slice(&c.distance_matrix[i]);
        }
        let xy: Vec<(f64, f64)> = c.node_positions.iter().map(|&(x, y)| ((x - c.node_positions[0].0) as f64, (y - c.node_positions[0].1) as f64)).collect();
        let mut plane = c.node_positions.len() == n;
        for i in 0..n {
            for j in 0..n {
                if !plane {
                    break;
                }
                let (dx, dy) = ((c.node_positions[i].0 - c.node_positions[j].0) as f64, (c.node_positions[i].1 - c.node_positions[j].1) as f64);
                plane = d[i * n + j] == dx.hypot(dy).round() as i32;
            }
        }
        let mut p = Inst::build(d, c.demands.clone(), c.ready_times.clone(), c.due_times.clone(), c.service_time, c.max_capacity, c.fleet_size, xy);
        p.plane = plane;
        p
    }
    // the depot and the given customers only, numbered 1.. in the given order
    fn sub(&self, cust: &[u32], fleet: usize) -> Self {
        let ids: Vec<usize> = core::iter::once(0).chain(cust.iter().map(|&c| c as usize)).collect();
        let m = ids.len();
        let mut d = vec![0i32; m * m];
        for (i, &a) in ids.iter().enumerate() {
            for (j, &b) in ids.iter().enumerate() {
                d[i * m + j] = self.dist(a, b);
            }
        }
        let pick = |v: &Vec<i32>| ids.iter().map(|&i| v[i]).collect::<Vec<i32>>();
        let mut p = Inst::build(d, pick(&self.dem), pick(&self.ready), pick(&self.due), self.svc, self.cap, fleet, ids.iter().map(|&i| self.xy[i]).collect());
        p.plane = self.plane;
        p
    }
    fn build(d: Vec<i32>, dem: Vec<i32>, ready: Vec<i32>, due: Vec<i32>, svc: i32, cap: i32, fleet: usize, xy: Vec<(f64, f64)>) -> Self {
        let n = dem.len();
        let (dem, ready, due) = (Arr(dem), Arr(ready), Arr(due));
        let mut p = Inst { n, d, dem, ready, due, svc, cap, fleet, nbr_flat: Arr(Vec::new()), nbr_k: 0, segs: Vec::new(), plane: false, sym: false, xy };
        p.sym = (0..n).all(|i| (0..i).all(|j| p.d[i * n + j] == p.d[j * n + i]));
        p.segs = (0..n).map(|c| Seg::node(&p, c)).collect();
        // nearest customers by distance plus waiting and lateness if one is served right after the other
        let k = NEIGHBOURS.min(n.saturating_sub(2)).max(1);
        let mut nbr = vec![Vec::new(); n];
        let mut tmp: Vec<(i64, u32)> = Vec::with_capacity(n);
        for i in 1..n {
            tmp.clear();
            for j in 1..n {
                if j == i {
                    continue;
                }
                let dij = p.dist(i, j) as i64;
                let a = (p.ready[i] + p.svc) as i64 + dij;
                let wait_ij = (p.ready[j] as i64 - a).max(0);
                let late_ij = (a - p.due[j] as i64).max(0);
                let b = (p.ready[j] + p.svc) as i64 + dij;
                let wait_ji = (p.ready[i] as i64 - b).max(0);
                let late_ji = (b - p.due[i] as i64).max(0);
                let c1 = 10 * dij + 2 * wait_ij + 10 * late_ij;
                let c2 = 10 * dij + 2 * wait_ji + 10 * late_ji;
                tmp.push((c1.min(c2), j as u32));
            }
            if tmp.len() > k {
                tmp.select_nth_unstable(k);
                tmp.truncate(k);
            }
            tmp.sort_unstable();
            nbr[i] = tmp.iter().map(|x| x.1).collect();
        }
        p.nbr_k = n.saturating_sub(2).min(k);
        // spare entries so that three groups of eight can be read from the start of any list
        p.nbr_flat = Arr(vec![0u32; n * p.nbr_k + 24]);
        for i in 1..n {
            p.nbr_flat[i * p.nbr_k..(i + 1) * p.nbr_k].copy_from_slice(&nbr[i]);
        }
        p
    }
    #[inline(always)]
    fn node(&self, c: usize) -> Seg {
        unsafe { *self.segs.get_unchecked(c) }
    }
    #[inline(always)]
    fn dist(&self, a: usize, b: usize) -> i32 {
        unsafe { *self.d.get_unchecked(a * self.n + b) }
    }
}

// Summary of a sequence of stops: first and last stop, length, load, duration, time warp, and the window
// of start times at the first stop that give that duration and time warp.
#[derive(Clone, Copy, Default)]
struct Seg {
    first: u32,
    last: u32,
    dist: i32,
    load: i32,
    dur: i32,
    tw: i32,
    early: i32,
    late: i32,
}

impl Seg {
    #[inline(always)]
    fn node(p: &Inst, c: usize) -> Seg {
        if c == 0 {
            Seg { first: 0, last: 0, dist: 0, load: 0, dur: 0, tw: 0, early: 0, late: p.due[0] }
        } else {
            Seg { first: c as u32, last: c as u32, dist: 0, load: p.dem[c], dur: p.svc, tw: 0, early: p.ready[c], late: p.due[c] }
        }
    }
    #[inline(always)]
    fn join(&self, p: &Inst, b: &Seg) -> Seg {
        let t = p.dist(self.last as usize, b.first as usize);
        let delta = self.dur - self.tw + t;
        let wait = (b.early - delta - self.late).max(0);
        let warp = (self.early + delta - b.late).max(0);
        Seg {
            first: self.first,
            last: b.last,
            dist: self.dist + b.dist + t,
            load: self.load + b.load,
            dur: self.dur + b.dur + t + wait,
            tw: self.tw + b.tw + warp,
            early: (b.early - delta).max(self.early) - wait,
            late: (b.late - delta).min(self.late) + warp,
        }
    }
}

#[derive(Clone, Copy)]
struct Pen {
    load: f64,
    tw: f64,
}

impl Pen {
    #[inline(always)]
    fn cost(&self, p: &Inst, s: &Seg) -> f64 {
        s.dist as f64 + self.load * (s.load - p.cap).max(0) as f64 + self.tw * s.tw as f64
    }
}

// The challenge's greedy plan: routes seeded from the farthest open customer, filled by cheapest feasible insertion.
fn greedy_plan(p: &Inst) -> Vec<Vec<usize>> {
    let mut order: Vec<usize> = (1..p.n).collect();
    order.sort_by_key(|&a| p.dist(0, a));
    greedy_from(p, order)
}

// The same construction with the seed order shuffled a little.
fn greedy_shuffled(p: &Inst, rng: &mut SmallRng) -> Vec<Vec<usize>> {
    let mut order: Vec<usize> = (1..p.n).collect();
    order.sort_by_key(|&a| p.dist(0, a));
    let m = order.len();
    for i in 0..m.saturating_sub(1) {
        let j = rng.gen_range(i + 1..=(i + 10).min(m - 1));
        order.swap(i, j);
    }
    greedy_from(p, order)
}

fn greedy_from(p: &Inst, mut order: Vec<usize>) -> Vec<Vec<usize>> {
    let n = p.n;
    let mut open = vec![true; n];
    open[0] = false;
    // open customers, farthest from the depot first, and the time and stop each position of the route is reached from
    let mut left: Vec<usize> = (1..n).collect();
    left.sort_by_key(|&c| (-p.dist(0, c), c));
    let mut from: Vec<(i32, usize)> = Vec::new();
    let mut routes = Vec::new();
    while let Some(seed) = order.pop() {
        if !open[seed] {
            continue;
        }
        open[seed] = false;
        left.retain(|&c| c != seed);
        let mut route = vec![0, seed, 0];
        let mut load = p.dem[seed];
        loop {
            from.clear();
            from.push((0, 0));
            let (mut t, mut cur) = (0i32, 0usize);
            for &nx in &route[1..] {
                from.push((t, cur));
                t = p.ready[nx].max(t + p.dist(cur, nx)) + p.svc;
                cur = nx;
            }
            // the feasible insertion with the largest gain plus distance from the depot; on ties the lowest
            // customer, then the earliest place
            let mut best: Option<(i32, usize, usize)> = None;
            for &u in &left {
                let d0u = p.dist(0, u);
                // every place gains at most 1, so neither u nor any customer after it can reach the best
                if p.plane && best.map_or(false, |b| d0u + 1 < b.0) {
                    break;
                }
                if load + p.dem[u] > p.cap {
                    continue;
                }
                for pos in 1..route.len() {
                    let (t, cur) = from[pos];
                    let nx = route[pos];
                    let arr_u = p.ready[u].max(t + p.dist(cur, u));
                    if arr_u <= p.due[u] {
                        let c2 = d0u - (p.dist(cur, u) + p.dist(u, nx) - p.dist(cur, nx));
                        if best.map_or(true, |b| c2 > b.0 || (c2 == b.0 && u < b.1)) && tail_ok(p, &route, u, arr_u + p.svc, pos) {
                            best = Some((c2, u, pos));
                        }
                    }
                }
            }
            match best {
                Some((_, u, pos)) => {
                    open[u] = false;
                    left.retain(|&c| c != u);
                    load += p.dem[u];
                    route.insert(pos, u);
                }
                None => break,
            }
        }
        routes.push(route);
    }
    routes
}

fn tail_ok(p: &Inst, route: &[usize], from: usize, mut t: i32, start: usize) -> bool {
    let mut cur = from;
    for &nx in &route[start..] {
        t += p.dist(cur, nx);
        if t > p.due[nx] {
            return false;
        }
        t = t.max(p.ready[nx]) + p.svc;
        cur = nx;
    }
    true
}

// A solution: routes of customers (no depot), with its length and penalised excess.
#[derive(Clone)]
struct Indiv {
    routes: Vec<Vec<u32>>,
    succ: Vec<u32>,
    pred: Vec<u32>,
    dist: i64,
    excess_load: i64,
    excess_tw: i64,
    cost: f64,
    fit: f64,
    id: u64,
    near: Vec<(f64, u64)>,
}

impl Indiv {
    fn new(p: &Inst, pen: &Pen, mut routes: Vec<Vec<u32>>) -> Indiv {
        routes.retain(|r| !r.is_empty());
        // routes in order of the angle of their mean position around the depot
        let mut keyed: Vec<(f64, Vec<u32>)> = routes.into_iter().map(|r| (route_angle(p, &r), r)).collect();
        keyed.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        let routes: Vec<Vec<u32>> = keyed.into_iter().map(|x| x.1).collect();
        let mut succ = vec![0u32; p.n];
        let mut pred = vec![0u32; p.n];
        let (mut dist, mut xl, mut xt) = (0i64, 0i64, 0i64);
        for r in &routes {
            let mut s = p.node(0);
            for (k, &c) in r.iter().enumerate() {
                s = s.join(p, &p.node(c as usize));
                pred[c as usize] = if k == 0 { 0 } else { r[k - 1] };
                succ[c as usize] = if k + 1 == r.len() { 0 } else { r[k + 1] };
            }
            s = s.join(p, &p.node(0));
            dist += s.dist as i64;
            xl += (s.load - p.cap).max(0) as i64;
            xt += s.tw as i64;
        }
        let cost = dist as f64 + pen.load * xl as f64 + pen.tw * xt as f64;
        Indiv { routes, succ, pred, dist, excess_load: xl, excess_tw: xt, cost, fit: 0.0, id: 0, near: Vec::new() }
    }
    fn feasible(&self) -> bool {
        self.excess_load == 0 && self.excess_tw == 0
    }
    fn recost(&mut self, pen: &Pen) {
        self.cost = self.dist as f64 + pen.load * self.excess_load as f64 + pen.tw * self.excess_tw as f64;
    }
    // share of customers whose neighbours differ between the two solutions
    fn distance(&self, o: &Indiv) -> f64 {
        let n = self.succ.len();
        let (a, b, c, d) = (&self.succ[..n], &self.pred[..n], &o.succ[..n], &o.pred[..n]);
        if n > 8 && wide_ok() {
            return unsafe { differing(a, b, c, d) } as f64 / (n - 1) as f64;
        }
        let mut diff = 0u32;
        for i in 1..n {
            let (s, q, os, oq) = unsafe { (*a.get_unchecked(i), *b.get_unchecked(i), *c.get_unchecked(i), *d.get_unchecked(i)) };
            diff += ((s != os) & (s != oq)) as u32 + ((q == 0) & (oq != 0) & (os != 0)) as u32;
        }
        diff as f64 / (n - 1) as f64
    }
    fn plan(&self) -> Vec<Vec<usize>> {
        self.routes
            .iter()
            .map(|r| {
                let mut v = Vec::with_capacity(r.len() + 2);
                v.push(0);
                v.extend(r.iter().map(|&c| c as usize));
                v.push(0);
                v
            })
            .collect()
    }
}

// Customers 1.. whose neighbours differ between two solutions given as next and previous stops; a first
// stop counts once more when it is inside a route in the other. Eight customers at a time.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn differing(a: &[u32], b: &[u32], c: &[u32], d: &[u32]) -> u32 {
    use core::arch::x86_64::*;
    let n = a.len();
    let zero = _mm256_setzero_si256();
    let mut sum = zero;
    let mut i = 1;
    loop {
        // the last eight overlap the eight before; customers already counted are left out
        let at = i.min(n - 8);
        let at_v = |x: &[u32]| _mm256_loadu_si256(x.as_ptr().add(at) as *const __m256i);
        let (s, q, os, oq) = (at_v(a), at_v(b), at_v(c), at_v(d));
        let new = _mm256_cmpgt_epi32(_mm256_add_epi32(_mm256_set1_epi32(at as i32), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7)), _mm256_set1_epi32(i as i32 - 1));
        let other = _mm256_andnot_si256(_mm256_or_si256(_mm256_cmpeq_epi32(s, os), _mm256_cmpeq_epi32(s, oq)), new);
        let first = _mm256_and_si256(_mm256_andnot_si256(_mm256_or_si256(_mm256_cmpeq_epi32(oq, zero), _mm256_cmpeq_epi32(os, zero)), _mm256_cmpeq_epi32(q, zero)), new);
        sum = _mm256_sub_epi32(sum, _mm256_add_epi32(other, first));
        i += 8;
        if i >= n {
            break;
        }
    }
    let h = _mm_add_epi32(_mm256_castsi256_si128(sum), _mm256_extracti128_si256::<1>(sum));
    let h = _mm_add_epi32(h, _mm_shuffle_epi32::<0b01001110>(h));
    _mm_cvtsi128_si32(_mm_add_epi32(h, _mm_shuffle_epi32::<0b00010001>(h))) as u32
}

#[cfg(not(target_arch = "x86_64"))]
unsafe fn differing(_a: &[u32], _b: &[u32], _c: &[u32], _d: &[u32]) -> u32 {
    0
}

// Cheapest extra length of a route (depot at both ends, eight readable entries after its end) with customer
// c put into one of its gaps, eight gaps at a time. Distances have to be the same in both directions.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn least_gap(p: &Inst, v: *const u32, gaps: usize, c: usize) -> i32 {
    use core::arch::x86_64::*;
    let row = p.d.as_ptr().add(c * p.n);
    let width = _mm256_set1_epi32(p.n as i32);
    let top = _mm256_set1_epi32(i32::MAX);
    let count = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    let mut best = top;
    let mut i = 0;
    loop {
        let real = _mm256_cmpgt_epi32(_mm256_set1_epi32((gaps - i) as i32), count);
        let a = _mm256_and_si256(_mm256_loadu_si256(v.add(i) as *const __m256i), real);
        let b = _mm256_and_si256(_mm256_loadu_si256(v.add(i + 1) as *const __m256i), real);
        let through = _mm256_add_epi32(_mm256_i32gather_epi32::<4>(row, a), _mm256_i32gather_epi32::<4>(row, b));
        let direct = _mm256_i32gather_epi32::<4>(p.d.as_ptr(), _mm256_add_epi32(_mm256_mullo_epi32(a, width), b));
        best = _mm256_min_epi32(best, _mm256_blendv_epi8(top, _mm256_sub_epi32(through, direct), real));
        i += 8;
        if i >= gaps {
            break;
        }
    }
    let m = _mm_min_epi32(_mm256_castsi256_si128(best), _mm256_extracti128_si256::<1>(best));
    let m = _mm_min_epi32(m, _mm_shuffle_epi32::<0b01001110>(m));
    _mm_cvtsi128_si32(_mm_min_epi32(m, _mm_shuffle_epi32::<0b00010001>(m)))
}

#[cfg(not(target_arch = "x86_64"))]
unsafe fn least_gap(_p: &Inst, _v: *const u32, _gaps: usize, _c: usize) -> i32 {
    i32::MAX
}

// Gaps of a route, eight from gap i on, where customer c would make the route shorter than `limit`: one bit
// each. stops: the route with the depot at both ends and eight readable entries after; row: distances from c.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn short_gaps(p: &Inst, stops: *const u32, gaps: usize, i: usize, row: *const i32, limit: i32) -> u32 {
    use core::arch::x86_64::*;
    let real = _mm256_cmpgt_epi32(_mm256_set1_epi32((gaps - i) as i32), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
    let a = _mm256_and_si256(_mm256_loadu_si256(stops.add(i) as *const __m256i), real);
    let b = _mm256_and_si256(_mm256_loadu_si256(stops.add(i + 1) as *const __m256i), real);
    let through = _mm256_add_epi32(_mm256_i32gather_epi32::<4>(row, a), _mm256_i32gather_epi32::<4>(row, b));
    let direct = _mm256_i32gather_epi32::<4>(p.d.as_ptr(), _mm256_add_epi32(_mm256_mullo_epi32(a, _mm256_set1_epi32(p.n as i32)), b));
    let under = _mm256_cmpgt_epi32(_mm256_set1_epi32(limit), _mm256_sub_epi32(through, direct));
    _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_and_si256(under, real))) as u32
}

#[cfg(not(target_arch = "x86_64"))]
unsafe fn short_gaps(_p: &Inst, _stops: *const u32, _gaps: usize, _i: usize, _row: *const i32, _limit: i32) -> u32 {
    0xff
}

// The same for the gaps left by a customer taken out of its route: parts before and after each gap.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn short_parts(g: &[(Seg, Seg)], i: usize, row: *const i32, limit: i32) -> u32 {
    use core::arch::x86_64::*;
    let e = g.as_ptr();
    let base = e as *const i32;
    let field = |x: *const u8| ((x as usize - e as usize) / 4) as i32;
    let (o_ad, o_al) = (field(&(*e).0.dist as *const i32 as *const u8), field(&(*e).0.last as *const u32 as *const u8));
    let (o_bd, o_bf) = (field(&(*e).1.dist as *const i32 as *const u8), field(&(*e).1.first as *const u32 as *const u8));
    let step = (core::mem::size_of::<(Seg, Seg)>() / 4) as i32;
    let count = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    let real = _mm256_cmpgt_epi32(_mm256_set1_epi32((g.len() - i) as i32), count);
    let at = _mm256_and_si256(_mm256_mullo_epi32(_mm256_add_epi32(count, _mm256_set1_epi32(i as i32)), _mm256_set1_epi32(step)), real);
    let get = |o: i32| _mm256_i32gather_epi32::<4>(base, _mm256_add_epi32(at, _mm256_set1_epi32(o)));
    let legs = _mm256_add_epi32(_mm256_i32gather_epi32::<4>(row, get(o_al)), _mm256_i32gather_epi32::<4>(row, get(o_bf)));
    let len = _mm256_add_epi32(_mm256_add_epi32(get(o_ad), get(o_bd)), legs);
    _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_and_si256(_mm256_cmpgt_epi32(_mm256_set1_epi32(limit), len), real))) as u32
}

#[cfg(not(target_arch = "x86_64"))]
unsafe fn short_parts(_g: &[(Seg, Seg)], _i: usize, _row: *const i32, _limit: i32) -> u32 {
    0xff
}

// A whole number that no length under the bound x reaches or passes.
#[inline(always)]
fn over_all(x: f64) -> i32 {
    if x < 2e9 { x.max(-2e9).ceil() as i32 + 2 } else { i32::MAX }
}

// What the sieves read about a customer, in one cache line: route, stop before, stop after, leg in, leg out,
// demand, load up to it, load from it on, then when its route last changed, the route's penalties rounded up,
// the route's load and the leg that would join its two neighbours.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct Card([i32; 16]);

#[cfg(target_arch = "x86_64")]
fn wide_ok() -> bool {
    std::is_x86_feature_detected!("avx2")
}

#[cfg(not(target_arch = "x86_64"))]
fn wide_ok() -> bool {
    false
}

// Four neighbouring fields, starting at `from`, of the cards of eight customers: one vector per field.
#[cfg(target_arch = "x86_64")]
macro_rules! columns {
    ($cards:expr, $ids:expr, $from:expr) => {{
        let at = |j: usize| ($cards.add(*$ids.add(j) as usize) as *const i32).add($from) as *const __m128i;
        let a = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(_mm_loadu_si128(at(0))), _mm_loadu_si128(at(4)));
        let b = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(_mm_loadu_si128(at(1))), _mm_loadu_si128(at(5)));
        let c = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(_mm_loadu_si128(at(2))), _mm_loadu_si128(at(6)));
        let d = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(_mm_loadu_si128(at(3))), _mm_loadu_si128(at(7)));
        let (ab, cd) = (_mm256_unpacklo_epi32(a, b), _mm256_unpacklo_epi32(c, d));
        let (ab2, cd2) = (_mm256_unpackhi_epi32(a, b), _mm256_unpackhi_epi32(c, d));
        [_mm256_unpacklo_epi64(ab, cd), _mm256_unpackhi_epi64(ab, cd), _mm256_unpacklo_epi64(ab2, cd2), _mm256_unpackhi_epi64(ab2, cd2)]
    }};
}

#[cfg(target_arch = "x86_64")]
macro_rules! add {
    ($a:expr, $b:expr) => {
        _mm256_add_epi32($a, $b)
    };
}

#[cfg(target_arch = "x86_64")]
macro_rules! sub {
    ($a:expr, $b:expr) => {
        _mm256_sub_epi32($a, $b)
    };
}

#[cfg(target_arch = "x86_64")]
macro_rules! least {
    ($a:expr, $b:expr) => {
        _mm256_min_epi32($a, $b)
    };
}

// Price of the load over the capacity on two routes, loads capped so the product stays in range.
#[cfg(target_arch = "x86_64")]
macro_rules! fine {
    ($price:expr, $cap:expr, $a:expr, $b:expr) => {{
        let zero = _mm256_setzero_si256();
        let top = _mm256_set1_epi32(1 << 18);
        let a = _mm256_min_epi32(_mm256_max_epi32(_mm256_sub_epi32($a, $cap), zero), top);
        let b = _mm256_min_epi32(_mm256_max_epi32(_mm256_sub_epi32($b, $cap), zero), top);
        _mm256_mullo_epi32($price, _mm256_add_epi32(a, b))
    }};
}

// Working copy of a solution for the local search: routes with depot at both ends, and for each customer
// the summary of its route from the depot up to it and from it back to the depot.
struct Ls {
    nodes: Arr<Arr<u32>>,
    // index 0: the depot alone
    fwc: Arr<Seg>,
    bwc: Arr<Seg>,
    cost: Arr<f64>,
    exc: Arr<f64>,
    rdist: Arr<i32>,
    rload: Arr<i32>,
    route_of: Arr<u32>,
    pos_of: Arr<u32>,
    prv: Arr<u32>,
    nxt: Arr<u32>,
    cards: Arr<Card>,
    // neighbours and partners are sifted eight at a time
    wide: bool,
    modified: Arr<u64>,
    tested: Arr<u64>,
    clock: u64,
    order: Arr<u32>,
    scratch: Arr<u32>,
    cand: Arr<(u32, u32)>,
    // exchange partners of each customer: the nearest ones among those closest in demand
    xnbr: Arr<Arr<u32>>,
    // the same lists in rows of xrow entries, filled up with the depot
    xpad: Arr<u32>,
    xrow: usize,
    // a number for each state of each route, never reused
    rver: Arr<u64>,
    vclock: u64,
    // route of each customer without it: the parts before and after every gap, and the route state they are for
    gaps: Arr<Vec<(Seg, Seg)>>,
    gaps_ver: Arr<u64>,
    // cheapest detour of each customer through each route, by route state
    detour: Arr<(u64, i32)>,
    // an empty route if there is one, and the count of route states it was found at
    spare: (u64, Option<usize>),
}

impl Ls {
    fn new(n: usize) -> Ls {
        Ls {
            nodes: Arr(Vec::new()),
            fwc: Arr(vec![Seg::default(); n]),
            bwc: Arr(vec![Seg::default(); n]),
            cost: Arr(Vec::new()),
            exc: Arr(Vec::new()),
            rdist: Arr(Vec::new()),
            rload: Arr(Vec::new()),
            route_of: Arr(vec![0; n]),
            pos_of: Arr(vec![0; n]),
            prv: Arr(vec![0; n]),
            nxt: Arr(vec![0; n]),
            cards: Arr(vec![Card([0; 16]); n]),
            wide: wide_ok(),
            modified: Arr(Vec::new()),
            tested: Arr(vec![0; n]),
            clock: 1,
            order: Arr((1..n as u32).collect()),
            scratch: Arr(Vec::new()),
            cand: Arr(vec![(0, 0); n + 1]),
            xnbr: Arr(Vec::new()),
            xpad: Arr(Vec::new()),
            xrow: 0,
            rver: Arr(Vec::new()),
            vclock: 0,
            gaps: Arr(Vec::new()),
            gaps_ver: Arr(Vec::new()),
            detour: Arr(Vec::new()),
            spare: (u64::MAX, None),
        }
    }
    // Exchange partners: of the given share of customers closest in demand to each customer, the k nearest.
    // Each pair is listed once, at the customer with the higher number.
    fn set_partners(&mut self, p: &Inst, k: usize, share: f64) {
        let n = p.n;
        self.xnbr.clear();
        if k == 0 || n < 4 {
            return;
        }
        self.xnbr = Arr(vec![Arr(Vec::new()); n]);
        self.gaps = Arr(vec![Vec::new(); n]);
        self.gaps_ver = Arr(vec![0; n]);
        let pool = ((share * (n - 2) as f64).ceil() as usize).clamp(1, n - 2);
        let mut all: Vec<(i32, i32, u32)> = Vec::with_capacity(n);
        for u in 1..n {
            all.clear();
            for v in 1..n {
                if v != u {
                    all.push(((p.dem[u] - p.dem[v]).abs(), p.dist(u, v), v as u32));
                }
            }
            all.sort_unstable();
            // the whole of the last demand step that fits, so the pool does not depend on numbering
            let mut m = pool.min(all.len());
            while m < all.len() && all[m].0 == all[m - 1].0 {
                m += 1;
            }
            let near = &mut all[..m];
            near.sort_unstable_by_key(|x| (x.1, x.2));
            self.xnbr[u] = Arr(near.iter().take(k).filter(|x| (x.2 as usize) < u).map(|x| x.2).collect());
        }
        self.xrow = (k + 7) & !7;
        self.xpad = Arr(vec![0; n * self.xrow + 8]);
        for u in 1..n {
            let row = &self.xnbr[u];
            self.xpad[u * self.xrow..u * self.xrow + row.len()].copy_from_slice(row);
        }
    }
    fn load(&mut self, p: &Inst, pen: &Pen, routes: &[Vec<u32>]) {
        let nr = p.fleet.max(routes.len());
        self.nodes.resize(nr, Arr(Vec::new()));
        self.cost.resize(nr, 0.0);
        self.exc.resize(nr, 0.0);
        self.rdist.resize(nr, 0);
        self.rload.resize(nr, 0);
        self.modified.clear();
        self.modified.resize(nr, 0);
        for t in self.tested.iter_mut() {
            *t = 0;
        }
        self.clock = 1;
        self.rver.resize(nr, 0);
        if !self.xnbr.is_empty() && self.detour.len() < nr * p.n {
            self.detour.resize(nr * p.n, (0, 0));
        }
        self.fwc[0] = p.node(0);
        self.bwc[0] = p.node(0);
        for r in 0..nr {
            let v = &mut self.nodes[r];
            v.clear();
            v.push(0);
            if r < routes.len() {
                v.extend_from_slice(&routes[r]);
            }
            v.push(0);
            self.refresh_all(p, pen, r);
        }
        self.spare.0 = u64::MAX;
    }
    // Marks route r as searched: nothing in it counts as changed.
    #[inline(always)]
    fn settle(&mut self, r: usize) {
        self.modified[r] = 0;
        for &c in self.nodes[r].iter() {
            self.cards[c as usize].0[8] = 0;
        }
    }
    #[inline(always)]
    fn refresh_all(&mut self, p: &Inst, pen: &Pen, r: usize) {
        let m = self.nodes[r].len();
        self.refresh(p, pen, r, 1, m - 2, true);
    }
    // Updates route r after a change: summaries from the depot for positions lo.., summaries to the depot
    // for positions ..=hi; the others are unchanged. Shift: the stops after hi moved.
    fn refresh(&mut self, p: &Inst, pen: &Pen, r: usize, lo: usize, hi: usize, shift: bool) {
        let v = &mut self.nodes[r];
        let m = v.len();
        if v.capacity() < m + 8 {
            // room after the end that can be read eight entries at a time
            v.reserve(24);
            unsafe { core::ptr::write_bytes(v.as_mut_ptr().add(m), 0, v.capacity() - m) };
        }
        let v = &self.nodes[r];
        let (fwc, bwc) = (&mut self.fwc, &mut self.bwc);
        unsafe {
            let mut s = *fwc.get_unchecked(*v.get_unchecked(lo - 1) as usize);
            for i in lo..m - 1 {
                let c = *v.get_unchecked(i) as usize;
                s = s.join(p, &p.node(c));
                *fwc.get_unchecked_mut(c) = s;
                self.cards.get_unchecked_mut(c).0[6] = s.load;
            }
            let mut s = *bwc.get_unchecked(*v.get_unchecked(hi + 1) as usize);
            for i in (1..=hi).rev() {
                let c = *v.get_unchecked(i) as usize;
                s = p.node(c).join(p, &s);
                *bwc.get_unchecked_mut(c) = s;
                self.cards.get_unchecked_mut(c).0[7] = s.load;
            }
            // positions after hi only move when the length changed
            let end = if shift { m - 1 } else { (hi + 2).min(m - 1) };
            for i in lo.saturating_sub(1).max(1)..end {
                let c = *v.get_unchecked(i) as usize;
                *self.route_of.get_unchecked_mut(c) = r as u32;
                *self.pos_of.get_unchecked_mut(c) = i as u32;
                let (a, b) = (*v.get_unchecked(i - 1), *v.get_unchecked(i + 1));
                *self.prv.get_unchecked_mut(c) = a;
                *self.nxt.get_unchecked_mut(c) = b;
                let card = &mut self.cards.get_unchecked_mut(c).0;
                card[0] = r as i32;
                card[1] = a as i32;
                card[2] = b as i32;
                card[3] = p.dist(a as usize, c);
                card[4] = p.dist(c, b as usize);
                card[5] = *p.dem.get_unchecked(c);
                card[11] = p.dist(a as usize, b as usize);
            }
        }
        let tot = fwc[v[m - 2] as usize].join(p, &p.node(0));
        self.cost[r] = pen.cost(p, &tot);
        self.exc[r] = self.cost[r] - tot.dist as f64;
        self.rdist[r] = tot.dist;
        self.rload[r] = tot.load;
        self.clock += 1;
        self.modified[r] = self.clock;
        let room = self.exc[r].ceil().min(1e9) as i32;
        for &c in &v[1..m - 1] {
            let card = &mut self.cards[c as usize].0;
            card[8] = self.clock as i32;
            card[9] = room;
            card[10] = tot.load;
        }
        self.vclock += 1;
        self.rver[r] = self.vclock;
    }
    // Cheapest extra length of route r with customer c put between two neighbouring stops.
    #[inline(always)]
    fn min_detour(&mut self, p: &Inst, r: usize, c: usize) -> i32 {
        let key = r * p.n + c;
        let e = self.detour[key];
        if e.0 == self.rver[r] {
            return e.1;
        }
        let v = &self.nodes[r];
        let mut best = i32::MAX;
        if self.wide && p.sym {
            best = unsafe { least_gap(p, v.as_ptr(), v.len() - 1, c) };
        } else {
            let mut a = 0usize;
            for &b in &v[1..] {
                let b = b as usize;
                best = best.min(p.dist(a, c) + p.dist(c, b) - p.dist(a, b));
                a = b;
            }
        }
        self.detour[key] = (self.rver[r], best);
        best
    }
    // The parts of u's route before and after each gap once u is taken out.
    #[inline(always)]
    fn fill_gaps(&mut self, p: &Inst, u: usize) {
        let r = self.route_of[u] as usize;
        if self.gaps_ver[u] == self.rver[r] {
            return;
        }
        self.gaps_ver[u] = self.rver[r];
        let v = &self.nodes[r];
        let i = self.pos_of[u] as usize;
        let m = v.len();
        let mut g = core::mem::take(&mut self.gaps[u]);
        g.clear();
        let mut right = self.bwc[v[i + 1] as usize];
        for t in (0..i).rev() {
            let c = v[t] as usize;
            g.push((self.fwc[c], right));
            if t > 0 {
                right = p.node(c).join(p, &right);
            }
        }
        let mut left = self.fwc[v[i - 1] as usize];
        for t in i + 1..m - 1 {
            left = left.join(p, &p.node(v[t] as usize));
            g.push((left, self.bwc[v[t + 1] as usize]));
        }
        self.gaps[u] = g;
    }
    // Cheapest place for customer c in the route of `out` without `out`: the cost and the stop it goes after.
    // Nothing if no place costs less than `limit`.
    #[inline(always)]
    fn best_gap(&self, p: &Inst, pen: &Pen, out: usize, c: usize, load: i32, limit: f64) -> Option<(f64, u32)> {
        let over = pen.load * (load - p.cap).max(0) as f64;
        let sc = p.node(c);
        let mut best = limit;
        let mut at = u32::MAX;
        let g = &self.gaps[out];
        let sift = self.wide && p.sym;
        let mut i = 0;
        while i < g.len() {
            // gaps that can still come in under the best so far
            let mut m = if sift { unsafe { short_parts(g, i, p.d.as_ptr().add(c * p.n), over_all(best - over)) } } else { 0xff >> (8 - (g.len() - i).min(8)) };
            while m != 0 {
                let (a, b) = unsafe { g.get_unchecked(i + m.trailing_zeros() as usize) };
                m &= m - 1;
                let len = a.dist + b.dist + p.dist(a.last as usize, c) + p.dist(c, b.first as usize);
                if len as f64 + over >= best {
                    continue;
                }
                let cost = pen.cost(p, &a.join(p, &sc).join(p, b));
                if cost < best {
                    best = cost;
                    at = a.last;
                }
            }
            i += 8;
        }
        if at == u32::MAX { None } else { Some((best, at)) }
    }
    // Exchange of u with one of its partners in another route, each put at its cheapest place in the other's
    // route, time windows included. Applies the best exchange that lowers the cost.
    #[inline(always)]
    fn exchange(&mut self, p: &Inst, pen: &Pen, u: usize, last: u64) -> bool {
        let ra = self.route_of[u] as usize;
        let (pu, nu) = (self.prv[u] as usize, self.nxt[u] as usize);
        let d = |a: usize, b: usize| p.dist(a, b);
        let gone_u = d(pu, nu) - d(pu, u) - d(u, nu);
        let (qu, da, qa) = (p.dem[u], self.rdist[ra], self.rload[ra]);
        let mut best = (-1e-6f64, 0usize, 0u32, 0u32);
        let a_fresh = self.modified[ra] > last;
        // one bit per partner; with the wide path only those that pass the first bound
        let mut live = !0u32 >> (32 - self.xnbr[u].len());
        if self.wide && self.xrow <= 32 {
            live &= unsafe { self.partners(p, pen, self.xpad.as_ptr().add(u * self.xrow), self.xrow / 8, last, a_fresh, u, gone_u) };
        }
        while live != 0 {
            let t = live.trailing_zeros() as usize;
            live &= live - 1;
            let v = self.xnbr[u][t] as usize;
            let rb = self.route_of[v] as usize;
            if rb == ra || !(a_fresh || self.modified[rb] > last) {
                continue;
            }
            let (pv, nv) = (self.prv[v] as usize, self.nxt[v] as usize);
            let gone_v = d(pv, nv) - d(pv, v) - d(v, nv);
            let base = self.cost[ra] + self.cost[rb];
            let qv = p.dem[v];
            let (la, lb) = (qa - qu + qv, self.rload[rb] - qv + qu);
            let fa0 = Ls::floor(p, pen, da + gone_u, la);
            let fb0 = Ls::floor(p, pen, self.rdist[rb] + gone_v, lb);
            if fa0 + fb0 - base >= best.0 {
                continue;
            }
            let in_v = (d(pu, v) + d(v, nu) - d(pu, nu)).min(self.min_detour(p, ra, v));
            if fa0 + fb0 + in_v as f64 - base >= best.0 {
                continue;
            }
            let in_u = (d(pv, u) + d(u, nv) - d(pv, nv)).min(self.min_detour(p, rb, u));
            let fb = fb0 + in_u as f64;
            if fa0 + in_v as f64 + fb - base >= best.0 {
                continue;
            }
            self.fill_gaps(p, u);
            let Some((ca, after_a)) = self.best_gap(p, pen, u, v, la, base + best.0 - fb) else { continue };
            self.fill_gaps(p, v);
            let Some((cb, after_b)) = self.best_gap(p, pen, v, u, lb, base + best.0 - ca) else { continue };
            if ca + cb - base < best.0 {
                best = (ca + cb - base, v, after_a, after_b);
            }
        }
        let (_, v, after_a, after_b) = best;
        if v == 0 {
            return false;
        }
        let rb = self.route_of[v] as usize;
        for (r, out, put, after) in [(ra, u, v, after_a), (rb, v, u, after_b)] {
            let row = &mut self.nodes[r];
            let i = row.iter().position(|&c| c as usize == out).unwrap();
            row.remove(i);
            let j = if after == 0 { 0 } else { row.iter().position(|&c| c == after).unwrap() };
            row.insert(j + 1, put as u32);
        }
        self.refresh_all(p, pen, ra);
        self.refresh_all(p, pen, rb);
        true
    }
    #[inline(always)]
    fn excess(&self, r: usize) -> f64 {
        self.exc[r]
    }
    #[inline(always)]
    fn fw(&self, c: usize) -> &Seg {
        unsafe { self.fwc.get_unchecked(c) }
    }
    #[inline(always)]
    fn bw(&self, c: usize) -> &Seg {
        unsafe { self.bwc.get_unchecked(c) }
    }
    // summary of positions a..=b of route r, joined one stop at a time
    #[inline(always)]
    fn mid(&self, p: &Inst, r: usize, a: usize, b: usize) -> Seg {
        let v = &self.nodes[r][a..=b];
        let mut s = p.node(v[0] as usize);
        for &c in &v[1..] {
            s = s.join(p, &p.node(c as usize));
        }
        s
    }
    #[inline(always)]
    fn mid_rev(&self, p: &Inst, r: usize, a: usize, b: usize) -> Seg {
        let v = &self.nodes[r][a..=b];
        let mut s = p.node(v[v.len() - 1] as usize);
        for &c in v[..v.len() - 1].iter().rev() {
            s = s.join(p, &p.node(c as usize));
        }
        s
    }
    fn routes(&self) -> Vec<Vec<u32>> {
        self.nodes.iter().filter(|v| v.len() > 2).map(|v| v[1..v.len() - 1].to_vec()).collect()
    }

    // Local search: customers in random order, each against its neighbours, until no move lowers the penalised cost.
    fn run(&mut self, p: &Inst, pen: &Pen, rng: &mut SmallRng) {
        loop {
            let mut improved = false;
            // uniform draw from 0..=i for each i, as gen_range makes it
            let order = self.order.as_mut_ptr();
            for i in (1..self.order.len()).rev() {
                let span = i as u64 + 1;
                let zone = (span << span.leading_zeros()).wrapping_sub(1);
                let j = loop {
                    let m = u128::from(rng.next_u64()) * u128::from(span);
                    if m as u64 <= zone {
                        break (m >> 64) as usize;
                    }
                };
                unsafe { core::ptr::swap(order.add(i), order.add(j)) };
            }
            for k in 0..self.order.len() {
                let u = self.order[k] as usize;
                let last = self.tested[u];
                if last == self.clock {
                    // no route changed since u was last looked at
                    continue;
                }
                self.tested[u] = self.clock;
                let g = p.nbr_k;
                let nb = &p.nbr_flat[u * g..(u + 1) * g];
                let mut at = self.place(p, pen, u);
                // neighbours with a move that passes the bounds, screened again from the next one after each change
                let mut t = 0;
                while t < g {
                    let mut nc = 0;
                    let sift = self.wide && p.sym && g <= 24;
                    // neighbours from t on that count as changed, then eight at a time through the bounds
                    let mut open = 0u32;
                    if sift {
                        open = (!0u32 << t) & !(!0u32 << g);
                        if self.modified[at.ru] <= last {
                            open &= unsafe { self.changed(p.nbr_flat.as_ptr().add(u * g), last) };
                        }
                    }
                    while open != 0 {
                        let b = open.trailing_zeros() as usize & !7;
                        let lanes = (open >> b) & 0xff;
                        open &= !(0xffu32 << b);
                        let mut m = unsafe { self.sieve(p, pen, &at, p.nbr_flat.as_ptr().add(u * g + b), lanes) };
                        while m != 0 {
                            let tt = b + m.trailing_zeros() as usize;
                            m &= m - 1;
                            let mask = self.screen(p, pen, &at, nb[tt] as usize);
                            self.cand[nc] = (tt as u32, mask);
                            nc += (mask != 0) as usize;
                        }
                    }
                    for tt in if sift { g } else { t }..g {
                        let v = nb[tt] as usize;
                        let rv = self.route_of[v] as usize;
                        let fresh = self.modified[at.ru].max(self.modified[rv]) > last;
                        let mask = if fresh { self.screen(p, pen, &at, v) } else { 0 };
                        self.cand[nc] = (tt as u32, mask);
                        nc += (mask != 0) as usize;
                    }
                    t = g;
                    for c in 0..nc {
                        let (tt, mask) = self.cand[c];
                        if self.try_pair(p, pen, &at, nb[tt as usize] as usize, mask) {
                            improved = true;
                            at = self.place(p, pen, u);
                            t = tt as usize + 1;
                            break;
                        }
                    }
                }
                if !self.xnbr.is_empty() && !self.xnbr[u].is_empty() && self.exchange(p, pen, u, last) {
                    improved = true;
                }
                // moves into an empty route
                let ru = self.route_of[u] as usize;
                if self.modified[ru] > last && self.nodes[ru].len() > 3 {
                    if self.spare.0 != self.vclock {
                        self.spare = (self.vclock, (0..self.nodes.len()).find(|&r| self.nodes[r].len() == 2));
                    }
                    if let Some(e) = self.spare.1 {
                        let i = self.pos_of[u] as usize;
                        let (pu, nu) = (self.prv[u] as usize, self.nxt[u] as usize);
                        let dd = p.dist(pu, nu) - p.dist(pu, u) - p.dist(u, nu) + p.dist(0, u) + p.dist(u, 0) - p.dist(0, 0);
                        if !(dd as f64 >= self.excess(ru) + self.excess(e) - 1e-6) && self.relocate_between(p, pen, u, ru, i, e, 0, 0, 0) {
                            improved = true;
                        }
                    }
                }
            }
            if !improved {
                break;
            }
        }
    }

    // Penalised cost of a route with the given length and load and no time warp: a lower bound on its cost.
    #[inline(always)]
    fn floor(p: &Inst, pen: &Pen, dist: i32, load: i32) -> f64 {
        dist as f64 + pen.load * (load - p.cap).max(0) as f64
    }

    // u's place in the current solution and the parts of the move bounds that depend on u only
    #[inline(always)]
    fn place(&self, p: &Inst, pen: &Pen, u: usize) -> Place {
        let ru = self.route_of[u] as usize;
        let (pu, nu) = (self.prv[u] as usize, self.nxt[u] as usize);
        let d = |a: usize, b: usize| p.dist(a, b);
        let rem_u = d(pu, nu) - d(pu, u) - d(u, nu);
        let (du, lu, qu) = (self.rdist[ru], self.rload[ru], p.dem[u]);
        let x = nu;
        let na = self.nxt[x] as usize;
        let r0 = d(pu, na) - d(pu, u) - d(x, na);
        let qx = p.dem[x];
        Place {
            u,
            ru,
            i: self.pos_of[u] as usize,
            pu,
            nu,
            na,
            rem_u,
            r0,
            dux: d(u, x).min(d(x, u)),
            qu,
            qx,
            fa: Ls::floor(p, pen, du + rem_u, lu - qu),
            fa2: Ls::floor(p, pen, du + r0 - d(u, x), lu - qu - qx),
            lu,
            head: self.fw(u).load,
            tail: self.bw(u).load,
            room: self.cards[u].0[9],
            row_u: u * p.n,
            row_x: nu * p.n,
            row_p: pu * p.n,
            leg_in: d(pu, u),
            leg_out: d(u, nu),
        }
    }

    // Eight neighbours of u at once: one bit for each that is among `lanes`, has a route changed since `last`,
    // and has some move whose length change plus load penalties stays below the penalties of the routes
    // involved. The others have no move. A neighbour left alone among the eight comes back unchecked.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn sieve(&self, p: &Inst, pen: &Pen, at: &Place, nb: *const u32, lanes: u32) -> u32 {
        use core::arch::x86_64::*;
        let cards = self.cards.as_ptr();
        let live = lanes;
        if live & live.wrapping_sub(1) == 0 {
            return live;
        }
        let [_, room_v, lv, _] = columns!(cards, nb, 8);
        let v = _mm256_loadu_si256(nb as *const __m256i);
        let [rv, pv, nv, vin] = columns!(cards, nb, 0);
        let [vout, qv, head_v, tail_v] = columns!(cards, nb, 4);
        let (row_u, row_x, row_p) = (p.d.as_ptr().add(at.row_u), p.d.as_ptr().add(at.row_x), p.d.as_ptr().add(at.row_p));
        let duv = _mm256_i32gather_epi32::<4>(row_u, v);
        let dunv = _mm256_i32gather_epi32::<4>(row_u, nv);
        let dupv = _mm256_i32gather_epi32::<4>(row_u, pv);
        let dxv = _mm256_i32gather_epi32::<4>(row_x, v);
        let dxnv = _mm256_i32gather_epi32::<4>(row_x, nv);
        let dxpv = _mm256_i32gather_epi32::<4>(row_x, pv);
        let dpv = _mm256_i32gather_epi32::<4>(row_p, v);
        let dpnv = _mm256_i32gather_epi32::<4>(row_p, nv);
        // length changes: u after v or before v, u for v, u and the next stop after v or before v, route ends
        let ins = add!(least!(sub!(add!(duv, dunv), vout), sub!(add!(dupv, duv), vin)), _mm256_set1_epi32(at.rem_u));
        let swap = sub!(add!(add!(dpv, dxv), add!(dupv, dunv)), add!(add!(vin, vout), _mm256_set1_epi32(at.leg_in + at.leg_out)));
        let pair = least!(sub!(least!(add!(duv, dxnv), add!(dxv, dunv)), vout), sub!(least!(add!(dupv, dxv), add!(dxpv, duv)), vin));
        let ends_a = sub!(add!(duv, dxpv), add!(vin, _mm256_set1_epi32(at.leg_out)));
        let ends_b = sub!(add!(duv, dpnv), add!(vout, _mm256_set1_epi32(at.leg_in)));
        // load over the capacity after each move, at a whole-number price no higher than the real one
        let price = _mm256_set1_epi32(pen.load.max(0.0).min(2000.0) as i32);
        let cap = _mm256_set1_epi32(p.cap);
        let both = add!(lv, _mm256_set1_epi32(at.lu));
        let with_u = add!(lv, _mm256_set1_epi32(at.qu));
        let m_ins = add!(ins, fine!(price, cap, _mm256_set1_epi32(at.lu - at.qu), with_u));
        let m_swap = add!(swap, fine!(price, cap, add!(_mm256_set1_epi32(at.lu - at.qu), qv), sub!(with_u, qv)));
        let m_pair = add!(add!(pair, _mm256_set1_epi32(at.r0)), fine!(price, cap, _mm256_set1_epi32(at.lu - at.qu - at.qx), add!(lv, _mm256_set1_epi32(at.qu + at.qx))));
        let la = add!(tail_v, _mm256_set1_epi32(at.head));
        let lb = add!(head_v, _mm256_set1_epi32(at.tail));
        let m_ends = least!(add!(ends_a, fine!(price, cap, la, sub!(both, la))), add!(ends_b, fine!(price, cap, lb, sub!(both, lb))));
        let lowest = least!(least!(m_ins, m_swap), least!(m_pair, m_ends));
        let room_u = _mm256_set1_epi32(at.room);
        let far = _mm256_cmpgt_epi32(add!(room_v, room_u), lowest);
        // same route: u after v or before v, or the stretch between them turned round
        let turn = sub!(add!(duv, dxnv), add!(vout, _mm256_set1_epi32(at.leg_out)));
        let near = _mm256_cmpgt_epi32(room_u, least!(ins, turn));
        let same = _mm256_cmpeq_epi32(rv, _mm256_set1_epi32(at.ru as i32));
        live & _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_blendv_epi8(far, near, same))) as u32
    }

    #[cfg(not(target_arch = "x86_64"))]
    unsafe fn sieve(&self, _p: &Inst, _pen: &Pen, _at: &Place, _nb: *const u32, lanes: u32) -> u32 {
        lanes
    }

    // The first 24 neighbours in the list at nb: one bit for each in a route changed since `last`.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn changed(&self, nb: *const u32, last: u64) -> u32 {
        use core::arch::x86_64::*;
        let cards = self.cards.as_ptr();
        let since = _mm256_set1_epi32(last as i32);
        let [a, _, _, _] = columns!(cards, nb, 8);
        let [b, _, _, _] = columns!(cards, nb.add(8), 8);
        let [c, _, _, _] = columns!(cards, nb.add(16), 8);
        let bits = |x: __m256i| _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(x, since))) as u32;
        bits(a) | bits(b) << 8 | bits(c) << 16
    }

    #[cfg(not(target_arch = "x86_64"))]
    unsafe fn changed(&self, _nb: *const u32, _last: u64) -> u32 {
        !0
    }

    // The exchange partners of u, `eights` times eight of them: one bit for each that is in another route, has
    // a route changed since `last` (or `any`), and leaves both routes, without the two customers, shorter
    // than the penalties allow. gone: length saved by taking u out.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn partners(&self, p: &Inst, pen: &Pen, ids: *const u32, eights: usize, last: u64, any: bool, u: usize, gone: i32) -> u32 {
        use core::arch::x86_64::*;
        let cards = self.cards.as_ptr();
        let mine = &(*cards.add(u)).0;
        let (ra, qu) = (mine[0], mine[5]);
        let since = _mm256_set1_epi32(if any { i32::MIN } else { last as i32 });
        let always = _mm256_set1_epi32(if any { -1 } else { 0 });
        let price = _mm256_set1_epi32(pen.load.max(0.0).min(2000.0) as i32);
        let mut bits = 0u32;
        for e in 0..eights {
            let ids = ids.add(8 * e);
            let [when, room_v, lv, skip] = columns!(cards, ids, 8);
            let [rv, _, _, vin] = columns!(cards, ids, 0);
            let [vout, qv, _, _] = columns!(cards, ids, 4);
            let other = _mm256_xor_si256(_mm256_cmpeq_epi32(rv, _mm256_set1_epi32(ra)), _mm256_set1_epi32(-1));
            let live = _mm256_and_si256(other, _mm256_or_si256(always, _mm256_cmpgt_epi32(when, since)));
            let la = add!(_mm256_set1_epi32(mine[10] - qu), qv);
            let lb = sub!(add!(lv, _mm256_set1_epi32(qu)), qv);
            let lowest = add!(add!(sub!(skip, add!(vin, vout)), _mm256_set1_epi32(gone)), fine!(price, _mm256_set1_epi32(p.cap), la, lb));
            let room = add!(room_v, _mm256_set1_epi32(mine[9]));
            bits |= (_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_and_si256(live, _mm256_cmpgt_epi32(room, lowest)))) as u32) << (8 * e);
        }
        bits
    }

    #[cfg(not(target_arch = "x86_64"))]
    unsafe fn partners(&self, _p: &Inst, _pen: &Pen, _ids: *const u32, _eights: usize, _last: u64, _any: bool, _u: usize, _gone: i32) -> u32 {
        !0
    }

    // Moves between u and v that pass the length and load bounds, one bit each in the order they are tried.
    // Inside one route: relocate after v, before v, reverse. Between routes: relocate after v, before v,
    // swap, relocate of u and its successor after v, before v, exchange of route ends.
    #[inline(always)]
    fn screen(&self, p: &Inst, pen: &Pen, at: &Place, v: usize) -> u32 {
        let Place { u, ru, i, pu, nu, rem_u, r0, dux, qu, qx, fa, fa2, .. } = *at;
        let rv = self.route_of[v] as usize;
        let jv = self.pos_of[v] as usize;
        let (pv, nv) = (self.prv[v] as usize, self.nxt[v] as usize);
        let d = |a: usize, b: usize| p.dist(a, b);
        let ins1 = d(v, u) + d(u, nv) - d(v, nv);
        let ins2 = d(pv, u) + d(u, v) - d(pv, v);
        if ru == rv {
            let bound = self.exc[ru] - 1e-6;
            let ok0 = (pu != v) & !((rem_u + ins1) as f64 >= bound);
            let ok1 = (pv != u) & !((rem_u + ins2) as f64 >= bound);
            let ok2 = (i + 1 < jv) & !((d(u, v) + d(nu, nv) - d(u, nu) - d(v, nv)) as f64 >= bound);
            return ok0 as u32 | (ok1 as u32) << 1 | (ok2 as u32) << 2;
        }
        let bound = self.exc[ru] + self.exc[rv] - 1e-6;
        let (cu, cv) = (self.cost[ru], self.cost[rv]);
        let (du, dv) = (self.rdist[ru], self.rdist[rv]);
        let (lu, lv) = (self.rload[ru], self.rload[rv]);
        let qv = p.dem[v];
        let ok0 = !((rem_u + ins1) as f64 >= bound) & (fa + Ls::floor(p, pen, dv + ins1, lv + qu) - cu - cv < -1e-6);
        let ok1 = !((rem_u + ins2) as f64 >= bound) & (fa + Ls::floor(p, pen, dv + ins2, lv + qu) - cu - cv < -1e-6);
        let gu = d(pu, v) + d(v, nu) - d(pu, u) - d(u, nu);
        let gv = d(pv, u) + d(u, nv) - d(pv, v) - d(v, nv);
        let ok2 = !((gu + gv) as f64 >= bound)
            & (Ls::floor(p, pen, du + gu, lu - qu + qv) + Ls::floor(p, pen, dv + gv, lv - qv + qu) - cu - cv < -1e-6);
        let x = nu;
        let pins1 = (d(v, u) + d(x, nv)).min(d(v, x) + d(u, nv));
        let pins2 = (d(pv, u) + d(x, v)).min(d(pv, x) + d(u, v));
        let ok4 = (nu != 0)
            & !((r0 - d(v, nv) + pins1) as f64 >= bound)
            & (fa2 + Ls::floor(p, pen, dv + pins1 - d(v, nv) + dux, lv + qu + qx) - (cu + cv) < -1e-6);
        let ok5 = (nu != 0)
            & !((r0 - d(pv, v) + pins2) as f64 >= bound)
            & (fa2 + Ls::floor(p, pen, dv + pins2 - d(pv, v) + dux, lv + qu + qx) - (cu + cv) < -1e-6);
        let d1 = d(u, v) + d(pv, nu) - d(u, nu) - d(pv, v);
        let d2 = d(v, u) + d(pu, nv) - d(v, nv) - d(pu, u);
        let mut ok6 = !(d1.min(d2) as f64 >= bound);
        if ok6 {
            // length and load of both routes after either exchange of route ends
            let over = |l: i32| (l - p.cap).max(0);
            let l1 = at.head + self.bw(v).load;
            let l2 = self.fw(v).load + at.tail;
            let f1 = (du + dv + d1) as f64 + pen.load * (over(l1) + over(lu + lv - l1)) as f64;
            let f2 = (du + dv + d2) as f64 + pen.load * (over(l2) + over(lu + lv - l2)) as f64;
            ok6 = f1.min(f2) - (cu + cv) < -1e-6;
        }
        ok0 as u32 | (ok1 as u32) << 1 | (ok2 as u32) << 2 | (ok4 as u32) << 4 | (ok5 as u32) << 5 | (ok6 as u32) << 6
    }

    // Tries the moves between u and v flagged by screen, in order; applies the first that lowers the penalised cost.
    #[inline(always)]
    fn try_pair(&mut self, p: &Inst, pen: &Pen, at: &Place, v: usize, mask: u32) -> bool {
        let Place { u, ru, i, nu, na, .. } = *at;
        let rv = self.route_of[v] as usize;
        let jv = self.pos_of[v] as usize;
        let (pv, nv) = (self.prv[v] as usize, self.nxt[v] as usize);
        if ru == rv {
            return (mask & 1 != 0 && self.relocate_within(p, pen, u, ru, i, jv, v, nv))
                || (mask & 2 != 0 && self.relocate_within(p, pen, u, ru, i, jv - 1, pv, v))
                || (mask & 4 != 0 && self.reverse_at(p, pen, u, ru, i, jv, nv));
        }
        (mask & 1 != 0 && self.relocate_between(p, pen, u, ru, i, rv, jv, v, nv))
            || (mask & 2 != 0 && self.relocate_between(p, pen, u, ru, i, rv, jv - 1, pv, v))
            || (mask & 4 != 0 && self.swap_at(p, pen, u, ru, i, v, rv, jv))
            || (mask & 16 != 0 && self.relocate_pair_between(p, pen, u, ru, i, nu, na, rv, jv, v, nv))
            || (mask & 32 != 0 && self.relocate_pair_between(p, pen, u, ru, i, nu, na, rv, jv - 1, pv, v))
            || (mask & 64 != 0 && self.tails_at(p, pen, u, ru, i, v, rv, jv))
    }

    // Moves u (position i of route ra) to just after position j of route rb (another route), between bj and bk.
    #[inline(always)]
    fn relocate_between(&mut self, p: &Inst, pen: &Pen, u: usize, ra: usize, i: usize, rb: usize, j: usize, bj: usize, bk: usize) -> bool {
        let (pu, nu) = (self.prv[u] as usize, self.nxt[u] as usize);
        let a_new = self.fw(pu).join(p, self.bw(nu));
        let b_new = self.fw(bj).join(p, &p.node(u)).join(p, self.bw(bk));
        let delta = pen.cost(p, &a_new) + pen.cost(p, &b_new) - self.cost[ra] - self.cost[rb];
        if delta < -1e-6 {
            self.nodes[ra].remove(i);
            self.nodes[rb].insert(j + 1, u as u32);
            self.refresh(p, pen, ra, i, i - 1, true);
            self.refresh(p, pen, rb, j + 1, j + 1, true);
            return true;
        }
        false
    }

    // Moves u (position i of route r) to just after position j of the same route, between bj and bk.
    #[inline(always)]
    fn relocate_within(&mut self, p: &Inst, pen: &Pen, u: usize, r: usize, i: usize, j: usize, bj: usize, bk: usize) -> bool {
        let su = p.node(u);
        let s = if i < j {
            self.fw(self.prv[u] as usize).join(p, &self.mid(p, r, i + 1, j)).join(p, &su).join(p, self.bw(bk))
        } else {
            self.fw(bj).join(p, &su).join(p, &self.mid(p, r, j + 1, i - 1)).join(p, self.bw(self.nxt[u] as usize))
        };
        if pen.cost(p, &s) - self.cost[r] < -1e-6 {
            let x = self.nodes[r].remove(i);
            if i < j {
                self.nodes[r].insert(j, x);
                self.refresh(p, pen, r, i, j, false);
            } else {
                self.nodes[r].insert(j + 1, x);
                self.refresh(p, pen, r, j + 1, i, false);
            }
            return true;
        }
        false
    }

    // Moves u (position i of route ra) and x after it, in either order, to just after position j of route rb, between bj and bk.
    #[inline(always)]
    fn relocate_pair_between(&mut self, p: &Inst, pen: &Pen, u: usize, ra: usize, i: usize, x: usize, na: usize, rb: usize, j: usize, bj: usize, bk: usize) -> bool {
        let a_new = self.fw(self.prv[u] as usize).join(p, self.bw(na));
        let base = self.cost[ra] + self.cost[rb];
        let ca = pen.cost(p, &a_new);
        let pair = p.node(u).join(p, &p.node(x));
        let rpair = p.node(x).join(p, &p.node(u));
        let b1 = self.fw(bj).join(p, &pair).join(p, self.bw(bk));
        let b2 = self.fw(bj).join(p, &rpair).join(p, self.bw(bk));
        let (c1, c2) = (pen.cost(p, &b1), pen.cost(p, &b2));
        let (cb, rev) = if c2 < c1 { (c2, true) } else { (c1, false) };
        if ca + cb - base < -1e-6 {
            self.nodes[ra].drain(i..i + 2);
            let (f, s) = if rev { (x, u) } else { (u, x) };
            self.nodes[rb].insert(j + 1, s as u32);
            self.nodes[rb].insert(j + 1, f as u32);
            self.refresh(p, pen, ra, i, i - 1, true);
            self.refresh(p, pen, rb, j + 1, j + 2, true);
            return true;
        }
        false
    }

    // Exchanges u (position i of route ra) and v (position j of route rb).
    #[inline(always)]
    fn swap_at(&mut self, p: &Inst, pen: &Pen, u: usize, ra: usize, i: usize, v: usize, rb: usize, j: usize) -> bool {
        let a_new = self.fw(self.prv[u] as usize).join(p, &p.node(v)).join(p, self.bw(self.nxt[u] as usize));
        let b_new = self.fw(self.prv[v] as usize).join(p, &p.node(u)).join(p, self.bw(self.nxt[v] as usize));
        let delta = pen.cost(p, &a_new) + pen.cost(p, &b_new) - self.cost[ra] - self.cost[rb];
        if delta < -1e-6 {
            self.nodes[ra][i] = v as u32;
            self.nodes[rb][j] = u as u32;
            self.refresh(p, pen, ra, i, i, false);
            self.refresh(p, pen, rb, j, j, false);
            return true;
        }
        false
    }

    // Exchanges route ends of ra (u at position i) and rb (v at position j) so that v follows u, or u follows v.
    #[inline(always)]
    fn tails_at(&mut self, p: &Inst, pen: &Pen, u: usize, ra: usize, i: usize, v: usize, rb: usize, j: usize) -> bool {
        let (pu, nu, pv, nv) = (self.prv[u] as usize, self.nxt[u] as usize, self.prv[v] as usize, self.nxt[v] as usize);
        let base = self.cost[ra] + self.cost[rb];
        // u -> v: a keeps ..=i then b from j; b keeps ..j then a from i+1
        let a1 = self.fw(u).join(p, self.bw(v));
        let b1 = self.fw(pv).join(p, self.bw(nu));
        let d1 = pen.cost(p, &a1) + pen.cost(p, &b1) - base;
        // v -> u: b keeps ..=j then a from i; a keeps ..i then b from j+1
        let b2 = self.fw(v).join(p, self.bw(u));
        let a2 = self.fw(pu).join(p, self.bw(nv));
        let d2 = pen.cost(p, &a2) + pen.cost(p, &b2) - base;
        if !(d1.min(d2) < -1e-6) {
            return false;
        }
        let mut va = core::mem::take(&mut self.nodes[ra]);
        let mut vb = core::mem::take(&mut self.nodes[rb]);
        let mut t = core::mem::take(&mut self.scratch);
        t.clear();
        let (la, ha, lb, hb);
        if d1 <= d2 {
            t.extend_from_slice(&va[i + 1..]);
            va.truncate(i + 1);
            va.extend_from_slice(&vb[j..]);
            vb.truncate(j);
            vb.extend_from_slice(&t);
            (la, ha, lb, hb) = (i + 1, i, j, j - 1);
        } else {
            t.extend_from_slice(&va[i..]);
            va.truncate(i);
            va.extend_from_slice(&vb[j + 1..]);
            vb.truncate(j + 1);
            vb.extend_from_slice(&t);
            (la, ha, lb, hb) = (i, i - 1, j + 1, j);
        }
        self.scratch = t;
        self.nodes[ra] = va;
        self.nodes[rb] = vb;
        self.refresh(p, pen, ra, la, ha, true);
        self.refresh(p, pen, rb, lb, hb, true);
        true
    }

    // Reverses positions i+1..=j of route r (u at i, nv after j).
    #[inline(always)]
    fn reverse_at(&mut self, p: &Inst, pen: &Pen, u: usize, r: usize, i: usize, j: usize, nv: usize) -> bool {
        let s = self.fw(u).join(p, &self.mid_rev(p, r, i + 1, j)).join(p, self.bw(nv));
        if pen.cost(p, &s) - self.cost[r] < -1e-6 {
            self.nodes[r][i + 1..=j].reverse();
            self.refresh(p, pen, r, i + 1, j, false);
            return true;
        }
        false
    }
}

#[derive(Clone, Copy)]
struct Place {
    u: usize,
    ru: usize,
    i: usize,
    pu: usize,
    nu: usize,
    na: usize,
    rem_u: i32,
    r0: i32,
    dux: i32,
    qu: i32,
    qx: i32,
    fa: f64,
    fa2: f64,
    // load of u's route, of the part up to and including u, and of the part from u on
    lu: i32,
    head: i32,
    tail: i32,
    // penalties of u's route rounded up
    room: i32,
    // where the distance rows of u, the stop after it and the stop before it start
    row_u: usize,
    row_x: usize,
    row_p: usize,
    // legs into u and out of it
    leg_in: i32,
    leg_out: i32,
}

struct Pop {
    feas: Vec<Indiv>,
    infeas: Vec<Indiv>,
}

// Biased fitness: rank by cost plus rank by diversity, the latter weighing less the more elite solutions are kept.
fn update_fitness(sub: &mut Vec<Indiv>) {
    let m = sub.len();
    if m <= 1 {
        if m == 1 {
            sub[0].fit = 0.0;
        }
        return;
    }
    let div: Vec<f64> = sub
        .iter()
        .map(|x| {
            let k = CLOSE.min(x.near.len()).max(1);
            x.near.iter().take(k).map(|y| y.0).sum::<f64>() / k as f64
        })
        .collect();
    let mut by_div: Vec<usize> = (0..m).collect();
    by_div.sort_by(|&a, &b| div[b].partial_cmp(&div[a]).unwrap());
    let mut div_rank = vec![0usize; m];
    for (r, &a) in by_div.iter().enumerate() {
        div_rank[a] = r;
    }
    let w = 1.0 - ELITE as f64 / m as f64;
    for a in 0..m {
        sub[a].fit = a as f64 / (m - 1) as f64 + w * div_rank[a] as f64 / (m - 1) as f64;
    }
}

// Adds x keeping the order by cost; distances to the others are kept sorted in each solution.
fn insert_sorted(sub: &mut Vec<Indiv>, mut x: Indiv, id: u64) {
    x.id = id;
    x.near.clear();
    for y in sub.iter_mut() {
        let d = x.distance(y);
        let at = y.near.partition_point(|e| e.0 < d);
        y.near.insert(at, (d, id));
        x.near.push((d, y.id));
    }
    x.near.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    let at = sub.iter().position(|y| y.cost > x.cost).unwrap_or(sub.len());
    sub.insert(at, x);
}

fn remove_at(sub: &mut Vec<Indiv>, k: usize) {
    let x = sub.remove(k);
    for y in sub.iter_mut() {
        if let Some(i) = y.near.iter().position(|e| e.1 == x.id) {
            y.near.remove(i);
        }
    }
}

// Cuts a population back to mu solutions.
fn survivors(sub: &mut Vec<Indiv>, mu: usize) {
    while sub.len() > mu {
        update_fitness(sub);
        // a copy of another solution goes first, else the worst biased fitness
        let w = (0..sub.len())
            .find(|&a| sub[a].near.first().map_or(false, |e| e.0 < 1e-9))
            .unwrap_or_else(|| (0..sub.len()).max_by(|&a, &b| sub[a].fit.partial_cmp(&sub[b].fit).unwrap()).unwrap());
        remove_at(sub, w);
    }
}

fn pick<'a>(pop: &'a Pop, rng: &mut SmallRng) -> &'a Indiv {
    let nf = pop.feas.len();
    let ni = pop.infeas.len();
    let get = |k: usize| if k < nf { &pop.feas[k] } else { &pop.infeas[k - nf] };
    let a = get(rng.gen_range(0..nf + ni));
    let b = get(rng.gen_range(0..nf + ni));
    if a.fit <= b.fit { a } else { b }
}

// Forward and backward summaries of a route with the depot at both ends.
fn summaries(p: &Inst, r: &[u32]) -> (Vec<Seg>, Vec<Seg>) {
    let mut s = (Vec::new(), Vec::new());
    summaries_into(p, r, &mut s);
    s
}

fn summaries_into(p: &Inst, r: &[u32], out: &mut (Vec<Seg>, Vec<Seg>)) {
    let m = r.len() + 2;
    let (fw, bw) = out;
    fw.clear();
    let mut s = p.node(0);
    fw.push(s);
    for &c in r {
        s = s.join(p, &p.node(c as usize));
        fw.push(s);
    }
    fw.push(s.join(p, &p.node(0)));
    bw.clear();
    bw.resize(m, Seg::default());
    let mut s = p.node(0);
    bw[m - 1] = s;
    for i in (0..r.len()).rev() {
        s = p.node(r[i] as usize).join(p, &s);
        bw[i + 1] = s;
    }
    bw[0] = p.node(0).join(p, &s);
}

// Puts each missing customer at its cheapest place by penalised cost.
fn insert_missing(p: &Inst, pen: &Pen, routes: &mut Vec<Vec<u32>>, missing: &[u32]) {
    let mut sm: Vec<(Vec<Seg>, Vec<Seg>)> = routes.iter().map(|r| summaries(p, r)).collect();
    let mut base: Vec<f64> = sm.iter().map(|(fw, _)| pen.cost(p, &fw[fw.len() - 1])).collect();
    // every route in one row, the depot before it and after it, with room for the customers to come and for
    // reading eight gaps at a time
    let sift = p.sym && wide_ok();
    let room = missing.len() + 10;
    let mut stops: Vec<u32> = Vec::new();
    let mut start: Vec<usize> = Vec::new();
    if sift {
        for r in routes.iter() {
            start.push(stops.len());
            stops.push(0);
            stops.extend_from_slice(r);
            stops.resize(stops.len() + room, 0);
        }
    }
    for &c in missing {
        let c = c as usize;
        let sc = p.node(c);
        let mut best = (f64::INFINITY, usize::MAX, 0usize);
        let qc = p.dem[c];
        for (r, (fw, bw)) in sm.iter().enumerate() {
            let tot = &fw[fw.len() - 1];
            let base = base[r];
            let (td, tl) = (tot.dist, tot.load + qc);
            let route = &routes[r];
            if sift {
                let over = pen.load * (tl - p.cap).max(0) as f64;
                let gaps = fw.len() - 1;
                let mut from = 0;
                while from < gaps {
                    // gaps that can still come in under the best so far
                    let mut m = unsafe { short_gaps(p, stops.as_ptr().add(*start.get_unchecked(r)), gaps, from, p.d.as_ptr().add(c * p.n), over_all(best.0 + base - over - td as f64)) };
                    while m != 0 {
                        let i = from + m.trailing_zeros() as usize;
                        m &= m - 1;
                        let a = if i == 0 { 0 } else { route[i - 1] as usize };
                        let b = if i == route.len() { 0 } else { route[i] as usize };
                        let dist = td + p.dist(a, c) + p.dist(c, b) - p.dist(a, b);
                        if Ls::floor(p, pen, dist, tl) - base < best.0 {
                            let x = fw[i].join(p, &sc).join(p, &bw[i + 1]);
                            let d = pen.cost(p, &x) - base;
                            if d < best.0 {
                                best = (d, r, i);
                            }
                        }
                    }
                    from += 8;
                }
                continue;
            }
            let mut a = 0usize;
            for i in 0..fw.len() - 1 {
                let b = if i == route.len() { 0 } else { route[i] as usize };
                let dist = td + p.dist(a, c) + p.dist(c, b) - p.dist(a, b);
                if Ls::floor(p, pen, dist, tl) - base < best.0 {
                    let x = fw[i].join(p, &sc).join(p, &bw[i + 1]);
                    let d = pen.cost(p, &x) - base;
                    if d < best.0 {
                        best = (d, r, i);
                    }
                }
                a = b;
            }
        }
        if routes.len() < p.fleet {
            let x = p.node(0).join(p, &sc).join(p, &p.node(0));
            if pen.cost(p, &x) < best.0 {
                routes.push(Vec::new());
                sm.push(summaries(p, &[]));
                base.push(0.0);
                if sift {
                    start.push(stops.len());
                    stops.resize(stops.len() + 1 + room, 0);
                }
                // filled below, after the insertion
                best = (0.0, routes.len() - 1, 0);
            }
        }
        let (_, r, i) = best;
        if sift {
            let at = start[r] + 1 + i;
            stops.copy_within(at..start[r] + 1 + routes[r].len(), at + 1);
            stops[at] = c as u32;
        }
        routes[r].insert(i, c as u32);
        summaries_into(p, &routes[r], &mut sm[r]);
        base[r] = pen.cost(p, &sm[r].0[sm[r].0.len() - 1]);
    }
}

// Route exchange: a run of neighbouring routes of one parent replaces the best matching run of the other.
fn route_exchange(p: &Inst, pen: &Pen, a: &Indiv, b: &Indiv, rng: &mut SmallRng, mark: &mut Vec<u8>) -> Vec<Vec<u32>> {
    let (na, nb) = (a.routes.len(), b.routes.len());
    if na < 2 || nb < 2 {
        return a.routes.clone();
    }
    let sa = rng.gen_range(0..na);
    let k = rng.gen_range(1..na.min(nb));
    for x in mark.iter_mut() {
        *x = 0;
    }
    for t in 0..k {
        for &c in &a.routes[(sa + t) % na] {
            mark[c as usize] = 1;
        }
    }
    // window of b with the most customers shared with a's run, the fewest others
    let score: Vec<i64> = b.routes.iter().map(|r| r.iter().map(|&c| if mark[c as usize] == 1 { 2 } else { -1 }).sum()).collect();
    let mut cur: i64 = (0..k).map(|t| score[t % nb]).sum();
    let (mut best, mut sb) = (cur, 0usize);
    for st in 1..nb {
        cur += score[(st + k - 1) % nb] - score[st - 1];
        if cur > best {
            best = cur;
            sb = st;
        }
    }
    let in_bwin = |r: usize| (r + nb - sb) % nb < k;
    for (r, route) in b.routes.iter().enumerate() {
        if !in_bwin(r) {
            for &c in route {
                mark[c as usize] |= 2;
            }
        }
    }
    // customers of b's run that a's run does not cover
    let missing: Vec<u32> = (0..nb).filter(|&r| in_bwin(r)).flat_map(|r| b.routes[r].iter().copied()).filter(|&c| mark[c as usize] & 1 == 0).collect();
    // child one: b outside the run without a's customers, plus a's run
    let mut c1: Vec<Vec<u32>> = (0..nb).filter(|&r| !in_bwin(r)).map(|r| b.routes[r].iter().copied().filter(|&c| mark[c as usize] & 1 == 0).collect()).collect();
    c1.extend((0..k).map(|t| a.routes[(sa + t) % na].clone()));
    // child two: b outside the run as is, plus a's run without b's customers
    let mut c2: Vec<Vec<u32>> = (0..nb).filter(|&r| !in_bwin(r)).map(|r| b.routes[r].clone()).collect();
    c2.extend((0..k).map(|t| a.routes[(sa + t) % na].iter().copied().filter(|&c| mark[c as usize] & 2 == 0).collect()));
    let mut miss2: Vec<u32> = missing.clone();
    miss2.retain(|&c| mark[c as usize] & 2 == 0);
    c1.retain(|r| !r.is_empty());
    c2.retain(|r| !r.is_empty());
    let mut m1 = missing;
    for i in (1..m1.len()).rev() {
        let j = rng.gen_range(0..=i);
        m1.swap(i, j);
    }
    insert_missing(p, pen, &mut c1, &m1);
    insert_missing(p, pen, &mut c2, &miss2);
    let cost = |rs: &Vec<Vec<u32>>| {
        rs.iter()
            .map(|r| {
                let s = r.iter().fold(p.node(0), |s, &c| s.join(p, &p.node(c as usize))).join(p, &p.node(0));
                pen.cost(p, &s)
            })
            .sum::<f64>()
    };
    if cost(&c1) <= cost(&c2) { c1 } else { c2 }
}

// Genetic search state on one instance.
struct Gen<'a> {
    p: &'a Inst,
    mu: usize,
    lambda: usize,
    pen: Pen,
    ls: Ls,
    pop: Pop,
    best: Option<Indiv>,
    mark: Vec<u8>,
    n_load_ok: usize,
    n_tw_ok: usize,
    n_seen: usize,
    next_id: u64,
    it: usize,
    kept: Vec<bool>,
}

impl<'a> Gen<'a> {
    fn new(p: &'a Inst, mu: usize, lambda: usize) -> Self {
        let maxd = p.d.iter().copied().max().unwrap_or(1) as f64;
        let maxq = p.dem.iter().copied().max().unwrap_or(1).max(1) as f64;
        let mut ls = Ls::new(p.n);
        ls.set_partners(p, PARTNERS, PARTNER_POOL);
        Gen {
            p,
            mu,
            lambda,
            pen: Pen { load: (maxd / maxq).clamp(0.1, 1000.0), tw: 10.0 },
            ls,
            pop: Pop { feas: Vec::new(), infeas: Vec::new() },
            best: None,
            mark: vec![0u8; p.n],
            n_load_ok: 0,
            n_tw_ok: 0,
            n_seen: 0,
            next_id: 0,
            it: 0,
            kept: Vec::new(),
        }
    }

    // Adds x to its half of the population and cuts that half back when it is full.
    fn insert(&mut self, x: Indiv, feasible: bool) {
        let sub = if feasible { &mut self.pop.feas } else { &mut self.pop.infeas };
        insert_sorted(sub, x, self.next_id);
        if sub.len() > self.mu + self.lambda {
            survivors(sub, self.mu);
        }
    }

    // A plan into the population as it is, without local search; kept as the best if it is.
    fn put(&mut self, routes: Vec<Vec<u32>>) {
        let x = Indiv::new(self.p, &self.pen, routes);
        self.next_id += 1;
        let ok = x.feasible() && x.routes.len() <= self.p.fleet;
        if ok && self.best.as_ref().map_or(true, |b| x.dist < b.dist) {
            self.best = Some(x.clone());
        }
        self.insert(x, ok);
    }

    // A plan into the population as it is, only if it is a new best. True if it is.
    fn offer(&mut self, routes: Vec<Vec<u32>>) -> bool {
        let x = Indiv::new(self.p, &self.pen, routes);
        if x.feasible() && x.routes.len() <= self.p.fleet && self.best.as_ref().map_or(true, |b| x.dist < b.dist) {
            self.best = Some(x.clone());
            self.next_id += 1;
            self.insert(x, true);
            return true;
        }
        false
    }

    // Local search on a plan, repair when infeasible, then into the population. True if a new best.
    fn add(&mut self, routes: Vec<Vec<u32>>, rng: &mut SmallRng) -> bool {
        let p = self.p;
        self.ls.load(p, &self.pen, &routes);
        // routes taken whole from a parent start as already searched
        for (r, &k) in self.kept.iter().enumerate() {
            if k {
                self.ls.settle(r);
            }
        }
        self.kept.clear();
        self.ls.run(p, &self.pen, rng);
        let x = Indiv::new(p, &self.pen, self.ls.routes());
        self.n_seen += 1;
        if x.excess_load == 0 {
            self.n_load_ok += 1;
        }
        if x.excess_tw == 0 {
            self.n_tw_ok += 1;
        }
        let mut better = false;
        if !x.feasible() {
            // the infeasible plan goes in as it is; a repaired copy is tried with growing penalties
            let mut cur = x.routes.clone();
            for f in [5.0, 20.0, 100.0] {
                let strong = Pen { load: self.pen.load * f, tw: self.pen.tw * f };
                self.ls.load(p, &strong, &cur);
                for r in 0..self.ls.nodes.len() {
                    if self.ls.excess(r) <= 0.0 {
                        self.ls.settle(r);
                    }
                }
                self.ls.run(p, &strong, rng);
                let y = Indiv::new(p, &self.pen, self.ls.routes());
                if y.feasible() {
                    if self.best.as_ref().map_or(true, |b| y.dist < b.dist) {
                        self.best = Some(y.clone());
                        better = true;
                    }
                    self.next_id += 1;
                    self.insert(y, true);
                    break;
                }
                cur = y.routes;
            }
        }
        self.next_id += 1;
        let ok = x.feasible() && x.routes.len() <= p.fleet;
        if ok && self.best.as_ref().map_or(true, |b| x.dist < b.dist) {
            self.best = Some(x.clone());
            better = true;
        }
        self.insert(x, ok);
        better
    }

    // A fresh plan from the shuffled greedy construction. True if a new best.
    fn fresh(&mut self, rng: &mut SmallRng) -> bool {
        let mut routes = strip(&greedy_shuffled(self.p, rng));
        if routes.len() > self.p.fleet {
            routes.sort_by_key(|r| core::cmp::Reverse(r.len()));
            let extra: Vec<u32> = routes.drain(self.p.fleet..).flatten().collect();
            insert_missing(self.p, &self.pen, &mut routes, &extra);
        }
        self.add(routes, rng)
    }

    // One offspring from two parents. True if a new best.
    fn step(&mut self, rng: &mut SmallRng) -> bool {
        let p = self.p;
        update_fitness(&mut self.pop.feas);
        update_fitness(&mut self.pop.infeas);
        let routes = {
            let a = pick(&self.pop, rng);
            let b = pick(&self.pop, rng);
            // each offspring takes one number from the stream first
            let _: u32 = rng.gen_range(0..100);
            let routes = route_exchange(p, &self.pen, a, b, rng, &mut self.mark);
            // routes that are exactly a route of either parent
            let same = |x: &Indiv, r: &Vec<u32>| {
                let m = r.len();
                (0..m).all(|i| x.pred[r[i] as usize] == if i == 0 { 0 } else { r[i - 1] } && x.succ[r[i] as usize] == if i + 1 == m { 0 } else { r[i + 1] })
            };
            self.kept = routes.iter().map(|r| same(a, r) || same(b, r)).collect();
            routes
        };
        let better = self.add(routes, rng);
        self.it += 1;
        if self.it % ADAPT_EVERY == 0 && self.n_seen > 0 {
            let fl = self.n_load_ok as f64 / self.n_seen as f64;
            let ft = self.n_tw_ok as f64 / self.n_seen as f64;
            let adapt = |w: f64, share: f64| {
                if share < FEASIBLE_SHARE {
                    (w * PENALTY_UP).min(1e5)
                } else if share > FEASIBLE_SHARE {
                    (w * PENALTY_DOWN).max(0.1)
                } else {
                    w
                }
            };
            self.pen.load = adapt(self.pen.load, fl);
            self.pen.tw = adapt(self.pen.tw, ft);
            self.n_load_ok = 0;
            self.n_tw_ok = 0;
            self.n_seen = 0;
            let pen = self.pen;
            for x in self.pop.infeas.iter_mut() {
                x.recost(&pen);
            }
            self.pop.infeas.sort_by(|a, b| a.cost.partial_cmp(&b.cost).unwrap());
        }
        better
    }
}

// Genetic search on one instance from the given plan; returns the best feasible solution found.
fn ga(p: &Inst, tier: &Tier, seed: &[Vec<u32>], rng: &mut SmallRng) -> Option<Indiv> {
    let mut g = Gen::new(p, tier.mu, tier.lambda);
    g.offer(seed.to_vec());
    g.add(seed.to_vec(), rng);
    for _ in 0..tier.fresh {
        g.fresh(rng);
    }
    let mut stall = 0usize;
    for _ in 0..tier.iters {
        if stall >= tier.stall {
            break;
        }
        if g.step(rng) {
            stall = 0;
        } else {
            stall += 1;
        }
    }
    g.best
}

// Genetic search that starts from fresh plans only; the given plan joins once the search
// matches it or half the iterations are spent.
fn ga_held(p: &Inst, tier: &Tier, seed: &[Vec<u32>], rng: &mut SmallRng) -> Option<Indiv> {
    let pen1 = Pen { load: 1.0, tw: 1.0 };
    let mut held = Some(Indiv::new(p, &pen1, seed.to_vec())).filter(|x| x.feasible() && x.routes.len() <= p.fleet);
    let mut g = Gen::new(p, tier.mu, tier.lambda);
    for _ in 0..tier.fresh.max(2) {
        g.fresh(rng);
    }
    let mut stall = 0usize;
    for it in 0..tier.iters {
        if stall >= tier.stall {
            break;
        }
        if held.as_ref().map_or(false, |h| it >= tier.iters / 2 || stall >= tier.stall / 2 || g.best.as_ref().map_or(false, |b| b.dist <= h.dist)) {
            g.put(held.take().unwrap().routes);
            stall = 0;
        }
        if g.step(rng) {
            stall = 0;
        } else {
            stall += 1;
        }
    }
    if let Some(h) = held {
        g.put(h.routes);
    }
    g.best
}

// Mean position of a route's customers, as an angle around the depot.
fn route_angle(p: &Inst, r: &[u32]) -> f64 {
    let (mut sx, mut sy) = (0.0, 0.0);
    for &c in r {
        sx += p.xy[c as usize].0;
        sy += p.xy[c as usize].1;
    }
    sy.atan2(sx)
}

// Routes without the depot at their ends.
fn strip(plan: &[Vec<usize>]) -> Vec<Vec<u32>> {
    plan.iter().map(|r| r[1..r.len() - 1].iter().map(|&c| c as u32).collect()).collect()
}

// The whole search on one instance. Saves the best plan as it improves and returns the final one, depot at both ends.
fn search(p: &Inst, track: &Track, stop: Option<&Stop>, rng: &mut SmallRng, save: &dyn Fn(&Solution) -> Result<()>) -> Result<Vec<Vec<usize>>> {
    let greedy = strip(&greedy_plan(p));
    let emit = |b: &Indiv| {
        let _ = save(&Solution { routes: b.plan() });
    };
    // quality of a plan of length d: its saving against the greedy plan, in millionths
    let base = Indiv::new(p, &Pen { load: 1.0, tw: 1.0 }, greedy.clone()).dist as f64;
    let quality = |d: i64| (base - d as f64) / base * 1e6;
    let mut full = Gen::new(p, MU, LAMBDA);
    full.offer(greedy.clone());
    full.add(greedy, rng);
    for _ in 0..FRESH {
        if full.fresh(rng) {
            emit(full.best.as_ref().unwrap());
        }
    }
    if let (Some(s), Some(b)) = (stop, full.best.as_ref()) {
        // nothing to judge by while no fresh plan is shorter than the greedy one
        let q = quality(b.dist);
        if q > 0.0 && s.out_of_reach(0, q) {
            return Ok(b.plan());
        }
    }
    let stop_dist = stop.map_or(-1.0, |s| base * (1.0 - (s.target + s.above) / 1e6));
    for _ in 0..ITERS {
        if full.step(rng) {
            emit(full.best.as_ref().unwrap());
        }
        if full.best.as_ref().map_or(false, |b| b.dist as f64 <= stop_dist) {
            break;
        }
    }
    let mut best = full.best.clone().ok_or_else(|| anyhow!("no feasible plan"))?;
    if stop.map_or(false, |s| s.out_of_reach(1, quality(best.dist)) || s.reached(quality(best.dist))) {
        return Ok(best.plan());
    }
    emit(&best);
    // improve groups of neighbouring routes as smaller instances
    let pen0 = Pen { load: 1.0, tw: 1.0 };
    let phases = track.phases + if stop.is_some() { track.extra } else { 0 };
    for phase in 0..phases {
        let tier = track.tier(phase);
        // routes in order of angle, starting from a different route each phase
        let mut keyed: Vec<(f64, Vec<u32>)> = best.routes.iter().map(|r| (route_angle(p, r), r.clone())).collect();
        keyed.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        let mut routes: Vec<Vec<u32>> = keyed.into_iter().map(|x| x.1).collect();
        let nr = routes.len();
        let shift = (phase * 7919 + rng.gen_range(0..nr.max(1))) % nr.max(1);
        routes.rotate_left(shift);
        // runs of routes with at least the tier's number of customers; the last group has at least two routes
        let mut groups: Vec<core::ops::Range<usize>> = Vec::new();
        let mut k = 0;
        while k < nr {
            let from = k;
            let mut size = 0;
            while k < nr && (size < tier.group || nr - k < 2) {
                size += routes[k].len();
                k += 1;
            }
            groups.push(from..k);
        }
        let ng = groups.len();
        let mut out: Vec<Vec<u32>> = Vec::with_capacity(nr + 4);
        // vehicles not in use; each group may use them
        let mut free = p.fleet - nr;
        let mut gained = 0;
        for (gi, gr) in groups.iter().enumerate() {
            let group = &routes[gr.clone()];
            let cust: Vec<u32> = group.iter().flatten().copied().collect();
            let sp = p.sub(&cust, group.len() + free);
            let mut local_of = vec![0u32; p.n];
            for (i, &g) in cust.iter().enumerate() {
                local_of[g as usize] = i as u32 + 1;
            }
            let seed: Vec<Vec<u32>> = group.iter().map(|r| r.iter().map(|&g| local_of[g as usize]).collect()).collect();
            let start = Indiv::new(&sp, &pen0, seed.clone());
            let got = if tier.hold { ga_held(&sp, tier, &seed, rng) } else { ga(&sp, tier, &seed, rng) };
            match got {
                Some(g) if g.dist < start.dist => {
                    gained += start.dist - g.dist;
                    free = free + group.len() - g.routes.len();
                    for r in g.routes {
                        out.push(r.iter().map(|&l| cust[l as usize - 1]).collect());
                    }
                }
                _ => out.extend_from_slice(group),
            }
            // the target can be reached in the middle of a phase
            if gi + 1 < ng && stop.map_or(false, |s| s.reached(quality(best.dist - gained))) {
                let mut plan = out.clone();
                plan.extend_from_slice(&routes[gr.end..]);
                let x = Indiv::new(p, &pen0, plan);
                if x.feasible() && x.routes.len() <= p.fleet {
                    emit(&x);
                    return Ok(x.plan());
                }
            }
        }
        // the joined plan goes into the whole-instance population, improved and as it is
        full.add(out.clone(), rng);
        full.offer(out);
        let fb = full.best.as_ref().unwrap();
        if fb.dist < best.dist {
            best = fb.clone();
        }
        emit(&best);
        let q = quality(best.dist);
        if stop.map_or(false, |s| s.reached(q) || s.out_of_reach(phase + 2, q)) {
            break;
        }
    }
    Ok(best.plan())
}

// Hyperparameters, all optional:
//   "target"  quality to reach, in millionths of the greedy plan's length (default: the built-in value for the instance size)
//   "above"   margin over the target that ends the run (default 0)
//   "stop"    0 turns the stop rule off, so every phase runs (default 1)
pub fn solve_challenge(challenge: &Challenge, save_solution: &dyn Fn(&Solution) -> Result<()>, hyperparameters: &Option<Map<String, Value>>) -> Result<()> {
    let number = |k: &str, d: f64| hyperparameters.as_ref().and_then(|m| m.get(k)).and_then(|v| v.as_f64()).unwrap_or(d);
    let track = Track::nearest(challenge.num_nodes);
    let stop = if number("stop", 1.0) != 0.0 { Some(Stop { target: number("target", track.target as f64), above: number("above", 0.0), gains: track.gains }) } else { None };
    let p = Inst::new(challenge);
    let mut rng = SmallRng::from_seed(challenge.seed);
    let plan = search(&p, track, stop.as_ref(), &mut rng, save_solution)?;
    save_solution(&Solution { routes: plan })
}

pub fn help() {
    println!("route_lumen: hybrid genetic search with penalised capacity and time windows, then group-wise improvement in effort tiers.");
    println!("Hyperparameters (optional): \"target\" quality to reach (x1e6), \"above\" margin over the target, \"stop\" 0 to disable the stop rule.");
}
