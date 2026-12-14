// Flexible scheduling. 0 is a sentinel on each chain. Heads and tails are inclusive.
use super::*;
use rand::{rngs::SmallRng, Rng, SeedableRng};
const K: usize = 32;
const BIG: i32 = 1 << 24;
#[derive(Default, Copy, Clone)]
struct Node {
    jp: usize,
    jn: usize,
    mp: usize,
    mn: usize,
    m: usize,
    p: i32,
    h: i32,
    t: i32,
}
#[derive(Clone)]
struct Graph {
    a: Vec<Node>,
    first: [usize; K],
    last: [usize; K],
    work: [i32; K],
    total: i32,
}
struct Data {
    jobs: Vec<(usize, usize)>,
    mach: usize,
    n: usize,
    time: Vec<[i32; K]>,
    cost: Vec<[i32; K]>,
    eligible: Vec<Vec<(usize, i32, i32)>>,
    minp: Vec<i32>,
    lb: i32,
}
impl Data {
    fn new(c: &Challenge) -> Self {
        let mut jobs = Vec::new();
        let mut time = vec![[0; K]];
        let mut elig = vec![Vec::new()];
        let mut minp = vec![0];
        for (route, &times) in c.product_processing_times.iter().zip(&c.jobs_per_product) {
            for _ in 0..times {
                let s = time.len();
                for row in route {
                    let mut a = [0; K];
                    let mut e = Vec::new();
                    for (&m, &p) in row {
                        a[m] = p as i32;
                    }
                    for (m, &p) in a.iter().enumerate() {
                        if p != 0 {
                            e.push((m, p, 0i32));
                        }
                    }
                    e.sort_unstable_by_key(|x| (x.1, x.0));
                    minp.push(e[0].1);
                    time.push(a);
                    elig.push(e);
                }
                jobs.push((s, time.len() - 1));
            }
        }
        let n = time.len() - 1;
        let mach = c.num_machines;
        // Maximise the routing LP dual. Every iterate is independently a valid lower bound.
        let mut w = [1000000i64; K];
        let mut best = (0, w);
        for it in 0..100 {
            let mut l = [0i64; K];
            let mut val = 0i64;
            for e in &elig[1..] {
                let mut b = (i64::MAX, 0, 0);
                for &(m, p, _) in e {
                    b = b.min((p as i64 * w[m], m, p));
                }
                val += b.0;
                l[b.1] += b.2 as i64;
            }
            let sum = w[..mach].iter().sum::<i64>();
            let b = (val * 1000 + sum - 1) / sum;
            if b > best.0 {
                best = (b, w)
            }
            let avg = l[..mach].iter().sum::<i64>() / mach as i64;
            for m in 0..mach {
                w[m] = (w[m] + (l[m] - avg) * 168000 / (avg * (6 + it))).clamp(150000, 2800000)
            }
        }
        let mut cost = vec![[BIG; K]; n + 1];
        for v in 1..=n {
            let e = &mut elig[v];
            let base = e
                .iter()
                .map(|&(m, p, _)| best.1[m] * p as i64)
                .min()
                .unwrap();
            for (m, p, k) in e.iter_mut() {
                *k = ((best.1[*m] * *p as i64 - base + 500000) / 1000000) as i32;
                cost[v][*m] = *k;
            }
            e.sort_unstable_by_key(|x| (x.2, x.1, x.0))
        }
        Self {
            n,
            mach,
            jobs,
            time,
            eligible: elig,
            cost,
            minp,
            lb: ((best.0 + 999) / 1000) as i32,
        }
    }
    fn blank(&self) -> Graph {
        let mut g = Graph {
            a: vec![Node::default(); self.n + 1],
            first: [0; K],
            last: [0; K],
            work: [0; K],
            total: 0,
        };
        for &(f, l) in &self.jobs {
            for v in f..l {
                g.a[v].jn = v + 1;
                g.a[v + 1].jp = v;
            }
        }
        g
    }
    fn build(&self, reverse: bool, rng: &mut SmallRng) -> Graph {
        let mut g = self.blank();
        let mut op = [0usize; 64];
        let mut rem = [0i32; 64];
        let mut ready = [0i32; 64];
        let mut free = [0i32; K];
        for (j, &(f, l)) in self.jobs.iter().enumerate() {
            op[j] = if reverse { l } else { f };
            rem[j] = self.minp[f..=l].iter().sum();
        }
        let mut count = self.jobs.len();
        let k = rng.gen_range(5..19);
        let r = rng.gen_range(24..95);
        let z = rng.gen_range(0..80);
        let mut last_t = 0;
        // Choose the least costly bottleneck placement. Protect jobs with few remaining choices.
        for _ in 0..self.n {
            let mut pick = (i32::MAX, 0, 0, 0, 0);
            for j in 0..count {
                let v = op[j];
                let t = ready[j];
                let mut best = BIG;
                let mut second = BIG;
                let mut dest = (0, 0, 0);
                for &(m, p, x) in &self.eligible[v] {
                    let st = t.max(free[m]);
                    let val = st * 100 + x * k * 100 + (st - free[m]) * z;
                    if val < best {
                        second = best;
                        best = val;
                        dest = (m, st, p)
                    } else if val < second {
                        second = val
                    }
                }
                let (m, st, p) = dest;
                let regret = (second - best).min(12000);
                let key = st * 100 - (r * regret) / 100 - rem[j] * 5
                    + (st - free[m]) * 20
                    + (t - last_t).max(0) * 8;
                pick = pick.min((key, j, m, st, p));
            }
            let (_, j, m, st, p) = pick;
            let v = op[j];
            last_t = st;
            g.link(v, m, if reverse { 0 } else { g.last[m] }, p);
            rem[j] -= self.minp[v];
            ready[j] = st + p;
            free[m] = st + p;
            op[j] = if reverse { g.a[v].jp } else { g.a[v].jn };
            if op[j] == 0 {
                count -= 1;
                op[j] = op[count];
                ready[j] = ready[count];
                rem[j] = rem[count];
            }
        }
        assert!(g.refresh());
        g
    }
}
#[derive(Copy, Clone, Default, Debug)]
enum Change {
    #[default]
    Idle,
    Move(usize, usize, usize),
    Exchange(usize, usize),
    Reverse(usize, usize),
}
#[derive(Default)]
struct Update {
    queue: Vec<usize>,
    seen: Vec<bool>,
}
impl Graph {
    #[inline(always)]
    fn detach(&mut self, v: usize) {
        let Node { mp, mn, m, p, .. } = self.a[v];
        if mp == 0 {
            self.first[m] = mn
        } else {
            self.a[mp].mn = mn
        }
        if mn == 0 {
            self.last[m] = mp
        } else {
            self.a[mn].mp = mp
        }
        self.work[m] -= p;
        self.total -= p;
    }
    #[inline(always)]
    fn link(&mut self, v: usize, m: usize, mp: usize, p: i32) {
        let mn = if mp == 0 {
            self.first[m]
        } else {
            self.a[mp].mn
        };
        if mp == 0 {
            self.first[m] = v
        } else {
            self.a[mp].mn = v
        }
        if mn == 0 {
            self.last[m] = v
        } else {
            self.a[mn].mp = v
        }
        let x = &mut self.a[v];
        x.m = m;
        x.p = p;
        x.mp = mp;
        x.mn = mn;
        self.work[m] += p;
        self.total += p;
    }
    fn solution(&self, d: &Data) -> Solution {
        Solution {
            job_schedule: d
                .jobs
                .iter()
                .map(|&(s, e)| {
                    self.a[s..=e]
                        .iter()
                        .map(|n| (n.m, (n.h - n.p) as u32))
                        .collect()
                })
                .collect(),
        }
    }
    #[inline(always)]
    fn span(&self, d: &Data) -> i32 {
        self.last[..d.mach]
            .iter()
            .map(|&v| self.a[v].h)
            .max()
            .unwrap()
    }
    fn refresh(&mut self) -> bool {
        let mut queue = Vec::with_capacity(self.a.len());
        let mut rem = vec![0u8; self.a.len()];
        for (v, x) in self.a.iter().enumerate().skip(1) {
            rem[v] = (x.mp != 0) as u8 + (x.jp != 0) as u8;
            if rem[v] == 0 {
                queue.push(v)
            }
        }
        let mut pos = 0;
        while pos < queue.len() {
            let v = queue[pos];
            pos += 1;
            let x = self.a[v];
            self.a[v].h = self.a[x.mp].h.max(self.a[x.jp].h) + x.p;
            for w in [x.mn, x.jn] {
                if w > 0 {
                    rem[w] -= 1;
                    if rem[w] == 0 {
                        queue.push(w)
                    }
                }
            }
        }
        if queue.len() + 1 != self.a.len() {
            return false;
        }
        for &v in queue.iter().rev() {
            let x = self.a[v];
            self.a[v].t = self.a[x.mn].t.max(self.a[x.jn].t) + x.p;
        }
        true
    }
    // Recompute only the transitive change of modified arcs. Increasing values in a cycle force rejection.
    #[inline(always)]
    fn update<const F: bool>(&mut self, seed: [usize; 6], u: &mut Update, cap: i32) -> bool {
        u.queue.clear();
        for v in seed {
            if v != 0 && !u.seen[v] {
                u.seen[v] = true;
                u.queue.push(v)
            }
        }
        let mut i = 0;
        while i < u.queue.len() {
            let v = u.queue[i];
            i += 1;
            u.seen[v] = false;
            let x = self.a[v];
            if F {
                let h = self.a[x.mp].h.max(self.a[x.jp].h) + x.p;
                if h == x.h {
                    continue;
                }
                if h > cap || i > 4000 {
                    return false;
                }
                self.a[v].h = h;
            } else {
                let t = self.a[x.mn].t.max(self.a[x.jn].t) + x.p;
                if t == x.t {
                    continue;
                }
                if t > cap || i > 4000 {
                    return false;
                }
                self.a[v].t = t;
            }
            for w in if F { [x.mn, x.jn] } else { [x.mp, x.jp] } {
                if w != 0 && !u.seen[w] {
                    u.seen[w] = true;
                    u.queue.push(w)
                }
            }
        }
        true
    }
    fn edit(&mut self, d: &Data, c: Change) -> (Change, [usize; 6], [usize; 6]) {
        match c {
            Change::Idle => unreachable!(),
            Change::Move(v, m, mp) => {
                let a = self.a[v];
                self.detach(v);
                self.link(v, m, mp, d.time[v][m]);
                (
                    Change::Move(v, a.m, a.mp),
                    [a.mn, v, self.a[v].mn, 0, 0, 0],
                    [a.mp, v, mp, 0, 0, 0],
                )
            }
            Change::Reverse(v, w) => {
                let a = self.a[v];
                let b = self.a[w];
                debug_assert_eq!(a.mn, w);
                self.detach(w);
                self.link(w, a.m, a.mp, b.p);
                (
                    Change::Reverse(w, v),
                    [w, v, b.mn, 0, 0, 0],
                    [v, w, a.mp, 0, 0, 0],
                )
            }
            Change::Exchange(v, w) => {
                let a = self.a[v];
                let b = self.a[w];
                debug_assert_ne!(a.m, b.m);
                self.detach(v);
                self.detach(w);
                self.link(v, b.m, b.mp, d.time[v][b.m]);
                self.link(w, a.m, a.mp, d.time[w][a.m]);
                (
                    Change::Exchange(w, v),
                    [v, w, a.mn, b.mn, 0, 0],
                    [w, v, a.mp, b.mp, 0, 0],
                )
            }
        }
    }
    fn apply(&mut self, d: &Data, c: Change, u: &mut Update, cap: i32) -> bool {
        let (back, f, b) = self.edit(d, c);
        if !self.update::<true>(f, u, cap) || !self.update::<false>(b, u, cap) {
            u.seen.fill(false);
            self.edit(d, back);
            assert!(self.refresh());
            return false;
        }
        true
    }
}
struct Search {
    tabu: Vec<u32>,
    // Hint by position in time. Walk from this hint to the exact boundary after edits.
    finger: [[usize; 64]; K],
    path: Vec<usize>,
    update: Update,
}
impl Search {
    fn new(d: &Data) -> Self {
        Self {
            tabu: vec![0; d.n + 1],
            finger: [[0; 64]; K],
            path: Vec::with_capacity(100),
            update: Update {
                queue: Vec::with_capacity(d.n * 2),
                seen: vec![false; d.n + 1],
            },
        }
    }
    #[inline(always)]
    fn end_before(&mut self, g: &Graph, m: usize, t: i32) -> usize {
        let row = &mut self.finger[m][((t as usize) >> 7).min(63)];
        let mut w = *row;
        if w == 0 || g.a[w].m != m {
            w = if t < 2250 { g.first[m] } else { g.last[m] }
        }
        if w == 0 {
            return 0;
        }
        if g.a[w].h > t {
            while w != 0 && g.a[w].h > t {
                w = g.a[w].mp
            }
        } else {
            while g.a[w].mn != 0 && g.a[g.a[w].mn].h <= t {
                w = g.a[w].mn
            }
        }
        *row = w;
        w
    }
    fn route(&mut self, g: &Graph, d: &Data, span: i32, rng: &mut SmallRng) {
        let start = rng.gen_range(0..d.mach);
        let mut v = 0;
        for ix in start..(start + d.mach) {
            v = g.last[if ix >= d.mach { ix - d.mach } else { ix }];
            if g.a[v].h == span {
                break;
            }
        }
        self.path.clear();
        while v != 0 {
            self.path.push(v);
            let x = g.a[v];
            let (p, q) = (g.a[x.mp].h, g.a[x.jp].h);
            v = if p > q || p == q && rng.gen::<bool>() {
                x.mp
            } else {
                x.jp
            };
        }
    }
    fn find(
        &mut self,
        g: &Graph,
        d: &Data,
        span: i32,
        it: u32,
        mix: i32,
        limit: i32,
        clip: i32,
        probe: i32,
        noise: i32,
        cut: i32,
        full: bool,
        rng: &mut SmallRng,
    ) -> Change {
        let a = &g.a;
        let cap = span + limit;
        let budget = if full { 1000 } else { cut };
        let mut cand = Change::Idle;
        let mut rank = BIG;
        self.route(g, d, span, rng);
        let extra = probe > 0 && rng.gen_range(0..100) < probe;
        if extra {
            for _ in 0..30 {
                let v = rng.gen_range(1..=d.n);
                if d.cost[v][a[v].m] > 0 {
                    self.path.push(v)
                }
            }
        }
        let offset = rng.gen_range(0..self.path.len());
        macro_rules! offer {
            ($s:expr,$dw:expr,$drc:expr,$tab:expr,$edit:expr) => {{
                let s = $s;
                if s <= cap && !($tab) {
                    let mut score = (s - span).max(-clip) * 100 + mix * ($drc) + ($dw);
                    if noise > 0 && score < rank + noise {
                        score += rng.gen_range(0..noise)
                    }
                    if score < rank {
                        rank = score;
                        cand = $edit
                    }
                }
            }};
        }
        for ix in offset..offset + self.path.len() {
            let v = self.path[if ix >= self.path.len() {
                ix - self.path.len()
            } else {
                ix
            }];
            let x = a[v];
            if self.tabu[v] > it {
                continue;
            }
            let r = a[x.jp].h;
            let q = a[x.jn].t;
            if x.mn != 0 {
                let w = x.mn;
                let y = a[w];
                if y.jp != v && x.h + y.t == span && (r >= a[x.mp].h || a[y.jn].t >= a[y.mn].t) {
                    let h = a[x.mp].h.max(a[y.jp].h) + y.p;
                    let t = a[y.mn].t.max(q) + x.p;
                    let s = (h + t).max(r + t).max(h + a[y.jn].t);
                    offer!(s, 0, 0, self.tabu[w] > it, Change::Reverse(v, w));
                }
            }
            let curr = d.cost[v][x.m];
            for &(k, p, cost) in &d.eligible[v] {
                if cost > curr + budget {
                    break;
                }
                if k == x.m {
                    continue;
                }
                let dc = cost - curr;
                let dw = p - x.p;
                let single = g.work[k] + p <= cap && mix * dc + dw - clip * 100 < rank;
                let hi = cap - q - p;
                if hi < r {
                    continue;
                }
                let lim = cap - r - p;
                let mut w = self.end_before(g, k, hi);
                let mut b = if w == 0 { g.first[k] } else { a[w].mn };
                loop {
                    let bt = a[b].t;
                    if single && bt <= lim {
                        let s = r.max(a[w].h) + p + q.max(bt);
                        offer!(s, dw, dc, false, Change::Move(v, k, w));
                    }
                    if b != 0 {
                        let y = a[b];
                        let dy = d.time[b][x.m];
                        if a[y.mn].t > lim {
                            break;
                        }
                        if dy != 0 && v != y.jp && v != y.jn {
                            let s2 = a[y.jp].h.max(a[x.mp].h) + dy + a[y.jn].t.max(a[x.mn].t);
                            if s2 <= cap {
                                let s1 = r.max(a[w].h) + p + q.max(a[y.mn].t);
                                let d2 = dc + d.cost[b][x.m] - d.cost[b][k];
                                offer!(
                                    s1.max(s2),
                                    dw + dy - y.p,
                                    d2,
                                    self.tabu[b] > it,
                                    Change::Exchange(v, b)
                                );
                            }
                        }
                    }
                    if w == 0 || bt > lim {
                        break;
                    }
                    b = w;
                    w = a[w].mp;
                }
            }
        }
        cand
    }
}
// Routing cost is emphasized early in each phase. Near the end, prioritize
// shortening the longest chain while preserving the best feasible schedule.
const ITERATIONS: u32 = 1240000;
pub(super) fn flexible(
    c: &Challenge,
    save: &dyn Fn(&Solution) -> Result<()>,
    ceiling: i32,
    effort: u32,
) -> Result<()> {
    let floor = fuel_left() / 100;
    let d = Data::new(c);
    let mut rng = SmallRng::from_seed(c.seed);
    let mut g = d.build(false, &mut rng);
    let mut rec = g.span(&d);
    if rec < ceiling {
        save(&g.solution(&d))?;
    }
    let mut saved = rec.min(ceiling);
    for j in 1..8 {
        if fuel_left() <= floor {
            break;
        }
        let alt = d.build(j % 2 == 1, &mut rng);
        let amount = alt.span(&d);
        if amount < rec {
            g = alt;
            rec = amount;
        }
    }
    let mut best = g.clone();
    let mut search = Search::new(&d);
    let mut span = rec;
    let mut stale = 0u32;
    let mut origin = 0u32;
    let period = 6500u32;
    let strength = 67;
    let tenure = 22u32;
    let limit = 26;

    for it in 1..=ITERATIONS * effort {
        if ((it - 1) & 15) == 0 && fuel_left() <= floor || rec <= d.lb {
            break;
        }
        if stale > 145000 || span > rec + 150 {
            g.clone_from(&best);
            span = rec;
            search.tabu.fill(0);
            stale = 0;
            origin = rng.gen_range(0..period);
        }
        let phase = (it + origin) % period * 100 / period;
        let weight = if phase < 55 {
            strength * 17 / 10
        } else if phase < 85 {
            strength * 7 / 10
        } else {
            strength / 4
        };

        let all = it <= 1800 || rng.gen_range(0..100) < 4;
        let change = search.find(
            &g, &d, span, it, weight, limit, 10, 12, 200, 11, all, &mut rng,
        );
        let (v, w) = match change {
            Change::Idle => {
                search.tabu.fill(0);
                stale += 1;
                continue;
            }
            Change::Move(v, _, _) => (v, 0),

            Change::Reverse(v, w) | Change::Exchange(v, w) => (v, w),
        };

        let exp = it + tenure / 2 + rng.gen_range(0..=tenure);
        search.tabu[v] = exp;
        search.tabu[w] = exp;
        stale += 1;
        if !g.apply(&d, change, &mut search.update, span + limit + 120) {
            continue;
        }
        span = g.span(&d);
        if span < rec || span == rec && g.total < best.total {
            if span < rec {
                stale = 0;
            }
            rec = span;
            best.clone_from(&g);
            if rec + 25 < saved {
                save(&g.solution(&d))?;
                saved = rec;
            }
        }
    }
    if rec < ceiling {
        save(&best.solution(&d))?;
    }
    Ok(())
}
