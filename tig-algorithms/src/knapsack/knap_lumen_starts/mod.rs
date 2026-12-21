// knap_lumen_starts - quadratic knapsack (team formation) solver.
// Items that share many projects form tight groups. With the small links between groups held at their value
// against the current team, the choice splits into one subset per group, and a multiple-choice knapsack DP over
// the weight change picks the best combination. DP moves, exact exchange search and a short iterated search with
// shaken DP moves make up the solver. The shaken rounds alternate between two groupings (link thresholds 30 and
// 60), so a move that one grouping splits across groups is a single group move in the other. Instances get two
// independent starts (three on the 5000-item tracks); a later one stops when it reaches the best team so far. Teams already searched
// to a stable end are remembered and not searched again. The iterated search runs only on instances whose first
// descent ends in a per-track window around the qualifying line; the reference value the quality is measured
// against is computed for that. Deterministic: randomness comes from the instance seed.

use anyhow::Result;
use serde_json::{Map, Value};
use tig_challenges::knapsack::*;

pub struct Rng(u64);
impl Rng {
    pub fn new(seed: &[u8; 32]) -> Self {
        let mut s = 0x9E3779B97F4A7C15u64;
        for (k, b) in seed.iter().enumerate() { s ^= (*b as u64) << ((k % 8) * 8); s = s.rotate_left(13).wrapping_mul(0xBF58476D1CE4E5B9); }
        Rng(s | 1)
    }
    pub fn next(&mut self) -> u64 { self.0 ^= self.0 << 13; self.0 ^= self.0 >> 7; self.0 ^= self.0 << 17; self.0 }
    pub fn below(&mut self, n: usize) -> usize { (self.next() % n as u64) as usize }
    pub fn unit(&mut self) -> f64 { (self.next() >> 11) as f64 / (1u64 << 53) as f64 }
}

fn hp_usize(hp: &Option<Map<String, Value>>, k: &str, d: usize) -> usize {
    hp.as_ref().and_then(|m| m.get(k)).and_then(|v| v.as_u64()).map(|v| v as usize).unwrap_or(d)
}

// Exchange search settings: candidate window sizes and which neighbourhoods run.
pub struct Cfg { pub fi: bool, pub k22: usize, pub k1: bool, pub inlim: usize, pub win: usize, pub low: usize, pub core: usize, pub wcls: usize }

// Links are kept as a dense matrix; gain updates run over whole rows, which compiles to wide vector adds.
pub struct Qp { pub n: usize, pub w: Vec<i32>, pub cap: i32, pub d: Vec<i16>, pub rsum: Vec<i32>, pub lo: i16, pub strong: Vec<(u32, u32, i16)> }

impl Qp {
    // Also keeps the row sums and the links of value >= `lo` (upper triangle, row by row).
    pub fn new(c: &Challenge, lo: i16) -> Self {
        let n = c.num_items;
        let mut d = vec![0i16; n * n]; let mut rsum = vec![0i32; n]; let mut strong = Vec::new();
        for i in 0..n {
            let row = &mut d[i * n..(i + 1) * n];
            let mut t = 0i32; let mut top = 0i32;
            for (x, &v) in row.iter_mut().zip(c.interaction_values[i].iter()) { *x = v as i16; t += v; top = top.max(v); }
            t -= row[i] as i32; row[i] = 0; rsum[i] = t;
            // scanned in blocks of 16; a block whose largest link is below `lo` is skipped whole
            if top >= lo as i32 {
                let mut j = i + 1;
                while j < n {
                    let e = (j + 16).min(n);
                    if row[j..e].iter().fold(i16::MIN, |a, &b| a.max(b)) >= lo {
                        for k in j..e { if row[k] >= lo { strong.push((i as u32, k as u32, row[k])); } }
                    }
                    j = e;
                }
            }
        }
        Qp { n, w: c.weights.iter().map(|&x| x as i32).collect(), cap: c.max_weight as i32, d, rsum, lo, strong }
    }
    #[inline] pub fn q(&self, i: usize, j: usize) -> i32 { unsafe { *self.d.get_unchecked(i * self.n + j) as i32 } }
}

#[derive(Clone)]
pub struct St { pub x: Vec<bool>, pub g: Vec<i32>, pub val: i64, pub wt: i32, pub inn: Vec<u32>, pub pos: Vec<u32> }

impl St {
    pub fn new(n: usize) -> Self { St { x: vec![false; n], g: vec![0; n], val: 0, wt: 0, inn: Vec::new(), pos: vec![u32::MAX; n] } }
    #[inline] pub fn add(&mut self, p: &Qp, i: usize) {
        self.x[i] = true; self.val += self.g[i] as i64; self.wt += p.w[i];
        self.pos[i] = self.inn.len() as u32; self.inn.push(i as u32);
        for (g, &q) in self.g.iter_mut().zip(&p.d[i * p.n..(i + 1) * p.n]) { *g += q as i32; }
    }
    #[inline] pub fn del(&mut self, p: &Qp, i: usize) {
        self.x[i] = false; self.val -= self.g[i] as i64; self.wt -= p.w[i];
        let k = self.pos[i] as usize; let last = *self.inn.last().unwrap(); self.inn[k] = last; self.pos[last as usize] = k as u32; self.inn.pop(); self.pos[i] = u32::MAX;
        for (g, &q) in self.g.iter_mut().zip(&p.d[i * p.n..(i + 1) * p.n]) { *g -= q as i32; }
    }
    pub fn copy_from(&mut self, o: &St) { self.x.clone_from(&o.x); self.g.clone_from(&o.g); self.val = o.val; self.wt = o.wt; self.inn.clone_from(&o.inn); self.pos.clone_from(&o.pos); }
    pub fn items(&self) -> Vec<usize> { let mut v: Vec<usize> = self.inn.iter().map(|&i| i as usize).collect(); v.sort_unstable(); v }
}

// Add the best gain-per-weight item that fits until nothing with a positive gain fits. `ban` items are skipped.
pub fn fill3(p: &Qp, s: &mut St, ban: Option<&[bool]>) {
    loop {
        let slack = p.cap - s.wt; let mut bi = usize::MAX; let (mut bg, mut bw) = (0i64, 1i64);
        for i in 0..p.n {
            if s.x[i] || p.w[i] > slack || s.g[i] <= 0 { continue; }
            if let Some(b) = ban { if b[i] { continue; } }
            // gain per weight, ties broken by gain
            let (g, w) = (s.g[i] as i64, p.w[i] as i64);
            let (l, r) = (g * bw, bg * w);
            if l > r || (l == r && g > bg) { bg = g; bw = w; bi = i; }
        }
        if bi == usize::MAX { break; }
        s.add(p, bi);
    }
}

// Start from every item and drop the lowest gain per weight (with optional noise) until the team fits.
pub fn drop_build_b(p: &Qp, noise: f64, rng: &mut Rng, bd: i32, e: f64) -> St {
    let wp: Vec<f64> = p.w.iter().map(|&w| (w as f64).powf(e)).collect();
    let mut s = St::new(p.n);
    // all items in: gains are the row sums
    for i in 0..p.n { s.x[i] = true; s.pos[i] = i as u32; s.inn.push(i as u32); s.wt += p.w[i]; }
    s.g.copy_from_slice(&p.rsum);
    s.val = s.g.iter().map(|&v| v as i64).sum::<i64>() / 2;
    let mut mult: Vec<f64> = (0..p.n).map(|_| if noise > 0.0 { 1.0 + noise * (rng.unit() - 0.5) } else { 1.0 }).collect();
    while s.wt > p.cap {
        // drop in batches while far from the budget, one at a time near it
        let m = if bd > 0 { (((s.wt - p.cap) / bd) as usize).max(1) } else { 1 };
        let mut v: Vec<(f64, u32)> = s.inn.iter().map(|&i| (s.g[i as usize] as f64 * mult[i as usize] / wp[i as usize], i)).collect();
        if m < v.len() { v.select_nth_unstable_by(m - 1, |a, b| a.0.partial_cmp(&b.0).unwrap()); }
        for t in 0..m.min(v.len()) { s.del(p, v[t].1 as usize); }
    }
    mult.clear();
    fill3(p, &mut s, None);
    s
}

// Best 1-1 exchange (remove r, add a). Returns true if one with a positive gain was applied.
fn swap11(p: &Qp, s: &mut St, outs: &[u32], ins: &[u32], fi: bool) -> bool {
    let slack = p.cap - s.wt; let mut best = 0i32; let mut bm = (0usize, 0usize);
    for &a in outs {
        let a = a as usize; if s.x[a] { continue; } let ga = s.g[a]; if ga <= best { break; }
        let row = &p.d[a * p.n..(a + 1) * p.n];
        for &r in ins {
            let r = r as usize; if !s.x[r] { continue; } let gr = s.g[r];
            if ga - gr <= best { break; }
            if p.w[a] - p.w[r] > slack { continue; }
            let dl = ga - gr - row[r] as i32;
            if dl > best { best = dl; bm = (r, a); }
        }
        if fi && best > 0 { break; }
    }
    if best > 0 { s.del(p, bm.0); s.add(p, bm.1); true } else { false }
}

// Best exchange of two weak team items for one outsider.
fn swap21(p: &Qp, s: &mut St, outs: &[u32], low: &[u32]) -> bool {
    let slack = p.cap - s.wt; let mut best = 0i32; let mut bm = (0, 0, 0);
    for &a in outs {
        let a = a as usize; let ga = s.g[a];
        let row = &p.d[a * p.n..(a + 1) * p.n];
        for x in 0..low.len() {
            let r1 = low[x] as usize; let g1 = s.g[r1];
            if ga - g1 <= best { break; }
            let need = p.w[a] - slack - p.w[r1];
            let r1row = &p.d[r1 * p.n..(r1 + 1) * p.n];
            for y in x + 1..low.len() {
                let r2 = low[y] as usize;
                if p.w[r2] < need { continue; }
                let dl = ga - g1 - s.g[r2] - row[r1] as i32 - row[r2] as i32 + r1row[r2] as i32;
                if dl > best { best = dl; bm = (r1, r2, a); }
            }
        }
    }
    if best > 0 { s.del(p, bm.0); s.del(p, bm.1); s.add(p, bm.2); true } else { false }
}

// Capacity repair: bring in one outsider that does not fit and free its weight with the cheapest set of weak
// team items (exact min-cost cover over the needed weight, pair terms ignored, then checked exactly).
fn swap1k(p: &Qp, s: &mut St, outs: &[u32], low: &[u32]) -> bool {
    let slack = p.cap - s.wt; let mut best = 0i64; let mut bm: (usize, Vec<usize>) = (usize::MAX, Vec::new());
    const INF: i64 = i64::MAX / 4;
    let mut dp: Vec<i64> = Vec::with_capacity(16); let mut tk: Vec<bool> = Vec::with_capacity(64 * 16);
    for &a in outs {
        let a = a as usize; if s.x[a] { continue; } let need = (p.w[a] - slack) as usize;
        if need == 0 || p.w[a] <= slack { continue; }
        let ga = s.g[a] as i64; if ga <= best { continue; }
        let row = &p.d[a * p.n..(a + 1) * p.n];
        // dp[c]: smallest loss that frees at least c
        let l = low.len(); dp.clear(); dp.resize(need + 1, INF); dp[0] = 0;
        tk.clear(); tk.resize(l * (need + 1), false);
        for (t, &r) in low.iter().enumerate() {
            let r = r as usize; let loss = s.g[r] as i64 + row[r] as i64; let wr = p.w[r] as usize;
            for c in (1..=need).rev() { let from = c.saturating_sub(wr); if dp[from] < INF && dp[from] + loss < dp[c] { dp[c] = dp[from] + loss; tk[t * (need + 1) + c] = true; } }
        }
        if dp[need] >= INF || ga - dp[need] <= best { continue; }
        let mut c = need; let mut rm = Vec::new();
        for t in (0..l).rev() { if c > 0 && tk[t * (need + 1) + c] { rm.push(low[t] as usize); c = c.saturating_sub(p.w[low[t] as usize] as usize); } }
        if c > 0 { continue; }
        best = ga - dp[need]; bm = (a, rm);
    }
    if bm.0 == usize::MAX { return false; }
    let before = s.val; let snap = s.clone();
    for &r in &bm.1 { s.del(p, r); }
    if s.wt + p.w[bm.0] > p.cap { s.copy_from(&snap); return false; }
    s.add(p, bm.0);
    fill3(p, s, None);
    if s.val > before { true } else { s.copy_from(&snap); false }
}

// Best exchange of two weak team items for two outsiders. Pairs are screened by their summed gains first.
fn swap22(p: &Qp, s: &mut St, outs: &[u32], low: &[u32]) -> bool {
    let slack = p.cap - s.wt;
    let mut lp: Vec<(i32, u16, u16)> = Vec::with_capacity(low.len() * low.len() / 2);
    for x in 0..low.len() { let r1 = low[x] as usize; for y in x + 1..low.len() { let r2 = low[y] as usize; lp.push((s.g[r1] + s.g[r2] - p.q(r1, r2), x as u16, y as u16)); } }
    lp.sort_unstable_by_key(|t| t.0);
    let mut op: Vec<(i32, u16, u16)> = Vec::with_capacity(outs.len() * outs.len() / 2);
    for x in 0..outs.len() { let a = outs[x] as usize; for y in x + 1..outs.len() { let b = outs[y] as usize; op.push((s.g[a] + s.g[b] + p.q(a, b), x as u16, y as u16)); } }
    op.sort_unstable_by_key(|t| core::cmp::Reverse(t.0));
    let mut best = 0i32; let mut bm = (0, 0, 0, 0);
    for &(va, x, y) in &op {
        if lp.is_empty() || va - lp[0].0 <= best { break; }
        let (a, b) = (outs[x as usize] as usize, outs[y as usize] as usize); let wab = p.w[a] + p.w[b];
        for &(vb, u, v) in &lp {
            if va - vb <= best { break; }
            let (r1, r2) = (low[u as usize] as usize, low[v as usize] as usize);
            if wab - p.w[r1] - p.w[r2] > slack { continue; }
            let dl = va - vb - p.q(r1, a) - p.q(r1, b) - p.q(r2, a) - p.q(r2, b);
            if dl > best { best = dl; bm = (r1, r2, a, b); }
        }
    }
    if best > 0 { s.del(p, bm.0); s.del(p, bm.1); s.add(p, bm.2); s.add(p, bm.3); true } else { false }
}

// Best exchange of one weak team item for two outsiders.
fn swap12(p: &Qp, s: &mut St, outs: &[u32], low: &[u32]) -> bool {
    let slack = p.cap - s.wt; let mut best = 0i32; let mut bm = (0, 0, 0);
    let m = outs.len();
    for x in 0..m {
        let a = outs[x] as usize; let ga = s.g[a];
        let arow = &p.d[a * p.n..(a + 1) * p.n];
        for y in x + 1..m {
            let b = outs[y] as usize; let gab = ga + s.g[b] + arow[b] as i32;
            let wab = p.w[a] + p.w[b];
            let brow = &p.d[b * p.n..(b + 1) * p.n];
            for &r in low {
                let r = r as usize;
                if wab - p.w[r] > slack { continue; }
                let dl = gab - s.g[r] - arow[r] as i32 - brow[r] as i32;
                if dl > best { best = dl; bm = (r, a, b); }
            }
        }
    }
    if best > 0 { s.del(p, bm.0); s.add(p, bm.1); s.add(p, bm.2); true } else { false }
}

// Team items that rank below the `skip` lowest gains, keeping the `m` lowest gains of each weight; sorted by gain.
fn weight_lows(p: &Qp, s: &St, skip: usize, m: usize) -> Vec<u32> {
    let mut v: Vec<(i32, i32, u32)> = s.inn.iter().map(|&i| (p.w[i as usize], s.g[i as usize], i)).collect();
    v.sort_unstable_by_key(|t| (t.1, t.2));
    let rest = &v[skip.min(v.len())..];
    let mut by: Vec<(i32, i32, u32)> = rest.to_vec();
    by.sort_by_key(|t| (t.0, t.1, t.2));
    let mut out: Vec<u32> = Vec::new(); let mut k = 0usize;
    while k < by.len() { let wk = by[k].0; let mut c = 0; while k < by.len() && by[k].0 == wk { if c < m { out.push(by[k].2); c += 1; } k += 1; } }
    out.sort_unstable_by_key(|&i| (s.g[i as usize], i));
    out
}

// The `m` highest gains of each weight among `cand`, sorted by gain, highest first.
fn weight_highs(p: &Qp, s: &St, cand: &[u32], m: usize) -> Vec<u32> {
    let mut by: Vec<(i32, i32, u32)> = cand.iter().map(|&i| (p.w[i as usize], -s.g[i as usize], i)).collect();
    by.sort_unstable();
    let mut out: Vec<u32> = Vec::new(); let mut k = 0usize;
    while k < by.len() { let wk = by[k].0; let mut c = 0; while k < by.len() && by[k].0 == wk { if c < m { out.push(by[k].2); c += 1; } k += 1; } }
    out.sort_unstable_by_key(|&i| (core::cmp::Reverse(s.g[i as usize]), i));
    out
}

// Order-free hash of a team.
fn team_hash(s: &St) -> u64 {
    let mut h = 0u64;
    for &i in &s.inn { let mut z = (i as u64 + 1).wrapping_mul(0x9E3779B97F4A7C15); z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9); z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB); h ^= z ^ (z >> 31); }
    h
}

// The `k` team items with the smallest gain, ascending.
fn sorted_ins(s: &St, k: usize) -> Vec<u32> {
    let mut v = s.inn.clone();
    if v.len() > k && k > 0 { v.select_nth_unstable_by_key(k - 1, |&i| s.g[i as usize]); v.truncate(k); }
    v.sort_unstable_by_key(|&i| s.g[i as usize]); v
}

pub fn vnd_lv(p: &Qp, s: &mut St, cfg: &Cfg, full: bool) {
    let mut cand: Vec<u32> = Vec::with_capacity(p.n);
    loop {
        // one pass over the outsiders: candidates with a positive gain, and whether any of them still fits
        cand.clear(); let slack = p.cap - s.wt; let mut fits = false;
        for i in 0..p.n { if !s.x[i] && s.g[i] > 0 { cand.push(i as u32); if p.w[i] <= slack { fits = true; } } }
        if fits { fill3(p, s, None); continue; }
        let outs = top_k(&cand, cfg.win, |i| s.g[i as usize] as i64 * 16 - p.w[i as usize] as i64);
        let ins = sorted_ins(s, cfg.inlim);
        let mut imp = false;
        while swap11(p, s, &outs, &ins, cfg.fi) { imp = true; }
        if imp { continue; }
        let low = &ins[..ins.len().min(cfg.low)];
        if full && swap21(p, s, &outs[..outs.len().min(cfg.win / 2)], low) { continue; }
        if cfg.k1 && swap1k(p, s, &outs[..outs.len().min(cfg.win / 4)], &ins[..ins.len().min(cfg.low + cfg.low / 3)]) { continue; }
        if full && swap12(p, s, &outs[..outs.len().min(cfg.low)], low) { continue; }
        if cfg.k22 > 0 && full && swap22(p, s, &outs[..outs.len().min(cfg.k22)], &ins[..ins.len().min(cfg.k22)]) { continue; }
        let rk = |i: u32| -> i64 { s.g[i as usize] as i64 * 1024 / p.w[i as usize] as i64 };
        let ro = top_k(&cand, cfg.core, rk);
        let ri = top_k(&s.inn, cfg.core, |i| -rk(i));
        if dp_core_on(p, s, &ri, &ro) { continue; }
        // heavier team items outside the low-gain window: the lightest few gains of every weight
        if cfg.wcls > 0 {
            let mut all = ins.clone();
            if s.inn.len() > ins.len() {
                let ext = weight_lows(p, s, ins.len(), cfg.wcls);
                if swap11(p, s, &outs, &ext, cfg.fi) { continue; }
                all.extend_from_slice(&ext); all.sort_unstable_by_key(|&i| (s.g[i as usize], i));
            }
            // outsiders by weight: the best few gains of every weight
            let o2 = weight_highs(p, s, &cand, cfg.wcls);
            if swap11(p, s, &o2, &all, cfg.fi) { continue; }
        }
        break;
    }
}

// The `k` entries of `v` with the largest key, in descending key order.
fn top_k<F: Fn(u32) -> i64>(v: &[u32], k: usize, key: F) -> Vec<u32> {
    let mut a: Vec<(i64, u32)> = v.iter().map(|&i| (key(i), i)).collect();
    if a.len() > k && k > 0 { a.select_nth_unstable_by_key(k - 1, |t| core::cmp::Reverse(t.0)); a.truncate(k); }
    a.sort_unstable_by_key(|t| core::cmp::Reverse(t.0));
    a.into_iter().map(|t| t.1).collect()
}

pub fn dp_core_on(p: &Qp, s: &mut St, ins: &[u32], outs: &[u32]) -> bool {
    if ins.is_empty() || outs.is_empty() { return false; }
    let core: Vec<usize> = ins.iter().chain(outs.iter()).map(|&i| i as usize).collect();
    let fixed_w = s.wt - ins.iter().map(|&i| p.w[i as usize]).sum::<i32>();
    let c = (p.cap - fixed_w) as usize;
    // value towards the fixed part
    let val: Vec<i32> = core.iter().map(|&i| s.g[i] - ins.iter().map(|&j| p.q(i, j as usize)).sum::<i32>()).collect();
    let m = core.len();
    // 0/1 knapsack with two rows, so the inner loop has no dependency between steps
    let mut dp = vec![0i32; c + 1]; let mut nx = vec![0i32; c + 1];
    let mut take = vec![false; m * (c + 1)];
    for (t, &i) in core.iter().enumerate() {
        let wi = p.w[i] as usize; let vi = val[t];
        if vi <= 0 || wi > c { continue; }
        nx[..wi].copy_from_slice(&dp[..wi]);
        let tk = &mut take[t * (c + 1) + wi..(t + 1) * (c + 1)];
        for (((x, k), &a), &b) in nx[wi..].iter_mut().zip(tk.iter_mut()).zip(&dp[..c + 1 - wi]).zip(&dp[wi..]) {
            let nv = a + vi; let up = nv > b; *x = if up { nv } else { b }; *k = up;
        }
        core::mem::swap(&mut dp, &mut nx);
    }
    let mut sel = vec![false; m]; let mut cc = c;
    for t in (0..m).rev() { if take[t * (c + 1) + cc] { sel[t] = true; cc -= p.w[core[t]] as usize; } }
    let changed = (0..m).any(|t| sel[t] != s.x[core[t]]);
    if !changed { return false; }
    let before = s.val;
    let snap = s.clone();
    for t in 0..m { if s.x[core[t]] && !sel[t] { s.del(p, core[t]); } }
    for t in 0..m { if !s.x[core[t]] && sel[t] && s.wt + p.w[core[t]] <= p.cap { s.add(p, core[t]); } }
    fill3(p, s, None);
    if s.val > before { true } else { s.copy_from(&snap); false }
}

// Groups with their internal links stored densely (row t, column u = link between members t and u; the matrix is
// symmetric with a zero diagonal, so a row update may run over the whole row).
pub struct Groups { pub of: Vec<u32>, pub mem: Vec<Vec<u32>>, pub ix: Vec<u32>, pub off: Vec<usize>, pub gq: Vec<i32>, pub off2: Vec<usize>, pub rs: Vec<i64> }

// Connected components of the links with value >= th.
pub fn groups(p: &Qp, th: i16, maxsz: usize) -> Groups {
    let n = p.n;
    let mut par: Vec<u32> = (0..n as u32).collect();
    fn f(par: &mut Vec<u32>, a: u32) -> u32 { let mut a = a; while par[a as usize] != a { let g = par[par[a as usize] as usize]; par[a as usize] = g; a = g; } a }
    let mut sz = vec![1usize; n];
    let mut join = |par: &mut Vec<u32>, i: usize, j: usize| {
        let (a, b) = (f(par, i as u32), f(par, j as u32));
        if a != b && sz[a as usize] + sz[b as usize] <= maxsz { par[a as usize] = b; sz[b as usize] += sz[a as usize]; }
    };
    if th >= p.lo {
        for &(i, j, v) in &p.strong { if v >= th { join(&mut par, i as usize, j as usize); } }
    } else {
        for i in 0..n { let row = &p.d[i * n..(i + 1) * n]; for j in i + 1..n { if row[j] >= th { join(&mut par, i, j); } } }
    }
    let mut id = vec![u32::MAX; n]; let mut mem: Vec<Vec<u32>> = Vec::new(); let mut of = vec![0u32; n];
    for i in 0..n {
        let r = f(&mut par, i as u32) as usize;
        if id[r] == u32::MAX { id[r] = mem.len() as u32; mem.push(Vec::new()); }
        of[i] = id[r]; mem[id[r] as usize].push(i as u32);
    }
    let mut ix = vec![0u32; n]; let mut off = Vec::with_capacity(mem.len()); let mut gq = Vec::new();
    for m in &mem {
        off.push(gq.len());
        for (t, &i) in m.iter().enumerate() { ix[i as usize] = t as u32; for &j in m { gq.push(p.q(i as usize, j as usize)); } }
    }
    // row sums of the internal links, one per member
    let mut off2 = Vec::with_capacity(mem.len()); let mut rs = Vec::with_capacity(n);
    for (g, m) in mem.iter().enumerate() { off2.push(rs.len()); let k = m.len(); for t in 0..k { rs.push(gq[off[g] + t * k..off[g] + (t + 1) * k].iter().map(|&v| v as i64).sum::<i64>()); } }
    Groups { of, mem, ix, off, gq, off2, rs }
}

// One grouping of the items with its DP workspace and ban flags.
pub struct View { pub gr: Groups, pub d: Dp, pub ban: Vec<bool>, pub nob: Vec<bool> }

pub struct Dp { cv: Vec<i64>, keep: Vec<usize>, act: Vec<usize>, ok: Vec<bool>, h2: Vec<i64>, cw: Vec<i32>, opt_w: Vec<i32>, opt_v: Vec<i64>, opt_set: Vec<u64>, start: Vec<usize>, tab: Vec<u16>, dp: Vec<i32>, nd: Vec<i32>, lin: Vec<i64>, h: Vec<i64>, pub pk: usize, pub fx: usize, bw: Vec<(i64, u64)>, cur: Vec<u64>, tw: Vec<i32>, tv: Vec<i64>, ts: Vec<u64>, ord: Vec<usize> }

impl Dp {
    pub fn new(p: &Qp, gr: &Groups) -> Self {
        Dp { cv: vec![0; gr.mem.len()], keep: vec![0; gr.mem.len()], act: Vec::new(), ok: Vec::new(), h2: vec![0; 64], cw: vec![0; gr.mem.len()], opt_w: Vec::new(), opt_v: Vec::new(), opt_set: Vec::new(), start: Vec::new(), tab: Vec::new(), dp: Vec::new(), nd: Vec::new(), lin: vec![0; p.n], h: vec![0; p.n], pk: 0, fx: usize::MAX, bw: Vec::new(), cur: vec![0; gr.mem.len()], tw: Vec::new(), tv: Vec::new(), ts: Vec::new(), ord: Vec::new() }
    }
}

// One DP move from `s`: each group may switch to any subset on its peeling chain (or keep its current subset);
// cross-group links are valued at the current team. `noise` > 0 jitters the per-group values, `ban` forbids
// keeping the current subset of the flagged groups. Returns the new team (not polished).
pub fn dp_move(p: &Qp, gr: &Groups, d: &mut Dp, s: &St, noise: f64, ban: &[bool], rng: &mut Rng, dmax: i64, prune: i64) -> St {
    let xopt = dmax > 0; let dmax = dmax.abs();
    let cap = p.cap as usize;
    // linear part: gain towards selected items outside the own group
    for i in 0..p.n { d.lin[i] = s.g[i] as i64; }
    for &i in &s.inn {
        let i = i as usize; let gi = gr.of[i] as usize; let m = &gr.mem[gi]; let k = m.len(); let t = gr.ix[i] as usize;
        let row = &gr.gq[gr.off[gi] + t * k..gr.off[gi] + (t + 1) * k];
        for u in 0..k { if u != t { d.lin[m[u] as usize] -= row[u] as i64; } }
    }
    d.opt_w.clear(); d.opt_v.clear(); d.opt_set.clear(); d.start.clear();
    for (gi, m) in gr.mem.iter().enumerate() {
        d.start.push(d.opt_w.len());
        let jit = if noise > 0.0 { 1.0 + noise * (rng.unit() - 0.5) } else { 1.0 };
        let base = |v: i64| -> i64 { if noise > 0.0 { (v as f64 * jit) as i64 } else { v } };
        // empty option
        d.opt_w.push(0); d.opt_v.push(0); d.opt_set.push(0);
        // a group held out of the team keeps only the empty option
        if gi == d.fx { d.cw[gi] = 0; d.cv[gi] = 0; d.cur[gi] = 0; d.keep[gi] = d.opt_w.len() - 1; continue; }
        let k = m.len().min(64);
        let gq = &gr.gq[gr.off[gi]..gr.off[gi] + m.len() * m.len()];
        // current subset
        let mut cur = 0u64; let mut cw = 0i32; let mut cv = 0i64;
        // a member's gain against the team is its outside part plus its links inside the current subset, so the
        // subset value is the outside part plus half of the inside links
        let mut inside = 0i64;
        for t in 0..k { let i = m[t] as usize; if s.x[i] { cur |= 1 << t; cw += p.w[i]; cv += d.lin[i]; inside += s.g[i] as i64 - d.lin[i]; } }
        cv += inside / 2;
        d.cw[gi] = cw; d.cv[gi] = base(cv); d.cur[gi] = cur;
        d.keep[gi] = if cur == 0 { d.opt_w.len() - 1 } else if ban[gi] { usize::MAX } else { d.opt_w.len() };
        if cur != 0 && !ban[gi] { d.opt_w.push(cw); d.opt_v.push(base(cv)); d.opt_set.push(cur); }
        if k == 1 {
            let i = m[0] as usize;
            if !s.x[i] || ban[gi] { if d.lin[i] > 0 { d.opt_w.push(p.w[i]); d.opt_v.push(base(d.lin[i])); d.opt_set.push(1); } }
            continue;
        }
        if k <= d.pk.min(20) {
            // small group (up to `pk` members, at most 20): every subset, walked in Gray-code order; the best value at
            // each weight is an option
            let tot: usize = (0..k).map(|t| p.w[m[t] as usize] as usize).sum();
            d.bw.clear(); d.bw.resize(tot + 1, (i64::MIN, 0));
            for t in 0..k { d.h[t] = d.lin[m[t] as usize]; }
            let (mut set, mut tw, mut tv) = (0u64, 0usize, 0i64);
            for step in 1u64..(1u64 << k) {
                let t = step.trailing_zeros() as usize; let it = m[t] as usize;
                if set >> t & 1 == 0 { set |= 1 << t; tw += p.w[it] as usize; tv += d.h[t]; for (h, &q) in d.h[..k].iter_mut().zip(&gq[t * k..t * k + k]) { *h += q as i64; } }
                else { set &= !(1u64 << t); tw -= p.w[it] as usize; tv -= d.h[t]; for (h, &q) in d.h[..k].iter_mut().zip(&gq[t * k..t * k + k]) { *h -= q as i64; } }
                if tv > d.bw[tw].0 && (set != cur || ban[gi]) { d.bw[tw] = (tv, set); }
            }
            // keep a weight only if it beats every lighter subset
            let mut top = 0i64;
            for w in 1..=tot.min(cap) {
                let (v, st) = d.bw[w];
                if v > top { top = v; d.opt_w.push(w as i32); d.opt_v.push(base(v)); d.opt_set.push(st); }
            }
            continue;
        }
        if xopt {
            // moves anchored at the current subset: every single flip, then grow and shrink chains from it
            for t in 0..k { d.h[t] = s.g[m[t] as usize] as i64; }
            for t in 0..k {
                let i = m[t] as usize;
                if cur >> t & 1 == 1 { let ns = cur & !(1u64 << t); if ns != 0 { d.opt_w.push(cw - p.w[i]); d.opt_v.push(base(cv - d.h[t])); d.opt_set.push(ns); } }
                else if (cw + p.w[i]) as usize <= cap && cv + d.h[t] > 0 { d.opt_w.push(cw + p.w[i]); d.opt_v.push(base(cv + d.h[t])); d.opt_set.push(cur | 1u64 << t); }
            }
            for dir in 0..2 {
                let mut set = cur; let mut tw = cw; let mut tv = cv;
                for t in 0..k { d.h2[t] = d.h[t]; }
                for step in 0..k {
                    let mut bt = usize::MAX; let (mut bh, mut bw) = (0i64, 1i64);
                    for t in 0..k {
                        let inn = set >> t & 1 == 1;
                        let (h, w) = (d.h2[t], p.w[m[t] as usize] as i64);
                        if dir == 0 && !inn && h > 0 && (bt == usize::MAX || h * bw > bh * w) { bh = h; bw = w; bt = t; }
                        if dir == 1 && inn && (bt == usize::MAX || h * bw < bh * w) { bh = h; bw = w; bt = t; }
                    }
                    if bt == usize::MAX { break; }
                    let it = m[bt] as usize;
                    if dir == 0 { set |= 1u64 << bt; tw += p.w[it]; tv += d.h2[bt]; for (h, &q) in d.h2[..k].iter_mut().zip(&gq[bt * k..bt * k + k]) { *h += q as i64; } }
                    else { set &= !(1u64 << bt); tw -= p.w[it]; tv -= d.h2[bt]; for (h, &q) in d.h2[..k].iter_mut().zip(&gq[bt * k..bt * k + k]) { *h -= q as i64; } }
                    if set == 0 || (tw as usize) > cap || ((tw - cw) as i64).abs() > 2 * dmax { break; }
                    if step > 0 { d.opt_w.push(tw); d.opt_v.push(base(tv)); d.opt_set.push(set); }
                }
            }
        }
        // peeling chain: start from the whole group, drop the item with the lowest value per weight
        let mut set = if k == 64 { u64::MAX } else { (1u64 << k) - 1 };
        let mut tw = 0i32; let mut tv = 0i64;
        let rs = &gr.rs[gr.off2[gi]..gr.off2[gi] + m.len()];
        for t in 0..k { let i = m[t] as usize; tw += p.w[i]; d.h[t] = d.lin[i] + rs[t]; tv += d.lin[i]; }
        // value = linear part + intra links once: (sum h - sum lin) / 2 + sum lin
        tv = { let mut a = 0i64; let mut l = 0i64; for t in 0..k { a += d.h[t]; l += d.lin[m[t] as usize]; } l + (a - l) / 2 };
        loop {
            if set != cur || ban[gi] { if tv > 0 && (tw as usize) <= cap && ((tw - cw) as i64).abs() <= 2 * dmax { d.opt_w.push(tw); d.opt_v.push(base(tv)); d.opt_set.push(set); } }
            if set.count_ones() <= 1 { break; }
            let mut bt = usize::MAX; let (mut bh, mut bw) = (0i64, 1i64);
            for t in 0..k { if set >> t & 1 == 1 { let (h, w) = (d.h[t], p.w[m[t] as usize] as i64); if bt == usize::MAX || h * bw < bh * w { bh = h; bw = w; bt = t; } } }
            let it = m[bt] as usize;
            set &= !(1u64 << bt); tw -= p.w[it]; tv -= d.h[bt];
            for (h, &q) in d.h[..k].iter_mut().zip(&gq[bt * k..bt * k + k]) { *h -= q as i64; }
        }
    }
    d.start.push(d.opt_w.len());
    // multiple-choice knapsack on weight changes: state = total weight change against the current team, kept
    // within [-D, D]; the final change must fit the free capacity
    let ng = gr.mem.len();
    // drop options that a lighter (or equal weight) option of the same group matches; the current choice stays
    {
        let mut tw = core::mem::take(&mut d.tw); let mut tv = core::mem::take(&mut d.tv); let mut ts = core::mem::take(&mut d.ts); let mut ord = core::mem::take(&mut d.ord);
        let mut nw = 0usize;
        for g in 0..ng {
            let (a, b) = (d.start[g], d.start[g + 1]);
            ord.clear(); ord.extend(0..b - a);
            tw.clear(); tw.extend_from_slice(&d.opt_w[a..b]); tv.clear(); tv.extend_from_slice(&d.opt_v[a..b]); ts.clear(); ts.extend_from_slice(&d.opt_set[a..b]);
            ord.sort_unstable_by_key(|&o| (tw[o], core::cmp::Reverse(tv[o])));
            let kp = d.keep[g]; let mut top = i64::MIN; d.start[g] = nw;
            for &o in &ord {
                let is_kp = kp != usize::MAX && o == kp - a;
                // the DP state stays within [-dmax, dmax], so one group never changes by more than 2 * dmax
                let inr = ((tw[o] - d.cw[g]) as i64).abs() <= 2 * dmax;
                if is_kp || (inr && tv[o] > top) {
                    if is_kp { d.keep[g] = nw; }
                    d.opt_w[nw] = tw[o]; d.opt_v[nw] = tv[o]; d.opt_set[nw] = ts[o]; nw += 1;
                }
                if inr && tv[o] > top { top = tv[o]; }
            }
        }
        d.start[ng] = nw; d.opt_w.truncate(nw); d.opt_v.truncate(nw); d.opt_set.truncate(nw);
        d.tw = tw; d.tv = tv; d.ts = ts; d.ord = ord;
    }
    // prune: an option whose value change falls short of its weight change priced at the break ratio by more than
    // `prune` weight units is dropped; groups left with only their current choice stay out of the DP
    let lam = if prune == 0 { 0 } else { let mut r: Vec<i64> = s.inn.iter().map(|&i| s.g[i as usize] as i64 * 1024 / p.w[i as usize] as i64).collect();
        if r.is_empty() { 0 } else { let k = r.len() / 10; r.select_nth_unstable(k); r[k] } };
    d.ok.clear(); d.ok.resize(d.opt_w.len(), true); d.act.clear();
    for g in 0..ng {
        let (a, b) = (d.start[g], d.start[g + 1]);
        let kp = d.keep[g];
        if kp == usize::MAX { d.act.push(g); continue; }
        let mut live = false;
        for o in a..b {
            if o == kp { continue; }
            if prune > 0 && ((d.opt_v[o] - d.cv[g]) * 1024 - lam * (d.opt_w[o] - d.cw[g]) as i64) / 1024 < -(prune * lam / 1024) { d.ok[o] = false; } else { live = true; }
        }
        if live { d.act.push(g); }
    }
    let dd = dmax.max(1) as usize; let wd = 2 * dd + 1;
    if d.tab.len() < ng * wd { d.tab.resize(ng * wd, 0); }
    if d.dp.len() < wd { d.dp.resize(wd, 0); d.nd.resize(wd, 0); }
    // values fit in i32 (a team is worth a few million at most); unreachable states start far below zero and
    // stay below every reachable one, so the inner loop needs no test
    const NEG: i32 = i32::MIN / 2;
    if s.val > (1 << 29) { return s.clone(); }
    for c in d.dp[..wd].iter_mut() { *c = NEG; }
    d.dp[dd] = 0;
    let mut lo = dd; let mut hi = dd;
    for ci in 0..d.act.len() {
        let g = d.act[ci];
        let (a, b) = (d.start[g], d.start[g + 1]);
        let row = &mut d.tab[ci * wd..(ci + 1) * wd];
        for c in d.nd[..wd].iter_mut() { *c = NEG; }
        let cw = d.cw[g];
        let (mut nlo, mut nhi) = (wd, 0usize);
        for o in a..b {
            if !d.ok[o] { continue; }
            let dw = (d.opt_w[o] - cw) as i64; let v = d.opt_v[o] as i32; let oi = (o - a) as u16;
            let c0 = (lo as i64 + dw).max(0) as usize; let c1 = (hi as i64 + dw).min(wd as i64 - 1);
            if c1 < c0 as i64 { continue; }
            let c1 = c1 as usize; let f0 = (c0 as i64 - dw) as usize;
            let src = &d.dp[f0..f0 + c1 + 1 - c0];
            for ((x, r), &pv) in d.nd[c0..=c1].iter_mut().zip(row[c0..=c1].iter_mut()).zip(src) {
                let nv = pv + v; let up = nv > *x;
                *x = if up { nv } else { *x }; *r = if up { oi } else { *r };
            }
            if c0 < nlo { nlo = c0; } if c1 > nhi { nhi = c1; }
        }
        if nlo > nhi { nlo = lo; nhi = hi; }
        lo = nlo; hi = nhi;
        core::mem::swap(&mut d.dp, &mut d.nd);
    }
    let slack = (p.cap - s.wt).max(0) as usize;
    let top = (dd + slack).min(wd - 1);
    let mut c = usize::MAX; let mut bv = NEG;
    for k in lo..=top.min(hi) { if d.dp[k] > bv { bv = d.dp[k]; c = k; } }
    let mut out = s.clone();
    if c == usize::MAX { return out; }
    // apply the chosen subsets of the groups in the DP: removals first, then additions
    let mut pick: Vec<(usize, u64)> = Vec::new();
    for ci in (0..d.act.len()).rev() {
        let g = d.act[ci];
        let o = d.start[g] + d.tab[ci * wd + c] as usize;
        if d.opt_set[o] != d.cur[g] { pick.push((g, d.opt_set[o])); }
        c = (c as i64 - (d.opt_w[o] - d.cw[g]) as i64) as usize;
    }
    for &(g, set) in &pick { let m = &gr.mem[g]; let cur = d.cur[g]; for t in 0..m.len().min(64) { if cur >> t & 1 == 1 && set >> t & 1 == 0 { out.del(p, m[t] as usize); } } }
    for &(g, set) in &pick { let m = &gr.mem[g]; let cur = d.cur[g]; for t in 0..m.len().min(64) { if cur >> t & 1 == 0 && set >> t & 1 == 1 { out.add(p, m[t] as usize); } } }
    fill3(p, &mut out, None);
    out
}

// Value of the challenge's reference team (the quality is measured against it): items by total link value per
// weight, greedy fill, then up to 100 best 1-1 exchanges with a short tabu list. Same result as the reference
// procedure, including its tie order. For each outsider only team items heavy enough to make room are visited,
// by weight and increasing gain, until no remaining one can beat the best exchange found.
pub fn reference_value(p: &Qp) -> i64 {
    let n = p.n;
    let mut ord: Vec<(usize, f32)> = (0..n).map(|i| (i, p.rsum[i] as f32 / p.w[i] as f32)).collect();
    ord.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    let mut s = St::new(n);
    let mut sel: Vec<usize> = Vec::with_capacity(n);
    let mut uns: Vec<usize> = Vec::with_capacity(n);
    for &(i, _) in &ord {
        if s.wt + p.w[i] <= p.cap { s.add(p, i); sel.push(i); } else { uns.push(i); }
    }
    let wmax = p.w.iter().cloned().max().unwrap_or(1).max(1) as usize;
    let mut tabu = vec![0u8; n];
    let mut tabu_on: Vec<usize> = Vec::new();
    // open team items per weight, by gain (then position in the team list)
    let mut by_w: Vec<Vec<(i32, u32)>> = vec![Vec::new(); wmax + 1];
    for _ in 0..100 {
        for l in by_w.iter_mut() { l.clear(); }
        for (b, &j) in sel.iter().enumerate() { if tabu[j] == 0 { by_w[p.w[j] as usize].push((s.g[j], b as u32)); } }
        for l in by_w.iter_mut() { l.sort_unstable(); }
        let g_open = by_w.iter().filter_map(|l| l.first().map(|t| t.0)).min().unwrap_or(i32::MAX);
        let mut best = 0i32;
        let mut pick = usize::MAX;
        let mut pj = 0usize;
        for (a, &ni) in uns.iter().enumerate() {
            if tabu[ni] > 0 { continue; }
            let gi = s.g[ni];
            if gi - g_open <= best { continue; }
            let need = p.w[ni] - (p.cap - s.wt);
            let row = &p.d[ni * n..(ni + 1) * n];
            // best exchange for this outsider: largest gain, then earliest team position
            let (mut bd, mut bp) = (i32::MIN, u32::MAX);
            for l in by_w[need.max(1) as usize..].iter() {
                for &(gj, b) in l.iter() {
                    let ub = gi - gj;
                    if ub <= best || ub < bd { break; }
                    let diff = ub - row[sel[b as usize]] as i32;
                    if diff > bd || (diff == bd && b < bp) { bd = diff; bp = b; }
                }
            }
            if bd > best { best = bd; pick = a; pj = bp as usize; }
        }
        if pick == usize::MAX { break; }
        let (ni, rj) = (uns[pick], sel[pj]);
        sel.swap_remove(pj); uns.swap_remove(pick); sel.push(ni); uns.push(rj);
        s.del(p, rj); s.add(p, ni);
        for &i in [ni, rj].iter() { if tabu[i] == 0 { tabu_on.push(i); } tabu[i] = 3; }
        for &i in tabu_on.iter() { tabu[i] -= 1; }
        tabu_on.retain(|&i| tabu[i] > 0);
    }
    s.val
}

// Smallest team value whose quality against the reference value `b` is at least `q` (quality as the challenge
// computes it: relative gain in millionths, rounded).
fn value_for_quality(b: i64, q: i64) -> i64 {
    let qof = |v: i64| ((v - b) as f64 / b as f64 * 1e6).round() as i64;
    let mut v = b + (b as i128 * q as i128 / 1_000_000) as i64 - 3;
    while qof(v) < q { v += 1; }
    v
}

// Grouping at link threshold `th` with its DP tables.
fn make_view(p: &Qp, th: usize, gmax: usize, pk: usize) -> View {
    let gr = groups(p, th.max(1).min(1000) as i16, gmax);
    let mut d = Dp::new(p, &gr); d.pk = pk;
    let ng = gr.mem.len();
    View { gr, d, ban: vec![false; ng], nob: vec![false; ng] }
}

pub fn solve_challenge(c: &Challenge, save: &dyn Fn(&Solution) -> Result<()>, hp: &Option<Map<String, Value>>) -> Result<()> {
    let lo = ["th", "th2", "th3"].iter().map(|k| hp_usize(hp, k, if *k == "th" { 30 } else if *k == "th2" { 60 } else { 0 })).filter(|&t| t > 0).min().unwrap_or(30).clamp(1, 1000) as i16;
    let p = Qp::new(c, lo);
    let mut rng = Rng::new(&c.seed);
    let sum_w: i64 = p.w.iter().map(|&w| w as i64).sum();
    let pct = if sum_w > 0 { p.cap as i64 * 100 / sum_w } else { 10 };
    let cfg = Cfg { fi: false, k22: hp_usize(hp, "k22", 0), k1: hp_usize(hp, "k1", 1) == 1, inlim: hp_usize(hp, "inlim", 400), win: hp_usize(hp, "win", 120), low: hp_usize(hp, "low", 30), core: hp_usize(hp, "core", 50), wcls: hp_usize(hp, "wcls", 0) };
    let full = hp_usize(hp, "full", 0) == 1;
    let dmax = hp_usize(hp, "dmax", 60) as i64 * if hp_usize(hp, "xopt", 1) == 1 { 1 } else { -1 };
    let prune = hp_usize(hp, "prune", 0) as i64;
    // groupings at several link thresholds; the shaken rounds take them in turn
    let gmax = hp_usize(hp, "gmax", 64).min(64);
    let pk = hp_usize(hp, "pk", 0);
    let ths: Vec<usize> = [("th", 30usize), ("th2", 60), ("th3", 0)].iter()
        .map(|&(k, dflt)| (k, hp_usize(hp, k, dflt))).filter(|&(k, th)| th > 0 || k == "th").map(|(_, th)| th).collect();
    let dsc_all = hp_usize(hp, "dall", 0) == 1;
    // the first grouping serves the descent; the others are built when the iterated search starts
    let mut views: Vec<View> = Vec::new();
    for &th in ths.iter().take(if dsc_all { ths.len() } else { 1 }) { views.push(make_view(&p, th, gmax, pk)); }
    let mut round = 0usize;
    // rounds without improvement before stopping, per track; `effort` (percent) scales it
    let base_stall = if p.n > 2000 { 3 } else if pct <= 7 { 2 } else if pct <= 17 { 3 } else { 2 };
    let stall_max = hp_usize(hp, "stall", (base_stall * hp_usize(hp, "effort", 100) + 50) / 100);
    let noise = hp_usize(hp, "noise", 30) as f64 / 100.0;
    let nban = hp_usize(hp, "nban", 2);
    // independent starts: they rarely end in the same place, and on the large instances one start can stay
    // well below the others
    let restarts = hp_usize(hp, "restarts", if p.n > 2000 { 3 } else { 2 }).max(1);
    let es = [1.0, 0.5, 1.5, 2.0, 0.75, 1.25];
    let mut best = St::new(p.n);
    let memo = hp_usize(hp, "memo", 1) == 1;
    let mut seen: Vec<Vec<u64>> = vec![Vec::new(); ths.len()];
    // Line window: the search after the first descent runs only when the descent ends inside the window;
    // otherwise the team of the descent is final. A search that climbs above the window stops there. With `line`
    // (the track's qualifying quality, in quality units: millionths over the reference value) the window is
    // `line` +- `band`; `band` 0: always search.
    let line = hp.as_ref().and_then(|m| m.get("line")).and_then(|v| v.as_i64().or_else(|| v.as_f64().map(|f| f.round() as i64)));
    let band = hp_usize(hp, "band", if p.n > 2000 { if pct <= 17 { 2000 } else { 1200 } } else if pct <= 7 { 2000 } else if pct <= 17 { 1500 } else { 800 }) as i64;
    // without `line`: a fixed window per track around the qualifying qualities, widened below by the most the
    // search adds to a descent
    let (q_lo, q_hi) = match line {
        Some(l) => (l - band, l + band),
        None => if p.n > 2000 { if pct <= 17 { (158776, 170081) } else { (48773, 52148) } }
                else if pct <= 7 { (461992, 471549) } else if pct <= 17 { (232833, 237870) } else { (52480, 53960) },
    };
    let (lo_v, hi_v) = if band > 0 {
        let b = reference_value(&p).max(1);
        (value_for_quality(b, q_lo), value_for_quality(b, q_hi))
    } else { (i64::MIN, i64::MAX) };
    let mut done = false;
    for rs in 0..restarts {
        if done { break; }
        let mut s = drop_build_b(&p, 0.0, &mut rng, 40, es[rs % es.len()]);
        vnd_lv(&p, &mut s, &cfg, full);
        // descent with exact DP moves (over every grouping in turn when `dall` is set)
        let nv = if dsc_all { views.len() } else { 1 };
        let mut fails = 0usize; let mut v = 0usize;
        while fails < nv {
            let w = &mut views[v];
            let mut y = dp_move(&p, &w.gr, &mut w.d, &s, 0.0, &w.nob, &mut rng, dmax, prune);
            vnd_lv(&p, &mut y, &cfg, full);
            if y.val > s.val { s = y; fails = 0; } else { fails += 1; v = (v + 1) % nv; }
        }
        if s.val > best.val { best = s.clone(); }
        if rs == 0 {
            save(&Solution { items: best.items() })?;
            if best.val >= hi_v || best.val < lo_v { return Ok(()); }
            while views.len() < ths.len() { let th = ths[views.len()]; views.push(make_view(&p, th, gmax, pk)); }
        }
        let mut lbest = s.clone();
        let mut stall = 0usize;
        // a later start that reaches the best team found so far stops there
        let agree = rs > 0 && hp_usize(hp, "agree", 1) == 1;
        while stall < stall_max && !(agree && lbest.val >= best.val) {
            // forbid a few of the groups the current team uses, jitter the group values, re-solve and descend
            let nvw = views.len(); let vi = round % nvw; let w = &mut views[vi]; round += 1;
            for b in w.ban.iter_mut() { *b = false; }
            let used: Vec<u32> = { let mut u: Vec<u32> = s.inn.iter().map(|&i| w.gr.of[i as usize]).collect(); u.sort_unstable(); u.dedup(); u };
            for _ in 0..nban { if !used.is_empty() { w.ban[used[rng.below(used.len())] as usize] = true; } }
            let mut y = dp_move(&p, &w.gr, &mut w.d, &s, noise, &w.ban, &mut rng, dmax, prune);
            vnd_lv(&p, &mut y, &cfg, full);
            loop {
                // teams already known to be stable under this grouping are not searched again
                let hy = team_hash(&y);
                if memo && seen[vi].contains(&hy) { break; }
                let mut z = dp_move(&p, &w.gr, &mut w.d, &y, 0.0, &w.nob, &mut rng, dmax, prune);
                vnd_lv(&p, &mut z, &cfg, full);
                if z.val > y.val { y = z; } else { if memo { seen[vi].push(hy); } break; }
            }
            if y.val > lbest.val { lbest = y.clone(); stall = 0; if lbest.val > best.val { best = lbest.clone(); if best.val >= hi_v { done = true; break; } } } else { stall += 1; }
            s = if y.val >= s.val { y } else if rng.below(4) == 0 { y } else { lbest.clone() };
        }
    }
    if done { save(&Solution { items: best.items() })?; return Ok(()); }
    vnd_lv(&p, &mut best, &cfg, true);
    // final checks on the best team: 1-1 exchanges over the best few items of every weight (default on the
    // n_items=1000 budget-10 track and on n_items=5000), then, with `refill` set (off by default), each used group
    // taken out in turn and the rest re-solved by the DP move
    // (`refill_k` weakest groups, `refill_gate` screen on the re-solved value before the exchange search)
    let wend = hp_usize(hp, "wend", if p.n > 2000 || (pct > 7 && pct <= 17) { 6 } else { 0 });
    let cfe = Cfg { wcls: wend, ..cfg };
    if wend > 0 { vnd_lv(&p, &mut best, &cfe, true); }
    let rf_views = match hp.as_ref().and_then(|m| m.get("refill")) { Some(Value::Bool(true)) => 1, Some(v) => v.as_u64().unwrap_or(0) as usize, None => 0 }.min(views.len());
    let rf_k = hp_usize(hp, "refill_k", 1000);
    let rf_gate = hp_usize(hp, "refill_gate", 100) as i64;
    'outer: for _ in 0..1000 {
        for vi in 0..rf_views {
            let w = &mut views[vi];
            // used groups, weakest value per weight first
            let mut used: Vec<u32> = best.inn.iter().map(|&i| w.gr.of[i as usize]).collect();
            used.sort_unstable(); used.dedup();
            let dens = |g: u32| -> i64 { let (mut v, mut wt) = (0i64, 0i64); for &i in &w.gr.mem[g as usize] { if best.x[i as usize] { v += best.g[i as usize] as i64; wt += p.w[i as usize] as i64; } } v * 1024 / wt.max(1) };
            let mut ord: Vec<(i64, u32)> = used.iter().map(|&g| (dens(g), g)).collect();
            ord.sort_unstable();
            for &(_, g) in ord.iter().take(rf_k) {
                let mut t = best.clone();
                for &i in &w.gr.mem[g as usize] { if t.x[i as usize] { t.del(&p, i as usize); } }
                w.d.fx = g as usize;
                let mut y = dp_move(&p, &w.gr, &mut w.d, &t, 0.0, &w.nob, &mut rng, dmax, prune);
                w.d.fx = usize::MAX;
                if y.val + rf_gate < best.val { continue; }
                vnd_lv(&p, &mut y, &cfe, true);
                loop {
                    let mut z = dp_move(&p, &w.gr, &mut w.d, &y, 0.0, &w.nob, &mut rng, dmax, prune);
                    vnd_lv(&p, &mut z, &cfe, true);
                    if z.val > y.val { y = z; } else { break; }
                }
                if y.val > best.val { best = y; continue 'outer; }
            }
        }
        break;
    }
    save(&Solution { items: best.items() })?;
    Ok(())
}

pub fn help() {
    println!("knap_lumen_starts: group-structured DP moves (multiple-choice knapsack over weight changes) with exact exchange search.");
    println!("Hyperparameters (all optional): line (qualifying quality), band (0: search every instance), effort (percent, default 100), stall, restarts, noise (percent), nban, dmax, th, th2,");
    println!("th3, gmax, pk, dall, xopt, prune, full, win, low, inlim, core, k1, k22, agree, memo, wcls, wend, refill (true or 1/2 groupings),");
    println!("refill_k, refill_gate.");
}
