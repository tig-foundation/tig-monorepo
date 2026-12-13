// Split a nonnegative pair between its endpoints to obtain a linear upper
// plane. Loads are in 1/32 profit units. Item weights are in 1..=10.
use super::Challenge;
pub(super) const SCALE: i32 = 32;
const FACTOR: [i64; 11] = [0, 2520, 1260, 840, 630, 504, 420, 360, 315, 280, 252];
const RECIP: [[u32; 11]; 11] = {
    let mut t = [[0; 11]; 11];
    let mut i = 1;
    while i <= 10 {
        let mut j = 1;
        while j <= 10 {
            t[i][j] = ((1i64 << 32) / (FACTOR[i] + FACTOR[j]) + 1) as u32;
            j += 1;
        }
        i += 1;
    }
    t
};
#[derive(Clone, Copy)]
pub(super) struct Edge {
    pub i: u16,
    pub j: u16,
    pub value: u16,
    pub left: u16,
    pub(super) a: u16,
    pub(super) b: u16,
    pub(super) recip: u32,
}
impl Edge {
    #[inline]
    pub fn new(w: &[u32], i: usize, j: usize, q: i32) -> Self {
        let (u, v) = (w[i] as usize, w[j] as usize);
        Self {
            i: i as u16,
            j: j as u16,
            value: (q * SCALE) as u16,
            left: (q * (SCALE / 2)) as u16,
            a: FACTOR[u] as u16,
            b: FACTOR[v] as u16,
            recip: RECIP[u][v],
        }
    }

    #[inline(always)]
    fn step(&mut self, z: &mut [i64]) {
        let i = self.i as usize;
        let j = self.j as usize;
        let (u, v) = (z[i], z[j]);
        // d/k = (g_j*w_i - g_i*w_j)/(w_i+w_j). For an unclipped
        // transfer |d| <= 32000*5040. The strict reciprocal error is
        // then <= 0.03756, below the smallest fractional step 1/20.
        // A negative exact multiple rounds one too low before correction.
        let d = v - u;
        let t = ((d * self.recip as i64) >> 32) + ((d as u64) >> 63) as i64;
        let l = self.left as i64;
        let x = (t + l).clamp(0, self.value as i64);
        self.left = x as u16;
        let t = x - l;
        z[i] = u + t * self.a as i64;
        z[j] = v - t * self.b as i64;
    }
}
pub(super) struct Plane {
    pub g: Vec<i32>,
    pub edges: Vec<Edge>,
}
impl Plane {
    pub fn new(ch: &Challenge) -> Self {
        let n = ch.num_items;
        let mut edges = Vec::with_capacity(n * n / 16);
        let mut g: Vec<_> = ch.values.iter().map(|&x| x as i32 * SCALE).collect();
        for i in 0..n {
            let mut load = g[i];
            for (j, &q) in ch.interaction_values[i].iter().enumerate().skip(i + 1) {
                if q > 0 {
                    let x = q * (SCALE / 2);
                    load += x;
                    g[j] += x;
                    edges.push(Edge::new(&ch.weights, i, j, q));
                }
            }
            g[i] = load;
        }
        Self { g, edges }
    }

    pub fn balance_many(&mut self, w: &[u32], count: usize) {
        if self.edges.is_empty() {
            return;
        }
        let mut z: Vec<_> = self
            .g
            .iter()
            .zip(w)
            .map(|(&g, &v)| g as i64 * FACTOR[v as usize])
            .collect();
        // z is in [0,4999*32000*2520]. Even the loose product bound
        // max(z)*(1+2^32/504) is below 3.44e18.
        for _ in 0..count {
            for e in &mut self.edges {
                e.step(&mut z)
            }
        }
        for ((g, x), &v) in self.g.iter_mut().zip(z).zip(w) {
            // x*v = 8*315*g. Invert the odd factor modulo 2^32.
            *g = (((x * v as i64) >> 3) as u32).wrapping_mul(4_076_810_227) as i32;
        }
    }

    // Greatest integer price at which the items at or above that
    // density exceed capacity. This is floor(first excluded density).
    pub fn price_at(&self, w: &[u32], cap: u32) -> i32 {
        let max = self.g.iter().copied().max().unwrap_or(0) as u32;
        let mut bit = max.next_power_of_two();
        let mut price = 0u32;
        while bit != 0 {
            let p = price + bit;
            if p <= max {
                let demand: u32 = self
                    .g
                    .iter()
                    .zip(w)
                    .map(|(&x, &v)| if x as u32 >= p * v { v } else { 0 })
                    .sum();
                if demand > cap {
                    price = p;
                }
            }
            bit >>= 1;
        }
        price as i32
    }
    pub fn bound(&self, w: &[u32], cap: u32) -> (i32, i64) {
        let p = self.price_at(w, cap);
        let pos = self
            .g
            .iter()
            .zip(w)
            .map(|(&g, &v)| (g - p * v as i32).max(0) as i64)
            .sum::<i64>();
        (p, p as i64 * cap as i64 + pos)
    }

    pub fn density_key(&self, w: &[u32], i: usize) -> i64 {
        ((-(self.g[i] as i64) * FACTOR[w[i] as usize]) << 13) | i as i64
    }
}

// Packed lexicographic keys have unique low bits. Partition only the
// requested prefix; cap skewed partitions with a deterministic sort.
pub(super) fn smallest(mut a: &mut [i64], mut k: usize) {
    let mut attempts = 20;
    while k != 0 && k < a.len() {
        if a.len() <= 32 || attempts == 0 {
            a.sort_unstable();
            return;
        }
        attempts -= 1;
        let (x, y, z) = (a[0], a[a.len() >> 1], a[a.len() - 1]);
        let pivot = x.max(y.min(z)).min(y.max(z));
        let (mut l, mut h) = (0, a.len());
        loop {
            while a[l] < pivot {
                l += 1;
            }
            while a[h - 1] > pivot {
                h -= 1;
            }
            if l + 1 >= h {
                break;
            }
            a.swap(l, h - 1);
            l += 1;
            h -= 1;
        }
        if k <= l {
            a = &mut a[..l];
        } else if k >= h {
            a = &mut a[h..];
            k -= h;
        } else {
            return;
        }
    }
}
pub(super) fn key(x: i32, i: usize) -> i64 {
    ((x as i64) << 13) | i as i64
}
pub(super) fn id(x: i64) -> usize {
    x as usize & 8191
}

// All scores contain a 13-bit item id. Sort contiguous integer keys
// once, without recomputing a density or loss inside a comparison.
pub(super) fn ranked(items: Vec<usize>, score: impl Fn(usize) -> i64) -> Vec<usize> {
    let mut a: Vec<_> = items.into_iter().map(score).collect();
    a.sort_unstable();
    a.into_iter().map(id).collect()
}
