// Meridian v2: multi-track combinatorial disjunctive-graph scheduler for TIG c007.
// Copyright: 2026 Daniil Demin
use anyhow::Result;
use serde_json::{Map, Value};
use tig_challenges::job_scheduling::{Challenge, Solution};

mod construct;
mod fjsp;
mod flow;
mod graph;
mod jssp;
mod sbp;

use graph::Graph;

pub fn help() {
    println!("Meridian v2 job scheduling solver. Pass {{}} for default parameters across all five c007 tracks.");
}

extern "C" {
    static __fuel_remaining: u64;
}

const FUEL_RESERVE: u64 = 400_000_000;

#[inline(always)]
pub(crate) fn fuel_left() -> u64 {
    unsafe { core::ptr::read_volatile(core::ptr::addr_of!(__fuel_remaining)) }
}

#[inline(always)]
pub(crate) fn low_fuel() -> bool {
    fuel_left() < FUEL_RESERVE
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum TrackKind {
    FlowShop,
    JobShop,
    HybridFlowShop,
    FjspMedium,
    FjspHigh,
}

#[derive(Clone, Copy)]
pub(crate) struct Random(pub u64);

impl Random {
    #[inline(always)]
    pub fn from_seed(seed: &[u8; 32]) -> Self {
        let mut s = 0x9E37_79B9_7F4A_7C15u64;
        for chunk in seed.chunks_exact(8) {
            let w = u64::from_le_bytes([
                chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
            ]);
            s = s.rotate_left(13) ^ w;
        }
        Self(s | 1)
    }

    #[inline(always)]
    pub fn next(&mut self) -> u32 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        (x.wrapping_mul(2685821657736338717) >> 32) as u32
    }

    #[inline(always)]
    pub fn pick(&mut self, n: usize) -> usize {
        ((self.next() as u64 * n as u64) >> 32) as usize
    }

    #[inline(always)]
    pub fn pick_u32(&mut self, n: u32) -> u32 {
        ((self.next() as u64 * n as u64) >> 32) as u32
    }
}

#[derive(Default)]
pub(crate) struct Op {
    pub j: u32,
    pub k: u32,
    pub job: u16,
    pub dur: Vec<u32>,
    pub alt: Vec<(usize, u32)>,
    pub min: u32,
    pub work: f64,
    pub head: u32,
    pub tail: u32,
}

pub(crate) struct Data {
    pub ops: Vec<Op>,
    pub starts: Vec<usize>,
    pub ends: Vec<usize>,
    pub m: usize,
    pub n_jobs: usize,
    pub n_ops: usize,
    pub max_dur: u32,
    pub flex: bool,
    pub high: bool,
    pub kind: TrackKind,
    pub price: Vec<f64>,
    pub static_load: Vec<f64>,
    pub avg_static_load: f64,
    pub scarcity: Vec<f64>,
    pub avg_scarcity: f64,
    pub avg_op_min: f64,
    pub avg_flex: f64,
    pub bottleneck_m: usize,
    pub bound: u32,
    pub dur_by_mach: Vec<Vec<u32>>,
}

impl Data {
    pub fn jobs(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        self.starts.iter().copied().zip(self.ends.iter().copied())
    }

    pub fn new(c: &Challenge) -> Result<Self> {
        if c.num_jobs == 0 || c.num_machines == 0 {
            return Err(anyhow::anyhow!("empty challenge dimensions"));
        }
        let m = c.num_machines;
        let mut ops = vec![Op::default()];
        let mut starts = Vec::with_capacity(c.num_jobs);
        let mut ends = Vec::with_capacity(c.num_jobs);
        let mut choices = 0usize;
        let mut bound = 0u32;
        let mut max_dur = 0u32;
        let mut sum_min = 0u64;

        let mut job_id = 0usize;
        for (route, &count) in c
            .product_processing_times
            .iter()
            .zip(c.jobs_per_product.iter())
        {
            if route.is_empty() {
                return Err(anyhow::anyhow!("empty product route"));
            }
            for _ in 0..count {
                let first = ops.len();
                let mut head = 0u32;
                for map in route.iter() {
                    if map.is_empty() {
                        return Err(anyhow::anyhow!("operation has no eligible machines"));
                    }
                    let mut dur = vec![0u32; m];
                    let mut sum_d = 0u32;
                    let mut min_d = u32::MAX;
                    let mut cnt_d = 0usize;
                    for (&machine, &p) in map {
                        if machine >= m || p == 0 {
                            return Err(anyhow::anyhow!("invalid machine id or zero duration"));
                        }
                        dur[machine] = p;
                        sum_d += p;
                        if p < min_d {
                            min_d = p;
                        }
                        if p > max_dur {
                            max_dur = p;
                        }
                        cnt_d += 1;
                    }
                    let alt: Vec<(usize, u32)> = dur
                        .iter()
                        .enumerate()
                        .filter_map(|(mi, &p)| if p != 0 { Some((mi, p)) } else { None })
                        .collect();
                    let work = 0.7 * (sum_d as f64 / cnt_d as f64) + 0.3 * (min_d as f64);
                    choices += alt.len();
                    sum_min += min_d as u64;
                    let v = ops.len();
                    ops.push(Op {
                        j: if v == first { 0 } else { (v - 1) as u32 },
                        k: (v + 1) as u32,
                        job: job_id as u16,
                        dur,
                        alt,
                        min: min_d,
                        work,
                        head,
                        tail: 0,
                    });
                    head += min_d;
                }
                if head > bound {
                    bound = head;
                }
                for x in &mut ops[first..] {
                    x.tail = head - x.head - x.min;
                }
                if let Some(last) = ops.last_mut() {
                    last.k = 0;
                }
                starts.push(first);
                ends.push(ops.len() - 1);
                job_id += 1;
            }
        }
        if job_id != c.num_jobs {
            return Err(anyhow::anyhow!("job expansion mismatch"));
        }

        let n_ops = ops.len() - 1;
        let common = starts.iter().zip(ends.iter()).all(|(&a, &b)| {
            b - a == ends[0] - starts[0]
                && (0..=b - a).all(|i| {
                    ops[a + i]
                        .alt
                        .iter()
                        .map(|x| x.0)
                        .eq(ops[1 + i].alt.iter().map(|x| x.0))
                })
        });
        let flex = choices > n_ops;
        let high = choices > 6 * n_ops;
        let kind = match (flex, common, high) {
            (false, true, _) => TrackKind::FlowShop,
            (false, false, _) => TrackKind::JobShop,
            (true, true, _) => TrackKind::HybridFlowShop,
            (true, false, true) => TrackKind::FjspHigh,
            (true, false, false) => TrackKind::FjspMedium,
        };

        let mut static_load = vec![0.0f64; m];
        let mut scarcity = vec![0.0f64; m];
        let mut dur_by_mach = vec![vec![0u32; n_ops + 1]; m];
        for (v, op) in ops.iter().enumerate().skip(1) {
            let inv_f = 1.0 / (op.alt.len() as f64);
            let share = op.min as f64 * inv_f;
            for &(mi, p) in &op.alt {
                static_load[mi] += share;
                scarcity[mi] += inv_f;
                dur_by_mach[mi][v] = p;
            }
        }
        let avg_static_load = (static_load.iter().sum::<f64>() / (m as f64)).max(1.0);
        let avg_scarcity = (scarcity.iter().sum::<f64>() / (m as f64)).max(1e-6);
        let avg_op_min = (sum_min as f64 / (n_ops.max(1) as f64)).max(1.0);
        let avg_flex = (choices as f64 / (n_ops.max(1) as f64)).max(1.0);
        let mut bottleneck_m = 0usize;
        for mi in 1..m {
            if static_load[mi] > static_load[bottleneck_m] {
                bottleneck_m = mi;
            }
        }

        let mut data = Self {
            ops,
            starts,
            ends,
            m,
            n_jobs: job_id,
            n_ops,
            max_dur,
            flex,
            high,
            kind,
            price: vec![1.0; m],
            static_load,
            avg_static_load,
            scarcity,
            avg_scarcity,
            avg_op_min,
            avg_flex,
            bottleneck_m,
            bound,
            dur_by_mach,
        };
        data.compute_bounds_and_prices();
        Ok(data)
    }

    fn compute_bounds_and_prices(&mut self) {
        // Exact single-machine Jackson lower bound for forced (flex == 1) operations.
        let mut forced = vec![Vec::new(); self.m];
        for op in self.ops.iter().skip(1) {
            if op.alt.len() == 1 {
                forced[op.alt[0].0].push((op.head, op.min, op.tail));
            }
        }
        for list in &mut forced {
            if list.is_empty() {
                continue;
            }
            list.sort_unstable();
            for &(_, _, q) in list.iter() {
                let mut work = 0u32;
                for &(r, p, t) in list.iter().rev() {
                    if t >= q {
                        work += p;
                        let val = r + work + q;
                        if val > self.bound {
                            self.bound = val;
                        }
                    }
                }
            }
        }
        if !self.flex {
            return;
        }
        // Lagrangian relaxation of machine capacities for lower bound + routing dual prices.
        let mut w = self.price.clone();
        let mut load = vec![0.0f64; self.m];
        let mut best = 0.0f64;
        for t in 0..200 {
            load.fill(0.0);
            for op in self.ops.iter().skip(1) {
                let mut best_val = f64::INFINITY;
                let mut best_m = 0usize;
                let mut best_p = 0u32;
                for &(mi, p) in &op.alt {
                    let x = w[mi] * (p as f64);
                    if x < best_val {
                        best_val = x;
                        best_m = mi;
                        best_p = p;
                    }
                }
                load[best_m] += best_p as f64;
            }
            let w_sum: f64 = w.iter().sum();
            let value = w
                .iter()
                .zip(load.iter())
                .map(|(&a, &b)| a * b)
                .sum::<f64>()
                / w_sum;
            if value > best {
                best = value;
                self.price.copy_from_slice(&w);
                let lb = (value - 1e-6).ceil() as u32;
                if lb > self.bound {
                    self.bound = lb;
                }
            }
            let step = (if self.high { 0.14 } else { 0.65 }) / (1.0 + 0.06 * (t as f64));
            let inv_val = 1.0 / value.max(1e-9);
            for mi in 0..self.m {
                w[mi] = (w[mi] + step * (load[mi] * inv_val - 1.0)).max(0.002);
            }
            let scale = (self.m as f64) / w.iter().sum::<f64>();
            for x in &mut w {
                *x *= scale;
            }
        }
        // Also identify heaviest priced bottleneck machine.
        let mut bm = 0usize;
        for mi in 1..self.m {
            if self.price[mi] > self.price[bm] {
                bm = mi;
            }
        }
        self.bottleneck_m = bm;
    }
}

pub(crate) struct Best<'a> {
    pub mk: u32,
    pub work: u64,
    pub published: u32,
    pub g: Option<Graph>,
    save: &'a dyn Fn(&Solution) -> Result<()>,
}

impl<'a> Best<'a> {
    pub fn new(save: &'a dyn Fn(&Solution) -> Result<()>) -> Self {
        Self {
            mk: u32::MAX,
            work: u64::MAX,
            published: u32::MAX,
            g: None,
            save,
        }
    }

    pub fn flush(&mut self, data: &Data) -> Result<()> {
        if self.mk < self.published {
            if let Some(ref g) = self.g {
                (self.save)(&g.solution(data))?;
                self.published = self.mk;
            }
        }
        Ok(())
    }

    pub fn offer(&mut self, data: &Data, g: &Graph) -> Result<bool> {
        let mk = g.mk;
        let w = g.total_work;
        if mk < self.mk || (mk == self.mk && w < self.work) {
            let improved_mk = mk < self.mk;
            self.mk = mk;
            self.work = w;
            self.g = Some(g.clone());
            // Flush checkpoint on >= ~0.5% makespan gain.
            if self.published != u32::MAX && self.published.saturating_sub(mk) >= 1 + (mk >> 8) {
                self.flush(data)?;
            }
            return Ok(improved_mk);
        }
        Ok(false)
    }
}

pub fn solve_challenge(
    c: &Challenge,
    save: &dyn Fn(&Solution) -> Result<()>,
    hp: &Option<Map<String, Value>>,
) -> Result<()> {
    let variant = hp
        .as_ref()
        .and_then(|m| m.get("variant"))
        .and_then(Value::as_u64)
        .unwrap_or(0);

    let data = Data::new(c)?;
    let mut rng = Random::from_seed(&c.seed);
    let mut best = Best::new(save);

    // Phase 0: Immediate scoreable floor (effort-0 dispatch rules) so even an early
    // fuel interrupt always leaves a verified, cutoff-passing schedule saved.
    construct::floor(&data, c.seed, &mut best)?;
    best.flush(&data)?;

    if best.mk <= data.bound || low_fuel() {
        return Ok(());
    }

    match data.kind {
        TrackKind::FlowShop => {
            flow::solve(&data, &mut best, &mut rng, variant)?;
        }
        TrackKind::JobShop => {
            jssp::solve(&data, &mut best, &mut rng, variant)?;
        }
        TrackKind::HybridFlowShop => {
            fjsp::solve_hfs(&data, &mut best, &mut rng, variant)?;
        }
        TrackKind::FjspMedium => {
            fjsp::solve_medium(&data, &mut best, &mut rng, variant)?;
        }
        TrackKind::FjspHigh => {
            fjsp::solve_high(&data, &mut best, &mut rng, variant)?;
        }
    }

    best.flush(&data)
}
