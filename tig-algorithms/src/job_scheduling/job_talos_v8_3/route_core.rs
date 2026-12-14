// Derived from testing, krakatoa_talos (C007 a067).
#![allow(dead_code)]
mod types {
pub const INF: u32 = u32::MAX / 4;
pub const NONE_USIZE: usize = usize::MAX;

#[derive(Clone)]
pub struct OpInfo {
    pub machines: Vec<(usize, u32)>,
    pub min_pt: u32,
    pub avg_pt: f64,
    pub flex: usize,
    pub bn_avg: f64,
}

#[derive(Clone, Copy, Default)]
pub struct OpRoute {
    pub best_m: u16,
    pub best_w: u8,
    pub second_m: u16,
    pub second_w: u8,
}

pub type RoutePrefLite = Vec<Vec<OpRoute>>;

#[derive(Clone)]
pub struct Pre {
    pub job_products: Vec<usize>,
    pub job_ops_len: Vec<usize>,
    pub product_ops: Vec<Vec<OpInfo>>,
    pub product_suf_min: Vec<Vec<u32>>,
    pub product_suf_avg: Vec<Vec<f64>>,
    pub product_suf_bn: Vec<Vec<f64>>,
    pub product_next_min: Vec<Vec<u32>>,
    pub product_next_flex_inv: Vec<Vec<f64>>,
    pub machine_load0: Vec<f64>,
    pub machine_scarcity: Vec<f64>,
    pub machine_weight: Vec<f64>,
    pub machine_best_pop: Vec<f64>,
    pub avg_machine_load: f64,
    pub avg_machine_scarcity: f64,
    pub avg_op_min: f64,
    pub horizon: f64,
    pub time_scale: f64,
    pub max_ops: usize,
    pub max_job_avg_work: f64,
    pub max_job_bn: f64,
    pub flex_avg: f64,
    pub flex_factor: f64,
    pub hi_flex: bool,
    pub high_flex: f64,
    pub flow_like: f64,
    pub flow_w: f64,
    pub job_flow_pref: Vec<f64>,
    pub jobshopness: f64,
    pub bn_focus: f64,
    pub load_cv: f64,
    pub slack_base: f64,
    pub total_ops: usize,
    pub chaotic_like: bool,
    pub flow_route: Option<Vec<usize>>,
    pub flow_pt_by_job: Option<Vec<Vec<u32>>>,
    pub strict_route: Option<Vec<usize>>,
    // An aspiration threshold can end a search. It is never a feasibility bound.
    pub stop_at: u64,
    pub fixed_bound: Option<u64>,
}

#[derive(Clone, Copy)]
pub struct Cand {
    pub job: usize,
    pub machine: usize,
    pub pt: u32,
    pub score: f64,
}

#[derive(Clone, Copy)]
pub struct RawCand {
    pub job: usize,
    pub machine: usize,
    pub pt: u32,
    pub base_score: f64,
    pub rigidity: f64,
    pub reg_n: f64,
}

#[derive(Clone, Copy)]
pub enum GreedyRule {
    MostWork,
    MostOps,
    LeastFlex,
    ShortestProc,
    LongestProc,
}

#[derive(Clone)]
pub struct DisjSchedule {
    pub n: usize,
    pub num_jobs: usize,
    pub num_machines: usize,
    pub job_offsets: Vec<usize>,
    pub job_succ: Vec<usize>,
    pub indeg_job: Vec<u16>,
    pub node_machine: Vec<usize>,
    pub node_pt: Vec<u32>,
    pub node_job: Vec<usize>,
    pub node_op: Vec<usize>,
    pub machine_seq: Vec<Vec<usize>>,
}

pub struct EvalBuf {
    pub indeg: Vec<u16>,
    pub start: Vec<u32>,
    pub best_pred: Vec<usize>,
    pub machine_succ: Vec<usize>,
    pub stack: Vec<usize>,
    pub topo: Vec<usize>,
    pub work_stack: Vec<usize>,
}

impl EvalBuf {
    pub fn new(n: usize) -> Self {
        Self {
            indeg: vec![0u16; n],
            start: vec![0u32; n],
            best_pred: vec![NONE_USIZE; n],
            machine_succ: vec![NONE_USIZE; n],
            stack: Vec::with_capacity(n),
            topo: Vec::with_capacity(n),
            work_stack: vec![0usize; n + 1],
        }
    }
}

#[derive(Clone, Copy)]
pub struct MoveCand {
    pub kind: u8,
    pub m_from: usize,
    pub from: usize,
    pub m_to: usize,
    pub to: usize,
    pub new_pt: u32,
    pub score: u32,
}

#[derive(Clone, Copy, Debug)]
pub struct EffortConfig {
    pub job_shop_iters: usize,
    pub hybrid_flow_shop_iters: usize,
    pub hybrid_flow_shop_tabu_iters: usize,
    pub hybrid_flow_shop_tabu_seeds: usize,
    pub hybrid_flow_shop_tabu_stagnation: usize,
    pub hybrid_flow_shop_tabu_reassign_every: usize,
    pub fjsp_medium_iters: usize,
    pub fjsp_medium_tabu_iters: usize,
    pub fjsp_medium_tabu_follow_iters: usize,
    pub fjsp_medium_far_tabu_iters: usize,
    pub fjsp_high_iters: usize,
    pub hfs_tabu_fuel: u64,
}

impl EffortConfig {
    pub fn default_effort() -> Self {
        Self { job_shop_iters: 35000, hybrid_flow_shop_iters: 1000, hybrid_flow_shop_tabu_iters: 1800, hybrid_flow_shop_tabu_seeds: 5, hybrid_flow_shop_tabu_stagnation: 400, hybrid_flow_shop_tabu_reassign_every: 1, fjsp_medium_iters: 2000, fjsp_medium_tabu_iters: 80000, fjsp_medium_tabu_follow_iters: 40000, fjsp_medium_far_tabu_iters: 40000, fjsp_high_iters: 500, hfs_tabu_fuel: 120000000000 }
    }

    pub fn with_job_shop_iters(mut self, v: usize) -> Self {
        self.job_shop_iters = v.clamp(100, 300000);
        self
    }

    pub fn with_hybrid_flow_shop_iters(mut self, v: usize) -> Self {
        self.hybrid_flow_shop_iters = v.clamp(100, 100000);
        self
    }

    pub fn with_hybrid_flow_shop_tabu_iters(mut self, v: usize) -> Self {
        self.hybrid_flow_shop_tabu_iters = v.clamp(100, 100000);
        self
    }

    pub fn with_hybrid_flow_shop_tabu_seeds(mut self, v: usize) -> Self {
        self.hybrid_flow_shop_tabu_seeds = v.clamp(1, 16);
        self
    }

    pub fn with_hybrid_flow_shop_tabu_stagnation(mut self, v: usize) -> Self {
        self.hybrid_flow_shop_tabu_stagnation = v.clamp(20, 10000);
        self
    }

    pub fn with_hybrid_flow_shop_tabu_reassign_every(mut self, v: usize) -> Self {
        self.hybrid_flow_shop_tabu_reassign_every = v.clamp(1, 32);
        self
    }

    pub fn with_fjsp_medium_iters(mut self, v: usize) -> Self {
        self.fjsp_medium_iters = v.clamp(100, 100000);
        self
    }

    pub fn with_fjsp_medium_tabu_iters(mut self, v: usize) -> Self {
        self.fjsp_medium_tabu_iters = v.min(500_000);
        self
    }

    pub fn with_fjsp_medium_tabu_follow_iters(mut self, v: usize) -> Self {
        self.fjsp_medium_tabu_follow_iters = v.min(500_000);
        self
    }

    pub fn with_fjsp_medium_far_tabu_iters(mut self, v: usize) -> Self {
        self.fjsp_medium_far_tabu_iters = v.min(500_000);
        self
    }

    pub fn with_fjsp_high_iters(mut self, v: usize) -> Self {
        self.fjsp_high_iters = v.clamp(100, 100000);
        self
    }

    pub fn with_hfs_tabu_fuel(mut self, v: u64) -> Self {
        self.hfs_tabu_fuel = v;
        self
    }
}

}
mod preprocess {
use anyhow::{anyhow, Result};
use tig_challenges::job_scheduling::*;
use super::types::*;

#[inline]
fn flow_makespan(seq: &[usize], pt: &[Vec<u32>], comp: &mut [u32]) -> u32 {
    comp.fill(0);
    for &j in seq {
        let row = &pt[j];
        if row.is_empty() { continue; }
        comp[0] = comp[0].saturating_add(row[0]);
        for k in 1..row.len() {
            let v = comp[k].max(comp[k - 1]).saturating_add(row[k]);
            comp[k] = v;
        }
    }
    *comp.last().unwrap_or(&0)
}

pub fn build_pre(challenge: &Challenge) -> Result<Pre> {
    let num_jobs = challenge.num_jobs;
    let num_machines = challenge.num_machines;

    let mut job_products = Vec::with_capacity(num_jobs);
    for (p, &cnt) in challenge.jobs_per_product.iter().enumerate() {
        for _ in 0..cnt {
            job_products.push(p);
        }
    }
    if job_products.len() != num_jobs {
        return Err(anyhow!("jobs_per_product sum mismatch"));
    }

    let num_products = challenge.product_processing_times.len();

    let mut product_ops: Vec<Vec<OpInfo>> = Vec::with_capacity(num_products);
    let mut best_machine_by_product: Vec<Vec<usize>> = Vec::with_capacity(num_products);

    let mut machine_load0 = vec![0.0f64; num_machines];
    let mut machine_scarcity = vec![0.0f64; num_machines];
    let mut machine_best_cnt = vec![0.0f64; num_machines];

    let mut total_ops: usize = 0;
    let mut total_min_work: f64 = 0.0;
    let mut total_flex_weighted: f64 = 0.0;

    let mut max_ops: usize = 1;
    let mut max_job_avg_work: f64 = 1.0;

    for (p, ops) in challenge.product_processing_times.iter().enumerate() {
        max_ops = max_ops.max(ops.len());

        let mut ops_info: Vec<OpInfo> = Vec::with_capacity(ops.len());
        let mut bests: Vec<usize> = Vec::with_capacity(ops.len());

        let mut sum_min_u64: u64 = 0;
        let mut sum_avg_f: f64 = 0.0;

        for op in ops {
            if op.is_empty() {
                ops_info.push(OpInfo {
                    machines: vec![],
                    min_pt: INF,
                    avg_pt: 0.0,
                    flex: 0,
                    bn_avg: 0.0,
                });
                bests.push(0);
                continue;
            }

            let mut row = vec![u32::MAX; num_machines];
            for (&m, &pt) in op.iter() {
                if m >= num_machines {
                    return Err(anyhow!("machine id out of range"));
                }
                row[m] = pt;
            }
            let mut machines: Vec<(usize, u32)> = Vec::with_capacity(op.len());
            let mut min_pt = INF;
            let mut sum = 0u64;
            let mut best_m = 0usize;
            let mut best_pt = INF;
            for (m, &pt) in row.iter().enumerate() {
                if pt == u32::MAX {
                    continue;
                }
                machines.push((m, pt));
                min_pt = min_pt.min(pt);
                sum += pt as u64;
                if pt < best_pt || (pt == best_pt && m < best_m) {
                    best_pt = pt;
                    best_m = m;
                }
            }

            let flex = machines.len().max(1);
            let avg_pt = (sum as f64) / (flex as f64);
            sum_min_u64 += min_pt.min(INF / 2) as u64;
            sum_avg_f += avg_pt;

            ops_info.push(OpInfo {
                machines,
                min_pt,
                avg_pt,
                flex,
                bn_avg: 0.0,
            });
            bests.push(best_m);
        }

        max_job_avg_work = max_job_avg_work.max(sum_avg_f);

        let cnt_u = challenge.jobs_per_product[p] as usize;
        let cnt_f = challenge.jobs_per_product[p] as f64;

        total_ops += ops_info.len() * cnt_u;
        total_min_work += (sum_min_u64 as f64) * cnt_f;

        for (oi, &bm) in ops_info.iter().zip(bests.iter()) {
            total_flex_weighted += (oi.flex as f64) * cnt_f;
            if bm < num_machines {
                machine_best_cnt[bm] += cnt_f;
            }

            if oi.min_pt < INF && oi.flex > 0 && !oi.machines.is_empty() {
                let flex_f = (oi.flex as f64).max(1.0);
                let delta = (oi.min_pt as f64) * cnt_f / flex_f;
                let delta_s = (oi.min_pt as f64) * cnt_f / (flex_f * flex_f);
                for &(m, _) in &oi.machines {
                    machine_load0[m] += delta;
                    machine_scarcity[m] += delta_s;
                }
            }
        }

        product_ops.push(ops_info);
        best_machine_by_product.push(bests);
    }

    let job_ops_len: Vec<usize> = job_products.iter().map(|&p| product_ops[p].len()).collect();

    let avg_machine_load = (total_min_work / (num_machines as f64).max(1.0)).max(1.0);
    let horizon = avg_machine_load;

    let avg_op_min = (total_min_work / (total_ops as f64).max(1.0)).max(1.0);
    let flex_avg = (total_flex_weighted / (total_ops as f64).max(1.0)).max(1.0);
    let flex_factor = (3.0 / flex_avg).clamp(0.6, 2.2);
    let hi_flex = flex_avg >= 5.0;
    let high_flex = ((flex_avg - 3.0) / 7.0).clamp(0.0, 1.0);

    let avg_machine_scarcity = {
        let s: f64 = machine_scarcity.iter().sum();
        (s / (num_machines as f64).max(1.0)).max(1e-9)
    };

    let load_cv = {
        let mean = avg_machine_load.max(1e-9);
        let mut var = 0.0f64;
        for &x in &machine_load0 {
            let d = (x / mean) - 1.0;
            var += d * d;
        }
        (var / (num_machines as f64)).sqrt().clamp(0.0, 2.5)
    };

    let mut flow_sum = 0.0f64;
    let mut flow_cnt = 0usize;
    let mut counts = vec![0u32; num_machines];
    for op_idx in 0..max_ops {
        counts.fill(0);
        let mut tot = 0u32;

        for p in 0..num_products {
            if op_idx >= best_machine_by_product[p].len() {
                continue;
            }
            let bm = best_machine_by_product[p][op_idx];
            let w_u32 = challenge.jobs_per_product[p] as u32;
            if w_u32 == 0 {
                continue;
            }
            counts[bm] = counts[bm].saturating_add(w_u32);
            tot = tot.saturating_add(w_u32);
        }

        if tot > 0 {
            let mut mx = 0u32;
            for &c in &counts {
                mx = mx.max(c);
            }
            flow_sum += (mx as f64) / (tot as f64);
            flow_cnt += 1;
        }
    }
    let flow_like = if flow_cnt > 0 { (flow_sum / (flow_cnt as f64)).clamp(0.0, 1.0) } else { 0.5 };
    let jobshopness = (1.0 - flow_like).clamp(0.0, 1.0);

    let mut machine_weight = vec![1.0f64; num_machines];
    {
        let mean = avg_machine_load.max(1e-9);
        let exp = (1.10 + 0.35 * load_cv + 0.20 * jobshopness).clamp(1.05, 1.70);
        for m in 0..num_machines {
            let r = (machine_load0[m] / mean).max(0.05);
            machine_weight[m] = r.powf(exp).clamp(0.55, 3.75);
        }
    }

    let machine_best_pop = {
        let tot: f64 = machine_best_cnt.iter().sum();
        let mean = (tot / (num_machines as f64).max(1.0)).max(1e-9);
        let mut pop = vec![0.0f64; num_machines];
        for m in 0..num_machines {
            let r = (machine_best_cnt[m] / mean).clamp(0.0, 10.0);
            pop[m] = (r / (1.0 + r)).clamp(0.0, 1.0);
        }
        pop
    };

    let bn_focus = ((3.0 / flex_avg).clamp(0.7, 2.6) * (1.0 + 0.55 * load_cv) * (0.85 + 0.55 * jobshopness)).clamp(0.6, 3.4);

    let mut product_suf_min: Vec<Vec<u32>> = Vec::with_capacity(product_ops.len());
    let mut product_suf_avg: Vec<Vec<f64>> = Vec::with_capacity(product_ops.len());
    let mut product_suf_bn: Vec<Vec<f64>> = Vec::with_capacity(product_ops.len());
    let mut product_next_min: Vec<Vec<u32>> = Vec::with_capacity(product_ops.len());
    let mut product_next_flex_inv: Vec<Vec<f64>> = Vec::with_capacity(product_ops.len());

    let mut max_job_bn: f64 = 1e-9;

    for ops in product_ops.iter_mut() {
        let n = ops.len();
        let mut suf_m = vec![0u32; n + 1];
        let mut suf_a = vec![0.0f64; n + 1];
        let mut suf_bn = vec![0.0f64; n + 1];

        let mut nxt_m = vec![0u32; n + 1];
        let mut nxt_fi = vec![0.0f64; n + 1];

        for i in (0..n).rev() {
            let oi = &mut ops[i];

            if oi.flex == 0 || oi.machines.is_empty() || oi.min_pt >= INF {
                oi.bn_avg = 0.0;
            } else {
                let mut sum = 0.0f64;
                for &(m, pt) in &oi.machines {
                    sum += (pt as f64) * machine_weight[m];
                }
                oi.bn_avg = sum / (oi.flex as f64);
            }

            suf_m[i] = suf_m[i + 1].saturating_add(oi.min_pt.min(INF / 2));
            suf_a[i] = suf_a[i + 1] + oi.avg_pt;
            suf_bn[i] = suf_bn[i + 1] + oi.bn_avg;

            if i + 1 < n {
                let next = &ops[i + 1];
                nxt_m[i] = next.min_pt;
                nxt_fi[i] = if next.flex > 0 { 1.0 / (next.flex as f64) } else { 0.0 };
            }
        }

        max_job_bn = max_job_bn.max(suf_bn[0]);

        product_suf_min.push(suf_m);
        product_suf_avg.push(suf_a);
        product_suf_bn.push(suf_bn);
        product_next_min.push(nxt_m);
        product_next_flex_inv.push(nxt_fi);
    }

    let time_scale = (horizon * (2.65 + 0.15 * load_cv + 0.10 * jobshopness + 0.10 * high_flex)).max(1.0);

    let mut job_flow_pref = vec![0.0f64; num_jobs];
    let use_flow_pref = flow_like > 0.82 && jobshopness < 0.38 && max_ops >= 2;

    if use_flow_pref {
        let m = max_ops.max(1);
        let mut job_pt: Vec<Vec<u32>> = Vec::with_capacity(num_jobs);
        for j in 0..num_jobs {
            let p = job_products[j];
            let ops = &product_ops[p];
            let mut v = vec![0u32; m];
            for s in 0..m.min(ops.len()) {
                v[s] = ops[s].min_pt.min(INF / 2);
            }
            job_pt.push(v);
        }

        let mut jobs2: Vec<usize> = (0..num_jobs).collect();
        jobs2.sort_unstable_by(|&a, &b| {
            let sa: u32 = job_pt[a].iter().copied().sum();
            let sb: u32 = job_pt[b].iter().copied().sum();
            sb.cmp(&sa).then_with(|| a.cmp(&b))
        });

        let mut perm: Vec<usize> = Vec::with_capacity(num_jobs);
        let mut comp = vec![0u32; m];
        let mut tmp: Vec<usize> = Vec::with_capacity(num_jobs);

        for &j in &jobs2 {
            if perm.is_empty() {
                perm.push(j);
                continue;
            }
            let mut best_mk = u32::MAX;
            let mut best_pos = 0usize;
            for pos in 0..=perm.len() {
                tmp.clear();
                tmp.extend_from_slice(&perm[..pos]);
                tmp.push(j);
                tmp.extend_from_slice(&perm[pos..]);
                let mk = flow_makespan(&tmp, &job_pt, &mut comp);
                if mk < best_mk {
                    best_mk = mk;
                    best_pos = pos;
                }
            }
            perm.insert(best_pos, j);
        }

        let n1 = (num_jobs.saturating_sub(1)) as f64;
        for (pos, &j) in perm.iter().enumerate() {
            job_flow_pref[j] = if n1 > 0.0 { 1.0 - (pos as f64) / n1 } else { 1.0 };
        }
    }

    let flow_w = if use_flow_pref {
        let t = ((flow_like - 0.82) / 0.18).clamp(0.0, 1.0);
        let base = (0.10 + 0.26 * t).clamp(0.10, 0.36);
        let flex_adj = (1.0 - 0.45 * high_flex).clamp(0.55, 1.0);
        base * flex_adj
    } else {
        0.0
    };

    let slack_base = (0.04 + 0.14 * jobshopness + 0.11 * high_flex).clamp(0.03, 0.22);

    let mut flow_route: Option<Vec<usize>> = None;
    let mut flow_pt_by_job: Option<Vec<Vec<u32>>> = None;
    let mut strict_route: Option<Vec<usize>> = None;
    if !product_ops.is_empty() {
        let common_len = product_ops[0].len();
        let mut ok = common_len > 0;

        for ops in &product_ops {
            if ops.len() != common_len {
                ok = false;
                break;
            }
        }

        if ok && flex_avg <= 1.25 {
            let mut route: Vec<usize> = Vec::with_capacity(common_len);
            for i in 0..common_len {
                let mut m0: Option<usize> = None;
                for p in 0..num_products {
                    let op = &product_ops[p][i];
                    if op.flex != 1 || op.machines.len() != 1 {
                        ok = false;
                        break;
                    }
                    let mid = op.machines[0].0;
                    if let Some(mm) = m0 {
                        if mm != mid {
                            ok = false;
                            break;
                        }
                    } else {
                        m0 = Some(mid);
                    }
                }
                if !ok {
                    break;
                }
                route.push(m0.unwrap());
            }

            if ok {
                strict_route = Some(route.clone());

                let mut pt_by_job: Vec<Vec<u32>> = Vec::with_capacity(num_jobs);
                for j in 0..num_jobs {
                    let prod = job_products[j];
                    let mut row = Vec::with_capacity(common_len);
                    for i in 0..common_len {
                        row.push(product_ops[prod][i].machines[0].1);
                    }
                    pt_by_job.push(row);
                }
                flow_route = Some(route);
                flow_pt_by_job = Some(pt_by_job);
            }
        }
    }

    let chaotic_like = high_flex > 0.85 && jobshopness > 0.75;

    Ok(Pre {
        job_products,
        job_ops_len,
        product_ops,
        product_suf_min,
        product_suf_avg,
        product_suf_bn,
        product_next_min,
        product_next_flex_inv,
        machine_load0,
        machine_scarcity,
        machine_weight,
        machine_best_pop,
        avg_machine_load,
        avg_machine_scarcity,
        avg_op_min,
        horizon,
        time_scale,
        max_ops: max_ops.max(1),
        max_job_avg_work: max_job_avg_work.max(1.0),
        max_job_bn: max_job_bn.max(1e-9),
        flex_avg,
        flex_factor,
        hi_flex,
        high_flex,
        flow_like,
        flow_w,
        job_flow_pref,
        jobshopness,
        bn_focus,
        load_cv,
        slack_base,
        total_ops,
        chaotic_like,
        flow_route,
        flow_pt_by_job,
        strict_route,
        stop_at: 0,
        fixed_bound: None,
    })
}

}
mod infra_shared {
use anyhow::{anyhow, Result};
use rand::{rngs::SmallRng, Rng, SeedableRng};
use tig_challenges::job_scheduling::*;
use super::types::*;

pub fn run_simple_greedy_baseline(challenge: &Challenge) -> Result<(Solution, u32)> {
    run_greedy_baseline_limited(challenge, 5, 10)
}

pub fn run_greedy_baseline_limited(challenge: &Challenge, rule_count: usize, random_runs: usize) -> Result<(Solution, u32)> {
    let num_jobs = challenge.num_jobs;
    let mut job_products = Vec::with_capacity(num_jobs);
    for (p, &cnt) in challenge.jobs_per_product.iter().enumerate() {
        for _ in 0..cnt { job_products.push(p); }
    }
    let job_ops_len: Vec<usize> = job_products.iter()
        .map(|&p| challenge.product_processing_times[p].len()).collect();
    let job_total_work: Vec<f64> = job_products.iter().map(|&p| {
        challenge.product_processing_times[p].iter()
            .map(|op| op.values().sum::<u32>() as f64 / op.len().max(1) as f64).sum()
    }).collect();

    let num_machines = challenge.num_machines;
    let mut tables = GreedyTables { pt_on: Vec::new(), alts: Vec::new(), avg_pt: Vec::new() };
    for ops in challenge.product_processing_times.iter() {
        let mut pt_on_p = Vec::with_capacity(ops.len());
        let mut alts_p = Vec::with_capacity(ops.len());
        let mut avg_p = Vec::with_capacity(ops.len());
        for op in ops.iter() {
            let mut row = vec![u32::MAX; num_machines];
            for (&m, &pt) in op.iter() {
                if m < num_machines { row[m] = pt; }
            }
            let mut list: Vec<(usize, u32)> = Vec::with_capacity(op.len());
            for (m, &pt) in row.iter().enumerate() {
                if pt != u32::MAX { list.push((m, pt)); }
            }
            pt_on_p.push(row);
            alts_p.push(list);
            avg_p.push(op.values().sum::<u32>() as f64 / op.len().max(1) as f64);
        }
        tables.pt_on.push(pt_on_p);
        tables.alts.push(alts_p);
        tables.avg_pt.push(avg_p);
    }

    let rules = [GreedyRule::MostWork, GreedyRule::MostOps, GreedyRule::LeastFlex, GreedyRule::ShortestProc, GreedyRule::LongestProc];
    let mut best_mk = u32::MAX; let mut best_sol: Option<Solution> = None;
    for &rule in rules.iter().take(rule_count.clamp(1, rules.len())) {
        let (sol, mk) = run_greedy_rule(challenge, &tables, &job_products, &job_ops_len, &job_total_work, rule, None)?;
        if mk < best_mk { best_mk = mk; best_sol = Some(sol); }
    }
    let mut rng = SmallRng::from_seed(challenge.seed);
    for _ in 0..random_runs {
        let seed = rng.gen::<u64>(); let rule = rules[rng.gen_range(0..rules.len())];
        let random_top_k = rng.gen_range(2..=5); let mut local_rng = SmallRng::seed_from_u64(seed);
        let (sol, mk) = run_greedy_rule(challenge, &tables, &job_products, &job_ops_len, &job_total_work, rule, Some((random_top_k, &mut local_rng)))?;
        if mk < best_mk { best_mk = mk; best_sol = Some(sol); }
    }
    Ok((best_sol.ok_or_else(|| anyhow!("No greedy solution"))?, best_mk))
}

pub struct GreedyTables {
    pub pt_on: Vec<Vec<Vec<u32>>>,
    pub alts: Vec<Vec<Vec<(usize, u32)>>>,
    pub avg_pt: Vec<Vec<f64>>,
}

pub fn run_greedy_rule(
    challenge: &Challenge, tables: &GreedyTables, job_products: &[usize], job_ops_len: &[usize], job_total_work: &[f64],
    rule: GreedyRule, mut random_top_k: Option<(usize, &mut SmallRng)>,
) -> Result<(Solution, u32)> {
    #[derive(Clone, Copy)]
    struct GCandidate { job: usize, priority: f64, end: u32, pt: u32, flex: usize }

    let num_jobs = challenge.num_jobs; let num_machines = challenge.num_machines;
    let mut job_next_op = vec![0usize; num_jobs]; let mut job_ready = vec![0u32; num_jobs]; let mut machine_avail = vec![0u32; num_machines];
    let mut job_schedule: Vec<Vec<(usize, u32)>> = job_ops_len.iter().map(|&len| Vec::with_capacity(len)).collect();
    let mut job_work_left = job_total_work.to_vec();
    let mut remaining = job_ops_len.iter().sum::<usize>(); let mut time = 0u32; let eps = 1e-9;
    let mut available_machines: Vec<usize> = Vec::with_capacity(num_machines);
    let mut candidates: Vec<GCandidate> = Vec::new();

    while remaining > 0 {
        available_machines.clear();
        for m in 0..num_machines {
            if machine_avail[m] <= time { available_machines.push(m); }
        }
        available_machines.sort_unstable();
        if let Some((_, ref mut rng)) = random_top_k { use rand::seq::SliceRandom; available_machines.shuffle(*rng); }

        if let Some((top_k, ref mut rng)) = random_top_k {
            for &m in &available_machines {
                candidates.clear();
                for j in 0..num_jobs {
                    if job_next_op[j] >= job_ops_len[j] || job_ready[j] > time { continue; }
                    let product = job_products[j]; let op_idx = job_next_op[j];
                    let pt = tables.pt_on[product][op_idx][m];
                    if pt == u32::MAX { continue; }
                    let op_alts = &tables.alts[product][op_idx];
                    let earliest = op_alts.iter().map(|&(mm, ppt)| time.max(machine_avail[mm]) + ppt).min().unwrap_or(u32::MAX);
                    let this_end = time.max(machine_avail[m]) + pt;
                    if this_end != earliest { continue; }
                    let flex = op_alts.len(); let ops_left = job_ops_len[j] - job_next_op[j];
                    let priority = match rule {
                        GreedyRule::MostWork => job_work_left[j], GreedyRule::MostOps => ops_left as f64,
                        GreedyRule::LeastFlex => -(flex as f64), GreedyRule::ShortestProc => -(pt as f64),
                        GreedyRule::LongestProc => pt as f64,
                    };
                    candidates.push(GCandidate { job: j, priority, end: this_end, pt, flex });
                }
                if candidates.is_empty() { continue; }

                candidates.sort_by(|a, b| { if (b.priority - a.priority).abs() > eps { b.priority.partial_cmp(&a.priority).unwrap() } else if a.end != b.end { a.end.cmp(&b.end) } else if a.pt != b.pt { a.pt.cmp(&b.pt) } else if a.flex != b.flex { a.flex.cmp(&b.flex) } else { a.job.cmp(&b.job) } });
                let top = candidates.len().min(top_k);
                let chosen = candidates[rng.gen_range(0..top)];
                let best_job = chosen.job;
                let product = job_products[best_job]; let op_idx = job_next_op[best_job];
                let avg_pt = tables.avg_pt[product][op_idx];
                let st = time.max(machine_avail[m]); let end = st + chosen.pt;
                job_schedule[best_job].push((m, st)); job_next_op[best_job] += 1; job_ready[best_job] = end; machine_avail[m] = end;
                job_work_left[best_job] -= avg_pt; if job_work_left[best_job] < 0.0 { job_work_left[best_job] = 0.0; } remaining -= 1;
            }
        } else {
            for &m in &available_machines {
                let mut best: Option<GCandidate> = None;
                for j in 0..num_jobs {
                    if job_next_op[j] >= job_ops_len[j] || job_ready[j] > time { continue; }
                    let product = job_products[j]; let op_idx = job_next_op[j];
                    let pt = tables.pt_on[product][op_idx][m];
                    if pt == u32::MAX { continue; }
                    let op_alts = &tables.alts[product][op_idx];
                    let earliest = op_alts.iter().map(|&(mm, ppt)| time.max(machine_avail[mm]) + ppt).min().unwrap_or(u32::MAX);
                    let this_end = time.max(machine_avail[m]) + pt;
                    if this_end != earliest { continue; }
                    let flex = op_alts.len(); let ops_left = job_ops_len[j] - job_next_op[j];
                    let cand = GCandidate {
                        job: j,
                        priority: match rule {
                            GreedyRule::MostWork => job_work_left[j], GreedyRule::MostOps => ops_left as f64,
                            GreedyRule::LeastFlex => -(flex as f64), GreedyRule::ShortestProc => -(pt as f64),
                            GreedyRule::LongestProc => pt as f64,
                        },
                        end: this_end,
                        pt,
                        flex,
                    };
                    let better = if let Some(b) = best {
                        if (cand.priority - b.priority).abs() > eps { cand.priority > b.priority } else if cand.end != b.end { cand.end < b.end } else if cand.pt != b.pt { cand.pt < b.pt } else if cand.flex != b.flex { cand.flex < b.flex } else { cand.job < b.job }
                    } else { true };
                    if better { best = Some(cand); }
                }
                let Some(best) = best else { continue };
                let best_job = best.job;
                let product = job_products[best_job]; let op_idx = job_next_op[best_job];
                let avg_pt = tables.avg_pt[product][op_idx];
                let st = time.max(machine_avail[m]); let end = st + best.pt;
                job_schedule[best_job].push((m, st)); job_next_op[best_job] += 1; job_ready[best_job] = end; machine_avail[m] = end;
                job_work_left[best_job] -= avg_pt; if job_work_left[best_job] < 0.0 { job_work_left[best_job] = 0.0; } remaining -= 1;
            }
        }

        if remaining == 0 { break; }
        let mut next = u32::MAX;
        for &t in &machine_avail { if t > time && t < next { next = t; } }
        for j in 0..num_jobs { if job_next_op[j] < job_ops_len[j] && job_ready[j] > time && job_ready[j] < next { next = job_ready[j]; } }
        if next == u32::MAX { return Err(anyhow!("Greedy baseline stuck")); }
        time = next;
    }
    let mk = job_ready.iter().copied().max().unwrap_or(0);
    Ok((Solution { job_schedule }, mk))
}

pub fn build_disj_from_solution(pre: &Pre, challenge: &Challenge, sol: &Solution) -> Result<DisjSchedule> {
    let num_jobs = challenge.num_jobs; let num_machines = challenge.num_machines;
    let mut job_offsets = vec![0usize; num_jobs + 1];
    for j in 0..num_jobs { job_offsets[j + 1] = job_offsets[j] + pre.job_ops_len[j]; }
    let n = job_offsets[num_jobs];
    if n == 0 { return Err(anyhow!("No operations")); }
    let mut node_machine = vec![0usize; n]; let mut node_pt = vec![0u32; n]; let mut node_job = vec![0usize; n]; let mut node_op = vec![0usize; n];
    let mut per_machine: Vec<Vec<(u32, usize)>> = vec![Vec::new(); num_machines];
    for job in 0..num_jobs {
        let expected = pre.job_ops_len[job];
        if sol.job_schedule[job].len() != expected { return Err(anyhow!("Invalid solution: job {} ops len mismatch", job)); }
        let product = pre.job_products[job];
        for op_idx in 0..expected {
            let id = job_offsets[job] + op_idx; let (m, st) = sol.job_schedule[job][op_idx];
            let op = &pre.product_ops[product][op_idx];
            let pt = pt_from_op(op, m).ok_or_else(|| anyhow!("Invalid solution: pt missing"))?;
            if m >= num_machines { return Err(anyhow!("Invalid solution: machine out of range")); }
            node_machine[id] = m; node_pt[id] = pt; node_job[id] = job; node_op[id] = op_idx;
            per_machine[m].push((st, id));
        }
    }
    let mut machine_seq: Vec<Vec<usize>> = Vec::with_capacity(num_machines);
    for m in 0..num_machines {
        per_machine[m].sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        machine_seq.push(per_machine[m].iter().map(|&(_, id)| id).collect());
    }
    let mut job_succ = vec![NONE_USIZE; n]; let mut indeg_job = vec![0u16; n];
    for job in 0..num_jobs {
        let len = pre.job_ops_len[job]; let base = job_offsets[job];
        for k in 0..len { let id = base + k; if k + 1 < len { job_succ[id] = id + 1; indeg_job[id + 1] = indeg_job[id + 1].saturating_add(1); } }
    }
    Ok(DisjSchedule { n, num_jobs, num_machines, job_offsets, job_succ, indeg_job, node_machine, node_pt, node_job, node_op, machine_seq })
}

#[inline]
pub fn pt_from_op(op: &OpInfo, machine: usize) -> Option<u32> {
    for &(m, pt) in &op.machines { if m == machine { return Some(pt); } }
    None
}

pub fn eval_disj(ds: &DisjSchedule, buf: &mut EvalBuf) -> Option<(u32, usize)> {
    eval_disj_impl::<false>(ds, buf)
}

pub fn eval_disj_topo(ds: &DisjSchedule, buf: &mut EvalBuf) -> Option<(u32, usize)> {
    eval_disj_impl::<true>(ds, buf)
}

#[inline(always)]
fn eval_relax(buf: &mut EvalBuf, s: usize, u: usize, end: u32, sl: &mut usize) {
    unsafe {
        let h = buf.start.get_unchecked_mut(s);
        let pred = buf.best_pred.get_unchecked_mut(s);
        let mask = 0usize.wrapping_sub((end > *h) as usize);
        *pred = (u & mask) | (*pred & !mask);
        *h = (*h).max(end);
        let d = buf.indeg.get_unchecked_mut(s);
        *d = d.saturating_sub(1);
        *buf.work_stack.get_unchecked_mut(*sl) = s;
        *sl += (*d == 0) as usize;
    }
}

#[inline(always)]
fn eval_disj_impl<const TOPO: bool>(ds: &DisjSchedule, buf: &mut EvalBuf) -> Option<(u32, usize)> {
    let n = ds.n;
    if buf.work_stack.len() < n + 1 {
        buf.work_stack.resize(n + 1, 0);
    }
    buf.indeg.clone_from_slice(&ds.indeg_job);
    buf.start.fill(0);
    buf.best_pred.fill(NONE_USIZE);
    buf.machine_succ.fill(NONE_USIZE);
    if TOPO {
        buf.topo.clear();
    }
    for seq in &ds.machine_seq {
        if seq.is_empty() { continue; }
        let mut prev = seq[0];
        for &v in &seq[1..] {
            buf.machine_succ[prev] = v;
            buf.indeg[v] = buf.indeg[v].saturating_add(1);
            prev = v;
        }
        buf.machine_succ[prev] = NONE_USIZE;
    }
    let mut sl = 0usize;
    if TOPO {
        for j in 0..ds.num_jobs {
            let i = ds.job_offsets[j];
            if i < ds.job_offsets[j + 1] {
                unsafe { *buf.work_stack.get_unchecked_mut(sl) = i; }
                sl += (buf.indeg[i] == 0) as usize;
            }
        }
    } else {
        for i in 0..n {
            unsafe { *buf.work_stack.get_unchecked_mut(sl) = i; }
            sl += (buf.indeg[i] == 0) as usize;
        }
    }
    let mut processed = 0usize;
    let mut mk = 0u32;
    let mut mk_node = 0usize;
    while sl > 0 {
        sl -= 1;
        let u = unsafe { *buf.work_stack.get_unchecked(sl) };
        processed += 1;
        if TOPO {
            buf.topo.push(u);
        }
        let end_u = unsafe { (*buf.start.get_unchecked(u)).saturating_add(*ds.node_pt.get_unchecked(u)) };
        let mask = 0usize.wrapping_sub((end_u > mk) as usize);
        mk_node = (u & mask) | (mk_node & !mask);
        mk = mk.max(end_u);
        let js = unsafe { *ds.job_succ.get_unchecked(u) };
        if js != NONE_USIZE {
            eval_relax(buf, js, u, end_u, &mut sl);
        }
        let ms = unsafe { *buf.machine_succ.get_unchecked(u) };
        if ms != NONE_USIZE {
            eval_relax(buf, ms, u, end_u, &mut sl);
        }
    }
    if processed != n { return None; }
    Some((mk, mk_node))
}

pub fn disj_to_solution(pre: &Pre, ds: &DisjSchedule, start: &[u32]) -> Result<Solution> {
    let num_jobs = ds.num_jobs;
    let mut job_schedule: Vec<Vec<(usize, u32)>> = Vec::with_capacity(num_jobs);
    for j in 0..num_jobs {
        let len = pre.job_ops_len[j]; let mut v = Vec::with_capacity(len); let base = ds.job_offsets[j];
        for k in 0..len { let id = base + k; v.push((ds.node_machine[id], start[id])); }
        job_schedule.push(v);
    }
    Ok(Solution { job_schedule })
}

pub fn critical_block_move_local_search_ex(
    pre: &Pre, challenge: &Challenge, base_sol: &Solution,
    max_iters: usize, top_cands: usize, perturb_cycles: usize,
) -> Result<Option<(Solution, u32)>> {
    let mut ds = build_disj_from_solution(pre, challenge, base_sol)?;
    let mut buf = EvalBuf::new(ds.n); let mut crit = vec![false; ds.n];
    let mut cur_eval = match eval_disj(&ds, &mut buf) { Some(x) => x, None => return Ok(None) };
    let initial_mk = cur_eval.0;
    descent_phase(&mut ds, &mut buf, &mut crit, pre, &mut cur_eval, max_iters, top_cands);
    let Some((mk_after, _)) = eval_disj(&ds, &mut buf) else { return Ok(None) };
    let mut global_best_mk = mk_after; let mut global_best_ds = ds.clone();
    let mut sol_hash: u64 = 0;
    for m in 0..ds.num_machines.min(8) {
        if !ds.machine_seq[m].is_empty() {
            let first_node = ds.machine_seq[m][0];
            sol_hash ^= (first_node as u64).wrapping_mul(0xD2B54A6B68A5);
            sol_hash = sol_hash.rotate_left(7);
        }
    }
    let mut pseed: u64 = (challenge.seed[0] as u64).wrapping_mul(0x9E3779B97F4A7C15) ^ (initial_mk as u64).wrapping_shl(16) ^ (ds.n as u64) ^ sol_hash;
    for _cycle in 0..perturb_cycles {
        ds = global_best_ds.clone();
        let Some((_, mk_node)) = eval_disj(&ds, &mut buf) else { break };
        crit.fill(false); let mut u = mk_node; while u != NONE_USIZE { crit[u] = true; u = buf.best_pred[u]; }
        let mut blocks: Vec<(usize, usize, usize)> = Vec::new();
        for m in 0..ds.num_machines {
            let seq = &ds.machine_seq[m]; if seq.len() <= 1 { continue; }
            let mut i = 0usize;
            while i < seq.len() {
                if !crit[seq[i]] { i += 1; continue; }
                let bstart = i; let mut bend = i;
                while bend + 1 < seq.len() { let x = seq[bend]; let y = seq[bend+1]; if !crit[y] { break; } if buf.start[y] != buf.start[x].saturating_add(ds.node_pt[x]) { break; } bend += 1; }
                if bend > bstart { blocks.push((m, bstart, bend)); } i = bend + 1;
            }
        }
        if blocks.is_empty() { break; }
        for _ in 0..2 {
            pseed ^= pseed.wrapping_shl(13); pseed ^= pseed.wrapping_shr(7); pseed ^= pseed.wrapping_shl(17);
            let bidx = (pseed as usize) % blocks.len(); let (m, bstart, bend) = blocks[bidx];
            let block_len = bend - bstart; if block_len == 0 { continue; }
            pseed ^= pseed.wrapping_shl(13); pseed ^= pseed.wrapping_shr(7); pseed ^= pseed.wrapping_shl(17);
            let swap_pos = bstart + ((pseed as usize) % block_len);
            if swap_pos + 1 < ds.machine_seq[m].len() { ds.machine_seq[m].swap(swap_pos, swap_pos + 1); }
        }
        match eval_disj(&ds, &mut buf) { Some(x) => cur_eval = x, None => continue }
        descent_phase(&mut ds, &mut buf, &mut crit, pre, &mut cur_eval, max_iters, top_cands);
        if let Some((mk_now, _)) = eval_disj(&ds, &mut buf) { if mk_now < global_best_mk { global_best_mk = mk_now; global_best_ds = ds.clone(); } }
    }
    if global_best_mk >= initial_mk { return Ok(None); }
    ds = global_best_ds;
    let Some((mk_final, _)) = eval_disj(&ds, &mut buf) else { return Ok(None) };
    let sol = disj_to_solution(pre, &ds, &buf.start)?;
    Ok(Some((sol, mk_final)))
}

fn descent_phase(
    ds: &mut DisjSchedule, buf: &mut EvalBuf, crit: &mut Vec<bool>, pre: &Pre,
    cur_eval: &mut (u32, usize), max_iters: usize, top_cands: usize,
) -> bool {
    let mut cur_mk = cur_eval.0; let mut improved = false;
    for _iter in 0..max_iters {
        crit.fill(false); let mut u = cur_eval.1; while u != NONE_USIZE { crit[u] = true; u = buf.best_pred[u]; }
        let mut cands: Vec<MoveCand> = Vec::with_capacity(top_cands.min(64));
        for m in 0..ds.num_machines {
            let seq = &ds.machine_seq[m]; if seq.len() <= 1 { continue; }
            let mut i = 0usize;
            while i < seq.len() {
                let a = seq[i]; if !crit[a] { i += 1; continue; }
                let bstart = i; let mut bend = i;
                while bend + 1 < seq.len() { let x = seq[bend]; let y = seq[bend+1]; if !crit[y] { break; } if buf.start[y] != buf.start[x].saturating_add(ds.node_pt[x]) { break; } bend += 1; }
                if bend > bstart {
                    let max_shift = bend - bstart;
                    let mut shifts: [usize; 3] = [1, 2, max_shift];
                    for sh in shifts.iter_mut() { if *sh > max_shift { *sh = 0; } }
                    for &sh in &shifts {
                        if sh == 0 { continue; }
                        { let from = bstart; let to_after = bstart + sh; if from < seq.len() && to_after <= seq.len() { let tgt_idx = (bstart+sh).min(seq.len()-1); push_top_k_move(&mut cands, MoveCand { kind: 0, m_from: m, from, m_to: m, to: to_after, new_pt: 0, score: buf.start[seq[tgt_idx]] }, top_cands); } }
                        { let from = bend; let to_after = bend - sh; push_top_k_move(&mut cands, MoveCand { kind: 0, m_from: m, from, m_to: m, to: to_after, new_pt: 0, score: buf.start[seq[bend]] }, top_cands); }
                    }
                    if bstart > 0 { push_top_k_move(&mut cands, MoveCand { kind: 2, m_from: m, from: bstart-1, m_to: m, to: 0, new_pt: 0, score: buf.start[seq[bstart]] }, top_cands); }
                    if bend + 1 < seq.len() { push_top_k_move(&mut cands, MoveCand { kind: 2, m_from: m, from: bend, m_to: m, to: 0, new_pt: 0, score: buf.start[seq[bend]] }, top_cands); }
                    if bstart + 1 <= bend {
                        push_top_k_move(&mut cands, MoveCand { kind: 2, m_from: m, from: bstart, m_to: m, to: 0, new_pt: 0, score: buf.start[seq[bstart+1]] }, top_cands);
                        if bend >= 1 && bend - 1 >= bstart { push_top_k_move(&mut cands, MoveCand { kind: 2, m_from: m, from: bend-1, m_to: m, to: 0, new_pt: 0, score: buf.start[seq[bend]] }, top_cands); }
                    }
                    for &idx in &[bstart, bend] {
                        if idx >= seq.len() { continue; }
                        let node = seq[idx]; if !crit[node] { continue; }
                        let job = ds.node_job[node]; let op_idx = ds.node_op[node]; let product = pre.job_products[job];
                        let op = &pre.product_ops[product][op_idx];
                        if op.flex < 2 || op.machines.len() < 2 { continue; }
                        let old_m = ds.node_machine[node]; let old_pt = ds.node_pt[node];
                        let w_from = pre.machine_weight[old_m].max(1e-9);
                        let best2 = best_two_by_pt(op);
                        for &(m_to, new_pt) in &best2 {
                            if m_to == NONE_USIZE || m_to >= ds.num_machines || m_to == old_m || new_pt >= INF { continue; }
                            let w_to = pre.machine_weight[m_to].max(1e-9);
                            if !(new_pt + 1 < old_pt || w_to < w_from * 0.90) { continue; }
                            let desired = buf.start[node];
                            let pos0 = find_insert_pos_by_start(&ds.machine_seq[m_to][..], &buf.start, desired);
                            for pos in [pos0, pos0.saturating_add(1)] {
                                if pos > ds.machine_seq[m_to].len() { continue; }
                                let diffw = ((w_from - w_to).max(0.0) * pre.avg_op_min).max(0.0) as u32;
                                let difpt = old_pt.saturating_sub(new_pt);
                                let score = desired.saturating_add(old_pt).saturating_add(diffw).saturating_add(difpt.saturating_mul(2));
                                push_top_k_move(&mut cands, MoveCand { kind: 1, m_from: old_m, from: idx, m_to, to: pos, new_pt, score }, top_cands);
                            }
                        }
                    }
                }
                i = bend + 1;
            }
        }
        if cands.is_empty() { break; }
        let mut best_cand: Option<MoveCand> = None; let mut best_mk = cur_mk;
        for cand in &cands {
            if cand.kind == 0 {
                let m = cand.m_from; if m >= ds.num_machines || cand.from >= ds.machine_seq[m].len() { continue; }
                let new_idx = apply_insert(&mut ds.machine_seq[m], cand.from, cand.to);
                if let Some((mk2, _)) = eval_disj(ds, buf) { if mk2 < best_mk { best_mk = mk2; best_cand = Some(*cand); } }
                let _ = apply_insert(&mut ds.machine_seq[m], new_idx, cand.from);
            } else if cand.kind == 2 {
                let m = cand.m_from; if m >= ds.num_machines || cand.from + 1 >= ds.machine_seq[m].len() { continue; }
                if !apply_swap(&mut ds.machine_seq[m], cand.from) { continue; }
                if let Some((mk2, _)) = eval_disj(ds, buf) { if mk2 < best_mk { best_mk = mk2; best_cand = Some(*cand); } }
                let _ = apply_swap(&mut ds.machine_seq[m], cand.from);
            } else {
                let m_from = cand.m_from; let m_to = cand.m_to;
                if m_from >= ds.num_machines || m_to >= ds.num_machines || cand.from >= ds.machine_seq[m_from].len() { continue; }
                let node = ds.machine_seq[m_from][cand.from]; if ds.node_machine[node] != m_from { continue; }
                if let Some((node2, old_pt, ins_idx)) = apply_reroute(ds, m_from, cand.from, m_to, cand.to, cand.new_pt) {
                    if let Some((mk2, _)) = eval_disj(ds, buf) { if mk2 < best_mk { best_mk = mk2; best_cand = Some(*cand); } }
                    let _ = undo_reroute(ds, m_from, cand.from, m_to, ins_idx, node2, old_pt);
                }
            }
        }
        let Some(bc) = best_cand else { break };
        let mut accepted = false;
        if bc.kind == 0 {
            let m = bc.m_from; let new_idx = apply_insert(&mut ds.machine_seq[m], bc.from, bc.to);
            if let Some(ne) = eval_disj(ds, buf) { if ne.0 < cur_mk { *cur_eval = ne; cur_mk = ne.0; improved = true; accepted = true; } else { let _ = apply_insert(&mut ds.machine_seq[m], new_idx, bc.from); } }
            else { let _ = apply_insert(&mut ds.machine_seq[m], new_idx, bc.from); }
        } else if bc.kind == 2 {
            let m = bc.m_from;
            if m < ds.num_machines && bc.from + 1 < ds.machine_seq[m].len() {
                if apply_swap(&mut ds.machine_seq[m], bc.from) {
                    if let Some(ne) = eval_disj(ds, buf) { if ne.0 < cur_mk { *cur_eval = ne; cur_mk = ne.0; improved = true; accepted = true; } else { let _ = apply_swap(&mut ds.machine_seq[m], bc.from); } }
                    else { let _ = apply_swap(&mut ds.machine_seq[m], bc.from); }
                }
            }
        } else {
            if let Some((node2, old_pt, ins_idx)) = apply_reroute(ds, bc.m_from, bc.from, bc.m_to, bc.to, bc.new_pt) {
                if let Some(ne) = eval_disj(ds, buf) { if ne.0 < cur_mk { *cur_eval = ne; cur_mk = ne.0; improved = true; accepted = true; } else { let _ = undo_reroute(ds, bc.m_from, bc.from, bc.m_to, ins_idx, node2, old_pt); } }
                else { let _ = undo_reroute(ds, bc.m_from, bc.from, bc.m_to, ins_idx, node2, old_pt); }
            }
        }
        if !accepted { break; }
    }
    improved
}

#[inline]
pub fn apply_insert(seq: &mut Vec<usize>, from: usize, to_after_removal: usize) -> usize {
    let len = seq.len();
    if len == 0 || from >= len { return from.min(len.saturating_sub(1)); }
    let t = to_after_removal.min(len - 1);
    if t > from {
        seq[from..=t].rotate_left(1);
    } else if t < from {
        seq[t..=from].rotate_right(1);
    }
    t
}

#[inline]
pub fn apply_swap(seq: &mut [usize], i: usize) -> bool {
    if i + 1 >= seq.len() { return false; } seq.swap(i, i + 1); true
}

#[inline]
pub fn find_insert_pos_by_start(seq: &[usize], start: &[u32], desired_start: u32) -> usize {
    let mut lo = 0usize;
    let mut hi = seq.len();
    while lo < hi {
        let mid = (lo + hi) >> 1;
        if start[seq[mid]] < desired_start {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo
}

#[inline]
pub fn apply_reroute(ds: &mut DisjSchedule, m_from: usize, idx_from: usize, m_to: usize, idx_to: usize, new_pt: u32) -> Option<(usize, u32, usize)> {
    if m_from >= ds.num_machines || m_to >= ds.num_machines || idx_from >= ds.machine_seq[m_from].len() { return None; }
    let node = ds.machine_seq[m_from].remove(idx_from); let old_pt = ds.node_pt[node];
    ds.node_machine[node] = m_to; ds.node_pt[node] = new_pt;
    let ins = idx_to.min(ds.machine_seq[m_to].len()); ds.machine_seq[m_to].insert(ins, node);
    Some((node, old_pt, ins))
}

#[inline]
pub fn undo_reroute(ds: &mut DisjSchedule, m_from: usize, idx_from: usize, m_to: usize, ins_idx: usize, node: usize, old_pt: u32) -> bool {
    if m_from >= ds.num_machines || m_to >= ds.num_machines || ins_idx >= ds.machine_seq[m_to].len() { return false; }
    let x = ds.machine_seq[m_to].remove(ins_idx);
    if x != node { let len_now = ds.machine_seq[m_to].len(); ds.machine_seq[m_to].insert(ins_idx.min(len_now), x); return false; }
    let ins_from = idx_from.min(ds.machine_seq[m_from].len());
    ds.machine_seq[m_from].insert(ins_from, node);
    ds.node_machine[node] = m_from; ds.node_pt[node] = old_pt; true
}

#[inline]
pub fn push_top_k_move(top: &mut Vec<MoveCand>, c: MoveCand, k: usize) {
    if k == 0 { return; }
    let mut pos = top.len(); while pos > 0 && top[pos-1].score < c.score { pos -= 1; }
    if pos >= k { return; } top.insert(pos, c); if top.len() > k { top.pop(); }
}

pub fn best_two_by_pt(op: &OpInfo) -> [(usize, u32); 2] {
    let mut r = [(NONE_USIZE, INF); 2];
    for &(m, pt) in &op.machines {
        if pt < r[0].1 { r[1] = r[0]; r[0] = (m, pt); }
        else if pt < r[1].1 { r[1] = (m, pt); }
    }
    r
}

pub fn job_bias_from_solution(pre: &Pre, sol: &Solution) -> Result<Vec<f64>> {
    let num_jobs = pre.job_ops_len.len();
    let mut completion = vec![0u32; num_jobs];
    let mut makespan = 0u32;

    for job in 0..num_jobs {
        let product = pre.job_products[job];
        let mut end_j = 0u32;
        for (op_idx, &(m, st)) in sol.job_schedule[job].iter().enumerate() {
            let op = &pre.product_ops[product][op_idx];
            let pt = pt_from_op(op, m).ok_or_else(|| anyhow!("Missing pt in bias calc"))?;
            end_j = end_j.max(st.saturating_add(pt));
        }
        completion[job] = end_j;
        makespan = makespan.max(end_j);
    }

    let denom = (makespan as f64).max(1.0);
    let exp = 3.0 + 1.2 * pre.high_flex + 0.6 * pre.jobshopness;
    Ok(completion.into_iter().map(|c| ((c as f64) / denom).powf(exp).clamp(0.0, 1.0)).collect())
}

pub fn machine_penalty_from_solution(pre: &Pre, sol: &Solution, num_machines: usize) -> Result<Vec<f64>> {
    let num_jobs = pre.job_ops_len.len();
    let mut m_end = vec![0u32; num_machines];
    let mut m_sum = vec![0u64; num_machines];
    let mut makespan = 0u32;

    for job in 0..num_jobs {
        let product = pre.job_products[job];
        for (op_idx, &(m, st)) in sol.job_schedule[job].iter().enumerate() {
            let op = &pre.product_ops[product][op_idx];
            let pt = pt_from_op(op, m).ok_or_else(|| anyhow!("Missing pt in machine penalty"))?;
            let end = st.saturating_add(pt);
            if end > m_end[m] { m_end[m] = end; }
            m_sum[m] = m_sum[m].saturating_add(pt as u64);
            makespan = makespan.max(end);
        }
    }

    let mk = (makespan as f64).max(1.0);
    let total: u64 = m_sum.iter().copied().sum();
    let avg = ((total as f64) / (num_machines as f64).max(1.0)).max(1.0);

    let use_load = pre.high_flex > 0.35 || pre.jobshopness > 0.45;
    let w_load = if use_load {
        (0.20 + 0.30 * pre.high_flex + 0.12 * pre.jobshopness).clamp(0.18, 0.58)
    } else {
        0.0
    };
    let w_end = 1.0 - w_load;
    let exp = 2.0 + 1.2 * pre.high_flex + 0.55 * pre.jobshopness;

    let mut mp = vec![0.0f64; num_machines];
    for m in 0..num_machines {
        let endn = (m_end[m] as f64 / mk).clamp(0.0, 1.0);
        let loadr = ((m_sum[m] as f64) / avg).max(0.0);
        let loadn = (loadr / (loadr + 1.0)).clamp(0.0, 1.0);
        let mix = (w_end * endn + w_load * loadn).clamp(0.0, 1.0);
        mp[m] = mix.powf(exp).clamp(0.0, 1.0);
    }
    Ok(mp)
}

pub fn route_pref_from_solution_lite(pre: &Pre, sol: &Solution, challenge: &Challenge) -> Result<RoutePrefLite> {
    let nm = challenge.num_machines;
    let np = challenge.product_processing_times.len();

    let mut counts: Vec<Vec<u16>> = Vec::with_capacity(np);
    let mut ops_len: Vec<usize> = Vec::with_capacity(np);
    for p in 0..np {
        let ol = challenge.product_processing_times[p].len();
        ops_len.push(ol);
        counts.push(vec![0u16; ol.saturating_mul(nm)]);
    }

    for job in 0..challenge.num_jobs {
        let product = pre.job_products[job];
        let ol = ops_len[product];
        for (op_idx, &(m, _st)) in sol.job_schedule[job].iter().enumerate() {
            if op_idx >= ol || m >= nm { continue; }
            let idx = op_idx * nm + m;
            counts[product][idx] = counts[product][idx].saturating_add(1);
        }
    }

    let mut rp: RoutePrefLite = Vec::with_capacity(np);
    for p in 0..np {
        let ol = ops_len[p];
        let denom_u32 = (challenge.jobs_per_product[p].max(1) as u32).max(1);
        let mut v: Vec<OpRoute> = Vec::with_capacity(ol);

        for op_idx in 0..ol {
            let base = op_idx * nm;
            let mut best_m = 0usize;
            let mut best_c = 0u16;
            let mut second_m = 0usize;
            let mut second_c = 0u16;

            for m in 0..nm {
                let c = counts[p][base + m];
                if c > best_c {
                    second_c = best_c; second_m = best_m;
                    best_c = c; best_m = m;
                } else if c > second_c && m != best_m {
                    second_c = c; second_m = m;
                }
            }

            let best_w = (((best_c as u32).saturating_mul(255)).saturating_add(denom_u32 / 2) / denom_u32).min(255) as u8;
            let second_w = (((second_c as u32).saturating_mul(255)).saturating_add(denom_u32 / 2) / denom_u32).min(255) as u8;

            v.push(OpRoute { best_m: best_m as u16, best_w, second_m: second_m as u16, second_w });
        }

        rp.push(v);
    }

    Ok(rp)
}

pub fn push_top_solutions(top: &mut Vec<(Solution, u32)>, sol: &Solution, mk: u32, cap: usize) {
    let pos = top.binary_search_by_key(&mk, |(_, m)| *m).unwrap_or_else(|e| e);
    top.insert(pos, (sol.clone(), mk));
    if top.len() > cap { top.truncate(cap); }
}

pub fn neh_reentrant_flow_solution(pre: &Pre, num_jobs: usize, num_machines: usize) -> Result<(Solution, u32)> {
    let route = pre.flow_route.as_ref().ok_or_else(|| anyhow!("No flow route"))?;
    let pt = pre.flow_pt_by_job.as_ref().ok_or_else(|| anyhow!("No flow pt"))?;
    let ops = route.len(); if ops == 0 || pt.len() != num_jobs { return Err(anyhow!("Invalid flow data")); }
    let mut jobs: Vec<usize> = (0..num_jobs).collect();
    jobs.sort_unstable_by(|&a, &b| { let sa: u32 = pt[a].iter().copied().sum(); let sb: u32 = pt[b].iter().copied().sum(); sb.cmp(&sa).then_with(|| a.cmp(&b)) });
    let mut seq: Vec<usize> = Vec::with_capacity(num_jobs); let mut mready = vec![0u32; num_machines];
    for &j in &jobs {
        if seq.is_empty() { seq.push(j); continue; }
        let mut best_mk = u32::MAX; let mut best_pos = 0usize; let mut tmp = seq.clone();
        for pos in 0..=seq.len() {
            tmp.clear(); tmp.extend_from_slice(&seq[..pos]); tmp.push(j); tmp.extend_from_slice(&seq[pos..]);
            let mk = reentrant_makespan_local(&tmp, route, pt, &mut mready);
            if mk < best_mk { best_mk = mk; best_pos = pos; }
        }
        seq.insert(best_pos, j);
    }
    let mk = reentrant_makespan_local(&seq, route, pt, &mut mready);
    let sol = build_perm_solution_from_seq_local(&seq, route, pt, num_jobs, num_machines);
    Ok((sol, mk))
}

fn reentrant_makespan_local(seq: &[usize], route: &[usize], pt: &[Vec<u32>], mready: &mut [u32]) -> u32 {
    mready.fill(0); let mut mk = 0u32;
    for &j in seq { let row = &pt[j]; let mut prev = 0u32; for (op_idx, &m) in route.iter().enumerate() { let p = row[op_idx]; let st = prev.max(mready[m]); let end = st.saturating_add(p); mready[m] = end; prev = end; } if prev > mk { mk = prev; } }
    mk
}

fn build_perm_solution_from_seq_local(seq: &[usize], route: &[usize], pt: &[Vec<u32>], num_jobs: usize, num_machines: usize) -> Solution {
    let ops = route.len(); let mut job_schedule: Vec<Vec<(usize, u32)>> = vec![Vec::with_capacity(ops); num_jobs]; let mut machine_ready = vec![0u32; num_machines];
    for &j in seq {
        if j >= num_jobs { continue; } let row = &pt[j]; let mut prev_end = 0u32;
        for (op_idx, &m) in route.iter().enumerate() {
            if op_idx >= row.len() || m >= num_machines { break; }
            let p = row[op_idx]; let st = prev_end.max(machine_ready[m]); job_schedule[j].push((m, st)); let end = st.saturating_add(p); machine_ready[m] = end; prev_end = end;
        }
    }
    Solution { job_schedule }
}

#[inline]
pub fn best_second_and_counts(time: u32, machine_avail: &[u32], op: &OpInfo) -> (u32, u32, usize, usize) {
    let mut best = INF; let mut second = INF; let mut cnt_best = 0usize; let mut cnt_best_idle = 0usize;
    for &(m, pt) in &op.machines {
        let end = time.max(machine_avail[m]).saturating_add(pt);
        if end < best { second = best; best = end; cnt_best = 1; cnt_best_idle = if machine_avail[m] <= time { 1 } else { 0 }; }
        else if end == best { cnt_best += 1; if machine_avail[m] <= time { cnt_best_idle += 1; } }
        else if end < second { second = end; }
    }
    if cnt_best > 1 { second = best; }
    (best, second, cnt_best.max(1), cnt_best_idle)
}

#[inline]
pub fn push_top_k(top: &mut Vec<Cand>, c: Cand, k: usize) {
    if k == 0 { return; }
    let mut pos = top.len(); while pos > 0 && top[pos-1].score < c.score { pos -= 1; }
    if pos >= k { return; } top.insert(pos, c); if top.len() > k { top.pop(); }
}

#[inline]
pub fn push_top_k_raw(top: &mut Vec<RawCand>, c: RawCand, k: usize) {
    if k == 0 { return; }
    let mut pos = top.len(); while pos > 0 && top[pos-1].base_score < c.base_score { pos -= 1; }
    if pos >= k { return; } top.insert(pos, c); if top.len() > k { top.pop(); }
}

#[inline]
pub fn choose_from_top_weighted(rng: &mut SmallRng, top: &[Cand]) -> Cand {
    if top.len() <= 1 { return top[0]; }
    let min_s = top.last().unwrap().score; let n = top.len().min(8);
    let mut w = [0.0f64; 8]; let mut sum = 0.0f64;
    for i in 0..n { let d = (top[i].score - min_s) + 1e-9; let wi = d * d; w[i] = wi; sum += wi; }
    if !(sum > 0.0) { return top[rng.gen_range(0..top.len())]; }
    let mut r = rng.gen::<f64>() * sum;
    for i in 0..n { r -= w[i]; if r <= 0.0 { return top[i]; } }
    top[n - 1]
}

pub fn checked_makespan(challenge: &Challenge, solution: &Solution) -> Result<u32> {
    if solution.job_schedule.len() != challenge.num_jobs {
        return Err(anyhow!("invalid job count"));
    }
    let n_machines = challenge.num_machines;
    let mut rows: Vec<Vec<Vec<u32>>> = Vec::with_capacity(challenge.product_processing_times.len());
    for ops in &challenge.product_processing_times {
        let mut prod = Vec::with_capacity(ops.len());
        for op in ops {
            let mut row = vec![u32::MAX; n_machines];
            for (&m, &pt) in op.iter() {
                if m < n_machines {
                    row[m] = pt;
                }
            }
            prod.push(row);
        }
        rows.push(prod);
    }
    let mut machine_usage: Vec<Vec<(u32, u32)>> = vec![Vec::new(); n_machines];
    let mut makespan = 0u32;
    let mut job = 0usize;
    for (product, &num_jobs) in challenge.jobs_per_product.iter().enumerate() {
        for _ in 0..num_jobs {
            let schedule = &solution.job_schedule[job];
            let processing = &rows[product];
            if schedule.len() != processing.len() {
                return Err(anyhow!("invalid operation count"));
            }
            let mut min_start = 0u32;
            for (op_idx, &(machine, start_time)) in schedule.iter().enumerate() {
                if machine >= n_machines || start_time < min_start {
                    return Err(anyhow!("invalid schedule"));
                }
                let pt = processing[op_idx][machine];
                if pt == u32::MAX {
                    return Err(anyhow!("ineligible machine"));
                }
                let finish = start_time + pt;
                machine_usage[machine].push((start_time, finish));
                min_start = finish;
            }
            if min_start > makespan {
                makespan = min_start;
            }
            job += 1;
        }
    }
    if job != challenge.num_jobs {
        return Err(anyhow!("invalid product expansion"));
    }
    for usage in &mut machine_usage {
        usage.sort_by_key(|&(start, _)| start);
        for i in 1..usage.len() {
            if usage[i].0 < usage[i - 1].1 {
                return Err(anyhow!("machine overlap"));
            }
        }
    }
    Ok(makespan)
}
}
mod job_shop {
use anyhow::{anyhow, Result};
use rand::{rngs::SmallRng, Rng, SeedableRng};

use tig_challenges::job_scheduling::*;
use super::types::*;
use super::infra_shared::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Rule {
    Adaptive, BnHeavy, EndTight, CriticalPath, MostWork, LeastFlex, Regret, ShortestProc, FlexBalance,
}

#[inline]
fn slack_urgency_js(pre: &Pre, target_mk: Option<u32>, time: u32, product: usize, op_idx: usize) -> f64 {
    let Some(tgt) = target_mk else { return 0.0 };
    let lb = (time as u64).saturating_add(pre.product_suf_min[product][op_idx] as u64);
    let slack = (tgt as i64) - (lb as i64);
    let scale = (0.70 * pre.avg_op_min).max(1.0);
    let pos = (slack.max(0) as f64) / scale; let neg = ((-slack).max(0) as f64) / scale;
    (1.0 / (1.0 + pos)).clamp(0.0, 1.0) + (0.35 * neg).min(3.0)
}

#[inline]
fn route_pref_bonus_js(rp: Option<&RoutePrefLite>, product: usize, op_idx: usize, machine: usize) -> f64 {    
    let Some(rp) = rp else { return 0.0 };
    if product >= rp.len() || op_idx >= rp[product].len() { return 0.0; }
    let r = rp[product][op_idx]; let mu = machine as u16;
    if mu == r.best_m { (r.best_w as f64) / 255.0 } else if mu == r.second_m { (r.second_w as f64) / 255.0 } else { 0.0 }
}

#[inline(always)]
fn progress_mode_js(progress: f64) -> u8 {
    if progress < 0.34 { 0 } else if progress < 0.72 { 1 } else { 2 }
}

#[inline(always)]
fn js_cached_scar_n(pre: &Pre, machine: usize) -> f64 {
    pre.machine_scarcity.get(machine).copied().unwrap_or(0.0) / pre.avg_machine_scarcity.max(1e-9)
}

#[inline(always)]
fn js_cached_pop(pre: &Pre, machine: usize) -> f64 {
    pre.machine_best_pop.get(machine).copied().unwrap_or(0.0)
}

#[inline(always)]
fn js_cached_penalty(_machine: usize, machine_penalty: f64) -> f64 {
    machine_penalty.clamp(0.0, 1.0)
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn score_candidate_critical_path(
    pre: &Pre, job: usize, product: usize, op_idx: usize,
    ops_rem: usize, op: &OpInfo, machine: usize, _pt: u32, time: u32,
    target_mk: Option<u32>, best_end: u32, second_end: u32, best_cnt_total: usize,
    progress: f64, job_bias: f64, _machine_penalty: f64, _dynamic_load: f64,
    route_pref: Option<&RoutePrefLite>, route_w: f64, jitter: f64,
) -> f64 {
    let rem_min = pre.product_suf_min[product][op_idx] as f64;
    let flex_f = (op.flex as f64).max(1.0); let flex_inv = 1.0 / flex_f;
    let rem_min_n = rem_min / pre.horizon.max(1.0); let ops_n = (ops_rem as f64) / (pre.max_ops as f64).max(1.0);
    let end_n = (best_end as f64) / pre.time_scale.max(1.0);
    let regret = if second_end >= INF { pre.avg_op_min * 2.6 } else { (second_end - best_end) as f64 };
    let reg_n = (regret / pre.avg_op_min.max(1.0)).clamp(0.0, 6.0);
    let scarcity_urg = 1.0 / (best_cnt_total as f64).max(1.0);
    let density_n = ((rem_min / (ops_rem as f64).max(1.0)) / pre.avg_op_min.max(1.0)).clamp(0.0, 4.0);
    let next_min = pre.product_next_min[product][op_idx] as f64; let next_min_n = next_min / pre.horizon.max(1.0);
    let next_flex_inv = pre.product_next_flex_inv[product][op_idx];
    let p2 = progress * progress; let next_w_base = 0.12 + p2 * 0.28;
    let next_term_raw = (0.55*next_min_n + 0.45*next_flex_inv) * (1.0 + 0.30*density_n*pre.high_flex);
    let flow_term = pre.flow_w * pre.job_flow_pref[job] * (0.65 + 0.70*(1.0-progress));
    let slack_u = slack_urgency_js(pre, target_mk, time, product, op_idx);
    let slack_w = pre.slack_base * (0.25 + 0.75*progress); let slack_reg_boost = 1.0 + 0.40*reg_n*progress;
    let pop_pen = if pre.chaotic_like && op.flex >= 2 { let pop = js_cached_pop(pre, machine); (0.07+0.15*(1.0-progress)).clamp(0.05,0.24)*pop*pre.flex_factor } else { 0.0 };
    let route_term = if route_w > 0.0 && op.flex >= 2 {
        let route_gain = (0.70 + 0.80*(1.0-progress)).clamp(0.70, 1.40);
        route_w*route_gain*route_pref_bonus_js(route_pref, product, op_idx, machine)
    } else { 0.0 };
    let next_term = next_w_base*0.30*next_term_raw; let slack_term = slack_w*slack_u*slack_reg_boost;
    (1.03*rem_min_n)+(0.10*ops_n)+(0.24*scarcity_urg)+(0.20*pre.flex_factor)*flex_inv+next_term+0.10*slack_term-(0.70*end_n)-pop_pen+(0.45*job_bias)+flow_term+route_term+jitter
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn score_candidate_most_work(
    pre: &Pre, job: usize, product: usize, op_idx: usize,
    ops_rem: usize, op: &OpInfo, machine: usize, _pt: u32, _time: u32,
    _target_mk: Option<u32>, best_end: u32, _second_end: u32, best_cnt_total: usize,
    progress: f64, job_bias: f64, _machine_penalty: f64, _dynamic_load: f64,
    route_pref: Option<&RoutePrefLite>, route_w: f64, jitter: f64,
) -> f64 {
    let rem_min = pre.product_suf_min[product][op_idx] as f64;
    let rem_avg = pre.product_suf_avg[product][op_idx];
    let flex_f = (op.flex as f64).max(1.0); let flex_inv = 1.0 / flex_f;
    let rem_avg_n = rem_avg / pre.max_job_avg_work.max(1e-9); let ops_n = (ops_rem as f64) / (pre.max_ops as f64).max(1.0);
    let end_n = (best_end as f64) / pre.time_scale.max(1.0);
    let scarcity_urg = 1.0 / (best_cnt_total as f64).max(1.0);
    let density_n = ((rem_min / (ops_rem as f64).max(1.0)) / pre.avg_op_min.max(1.0)).clamp(0.0, 4.0);
    let next_min = pre.product_next_min[product][op_idx] as f64; let next_min_n = next_min / pre.horizon.max(1.0);
    let next_flex_inv = pre.product_next_flex_inv[product][op_idx];
    let p2 = progress * progress; let next_w_base = 0.12 + p2 * 0.28;
    let next_term_raw = (0.55*next_min_n + 0.45*next_flex_inv) * (1.0 + 0.30*density_n*pre.high_flex);
    let flow_term = pre.flow_w * pre.job_flow_pref[job] * (0.65 + 0.70*(1.0-progress));
    let pop_pen = if pre.chaotic_like && op.flex >= 2 { let pop = js_cached_pop(pre, machine); (0.07+0.15*(1.0-progress)).clamp(0.05,0.24)*pop*pre.flex_factor } else { 0.0 };
    let route_term = if route_w > 0.0 && op.flex >= 2 {
        let route_gain = (0.70 + 0.80*(1.0-progress)).clamp(0.70, 1.40);
        route_w*route_gain*route_pref_bonus_js(route_pref, product, op_idx, machine)
    } else { 0.0 };
    let next_term = next_w_base*0.25*next_term_raw;
    (1.00*rem_avg_n)+(0.12*ops_n)+(0.18*scarcity_urg)+(0.15*pre.flex_factor)*flex_inv+next_term-(0.62*end_n)-pop_pen+(0.45*job_bias)+flow_term+route_term+jitter
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn score_candidate_least_flex(
    pre: &Pre, job: usize, product: usize, op_idx: usize,
    ops_rem: usize, op: &OpInfo, machine: usize, _pt: u32, _time: u32,
    _target_mk: Option<u32>, best_end: u32, _second_end: u32, best_cnt_total: usize,
    progress: f64, job_bias: f64, _machine_penalty: f64, _dynamic_load: f64,
    route_pref: Option<&RoutePrefLite>, route_w: f64, jitter: f64,
) -> f64 {
    let rem_min = pre.product_suf_min[product][op_idx] as f64;
    let flex_f = (op.flex as f64).max(1.0); let flex_inv = 1.0 / flex_f;
    let rem_min_n = rem_min / pre.horizon.max(1.0);
    let end_n = (best_end as f64) / pre.time_scale.max(1.0);
    let scarcity_urg = 1.0 / (best_cnt_total as f64).max(1.0);
    let density_n = ((rem_min / (ops_rem as f64).max(1.0)) / pre.avg_op_min.max(1.0)).clamp(0.0, 4.0);
    let next_min = pre.product_next_min[product][op_idx] as f64; let next_min_n = next_min / pre.horizon.max(1.0);
    let next_flex_inv = pre.product_next_flex_inv[product][op_idx];
    let p2 = progress * progress; let next_w_base = 0.12 + p2 * 0.28;
    let next_term_raw = (0.55*next_min_n + 0.45*next_flex_inv) * (1.0 + 0.30*density_n*pre.high_flex);
    let flow_term = pre.flow_w * pre.job_flow_pref[job] * (0.65 + 0.70*(1.0-progress));
    let pop_pen = if pre.chaotic_like && op.flex >= 2 { let pop = js_cached_pop(pre, machine); (0.07+0.15*(1.0-progress)).clamp(0.05,0.24)*pop*pre.flex_factor } else { 0.0 };
    let route_term = if route_w > 0.0 && op.flex >= 2 {
        let route_gain = (0.70 + 0.80*(1.0-progress)).clamp(0.70, 1.40);
        route_w*route_gain*route_pref_bonus_js(route_pref, product, op_idx, machine)
    } else { 0.0 };
    let next_term = next_w_base*0.20*next_term_raw;
    (1.00*flex_inv)+(0.28*rem_min_n)+(0.22*scarcity_urg)+next_term-(0.55*end_n)-pop_pen+(0.35*job_bias)+flow_term+route_term+jitter
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn score_candidate_shortest_proc(
    pre: &Pre, job: usize, product: usize, op_idx: usize,
    ops_rem: usize, op: &OpInfo, machine: usize, pt: u32, _time: u32,
    _target_mk: Option<u32>, best_end: u32, _second_end: u32, best_cnt_total: usize,
    progress: f64, job_bias: f64, _machine_penalty: f64, _dynamic_load: f64,
    route_pref: Option<&RoutePrefLite>, route_w: f64, jitter: f64,
) -> f64 {
    let rem_min = pre.product_suf_min[product][op_idx] as f64;
    let rem_min_n = rem_min / pre.horizon.max(1.0);
    let end_n = (best_end as f64) / pre.time_scale.max(1.0); let proc_n = (pt as f64) / pre.avg_op_min.max(1.0);
    let scarcity_urg = 1.0 / (best_cnt_total as f64).max(1.0);
    let density_n = ((rem_min / (ops_rem as f64).max(1.0)) / pre.avg_op_min.max(1.0)).clamp(0.0, 4.0);
    let next_min = pre.product_next_min[product][op_idx] as f64; let next_min_n = next_min / pre.horizon.max(1.0);
    let next_flex_inv = pre.product_next_flex_inv[product][op_idx];
    let p2 = progress * progress; let next_w_base = 0.12 + p2 * 0.28;
    let next_term_raw = (0.55*next_min_n + 0.45*next_flex_inv) * (1.0 + 0.30*density_n*pre.high_flex);
    let flow_term = pre.flow_w * pre.job_flow_pref[job] * (0.65 + 0.70*(1.0-progress));
    let pop_pen = if pre.chaotic_like && op.flex >= 2 { let pop = js_cached_pop(pre, machine); (0.07+0.15*(1.0-progress)).clamp(0.05,0.24)*pop*pre.flex_factor } else { 0.0 };
    let route_term = if route_w > 0.0 && op.flex >= 2 {
        let route_gain = (0.70 + 0.80*(1.0-progress)).clamp(0.70, 1.40);
        route_w*route_gain*route_pref_bonus_js(route_pref, product, op_idx, machine)
    } else { 0.0 };
    let next_term = next_w_base*0.20*next_term_raw;
    (-1.00*proc_n)+(0.25*rem_min_n)+(0.12*scarcity_urg)+next_term-(0.20*end_n)-pop_pen+(0.25*job_bias)+flow_term+route_term+jitter
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn score_candidate_regret(
    pre: &Pre, job: usize, product: usize, op_idx: usize,
    ops_rem: usize, op: &OpInfo, machine: usize, _pt: u32, _time: u32,
    _target_mk: Option<u32>, best_end: u32, second_end: u32, best_cnt_total: usize,
    progress: f64, job_bias: f64, _machine_penalty: f64, _dynamic_load: f64,
    route_pref: Option<&RoutePrefLite>, route_w: f64, jitter: f64,
) -> f64 {
    let rem_min = pre.product_suf_min[product][op_idx] as f64;
    let rem_min_n = rem_min / pre.horizon.max(1.0);
    let end_n = (best_end as f64) / pre.time_scale.max(1.0);
    let regret = if second_end >= INF { pre.avg_op_min * 2.6 } else { (second_end - best_end) as f64 };
    let reg_n = (regret / pre.avg_op_min.max(1.0)).clamp(0.0, 6.0);
    let scarcity_urg = 1.0 / (best_cnt_total as f64).max(1.0);
    let density_n = ((rem_min / (ops_rem as f64).max(1.0)) / pre.avg_op_min.max(1.0)).clamp(0.0, 4.0);
    let next_min = pre.product_next_min[product][op_idx] as f64; let next_min_n = next_min / pre.horizon.max(1.0);
    let next_flex_inv = pre.product_next_flex_inv[product][op_idx];
    let p2 = progress * progress; let next_w_base = 0.12 + p2 * 0.28;
    let next_term_raw = (0.55*next_min_n + 0.45*next_flex_inv) * (1.0 + 0.30*density_n*pre.high_flex);
    let flow_term = pre.flow_w * pre.job_flow_pref[job] * (0.65 + 0.70*(1.0-progress));
    let pop_pen = if pre.chaotic_like && op.flex >= 2 { let pop = js_cached_pop(pre, machine); (0.07+0.15*(1.0-progress)).clamp(0.05,0.24)*pop*pre.flex_factor } else { 0.0 };
    let route_term = if route_w > 0.0 && op.flex >= 2 {
        let route_gain = (0.70 + 0.80*(1.0-progress)).clamp(0.70, 1.40);
        route_w*route_gain*route_pref_bonus_js(route_pref, product, op_idx, machine)
    } else { 0.0 };
    let next_term = next_w_base*0.25*next_term_raw;
    (1.05*reg_n)+(0.55*rem_min_n)+(0.22*scarcity_urg)+next_term-(0.68*end_n)-pop_pen+(0.35*job_bias)+flow_term+route_term+jitter
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn score_candidate_end_tight(
    pre: &Pre, job: usize, product: usize, op_idx: usize,
    ops_rem: usize, op: &OpInfo, machine: usize, pt: u32, time: u32,
    target_mk: Option<u32>, best_end: u32, second_end: u32, best_cnt_total: usize,
    progress: f64, job_bias: f64, machine_penalty: f64, _dynamic_load: f64,
    route_pref: Option<&RoutePrefLite>, route_w: f64, jitter: f64,
) -> f64 {
    let rem_min = pre.product_suf_min[product][op_idx] as f64;
    let rem_avg = pre.product_suf_avg[product][op_idx];
    let flex_f = (op.flex as f64).max(1.0); let flex_inv = 1.0 / flex_f;
    let rem_min_n = rem_min / pre.horizon.max(1.0); let rem_avg_n = rem_avg / pre.max_job_avg_work.max(1e-9);
    let ops_n = (ops_rem as f64) / (pre.max_ops as f64).max(1.0);
    let scar_n = js_cached_scar_n(pre, machine);
    let end_n = (best_end as f64) / pre.time_scale.max(1.0); let proc_n = (pt as f64) / pre.avg_op_min.max(1.0);
    let regret = if second_end >= INF { pre.avg_op_min * 2.6 } else { (second_end - best_end) as f64 };
    let reg_n = (regret / pre.avg_op_min.max(1.0)).clamp(0.0, 6.0);
    let scarcity_urg = 1.0 / (best_cnt_total as f64).max(1.0);
    let density_n = ((rem_min / (ops_rem as f64).max(1.0)) / pre.avg_op_min.max(1.0)).clamp(0.0, 4.0);
    let next_min = pre.product_next_min[product][op_idx] as f64; let next_min_n = next_min / pre.horizon.max(1.0);
    let next_flex_inv = pre.product_next_flex_inv[product][op_idx];
    let next_term_raw = (0.55*next_min_n + 0.45*next_flex_inv) * (1.0 + 0.30*density_n*pre.high_flex);
    let js = pre.jobshopness;
    let avg_flex_inv = 1.0 / pre.flex_avg.max(1.0); let scarce_match = scar_n * (flex_inv - avg_flex_inv);
    let mpen = js_cached_penalty(machine, machine_penalty); let mpen_gain = 1.0 + 0.85*pre.high_flex;
    let phase = progress_mode_js(progress);
    let (cp_w, phase_reg_w, next_w, end_w, flow_gain, slack_w, proc_w, flex_w, scarce_w, scarcity_w, mpen_w) = match phase {
        0 => (
            1.00 + 0.18*js,
            0.32 + 0.28*js,
            0.17*(0.80 + 0.40*js),
            0.92 + 0.08*pre.high_flex,
            1.24,
            0.0,
            0.18,
            0.24*pre.flex_factor,
            0.10*pre.flex_factor,
            0.14,
            (0.08 + 0.20*pre.high_flex)*pre.flex_factor,
        ),
        1 => (
            1.15 + 0.30*js,
            0.50 + 0.40*js,
            0.24*(0.90 + 0.50*js),
            1.18 + 0.15*pre.high_flex,
            0.96,
            pre.slack_base*(0.40 + 0.30*js),
            0.20,
            0.30*pre.flex_factor,
            0.18*pre.flex_factor,
            0.18,
            (0.10 + 0.34*pre.high_flex)*pre.flex_factor,
        ),
        _ => (
            1.30 + 0.32*js,
            0.72 + 0.42*js,
            0.18*(0.70 + 0.45*js),
            1.58 + 0.22*pre.high_flex,
            0.72,
            pre.slack_base*(0.92 + 0.34*js),
            0.24,
            0.34*pre.flex_factor,
            0.22*pre.flex_factor,
            0.20,
            (0.12 + 0.46*pre.high_flex)*pre.flex_factor,
        ),
    };
    let flow_term = pre.flow_w * pre.job_flow_pref[job] * flow_gain;
    let slack_term = if slack_w > 0.0 {
        let slack_u = slack_urgency_js(pre, target_mk, time, product, op_idx);
        let slack_reg_boost = 1.0 + if phase == 2 { 0.50 } else { 0.30 } * reg_n;
        slack_w * slack_u * slack_reg_boost
    } else { 0.0 };
    let pop_pen = if pre.chaotic_like && op.flex >= 2 {
        let pop = js_cached_pop(pre, machine);
        let ppw = match phase { 0 => 0.20, 1 => 0.14, _ => 0.08 };
        ppw * pop * pre.flex_factor
    } else { 0.0 };
    let route_term = if route_w > 0.0 && op.flex >= 2 {
        let route_gain = match phase { 0 => 1.24, 1 => 0.98, _ => 0.74 };
        route_w*route_gain*route_pref_bonus_js(route_pref, product, op_idx, machine)
    } else { 0.0 };
    let next_term = next_w * next_term_raw;
    (cp_w*rem_min_n)+0.12*rem_avg_n+0.08*ops_n+scarcity_w*scarcity_urg+flex_w*flex_inv+scarce_w*scarce_match+(phase_reg_w*pre.flex_factor)*reg_n+next_term+slack_term-end_w*end_n-proc_w*proc_n-pop_pen-(mpen_gain*mpen_w)*mpen+0.55*job_bias+flow_term+route_term+jitter
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn score_candidate_bn_heavy(
    pre: &Pre, job: usize, product: usize, op_idx: usize,
    ops_rem: usize, op: &OpInfo, machine: usize, pt: u32, time: u32,
    target_mk: Option<u32>, best_end: u32, second_end: u32, best_cnt_total: usize,
    progress: f64, job_bias: f64, machine_penalty: f64, dynamic_load: f64,
    route_pref: Option<&RoutePrefLite>, route_w: f64, jitter: f64,
) -> f64 {
    let rem_min = pre.product_suf_min[product][op_idx] as f64;
    let rem_avg = pre.product_suf_avg[product][op_idx];
    let rem_bn = pre.product_suf_bn[product][op_idx];
    let flex_f = (op.flex as f64).max(1.0); let flex_inv = 1.0 / flex_f;
    let rem_min_n = rem_min / pre.horizon.max(1.0); let rem_avg_n = rem_avg / pre.max_job_avg_work.max(1e-9);
    let bn_n = rem_bn / pre.max_job_bn.max(1e-9); let ops_n = (ops_rem as f64) / (pre.max_ops as f64).max(1.0);
    let load_n = dynamic_load / pre.avg_machine_load.max(1e-9); let scar_n = js_cached_scar_n(pre, machine);
    let end_n = (best_end as f64) / pre.time_scale.max(1.0); let proc_n = (pt as f64) / pre.avg_op_min.max(1.0);
    let regret = if second_end >= INF { pre.avg_op_min * 2.6 } else { (second_end - best_end) as f64 };
    let reg_n = (regret / pre.avg_op_min.max(1.0)).clamp(0.0, 6.0);
    let scarcity_urg = 1.0 / (best_cnt_total as f64).max(1.0);
    let density_n = ((rem_min / (ops_rem as f64).max(1.0)) / pre.avg_op_min.max(1.0)).clamp(0.0, 4.0);
    let next_min = pre.product_next_min[product][op_idx] as f64; let next_min_n = next_min / pre.horizon.max(1.0);
    let next_flex_inv = pre.product_next_flex_inv[product][op_idx];
    let next_term_raw = (0.55*next_min_n + 0.45*next_flex_inv) * (1.0 + 0.30*density_n*pre.high_flex);
    let js = pre.jobshopness;
    let avg_flex_inv = 1.0 / pre.flex_avg.max(1.0); let scarce_match = scar_n * (flex_inv - avg_flex_inv);
    let mpen = js_cached_penalty(machine, machine_penalty); let mpen_gain = 1.0 + 0.85*pre.high_flex;
    let phase = progress_mode_js(progress);
    let (bn_w, end_w, phase_reg_w, load_w, density_w, next_w, flow_gain, slack_w, proc_w, mpen_w, scarcity_w) = match phase {
        0 => (
            (0.44 + 0.26*js)*pre.bn_focus,
            0.58,
            0.28 + 0.18*js,
            if pre.hi_flex { -0.45 } else { 0.65 + 0.18*js } * pre.flex_factor,
            0.12,
            0.16*(0.70 + 0.50*js),
            1.26,
            0.0,
            0.16,
            (0.08 + 0.16*js)*pre.flex_factor*(0.95 + 0.45*pre.high_flex),
            0.16,
        ),
        1 => (
            (0.88 + 0.55*js)*pre.bn_focus,
            0.82,
            0.60 + 0.25*js,
            if pre.hi_flex { -0.28 } else { 0.55 + 0.24*js } * pre.flex_factor,
            0.22,
            0.23*(0.70 + 0.65*js),
            0.98,
            0.0,
            0.18,
            (0.12 + 0.30*js)*pre.flex_factor*(0.95 + 0.65*pre.high_flex),
            0.18,
        ),
        _ => (
            (0.60 + 0.30*js)*pre.bn_focus,
            1.10,
            0.70 + 0.30*js,
            if pre.hi_flex { -0.12 } else { 0.18 + 0.08*js } * pre.flex_factor,
            0.16,
            0.18*(0.55 + 0.55*js),
            0.70,
            pre.slack_base*(0.55 + 0.50*js),
            0.20,
            (0.14 + 0.34*js)*pre.flex_factor*(1.00 + 0.75*pre.high_flex),
            0.20,
        ),
    };
    let flow_term = pre.flow_w * pre.job_flow_pref[job] * flow_gain;
    let slack_term = if slack_w > 0.0 {
        let slack_u = slack_urgency_js(pre, target_mk, time, product, op_idx);
        slack_w * slack_u * (1.0 + 0.45*reg_n)
    } else { 0.0 };
    let pop_pen = if pre.chaotic_like && op.flex >= 2 {
        let pop = js_cached_pop(pre, machine);
        let ppw = match phase { 0 => 0.20, 1 => 0.14, _ => 0.09 };
        ppw * pop * pre.flex_factor
    } else { 0.0 };
    let route_term = if route_w > 0.0 && op.flex >= 2 {
        let route_gain = match phase { 0 => 1.26, 1 => 0.98, _ => 0.72 };
        route_w*route_gain*route_pref_bonus_js(route_pref, product, op_idx, machine)
    } else { 0.0 };
    let next_term = next_w * next_term_raw;
    (0.94*rem_min_n)+(0.30*rem_avg_n)+(bn_w*bn_n)+(density_w*density_n)+(0.10*ops_n)+(0.64*pre.flex_factor)*flex_inv+(0.34*pre.flex_factor)*scarce_match+load_w*load_n+(phase_reg_w*pre.flex_factor)*reg_n+scarcity_w*scarcity_urg+next_term+slack_term-end_w*end_n-proc_w*proc_n-pop_pen-(mpen_gain*mpen_w)*mpen+0.60*job_bias+flow_term+route_term+jitter
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn score_candidate_adaptive(
    pre: &Pre, job: usize, product: usize, op_idx: usize,
    ops_rem: usize, op: &OpInfo, machine: usize, pt: u32, time: u32,
    target_mk: Option<u32>, best_end: u32, second_end: u32, best_cnt_total: usize,
    progress: f64, job_bias: f64, machine_penalty: f64, dynamic_load: f64,
    route_pref: Option<&RoutePrefLite>, route_w: f64, jitter: f64,
) -> f64 {
    let rem_min = pre.product_suf_min[product][op_idx] as f64;
    let rem_avg = pre.product_suf_avg[product][op_idx];
    let rem_bn = pre.product_suf_bn[product][op_idx];
    let flex_f = (op.flex as f64).max(1.0); let flex_inv = 1.0 / flex_f;
    let rem_min_n = rem_min / pre.horizon.max(1.0); let rem_avg_n = rem_avg / pre.max_job_avg_work.max(1e-9);
    let bn_n = rem_bn / pre.max_job_bn.max(1e-9); let ops_n = (ops_rem as f64) / (pre.max_ops as f64).max(1.0);
    let load_n = dynamic_load / pre.avg_machine_load.max(1e-9); let scar_n = js_cached_scar_n(pre, machine);
    let end_n = (best_end as f64) / pre.time_scale.max(1.0); let proc_n = (pt as f64) / pre.avg_op_min.max(1.0);
    let regret = if second_end >= INF { pre.avg_op_min * 2.6 } else { (second_end - best_end) as f64 };
    let reg_n = (regret / pre.avg_op_min.max(1.0)).clamp(0.0, 6.0);
    let scarcity_urg = 1.0 / (best_cnt_total as f64).max(1.0);
    let density_n = ((rem_min / (ops_rem as f64).max(1.0)) / pre.avg_op_min.max(1.0)).clamp(0.0, 4.0);
    let next_min = pre.product_next_min[product][op_idx] as f64; let next_min_n = next_min / pre.horizon.max(1.0);
    let next_flex_inv = pre.product_next_flex_inv[product][op_idx];
    let next_term_raw = (0.55*next_min_n + 0.45*next_flex_inv) * (1.0 + 0.30*density_n*pre.high_flex);
    let js = pre.jobshopness; let fl = 1.0 - js;
    let avg_flex_inv = 1.0 / pre.flex_avg.max(1.0); let scarce_match = scar_n * (flex_inv - avg_flex_inv);
    let mpen = js_cached_penalty(machine, machine_penalty); let mpen_gain = 1.0 + 0.85*pre.high_flex;
    let phase = progress_mode_js(progress);
    let load_sign = if pre.hi_flex { -1.0 } else { 1.0 };
    let (bn_w, end_w, phase_reg_w, load_w, density_w, next_w, flow_gain, slack_w, proc_w, mpen_w, scarcity_w) = match phase {
        0 => (
            (0.20 + 0.18*js)*pre.bn_focus,
            0.86*fl + 0.72*js + 0.12*pre.high_flex,
            0.24*fl + 0.46*js,
            load_sign*(0.60*fl + 0.92*js)*pre.flex_factor,
            0.05*fl + 0.12*js,
            0.16*(0.65*fl + 1.20*js),
            1.28,
            0.0,
            0.18*fl + 0.14*js,
            (0.05*fl + 0.16*js)*pre.flex_factor*(1.0 + 0.70*pre.high_flex),
            0.12*pre.flex_factor,
        ),
        1 => (
            (0.48 + 0.42*js)*pre.bn_focus,
            1.00*fl + 0.92*js + 0.14*pre.high_flex,
            0.48*fl + 0.78*js,
            load_sign*(0.42*fl + 0.72*js)*pre.flex_factor,
            0.08*fl + 0.20*js,
            0.23*(0.55*fl + 1.50*js),
            0.98,
            0.0,
            0.16*fl + 0.12*js,
            (0.08*fl + 0.28*js)*pre.flex_factor*(1.0 + 0.85*pre.high_flex),
            0.18*pre.flex_factor,
        ),
        _ => (
            (0.34 + 0.30*js)*pre.bn_focus,
            1.22 + 0.28*js + 0.18*pre.high_flex,
            0.72*fl + 0.96*js,
            load_sign*(0.18*fl + 0.32*js)*pre.flex_factor,
            0.04*fl + 0.16*js,
            0.18*(0.40*fl + 1.25*js),
            0.72,
            pre.slack_base*(0.95 + 0.30*js),
            0.12*fl + 0.10*js,
            (0.10*fl + 0.34*js)*pre.flex_factor*(1.0 + 0.90*pre.high_flex),
            0.24*pre.flex_factor,
        ),
    };
    let flow_term = pre.flow_w * pre.job_flow_pref[job] * flow_gain;
    let slack_term = if slack_w > 0.0 {
        let slack_u = slack_urgency_js(pre, target_mk, time, product, op_idx);
        slack_w * slack_u * (1.0 + 0.55*reg_n)
    } else { 0.0 };
    let pop_pen = if pre.chaotic_like && op.flex >= 2 {
        let pop = js_cached_pop(pre, machine);
        let ppw = match phase { 0 => 0.20, 1 => 0.13, _ => 0.08 };
        ppw * pop * pre.flex_factor
    } else { 0.0 };
    let route_term = if route_w > 0.0 && op.flex >= 2 {
        let route_gain = match phase { 0 => 1.28, 1 => 0.98, _ => 0.72 };
        route_w*route_gain*route_pref_bonus_js(route_pref, product, op_idx, machine)
    } else { 0.0 };
    let next_term = next_w * next_term_raw;
    (1.03*rem_min_n)+(0.48*rem_avg_n)+(bn_w*bn_n)+density_w*density_n+(0.08*ops_n)+(0.60*pre.flex_factor)*flex_inv+(0.50*pre.flex_factor)*scarce_match+load_w*load_n+(phase_reg_w*pre.flex_factor)*reg_n+scarcity_w*scarcity_urg+next_term+slack_term-end_w*end_n-proc_w*proc_n-pop_pen-(mpen_gain*mpen_w)*mpen+(0.60+0.06*js)*job_bias+flow_term+route_term+jitter
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn score_candidate_flex_balance(
    pre: &Pre, job: usize, product: usize, op_idx: usize,
    ops_rem: usize, op: &OpInfo, machine: usize, pt: u32, time: u32,
    target_mk: Option<u32>, best_end: u32, second_end: u32, best_cnt_total: usize,
    progress: f64, job_bias: f64, machine_penalty: f64, dynamic_load: f64,
    route_pref: Option<&RoutePrefLite>, route_w: f64, jitter: f64,
) -> f64 {
    let rem_min = pre.product_suf_min[product][op_idx] as f64;
    let rem_avg = pre.product_suf_avg[product][op_idx];
    let rem_min_n = rem_min / pre.horizon.max(1.0); let rem_avg_n = rem_avg / pre.max_job_avg_work.max(1e-9);
    let ops_n = (ops_rem as f64) / (pre.max_ops as f64).max(1.0);
    let load_n = dynamic_load / pre.avg_machine_load.max(1e-9);
    let end_n = (best_end as f64) / pre.time_scale.max(1.0); let proc_n = (pt as f64) / pre.avg_op_min.max(1.0);
    let regret = if second_end >= INF { pre.avg_op_min * 2.6 } else { (second_end - best_end) as f64 };
    let reg_n = (regret / pre.avg_op_min.max(1.0)).clamp(0.0, 6.0);
    let scarcity_urg = 1.0 / (best_cnt_total as f64).max(1.0);
    let density_n = ((rem_min / (ops_rem as f64).max(1.0)) / pre.avg_op_min.max(1.0)).clamp(0.0, 4.0);
    let next_min = pre.product_next_min[product][op_idx] as f64; let next_min_n = next_min / pre.horizon.max(1.0);
    let next_flex_inv = pre.product_next_flex_inv[product][op_idx];
    let p2 = progress * progress; let next_w_base = 0.12 + p2 * 0.28;
    let next_term_raw = (0.55*next_min_n + 0.45*next_flex_inv) * (1.0 + 0.30*density_n*pre.high_flex);
    let js = pre.jobshopness;
    let mpen = machine_penalty.clamp(0.0, 1.0);
    let flow_term = pre.flow_w * pre.job_flow_pref[job] * (0.65 + 0.70*(1.0-progress));
    let slack_u = slack_urgency_js(pre, target_mk, time, product, op_idx);
    let slack_w = pre.slack_base * (0.25 + 0.75*progress);
    let pop_pen = if pre.chaotic_like && op.flex >= 2 { let pop = js_cached_pop(pre, machine); (0.07+0.15*(1.0-progress)).clamp(0.05,0.24)*pop*pre.flex_factor } else { 0.0 };
    let route_term = if route_w > 0.0 && op.flex >= 2 {
        let route_gain = (0.70 + 0.80*(1.0-progress)).clamp(0.70, 1.40);
        route_w*route_gain*route_pref_bonus_js(route_pref, product, op_idx, machine)
    } else { 0.0 };
    let end_w=(0.85+0.70*progress+0.15*js).clamp(0.85,1.75); let cp_w=(1.00+0.30*js+0.15*(1.0-progress)).clamp(0.95,1.45); let load_w=(0.55+0.35*pre.high_flex).clamp(0.55,0.95)*pre.flex_factor; let mpen_w=(0.55+0.65*pre.high_flex).clamp(0.55,1.15); let reg_w=(0.35+0.25*(1.0-progress)).clamp(0.35,0.70); let next_term=next_w_base*0.40*next_term_raw;
    (cp_w*rem_min_n)+0.55*rem_avg_n+0.08*ops_n+0.06*density_n+0.08*scarcity_urg+next_term+(0.70*slack_w)*slack_u-end_w*end_n-0.16*proc_n-pop_pen-load_w*load_n-(mpen_w*(1.0+0.85*pre.high_flex))*mpen+(reg_w*pre.flex_factor)*reg_n+(0.58+0.10*pre.high_flex)*job_bias+flow_term+route_term+jitter
}

#[inline]
fn rule_idx(r: Rule) -> usize {
    match r { Rule::Adaptive=>0, Rule::BnHeavy=>1, Rule::EndTight=>2, Rule::CriticalPath=>3, Rule::MostWork=>4, Rule::LeastFlex=>5, Rule::Regret=>6, Rule::ShortestProc=>7, Rule::FlexBalance=>8 }
}

fn choose_rule_bandit(rng: &mut SmallRng, rules: &[Rule], rule_best: &[u32], rule_tries: &[u32], global_best: u32, margin: u32, stuck: usize, chaos_like: bool, late_phase: bool) -> Rule {
    if rules.is_empty() { return Rule::Adaptive; }
    let mut best_seen = global_best; for &mk in rule_best { if mk < best_seen { best_seen = mk; } }
    let scale = (margin as f64).max(1.0); let s = ((stuck as f64)/140.0).clamp(0.0,1.0); let explore_mix = (0.10+0.55*s).clamp(0.10,0.65);
    let mut w = [0.0f64; 9];
    for (i, &r) in rules.iter().enumerate() {
        let idx = rule_idx(r);
        let mk = rule_best[idx]; let t = rule_tries[idx].max(1) as f64;
        let delta = mk.saturating_sub(best_seen) as f64; let exploit = (-delta/scale).exp(); let explore = (1.0/t).sqrt();
        let mut ww = (1.0-explore_mix)*exploit+explore_mix*explore; ww = ww.max(1e-6);
        if chaos_like { ww = ww.powf(0.70); } else if late_phase { ww = ww.powf(1.18); }
        w[i] = ww;
    }
    let mut sum = 0.0; for i in 0..rules.len() { sum += w[i].max(0.0); }
    if !(sum > 0.0) { return rules[rng.gen_range(0..rules.len())]; }
    let mut r = rng.gen::<f64>() * sum;
    for i in 0..rules.len() { r -= w[i].max(0.0); if r <= 0.0 { return rules[i]; } }
    rules[rules.len()-1]
}

#[inline]
fn choose_from_top_weighted_temp(rng: &mut SmallRng, top: &[Cand], temperature: f64) -> Cand {
    if top.len() <= 1 { return top[0]; }
    let flat = temperature.clamp(0.0, 1.0);
    let sharp = 1.0 - flat;
    let n = top.len();
    let mut weights = [0.0f64; 16];
    let mut sum = 0.0;
    let lo = top[n - 1].score;
    let gap = (top[0].score - lo).max(1e-9);
    let exp = 2.0 + 2.0 * sharp;
    for i in 0..n {
        let frac = ((top[i].score - lo) / gap).clamp(0.0, 1.0);
        let w = flat + sharp * frac.powf(exp);
        weights[i] = w;
        sum += w;
    }
    let mut r = rng.gen::<f64>() * sum;
    for i in 0..n {
        r -= weights[i];
        if r <= 0.0 { return top[i]; }
    }
    top[n - 1]
}

#[inline(never)]
fn score_route(rule: Rule,
    pre: &Pre, job: usize, product: usize, op_idx: usize,
    ops_rem: usize, op: &OpInfo, machine: usize, pt: u32, time: u32,
    target_mk: Option<u32>, best_end: u32, second_end: u32, best_cnt_total: usize,
    progress: f64, job_bias: f64, machine_penalty: f64, dynamic_load: f64,
    route_pref: Option<&RoutePrefLite>, route_w: f64, jitter: f64,
) -> f64 {
    if rule == Rule::Adaptive {
        score_candidate_adaptive(pre, job, product, op_idx, ops_rem, op, machine, pt, time, target_mk, best_end, second_end, best_cnt_total, progress, job_bias, machine_penalty, dynamic_load, route_pref, route_w, jitter)
    } else if rule == Rule::BnHeavy {
        score_candidate_bn_heavy(pre, job, product, op_idx, ops_rem, op, machine, pt, time, target_mk, best_end, second_end, best_cnt_total, progress, job_bias, machine_penalty, dynamic_load, route_pref, route_w, jitter)
    } else if rule == Rule::EndTight {
        score_candidate_end_tight(pre, job, product, op_idx, ops_rem, op, machine, pt, time, target_mk, best_end, second_end, best_cnt_total, progress, job_bias, machine_penalty, dynamic_load, route_pref, route_w, jitter)
    } else if rule == Rule::CriticalPath {
        score_candidate_critical_path(pre, job, product, op_idx, ops_rem, op, machine, pt, time, target_mk, best_end, second_end, best_cnt_total, progress, job_bias, machine_penalty, dynamic_load, route_pref, route_w, jitter)
    } else if rule == Rule::MostWork {
        score_candidate_most_work(pre, job, product, op_idx, ops_rem, op, machine, pt, time, target_mk, best_end, second_end, best_cnt_total, progress, job_bias, machine_penalty, dynamic_load, route_pref, route_w, jitter)
    } else if rule == Rule::LeastFlex {
        score_candidate_least_flex(pre, job, product, op_idx, ops_rem, op, machine, pt, time, target_mk, best_end, second_end, best_cnt_total, progress, job_bias, machine_penalty, dynamic_load, route_pref, route_w, jitter)
    } else if rule == Rule::Regret {
        score_candidate_regret(pre, job, product, op_idx, ops_rem, op, machine, pt, time, target_mk, best_end, second_end, best_cnt_total, progress, job_bias, machine_penalty, dynamic_load, route_pref, route_w, jitter)
    } else if rule == Rule::ShortestProc {
        score_candidate_shortest_proc(pre, job, product, op_idx, ops_rem, op, machine, pt, time, target_mk, best_end, second_end, best_cnt_total, progress, job_bias, machine_penalty, dynamic_load, route_pref, route_w, jitter)
    } else {
        score_candidate_flex_balance(pre, job, product, op_idx, ops_rem, op, machine, pt, time, target_mk, best_end, second_end, best_cnt_total, progress, job_bias, machine_penalty, dynamic_load, route_pref, route_w, jitter)
    }
}

// One route builder keeps all priority rules together without instantiating the full search per flag combination.
#[inline(never)]
fn construct_solution_conflict(
    challenge: &Challenge, pre: &Pre, rule: Rule, k: usize, target_mk: Option<u32>,
    rng: &mut SmallRng, job_bias: Option<&[f64]>, machine_penalty: Option<&[f64]>,
    route_pref: Option<&RoutePrefLite>, route_w: f64,
) -> Result<(Solution, u32, f64)> {
    let use_jb = job_bias.is_some();
    let use_mp = machine_penalty.is_some();
    let use_route = route_pref.is_some() && route_w > 0.0;
    let num_jobs = challenge.num_jobs; let num_machines = challenge.num_machines;
    let mut job_next_op = vec![0usize; num_jobs]; let mut job_ready_time = vec![0u32; num_jobs];
    let mut machine_avail = vec![0u32; num_machines]; let mut machine_load = pre.machine_load0.clone();
    let mut job_schedule: Vec<Vec<(usize, u32)>> = pre.job_ops_len.iter().map(|&len| Vec::with_capacity(len)).collect();
    let mut remaining_ops = pre.total_ops; let mut time = 0u32;
    let mut demand: Vec<u16> = vec![0u16; num_machines];
    let mut raw_by_machine: Vec<Vec<RawCand>> = (0..num_machines).map(|_| Vec::with_capacity(12)).collect();
    let mut idle_machines: Vec<usize> = (0..num_machines).collect();
    let mut idle_pos: Vec<usize> = (0..num_machines).collect();
    let mut busy_machine_heap: std::collections::BinaryHeap<std::cmp::Reverse<(u32, usize)>> = std::collections::BinaryHeap::with_capacity(num_machines);
    let mut blocked_job_heap: std::collections::BinaryHeap<std::cmp::Reverse<(u32, usize)>> = std::collections::BinaryHeap::with_capacity(num_jobs);
    let chaotic_like = pre.chaotic_like;
    let mut machine_work: Vec<u64> = if chaotic_like { vec![0u64; num_machines] } else { vec![] };
    let mut sum_work: u64 = 0;
    let mut touched_machines: Vec<usize> = Vec::with_capacity(num_machines);
    let mut round_stamp: u32 = 1;
    let mut top: Vec<Cand> = if k > 0 { Vec::with_capacity(k) } else { Vec::new() };
    let mut ready_by_machine: Vec<Vec<(usize, u32, u32)>> = (0..num_machines).map(|_| Vec::with_capacity(32)).collect();
    let mut job_gen: Vec<u32> = vec![0u32; num_jobs];
    let mut job_eval_stamp: Vec<u32> = vec![0u32; num_jobs];
    let mut job_best_end: Vec<u32> = vec![INF; num_jobs];
    let mut job_second_end: Vec<u32> = vec![INF; num_jobs];
    let mut job_best_cnt_total: Vec<usize> = vec![0usize; num_jobs];
    let mut job_best_cnt_idle: Vec<usize> = vec![0usize; num_jobs];
    let mut job_rigidity: Vec<f64> = vec![0.0; num_jobs];
    let mut job_regn: Vec<f64> = vec![0.0; num_jobs];
    let mut job_product_cur: Vec<usize> = vec![0usize; num_jobs];
    let mut job_ops_rem: Vec<usize> = vec![0usize; num_jobs];
    let mut job_bias_cur: Vec<f64> = if use_jb { vec![0.0; num_jobs] } else { Vec::new() };
    let job_bias = if use_jb { job_bias.unwrap_or(&[]) } else { &[][..] };
    let machine_penalty = if use_mp { machine_penalty.unwrap_or(&[]) } else { &[][..] };
    let route_pref = if use_route { route_pref } else { None };
    let route_w = if use_route { route_w } else { 0.0 };
    for job in 0..num_jobs {
        if pre.job_ops_len[job] == 0 { continue; }
        let product = pre.job_products[job];
        let op = &pre.product_ops[product][0];
        if op.flex == 0 || op.machines.is_empty() || op.min_pt >= INF { continue; }
        let gen = job_gen[job];
        for &(m, pt) in &op.machines {
            ready_by_machine[m].push((job, gen, pt));
        }
    }
    let mut regret_sum: f64 = 0.0;
    let mut regret_count: usize = 0;
    while remaining_ops > 0 {
        loop {
            while let Some(entry) = busy_machine_heap.peek() {
                let std::cmp::Reverse((t, m)) = *entry;
                if t > time { break; }
                busy_machine_heap.pop();
                if machine_avail[m] == t && idle_pos[m] == NONE_USIZE {
                    idle_pos[m] = idle_machines.len();
                    idle_machines.push(m);
                }
            }
            while let Some(entry) = blocked_job_heap.peek() {
                let std::cmp::Reverse((t, j)) = *entry;
                if t > time { break; }
                blocked_job_heap.pop();
                if job_next_op[j] >= pre.job_ops_len[j] || job_ready_time[j] != t { continue; }
                let product = pre.job_products[j];
                let op_idx = job_next_op[j];
                let op = &pre.product_ops[product][op_idx];
                if op.flex == 0 || op.machines.is_empty() || op.min_pt >= INF { continue; }
                let gen = job_gen[j];
                for &(m, pt) in &op.machines {
                    ready_by_machine[m].push((j, gen, pt));
                }
            }
            if idle_machines.is_empty() { break; }
            let cur_stamp = round_stamp;
            round_stamp = round_stamp.wrapping_add(1);
            if round_stamp == 0 { job_eval_stamp.fill(0); round_stamp = 1; }
            touched_machines.clear();
            let progress = 1.0 - (remaining_ops as f64) / (pre.total_ops as f64).max(1.0);
            let cap_per_machine = if k == 0 { 12usize } else { (k+6).min(12) };
            for &m in &idle_machines {
                demand[m] = 0;
                raw_by_machine[m].clear();
                let list = &mut ready_by_machine[m];
                let mut write = 0usize;
                for read in 0..list.len() {
                    let (job, gen, pt) = list[read];
                    if job_gen[job] != gen { continue; }
                    let op_idx = job_next_op[job];
                    if op_idx >= pre.job_ops_len[job] || job_ready_time[job] > time { continue; }
                    list[write] = (job, gen, pt);
                    write += 1;
                    if job_eval_stamp[job] != cur_stamp {
                        job_eval_stamp[job] = cur_stamp;
                        let product = pre.job_products[job];
                        job_product_cur[job] = product;
                        job_ops_rem[job] = pre.job_ops_len[job] - op_idx;
                        if use_jb { job_bias_cur[job] = job_bias.get(job).copied().unwrap_or(0.0); }
                        let op = &pre.product_ops[product][op_idx];
                        if op.flex == 0 || op.machines.is_empty() || op.min_pt >= INF {
                            job_best_end[job] = INF;
                            job_second_end[job] = INF;
                            job_best_cnt_total[job] = 0;
                            job_best_cnt_idle[job] = 0;
                        } else {
                            let (best_end, second_end, best_cnt_total, best_cnt_idle) = best_second_and_counts(time, &machine_avail, op);
                            job_best_end[job] = best_end;
                            job_second_end[job] = second_end;
                            job_best_cnt_total[job] = best_cnt_total;
                            job_best_cnt_idle[job] = best_cnt_idle;
                            if best_end < INF && best_cnt_idle > 0 {
                                let flex_inv = 1.0/(op.flex as f64).max(1.0);
                                let scarcity_urg = 1.0/(best_cnt_total as f64).max(1.0);
                                let regret = if second_end >= INF { pre.avg_op_min*2.6 } else { (second_end-best_end) as f64 };
                                job_regn[job] = (regret/pre.avg_op_min.max(1.0)).clamp(0.0,6.0);
                                job_rigidity[job] = (0.60*flex_inv+0.40*scarcity_urg).clamp(0.0,2.5);
                            }
                        }
                    }
                    if job_best_end[job] >= INF || job_best_cnt_idle[job] == 0 { continue; }
                    if time.saturating_add(pt) != job_best_end[job] { continue; }
                    if demand[m] == 0 { touched_machines.push(m); }
                    demand[m] = demand[m].saturating_add(1);
                    let product = job_product_cur[job];
                    let op = &pre.product_ops[product][op_idx];
                    let ops_rem = job_ops_rem[job];
                    let jb = if use_jb { job_bias_cur[job] } else { 0.0 };
                    let tie_idle = op.flex >= 2 && job_best_cnt_idle[job] > 1;
                    let tie_frac = if tie_idle {
                        ((job_best_cnt_idle[job].saturating_sub(1) as f64) / (op.flex as f64).max(1.0)).clamp(0.0, 1.0)
                    } else { 0.0 };
                    let mp_eff = if use_mp {
                        if tie_frac > 0.0 {
                            (machine_penalty.get(m).copied().unwrap_or(0.0) * (0.72 + 0.20*progress) + (0.10 + 0.16*(1.0-progress))*tie_frac).clamp(0.0, 1.0)
                        } else {
                            machine_penalty.get(m).copied().unwrap_or(0.0)
                        }
                    } else { 0.0 };
                    let route_w_eff = if use_route {
                        if tie_frac > 0.0 {
                            route_w * (0.60 + 0.22*progress - 0.16*tie_frac).clamp(0.36, 0.82)
                        } else {
                            route_w
                        }
                    } else { 0.0 };
                    let jitter = if k > 0 { rng.gen::<f64>()*1e-9 } else { 0.0 };
                    let dynamic_load_m = machine_load[m];
                    let base = score_route(rule, pre, job, product, op_idx, ops_rem, op, m, pt, time, target_mk, job_best_end[job], job_second_end[job], job_best_cnt_total[job], progress, jb, mp_eff, dynamic_load_m, route_pref, route_w_eff, jitter);
                    if raw_by_machine[m].len() < cap_per_machine || base >= raw_by_machine[m][cap_per_machine - 1].base_score {
                        push_top_k_raw(&mut raw_by_machine[m], RawCand { job, machine: m, pt, base_score: base, rigidity: job_rigidity[job], reg_n: job_regn[job] }, cap_per_machine);
                    }
                }
                list.truncate(write);
            }
            touched_machines.sort_unstable();
            let denom = (idle_machines.len() as f64).max(1.0);
            let (conflict_w, conflict_scale) = if chaotic_like { (-(0.05+0.08*(1.0-progress)).clamp(0.04,0.14), (0.95+0.20*pre.flex_factor).clamp(0.90,1.20)) } else { ((0.09+0.26*pre.jobshopness+0.11*pre.high_flex+0.16*(1.0-progress)).clamp(0.05,0.45), (0.90+0.40*pre.flex_factor).clamp(0.85,1.75)) };
            let (bal_w, avg_work) = if chaotic_like { ((0.030+0.070*(1.0-progress)).clamp(0.025,0.11), (sum_work as f64)/(num_machines as f64).max(1.0)) } else { (0.0, 0.0) };
            let mut best: Option<Cand> = None; top.clear();
            let mut demand_excess_sum = 0u32;
            let mut max_demand = 1u16;
            for &m in &touched_machines {
                let dem_u = demand[m];
                if dem_u > max_demand { max_demand = dem_u; }
                demand_excess_sum = demand_excess_sum.saturating_add(dem_u.saturating_sub(1) as u32);
                let dem = dem_u as f64; if dem <= 0.0 || raw_by_machine[m].is_empty() { continue; }
                let dem_n = ((dem-1.0)/denom).clamp(0.0,2.5);
                let bal_pen = if chaotic_like && bal_w > 0.0 { let denomw=(avg_work+(pre.avg_op_min*3.0).max(1.0)).max(1.0); let r=(machine_work[m] as f64)/denomw; let done_n=(r/(r+1.0)).clamp(0.0,1.0); -bal_w*done_n } else { 0.0 };
                for rc in &raw_by_machine[m] {
                    let rig=rc.rigidity.clamp(0.0,2.5); let regc=rc.reg_n.clamp(0.0,4.5);
                    let mut boost=conflict_w*conflict_scale*dem_n*(1.15*rig+0.85*regc);
                    if chaotic_like { boost=boost.max(-0.26); }
                    let c = Cand { job: rc.job, machine: rc.machine, pt: rc.pt, score: rc.base_score+boost+bal_pen };
                    if k == 0 {
                        if best.map_or(true, |bb| c.score > bb.score) { best = Some(c); }
                    } else if top.len() < k || c.score >= top[k - 1].score {
                        push_top_k(&mut top, c, k);
                    }
                }
            }
            let select_temp = if k == 0 || top.len() <= 1 { 0.0 } else {
                let conflict_avg = ((demand_excess_sum as f64)/denom).clamp(0.0,3.0) / 3.0;
                let conflict_peak = ((max_demand.saturating_sub(1)) as f64).clamp(0.0,4.0) / 4.0;
                ((1.0-progress) * (0.22 + 0.58*conflict_avg + 0.20*conflict_peak)).clamp(0.0,0.92)
            };
            let chosen = if k == 0 { match best { Some(c) => c, None => break } } else { if top.is_empty() { break; } choose_from_top_weighted_temp(rng, &top, select_temp) };
            let job = chosen.job; let machine = chosen.machine; let pt = chosen.pt;
            let product = job_product_cur[job]; let op_idx = job_next_op[job]; let op = &pre.product_ops[product][op_idx];
            let best_end_now = job_best_end[job];
            let end_check = time.max(machine_avail[machine]).saturating_add(pt);
            if machine_avail[machine] > time || end_check != best_end_now { break; }
            let end_time = time.saturating_add(pt);
            job_schedule[job].push((machine, time)); job_next_op[job]+=1; job_ready_time[job]=end_time; machine_avail[machine]=end_time; remaining_ops-=1;
            job_gen[job] = job_gen[job].wrapping_add(1);
            regret_sum += job_regn[job];
            regret_count += 1;
            let pos = idle_pos[machine];
            if pos != NONE_USIZE {
                let Some(last) = idle_machines.pop() else { return Err(anyhow!("Idle-machine state inconsistent")); };
                if pos < idle_machines.len() {
                    idle_machines[pos] = last;
                    idle_pos[last] = pos;
                }
                idle_pos[machine] = NONE_USIZE;
            }
            busy_machine_heap.push(std::cmp::Reverse((end_time, machine)));
            if job_next_op[job] < pre.job_ops_len[job] {
                if end_time <= time {
                    let next_product = pre.job_products[job];
                    let next_op = &pre.product_ops[next_product][job_next_op[job]];
                    if next_op.flex > 0 && !next_op.machines.is_empty() && next_op.min_pt < INF {
                        let gen = job_gen[job];
                        for &(m, pt2) in &next_op.machines {
                            ready_by_machine[m].push((job, gen, pt2));
                        }
                    }
                } else {
                    blocked_job_heap.push(std::cmp::Reverse((end_time, job)));
                }
            }
            if chaotic_like { machine_work[machine]=machine_work[machine].saturating_add(pt as u64); sum_work=sum_work.saturating_add(pt as u64); }

            if op.min_pt < INF && op.flex > 0 && !op.machines.is_empty() { let delta=(op.min_pt as f64)/(op.flex as f64).max(1.0); if delta>0.0 { for &(mm,_) in &op.machines { let v=machine_load[mm]-delta; machine_load[mm]=if v>0.0{v}else{0.0}; } } }
            if remaining_ops == 0 { break; }
        }
        if remaining_ops == 0 { break; }
        let next_machine_time = loop {
            match busy_machine_heap.peek() {
                Some(entry) => {
                    let std::cmp::Reverse((t, m)) = *entry;
                    if machine_avail[m] != t || t <= time {
                        busy_machine_heap.pop();
                        continue;
                    }
                    break Some(t);
                }
                None => break None,
            }
        };
        let next_job_time = loop {
            match blocked_job_heap.peek() {
                Some(entry) => {
                    let std::cmp::Reverse((t, j)) = *entry;
                    if job_next_op[j] >= pre.job_ops_len[j] || job_ready_time[j] != t || t <= time {
                        blocked_job_heap.pop();
                        continue;
                    }
                    break Some(t);
                }
                None => break None,
            }
        };
        time = match (next_machine_time, next_job_time) {
            (Some(a), Some(b)) => a.min(b),
            (Some(a), None) => a,
            (None, Some(b)) => b,
            (None, None) => return Err(anyhow!("Stalled")),
        };
    }
    let mk = machine_avail.into_iter().max().unwrap_or(0);
    let regret_ratio = if regret_count > 0 { regret_sum / (regret_count as f64) } else { 0.0 };
    Ok((Solution { job_schedule }, mk, regret_ratio))
}

#[inline]
fn rebuild_machine_pred_nodes(ds: &DisjSchedule, machine_pred_node: &mut [usize]) {
    machine_pred_node.fill(NONE_USIZE);
    for seq in &ds.machine_seq {
        for i in 1..seq.len() {
            machine_pred_node[seq[i]] = seq[i - 1];
        }
    }
}

#[inline]
fn rebuild_machine_pos_map(machine_seq: &[Vec<usize>], node_pos: &mut [usize]) {
    for seq in machine_seq {
        for (pos, &node) in seq.iter().enumerate() {
            node_pos[node] = pos;
        }
    }
}

#[inline]
fn collect_guided_kick_moves(
    ds: &DisjSchedule,
    best_pred: &[u32],
    mk_node: usize,
    current_pos: &[usize],
    node_machine: &[usize],
    ref_pos: &[usize],
    used_machine: &mut [u8],
    out: &mut Vec<(u32, usize, usize)>,
) {
    out.clear();
    used_machine.fill(0);
    let mut u = mk_node;
    while u != NONE_USIZE {
        let m = node_machine[u];
        if used_machine[m] == 0 {
            let pos = current_pos[u];
            let target = ref_pos[u];
            let seq = &ds.machine_seq[m];
            if pos > target && pos > 0 {
                let left = seq[pos - 1];
                if ref_pos[u] < ref_pos[left] {
                    out.push(((pos - target) as u32, m, pos - 1));
                    used_machine[m] = 1;
                }
            } else if pos < target && pos + 1 < seq.len() {
                let right = seq[pos + 1];
                if ref_pos[u] > ref_pos[right] {
                    out.push(((target - pos) as u32, m, pos));
                    used_machine[m] = 1;
                }
            }
        }
        let p = best_pred[u];
        u = if p == u32::MAX { NONE_USIZE } else { p as usize };
    }
}

#[inline]
fn take_adj_move(
    allowed: bool,
    adj_mk: u32,
    cand: (usize, usize, usize, u32),
    best_key: &mut u32,
    best: &mut Option<(usize, usize, usize, u32)>,
    tie_n: &mut u64,
    tseed: &mut u64,
) {
    if !allowed { return; }
    if adj_mk < *best_key {
        *best_key = adj_mk;
        *best = Some(cand);
        *tie_n = 1;
    } else if adj_mk == *best_key {
        *tie_n = tie_n.saturating_add(1);
        *tseed ^= tseed.wrapping_shl(13);
        *tseed ^= tseed.wrapping_shr(7);
        *tseed ^= tseed.wrapping_shl(17);
        if (*tseed % (*tie_n).max(1)) == 0 {
            *best = Some(cand);
        }
    }
}

#[inline(always)]
unsafe fn at<T: Copy>(s: &[T], i: usize) -> T {
    debug_assert!(i < s.len());
    *s.get_unchecked(i)
}

trait NodeIx: Copy {
    fn ix(self) -> usize;
}
impl NodeIx for usize {
    #[inline(always)]
    fn ix(self) -> usize { self }
}
impl NodeIx for u32 {
    #[inline(always)]
    fn ix(self) -> usize { self as usize }
}

#[inline(always)]
fn us<T: NodeIx>(x: T) -> usize {
    x.ix()
}

fn consider_n5_block<const EXPAND: bool, const OUTSIDE: bool, Js: NodeIx, Ms: NodeIx>(
    m: usize,
    run_start: usize,
    run_end: usize,
    seq: &[usize],
    iter: usize,
    use_insertions: bool,
    best_global_mk: u32,
    div_scale: f64,
    heads: &[u32],
    tails: &[u32],
    pt: &[u32],
    job_pred: &[usize],
    job_succ: &[Js],
    machine_pred: &[usize],
    machine_succ: &[Ms],
    node_local: &[usize],
    pair_offsets: &[usize],
    tabu_expiry: &[usize],
    machine_last_pick: &[usize],
    best_move_key: &mut u32,
    best_move: &mut Option<(usize, usize, usize, u32)>,
    best_tie_n: &mut u64,
    relaxed_key: &mut u32,
    relaxed_move: &mut Option<(usize, usize, usize, u32)>,
    relaxed_tie_n: &mut u64,
    tseed: &mut u64,
) {
    let block_len = run_end - run_start + 1;
    if block_len < 2 { return; }
    debug_assert!(run_end < seq.len() && m < pair_offsets.len() - 1 && m < machine_last_pick.len());
    let max_dist = if use_insertions { (if EXPAND {5usize} else {4usize}).min(block_len - 1) } else { 1 };
    let pair_base = unsafe { at(pair_offsets, m) };
    let age = iter.saturating_sub(unsafe { at(machine_last_pick, m) }).min(9) as u32;
    let block_bonus = block_len.saturating_sub(2).min(3) as u32;
    let div_bonus = if div_scale > 0.0 {
        (div_scale * (0.35 * (age as f64) + 0.75 * (block_bonus as f64)) / 3.0) as u32
    } else { 0 };
    // Both directions share a tabu entry. Preserve the two reservoir draws in order.
    let mut submit = |from: usize, to: usize, primary: Option<u32>, extra: Option<u32>| {
        let limit = (*best_move_key).max(*relaxed_key).saturating_add(div_bonus);
        if primary.is_some_and(|v| v <= limit) || extra.is_some_and(|v| v <= limit) {
            let x = node_local[seq[from]];
            let y = node_local[seq[to]];
            let b = x.max(y);
            let free = tabu_expiry[pair_base + b * (b - 1) / 2 + x.min(y)] <= iter;
            let mut emit = |i: usize, j: usize, est: u32| {
                let key = est.saturating_sub(div_bonus);
                let cand = (m, i, j, est);
                take_adj_move(free || est < best_global_mk, key, cand,
                    best_move_key, best_move, best_tie_n, tseed);
                if best_move.is_none() {
                    take_adj_move(true, key, cand, relaxed_key, relaxed_move, relaxed_tie_n, tseed);
                } else if key < *relaxed_key {
                    *relaxed_key = key;
                } else if key == *relaxed_key {
                    // The fallback cannot win now. Preserve its reservoir draw.
                    *tseed ^= tseed.wrapping_shl(13);
                    *tseed ^= tseed.wrapping_shr(7);
                    *tseed ^= tseed.wrapping_shl(17);
                }
            };
            if let Some(est) = primary { emit(from, to, est); }
            if let Some(est) = extra { emit(to, from, est); }
        }
        (*best_move_key).max(*relaxed_key).saturating_add(div_bonus)
    };
    let swap = |i: usize| estimate_swap_mk(seq[i], seq[i + 1], heads, tails, pt,
        job_pred, job_succ, machine_pred, machine_succ);
    let mut cap = submit(run_start, run_start + 1, Some(swap(run_start)), None);
    if block_len > 2 {
        cap = submit(run_end, run_end - 1, Some(swap(run_end - 1)), None);
    }
    if max_dist > 1 {
        let finish = |i: usize| {
            if i == NONE_USIZE { 0 } else { heads[i].saturating_add(pt[i]) }
        };
        let release = |u: usize| finish(job_pred[u]);
        let job_tail = |u: usize| tails.get(us(job_succ[u])).copied().unwrap_or(0);
        type Edge = (u32, u32, u32, u32, u32);
        let left_edge = |i: usize| -> Edge {
            let u = seq[i];
            let mp = finish(machine_pred[u]);
            (mp, mp.max(release(seq[i + 1])), release(u), job_tail(u), pt[u])
        };
        let right_edge = |i: usize| -> Edge {
            let v = seq[i];
            let ms = tails.get(us(machine_succ[v])).copied().unwrap_or(0);
            (ms, ms.max(job_tail(seq[i - 1])), release(v), job_tail(v), pt[v])
        };
        let path = |r: u32, p: u32, q: u32| r.saturating_add(p).saturating_add(q);
        let estimate = |(mp, rx, ru, qu, pu): Edge, (ms, qw, rv, qv, pv): Edge,
                        work: u32, try_back: bool, try_fwd: bool, cutoff: u32| {
            let mut backward = None;
            let mut forward = None;
            if try_back {
                let new_qu = qu.max(ms);
                let lower = path(rx, work, new_qu);
                if lower <= cutoff {
                    let new_qv = qv.max(pu.saturating_add(new_qu));
                    backward = Some(lower.max(path(ru, pu, new_qu)).max(path(rv, pv, new_qv)));
                }
            }
            if try_fwd {
                let new_rv = rv.max(mp);
                let lower = path(new_rv, work, qw);
                if lower <= cutoff {
                    let ev = new_rv.saturating_add(pv);
                    forward = Some(lower.max(ev.saturating_add(qv)).max(path(ru.max(ev), pu, qu)));
                }
            }
            (backward, forward)
        };
        let first = left_edge(run_start);
        let last = right_edge(run_end);
        let start = heads[seq[run_start]];
        let end = finish(seq[run_end]);
        let tail = tails[seq[run_start]];
        // For a proper prefix, work plus the remaining machine tail is
        // constant. For a proper suffix, machine release plus work is constant.
        let left_back = first.1.saturating_add(tail);
        let left_fwd = first.0.saturating_add(tail);
        let right_fwd = end.saturating_add(last.1);
        let right_back = end.saturating_add(last.0);
        for d in 2..=max_dist.min(block_len - 2) {
            let try_back = left_back <= cap;
            let try_fwd = EXPAND && left_fwd <= cap;
            if try_back || try_fwd {
                let hi = run_start + d;
                let v = seq[hi];
                let ms = tails[seq[hi + 1]];
                let qw = if try_fwd { ms.max(job_tail(seq[hi - 1])) } else { ms };
                let right = (ms, qw, release(v), job_tail(v), pt[v]);
                let work = finish(v).saturating_sub(start);
                let (back, fwd) = estimate(first, right, work, try_back, try_fwd, cap);
                cap = submit(run_start, hi, back, fwd);
            }
            let try_fwd = right_fwd <= cap;
            let try_back = EXPAND && right_back <= cap;
            if try_fwd || try_back {
                let lo = run_end - d;
                let u = seq[lo];
                let mp = heads[u];
                let rx = if try_back { mp.max(release(seq[lo + 1])) } else { mp };
                let left = (mp, rx, release(u), job_tail(u), pt[u]);
                let work = end.saturating_sub(mp);
                let (back, fwd) = estimate(left, last, work, try_back, try_fwd, cap);
                cap = submit(run_end, lo, fwd, back);
            }
        }
        // Whole-block moves change both boundary arcs. Keep both visits
        // and the original direction order for expanded neighborhoods.
        if max_dist == block_len - 1 {
            let work = end.saturating_sub(start);
            let (back, fwd) = estimate(first, last, work, true, true, cap);
            submit(run_start, run_end, back, if EXPAND { fwd } else { None });
            submit(run_end, run_start, fwd, if EXPAND { back } else { None });
        }
    }
    if OUTSIDE && iter % 3 == 0 {
        // Move a critical operation entirely out of its tight machine block.
        for &(from, earlier) in &[(run_start + 1, true), (run_end - 1, false)] {
            let u = seq[from];
            let mut work = pt[u];
            let room = if earlier { from } else { seq.len() - 1 - from };
            for dist in 1..=room.min(12) {
                let to = if earlier { from - dist } else { from + dist };
                let v = seq[to];
                work += pt[v];
                if dist < 2 {
                    continue;
                }
                let feasible = if earlier {
                    let jp = job_pred[u];
                    jp == NONE_USIZE || heads[jp] < heads[v] + pt[v]
                } else {
                    let js = us(job_succ[u]);
                    js >= job_pred.len() || tails[js] <= tails[v]
                };
                if !feasible {
                    break;
                }
                let estimate = if earlier {
                    estimate_block_insertion_forward(
                        to,
                        from,
                        seq,
                        heads,
                        tails,
                        pt,
                        work,
                        job_pred,
                        job_succ,
                        machine_pred,
                        machine_succ,
                    )
                } else {
                    estimate_block_insertion_backward(
                        from,
                        to,
                        seq,
                        heads,
                        tails,
                        pt,
                        work,
                        job_pred,
                        job_succ,
                        machine_pred,
                        machine_succ,
                    )
                };
                let score = estimate.saturating_sub(div_bonus);
                if score > *best_move_key { continue; }
                let x = node_local[u];
                let y = node_local[v];
                let b = x.max(y);
                let expiry = tabu_expiry[pair_base + b * (b - 1) / 2 + x.min(y)];
                take_adj_move(
                    expiry <= iter || estimate < best_global_mk,
                    score,
                    (m, from, to, estimate),
                    best_move_key,
                    best_move,
                    best_tie_n,
                    tseed,
                );
            }
        }
    }

}

#[allow(dead_code)]
fn sbp_try_reorder_machine(
    ds: &mut DisjSchedule,
    buf: &mut EvalBuf,
    m: usize,
    cur_mk: u32,
    b: &mut SbpBuf,
) -> Option<(u32, usize)> {
    let k = ds.machine_seq[m].len();
    if k < 3 { return None; }
    if !sbp_heads_tails_excl(ds, m, b) { return None; }
    b.nodes.clear();
    b.nodes.extend_from_slice(&ds.machine_seq[m]);
    b.r.clear();
    b.p.clear();
    b.q.clear();
    for &nd in &b.nodes {
        b.r.push(b.head[nd]);
        b.p.push(ds.node_pt[nd]);
        b.q.push(b.tail[nd]);
    }
    let mut cur_val = 0u32;
    {
        let mut t = 0u32;
        for i in 0..k {
            let s = if t > b.r[i] { t } else { b.r[i] };
            let e = s.saturating_add(b.p[i]);
            let c = e.saturating_add(b.q[i]);
            if c > cur_val { cur_val = c; }
            t = e;
        }
    }
    let (r, p, q) = (b.r.clone(), b.p.clone(), b.q.clone());
    let val = sbp_carlier(&r, &p, &q, b, sbp_node_budget(ds.n))?;
    if val >= cur_val { return None; }
    b.saved_seq.clear();
    b.saved_seq.extend_from_slice(&ds.machine_seq[m]);
    for pos in 0..k { ds.machine_seq[m][pos] = b.nodes[b.best_order[pos]]; }
    match eval_disj(ds, buf) {
        Some((new_mk, new_node)) if new_mk < cur_mk => Some((new_mk, new_node)),
        _ => {
            ds.machine_seq[m].clear();
            ds.machine_seq[m].extend_from_slice(&b.saved_seq);
            None
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct NodeInfo {
    pt: u32,
    js: u32,
    ms: u32,
}

#[repr(C, align(8))]
#[derive(Clone, Copy)]
struct SuccPair {
    js: u32,
    ms: u32,
}

struct TabuPrep {
    indeg_base: Vec<u32>,
    indeg: Vec<u32>,
    job_succ_s: Vec<u32>,
    machine_succ_s: Vec<u32>,
    pred_s: Vec<u32>,
    job_pred_s: Vec<u32>,
    machine_pred_s: Vec<u32>,
    info: Vec<NodeInfo>,
    succ: Vec<SuccPair>,
    pt_s: Vec<u32>,
    dirty: Vec<usize>,
    dirty_mark: Vec<bool>,
    joint_sinks: Vec<usize>,
    full: bool,
}

impl TabuPrep {
    fn new(ds: &DisjSchedule) -> Self {
        let n = ds.n;
        let mut job_succ_s = Vec::with_capacity(n + 1);
        for i in 0..n { let js = ds.job_succ[i]; job_succ_s.push(if js == NONE_USIZE { n as u32 } else { js as u32 }); }
        job_succ_s.push(n as u32);
        let mut job_pred_s = vec![u32::MAX; n + 1];
        for i in 0..n {
            let js = job_succ_s[i] as usize;
            if js < n { job_pred_s[js] = i as u32; }
        }
        let mut pt_s = Vec::with_capacity(n + 1);
        pt_s.extend_from_slice(&ds.node_pt);
        pt_s.push(0);
        let mut info = Vec::with_capacity(n + 1);
        for i in 0..n {
            info.push(NodeInfo { pt: pt_s[i], js: job_succ_s[i], ms: n as u32 });
        }
        info.push(NodeInfo { pt: 0, js: n as u32, ms: n as u32 });
        let succ = info.iter().map(|x| SuccPair { js: x.js, ms: x.ms }).collect();
        Self {
            indeg_base: vec![0u32; n + 1],
            indeg: vec![0u32; n + 1],
            job_succ_s,
            machine_succ_s: vec![n as u32; n + 1],
            pred_s: vec![u32::MAX; n + 1],
            job_pred_s,
            machine_pred_s: vec![u32::MAX; n + 1],
            info,
            succ,
            pt_s,
            dirty: Vec::with_capacity(8),
            dirty_mark: vec![false; ds.num_machines],
            joint_sinks: Vec::with_capacity(ds.num_machines.min(ds.num_jobs)),
            full: true,
        }
    }

    #[inline]
    fn mark(&mut self, m: usize) {
        if !self.dirty_mark[m] {
            self.dirty_mark[m] = true;
            self.dirty.push(m);
        }
    }

    #[inline]
    fn mark_all(&mut self) {
        self.joint_sinks.clear();
        self.full = true;
    }

    fn sync(&mut self, ds: &DisjSchedule) {
        let n = ds.n;
        if self.full {
            for i in 0..n { self.indeg_base[i] = ds.indeg_job[i] as u32; }
            self.indeg_base[n] = u32::MAX;
            self.machine_succ_s.fill(n as u32);
            self.machine_pred_s.fill(u32::MAX);
            for i in 0..=n { self.info[i].ms = n as u32; self.succ[i].ms = n as u32; }
            for seq in &ds.machine_seq {
                if seq.is_empty() { continue; }
                let mut prev = seq[0];
                for &v in &seq[1..] {
                    self.machine_succ_s[prev] = v as u32;
                    self.info[prev].ms = v as u32;
                    self.succ[prev].ms = v as u32;
                    self.machine_pred_s[v] = prev as u32;
                    self.indeg_base[v] += 1;
                    prev = v;
                }
                self.machine_succ_s[prev] = n as u32;
                self.info[prev].ms = n as u32;
                self.succ[prev].ms = n as u32;
            }
            self.full = false;
            for &m in &self.dirty { self.dirty_mark[m] = false; }
            self.dirty.clear();
            return;
        }
        for &m in &self.dirty {
            self.dirty_mark[m] = false;
            let seq = &ds.machine_seq[m];
            let len = seq.len();
            for k in 0..len {
                let v = seq[k];
                let ms = if k + 1 < len { seq[k + 1] as u32 } else { n as u32 };
                self.machine_succ_s[v] = ms;
                self.info[v].ms = ms;
                self.succ[v].ms = ms;
                self.machine_pred_s[v] = if k > 0 { seq[k - 1] as u32 } else { u32::MAX };
                self.indeg_base[v] = ds.indeg_job[v] as u32 + if k > 0 { 1 } else { 0 };
            }
        }
        self.dirty.clear();
    }
}

fn eval_disj_tabu(ds: &DisjSchedule, buf: &mut EvalBuf, prep: &mut TabuPrep) -> Option<(u32, usize)> {
    prep.sync(ds);
let n = ds.n;
    debug_assert!(prep.job_succ_s.len() == n + 1 && prep.machine_succ_s.len() == n + 1 && prep.pt_s.len() == n + 1);
    debug_assert!(prep.indeg.len() == n + 1 && prep.indeg_base.len() == n + 1);
    prep.indeg.clone_from_slice(&prep.indeg_base);
    if buf.start.len() != n + 1 { buf.start.resize(n + 1, 0); }
    if prep.pred_s.len() != n + 1 { prep.pred_s.resize(n + 1, u32::MAX); }
    if buf.stack.len() != n { buf.stack.resize(n, 0); }
    if buf.topo.len() != n { buf.topo.resize(n, 0); }
    buf.start.fill(0);
    let indeg = prep.indeg.as_mut_ptr();
    let start = buf.start.as_mut_ptr();
    let best_pred = prep.pred_s.as_mut_ptr();
    let info = prep.info.as_ptr();
    let ord = indeg;
    let job_pred = prep.job_pred_s.as_ptr();
    let machine_pred = prep.machine_pred_s.as_ptr();
    let stack = buf.stack.as_mut_ptr();
    let topo = buf.topo.as_mut_ptr();
    let mut sp = 0usize;
    for j in 0..ds.num_jobs {
        let i = ds.job_offsets[j];
        if i < ds.job_offsets[j + 1] {
            unsafe {
                if *indeg.add(i) == 0 { *stack.add(sp) = i; sp += 1; }
            }
        }
    }
    let mut processed = 0usize;
    let mut mk = 0u32;
    let mut mk_node = 0usize;
    while sp > 0 {
        sp -= 1;
        unsafe {
            let u = *stack.add(sp);
            *topo.add(processed) = u;
            *ord.add(u) = processed as u32;
            processed += 1;
            let rec = *info.add(u);
            let end_u = (*start.add(u)).saturating_add(rec.pt);
            let gt = end_u > mk;
            mk = if gt { end_u } else { mk };
            mk_node = if gt { u } else { mk_node };

            let js = rec.js as usize;
            let s = *start.add(js);
            let upd = s < end_u;
            *start.add(js) = if upd { end_u } else { s };
            let d = (*indeg.add(js)).saturating_sub(1);
            *indeg.add(js) = d;
            *stack.add(sp) = js;
            sp += (d == 0) as usize;

            let ms = rec.ms as usize;
            let s = *start.add(ms);
            let upd = s < end_u;
            *start.add(ms) = if upd { end_u } else { s };
            let d = (*indeg.add(ms)).saturating_sub(1);
            *indeg.add(ms) = d;
            *stack.add(sp) = ms;
            sp += (d == 0) as usize;
        }
    }
    if processed != n { return None; }
    unsafe {
        let mut u = mk_node;
        let mut guard = 0usize;
        while u < n && guard < n {
            guard += 1;
            let jp = *job_pred.add(u);
            let mp = *machine_pred.add(u);
            let mut head = 0u32;
            let mut p = u32::MAX;
            let jp_ok = (jp as usize) < n;
            let mp_ok = (mp as usize) < n;
            if jp_ok && mp_ok {
                let a;
                let b;
                if *ord.add(jp as usize) < *ord.add(mp as usize) { a = jp; b = mp; } else { a = mp; b = jp; }
                let ea = (*start.add(a as usize)).saturating_add((*info.add(a as usize)).pt);
                if head < ea { head = ea; p = a; }
                let eb = (*start.add(b as usize)).saturating_add((*info.add(b as usize)).pt);
                if head < eb { p = b; }
            } else if jp_ok {
                let ea = (*start.add(jp as usize)).saturating_add((*info.add(jp as usize)).pt);
                if head < ea { p = jp; }
            } else if mp_ok {
                let ea = (*start.add(mp as usize)).saturating_add((*info.add(mp as usize)).pt);
                if head < ea { p = mp; }
            }
            *best_pred.add(u) = p;
            if p == u32::MAX { break; }
            u = p as usize;
        }
    }
    Some((mk, mk_node))
}

fn restore_tabu_best(
    ds: &mut DisjSchedule,
    best_seq: &[Vec<usize>],
    current_pos: &mut [usize],
    node_machine: &mut [usize],
    machine_pred_node: &mut [usize],
    buf: &mut EvalBuf,
    prep: &mut TabuPrep,
) -> Option<(u32, usize)> {
    for (dst, src) in ds.machine_seq.iter_mut().zip(best_seq.iter()) {
        dst.clear();
        dst.extend_from_slice(src);
    }
    rebuild_machine_pred_nodes(ds, machine_pred_node);
    for m in 0..ds.num_machines {
        for (i, &node) in ds.machine_seq[m].iter().enumerate() {
            current_pos[node] = i;
            node_machine[node] = m;
        }
    }
    prep.mark_all();
    eval_disj_tabu(ds, buf, prep)
}

type HGraph = super::super::js_graph::graph::Graph;
type HModel = super::super::js_graph::model::Model;
fn reload_inc(
    ds: &DisjSchedule, current_pos: &mut [usize], node_machine: &mut [usize], machine_pred_node: &mut [usize],
    prep: &mut TabuPrep, hg: &mut HGraph, hm: &HModel, sinks: &[usize],
) -> Option<(u32, usize)> {
    rebuild_machine_pred_nodes(ds, machine_pred_node);
    let mut sched: Vec<Vec<(usize, u32)>> = (0..ds.num_jobs)
        .map(|j| vec![(0usize, 0u32); ds.job_offsets[j + 1] - ds.job_offsets[j]])
        .collect();
    for m in 0..ds.num_machines {
        for (i, &node) in ds.machine_seq[m].iter().enumerate() {
            current_pos[node] = i;
            node_machine[node] = m;
            sched[ds.node_job[node]][ds.node_op[node]] = (m, i as u32);
        }
    }
    prep.mark_all();
    prep.sync(ds);
    if !hg.load_schedule(hm, &sched) { return None; }
    eval_inc(hg, sinks, &prep.pt_s)
}

fn restore_inc(
    ds: &mut DisjSchedule, best_seq: &[Vec<usize>], current_pos: &mut [usize], node_machine: &mut [usize],
    machine_pred_node: &mut [usize], prep: &mut TabuPrep, hg: &mut HGraph, hm: &HModel, sinks: &[usize],
) -> Option<(u32, usize)> {
    for (dst, src) in ds.machine_seq.iter_mut().zip(best_seq.iter()) {
        dst.clear();
        dst.extend_from_slice(src);
    }
    reload_inc(ds, current_pos, node_machine, machine_pred_node, prep, hg, hm, sinks)
}

#[inline]
fn eval_inc(hg: &mut HGraph, sinks: &[usize], pt: &[u32]) -> Option<(u32, usize)> {
    hg.update_js_heads::<false>()?;
    hg.compute_tails_js();
    // Positive durations force a maximum to an endpoint of both chains.
    // reload_inc supplies all job ends, subsequent moves just the joint ends.
    let mut node = NONE_USIZE;
    let mut mk = 0;
    for &u in sinks {
        let finish = hg.head[u] + pt[u];
        if finish > mk {
            mk = finish;
            node = u;
        }
    }
    hg.makespan = mk;
    (node != NONE_USIZE).then_some((mk, node))
}

#[inline]
fn walk_crit(
    head: &[u32], pt: &[u32], job_pred: &[usize], mach_pred: &[usize], mk_node: usize,
    node_machine: &[usize], current_pos: &[usize], crit_cnt: &mut [usize], crit_flat: &mut [usize],
    crit_ml: usize, job_first: bool,
) {
    let mut u = mk_node;
    while u != NONE_USIZE {
        unsafe {
            let m = *node_machine.get_unchecked(u);
            let c = *crit_cnt.get_unchecked(m);
            *crit_flat.get_unchecked_mut((m + 1) * crit_ml - 1 - c) = *current_pos.get_unchecked(u);
            *crit_cnt.get_unchecked_mut(m) = c + 1;
            let h = *head.get_unchecked(u);
            let jp = *job_pred.get_unchecked(u);
            let mp = *mach_pred.get_unchecked(u);
            let jt = jp != NONE_USIZE && *head.get_unchecked(jp) + *pt.get_unchecked(jp) == h;
            let mt = mp != NONE_USIZE && *head.get_unchecked(mp) + *pt.get_unchecked(mp) == h;
            u = if job_first {
                if jt { jp } else if mt { mp } else { NONE_USIZE }
            } else if mt { mp } else if jt { jp } else { NONE_USIZE };
        }
    }
}


#[inline]
fn fill_crit_path(
    head: &[u32], pt: &[u32], job_pred: &[usize], mach_pred: &[usize], mk_node: usize,
    pred_s: &mut [u32], path: &mut Vec<usize>, job_first: bool,
) {
    path.clear();
    let mut u = mk_node;
    while u != NONE_USIZE {
        path.push(u);
        let h = head[u];
        let jp = job_pred[u];
        let mp = mach_pred[u];
        let jt = jp != NONE_USIZE && head[jp] + pt[jp] == h;
        let mt = mp != NONE_USIZE && head[mp] + pt[mp] == h;
        let p = if job_first {
            if jt { jp } else if mt { mp } else { NONE_USIZE }
        } else if mt { mp } else if jt { jp } else { NONE_USIZE };
        pred_s[u] = if p == NONE_USIZE { u32::MAX } else { p as u32 };
        u = p;
    }
}

fn tabu_search_phase_legacy(pre: &Pre, challenge: &Challenge, base_sol: &Solution, max_iterations: usize, tenure_base: usize) -> Result<Option<(Solution, u32)>> {
    let mut ds = build_disj_from_solution(pre, challenge, base_sol)?;
    let mut buf = EvalBuf::new(ds.n); let n = ds.n;
    let mut prep = TabuPrep::new(&ds);
    let Some((initial_mk, mut mk_node)) = eval_disj_tabu(&ds, &mut buf, &mut prep) else { return Ok(None) };
    let mut cur_mk = initial_mk; let mut best_global_mk = initial_mk; let mut best_global_machine_seq = ds.machine_seq.clone();
    let tenure = tenure_base.max(5); let tenure_delta = (tenure/3).max(2);
    let max_no_improve = (max_iterations / 2).max(60);
    let mut pair_offsets = vec![0usize; ds.num_machines + 1];
    let mut node_local = vec![0usize; n];
    let mut current_pos = vec![0usize; n];
    let mut node_machine = vec![0usize; n];
    for m in 0..ds.num_machines {
        let seq = &ds.machine_seq[m];
        for (i, &node) in seq.iter().enumerate() {
            node_local[node] = i;
            current_pos[node] = i;
            node_machine[node] = m;
        }
        let len = seq.len();
        pair_offsets[m + 1] = pair_offsets[m] + len.saturating_mul(len.saturating_sub(1)) / 2;
    }
    let mut tabu_expiry = vec![0usize; pair_offsets[ds.num_machines]];
    let mut no_improve = 0usize;
    let mut pseed: u64 = (challenge.seed[0] as u64).wrapping_mul(0x9E3779B97F4A7C15) ^ (initial_mk as u64).wrapping_shl(16) ^ (n as u64).wrapping_mul(0x517CC1B727220A95);
    let mut tseed: u64 = ((challenge.seed[0] as u64).wrapping_mul(0xD1B54A32D192ED03)
        ^ (initial_mk as u64).wrapping_mul(0xA24BAED4963EE407)
        ^ (n as u64).wrapping_shl(32)) | 1;
    let mut tail = vec![0u32; n + 1];
    let mut machine_pred_node = vec![NONE_USIZE; n]; let mut job_pred_node = vec![NONE_USIZE; n];
    let mut crit_pos_by_machine: Vec<Vec<usize>> = (0..ds.num_machines).map(|_| Vec::new()).collect();
    let mut crit_pos_machines: Vec<usize> = Vec::with_capacity(ds.num_machines);
    let mut machine_last_pick = vec![0usize; ds.num_machines];
    let mut best_global_pos = node_local.clone();
    let mut guided_kicks: Vec<(u32, usize, usize)> = Vec::with_capacity(ds.num_machines);
    let mut guided_used_machine = vec![0u8; ds.num_machines];
    for j in 0..ds.num_jobs { let base = ds.job_offsets[j]; let end = ds.job_offsets[j+1]; for k in (base+1)..end { job_pred_node[k] = k-1; } }
    rebuild_machine_pred_nodes(&ds, &mut machine_pred_node);
    let kick_step = (max_no_improve / 4).max(1); let diversify_threshold = (max_no_improve/3).max(20); let diversify_unit = (pre.avg_op_min * (0.10 + 0.16*pre.jobshopness + 0.06*pre.high_flex)).max(1.0) as u32; let mut kicks_left = 4usize;
    for iter in 0..max_iterations {
        if no_improve >= max_no_improve {
            if kicks_left == 0 { break; }
            no_improve = 0; kicks_left -= 1; tabu_expiry.fill(0);
            let Some((mk, node)) = restore_tabu_best(&mut ds, &best_global_machine_seq, &mut current_pos, &mut node_machine, &mut machine_pred_node, &mut buf, &mut prep) else { break };
            cur_mk = mk; mk_node = node;
            continue;
        }
        let kick_ord = if kick_step > 0 { no_improve / kick_step } else { 0 };
        if no_improve > 0 && no_improve % kick_step == 0 && kicks_left > 0 && kick_ord <= 4 {
            let use_base_first = kick_ord % 2 == 1;
            let ref_first = if use_base_first { &node_local[..] } else { &best_global_pos[..] };
            let ref_second = if use_base_first { &best_global_pos[..] } else { &node_local[..] };
            collect_guided_kick_moves(&ds, &prep.pred_s, mk_node, &current_pos, &node_machine, ref_first, &mut guided_used_machine, &mut guided_kicks);
            let ref_pos = if guided_kicks.is_empty() {
                collect_guided_kick_moves(&ds, &prep.pred_s, mk_node, &current_pos, &node_machine, ref_second, &mut guided_used_machine, &mut guided_kicks);
                ref_second
            } else {
                ref_first
            };
            if !guided_kicks.is_empty() {
                guided_kicks.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)).then_with(|| a.2.cmp(&b.2)));
                let num_kicks = (2 + 1).min(4);
                let mut applied = 0usize;
                for &(_, m, pos) in &guided_kicks {
                    if applied >= num_kicks { break; }
                    if pos + 1 >= ds.machine_seq[m].len() { continue; }
                    let node_a = ds.machine_seq[m][pos];
                    let node_b = ds.machine_seq[m][pos + 1];
                    if ref_pos[node_a] <= ref_pos[node_b] { continue; }
                    ds.machine_seq[m].swap(pos, pos + 1);
                    prep.mark(m);
                    current_pos[node_a] = pos + 1;
                    current_pos[node_b] = pos;
                    machine_last_pick[m] = iter;
                    applied += 1;
                }
            }
            kicks_left -= 1;
            no_improve += 1;
            rebuild_machine_pred_nodes(&ds, &mut machine_pred_node);
            match eval_disj_tabu(&ds, &mut buf, &mut prep) {
                Some((mk, node)) => { cur_mk = mk; mk_node = node; }
                None => {
                    match restore_tabu_best(&mut ds, &best_global_machine_seq, &mut current_pos, &mut node_machine, &mut machine_pred_node, &mut buf, &mut prep) {
                        Some((mk, node)) => { cur_mk = mk; mk_node = node; }
                        None => break,
                    }
                }
            }
            continue;
        }
        if iter > 0 { if cur_mk < best_global_mk { best_global_mk = cur_mk; best_global_machine_seq.clone_from(&ds.machine_seq); rebuild_machine_pos_map(&best_global_machine_seq, &mut best_global_pos); no_improve = 0; } else { no_improve += 1; } }

        debug_assert_eq!(buf.topo.len(), n);
        debug_assert!(tail.len() == n + 1 && tail[n] == 0);
        {
            let topo = buf.topo.as_ptr();
            let succ = prep.succ.as_ptr();
            let pt = prep.pt_s.as_ptr();
            let tail_p = tail.as_mut_ptr();
            for idx in (0..n).rev() {
                unsafe {
                    let nd = *topo.add(idx);
                    let rec = *succ.add(nd);
                    let js = rec.js as usize;
                    let ms = rec.ms as usize;
                    let t_js = (*pt.add(js)).saturating_add(*tail_p.add(js));
                    let t_ms = (*pt.add(ms)).saturating_add(*tail_p.add(ms));
                    *tail_p.add(nd) = if t_ms > t_js { t_ms } else { t_js };
                }
            }
        }
        for &m in &crit_pos_machines { crit_pos_by_machine[m].clear(); }
        crit_pos_machines.clear();
        let mut u = mk_node;
        while u != NONE_USIZE {
            let m = node_machine[u];
            if crit_pos_by_machine[m].is_empty() { crit_pos_machines.push(m); }
            crit_pos_by_machine[m].push(current_pos[u]);
            let p = prep.pred_s[u];
            u = if p == u32::MAX { NONE_USIZE } else { p as usize };
        }
        let tail_incl: Vec<u32> = (0..=n).map(|u| tail[u] + prep.pt_s[u]).collect();
        let diversify = ((no_improve.saturating_sub(diversify_threshold) as f64) / (max_no_improve.saturating_sub(diversify_threshold).max(1) as f64)).clamp(0.0, 1.0);
        let div_scale = (diversify_unit as f64) * diversify;
        let use_insertions = n <= 5000 || no_improve >= diversify_threshold / 2;
        let mut best_move: Option<(usize,usize,usize,u32)> = None; let mut best_move_key = u32::MAX;
        let mut relaxed_move: Option<(usize,usize,usize,u32)> = None; let mut relaxed_key = u32::MAX;
        let mut best_tie_n = 0u64; let mut relaxed_tie_n = 0u64;
        for m in 0..ds.num_machines {
            let positions = &mut crit_pos_by_machine[m];
            if positions.len() < 2 { continue; }
            positions.sort_unstable();
            let seq = &ds.machine_seq[m];
            let mut run_start = positions[0];
            let mut run_end = positions[0];
            let mut prev_pos = positions[0];
            let mut prev_node = seq[prev_pos];
            for idx in 1..positions.len() {
                let pos = positions[idx];
                let node = seq[pos];
                if pos == prev_pos + 1 && buf.start[node] == buf.start[prev_node].saturating_add(ds.node_pt[prev_node]) {
                    run_end = pos;
                } else {
                    if run_end > run_start {
                        consider_n5_block::<false,false,_,_>(
                            m, run_start, run_end, seq, iter, use_insertions, best_global_mk, div_scale,
                            &buf.start, &tail_incl, &prep.pt_s, &job_pred_node, &prep.job_succ_s, &machine_pred_node, &prep.machine_succ_s,
                            &node_local, &pair_offsets, &tabu_expiry, &machine_last_pick,
                            &mut best_move_key, &mut best_move, &mut best_tie_n,
                            &mut relaxed_key, &mut relaxed_move, &mut relaxed_tie_n, &mut tseed,
                        );
                    }
                    run_start = pos;
                    run_end = pos;
                }
                prev_pos = pos;
                prev_node = node;
            }
            if run_end > run_start {
                consider_n5_block::<false,false,_,_>(
                    m, run_start, run_end, seq, iter, use_insertions, best_global_mk, div_scale,
                    &buf.start, &tail_incl, &prep.pt_s, &job_pred_node, &prep.job_succ_s, &machine_pred_node, &prep.machine_succ_s,
                    &node_local, &pair_offsets, &tabu_expiry, &machine_last_pick,
                    &mut best_move_key, &mut best_move, &mut best_tie_n,
                    &mut relaxed_key, &mut relaxed_move, &mut relaxed_tie_n, &mut tseed,
                );
            }
        }
        let chosen = best_move.or(relaxed_move);
        match chosen {
            Some((m,from,to,_est)) => {
                let node_a=ds.machine_seq[m][from]; let node_b=ds.machine_seq[m][to];
                relocate_machine_seq(&mut ds.machine_seq[m], from, to);
                prep.mark(m);
                let (lo, hi) = if from < to { (from, to) } else { (to, from) };
                for i in lo..=hi { current_pos[ds.machine_seq[m][i]] = i; }
                machine_last_pick[m] = iter;
                let seq = &ds.machine_seq[m];
                let prev = if lo > 0 { seq[lo - 1] } else { NONE_USIZE };
                machine_pred_node[seq[lo]] = prev;
                for i in (lo + 1)..=hi { machine_pred_node[seq[i]] = seq[i - 1]; }
                if hi + 1 < seq.len() { machine_pred_node[seq[hi + 1]] = seq[hi]; }
                pseed^=pseed.wrapping_shl(13); pseed^=pseed.wrapping_shr(7); pseed^=pseed.wrapping_shl(17);
                let offset=(pseed%((2*tenure_delta+1) as u64)) as usize;
                let progress=(iter as f64)/(max_iterations as f64); let late_bonus=if progress>0.6{((progress-0.6)*10.0) as usize}else{0};
                let this_tenure=(tenure+offset+late_bonus).saturating_sub(tenure_delta);
                let la = node_local[node_a]; let lb = node_local[node_b];
                let (a, b) = if la < lb { (la, lb) } else { (lb, la) };
                let tabu_idx = pair_offsets[m] + b * (b - 1) / 2 + a;
                tabu_expiry[tabu_idx] = iter + this_tenure;
                match eval_disj_tabu(&ds, &mut buf, &mut prep) {
                    Some((mk, node)) => { cur_mk = mk; mk_node = node; }
                    None => {
                        match restore_tabu_best(&mut ds, &best_global_machine_seq, &mut current_pos, &mut node_machine, &mut machine_pred_node, &mut buf, &mut prep) {
                            Some((mk, node)) => { cur_mk = mk; mk_node = node; }
                            None => break,
                        }
                    }
                }
            }
            None => break,
        }
    }
    if cur_mk < best_global_mk { best_global_mk = cur_mk; best_global_machine_seq.clone_from(&ds.machine_seq); rebuild_machine_pos_map(&best_global_machine_seq, &mut best_global_pos); }
    if best_global_mk >= initial_mk { return Ok(None); }
    ds.machine_seq = best_global_machine_seq;
    let Some((mk_final,_)) = eval_disj(&ds, &mut buf) else { return Ok(None) };
    let sol = disj_to_solution(pre, &ds, &buf.start)?;
    Ok(Some((sol, mk_final)))
}

fn tabu_search_phase(pre: &Pre, challenge: &Challenge, seed: &Solution, budget: usize, tenure: usize) -> Result<Option<(Solution,u32)>> {
    tabu_search_variant::<false,false>(pre,challenge,seed,budget,tenure)
}
fn tabu_search_variant<const EXPAND:bool, const OUTSIDE:bool>(pre: &Pre, challenge: &Challenge, base_sol: &Solution, max_iterations: usize, tenure_base: usize) -> Result<Option<(Solution, u32)>> {
    let mut ds = build_disj_from_solution(pre, challenge, base_sol)?;
    if ds.node_pt.iter().any(|&p| p == 0) { return tabu_search_phase_legacy(pre, challenge, base_sol, max_iterations, tenure_base); }
    let bound = pre.fixed_bound.unwrap_or_else(|| job_shop_lower_bound(pre, challenge.num_machines));
    let stop_at = bound.max(pre.stop_at);
    let cp_job_first = true;
    let mut buf = EvalBuf::new(ds.n); let n = ds.n;
    let mut prep = TabuPrep::new(&ds);
    let Some((initial_mk, _)) = eval_disj_tabu(&ds, &mut buf, &mut prep) else { return Ok(None) };
    let mut cur_mk: u32; let mut mk_node: usize;
    let mut best_global_mk = initial_mk; let mut best_global_machine_seq = ds.machine_seq.clone();
    let tenure = tenure_base.max(5); let tenure_delta = (tenure/3).max(2);
    let max_no_improve = (max_iterations / 2).max(60);
    let mut pair_offsets = vec![0usize; ds.num_machines + 1];
    let mut node_local = vec![0usize; n];
    let mut current_pos = vec![0usize; n];
    let mut node_machine = vec![0usize; n];
    for m in 0..ds.num_machines {
        let seq = &ds.machine_seq[m];
        for (i, &node) in seq.iter().enumerate() {
            node_local[node] = i;
            current_pos[node] = i;
            node_machine[node] = m;
        }
        let len = seq.len();
        pair_offsets[m + 1] = pair_offsets[m] + len.saturating_mul(len.saturating_sub(1)) / 2;
    }
    let mut tabu_expiry = vec![0usize; pair_offsets[ds.num_machines]];
    let mut no_improve = 0usize;
    let mut pseed: u64 = (challenge.seed[0] as u64).wrapping_mul(0x9E3779B97F4A7C15) ^ (initial_mk as u64).wrapping_shl(16) ^ (n as u64).wrapping_mul(0x517CC1B727220A95);
    let mut tseed: u64 = ((challenge.seed[0] as u64).wrapping_mul(0xD1B54A32D192ED03)
        ^ (initial_mk as u64).wrapping_mul(0xA24BAED4963EE407)
        ^ (n as u64).wrapping_shl(32)) | 1;
    let mut machine_pred_node = vec![NONE_USIZE; n]; let mut job_pred_node = vec![NONE_USIZE; n];
    let mut crit_blocks = vec![Vec::<(usize, usize)>::new(); ds.num_machines];
    let mut machine_last_pick = vec![0usize; ds.num_machines];
    let mut best_global_pos = node_local.clone();
    let mut guided_kicks: Vec<(u32, usize, usize)> = Vec::with_capacity(ds.num_machines);
    let mut guided_used_machine = vec![0u8; ds.num_machines];
    for j in 0..ds.num_jobs { let base = ds.job_offsets[j]; let end = ds.job_offsets[j+1]; for k in (base+1)..end { job_pred_node[k] = k-1; } }
    rebuild_machine_pred_nodes(&ds, &mut machine_pred_node);
    let hm = HModel::build(challenge);
    let mut hg = HGraph::new(&hm);
    if ds.node_pt.iter().all(|&p| u16::try_from(p).is_ok())
        && ds.node_pt.iter().map(|&p| u64::from(p)).sum::<u64>() <= u64::from(u32::MAX)
    {
        hg.enable_js_rank_distances();
    }
    let sinks: Vec<usize> = (0..n).filter(|&u| ds.job_succ[u] == NONE_USIZE).collect();
    let mut path_buf: Vec<usize> = Vec::with_capacity(ds.num_machines * 8);
    match reload_inc(&ds, &mut current_pos, &mut node_machine, &mut machine_pred_node, &mut prep, &mut hg, &hm, &sinks) {
        Some((mk0, node0)) => { cur_mk = mk0; mk_node = node0; }
        None => return Ok(None),
    }
    let kick_step = (max_no_improve / 4).max(1); let diversify_threshold = (max_no_improve/3).max(20); let diversify_unit = (pre.avg_op_min * (0.10 + 0.16*pre.jobshopness + 0.06*pre.high_flex)).max(1.0) as u32; let mut kicks_left = 4usize;
    let limit = if (1..=5000).contains(&n) && max_iterations >= 200_000 { max_iterations * 5 / 8 } else { max_iterations };
    for iter in 0..limit {
        // The post-loop epilogue saves the last move and re-evaluates the DAG.
        if u64::from(cur_mk) <= stop_at { break; }
        if no_improve >= max_no_improve {
            if kicks_left == 0 { break; }
            no_improve = 0; kicks_left -= 1; tabu_expiry.fill(0);
            let Some((mk, node)) = restore_inc(&mut ds, &best_global_machine_seq, &mut current_pos, &mut node_machine, &mut machine_pred_node, &mut prep, &mut hg, &hm, &sinks) else { break };
            cur_mk = mk; mk_node = node;
            continue;
        }
        let kick_ord = if kick_step > 0 { no_improve / kick_step } else { 0 };
        if no_improve > 0 && no_improve % kick_step == 0 && kicks_left > 0 && kick_ord <= 4 {
            let use_base_first = kick_ord % 2 == 1;
            let ref_first = if use_base_first { &node_local[..] } else { &best_global_pos[..] };
            let ref_second = if use_base_first { &best_global_pos[..] } else { &node_local[..] };
            fill_crit_path(&hg.head, &prep.pt_s, &job_pred_node, &machine_pred_node, mk_node, &mut prep.pred_s, &mut path_buf, cp_job_first);
            collect_guided_kick_moves(&ds, &prep.pred_s, mk_node, &current_pos, &node_machine, ref_first, &mut guided_used_machine, &mut guided_kicks);
            let ref_pos = if guided_kicks.is_empty() {
                collect_guided_kick_moves(&ds, &prep.pred_s, mk_node, &current_pos, &node_machine, ref_second, &mut guided_used_machine, &mut guided_kicks);
                ref_second
            } else {
                ref_first
            };
            if !guided_kicks.is_empty() {
                guided_kicks.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)).then_with(|| a.2.cmp(&b.2)));
                let num_kicks = (2 + 1).min(4);
                let mut applied = 0usize;
                for &(_, m, pos) in &guided_kicks {
                    if applied >= num_kicks { break; }
                    if pos + 1 >= ds.machine_seq[m].len() { continue; }
                    let node_a = ds.machine_seq[m][pos];
                    let node_b = ds.machine_seq[m][pos + 1];
                    if ref_pos[node_a] <= ref_pos[node_b] { continue; }
                    ds.machine_seq[m].swap(pos, pos + 1);
                    prep.mark(m);
                    current_pos[node_a] = pos + 1;
                    current_pos[node_b] = pos;
                    machine_last_pick[m] = iter;
                    applied += 1;
                }
            }
            kicks_left -= 1;
            no_improve += 1;
            rebuild_machine_pred_nodes(&ds, &mut machine_pred_node);
            prep.mark_all();
            match reload_inc(&ds, &mut current_pos, &mut node_machine, &mut machine_pred_node, &mut prep, &mut hg, &hm, &sinks) {
                Some((mk, node)) => { cur_mk = mk; mk_node = node; }
                None => {
                    match restore_inc(&mut ds, &best_global_machine_seq, &mut current_pos, &mut node_machine, &mut machine_pred_node, &mut prep, &mut hg, &hm, &sinks) {
                        Some((mk, node)) => { cur_mk = mk; mk_node = node; }
                        None => break,
                    }
                }
            }
            continue;
        }
        if iter > 0 { if cur_mk < best_global_mk { best_global_mk = cur_mk; best_global_machine_seq.clone_from(&ds.machine_seq); rebuild_machine_pos_map(&best_global_machine_seq, &mut best_global_pos); no_improve = 0; } else { no_improve += 1; } }

        // Positive durations make each tight machine run contiguous on
        // the chosen path. A job arc can also be the same machine arc.
        let mut u = mk_node;
        let mut high = u;
        loop {
            let jp = job_pred_node[u];
            let mp = machine_pred_node[u];
            let prev = if jp != NONE_USIZE
                && hg.head[jp].saturating_add(prep.pt_s[jp]) == hg.head[u] {
                jp
            } else {
                mp
            };
            if prev != mp || prev == NONE_USIZE {
                if u != high {
                    crit_blocks[node_machine[u]].push((current_pos[u], current_pos[high]));
                }
                if prev == NONE_USIZE { break; }
                high = prev;
            }
            u = prev;
        }
        let diversify = ((no_improve.saturating_sub(diversify_threshold) as f64) / (max_no_improve.saturating_sub(diversify_threshold).max(1) as f64)).clamp(0.0, 1.0);
        let div_scale = (diversify_unit as f64) * diversify;
        let use_insertions = n <= 5000 || no_improve >= diversify_threshold / 2;
        let mut best_move: Option<(usize,usize,usize,u32)> = None; let mut best_move_key = u32::MAX;
        let mut relaxed_move: Option<(usize,usize,usize,u32)> = None; let mut relaxed_key = u32::MAX;
        let mut best_tie_n = 0u64; let mut relaxed_tie_n = 0u64;
        // Backtracking collected runs in descending position order.
        for (m, runs) in crit_blocks.iter_mut().enumerate() {
            if runs.is_empty() { continue; }
            let seq = &ds.machine_seq[m];
            while let Some((run_start, run_end)) = runs.pop() {
                consider_n5_block::<EXPAND,OUTSIDE,_,_>(
                    m, run_start, run_end, seq, iter, use_insertions, best_global_mk, div_scale,
                    &hg.head, &hg.qend, &prep.pt_s, &job_pred_node, &prep.job_succ_s, &machine_pred_node, &prep.machine_succ_s,
                    &node_local, &pair_offsets, &tabu_expiry, &machine_last_pick,
                    &mut best_move_key, &mut best_move, &mut best_tie_n,
                    &mut relaxed_key, &mut relaxed_move, &mut relaxed_tie_n, &mut tseed,
                );
            }
        }
        let chosen = best_move.or(relaxed_move);
        match chosen {
            Some((m,from,to,_est)) => {
                let node_a=ds.machine_seq[m][from]; let node_b=ds.machine_seq[m][to];
                let (lo, hi) = if from < to { (from, to) } else { (to, from) };
                let seq = &mut ds.machine_seq[m];
                if hi == lo + 1 {
                    seq.swap(lo, hi);
                    hg.swap_adjacent(node_a as u32, node_b as u32);
                } else {
                    relocate_machine_seq(seq, from, to);
                    hg.relocate_within(node_a, to);
                }
                for i in lo..=hi { current_pos[seq[i]] = i; }
                machine_last_pick[m] = iter;
                // Only the two boundaries and the insertion edge change.
                let split = if from < to { hi } else { lo + 1 };
                for i in [lo, split, hi + 1] {
                    let prev = if i == 0 { NONE_USIZE } else { seq[i - 1] };
                    let next = seq.get(i).copied().unwrap_or(n);
                    if prev != NONE_USIZE { prep.machine_succ_s[prev] = next as u32; }
                    if next < n { machine_pred_node[next] = prev; }
                }
                pseed^=pseed.wrapping_shl(13); pseed^=pseed.wrapping_shr(7); pseed^=pseed.wrapping_shl(17);
                let offset=(pseed%((2*tenure_delta+1) as u64)) as usize;
                let progress=(iter as f64)/(max_iterations as f64); let late_bonus=if progress>0.6{((progress-0.6)*10.0) as usize}else{0};
                let this_tenure=(tenure+offset+late_bonus).saturating_sub(tenure_delta);
                let la = node_local[node_a]; let lb = node_local[node_b];
                let (a, b) = if la < lb { (la, lb) } else { (lb, la) };
                let tabu_idx = pair_offsets[m] + b * (b - 1) / 2 + a;
                tabu_expiry[tabu_idx] = iter + this_tenure;
                // A positive-duration maximum must end both its job and
                // machine. Preserve the original job-end tie order.
                if hi + 1 == seq.len() || prep.joint_sinks.is_empty() {
                    let ms = &prep.machine_succ_s;
                    prep.joint_sinks.clear();
                    prep.joint_sinks.extend(sinks.iter().copied().filter(|&u| ms[u] as usize == n));
                }
                match eval_inc(&mut hg, &prep.joint_sinks, &prep.pt_s) {
                    Some((mk, node)) => { cur_mk = mk; mk_node = node; }
                    None => {
                        match restore_inc(&mut ds, &best_global_machine_seq, &mut current_pos, &mut node_machine, &mut machine_pred_node, &mut prep, &mut hg, &hm, &sinks) {
                            Some((mk, node)) => { cur_mk = mk; mk_node = node; }
                            None => break,
                        }
                    }
                }
            }
            None => break,
        }
    }
    if cur_mk < best_global_mk { best_global_mk = cur_mk; best_global_machine_seq.clone_from(&ds.machine_seq); rebuild_machine_pos_map(&best_global_machine_seq, &mut best_global_pos); }
    if best_global_mk >= initial_mk { return Ok(None); }
    ds.machine_seq = best_global_machine_seq;
    let Some((mk_final,_)) = eval_disj(&ds, &mut buf) else { return Ok(None) };
    let sol = disj_to_solution(pre, &ds, &buf.start)?;
    Ok(Some((sol, mk_final)))
}

#[inline]
fn block_pt_sum(seq: &[usize], pt: &[u32], start: usize, end: usize) -> u32 {
    let mut sum = 0u32;
    for i in start..=end {
        unsafe { sum += at(pt, at(seq, i)); }
    }
    sum
}

#[inline]
fn estimate_block_insertion_forward<Js: NodeIx, Ms: NodeIx>(
    run_start: usize, run_end: usize, seq: &[usize], 
    heads: &[u32], tails: &[u32], pt: &[u32], pt_sum: u32,
    job_pred: &[usize], job_succ: &[Js], 
    machine_pred: &[usize], machine_succ: &[Ms]
) -> u32 {
    unsafe {
        let v = at(seq, run_end);
        let u = at(seq, run_start);
        let w = at(seq, run_end - 1);
        let jp_v = at(job_pred, v);
        let r_jp_v = if jp_v != NONE_USIZE { at(heads, jp_v).saturating_add(at(pt, jp_v)) } else { 0 };
        let mp_u = at(machine_pred, u);
        let r_mp_u = if mp_u != NONE_USIZE { at(heads, mp_u).saturating_add(at(pt, mp_u)) } else { 0 };
        let new_r_v = r_jp_v.max(r_mp_u);
        let js_v = us(at(job_succ, v));
        let q_js_v = if js_v != NONE_USIZE { at(tails, js_v) } else { 0 };
        let jp_u = at(job_pred, u);
        let r_jp_u = if jp_u != NONE_USIZE { at(heads, jp_u).saturating_add(at(pt, jp_u)) } else { 0 };
        let new_r_u = r_jp_u.max(new_r_v.saturating_add(at(pt, v)));
        let js_u = us(at(job_succ, u));
        let q_js_u = if js_u != NONE_USIZE { at(tails, js_u) } else { 0 };
        let js_w = us(at(job_succ, w));
        let q_js_w = if js_w != NONE_USIZE { at(tails, js_w) } else { 0 };
        let ms_v = us(at(machine_succ, v));
        let q_ms_v = if ms_v != NONE_USIZE { at(tails, ms_v) } else { 0 };
        let new_q_w = q_js_w.max(q_ms_v);
        let bound_v = new_r_v.saturating_add(at(pt, v)).saturating_add(q_js_v);
        let bound_block = new_r_v.saturating_add(pt_sum).saturating_add(new_q_w);
        let bound_u = new_r_u.saturating_add(at(pt, u)).saturating_add(q_js_u);
        bound_v.max(bound_block).max(bound_u)
    }
}

#[inline]
fn estimate_block_insertion_backward<Js: NodeIx, Ms: NodeIx>(
    run_start: usize, run_end: usize, seq: &[usize], 
    heads: &[u32], tails: &[u32], pt: &[u32], pt_sum: u32,
    job_pred: &[usize], job_succ: &[Js], 
    machine_pred: &[usize], machine_succ: &[Ms]
) -> u32 {
    unsafe {
        let u = at(seq, run_start);
        let x = at(seq, run_start + 1);
        let v = at(seq, run_end);
        let jp_x = at(job_pred, x);
        let r_jp_x = if jp_x != NONE_USIZE { at(heads, jp_x).saturating_add(at(pt, jp_x)) } else { 0 };
        let mp_u = at(machine_pred, u);
        let r_mp_u = if mp_u != NONE_USIZE { at(heads, mp_u).saturating_add(at(pt, mp_u)) } else { 0 };
        let new_r_x = r_jp_x.max(r_mp_u);
        let jp_u = at(job_pred, u);
        let r_jp_u = if jp_u != NONE_USIZE { at(heads, jp_u).saturating_add(at(pt, jp_u)) } else { 0 };
        let js_u = us(at(job_succ, u));
        let q_js_u = if js_u != NONE_USIZE { at(tails, js_u) } else { 0 };
        let ms_v = us(at(machine_succ, v));
        let q_ms_v = if ms_v != NONE_USIZE { at(tails, ms_v) } else { 0 };
        let new_q_u = q_js_u.max(q_ms_v);
        let jp_v = at(job_pred, v);
        let r_jp_v = if jp_v != NONE_USIZE { at(heads, jp_v).saturating_add(at(pt, jp_v)) } else { 0 };
        let js_v = us(at(job_succ, v));
        let q_js_v = if js_v != NONE_USIZE { at(tails, js_v) } else { 0 };
        let new_q_v = q_js_v.max(at(pt, u).saturating_add(new_q_u));
        let bound_u = r_jp_u.saturating_add(at(pt, u)).saturating_add(new_q_u);
        let bound_block = new_r_x.saturating_add(pt_sum).saturating_add(new_q_u);
        let bound_v = r_jp_v.saturating_add(at(pt, v)).saturating_add(new_q_v);
        bound_u.max(bound_block).max(bound_v)
    }
}

#[inline]
fn estimate_swap_mk<Js: NodeIx, Ms: NodeIx>(u: usize, v: usize, heads: &[u32], tails: &[u32], pt: &[u32], job_pred: &[usize], job_succ: &[Js], machine_pred: &[usize], machine_succ: &[Ms]) -> u32 {
    unsafe {
        let mp_u=at(machine_pred, u); let ms_v=us(at(machine_succ, v)); let jp_v=at(job_pred, v); let jp_u=at(job_pred, u); let js_u=us(at(job_succ, u)); let js_v=us(at(job_succ, v));
        let r_jp_v=if jp_v!=NONE_USIZE{at(heads, jp_v).saturating_add(at(pt, jp_v))}else{0}; let r_mp_u=if mp_u!=NONE_USIZE{at(heads, mp_u).saturating_add(at(pt, mp_u))}else{0};
        let new_r_v=r_jp_v.max(r_mp_u); let r_jp_u=if jp_u!=NONE_USIZE{at(heads, jp_u).saturating_add(at(pt, jp_u))}else{0}; let new_r_u=r_jp_u.max(new_r_v.saturating_add(at(pt, v)));
        let q_js_u=if js_u!=NONE_USIZE{at(tails, js_u)}else{0}; let q_ms_v=if ms_v!=NONE_USIZE{at(tails, ms_v)}else{0};
        let new_q_u=q_js_u.max(q_ms_v); let q_js_v=if js_v!=NONE_USIZE{at(tails, js_v)}else{0}; let new_q_v=q_js_v.max(at(pt, u).saturating_add(new_q_u));
        let path_v=new_r_v.saturating_add(at(pt, v)).saturating_add(new_q_v); let path_u=new_r_u.saturating_add(at(pt, u)).saturating_add(new_q_u);
        path_v.max(path_u)
    }
}

#[inline]
fn relocate_machine_seq(seq: &mut [usize], from: usize, to: usize) {
    if from < to {
        seq[from..=to].rotate_left(1);
    } else if to < from {
        seq[to..=from].rotate_right(1);
    }
}

#[allow(dead_code)]
#[inline]
fn inherit_machine_consensus_order(
    child_seq: &mut Vec<usize>,
    better_seq: &[usize],
    _worse_seq: &[usize],
    elite_machine_seqs: &[&[usize]],
    pos_buf: &mut [usize],
    cross_votes: &mut Vec<u8>,
) {
    let l = better_seq.len();
    if l <= 1 || l != _worse_seq.len() {
        if child_seq.len() != l {
            child_seq.clear();
            child_seq.extend_from_slice(better_seq);
        }
        return;
    }
    if child_seq.len() != l {
        child_seq.clear();
        child_seq.extend_from_slice(better_seq);
    }

    for (idx, &node) in better_seq.iter().enumerate() {
        pos_buf[node] = idx;
    }

    let mat_size = l.saturating_mul(l);
    if cross_votes.len() < mat_size {
        cross_votes.resize(mat_size, 0);
    }
    cross_votes[..mat_size].fill(0);

    for &eseq in elite_machine_seqs {
        for i in 0..eseq.len() {
            let u = eseq[i];
            let u_idx = pos_buf[u];
            if u_idx == NONE_USIZE { continue; }
            for j in (i + 1)..eseq.len() {
                let v = eseq[j];
                let v_idx = pos_buf[v];
                if v_idx != NONE_USIZE {
                    cross_votes[u_idx * l + v_idx] += 1;
                }
            }
        }
    }

    for i in 1..l {
        let mut j = i;
        while j > 0 {
            let u = child_seq[j - 1];
            let v = child_seq[j];
            let u_idx = pos_buf[u];
            let v_idx = pos_buf[v];
            
            let u_before_v = cross_votes[u_idx * l + v_idx];
            let v_before_u = cross_votes[v_idx * l + u_idx];
            
            if v_before_u > u_before_v {
                child_seq.swap(j - 1, j);
                j -= 1;
            } else {
                break;
            }
        }
    }

    for &node in better_seq {
        pos_buf[node] = NONE_USIZE;
    }
}

#[inline]
fn invert_job_bias_guidance(jb: &[f64]) -> Vec<f64> {
    if jb.is_empty() { return Vec::new(); }
    let mean = jb.iter().copied().sum::<f64>() / (jb.len() as f64);
    let mut anti = Vec::with_capacity(jb.len());
    for &v in jb {
        let diff = mean - v;
        anti.push((diff * 0.75 * (1.0 + diff.abs())).clamp(-3.0, 3.0));
    }
    anti
}

#[inline]
fn invert_machine_penalty_guidance(mp: &[f64]) -> Vec<f64> {
    if mp.is_empty() { return Vec::new(); }
    let mean = mp.iter().copied().sum::<f64>() / (mp.len() as f64);
    let mut anti = Vec::with_capacity(mp.len());
    for &v in mp {
        anti.push((0.55*mean + 0.45*(1.0 - v.clamp(0.0, 1.0))).clamp(0.0, 1.0));
    }
    anti
}

// Copy the evaluation results of `src` into `dst`. eval_disj rewrites all four of these
// fields completely on every call; the remaining buffer fields are scratch space.
fn adopt_eval_result(dst: &mut EvalBuf, src: &EvalBuf) {
    dst.indeg.copy_from_slice(&src.indeg);
    dst.start.copy_from_slice(&src.start);
    dst.best_pred.copy_from_slice(&src.best_pred);
    dst.machine_succ.copy_from_slice(&src.machine_succ);
}

fn critical_block_move_local_search_ex_disj(
    ds: &mut DisjSchedule,
    buf: &mut EvalBuf,
    max_rounds: usize,
    max_iters: usize,
    stall_limit: usize,
) -> Option<u32> {
    let n = ds.n;
    let Some((initial_mk, mut mk_node)) = eval_disj(ds, buf) else { return None };
    let mut test_buf_a = EvalBuf::new(n);
    let mut test_buf_b: Option<EvalBuf> = None;
    let mut cur_mk = initial_mk;
    let mut tail = vec![0u32; n];
    let mut back_deg = vec![0u16; n];
    let mut back_stack: Vec<usize> = Vec::with_capacity(n);
    let mut machine_pred_node = vec![NONE_USIZE; n];
    let mut job_pred_node = vec![NONE_USIZE; n];
    let mut job_back_deg = vec![0u16; n];
    let mut moves: Vec<(u32,u16,usize,usize,usize)> = Vec::with_capacity(64);
    let mut current_pos = vec![0usize; n];
    let mut node_machine = vec![0usize; n];
    let mut crit_positions: Vec<(usize,usize)> = Vec::with_capacity(n);

    for j in 0..ds.num_jobs {
        let base = ds.job_offsets[j];
        let end = ds.job_offsets[j + 1];
        for k in (base + 1)..end {
            job_pred_node[k] = k - 1;
        }
    }
    for i in 0..n {
        if ds.job_succ[i] != NONE_USIZE { job_back_deg[i] += 1; }
    }
    for m in 0..ds.num_machines {
        for (i, &node) in ds.machine_seq[m].iter().enumerate() {
            current_pos[node] = i;
            node_machine[node] = m;
        }
    }

    let iter_limit = max_iters.max(max_rounds).max(1);
    let stall_cap = stall_limit.max(max_rounds).max(1);
    let mut stalled = 0usize;

    for _ in 0..iter_limit {
        rebuild_machine_pred_nodes(ds, &mut machine_pred_node);
        tail.fill(0);
        back_deg.copy_from_slice(&job_back_deg);
        for i in 0..n {
            if buf.machine_succ[i] != NONE_USIZE { back_deg[i] += 1; }
        }
        back_stack.clear();
        for i in 0..n {
            if back_deg[i] == 0 { back_stack.push(i); }
        }
        while let Some(nd) = back_stack.pop() {
            let contrib = ds.node_pt[nd].saturating_add(tail[nd]);
            let jp = job_pred_node[nd];
            if jp != NONE_USIZE {
                if contrib > tail[jp] { tail[jp] = contrib; }
                back_deg[jp] = back_deg[jp].saturating_sub(1);
                if back_deg[jp] == 0 { back_stack.push(jp); }
            }
            let mp = machine_pred_node[nd];
            if mp != NONE_USIZE {
                if contrib > tail[mp] { tail[mp] = contrib; }
                back_deg[mp] = back_deg[mp].saturating_sub(1);
                if back_deg[mp] == 0 { back_stack.push(mp); }
            }
        }

        crit_positions.clear();
        let mut u = mk_node;
        while u != NONE_USIZE {
            crit_positions.push((node_machine[u], current_pos[u]));
            u = buf.best_pred[u];
        }
        if crit_positions.len() > 1 { crit_positions.sort_unstable(); }

        moves.clear();
        let mut cp_i = 0usize;
        while cp_i < crit_positions.len() {
            let m = crit_positions[cp_i].0;
            let seq = &ds.machine_seq[m];
            let mut run_start = crit_positions[cp_i].1;
            let mut run_end = run_start;
            let mut prev_pos = run_start;
            let mut prev_node = seq[prev_pos];
            cp_i += 1;
            while cp_i < crit_positions.len() && crit_positions[cp_i].0 == m {
                let pos = crit_positions[cp_i].1;
                let node = seq[pos];
                if pos == prev_pos + 1 && buf.start[node] == buf.start[prev_node].saturating_add(ds.node_pt[prev_node]) {
                    run_end = pos;
                } else {
                    if run_end > run_start {
                        let block_len = run_end - run_start + 1;
                        let max_dist = 4usize.min(block_len - 1);
                        for d in 1..=max_dist {
                            let to_fwd = run_start + d;
                            let est_bwd = if d == 1 {
                                estimate_swap_mk(seq[run_start], seq[to_fwd], &buf.start, &tail, &ds.node_pt, &job_pred_node, &ds.job_succ, &machine_pred_node, &buf.machine_succ)
                            } else {
                                estimate_block_insertion_backward(run_start, to_fwd, seq, &buf.start, &tail, &ds.node_pt, block_pt_sum(seq, &ds.node_pt, run_start, to_fwd), &job_pred_node, &ds.job_succ, &machine_pred_node, &buf.machine_succ)
                            };
                            if est_bwd < cur_mk { moves.push((est_bwd, d as u16, m, run_start, to_fwd)); }
                            
                            if block_len > 2 {
                                let to_bwd = run_end - d;
                                let est_fwd = if d == 1 {
                                    estimate_swap_mk(seq[to_bwd], seq[run_end], &buf.start, &tail, &ds.node_pt, &job_pred_node, &ds.job_succ, &machine_pred_node, &buf.machine_succ)
                                } else {
                                    estimate_block_insertion_forward(to_bwd, run_end, seq, &buf.start, &tail, &ds.node_pt, block_pt_sum(seq, &ds.node_pt, to_bwd, run_end), &job_pred_node, &ds.job_succ, &machine_pred_node, &buf.machine_succ)
                                };
                                if est_fwd < cur_mk { moves.push((est_fwd, d as u16, m, run_end, to_bwd)); }
                            }
                        }
                    }
                    run_start = pos;
                    run_end = pos;
                }
                prev_pos = pos;
                prev_node = node;
                cp_i += 1;
            }
            if run_end > run_start {
                let block_len = run_end - run_start + 1;
                let max_dist = 4usize.min(block_len - 1);
                for d in 1..=max_dist {
                    let to_fwd = run_start + d;
                    let est_bwd = if d == 1 {
                        estimate_swap_mk(seq[run_start], seq[to_fwd], &buf.start, &tail, &ds.node_pt, &job_pred_node, &ds.job_succ, &machine_pred_node, &buf.machine_succ)
                    } else {
                        estimate_block_insertion_backward(run_start, to_fwd, seq, &buf.start, &tail, &ds.node_pt, block_pt_sum(seq, &ds.node_pt, run_start, to_fwd), &job_pred_node, &ds.job_succ, &machine_pred_node, &buf.machine_succ)
                    };
                    if est_bwd < cur_mk { moves.push((est_bwd, d as u16, m, run_start, to_fwd)); }
                    
                    if block_len > 2 {
                        let to_bwd = run_end - d;
                        let est_fwd = if d == 1 {
                            estimate_swap_mk(seq[to_bwd], seq[run_end], &buf.start, &tail, &ds.node_pt, &job_pred_node, &ds.job_succ, &machine_pred_node, &buf.machine_succ)
                        } else {
                            estimate_block_insertion_forward(to_bwd, run_end, seq, &buf.start, &tail, &ds.node_pt, block_pt_sum(seq, &ds.node_pt, to_bwd, run_end), &job_pred_node, &ds.job_succ, &machine_pred_node, &buf.machine_succ)
                        };
                        if est_fwd < cur_mk { moves.push((est_fwd, d as u16, m, run_end, to_bwd)); }
                    }
                }
            }
        }

        if moves.is_empty() { break; }
        if moves.len() > 1 {
            moves.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| b.1.cmp(&a.1)).then_with(|| a.2.cmp(&b.2)).then_with(|| a.3.cmp(&b.3)).then_with(|| a.4.cmp(&b.4)));
        }

        let eval_cap = moves.len().min(2);
        let mut best_idx = NONE_USIZE;
        let mut best_actual_mk = cur_mk;
        let mut best_actual_node = NONE_USIZE;
        let mut tested = [(NONE_USIZE, NONE_USIZE, NONE_USIZE); 2];

        for idx in 0..eval_cap {
            let (_, _, m, from, to) = moves[idx];
            tested[idx] = (m, from, to);
            {
                let seq = &mut ds.machine_seq[m];
                relocate_machine_seq(seq, from, to);
            }
            let res = if idx == 0 {
                eval_disj(ds, &mut test_buf_a)
            } else {
                let tb = test_buf_b.get_or_insert_with(|| EvalBuf::new(n));
                eval_disj(ds, tb)
            };
            if let Some((new_mk, new_node)) = res {
                if new_mk < best_actual_mk {
                    best_actual_mk = new_mk;
                    best_actual_node = new_node;
                    best_idx = idx;
                }
            }
            {
                let seq = &mut ds.machine_seq[m];
                relocate_machine_seq(seq, to, from);
            }
        }

        if best_idx != NONE_USIZE {
            let (m, from, to) = tested[best_idx];
            {
                let seq = &mut ds.machine_seq[m];
                relocate_machine_seq(seq, from, to);
                let (lo, hi) = if from < to { (from, to) } else { (to, from) };
                for i in lo..=hi { current_pos[seq[i]] = i; }
            }
            cur_mk = best_actual_mk;
            mk_node = best_actual_node;
            if best_idx == 0 {
                adopt_eval_result(buf, &test_buf_a);
            } else if let Some(tb) = test_buf_b.as_ref() {
                adopt_eval_result(buf, tb);
            }
            stalled = 0;
        } else {
            stalled += 1;
            if stalled >= stall_cap { break; }
        }
    }

    if cur_mk < initial_mk { Some(cur_mk) } else { None }
}

#[inline]
fn perturb_and_reoptimize_ils(
    pre: &Pre,
    challenge: &Challenge,
    base_sol: &Solution,
    num_perturb: usize,
    ls_rounds: usize,
    ls_iters: usize,
    ls_stall: usize,
) -> Result<Option<(Solution, u32)>> {
    let mut ds = build_disj_from_solution(pre, challenge, base_sol)?;
    let mut buf = EvalBuf::new(ds.n);
    let Some((start_mk, mut mk_node)) = eval_disj(&ds, &mut buf) else { return Ok(None) };
    let mut cur_mk = start_mk;

    let mut current_pos = vec![0usize; ds.n];
    let mut node_machine = vec![0usize; ds.n];
    let mut crit_pos_by_machine: Vec<Vec<usize>> = (0..ds.num_machines).map(|_| Vec::new()).collect();
    let mut crit_pos_machines: Vec<usize> = Vec::with_capacity(ds.num_machines);
    let mut moved = 0usize;

    for _ in 0..num_perturb {
        for m in 0..ds.num_machines {
            crit_pos_by_machine[m].clear();
            for (pos, &node) in ds.machine_seq[m].iter().enumerate() {
                current_pos[node] = pos;
                node_machine[node] = m;
            }
        }
        crit_pos_machines.clear();
        let mut u = mk_node;
        while u != NONE_USIZE {
            let m = node_machine[u];
            if crit_pos_by_machine[m].is_empty() { crit_pos_machines.push(m); }
            crit_pos_by_machine[m].push(current_pos[u]);
            u = buf.best_pred[u];
        }

        let mut best_m = NONE_USIZE;
        let mut max_crit_ops = 0;
        for &m in &crit_pos_machines {
            let count = crit_pos_by_machine[m].len();
            if count > max_crit_ops && ds.machine_seq[m].len() > 1 {
                max_crit_ops = count;
                best_m = m;
            }
        }

        let Some(m) = (if best_m != NONE_USIZE { Some(best_m) } else { None }) else { break; };

        let old_seq = ds.machine_seq[m].clone();
        let mut extracted: Vec<usize> = old_seq.clone();
        
        extracted.sort_unstable_by_key(|&node| {
            let pred_node = if ds.node_op[node] > 0 { node - 1 } else { NONE_USIZE };
            let r_jp = if pred_node != NONE_USIZE { buf.start[pred_node].saturating_add(ds.node_pt[pred_node]) } else { 0 };
            (r_jp, node)
        });
        
        ds.machine_seq[m] = extracted;

        match eval_disj(&ds, &mut buf) {
            Some((new_mk, new_node)) => {
                cur_mk = new_mk;
                mk_node = new_node;
                moved += 1;
            }
            None => {
                ds.machine_seq[m] = old_seq;
                let Some((restored_mk, _)) = eval_disj(&ds, &mut buf) else { return Ok(None) };
                cur_mk = restored_mk;
                break;
            }
        }
    }

    if moved == 0 { return Ok(None); }

    let final_mk = match critical_block_move_local_search_ex_disj(&mut ds, &mut buf, ls_rounds, ls_iters, ls_stall) {
        Some(mk) => mk,
        None => match eval_disj(&ds, &mut buf) {
            Some((mk, _)) => mk,
            None => return Ok(None),
        },
    };
    if final_mk >= start_mk && cur_mk >= start_mk { return Ok(None); }

    let sol = disj_to_solution(pre, &ds, &buf.start)?;
    Ok(Some((sol, final_mk.min(cur_mk))))
}

const SBP_REOPT_ROUNDS: usize = 2;

#[inline]
fn sbp_node_budget(n: usize) -> usize {
    if n <= 3000 { 900 } else if n <= 8000 { 600 } else { 300 }
}

struct SbpBuf {
    msucc: Vec<usize>,
    mpred: Vec<usize>,
    jpred: Vec<usize>,
    deg: Vec<u16>,
    stack: Vec<usize>,
    head: Vec<u32>,
    tail: Vec<u32>,
    nodes: Vec<usize>,
    r: Vec<u32>,
    p: Vec<u32>,
    q: Vec<u32>,
    done: Vec<bool>,
    order: Vec<usize>,
    best_order: Vec<usize>,
    saved_seq: Vec<usize>,
}

impl SbpBuf {
    fn new(n: usize) -> Self {
        Self {
            msucc: vec![NONE_USIZE; n], mpred: vec![NONE_USIZE; n], jpred: vec![NONE_USIZE; n],
            deg: vec![0u16; n], stack: Vec::with_capacity(n),
            head: vec![0u32; n], tail: vec![0u32; n],
            nodes: Vec::new(), r: Vec::new(), p: Vec::new(), q: Vec::new(),
            done: Vec::new(), order: Vec::new(), best_order: Vec::new(), saved_seq: Vec::new(),
        }
    }
}

fn sbp_heads_tails_excl(ds: &DisjSchedule, m_excl: usize, b: &mut SbpBuf) -> bool {
    let n = ds.n;
    for u in 0..n { b.msucc[u] = NONE_USIZE; b.mpred[u] = NONE_USIZE; b.jpred[u] = NONE_USIZE; }
    for (m, seq) in ds.machine_seq.iter().enumerate() {
        if m == m_excl || seq.len() < 2 { continue; }
        for w in seq.windows(2) { b.msucc[w[0]] = w[1]; b.mpred[w[1]] = w[0]; }
    }
    for u in 0..n {
        let js = ds.job_succ[u];
        if js != NONE_USIZE { b.jpred[js] = u; }
    }

    for u in 0..n {
        let mut d = ds.indeg_job[u];
        if b.mpred[u] != NONE_USIZE { d = d.saturating_add(1); }
        b.deg[u] = d;
        b.head[u] = 0;
    }
    b.stack.clear();
    for u in 0..n { if b.deg[u] == 0 { b.stack.push(u); } }
    let mut processed = 0usize;
    while let Some(u) = b.stack.pop() {
        processed += 1;
        let end_u = b.head[u].saturating_add(ds.node_pt[u]);
        let js = ds.job_succ[u];
        if js != NONE_USIZE {
            if b.head[js] < end_u { b.head[js] = end_u; }
            b.deg[js] = b.deg[js].saturating_sub(1);
            if b.deg[js] == 0 { b.stack.push(js); }
        }
        let ms = b.msucc[u];
        if ms != NONE_USIZE {
            if b.head[ms] < end_u { b.head[ms] = end_u; }
            b.deg[ms] = b.deg[ms].saturating_sub(1);
            if b.deg[ms] == 0 { b.stack.push(ms); }
        }
    }
    if processed != n { return false; }

    for u in 0..n {
        let mut d = 0u16;
        if ds.job_succ[u] != NONE_USIZE { d += 1; }
        if b.msucc[u] != NONE_USIZE { d += 1; }
        b.deg[u] = d;
        b.tail[u] = 0;
    }
    b.stack.clear();
    for u in 0..n { if b.deg[u] == 0 { b.stack.push(u); } }
    processed = 0;
    while let Some(u) = b.stack.pop() {
        processed += 1;
        let need = b.tail[u].saturating_add(ds.node_pt[u]);
        let jp = b.jpred[u];
        if jp != NONE_USIZE {
            if b.tail[jp] < need { b.tail[jp] = need; }
            b.deg[jp] = b.deg[jp].saturating_sub(1);
            if b.deg[jp] == 0 { b.stack.push(jp); }
        }
        let mp = b.mpred[u];
        if mp != NONE_USIZE {
            if b.tail[mp] < need { b.tail[mp] = need; }
            b.deg[mp] = b.deg[mp].saturating_sub(1);
            if b.deg[mp] == 0 { b.stack.push(mp); }
        }
    }
    processed == n
}

#[inline]
fn sbp_eval_order(order: &[usize], r: &[u32], p: &[u32], q: &[u32]) -> u32 {
    let mut t = 0u32;
    let mut value = 0u32;
    for &i in order {
        let s = if t > r[i] { t } else { r[i] };
        let e = s.saturating_add(p[i]);
        let c = e.saturating_add(q[i]);
        if c > value { value = c; }
        t = e;
    }
    value
}

fn sbp_schrage(r: &[u32], p: &[u32], q: &[u32], done: &mut Vec<bool>, order: &mut Vec<usize>) -> u32 {
    let k = r.len();
    done.clear(); done.resize(k, false);
    order.clear();
    let mut t = u32::MAX;
    for i in 0..k { if r[i] < t { t = r[i]; } }
    let mut value = 0u32;
    for _ in 0..k {
        let mut pick = usize::MAX;
        for i in 0..k {
            if done[i] || r[i] > t { continue; }
            if pick == usize::MAX || q[i] > q[pick] { pick = i; }
        }
        if pick == usize::MAX {
            let mut nt = u32::MAX;
            for i in 0..k { if !done[i] && r[i] < nt { nt = r[i]; } }
            if nt == u32::MAX { break; }
            t = nt;
            for i in 0..k {
                if done[i] || r[i] > t { continue; }
                if pick == usize::MAX || q[i] > q[pick] { pick = i; }
            }
            if pick == usize::MAX { break; }
        }
        done[pick] = true;
        order.push(pick);
        let e = t.saturating_add(p[pick]);
        let c = e.saturating_add(q[pick]);
        if c > value { value = c; }
        t = e;
    }
    value
}

fn sbp_carlier(r0: &[u32], p: &[u32], q0: &[u32], b: &mut SbpBuf, budget: usize) -> Option<u32> {
    let k = r0.len();
    if k < 2 { return None; }
    let budget = budget.max(1);
    b.best_order.clear();
    let mut ub = u32::MAX;
    let mut nodes = 0usize;
    let mut starts: Vec<u32> = Vec::with_capacity(k);
    let mut stack: Vec<(Vec<u32>, Vec<u32>)> = Vec::with_capacity(16);
    stack.push((r0.to_vec(), q0.to_vec()));

    while let Some((r, q)) = stack.pop() {
        if nodes >= budget { break; }
        nodes += 1;

        let f = sbp_schrage(&r, p, &q, &mut b.done, &mut b.order);
        let true_val = sbp_eval_order(&b.order, r0, p, q0);
        if true_val < ub {
            ub = true_val;
            b.best_order.clear();
            b.best_order.extend_from_slice(&b.order);
        }
        if b.order.len() != k { continue; }

        starts.clear();
        let mut t = 0u32;
        let mut pos_star = usize::MAX;
        for (pos, &i) in b.order.iter().enumerate() {
            let s = if t > r[i] { t } else { r[i] };
            starts.push(s);
            t = s.saturating_add(p[i]);
            if t.saturating_add(q[i]) == f { pos_star = pos; }
        }
        if pos_star == usize::MAX { continue; }

        let mut a = pos_star;
        while a > 0 {
            let prev = b.order[a - 1];
            if starts[a] != starts[a - 1].saturating_add(p[prev]) { break; }
            a -= 1;
        }

        let q_star = q[b.order[pos_star]];
        let mut pos_c = usize::MAX;
        let mut pos = pos_star;
        while pos > a {
            pos -= 1;
            if q[b.order[pos]] < q_star { pos_c = pos; break; }
        }
        if pos_c == usize::MAX { continue; }

        let c = b.order[pos_c];
        let mut r_min = u32::MAX;
        let mut q_min = u32::MAX;
        let mut p_sum = 0u32;
        for &i in &b.order[(pos_c + 1)..=pos_star] {
            if r[i] < r_min { r_min = r[i]; }
            if q[i] < q_min { q_min = q[i]; }
            p_sum = p_sum.saturating_add(p[i]);
        }
        if r_min == u32::MAX || q_min == u32::MAX { continue; }

        let h_j = r_min.saturating_add(p_sum).saturating_add(q_min);
        let r_min2 = if r[c] < r_min { r[c] } else { r_min };
        let q_min2 = if q[c] < q_min { q[c] } else { q_min };
        let h_jc = r_min2.saturating_add(p_sum).saturating_add(p[c]).saturating_add(q_min2);
        let lb = if h_j > h_jc { h_j } else { h_jc };
        if lb >= ub { continue; }
        if stack.len() + 2 > 2 * budget { continue; }

        let forced_q = q_min.saturating_add(p_sum);
        if forced_q > q[c] {
            let mut q2 = q.clone();
            q2[c] = forced_q;
            stack.push((r.clone(), q2));
        }
        let forced_r = r_min.saturating_add(p_sum);
        if forced_r > r[c] {
            let mut r2 = r.clone();
            r2[c] = forced_r;
            stack.push((r2, q.clone()));
        }
    }

    if b.best_order.len() == k { Some(ub) } else { None }
}

fn sbp_reoptimize(pre: &Pre, challenge: &Challenge, sol: &Solution, rounds: usize) -> Option<(Solution, u32)> {
    if rounds == 0 { return None; }
    let mut ds = build_disj_from_solution(pre, challenge, sol).ok()?;
    let mut buf = EvalBuf::new(ds.n);
    let (start_mk, mk_node) = eval_disj(&ds, &mut buf)?;
    let mut cur_mk = start_mk;
    let mut b = SbpBuf::new(ds.n);

    let num_machines = challenge.num_machines.min(ds.machine_seq.len());
    let mut m_order: Vec<usize> = (0..num_machines).filter(|&m| ds.machine_seq[m].len() >= 3).collect();
    let mut load: Vec<u64> = vec![0u64; num_machines];
    let mut critical_load: Vec<u64> = vec![0u64; num_machines];
    for m in 0..num_machines {
        for &nd in &ds.machine_seq[m] { load[m] = load[m].saturating_add(ds.node_pt[nd] as u64); }
    }
    let mut node = mk_node;
    while node != NONE_USIZE {
        let m = ds.node_machine[node];
        if m < num_machines {
            critical_load[m] = critical_load[m].saturating_add(ds.node_pt[node] as u64);
        }
        node = buf.best_pred[node];
    }
    let mut crit_share: Vec<f64> = vec![0.0; num_machines];
    for m in 0..num_machines {
        let denom = load[m];
        crit_share[m] = if denom > 0 { (critical_load[m] as f64) / (denom as f64) } else { 0.0 };
    }
    m_order.sort_by(|&x, &y| {
        crit_share[y]
            .partial_cmp(&crit_share[x])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| load[y].cmp(&load[x]))
            .then(x.cmp(&y))
    });
    let machine_cap = if ds.n <= 3000 { 8 } else if ds.n <= 8000 { 6 } else { 4 };
    m_order.truncate(machine_cap);
    if m_order.is_empty() { return None; }

    for _ in 0..rounds {
        let mut improved = false;
        for mi in 0..m_order.len() {
            let m = m_order[mi];
            let k = ds.machine_seq[m].len();
            if k < 3 { continue; }
            if !sbp_heads_tails_excl(&ds, m, &mut b) { continue; }

            b.nodes.clear(); b.nodes.extend_from_slice(&ds.machine_seq[m]);
            b.r.clear(); b.p.clear(); b.q.clear();
            for &nd in &b.nodes {
                b.r.push(b.head[nd]);
                b.p.push(ds.node_pt[nd]);
                b.q.push(b.tail[nd]);
            }

            let mut cur_val = 0u32;
            {
                let mut t = 0u32;
                for i in 0..k {
                    let s = if t > b.r[i] { t } else { b.r[i] };
                    let e = s.saturating_add(b.p[i]);
                    let c = e.saturating_add(b.q[i]);
                    if c > cur_val { cur_val = c; }
                    t = e;
                }
            }

            let (r, p, q) = (b.r.clone(), b.p.clone(), b.q.clone());
            let Some(val) = sbp_carlier(&r, &p, &q, &mut b, sbp_node_budget(ds.n)) else { continue };
            if val >= cur_val { continue; }

            b.saved_seq.clear(); b.saved_seq.extend_from_slice(&ds.machine_seq[m]);
            for pos in 0..k { ds.machine_seq[m][pos] = b.nodes[b.best_order[pos]]; }
            match eval_disj(&ds, &mut buf) {
                Some((new_mk, _)) if new_mk < cur_mk => { cur_mk = new_mk; improved = true; }
                _ => {
                    ds.machine_seq[m].clear();
                    ds.machine_seq[m].extend_from_slice(&b.saved_seq);
                }
            }
        }
        if !improved { break; }
    }

    if cur_mk >= start_mk { return None; }
    let (final_mk, _) = eval_disj(&ds, &mut buf)?;
    if final_mk >= start_mk { return None; }
    let out = disj_to_solution(pre, &ds, &buf.start).ok()?;
    Some((out, final_mk))
}

fn apply_sbp_incumbent(
    pre: &Pre,
    challenge: &Challenge,
    best_solution: &mut Option<Solution>,
    best_makespan: &mut u32,
    top_solutions: &mut Vec<(Solution, u32)>,
    save_solution: &dyn Fn(&Solution) -> Result<()>,
) -> Result<bool> {
    let Some(cur) = best_solution.as_ref() else { return Ok(false) };
    let Some((sbp_sol, sbp_mk)) = sbp_reoptimize(pre, challenge, cur, SBP_REOPT_ROUNDS) else {
        return Ok(false);
    };
    if sbp_mk >= *best_makespan { return Ok(false); }
    *best_makespan = sbp_mk;
    *best_solution = Some(sbp_sol.clone());
    save_solution(&sbp_sol)?;
    push_top_solutions(top_solutions, &sbp_sol, sbp_mk, 20);
    Ok(true)
}

fn ts_seed_key(pre: &Pre, num_machines: usize, sol: &Solution) -> Vec<u32> {
    let num_jobs = sol.job_schedule.len();
    if num_jobs != pre.job_ops_len.len() { return Vec::new(); }
    let mut job_offsets = vec![0usize; num_jobs + 1];
    for j in 0..num_jobs { job_offsets[j + 1] = job_offsets[j] + pre.job_ops_len[j]; }
    let mut per_machine: Vec<Vec<(u32, usize)>> = vec![Vec::new(); num_machines];
    for j in 0..num_jobs {
        if sol.job_schedule[j].len() != pre.job_ops_len[j] { return Vec::new(); }
        for (k, &(m, st)) in sol.job_schedule[j].iter().enumerate() {
            if m >= num_machines { return Vec::new(); }
            per_machine[m].push((st, job_offsets[j] + k));
        }
    }
    let mut key: Vec<u32> = Vec::with_capacity(job_offsets[num_jobs] + num_machines);
    for m in 0..num_machines {
        per_machine[m].sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        for &(_, id) in &per_machine[m] { key.push(id as u32); }
        key.push(u32::MAX);
    }
    key
}

#[inline]
fn ts_seed_key_distance(a: &[u32], b: &[u32]) -> u32 {
    if a.is_empty() || b.is_empty() || a.len() != b.len() { return 0; }
    let mut d = 0u32;
    for i in 0..a.len() {
        if a[i] != b[i] { d += 1; }
    }
    d
}

fn pick_competitive_alternative_seed(
    pre: &Pre,
    num_machines: usize,
    top: &[(Solution, u32)],
) -> Option<usize> {
    if top.len() < 2 { return None; }
    let best_mk = top[0].1;
    let quality_band = ((best_mk as f64) * (0.008 + 0.012 * pre.high_flex + 0.008 * pre.jobshopness))
        .max(pre.avg_op_min * 2.0) as u32;
    let keys: Vec<Vec<u32>> = top.iter().map(|(sol, _)| ts_seed_key(pre, num_machines, sol)).collect();
    let min_distance = ((keys[0].len() / 50).max(4)) as u32;
    let mut chosen: Option<usize> = None;
    let mut chosen_distance = 0u32;
    for i in 1..top.len() {
        if top[i].1 > best_mk.saturating_add(quality_band) { continue; }
        let distance = ts_seed_key_distance(&keys[0], &keys[i]);
        if distance < min_distance { continue; }
        let better = match chosen {
            None => true,
            Some(previous) => {
                distance > chosen_distance
                    || (distance == chosen_distance && top[i].1 < top[previous].1)
            }
        };
        if better {
            chosen = Some(i);
            chosen_distance = distance;
        }
    }
    chosen
}

fn pick_diverse_ts_seeds(
    pre: &Pre,
    num_machines: usize,
    top: &[(Solution, u32)],
    n_best: usize,
    n_diverse: usize,
) -> Vec<usize> {
    let pool_len = top.len();
    if pool_len == 0 { return Vec::new(); }
    let n_best = n_best.min(pool_len);
    let mut picked: Vec<usize> = (0..n_best).collect();
    let want = (n_best + n_diverse).min(pool_len);
    if picked.len() >= want { return picked; }
    let keys: Vec<Vec<u32>> = top.iter().map(|(s, _)| ts_seed_key(pre, num_machines, s)).collect();
    let mut taken = vec![false; pool_len];
    for &i in &picked { taken[i] = true; }
    let mut min_d = vec![u32::MAX; pool_len];
    for i in 0..pool_len {
        if taken[i] { continue; }
        for &p in &picked {
            let d = ts_seed_key_distance(&keys[p], &keys[i]);
            if d < min_d[i] { min_d[i] = d; }
        }
    }
    while picked.len() < want {
        let mut best: Option<usize> = None;
        let mut best_d = 0u32;
        for i in 0..pool_len {
            if taken[i] { continue; }
            if best.is_none() || min_d[i] > best_d {
                best = Some(i);
                best_d = min_d[i];
            }
        }
        let Some(b) = best else { break };
        picked.push(b);
        taken[b] = true;
        for i in 0..pool_len {
            if taken[i] { continue; }
            let d = ts_seed_key_distance(&keys[b], &keys[i]);
            if d < min_d[i] { min_d[i] = d; }
        }
    }
    picked
}

#[inline]
fn sbp_partial_acyclic(ds: &DisjSchedule, b: &mut SbpBuf) -> bool {
    sbp_heads_tails_excl(ds, usize::MAX, b)
}

fn sbp_construct_seed(
    pre: &Pre,
    challenge: &Challenge,
    template: &Solution,
    reopt: bool,
    reopt_cycles: usize,
) -> Option<(Solution, u32)> {
    let mut ds = build_disj_from_solution(pre, challenge, template).ok()?;
    let n = ds.n;
    let num_machines = challenge.num_machines.min(ds.machine_seq.len());
    if num_machines == 0 { return None; }

    let mut members: Vec<Vec<usize>> = vec![Vec::new(); num_machines];
    for u in 0..n {
        let m = ds.node_machine[u];
        if m < num_machines { members[m].push(u); }
    }

    for m in 0..num_machines {
        ds.machine_seq[m].clear();
        if members[m].len() < 2 { ds.machine_seq[m].extend_from_slice(&members[m]); }
    }

    let mut b = SbpBuf::new(n);
    let mut buf = EvalBuf::new(n);
    let mut sequenced: Vec<bool> = (0..num_machines).map(|m| members[m].len() < 2).collect();
    let mut fixed_order: Vec<usize> = Vec::with_capacity(num_machines);
    let mut pending = sequenced.iter().filter(|&&s| !s).count();

    while pending > 0 {
        let mut best_m = NONE_USIZE;
        let mut best_val = 0u32;
        let mut best_seq: Vec<usize> = Vec::new();
        // Every pending machine has an empty sequence. Their exclusions are identical.
        if !sbp_partial_acyclic(&ds, &mut b) { return None; }
        for m in 0..num_machines {
            if sequenced[m] { continue; }
            b.nodes.clear(); b.nodes.extend_from_slice(&members[m]);
            b.r.clear(); b.p.clear(); b.q.clear();
            for &nd in &b.nodes {
                b.r.push(b.head[nd]);
                b.p.push(ds.node_pt[nd]);
                b.q.push(b.tail[nd]);
            }
            let (r, p, q) = (b.r.clone(), b.p.clone(), b.q.clone());
            let Some(val) = sbp_carlier(&r, &p, &q, &mut b, sbp_node_budget(ds.n)) else { continue };
            if b.best_order.len() != b.nodes.len() { continue; }
            if best_m == NONE_USIZE || val > best_val {
                best_val = val;
                best_m = m;
                best_seq.clear();
                for &pos in b.best_order.iter() { best_seq.push(b.nodes[pos]); }
            }
        }
        if best_m == NONE_USIZE { return None; }

        ds.machine_seq[best_m].clear();
        ds.machine_seq[best_m].extend_from_slice(&best_seq);
        if !sbp_partial_acyclic(&ds, &mut b) {
            ds.machine_seq[best_m].clear();
            if !sbp_heads_tails_excl(&ds, best_m, &mut b) { return None; }
            let mut order: Vec<usize> = members[best_m].clone();
            order.sort_by(|&x, &y| b.head[x].cmp(&b.head[y]).then(x.cmp(&y)));
            ds.machine_seq[best_m].clear();
            ds.machine_seq[best_m].extend_from_slice(&order);
            if !sbp_partial_acyclic(&ds, &mut b) { return None; }
        }
        sequenced[best_m] = true;
        fixed_order.push(best_m);
        pending -= 1;

        if reopt {
            let cap = if reopt_cycles == 0 { num_machines } else { reopt_cycles.min(num_machines) };
            for _cycle in 0..cap {
                let mut changed = false;
                for i in 0..fixed_order.len() {
                    let m2 = fixed_order[i];
                    let k2 = ds.machine_seq[m2].len();
                    if k2 < 3 { continue; }
                    if !sbp_heads_tails_excl(&ds, m2, &mut b) { continue; }
                    b.nodes.clear(); b.nodes.extend_from_slice(&members[m2]);
                    b.r.clear(); b.p.clear(); b.q.clear();
                    for &nd in &b.nodes {
                        b.r.push(b.head[nd]);
                        b.p.push(ds.node_pt[nd]);
                        b.q.push(b.tail[nd]);
                    }
                    let cur_val = {
                        let seq: Vec<usize> = ds.machine_seq[m2].clone();
                        let mut t = 0u32;
                        let mut v = 0u32;
                        for &nd in seq.iter() {
                            let pos = match b.nodes.iter().position(|&x| x == nd) { Some(p) => p, None => return None };
                            let s = if t > b.r[pos] { t } else { b.r[pos] };
                            let e = s.saturating_add(b.p[pos]);
                            let c = e.saturating_add(b.q[pos]);
                            if c > v { v = c; }
                            t = e;
                        }
                        v
                    };
                    let (r, p, q) = (b.r.clone(), b.p.clone(), b.q.clone());
                    let Some(val) = sbp_carlier(&r, &p, &q, &mut b, sbp_node_budget(ds.n)) else { continue };
                    if val >= cur_val { continue; }
                    if b.best_order.len() != b.nodes.len() { continue; }
                    b.saved_seq.clear(); b.saved_seq.extend_from_slice(&ds.machine_seq[m2]);
                    ds.machine_seq[m2].clear();
                    for &pos in b.best_order.iter() { ds.machine_seq[m2].push(b.nodes[pos]); }
                    if !sbp_partial_acyclic(&ds, &mut b) {
                        ds.machine_seq[m2].clear();
                        ds.machine_seq[m2].extend_from_slice(&b.saved_seq);
                    } else {
                        changed = true;
                    }
                }
                if !changed { break; }
            }
        }
    }

    let (mk, _) = eval_disj(&ds, &mut buf)?;
    let sol = disj_to_solution(pre, &ds, &buf.start).ok()?;
    Some((sol, mk))
}

fn alns_phase(
    pre: &Pre,
    challenge: &Challenge,
    base_sol: &Solution,
    iterations: usize,
) -> Result<Option<(Solution, u32)>> {
    let mut ds = build_disj_from_solution(pre, challenge, base_sol)?;
    let n = ds.n;
    let num_machines = challenge.num_machines.min(ds.machine_seq.len());
    if n == 0 || num_machines == 0 { return Ok(None); }
    let mut buf = EvalBuf::new(n);
    let Some((start_mk, _)) = eval_disj(&ds, &mut buf) else { return Ok(None) };
    let mut cur_mk = start_mk;
    let mut best_seq = ds.machine_seq.clone();

    let mut members: Vec<Vec<usize>> = vec![Vec::new(); num_machines];
    for u in 0..n {
        let m = ds.node_machine[u];
        if m < num_machines { members[m].push(u); }
    }
    let mut load: Vec<u64> = vec![0u64; num_machines];
    for m in 0..num_machines {
        for &nd in &members[m] { load[m] = load[m].saturating_add(ds.node_pt[nd] as u64); }
    }
    let mut order: Vec<usize> = (0..num_machines).filter(|&m| members[m].len() >= 2).collect();
    if order.is_empty() { return Ok(None); }
    order.sort_by(|&x, &y| load[y].cmp(&load[x]).then(x.cmp(&y)));
    let top_cap = order.len().min(12);

    let mut b = SbpBuf::new(n);
    let mut saved: Vec<(usize, Vec<usize>)> = Vec::with_capacity(16);
    let mut destroy: Vec<usize> = Vec::with_capacity(16);
    let mut seed: u64 = (challenge.seed[0] as u64).wrapping_mul(0x9E3779B97F4A7C15)
        ^ (start_mk as u64).wrapping_shl(17)
        ^ (n as u64).wrapping_mul(0xD1B54A32D192ED03)
        | 1;

    let explore_c: f64 = 1.0;
    let mut op_reward: [f64; 3] = [0.0; 3];
    let mut op_tries: [u32; 3] = [0; 3];
    let mut total_tries: u32 = 0;

    for it in 0..iterations {
        let mut op_idx = 0usize;
        let mut best_ucb = f64::NEG_INFINITY;
        for i in 0..3 {
            let t_i = op_tries[i];
            let ucb = if t_i == 0 {
                1.0e18
            } else {
                op_reward[i] / t_i as f64
                    + explore_c * (((total_tries.max(1)) as f64).ln() / t_i as f64).sqrt()
            };
            if ucb > best_ucb {
                best_ucb = ucb;
                op_idx = i;
            }
        }
        op_tries[op_idx] = op_tries[op_idx].saturating_add(1);
        total_tries = total_tries.saturating_add(1);

        destroy.clear();
        match op_idx {
            0 => destroy.push(order[it % order.len()]),
            1 => {
                let w = (2 + (it % 3)).min(order.len());
                for i in 0..w { destroy.push(order[i]); }
            }
            _ => {
                seed ^= seed.wrapping_shl(13); seed ^= seed.wrapping_shr(7); seed ^= seed.wrapping_shl(17);
                let w = (3 + (seed % 3) as usize).min(top_cap);
                let start_off = (seed % (top_cap as u64)) as usize;
                for j in 0..w { destroy.push(order[(start_off + j) % top_cap]); }
            }
        }
        if destroy.is_empty() { continue; }

        saved.clear();
        for &m in &destroy {
            saved.push((m, ds.machine_seq[m].clone()));
            ds.machine_seq[m].clear();
        }
        let mut any_repaired = false;
        for di in 0..destroy.len() {
            let m = destroy[di];
            let k = members[m].len();
            if k < 2 { ds.machine_seq[m] = saved[di].1.clone(); continue; }
            if !sbp_heads_tails_excl(&ds, usize::MAX, &mut b) { break; }
            b.nodes.clear(); b.nodes.extend_from_slice(&members[m]);
            b.r.clear(); b.p.clear(); b.q.clear();
            for &nd in &b.nodes {
                b.r.push(b.head[nd]);
                b.p.push(ds.node_pt[nd]);
                b.q.push(b.tail[nd]);
            }
            let (r, p, q) = (b.r.clone(), b.p.clone(), b.q.clone());
            let mut new_seq: Vec<usize> = Vec::with_capacity(k);
            if let Some(_val) = sbp_carlier(&r, &p, &q, &mut b, sbp_node_budget(n)) {
                if b.best_order.len() == k {
                    for &pos in b.best_order.iter() { new_seq.push(b.nodes[pos]); }
                }
            }
            if new_seq.is_empty() {
                let mut ord: Vec<usize> = members[m].clone();
                ord.sort_by(|&x, &y| b.head[x].cmp(&b.head[y]).then(x.cmp(&y)));
                new_seq = ord;
            }
            ds.machine_seq[m] = new_seq;
            if !sbp_partial_acyclic(&ds, &mut b) {
                ds.machine_seq[m] = saved[di].1.clone();
                continue;
            }
            any_repaired = true;
        }
        if !any_repaired {
            for (m, seq) in saved.drain(..) { ds.machine_seq[m] = seq; }
            continue;
        }
        match eval_disj(&ds, &mut buf) {
            Some((new_mk, _)) if new_mk < cur_mk => {
                op_reward[op_idx] += cur_mk.saturating_sub(new_mk) as f64;
                cur_mk = new_mk;
                best_seq.clone_from(&ds.machine_seq);
            }
            _ => {
                for (m, seq) in saved.drain(..) { ds.machine_seq[m] = seq; }
            }
        }
    }

    if cur_mk >= start_mk { return Ok(None); }
    ds.machine_seq = best_seq;
    let Some((mk_final, _)) = eval_disj(&ds, &mut buf) else { return Ok(None) };
    let sol = disj_to_solution(pre, &ds, &buf.start)?;
    Ok(Some((sol, mk_final)))
}

pub(super) fn job_shop_lower_bound(pre: &Pre, machines: usize) -> u64 {
    let mut groups = vec![Vec::new(); machines];
    let mut lb = 0;
    for &product in &pre.job_products {
        let ops = &pre.product_ops[product];
        let total: u64 = ops.iter().map(|op| op.min_pt as u64).sum();
        lb = lb.max(total);
        let mut head = 0;
        for op in ops {
            let p = op.min_pt as u64;
            if let &[(machine, _)] = op.machines.as_slice() {
                let group = &mut groups[machine];
                group.push((head, p, total - head - p, group.len()));
            }
            head += p;
        }
    }
    for mut tasks in groups {
        lb = lb.max(preemptive_machine_bound(&mut tasks));
    }
    lb
}

// Relax the other machines and permit preemption on this one.
fn preemptive_machine_bound(tasks: &mut [(u64, u64, u64, usize)]) -> u64 {
    let mut lb = 0;
    tasks.sort_unstable_by_key(|&(r, _, _, id)| (r, id));
    let mut ready: std::collections::BinaryHeap<(u64, std::cmp::Reverse<usize>, u64)> =
        std::collections::BinaryHeap::new();
    let mut i = 0usize;
    let mut t = 0u64;
    while i < tasks.len() || !ready.is_empty() {
        if ready.is_empty() && i < tasks.len() {
            t = t.max(tasks[i].0);
        }
        while i < tasks.len() && tasks[i].0 <= t {
            let (_, p, q, id) = tasks[i];
            ready.push((q, std::cmp::Reverse(id), p));
            i += 1;
        }
        let Some((q, id, p)) = ready.pop() else { break };
        if i < tasks.len() && tasks[i].0 < t + p {
            let next = tasks[i].0;
            ready.push((q, id, p - (next - t)));
            t = next;
        } else {
            t += p;
            lb = lb.max(t + q);
        }
    }
    lb
}

pub fn solve(
    challenge: &Challenge,
    save_solution: &dyn Fn(&Solution) -> Result<()>,
    pre: &Pre,
    effort: &EffortConfig,
    far_stop: Option<(u64, u64)>,
) -> Result<()> {
    let (greedy_sol, greedy_mk) = run_simple_greedy_baseline(challenge)?;
    save_solution(&greedy_sol)?;
    let lb = pre.fixed_bound.unwrap_or_else(|| job_shop_lower_bound(pre, challenge.num_machines));
    if greedy_mk as u64 == lb {
        return Ok(());
    }

    let mut rng = SmallRng::from_seed(challenge.seed);
    let allow_flex_balance = pre.high_flex > 0.60 && pre.jobshopness > 0.38;
    let mut rules: Vec<Rule> = vec![Rule::Adaptive, Rule::BnHeavy, Rule::EndTight, Rule::CriticalPath, Rule::MostWork, Rule::LeastFlex, Rule::Regret, Rule::ShortestProc];
    if allow_flex_balance { rules.push(Rule::FlexBalance); }

    let mut best_makespan = greedy_mk; let mut best_solution: Option<Solution> = Some(greedy_sol.clone()); let mut top_solutions: Vec<(Solution, u32)> = Vec::new();
    push_top_solutions(&mut top_solutions, &greedy_sol, greedy_mk, 15);
    let target_margin: u32 = ((pre.avg_op_min * (0.9 + 0.9*pre.high_flex + 0.6*pre.jobshopness)).max(1.0)) as u32;
    let route_w_base: f64 = if pre.chaotic_like { 0.0 } else { (0.040 + 0.10*pre.high_flex + 0.08*pre.jobshopness).clamp(0.04, 0.22) };

    if pre.flow_route.is_some() && pre.flow_pt_by_job.is_some() {
        if let Ok((sol, mk)) = neh_reentrant_flow_solution(pre, challenge.num_jobs, challenge.num_machines) {
            if mk < best_makespan { best_makespan=mk; best_solution=Some(sol.clone()); save_solution(&sol)?; }
            push_top_solutions(&mut top_solutions, &sol, mk, 15);
        }
    }

    let mut ranked: Vec<(Rule,u32,Solution)> = Vec::with_capacity(rules.len());
    for &rule in &rules {
        let (sol, mk, _reg) = construct_solution_conflict(challenge, pre, rule, 0, None, &mut rng, None, None, None, 0.0)?;
        if mk < best_makespan { best_makespan=mk; best_solution=Some(sol.clone()); save_solution(&sol)?; }
        push_top_solutions(&mut top_solutions, &sol, mk, 15); ranked.push((rule, mk, sol));
    }
    ranked.sort_by_key(|x| x.1);
    let r0=ranked[0].0; let r1=ranked.get(1).map(|x|x.0).unwrap_or(r0); let r2=ranked.get(2).map(|x|x.0).unwrap_or(r1);

    let mut rule_best: Vec<u32> = vec![u32::MAX; 9]; let mut rule_tries: Vec<u32> = vec![0u32; 9];
    for (rr,mk,_) in &ranked { let idx=rule_idx(*rr); rule_best[idx]=rule_best[idx].min(*mk); rule_tries[idx]=rule_tries[idx].saturating_add(1); }

    let base = &ranked[0].2;
    let mut learned_jb = Some(job_bias_from_solution(pre, base)?);
    let mut learned_mp = Some(machine_penalty_from_solution(pre, base, challenge.num_machines)?);
    let mut learned_rp = if route_w_base > 0.0 { Some(route_pref_from_solution_lite(pre, base, challenge)?) } else { None };
    let mut learn_updates_left = 4usize;
    let num_restarts = 450usize;

    let mut k_hi = if pre.flex_avg > 8.0 { 6 } else if pre.flex_avg > 6.5 { 4 } else if pre.flex_avg > 4.0 { 5 } else { 6 };
    if pre.jobshopness > 0.60 && k_hi < 6 { k_hi += 1; }
    k_hi = k_hi.min(6).max(2);
    let mut stuck: usize = 0;
    let mut regret_ratio: f64 = 0.0;

    for r in 0..num_restarts {
        let late = r >= (num_restarts*2)/3;
        let (k_min,k_max) = if regret_ratio <= 0.0 {
            if stuck>170 { (4usize,6usize.min(k_hi)) } else if stuck>90 { (3usize,6usize.min(k_hi.max(4))) } else if stuck>35 { (2usize,k_hi) } else { (2usize,k_hi.min(4)) }
        } else if regret_ratio > 1.6 {
            (3usize, 6usize.min(k_hi))
        } else if regret_ratio > 0.9 {
            (2usize, 4usize.min(k_hi))
        } else {
            (2usize, 2usize)
        };
        let rule = if r < 35 { let u: f64=rng.gen(); if allow_flex_balance&&pre.high_flex>0.82&&u<0.10{Rule::FlexBalance}else if u<0.52{r0}else if u<0.80{r1}else if u<0.92{r2}else{rules[rng.gen_range(0..rules.len())]} }
            else { choose_rule_bandit(&mut rng, &rules, &rule_best, &rule_tries, best_makespan, target_margin, stuck, pre.chaotic_like, late) };
        let k = if k_max<=k_min { k_min } else { rng.gen_range(k_min..=k_max) };
        let learn_base = if pre.chaotic_like { 0.0 } else { (0.08+0.22*pre.jobshopness+0.18*pre.high_flex).clamp(0.05,0.42) };
        let learn_boost = (1.0+0.35*((stuck as f64)/120.0).clamp(0.0,1.0)).clamp(1.0,1.35);
        let learn_p = (learn_base*learn_boost).clamp(0.0,0.60);
        let use_learn = learned_jb.is_some() && learned_mp.is_some() && rng.gen::<f64>()<learn_p && (route_w_base==0.0||learned_rp.is_some());
        let target = if best_makespan < (u32::MAX/2) { Some(best_makespan.saturating_add(target_margin)) } else { None };
        let (sol, mk, regret_sample) = if use_learn {
            construct_solution_conflict(challenge, pre, rule, k, target, &mut rng, learned_jb.as_deref(), learned_mp.as_deref(), learned_rp.as_ref(), route_w_base)?
        } else {
            construct_solution_conflict(challenge, pre, rule, k, target, &mut rng, None, None, None, 0.0)?
        };
        if regret_sample > 0.0 {
            regret_ratio = if regret_ratio <= 0.0 { regret_sample } else { 0.85*regret_ratio + 0.15*regret_sample };
        }
        let ridx=rule_idx(rule); rule_tries[ridx]=rule_tries[ridx].saturating_add(1); rule_best[ridx]=rule_best[ridx].min(mk);
        if mk < best_makespan {
            best_makespan=mk; best_solution=Some(sol.clone()); save_solution(&sol)?; stuck=0;
            if best_makespan as u64 == lb { return Ok(()); }
            if learn_updates_left > 0 && !pre.chaotic_like {
                learned_jb=Some(job_bias_from_solution(pre,&sol)?); learned_mp=Some(machine_penalty_from_solution(pre,&sol,challenge.num_machines)?);
                if route_w_base>0.0 { learned_rp=Some(route_pref_from_solution_lite(pre,&sol,challenge)?); }
                learn_updates_left-=1;
            }
        } else { stuck=stuck.saturating_add(1); }
        push_top_solutions(&mut top_solutions, &sol, mk, 15);
    }

    let route_w_ls: f64 = if route_w_base>0.0 { (route_w_base*1.40).clamp(route_w_base,0.40) } else { 0.0 };
    let mut refine_results: Vec<(Solution,u32)> = Vec::new();
    for (base_sol, _) in top_solutions.iter() {
        let jb = job_bias_from_solution(pre, base_sol)?;
        let mp = machine_penalty_from_solution(pre, base_sol, challenge.num_machines)?;
        let anti_jb = invert_job_bias_guidance(&jb);
        let anti_mp = invert_machine_penalty_guidance(&mp);
        let rp = if route_w_ls>0.0 { Some(route_pref_from_solution_lite(pre, base_sol, challenge)?) } else { None };
        let target_ls = if best_makespan < (u32::MAX/2) { Some(best_makespan.saturating_add(target_margin/2)) } else { None };
        for attempt in 0..10 {
            let use_anti = attempt % 2 == 1;
            let rule = if pre.chaotic_like {
                match attempt { 0=>Rule::Regret, 1=>Rule::MostWork, 2=>Rule::ShortestProc, 3=>Rule::Adaptive, 4=>Rule::ShortestProc, 5=>Rule::Regret, 6=>Rule::MostWork, 7=>Rule::Adaptive, 8=>Rule::Adaptive, _=>Rule::ShortestProc }
            } else {
                match attempt { 0=>r0, 1=>Rule::Adaptive, 2=>Rule::BnHeavy, 3=>Rule::EndTight, 4=>Rule::Regret, 5=>Rule::CriticalPath, 6=>Rule::LeastFlex, 7=>Rule::MostWork, 8=>if allow_flex_balance{Rule::FlexBalance}else{r1}, _=>r1 }
            };
            let k = match attempt%4 { 0=>2, 1=>3, 2=>4, _=>2 }.min(k_hi);
            let jb_ref: Option<&[f64]> = if use_anti { Some(anti_jb.as_slice()) } else { Some(jb.as_slice()) };
            let mp_ref: Option<&[f64]> = if use_anti { Some(anti_mp.as_slice()) } else { Some(mp.as_slice()) };
            let rp_ref = if use_anti { None } else { rp.as_ref() };
            let route_w = if use_anti { 0.0 } else if rp.is_some() { route_w_ls } else { 0.0 };
            let (sol, mk, _reg) = construct_solution_conflict(challenge, pre, rule, k, target_ls, &mut rng, jb_ref, mp_ref, rp_ref, route_w)?;
            if mk < best_makespan { best_makespan=mk; best_solution=Some(sol.clone()); save_solution(&sol)?; if best_makespan as u64 == lb { return Ok(()); } }
            refine_results.push((sol, mk));
        }
    }
    for (sol, mk) in refine_results { push_top_solutions(&mut top_solutions, &sol, mk, 15); }
    if best_makespan as u64 == lb { return Ok(()); }

    let ts_iters = effort.job_shop_iters;
    let ts_tenure = ((pre.total_ops as f64).sqrt() as usize * (100 + (pre.load_cv * 60.0) as usize) / 100).clamp(8, 24);
    let mut ts_seed_idx = pick_diverse_ts_seeds(pre, challenge.num_machines, &top_solutions, 2, 1);
    if pre.total_ops <= 5000 {
        if let Some(idx) = pick_competitive_alternative_seed(pre, challenge.num_machines, &top_solutions) {
            if !ts_seed_idx.contains(&idx) {
                ts_seed_idx.push(idx);
            }
        }
    }
    let route_elites = {
        let mut ts_results: Vec<(Solution, u32)> = Vec::with_capacity(6);
        for &idx in &ts_seed_idx {
            let res = {
                let base_sol = &top_solutions[idx].0;
                tabu_search_phase(pre, challenge, base_sol, ts_iters, ts_tenure)?
            };
            if let Some((sol2, mk2)) = res {
                if mk2 < best_makespan { best_makespan=mk2; best_solution=Some(sol2.clone()); save_solution(&sol2)?; }
                if best_makespan as u64 == lb { return Ok(()); }
                ts_results.push((sol2, mk2));
            }
        }
        let sbp_template2: Solution = top_solutions.get(1).map(|x| x.0.clone()).unwrap_or_else(|| greedy_sol.clone());
        let mut sbp_seeds: Vec<(Solution, u32)> = Vec::new();
        for cycles in [2usize, 5] {
            let sbp_tmpl = if cycles == 2 { &greedy_sol } else { &sbp_template2 };
            if let Some((seed_sol, seed_mk)) = sbp_construct_seed(pre, challenge, sbp_tmpl, true, cycles) {
                if seed_mk < best_makespan {
                    best_makespan = seed_mk;
                    best_solution = Some(seed_sol.clone());
                    save_solution(&seed_sol)?;
                }
                push_top_solutions(&mut top_solutions, &seed_sol, seed_mk, 20);
                if let Some((_, prev_mk)) = sbp_seeds.last() {
                    if seed_mk == *prev_mk {
                        let k0 = ts_seed_key(pre, challenge.num_machines, &sbp_seeds[0].0);
                        let k1 = ts_seed_key(pre, challenge.num_machines, &seed_sol);
                        if ts_seed_key_distance(&k0, &k1) == 0 { continue; }
                    }
                }
                sbp_seeds.push((seed_sol, seed_mk));
            }
        }
        let sbp_iters = ts_iters.saturating_mul(8);
        for (seed_idx, (seed_sol, _)) in sbp_seeds.iter().enumerate() {
            // Do not screen an unfinished first search. Allow a second long
            // start whenever the relaxation still leaves ample headroom.
            if seed_idx > 0 && far_stop.is_some_and(|(reference, _)| {
                u64::from(best_makespan) * 1_000_000 > reference * 945_000
                    && lb * 1_000_000 > reference * 885_000
            }) {
                return rescue_job_routes(
                    challenge, pre, best_solution.as_ref().unwrap_or(&greedy_sol),
                    best_makespan, lb, ts_iters, save_solution,
                );
            }
            if let Some((sol2, mk2)) = tabu_search_phase(pre, challenge, seed_sol, sbp_iters, ts_tenure)? {
                if mk2 < best_makespan { best_makespan=mk2; best_solution=Some(sol2.clone()); save_solution(&sol2)?; }
                if best_makespan as u64 == lb { return Ok(()); }
                ts_results.push((sol2, mk2));
            }
        }
        for (sol2, mk2) in &ts_results {
            push_top_solutions(&mut top_solutions, sol2, *mk2, 20);
        }
        // Retain independent tabu optima even when they missed the incumbent.
        ts_results.truncate(6);
        ts_results
    };
    let seed_span = best_makespan;
    if best_makespan as u64 == lb { return Ok(()); }
    let below = |span: u64, offset: u64| {
        far_stop.is_some_and(|(reference, floor)| {
            let q = floor.saturating_add(offset).min(1_000_000);
            span.saturating_mul(1_000_000) > reference * (1_000_000 - q)
        })
    };
    let stalled = |before: u32, after: u32, gain: u64| {
        far_stop.is_some_and(|(reference, _)| {
            u64::from(before.saturating_sub(after)) * 1_000_000 < reference * gain
        })
    };
    let rescue = |seed: Option<&Solution>, span| match seed {
        Some(s) => rescue_job_routes(challenge, pre, s, span, lb, ts_iters, save_solution),
        None => Ok(()),
    };
    // Even the preemptive machine relaxation cannot reach this quality.
    if below(lb, 11_000) { return rescue(best_solution.as_ref(), best_makespan); }
    apply_sbp_incumbent(pre, challenge, &mut best_solution, &mut best_makespan, &mut top_solutions, save_solution)?;

    if pre.total_ops <= 5000 && challenge.num_machines <= 120 {
        if let Some(cur) = best_solution.as_ref() {
            let ls_iters = (ts_iters / 4).clamp(20, 240);
            if let Ok(Some((ils_sol, ils_mk))) = perturb_and_reoptimize_ils(pre, challenge, cur, 4, 2, ls_iters, 8) {
                if ils_mk < best_makespan {
                    best_makespan = ils_mk;
                    best_solution = Some(ils_sol.clone());
                    save_solution(&ils_sol)?;
                    push_top_solutions(&mut top_solutions, &ils_sol, ils_mk, 20);
                }
            }
        }
    }

    if let Some(final_best) = best_solution.as_ref() {
        if let Some((sol4, mk4)) = tabu_search_phase(pre, challenge, final_best, ts_iters, ts_tenure)? {
            if mk4 < best_makespan {
                best_makespan = mk4;
                best_solution = Some(sol4.clone());
                save_solution(&sol4)?;
            }
        }
    }
    if apply_sbp_incumbent(pre, challenge, &mut best_solution, &mut best_makespan, &mut top_solutions, save_solution)? {
        if let Some(cur) = best_solution.as_ref() {
            if let Some((sol5, mk5)) = tabu_search_phase(pre, challenge, cur, ts_iters / 3, ts_tenure)? {
                if mk5 < best_makespan {
                    best_makespan = mk5;
                    best_solution = Some(sol5.clone());
                    save_solution(&sol5)?;
                    push_top_solutions(&mut top_solutions, &sol5, mk5, 20);
                }
            }
        }
        apply_sbp_incumbent(pre, challenge, &mut best_solution, &mut best_makespan, &mut top_solutions, save_solution)?;
    }

    if below(u64::from(best_makespan), 1_500) && stalled(seed_span, best_makespan, 2_500) {
        return rescue(best_solution.as_ref(), best_makespan);
    }

    if pre.total_ops <= 3000 && challenge.num_machines <= 80 {
        if best_makespan as u64 == lb { return Ok(()); }
        if let Some(cur) = best_solution.as_ref() {
            if let Some((sol6, mk6)) = tabu_search_phase(pre, challenge, cur, ts_iters.saturating_mul(16), ts_tenure)? {
                if mk6 < best_makespan {
                    best_makespan = mk6;
                    best_solution = Some(sol6.clone());
                    save_solution(&sol6)?;
                    push_top_solutions(&mut top_solutions, &sol6, mk6, 20);
                }
            }
        }
        apply_sbp_incumbent(pre, challenge, &mut best_solution, &mut best_makespan, &mut top_solutions, save_solution)?;
    }

    if pre.total_ops > 5000 && pre.total_ops <= 8000 && challenge.num_machines <= 150 {
        if let Some(cur) = best_solution.as_ref() {
            if let Some((sol_m, mk_m)) = tabu_search_phase(pre, challenge, cur, ts_iters.saturating_mul(3), ts_tenure)? {
                if mk_m < best_makespan {
                    best_makespan = mk_m;
                    best_solution = Some(sol_m.clone());
                    save_solution(&sol_m)?;
                    push_top_solutions(&mut top_solutions, &sol_m, mk_m, 20);
                }
            }
        }
        apply_sbp_incumbent(pre, challenge, &mut best_solution, &mut best_makespan, &mut top_solutions, save_solution)?;
    }

    if pre.total_ops > 8000 && pre.total_ops <= 20000 && challenge.num_machines <= 250 {
        if let Some(cur) = best_solution.as_ref() {
            if let Some((sol_l, mk_l)) = tabu_search_phase(pre, challenge, cur, ts_iters, ts_tenure)? {
                if mk_l < best_makespan {
                    best_makespan = mk_l;
                    best_solution = Some(sol_l.clone());
                    save_solution(&sol_l)?;
                    push_top_solutions(&mut top_solutions, &sol_l, mk_l, 20);
                }
            }
        }
        apply_sbp_incumbent(pre, challenge, &mut best_solution, &mut best_makespan, &mut top_solutions, save_solution)?;
    }

    if pre.total_ops <= 12000 && challenge.num_machines <= 200 {
        if let Some(cur) = best_solution.as_ref() {
            let alns_iters = if pre.total_ops <= 3000 { 60usize } else if pre.total_ops <= 8000 { 40usize } else { 24usize };
            if let Ok(Some((alns_sol, alns_mk))) = alns_phase(pre, challenge, cur, alns_iters) {
                if alns_mk < best_makespan {
                    best_makespan = alns_mk;
                    best_solution = Some(alns_sol.clone());
                    save_solution(&alns_sol)?;
                    push_top_solutions(&mut top_solutions, &alns_sol, alns_mk, 20);
                }
            }
        }
        apply_sbp_incumbent(pre, challenge, &mut best_solution, &mut best_makespan, &mut top_solutions, save_solution)?;
    }

    let skip_polish = below(u64::from(best_makespan), 7_000)
        && stalled(seed_span, best_makespan, 3_000);
    if skip_polish { return rescue(best_solution.as_ref(), best_makespan); }
    if best_makespan as u64 > lb && (1..=5000).contains(&pre.total_ops) &&
        pre.product_ops.iter().flatten().all(|op| op.machines.len()==1 && op.min_pt>0) {
        if let Some(seed)=best_solution.as_ref() {
            let skip_second = |first_span: u32| {
                below(u64::from(first_span), 10_000)
                    && stalled(best_makespan, first_span, 1_500)
            };
            return polish_job_routes(
                challenge, pre, seed, best_makespan, lb, ts_iters,
                far_stop.map(|(reference, _)| reference), route_elites, skip_second, save_solution,
            );
        }
    }
    if let Some(sol) = best_solution { save_solution(&sol)?; }
    Ok(())
}

fn reflect_schedule(pre: &Pre, solution: &Solution, span: u32) -> Solution {
    let mut reflected = solution.clone();
    for (job, row) in reflected.job_schedule.iter_mut().enumerate() {
        let ops = &pre.product_ops[pre.job_products[job]];
        for (slot, op) in row.iter_mut().zip(ops) {
            // The caller uses reflection only when every operation has a fixed machine.
            slot.1 = span - slot.1 - op.min_pt;
        }
        row.reverse();
    }
    reflected
}

// Keep the time slots on each machine in order, but exchange matching portions of
// two job routes. The slot graph remains acyclic when both changed job edges at
// each cut point go forward in its topological order.
struct SlotRoutes {
    position: Vec<Vec<usize>>,
    machine_pred: Vec<usize>,
    job_pred: Vec<usize>,
    duration: Vec<u32>,
    finish: Vec<u32>,
}
impl SlotRoutes {
    fn build(seed: &Solution, pre: &Pre, machines: usize) -> Self {
        let mut order = Vec::new();
        let mut position = Vec::new();
        for (job, row) in seed.job_schedule.iter().enumerate() {
            position.push(vec![0; row.len()]);
            for (k, &(m, t)) in row.iter().enumerate() {
                order.push((t, job, k, m));
            }
        }
        order.sort_unstable();
        let size = 1 + order.len();
        let mut graph = Self {
            position,
            machine_pred: vec![0; size],
            job_pred: vec![0; size],
            duration: vec![0; size],
            finish: vec![0; size],
        };
        let mut last = vec![0; machines];
        for (index, &(_, job, k, m)) in order.iter().enumerate() {
            let slot = index + 1;
            graph.position[job][k] = slot;
            graph.machine_pred[slot] = last[m];
            graph.job_pred[slot] = if k == 0 {
                0
            } else {
                graph.position[job][k - 1]
            };
            graph.duration[slot] = pre.product_ops[pre.job_products[job]][k].min_pt;
            last[m] = slot;
        }
        graph
    }
    fn score(&mut self, cutoff: u32) -> (u32, u64) {
        let mut peak = 0;
        let mut total = 0;
        for i in 1..self.finish.len() {
            let f = self.duration[i]
                + self.finish[self.machine_pred[i]].max(self.finish[self.job_pred[i]]);
            self.finish[i] = f;
            if f > cutoff {
                return (f, u64::MAX);
            }
            peak = peak.max(f);
            total += u64::from(f);
        }
        (peak, total)
    }

    fn compatible_cut(&self, a: usize, ia: usize, b: usize, ib: usize) -> bool {
        let x = &self.position[a];
        let y = &self.position[b];
        let before_x = if ia == 0 { 0 } else { x[ia - 1] };
        let before_y = if ib == 0 { 0 } else { y[ib - 1] };
        before_x < y.get(ib).copied().unwrap_or(usize::MAX)
            && before_y < x.get(ia).copied().unwrap_or(usize::MAX)
    }
    fn exchange(&mut self, a: usize, ia: usize, b: usize, ib: usize, count: usize) {
        let (left, right) = self.position.split_at_mut(b);
        let x = &mut left[a];
        let y = &mut right[0];
        for k in 0..count {
            self.duration.swap(x[ia + k], y[ib + k]);
            let moved = x[ia + k];
            x[ia + k] = y[ib + k];
            y[ib + k] = moved;
        }
        // Interior job arcs travel with the exchanged interval.
        for (row, start) in [(x, ia), (y, ib)] {
            self.job_pred[row[start]] = if start == 0 { 0 } else { row[start - 1] };
            if start + count < row.len() {
                self.job_pred[row[start + count]] = row[start + count - 1];
            }
        }
    }
    fn critical(&self, span: u32) -> Vec<bool> {
        let n = self.duration.len();
        let mut tail = vec![0u32; n];
        let mut marked = vec![false; n];
        for i in (1..n).rev() {
            marked[i] = self.finish[i] + tail[i] == span;
            let path = self.duration[i] + tail[i];
            for p in [self.job_pred[i], self.machine_pred[i]] {
                tail[p] = tail[p].max(path);
            }
        }
        marked
    }
}

struct SlotDelta {
    succ: Vec<[(usize, u32); 2]>,
    ends: Vec<(u32, usize)>,
    dirty: Vec<u64>,
    last: usize,
    undo: Vec<(usize, u32)>,
}

impl SlotDelta {
    fn new(g: &SlotRoutes) -> Self {
        let n = g.finish.len();
        let mut succ = vec![[(0usize, u32::MAX); 2]; n];
        for i in 1..n {
            let edge = (i, g.finish[i] - g.duration[i]);
            succ[g.machine_pred[i]][0] = edge;
            succ[g.job_pred[i]][1] = edge;
        }
        // Machine arcs never change. A maximum always occurs at a machine end.
        let mut ends = Vec::new();
        for i in 1..n {
            if succ[i][0].0 == 0 { ends.push((g.finish[i], i)); }
        }
        ends.sort_unstable_by(|a, b| b.0.cmp(&a.0));
        Self {
            succ, ends, dirty: vec![0; n.div_ceil(64)], last: 0,
            undo: Vec::with_capacity(n.min(256)),
        }
    }

    #[inline]
    fn mark(&mut self, i: usize) {
        if i != 0 {
            let w = i >> 6;
            self.dirty[w] |= 1u64 << (i & 63);
            self.last = self.last.max(w);
        }
    }

    #[inline]
    fn restore(&mut self, g: &mut SlotRoutes) {
        for (i, old) in self.undo.drain(..) { g.finish[i] = old; }
    }

    fn score(
        &mut self, g: &mut SlotRoutes, a: usize, ia: usize, b: usize, ib: usize,
        len: usize, mut total: u64, cutoff: u32,
    ) -> (u32, u64) {
        let x = &g.position[a][ia..];
        let y = &g.position[b][ib..];
        let mut word = x[0].min(y[0]) >> 6;
        self.last = 0;
        // All destinations of changed job arcs are seeded explicitly. The old
        // successor table remains sufficient for every unchanged arc.
        for row in [x, y] {
            self.mark(row[0]);
            if let Some(&i) = row.get(len) { self.mark(i); }
        }
        for k in 1..len {
            if g.duration[x[k]] != g.duration[y[k]] {
                self.mark(x[k]);
                self.mark(y[k]);
            }
        }
        let mut peak = 0u32;
        while word <= self.last {
            let mask = self.dirty[word];
            if mask == 0 {
                word += 1;
                continue;
            }
            self.dirty[word] = mask & (mask - 1);
            let i = (word << 6) + mask.trailing_zeros() as usize;
            let start = g.finish[g.machine_pred[i]].max(g.finish[g.job_pred[i]]);
            let Some(f) = start.checked_add(g.duration[i]).filter(|&v| v <= cutoff) else {
                self.dirty[word..=self.last].fill(0);
                self.restore(g);
                return (u32::MAX, u64::MAX);
            };
            let old = g.finish[i];
            if f == old { continue; }
            self.undo.push((i, old));
            g.finish[i] = f;
            total = total - u64::from(old) + u64::from(f);
            peak = peak.max(f);
            // A slack predecessor cannot affect the original start unless it overtakes it.
            for (s, start) in self.succ[i] {
                if old == start || f > start { self.mark(s); }
            }
        }
        for &(old, i) in &self.ends {
            if old <= peak { break; }
            if g.finish[i] == old {
                peak = old;
                break;
            }
        }
        self.restore(g);
        (peak, total)
    }
}

fn exchange_routes(
    challenge: &Challenge,
    pre: &Pre,
    seed: &Solution,
    passes: usize,
    partial: bool,
) -> (Solution, u32) {
    let runs = route_runs(pre, challenge.num_machines, partial);
    exchange_with_runs(challenge, pre, seed, passes, partial, &runs)
}

type RouteRun = (usize, usize, usize, usize, usize);

fn route_runs(pre: &Pre, machines: usize, partial: bool) -> Vec<RouteRun> {
    let mut by_machine = vec![Vec::<usize>::new(); if partial { machines } else { 0 }];
    let mut runs = Vec::new();
    for b in 1..pre.job_products.len() {
        let rb = &pre.product_ops[pre.job_products[b]];
        if partial {
            for positions in &mut by_machine { positions.clear(); }
            for (ib, op) in rb.iter().enumerate() {
                by_machine[op.machines[0].0].push(ib);
            }
        }
        for a in 0..b {
            let ra = &pre.product_ops[pre.job_products[a]];
            if !partial {
                if ra.len() == rb.len()
                    && ra
                        .iter()
                        .zip(rb)
                        .all(|(l, r)| l.machines[0].0 == r.machines[0].0)
                {
                    runs.push((a, 0, b, 0, ra.len()));
                }
                continue;
            }
            for (ia, op) in ra.iter().enumerate() {
                for &ib in &by_machine[op.machines[0].0] {
                    if ia > 0 && ib > 0
                        && ra[ia - 1].machines[0].0 == rb[ib - 1].machines[0].0
                    {
                        continue;
                    }
                    let count = ra[ia..]
                        .iter()
                        .zip(&rb[ib..])
                        .take_while(|(l, r)| l.machines[0].0 == r.machines[0].0)
                        .count();
                    runs.push((a, ia, b, ib, count));
                }
            }
        }
    }
    runs
}

fn exchange_with_runs(
    challenge: &Challenge, pre: &Pre, seed: &Solution, passes: usize,
    partial: bool, runs: &[RouteRun],
) -> (Solution, u32) {
    let mut graph = SlotRoutes::build(seed, pre, challenge.num_machines);
    let mut best = graph.score(u32::MAX);
    let mut cuts = Vec::new();
    for _ in 0..passes {
        let critical = if partial { graph.critical(best.0) } else { Vec::new() };
        let mut delta = SlotDelta::new(&graph);
        let mut next = best;
        let mut chosen = None;
        let mut consider = |g: &mut SlotRoutes, a, ia, b, ib, len| {
            g.exchange(a, ia, b, ib, len);
            let score = delta.score(g, a, ia, b, ib, len, best.1, next.0);
            g.exchange(a, ia, b, ib, len);
            if score < next {
                next = score;
                chosen = Some((a, ia, b, ib, len));
            }
        };
        for &(a, ia, b, ib, count) in runs {
            let touches = |g: &SlotRoutes, k: usize| {
                !partial || g.position[a].get(ia + k).is_some_and(|&v| critical[v])
                    || g.position[b].get(ib + k).is_some_and(|&v| critical[v])
            };
            if count == 1 {
                if (touches(&graph, 0) || touches(&graph, 1))
                    && graph.compatible_cut(a, ia, b, ib)
                    && graph.compatible_cut(a, ia + 1, b, ib + 1)
                {
                    consider(&mut graph, a, ia, b, ib, 1);
                }
                continue;
            }
            cuts.clear();
            cuts.extend((0..=count).filter(|&k| graph.compatible_cut(a, ia + k, b, ib + k)));
            if cuts.len() < 2 { continue; }
            // The first critical position at or after lo advances monotonically.
            let mut hit = 0usize;
            for (i, &lo) in cuts[..cuts.len() - 1].iter().enumerate() {
                hit = hit.max(lo);
                while hit <= count && !touches(&graph, hit) { hit += 1; }
                if hit > count { break; }
                for &hi in &cuts[i + 1..] {
                    if hi >= hit {
                        consider(&mut graph, a, ia + lo, b, ib + lo, hi - lo);
                    }
                }
            }
        }
        let Some((a, ia, b, ib, len)) = chosen else {
            break;
        };
        graph.exchange(a, ia, b, ib, len);
        best = graph.score(u32::MAX);
    }
    let span = best.0;
    let mut result = seed.clone();
    for (job, row) in result.job_schedule.iter_mut().enumerate() {
        for (k, slot) in row.iter_mut().enumerate() {
            let id = graph.position[job][k];
            slot.1 = graph.finish[id] - graph.duration[id];
        }
    }
    (result, span)
}

pub(super) fn rescue_job_routes(
    challenge: &Challenge, pre: &Pre, seed: &Solution, span: u32, bound: u64,
    iterations: usize, save: &dyn Fn(&Solution) -> Result<()>,
) -> Result<()> {
    if u64::from(span) <= bound || !(1..=5000).contains(&pre.total_ops)
        || super::super::fuel_left() < 1_000_000_000
        || !pre.product_ops.iter().flatten().all(|op| op.machines.len() == 1 && op.min_pt > 0)
    {
        return Ok(());
    }
    let (mut sol, mut mk) = exchange_routes(challenge, pre, seed, 2, true);
    if u64::from(mk) > bound && super::super::fuel_left() >= 500_000_000 {
        if let Ok(Some((s, m))) = tabu_search_variant::<true, false>(
            pre, challenge, &sol, iterations.min(768), 12,
        ) {
            if m < mk { sol = s; mk = m; }
        }
    }
    if mk < span && u64::from(mk) >= bound && checked_makespan(challenge, &sol).ok() == Some(mk) {
        save(&sol)?;
    }
    Ok(())
}

fn polish_job_routes(
    challenge: &Challenge,
    pre: &Pre,
    seed: &Solution,
    span: u32,
    bound: u64,
    iterations: usize,
    reference: Option<u64>,
    mut elites: Vec<(Solution, u32)>,
    skip_second: impl FnOnce(u32) -> bool,
    save: &dyn Fn(&Solution) -> Result<()>,
) -> Result<()> {
    let mut reversed = challenge.clone();
    for route in &mut reversed.product_processing_times {
        route.reverse();
    }
    let mut reverse_pre = super::preprocess::build_pre(&reversed)?;
    // Mirroring swaps release and tail. A lower bound for the forward
    // problem also bounds every reflected schedule.
    reverse_pre.fixed_bound = Some(bound);
    reverse_pre.stop_at = pre.stop_at;
    let mut run_cache = [None, None, None, None];
    let mut run_round = |base: &(Solution, u32), round: usize, backward: bool, wide: bool,
                         snapshots: Option<&mut Vec<(Solution, u32)>>|
        -> Result<(Solution, u32)> {
        let (c, p) = if backward {
            (&reversed, &reverse_pre)
        } else {
            (challenge, pre)
        };
        let reflected;
        let seed = if backward {
            reflected = reflect_schedule(pre, &base.0, base.1);
            &reflected
        } else {
            &base.0
        };
        let partial = wide || round >= 4;
        let key = 2 * (partial as usize) + backward as usize;
        let runs = run_cache[key].get_or_insert_with(|| route_runs(p, c.num_machines, partial));
        let (mut next, mut mk) =
            exchange_with_runs(c, p, seed, if partial { 12 } else { 6 }, partial, runs);
        if let Some(pool) = snapshots {
            if mk <= base.1 && u64::from(mk) >= bound {
                let forward = if backward {
                    reflect_schedule(&reverse_pre, &next, mk)
                } else {
                    next.clone()
                };
                pool.push((forward, mk));
            }
        }
        let steps = if partial {
            iterations
        } else {
            iterations.saturating_mul(3) / 2
        };
        if u64::from(mk) > bound {
            if let Some((s, m)) = (if wide {
                tabu_search_variant::<true, true>(
                    p, c, &next, steps, 11 + (round * 3) % 17,
                )
            } else if partial {
                tabu_search_variant::<true, false>(
                    p, c, &next, steps, 12 + round * 2,
                )
            } else {
                tabu_search_phase(p, c, &next, steps, 12 + round * 3)
            })? {
                next = s;
                mk = m;
            }
        }
        if mk > base.1 || u64::from(mk) < bound {
            return Ok(base.clone());
        }
        let forward = if backward {
            reflect_schedule(&reverse_pre, &next, mk)
        } else {
            next
        };
        Ok((forward, mk))
    };

    // Keep both the original incumbents and the pre-tabu exchange orders.
    let mut a = (seed.clone(), span);
    elites.reserve(8);
    let mut history = Vec::with_capacity(16 + elites.len());
    for round in 0..8 {
        let next = run_round(&a, round, round % 2 == 0, false, Some(&mut elites))?;
        if next.1 < a.1 {
            save(&next.0)?;
        }
        history.push(a);
        a = next;
        if u64::from(a.1) == bound { break; }
    }

    a.1 = checked_makespan(challenge, &a.0)?;
    if skip_second(a.1) {
        return rescue_job_routes(challenge, pre, &a.0, a.1, bound, iterations, save);
    }
    if u64::from(a.1) <= bound { return Ok(()); }

    // Without a certificate reference, scale quality differences by A
    // and retain the full wide-search budget.
    let reference = reference.filter(|&r| r > 0);
    let scale = i128::from(reference.unwrap_or(u64::from(a.1)));
    let quality = |mk: u64| {
        let numerator = (scale - i128::from(mk)) * 1_000_000;
        (numerator + numerator.signum() * (scale / 2)) / scale
    };
    let first_quality = quality(u64::from(a.1));
    let budget = if reference.is_none() {
        11usize
    } else if quality(bound) < 101_000 {
        4
    } else if first_quality < 92_000 {
        4
    } else if first_quality < 96_000 {
        8
    } else {
        11
    };

    let order_key = |s: &Solution| ts_seed_key(pre, challenge.num_machines, s);
    let b = {
        history.extend(elites);
        // Stable makespan order keeps the strongest representative of each order.
        history.sort_by_key(|entry| entry.1);
        let a_key = order_key(&a.0);
        let mut seen = Vec::<Vec<u32>>::with_capacity(history.len());

        let mut g = SlotRoutes::build(&a.0, pre, challenge.num_machines);
        let (c, _) = g.score(u32::MAX);
        let tau = reference.unwrap_or(u64::from(c))
            .saturating_mul(3).div_ceil(2_000).max(1) as i64;
        let n = g.finish.len();
        let mut tail = vec![0u32; n];
        let mut weight = vec![0i64; n];
        for i in (1..n).rev() {
            let suffix = g.duration[i] + tail[i];
            let p = g.machine_pred[i];
            if p != 0 {
                let slack = c - g.finish[p] - suffix;
                weight[i] = (tau - i64::from(slack)).max(0);
            }
            for pred in [g.job_pred[i], p] {
                tail[pred] = tail[pred].max(suffix);
            }
        }

        let mut by_slot = vec![(0usize, 0u32); n];
        let mut relief = vec![0i64; challenge.num_machines];
        // Each state is the longest discounted path ending at this slot.
        // The second state has already paid for a reversal in its machine run.
        let mut path = vec![(0i64, i64::MIN / 2); n];
        let mut chosen = None;
        let mut max_gap = 5_000i128;
        for (sol, mk) in history {
            let gap = first_quality - quality(u64::from(mk));
            if gap > max_gap { break; }
            if u64::from(mk) < bound { continue; }
            let key = order_key(&sol);
            let distance = ts_seed_key_distance(&a_key, &key);
            if distance == 0 || seen.contains(&key) { continue; }
            seen.push(key);
            // Admit the wider band only if the close band has no distinct order.
            if gap <= 3_000 { max_gap = 3_000; }

            for (positions, row) in g.position.iter().zip(&sol.job_schedule) {
                for (&slot, &operation) in positions.iter().zip(row) {
                    by_slot[slot] = operation;
                }
            }
            relief.fill(0);
            let mut longest = 0i64;
            for i in 1..n {
                let j = g.job_pred[i];
                let p = g.machine_pred[i];
                // A job edge starts a fresh machine run.
                let mut clean = path[j].0.max(path[j].1);
                let (previous, mut charged) = path[p];
                if p != 0 && by_slot[p].1 > by_slot[i].1 {
                    // Charge only the first reversed arc of this run.
                    charged = charged.max(previous - tau);
                    let m = by_slot[i].0;
                    relief[m] = relief[m].max(weight[i]);
                } else {
                    clean = clean.max(previous);
                }
                let duration = i64::from(g.duration[i]);
                path[i] = (clean + duration, charged + duration);
                longest = longest.max(path[i].0.max(path[i].1));
            }

            // Any intact critical path forces d to zero. Machine-wise maxima
            // prevent a single long reversed block from dominating the tie.
            let d = i64::from(c) - longest;
            let h = relief.iter().sum::<i64>();
            if gap > 3_000 && h == 0 { continue; }
            let rank = (d > 0, d, h, std::cmp::Reverse(mk), distance);
            if chosen.as_ref().is_none_or(|(old, _)| rank > *old) {
                chosen = Some((rank, (sol, mk)));
            }
        }
        chosen.map(|(_, candidate)| candidate).unwrap_or_else(|| a.clone())
    };

    let mut cutoff = a.1;
    let mut branches = [a, b];
    let mut competition_end = 4usize;
    let mut winner = 0usize;
    for step in 0..budget {
        if step == competition_end {
            let qa = quality(u64::from(branches[0].1));
            let qb = quality(u64::from(branches[1].1));
            if step == 4 && qa.abs_diff(qb) <= 1_200
                && order_key(&branches[0].0) != order_key(&branches[1].0)
            {
                competition_end = 8;
            } else {
                winner = (branches[1].1 < branches[0].1) as usize;
            }
        }
        // A starts backward and B starts forward. Both receive complete
        // direction pairs before the winner continues alternating.
        let branch = if step < competition_end { (step / 2) % 2 } else { winner };
        let backward = step % 2 == branch;
        // Continue the wide tenure cycle from 23, 26, 12, 15.
        let (next, mk) = run_round(&branches[branch], step + 4, backward, true, None)?;
        if mk < cutoff {
            if checked_makespan(challenge, &next)? != mk { continue; }
            save(&next)?;
            cutoff = mk;
            if u64::from(mk) == bound { break; }
        }
        branches[branch] = (next, mk);
    }
    Ok(())
}

}
pub(super) fn run(challenge: &super::Challenge, save: &dyn Fn(&super::Solution) -> anyhow::Result<()>, iters: usize, far_stop: Option<(u64, u64)>, stop_at: u64) -> anyhow::Result<()> {
    let mut pre = preprocess::build_pre(challenge)?;
    pre.stop_at = stop_at;
    pre.fixed_bound = Some(job_shop::job_shop_lower_bound(&pre, challenge.num_machines));
    let effort = types::EffortConfig::default_effort().with_job_shop_iters(iters);
    job_shop::solve(challenge, save, &pre, &effort, far_stop)
}

pub(super) fn rescue_certificate(
    challenge: &super::Challenge, seed: &super::Solution, span: u32, bound: u64,
    save: &dyn Fn(&super::Solution) -> anyhow::Result<()>,
) -> anyhow::Result<()> {
    let Ok(pre) = preprocess::build_pre(challenge) else { return Ok(()) };
    job_shop::rescue_job_routes(challenge, &pre, seed, span, bound, 768, save)
}
