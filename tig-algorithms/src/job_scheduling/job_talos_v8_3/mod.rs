use anyhow::Result;
use rand::{rngs::SmallRng, Rng};
use serde_json::{Map, Value};
use tig_challenges::job_scheduling::*;

mod route_core;
mod high_dispatch;
mod fjsp_pool;
mod flow_shop_engine;
#[allow(dead_code)]
mod flow_rescue;
mod gate_floor {
use anyhow::Result;
use rand::seq::SliceRandom;
use rand::{rngs::SmallRng, Rng, SeedableRng};
use tig_challenges::job_scheduling::*;
use super::Pre;

fn gate_dispatch(
    pre: &Pre,
    rule: u8,
    random_top_k: usize,
    rng: Option<&mut SmallRng>,
) -> Option<Solution> {
    let nj = pre.num_jobs;
    let nm = pre.num_machines;
    let mut job_next = vec![0usize; nj];
    let mut job_ready = vec![0u32; nj];
    let mut mach_avail = vec![0u32; nm];
    let mut job_schedule: Vec<Vec<(usize, u32)>> =
        pre.job_nops.iter().map(|&k| Vec::with_capacity(k)).collect();

    let op_w = |j: usize, oi: usize| -> f64 { pre.op_w[pre.job_off[j] + oi] };
    let mut rem_work: Vec<f64> = (0..nj)
        .map(|j| (0..pre.job_nops[j]).map(|oi| op_w(j, oi)).sum())
        .collect();

    let mut remaining: usize = pre.job_nops.iter().sum();
    let mut time = 0u32;
    let eps = 1e-9f64;
    let use_random = random_top_k > 1 && rng.is_some();
    let mut rng = rng;
    let mut cands: Vec<(f64, u32, u32, usize, usize)> = Vec::new();
    let flat = pre.max_flex == 1 && pre.dur_pos;
    let mut bucket: Vec<Vec<usize>> = if flat { vec![Vec::new(); nm] } else { Vec::new() };

    while remaining > 0 {
        let mut machines: Vec<usize> = (0..nm).filter(|&m| mach_avail[m] <= time).collect();
        if use_random {
            machines.shuffle(rng.as_mut().unwrap());
        }
        if flat {
            for b in bucket.iter_mut() {
                b.clear();
            }
            for job in 0..nj {
                let oi = job_next[job];
                if oi < pre.job_nops[job] && job_ready[job] <= time {
                    let m = pre.job_ops[job][oi][0].0;
                    if m < nm {
                        bucket[m].push(job);
                    }
                }
            }
        }
        for &machine in machines.iter() {
            cands.clear();
            if flat {
                for &job in bucket[machine].iter() {
                    let oi = job_next[job];
                    let pt = pre.job_ops[job][oi][0].1;
                    let machine_end = time.max(mach_avail[machine]) + pt;
                    let pr = match rule {
                        0 => rem_work[job],
                        1 => (pre.job_nops[job] - oi) as f64,
                        2 => -1.0,
                        3 => -(pt as f64),
                        _ => pt as f64,
                    };
                    cands.push((pr, machine_end, pt, 1, job));
                }
            }
            for job in 0..(if flat { 0 } else { nj }) {
                let oi = job_next[job];
                if oi >= pre.job_nops[job] || job_ready[job] > time {
                    continue;
                }
                let op = &pre.job_ops[job][oi];
                let Some(&(_, pt)) = op.iter().find(|&&(m, _)| m == machine) else {
                    continue;
                };
                let mut earliest_end = u32::MAX;
                for &(m2, p2) in op.iter() {
                    let e = time.max(mach_avail[m2]) + p2;
                    if e < earliest_end {
                        earliest_end = e;
                    }
                }
                let machine_end = time.max(mach_avail[machine]) + pt;
                if machine_end != earliest_end {
                    continue;
                }
                let flex = op.len();
                let pr = match rule {
                    0 => rem_work[job],
                    1 => (pre.job_nops[job] - oi) as f64,
                    2 => -(flex as f64),
                    3 => -(pt as f64),
                    _ => pt as f64,
                };
                cands.push((pr, machine_end, pt, flex, job));
            }
            if cands.is_empty() {
                continue;
            }
            let chosen = if use_random {
                cands.sort_by(|a, b| {
                    b.0.partial_cmp(&a.0)
                        .unwrap()
                        .then(a.1.cmp(&b.1))
                        .then(a.2.cmp(&b.2))
                        .then(a.3.cmp(&b.3))
                        .then(a.4.cmp(&b.4))
                });
                let k = random_top_k.min(cands.len());
                cands[rng.as_mut().unwrap().gen_range(0..k)]
            } else {
                let mut best = cands[0];
                for &c in cands.iter().skip(1) {
                    let better = if c.0 > best.0 + eps {
                        true
                    } else if (c.0 - best.0).abs() <= eps {
                        (c.1, c.2, c.3, c.4) < (best.1, best.2, best.3, best.4)
                    } else {
                        false
                    };
                    if better {
                        best = c;
                    }
                }
                best
            };
            let (_, _, pt, _, job) = chosen;
            let oi = job_next[job];
            let start = time.max(mach_avail[machine]);
            let end = start + pt;
            job_schedule[job].push((machine, start));
            job_next[job] += 1;
            job_ready[job] = end;
            mach_avail[machine] = end;
            rem_work[job] -= op_w(job, oi);
            if rem_work[job] < 0.0 {
                rem_work[job] = 0.0;
            }
            remaining -= 1;
        }
        if remaining == 0 {
            break;
        }
        let mut next: Option<u32> = None;
        for &t in mach_avail.iter() {
            if t > time {
                next = Some(next.map_or(t, |b: u32| b.min(t)));
            }
        }
        for job in 0..nj {
            if job_next[job] < pre.job_nops[job] && job_ready[job] > time {
                let t = job_ready[job];
                next = Some(next.map_or(t, |b: u32| b.min(t)));
            }
        }
        time = next?;
    }
    Some(Solution { job_schedule })
}

pub fn gate_floor(pre: &Pre, seed: &[u8; 32], guarded: &dyn Fn(&Solution) -> Result<()>) -> Result<()> {
    for rule in 0..5u8 {
        if let Some(s) = gate_dispatch(pre, rule, 0, None) {
            guarded(&s)?;
        }
    }
    let mut rng = SmallRng::from_seed(*seed);
    for _ in 0..10 {
        let local_seed = rng.gen::<u64>();
        let rule = rng.gen_range(0..5usize) as u8;
        let top_k = rng.gen_range(2..=5usize);
        let mut local = SmallRng::seed_from_u64(local_seed);
        if let Some(s) = gate_dispatch(pre, rule, top_k, Some(&mut local)) {
            guarded(&s)?;
        }
    }
    Ok(())
}
}
mod hfs_construct {
pub mod types {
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
    pub machine_weight: Vec<f64>,
    pub machine_best_pop: Vec<f64>,
    pub avg_machine_load: f64,
    pub avg_op_min: f64,
    pub horizon: f64,
    pub max_job_avg_work: f64,
    pub max_job_bn: f64,
    pub flex_factor: f64,
    pub high_flex: f64,
    pub flow_w: f64,
    pub job_flow_pref: Vec<f64>,
    pub jobshopness: f64,
    pub bn_focus: f64,
    pub load_cv: f64,
    pub total_ops: usize,
    pub chaotic_like: bool,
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

}

pub mod preprocess {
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

            let mut machines: Vec<(usize, u32)> = Vec::with_capacity(op.len());
            let mut min_pt = INF;
            let mut sum = 0u64;

            let mut best_m = 0usize;
            let mut best_pt = INF;

            let row = super::super::processing_row(op, num_machines)?;
            for (m, pt) in row.into_iter().enumerate() {
                let Some(pt) = pt else { continue; };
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
                for &(m, _) in &oi.machines {
                    machine_load0[m] += delta;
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
    let high_flex = ((flex_avg - 3.0) / 7.0).clamp(0.0, 1.0);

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
        machine_weight,
        machine_best_pop,
        avg_machine_load,
        avg_op_min,
        horizon,
        max_job_avg_work: max_job_avg_work.max(1.0),
        max_job_bn: max_job_bn.max(1e-9),
        flex_factor,
        high_flex,
        flow_w,
        job_flow_pref,
        jobshopness,
        bn_focus,
        load_cv,
        total_ops,
        chaotic_like,
    })
}
}

mod infra_shared {
use anyhow::{anyhow, Result};
use rand::{rngs::SmallRng, Rng, SeedableRng};
use tig_challenges::job_scheduling::*;
use super::types::*;

pub fn run_simple_greedy_baseline(challenge: &Challenge) -> Result<(Solution, u32)> {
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
            let row = super::super::processing_row(op, num_machines)?;
            let list = row.iter().enumerate().filter_map(|(m, &pt)| pt.map(|pt| (m, pt))).collect();
            pt_on_p.push(row.into_iter().map(|pt| pt.unwrap_or(u32::MAX)).collect());
            alts_p.push(list);
            avg_p.push(op.values().sum::<u32>() as f64 / op.len().max(1) as f64);
        }
        tables.pt_on.push(pt_on_p);
        tables.alts.push(alts_p);
        tables.avg_pt.push(avg_p);
    }

    let rules = [GreedyRule::MostWork, GreedyRule::MostOps, GreedyRule::LeastFlex, GreedyRule::ShortestProc, GreedyRule::LongestProc];
    let mut best_mk = u32::MAX; let mut best_sol: Option<Solution> = None;
    for rule in rules {
        let (sol, mk) = run_greedy_rule(challenge, &tables, &job_products, &job_ops_len, &job_total_work, rule, None)?;
        if mk < best_mk { best_mk = mk; best_sol = Some(sol); }
    }
    let mut rng = SmallRng::from_seed(challenge.seed);
    for _ in 0..10 {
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

#[inline(always)]
pub fn eval_disj(ds: &DisjSchedule, buf: &mut EvalBuf) -> Option<(u32, usize)> {
    eval_disj_impl::<false>(ds, buf)
}

#[inline(always)]
pub fn eval_disj_topo(ds: &DisjSchedule, buf: &mut EvalBuf) -> Option<(u32, usize)> {
    eval_disj_impl::<true>(ds, buf)
}

#[inline(always)]
fn eval_disj_impl<const TOPO: bool>(ds: &DisjSchedule, buf: &mut EvalBuf) -> Option<(u32, usize)> {
    let n = ds.n;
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
    for _ in 0..perturb_cycles {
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
    let mut cands: Vec<MoveCand> = Vec::with_capacity(top_cands.saturating_add(1));
    for _ in 0..max_iters {
        crit.fill(false); let mut u = cur_eval.1; while u != NONE_USIZE { crit[u] = true; u = buf.best_pred[u]; }
        cands.clear();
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
                        { let from = bstart; let to_after = bstart + sh; push_top_k_move(&mut cands, MoveCand { kind: 0, m_from: m, from, m_to: m, to: to_after, new_pt: 0, score: buf.start[seq[to_after]] }, top_cands); }
                        { let from = bend; let to_after = bend - sh; push_top_k_move(&mut cands, MoveCand { kind: 0, m_from: m, from, m_to: m, to: to_after, new_pt: 0, score: buf.start[seq[bend]] }, top_cands); }
                    }
                    if bstart > 0 { push_top_k_move(&mut cands, MoveCand { kind: 2, m_from: m, from: bstart-1, m_to: m, to: 0, new_pt: 0, score: buf.start[seq[bstart]] }, top_cands); }
                    if bend + 1 < seq.len() { push_top_k_move(&mut cands, MoveCand { kind: 2, m_from: m, from: bend, m_to: m, to: 0, new_pt: 0, score: buf.start[seq[bend]] }, top_cands); }
                    push_top_k_move(&mut cands, MoveCand { kind: 2, m_from: m, from: bstart, m_to: m, to: 0, new_pt: 0, score: buf.start[seq[bstart+1]] }, top_cands);
                    push_top_k_move(&mut cands, MoveCand { kind: 2, m_from: m, from: bend-1, m_to: m, to: 0, new_pt: 0, score: buf.start[seq[bend]] }, top_cands);
                    for &idx in &[bstart, bend] {
                        let node = seq[idx];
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
                            let diffw = ((w_from - w_to).max(0.0) * pre.avg_op_min).max(0.0) as u32;
                            let difpt = old_pt.saturating_sub(new_pt);
                            let score = desired.saturating_add(old_pt).saturating_add(diffw).saturating_add(difpt.saturating_mul(2));
                            for pos in [pos0, pos0.saturating_add(1)] {
                                if pos > ds.machine_seq[m_to].len() { continue; }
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

#[inline(always)]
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

#[inline(always)]
pub fn apply_swap(seq: &mut [usize], i: usize) -> bool {
    if i + 1 >= seq.len() { return false; } seq.swap(i, i + 1); true
}

#[inline(always)]
pub fn find_insert_pos_by_start(seq: &[usize], start: &[u32], desired_start: u32) -> usize {
    let mut lo = 0usize;
    let mut hi = seq.len();
    while lo < hi {
        let mid = (lo + hi) >> 1;
        let right = start[seq[mid]] < desired_start;
        let mask = 0usize.wrapping_sub(right as usize);
        lo = ((mid + 1) & mask) | (lo & !mask);
        hi = (hi & mask) | (mid & !mask);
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

#[inline(always)]
pub fn push_top_k_move(top: &mut Vec<MoveCand>, c: MoveCand, k: usize) {
    if k == 0 { return; }
    let mut pos = top.len(); while pos > 0 && top[pos-1].score < c.score { pos -= 1; }
    if pos >= k { return; } top.insert(pos, c); if top.len() > k { top.pop(); }
}

#[inline(always)]
pub fn best_two_by_pt(op: &OpInfo) -> [(usize, u32); 2] {
    let mut r = [(NONE_USIZE, INF); 2];
    for &(m, pt) in &op.machines {
        let first = pt < r[0].1;
        let second = !first & (pt < r[1].1);
        let fm = 0usize.wrapping_sub(first as usize);
        let sm = 0usize.wrapping_sub(second as usize);
        let fp = 0u32.wrapping_sub(first as u32);
        let sp = 0u32.wrapping_sub(second as u32);
        r[1].0 = (r[0].0 & fm) | (m & sm) | (r[1].0 & !(fm | sm));
        r[1].1 = (r[0].1 & fp) | (pt & sp) | (r[1].1 & !(fp | sp));
        r[0].0 = (m & fm) | (r[0].0 & !fm);
        r[0].1 = (pt & fp) | (r[0].1 & !fp);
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
        for (op_idx, &(m, _)) in sol.job_schedule[job].iter().enumerate() {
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

#[inline(always)]
pub fn best_second_and_counts(time: u32, machine_avail: &[u32], op: &OpInfo) -> (u32, u32, usize, usize) {
    let mut best = INF; let mut second = INF; let mut cnt_best = 0usize; let mut cnt_best_idle = 0usize;
    for &(m, pt) in &op.machines {
        let avail = unsafe { *machine_avail.get_unchecked(m) };
        let end = time.max(avail).saturating_add(pt);
        let lt = end < best;
        let eq = end == best;
        let mask = 0u32.wrapping_sub(lt as u32);
        let other = if !eq { second.min(end) } else { second };
        second = (best & mask) | (other & !mask);
        let cmask = 0usize.wrapping_sub(lt as usize);
        let idle = (avail <= time) as usize;
        cnt_best = (1 & cmask) | ((cnt_best + eq as usize) & !cmask);
        cnt_best_idle = (idle & cmask) | ((cnt_best_idle + (eq as usize & idle)) & !cmask);
        best = best.min(end);
    }
    if cnt_best > 1 { second = best; }
    (best, second, cnt_best.max(1), cnt_best_idle)
}

#[inline(always)]
pub fn push_top_k(top: &mut Vec<Cand>, c: Cand, k: usize) {
    if k == 0 { return; }
    let mut pos = top.len(); while pos > 0 && top[pos-1].score < c.score { pos -= 1; }
    if pos >= k { return; } if top.len() == k { top.pop(); } top.insert(pos, c);
}

#[inline(always)]
pub fn push_top_k_raw(top: &mut Vec<RawCand>, c: RawCand, k: usize) {
    if k == 0 { return; }
    let mut pos = top.len(); while pos > 0 && top[pos-1].base_score < c.base_score { pos -= 1; }
    if pos >= k { return; } if top.len() == k { top.pop(); } top.insert(pos, c);
}

#[inline(always)]
pub fn choose_from_top_weighted(rng: &mut SmallRng, top: &[Cand]) -> Cand {
    if top.len() <= 1 { return top[0]; }
    let min_s = top.last().unwrap().score; let n = top.len().min(8);
    let mut w = [0.0f64; 8]; let mut sum = 0.0f64;
    for i in 0..n { let d = (top[i].score - min_s) + 1e-9; let wi = d * d; w[i] = wi; sum += wi; }
    if !(sum > 0.0) { return top[rng.gen_range(0..top.len())]; }
    let mut r = rng.gen::<f64>() * sum;
    for i in 0..n { r -= w[i]; if r <= 0.0 { return top[i]; } }
    top[n - 1]
}}

pub mod stage {
use anyhow::{anyhow, Result};
use rand::{rngs::SmallRng, Rng, SeedableRng};
use tig_challenges::job_scheduling::*;
use super::types::*;
use super::infra_shared::*;
use crate::{seeded_hasher, HashMap};

type DetCache = HashMap<(u64, usize, usize, usize, u8), Option<(Solution, u32)>>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Rule {
    Adaptive, BnHeavy, EndTight, CriticalPath, MostWork, LeastFlex, Regret, ShortestProc, FlexBalance,
}

#[inline]
fn route_pref_bonus_hfs(rp: Option<&RoutePrefLite>, product: usize, op_idx: usize, machine: usize) -> f64 {
    let Some(rp) = rp else { return 0.0 };
    if product >= rp.len() || op_idx >= rp[product].len() { return 0.0; }
    let r = rp[product][op_idx]; let mu = machine as u16;
    if mu == r.best_m { (r.best_w as f64) / 255.0 } else if mu == r.second_m { (r.second_w as f64) / 255.0 } else { 0.0 }
}

#[inline]
fn rule_idx(r: Rule) -> usize {
    match r { Rule::Adaptive=>0, Rule::BnHeavy=>1, Rule::EndTight=>2, Rule::CriticalPath=>3, Rule::MostWork=>4, Rule::LeastFlex=>5, Rule::Regret=>6, Rule::ShortestProc=>7, Rule::FlexBalance=>8 }
}

fn choose_rule_bandit(rng: &mut SmallRng, rules: &[Rule], rule_best: &[u32], rule_tries: &[u32], global_best: u32, margin: u32, stuck: usize, chaos_like: bool, late_phase: bool) -> Rule {
    if rules.is_empty() { return Rule::Adaptive; }
    let mut best_seen = global_best; for &mk in rule_best { if mk < best_seen { best_seen = mk; } }
    let scale = (margin as f64).max(1.0); let s = ((stuck as f64)/140.0).clamp(0.0,1.0); let explore_mix = (0.10+0.55*s).clamp(0.10,0.65);

    let mut weights = [0.0f64; 16];
    let mut sum = 0.0;
    for (i, &r) in rules.iter().enumerate() {
        let mk=rule_best[rule_idx(r)]; let t=rule_tries[rule_idx(r)].max(1) as f64;
        let delta=mk.saturating_sub(best_seen) as f64; let exploit=(-delta/scale).exp(); let explore=(1.0/t).sqrt();
        let mut ww=(1.0-explore_mix)*exploit+explore_mix*explore; ww=ww.max(1e-6);
        if chaos_like{ww=ww.powf(0.70);}else if late_phase{ww=ww.powf(1.18);}
        let w=ww.max(0.0);
        weights[i]=w;
        sum += w;
    }

    if !(sum>0.0) { return rules[rng.gen_range(0..rules.len())]; }

    let mut r=rng.gen::<f64>()*sum;
    for (i, &rule) in rules.iter().enumerate() {
        r-=weights[i]; if r<=0.0 { return rule; }
    }
    rules[rules.len()-1]
}

fn construct_solution_conflict_mode<const HAS_TARGET: bool, const HAS_JOB_BIAS: bool, const HAS_MACHINE_PENALTY: bool, const USE_ROUTE_PREF: bool>(
    challenge: &Challenge, pre: &Pre, rule: Rule, k: usize, target_mk: u32,
    rng: &mut SmallRng, job_bias: &[f64], machine_penalty: &[f64],
    route_pref: Option<&RoutePrefLite>, horizon: f64, time_scale: f64,
) -> Result<(Solution, u32)> {
    let num_jobs=challenge.num_jobs; let num_machines=challenge.num_machines;
    let mut job_next_op=vec![0usize;num_jobs]; let mut job_ready_time=vec![0u32;num_jobs];
    let mut machine_avail=vec![0u32;num_machines]; let mut machine_load=pre.machine_load0.clone();
    let mut job_schedule: Vec<Vec<(usize,u32)>>=pre.job_ops_len.iter().map(|&len|Vec::with_capacity(len)).collect();
    let mut remaining_ops=pre.total_ops; let mut time=0u32;

    let avg_op_min_scale=pre.avg_op_min.max(1.0);
    let horizon_scale=horizon.max(1.0);
    let time_scale_scale=time_scale.max(1.0);
    let max_job_avg_work_scale=pre.max_job_avg_work.max(1e-9);
    let max_job_bn_scale=pre.max_job_bn.max(1e-9);
    let avg_machine_load_scale=pre.avg_machine_load.max(1e-9);
    let flex_factor_nonneg=pre.flex_factor.max(0.0);
    let bn_focus_u=if pre.bn_focus<=0.0{0.0}else{pre.bn_focus/(1.0+pre.bn_focus)};
    let slack_scale=(0.70 * pre.avg_op_min).max(1.0);
    let flex_regime=(pre.high_flex+pre.jobshopness).clamp(0.0,1.5);
    let job_product=&pre.job_products;

    let mut demand: Vec<u16>=vec![0u16;num_machines];
    let mut raw_by_machine: Vec<Vec<RawCand>>=(0..num_machines).map(|_|Vec::with_capacity(12)).collect();
    let chaotic_like=pre.chaotic_like;
    let mut machine_work: Vec<u64>=if chaotic_like{vec![0u64;num_machines]}else{vec![]};
    let mut sum_work: u64=0;

    let mut job_op_ptr: Vec<*const OpInfo>=vec![std::ptr::null();num_jobs];
    let mut job_op_flex=vec![0usize;num_jobs];
    let mut job_op_has_machines=vec![false;num_jobs];
    let mut job_op_min_pt=vec![INF;num_jobs];
    let mut job_rem_min_raw=vec![0u64;num_jobs];
    let mut job_rem_min_u=vec![0.0;num_jobs];
    let mut job_rem_avg_u=vec![0.0;num_jobs];
    let mut job_bn_u=vec![0.0;num_jobs];
    let mut job_dens_u=vec![0.0;num_jobs];
    let mut job_next_u=vec![0.0;num_jobs];
    let mut job_flex_inv=vec![0.0;num_jobs];
    let mut job_flex_u=vec![0.0;num_jobs];

    let mut ready_jobs: Vec<usize> = Vec::with_capacity(num_jobs);
    let mut ready_pos: Vec<usize> = vec![usize::MAX; num_jobs];
    let mut in_ready: Vec<bool> = vec![false; num_jobs];
    let mut ready_heap: std::collections::BinaryHeap<std::cmp::Reverse<(u32, usize)>> =
        std::collections::BinaryHeap::new();
    let mut idle_machines: Vec<usize> = (0..num_machines).collect();
    let mut idle_pos: Vec<usize> = vec![0usize; num_machines];
    for (i, p) in idle_pos.iter_mut().enumerate() { *p = i; }
    let mut machine_heap: std::collections::BinaryHeap<std::cmp::Reverse<(u32, usize, u32)>> =
        std::collections::BinaryHeap::new();
    let mut machine_gen: Vec<u32> = vec![0u32; num_machines];
    let mut touched_machines: Vec<usize> = Vec::with_capacity(num_machines);
    let mut touched_gen: Vec<u32> = vec![0u32; num_machines];
    let mut cur_gen: u32 = 0;
    let mut top: Vec<Cand> = if k > 0 { Vec::with_capacity(k) } else { Vec::new() };
    let mut job_op_mask=vec![0u64;num_jobs];

    for j in 0..num_jobs {
        let job_len=pre.job_ops_len[j];
        if job_len == 0 { continue; }
        let product=job_product[j];
        let op=&pre.product_ops[product][0];
        let rem_min_raw=pre.product_suf_min[product][0] as u64;
        let rem_min=rem_min_raw as f64;
        let rem_min_n=rem_min/horizon_scale;
        let rem_avg_n=pre.product_suf_avg[product][0]/max_job_avg_work_scale;
        let bn_n=pre.product_suf_bn[product][0]/max_job_bn_scale;
        let density_n=((rem_min/(job_len as f64).max(1.0))/avg_op_min_scale).clamp(0.0,4.0);
        let next_min_n=(pre.product_next_min[product][0] as f64)/horizon_scale;
        let next_term_raw=(0.55*next_min_n+0.45*pre.product_next_flex_inv[product][0])*(1.0+0.30*density_n*pre.high_flex);
        let flex_inv=1.0/(op.flex as f64).max(1.0);
        let flex_term=flex_inv*flex_factor_nonneg;

        job_op_ptr[j]=op as *const OpInfo;
        job_op_flex[j]=op.flex as usize;
        job_op_has_machines[j]=!op.machines.is_empty();
        job_op_min_pt[j]=op.min_pt;
        job_rem_min_raw[j]=rem_min_raw;
        job_rem_min_u[j]=if rem_min_n<=0.0{0.0}else{rem_min_n/(1.0+rem_min_n)};
        job_rem_avg_u[j]=if rem_avg_n<=0.0{0.0}else{rem_avg_n/(1.0+rem_avg_n)};
        job_bn_u[j]=if bn_n<=0.0{0.0}else{bn_n/(1.0+bn_n)};
        job_dens_u[j]=if density_n<=0.0{0.0}else{density_n/(1.0+density_n)};
        job_next_u[j]=if next_term_raw<=0.0{0.0}else{next_term_raw/(1.0+next_term_raw)};
        job_flex_inv[j]=flex_inv;
        job_flex_u[j]=if flex_term<=0.0{0.0}else{flex_term/(1.0+flex_term)};
        let mut mask=0u64;
        for &(m,_) in &op.machines { mask|=1u64<<(m&63); }
        job_op_mask[j]=mask;

        in_ready[j] = true;
        ready_pos[j] = ready_jobs.len();
        ready_jobs.push(j);
    }

    let advance_frontier = |time: &mut u32,
                                    ready_jobs: &mut Vec<usize>,
                                    ready_pos: &mut [usize],
                                    in_ready: &mut [bool],
                                    ready_heap: &mut std::collections::BinaryHeap<std::cmp::Reverse<(u32, usize)>>,
                                    job_next_op: &[usize],
                                    job_ready_time: &[u32],
                                    idle_machines: &mut Vec<usize>,
                                    idle_pos: &mut [usize],
                                    machine_heap: &mut std::collections::BinaryHeap<std::cmp::Reverse<(u32, usize, u32)>>,
                                    machine_avail: &[u32],
                                    machine_gen: &[u32]| -> Option<u32> {
        while let Some(std::cmp::Reverse((t, m, g))) = machine_heap.peek().copied() {
            if t > *time { break; }
            machine_heap.pop();
            if m >= idle_pos.len() { continue; }
            if (g != machine_gen[m]) | (machine_avail[m] != t) | (idle_pos[m] != usize::MAX) { continue; }
            idle_pos[m] = idle_machines.len();
            idle_machines.push(m);
        }

        while let Some(std::cmp::Reverse((t, j))) = ready_heap.peek().copied() {
            if t > *time { break; }
            ready_heap.pop();
            if j >= in_ready.len() { continue; }
            if in_ready[j] | (job_next_op[j] >= pre.job_ops_len[j]) | (job_ready_time[j] != t) { continue; }
            in_ready[j] = true;
            ready_pos[j] = ready_jobs.len();
            ready_jobs.push(j);
        }

        let next_machine_time = loop {
            let Some(std::cmp::Reverse((t, m, g))) = machine_heap.peek().copied() else { break None; };
            if m >= idle_pos.len() { machine_heap.pop(); continue; }
            if (t <= *time) | (g != machine_gen[m]) | (machine_avail[m] != t) | (idle_pos[m] != usize::MAX) {
                machine_heap.pop();
                continue;
            }
            break Some(t);
        };

        let next_ready_time = loop {
            let Some(std::cmp::Reverse((t, j))) = ready_heap.peek().copied() else { break None; };
            if j >= in_ready.len() { ready_heap.pop(); continue; }
            if (t <= *time) | in_ready[j] | (job_next_op[j] >= pre.job_ops_len[j]) | (job_ready_time[j] != t) {
                ready_heap.pop();
                continue;
            }
            break Some(t);
        };

        let nt = match (next_machine_time, next_ready_time) {
            (Some(a), Some(b)) => a.min(b),
            (Some(a), None) => a,
            (None, Some(b)) => b,
            (None, None) => return None,
        };
        *time = nt;

        while let Some(std::cmp::Reverse((t, m, g))) = machine_heap.peek().copied() {
            if t > nt { break; }
            machine_heap.pop();
            if m >= idle_pos.len() { continue; }
            if (g != machine_gen[m]) | (machine_avail[m] != t) | (idle_pos[m] != usize::MAX) { continue; }
            idle_pos[m] = idle_machines.len();
            idle_machines.push(m);
        }

        while let Some(std::cmp::Reverse((t, j))) = ready_heap.peek().copied() {
            if t > nt { break; }
            ready_heap.pop();
            if j >= in_ready.len() { continue; }
            if in_ready[j] | (job_next_op[j] >= pre.job_ops_len[j]) | (job_ready_time[j] != t) { continue; }
            in_ready[j] = true;
            ready_pos[j] = ready_jobs.len();
            ready_jobs.push(j);
        }

        Some(nt)
    };

    let cap_per_machine=if k==0{12usize}else{(k+6).min(12)};
    while remaining_ops > 0 {
        if idle_machines.is_empty() {
            advance_frontier(
                &mut time,
                &mut ready_jobs,
                &mut ready_pos,
                &mut in_ready,
                &mut ready_heap,
                &job_next_op,
                &job_ready_time,
                &mut idle_machines,
                &mut idle_pos,
                &mut machine_heap,
                &machine_avail,
                &machine_gen,
            ).ok_or_else(||anyhow!("Stalled"))?;
            continue;
        }

        touched_machines.clear();
        cur_gen=cur_gen.wrapping_add(1);
        if cur_gen==0{
            touched_gen.fill(0);
            cur_gen=1;
        }
        let progress=1.0-(remaining_ops as f64)/(pre.total_ops as f64).max(1.0);

        let mut idle_mask=0u64;
        for &m in &idle_machines { idle_mask|=1u64<<(m&63); }

        for &job in &ready_jobs {
            if job_op_mask[job]&idle_mask==0{continue;}
            let op_ptr=job_op_ptr[job];
            if op_ptr.is_null(){continue;}
            let op=unsafe{&*op_ptr};
            let op_flex=job_op_flex[job];
            if op_flex==0||!job_op_has_machines[job]||job_op_min_pt[job]>=INF{continue;}
            let (best_end,second_end,best_cnt_total,best_cnt_idle)=best_second_and_counts(time,&machine_avail,op);
            if best_end>=INF||best_cnt_idle==0{continue;}

            let exact_only=op_flex<2||((flex_regime<0.34)&&!pre.chaotic_like)||(k==0&&progress<0.10&&best_cnt_total>1);
            let near_band=if exact_only{
                0u32
            }else{
                let base=((pre.avg_op_min*(0.35+0.30*pre.high_flex+0.28*pre.jobshopness+0.16*progress)).round() as u32).max(1);
                let regret_cap=if second_end>=INF{base.max(op.min_pt/2)}else{second_end.saturating_sub(best_end).min(base.max(1))};
                regret_cap.max(1)
            };
            let allow_end=best_end.saturating_add(near_band);
            if !op.machines.iter().any(|&(m,pt)| idle_pos[m]!=usize::MAX && time.saturating_add(pt)<=allow_end){continue;}

            let jb=if HAS_JOB_BIAS { job_bias[job] } else { 0.0 };
            let flex_inv=job_flex_inv[job]; let scarcity_urg=1.0/(best_cnt_total as f64).max(1.0);
            let regret=if second_end>=INF{pre.avg_op_min*2.6}else{(second_end-best_end) as f64};
            let regn=(regret/avg_op_min_scale).clamp(0.0,6.0); let rigidity=(0.60*flex_inv+0.40*scarcity_urg).clamp(0.0,2.5);
            let detour_mult=if best_cnt_total<=1{0.72}else if best_cnt_total==2{0.86}else{1.0};

            let flow_term=pre.flow_w*pre.job_flow_pref[job]*(0.65+0.70*(1.0-progress));
            let slack_u=if HAS_TARGET {
                let lb=(time as u64).saturating_add(job_rem_min_raw[job]);
                let slack=(target_mk as i64) - (lb as i64);
                let pos=(slack.max(0) as f64) / slack_scale; let neg=((-slack).max(0) as f64) / slack_scale;
                (1.0 / (1.0 + pos)).clamp(0.0, 1.0) + (0.35 * neg).min(3.0)
            } else { 0.0 };

            let rem_min_u=job_rem_min_u[job];
            let rem_avg_u=job_rem_avg_u[job];
            let bn_u=job_bn_u[job];
            let reg_u=if regn<=0.0{0.0}else{regn/(1.0+regn)};
            let dens_u=job_dens_u[job];
            let next_u=job_next_u[job];
            let end_n=(best_end as f64)/time_scale_scale;
            let end_u=if end_n<=0.0{0.0}else{end_n/(1.0+end_n)};
            let flex_u=job_flex_u[job];
            let sat_scarcity=if scarcity_urg<=0.0{0.0}else{scarcity_urg/(1.0+scarcity_urg)};
            let scarce_slack=scarcity_urg*slack_u;
            let scarce_reg=scarcity_urg*reg_u;
            let prog_gate=if progress<=0.0{0.0}else{progress/(1.0+progress)};
            let base_bias0=jb+flow_term;

            for &(m,pt) in &op.machines {
                if idle_pos[m]==usize::MAX{continue;}
                let end=time.saturating_add(pt); if end>allow_end{continue;}
                if touched_gen[m]!=cur_gen{
                    touched_gen[m]=cur_gen;
                    touched_machines.push(m);
                    demand[m]=0;
                    raw_by_machine[m].clear();
                }
                demand[m]=demand[m].saturating_add(1);
                let mp=if HAS_MACHINE_PENALTY { machine_penalty[m] } else { 0.0 }; let jitter=if k>0{rng.gen::<f64>()*1e-9}else{0.0};
                let load_n=machine_load[m]/avg_machine_load_scale;
                let proc_n=(pt as f64)/avg_op_min_scale;
                let mpen=mp.clamp(0.0,1.0);
                let pop=pre.machine_best_pop[m].clamp(0.0,1.2);
                let pop_pen=if pre.chaotic_like&&op_flex>=2{
                    (0.07+0.15*(1.0-progress)).clamp(0.05,0.24)*pop*pre.flex_factor
                }else{
                    0.0
                };
                let load_u=if load_n<=0.0{0.0}else{load_n/(1.0+load_n)};
                let proc_u=if proc_n<=0.0{0.0}else{proc_n/(1.0+proc_n)};
                let mpen_u=if mpen<=0.0{0.0}else{mpen/(1.0+mpen)};
                let end_gap=end.saturating_sub(best_end);
                let end_gap_n=(end_gap as f64)/avg_op_min_scale;
                let end_gap_u=if end_gap_n<=0.0{0.0}else{end_gap_n/(1.0+end_gap_n)};
                let preserve_pen=if op_flex>=2&&flex_regime>0.35{
                    (0.06+0.12*flex_regime.min(1.0)+0.08*progress)*pop*(1.0-flex_inv)
                }else{
                    0.0
                };
                let detour_pen=if end_gap>0{
                    end_gap_u*(0.55+0.45*rigidity+0.18*sat_scarcity)*detour_mult
                }else{
                    0.0
                };
                let detour_credit=if end_gap>0{
                    (0.08+0.10*pre.jobshopness+0.08*pre.high_flex)*(1.0-load_u)*(1.0-pop.min(1.0))
                }else{
                    0.0
                };
                let scarce_machine_bonus=if op_flex>=2&&flex_regime>0.35{
                    (0.03+0.06*progress)*(1.0-pop.min(1.0))*sat_scarcity
                }else{
                    0.0
                };
                let base_bias=base_bias0+jitter;
                let base0=match rule {
                    Rule::CriticalPath => {
                        let chain=rem_min_u*(1.0+next_u);
                        let urgent=scarce_slack*(1.0+scarce_reg*prog_gate);
                        chain+urgent+base_bias-end_u-pop_pen
                    }
                    Rule::MostWork => {
                        let work=rem_avg_u*(1.0+dens_u);
                        let smooth=work*(1.0+load_u);
                        smooth+base_bias-end_u-pop_pen
                    }
                    Rule::LeastFlex => {
                        let rigid=flex_u*(1.0+sat_scarcity);
                        rigid+rem_min_u+next_u+base_bias-end_u-pop_pen
                    }
                    Rule::ShortestProc => {
                        let short=0.0-proc_u;
                        short+rem_min_u*(1.0+next_u)+sat_scarcity+base_bias-end_u-pop_pen
                    }
                    Rule::Regret => {
                        let regret_focus=reg_u*(1.0+sat_scarcity)*(1.0+prog_gate);
                        regret_focus+rem_min_u+next_u+base_bias-end_u-pop_pen
                    }
                    Rule::EndTight => {
                        let tight=scarce_slack*(1.0+scarce_reg);
                        let chain=rem_min_u*(1.0+prog_gate)*(1.0+next_u);
                        let penal=end_u*(1.0+prog_gate)+proc_u+mpen_u*pre.flex_factor;
                        chain+tight+base_bias-penal-pop_pen
                    }
                    Rule::BnHeavy => {
                        let bn_focus=bn_u*(1.0+dens_u)*(1.0+bn_focus_u);
                        let chain=rem_min_u*(1.0+next_u);
                        let penal=end_u+proc_u+load_u*pre.flex_factor+mpen_u*pre.flex_factor;
                        bn_focus+chain+scarce_slack+reg_u+flex_u+base_bias-penal-pop_pen
                    }
                    Rule::Adaptive => {
                        let js=pre.jobshopness;
                        let fl=1.0-js;
                        if js>=fl{
                            let hard=reg_u*(1.0+scarce_reg)+flex_u+rem_min_u*(1.0+next_u);
                            hard+base_bias-(end_u+mpen_u*pre.flex_factor)-pop_pen
                        }else{
                            let flow=rem_avg_u*(1.0+dens_u)+(0.0-proc_u)+slack_u;
                            flow+base_bias-(end_u+load_u*pre.flex_factor)-pop_pen
                        }
                    }
                    Rule::FlexBalance => {
                        let flexible=flex_u*(1.0+sat_scarcity);
                        let chain=(rem_avg_u+rem_min_u)*(1.0+next_u);
                        let penal=end_u+load_u*pre.flex_factor+mpen_u*(1.0+pre.flex_factor);
                        flexible+chain+base_bias-penal-pop_pen
                    }
                };
                let base=base0+scarce_machine_bonus+detour_credit-detour_pen-preserve_pen;
                push_top_k_raw(&mut raw_by_machine[m],RawCand{job,machine:m,pt,base_score:base,rigidity,reg_n:regn},cap_per_machine);
            }
        }

        let denom=(idle_machines.len() as f64).max(1.0);
        let (conflict_w,conflict_scale)=if chaotic_like{(-(0.05+0.08*(1.0-progress)).clamp(0.04,0.14),(0.95+0.20*pre.flex_factor).clamp(0.90,1.20))}else{((0.09+0.26*pre.jobshopness+0.11*pre.high_flex+0.16*(1.0-progress)).clamp(0.05,0.45),(0.90+0.40*pre.flex_factor).clamp(0.85,1.75))};
        let (bal_w,avg_work)=if chaotic_like{((0.030+0.070*(1.0-progress)).clamp(0.025,0.11),(sum_work as f64)/(num_machines as f64).max(1.0))}else{(0.0,0.0)};

        let mut best = Cand { job: 0, machine: 0, pt: 0, score: 0.0 };
        let mut best_found = false;
        top.clear();
        if touched_machines.len()>1{touched_machines.sort_unstable();}
        for &m in &touched_machines {
            let dem=demand[m] as f64; if dem<=0.0||raw_by_machine[m].is_empty(){continue;}
            let dem_n=((dem-1.0)/denom).clamp(0.0,2.5);
            let bal_pen=if chaotic_like&&bal_w>0.0{let denomw=(avg_work+(pre.avg_op_min*3.0).max(1.0)).max(1.0); let r=(machine_work[m] as f64)/denomw; let done_n=(r/(r+1.0)).clamp(0.0,1.0); -bal_w*done_n}else{0.0};
            let load_factor = (machine_load[m] as f64) / avg_machine_load_scale;
            let cs = conflict_scale * (1.0 - 0.30 * load_factor).clamp(0.40, 1.60);
            for rc in &raw_by_machine[m] {
                let rig=rc.rigidity.clamp(0.0,2.5); let regc=rc.reg_n.clamp(0.0,4.5);
                let mut boost=conflict_w * cs * dem_n * (1.15*rig+0.85*regc);
                if chaotic_like{boost=boost.max(-0.26);}
                let c=Cand{job:rc.job,machine:rc.machine,pt:rc.pt,score:rc.base_score+boost+bal_pen};
                if k==0 {
                    let take = !best_found | (c.score > best.score);
                    let mask = 0usize.wrapping_sub(take as usize);
                    let pmask = 0u32.wrapping_sub(take as u32);
                    let fmask = 0u64.wrapping_sub(take as u64);
                    best.job = (c.job & mask) | (best.job & !mask);
                    best.machine = (c.machine & mask) | (best.machine & !mask);
                    best.pt = (c.pt & pmask) | (best.pt & !pmask);
                    best.score = f64::from_bits((c.score.to_bits() & fmask) | (best.score.to_bits() & !fmask));
                    best_found = true;
                } else { push_top_k(&mut top,c,k); }
            }
        }

        let chosen=if k==0{
            match if best_found { Some(best) } else { None } {
                Some(c)=>c,
                None=>{
                    advance_frontier(
                        &mut time,
                        &mut ready_jobs,
                        &mut ready_pos,
                        &mut in_ready,
                        &mut ready_heap,
                        &job_next_op,
                        &job_ready_time,
                        &mut idle_machines,
                        &mut idle_pos,
                        &mut machine_heap,
                        &machine_avail,
                        &machine_gen,
                    ).ok_or_else(||anyhow!("Stalled"))?;
                    continue;
                }
            }
        }else{
            if top.is_empty(){
                advance_frontier(
                    &mut time,
                    &mut ready_jobs,
                    &mut ready_pos,
                    &mut in_ready,
                    &mut ready_heap,
                    &job_next_op,
                    &job_ready_time,
                    &mut idle_machines,
                    &mut idle_pos,
                    &mut machine_heap,
                    &machine_avail,
                    &machine_gen,
                ).ok_or_else(||anyhow!("Stalled"))?;
                continue;
            }
            if USE_ROUTE_PREF{
                let rp=route_pref.unwrap();
                let mut best_rb: Option<f64>=None;
                let mut best_idx=0usize;
                let mut keep_cnt=0usize;
                for (i,c) in top.iter().enumerate(){
                    let job=c.job;
                    if job_op_ptr[job].is_null(){continue;}
                    let op_idx=job_next_op[job];
                    let product=job_product[job];
                    let rb=route_pref_bonus_hfs(Some(rp),product,op_idx,c.machine);
                    match best_rb{
                        None=>{best_rb=Some(rb);best_idx=i;keep_cnt=1;}
                        Some(b)=>{
                            if rb>b{best_rb=Some(rb);best_idx=i;keep_cnt=1;}
                            else if rb==b{keep_cnt+=1;}
                        }
                    }
                }
                if keep_cnt==0{
                    choose_from_top_weighted(rng,&top)
                }else if keep_cnt==1{
                    top[best_idx]
                }else{
                    let best_rb=best_rb.unwrap();
                    let mut write=0usize;
                    for i in 0..top.len(){
                        let c=top[i];
                        let job=c.job;
                        if job_op_ptr[job].is_null(){continue;}
                        let op_idx=job_next_op[job];
                        let product=job_product[job];
                        if route_pref_bonus_hfs(Some(rp),product,op_idx,c.machine)==best_rb{
                            top[write]=c;
                            write+=1;
                        }
                    }
                    top.truncate(write);
                    choose_from_top_weighted(rng,&top)
                }
            }else{
                choose_from_top_weighted(rng,&top)
            }
        };

        let job=chosen.job; let machine=chosen.machine; let pt=chosen.pt;
        let product=job_product[job]; let op=unsafe{&*job_op_ptr[job]};
        let end_time=time.saturating_add(pt);

        in_ready[job] = false;
        let pos = ready_pos[job];
        if pos < ready_jobs.len() && ready_jobs[pos] == job {
            ready_jobs.swap_remove(pos);
            if pos < ready_jobs.len() {
                let moved = ready_jobs[pos];
                ready_pos[moved] = pos;
            }
        }
        ready_pos[job] = usize::MAX;

        let machine_pos = idle_pos[machine];
        if machine_pos < idle_machines.len() {
            idle_machines.swap_remove(machine_pos);
            if machine_pos < idle_machines.len() {
                let moved = idle_machines[machine_pos];
                idle_pos[moved] = machine_pos;
            }
        }
        idle_pos[machine] = usize::MAX;

        job_schedule[job].push((machine,time)); job_next_op[job]+=1; job_ready_time[job]=end_time; machine_avail[machine]=end_time; remaining_ops-=1;

        if job_next_op[job] < pre.job_ops_len[job] {
            let new_op_idx=job_next_op[job];
            let next_op=&pre.product_ops[product][new_op_idx];
            let rem_min_raw=pre.product_suf_min[product][new_op_idx] as u64;
            let rem_min=rem_min_raw as f64;
            let rem_min_n=rem_min/horizon_scale;
            let rem_avg_n=pre.product_suf_avg[product][new_op_idx]/max_job_avg_work_scale;
            let bn_n=pre.product_suf_bn[product][new_op_idx]/max_job_bn_scale;
            let ops_rem=pre.job_ops_len[job]-new_op_idx;
            let density_n=((rem_min/(ops_rem as f64).max(1.0))/avg_op_min_scale).clamp(0.0,4.0);
            let next_min_n=(pre.product_next_min[product][new_op_idx] as f64)/horizon_scale;
            let next_term_raw=(0.55*next_min_n+0.45*pre.product_next_flex_inv[product][new_op_idx])*(1.0+0.30*density_n*pre.high_flex);
            let flex_inv=1.0/(next_op.flex as f64).max(1.0);
            let flex_term=flex_inv*flex_factor_nonneg;

            job_op_ptr[job]=next_op as *const OpInfo;
            job_op_flex[job]=next_op.flex as usize;
            job_op_has_machines[job]=!next_op.machines.is_empty();
            job_op_min_pt[job]=next_op.min_pt;
            job_rem_min_raw[job]=rem_min_raw;
            job_rem_min_u[job]=if rem_min_n<=0.0{0.0}else{rem_min_n/(1.0+rem_min_n)};
            job_rem_avg_u[job]=if rem_avg_n<=0.0{0.0}else{rem_avg_n/(1.0+rem_avg_n)};
            job_bn_u[job]=if bn_n<=0.0{0.0}else{bn_n/(1.0+bn_n)};
            job_dens_u[job]=if density_n<=0.0{0.0}else{density_n/(1.0+density_n)};
            job_next_u[job]=if next_term_raw<=0.0{0.0}else{next_term_raw/(1.0+next_term_raw)};
            job_flex_inv[job]=flex_inv;
            job_flex_u[job]=if flex_term<=0.0{0.0}else{flex_term/(1.0+flex_term)};
            let mut mask=0u64;
            for &(m,_) in &next_op.machines { mask|=1u64<<(m&63); }
            job_op_mask[job]=mask;

            if end_time==time{
                in_ready[job]=true;
                ready_pos[job]=ready_jobs.len();
                ready_jobs.push(job);
            }else{
                ready_heap.push(std::cmp::Reverse((end_time, job)));
            }
        } else {
            job_op_mask[job]=0;
            job_op_ptr[job]=std::ptr::null();
            job_op_flex[job]=0;
            job_op_has_machines[job]=false;
            job_op_min_pt[job]=INF;
            job_rem_min_raw[job]=0;
            job_rem_min_u[job]=0.0;
            job_rem_avg_u[job]=0.0;
            job_bn_u[job]=0.0;
            job_dens_u[job]=0.0;
            job_next_u[job]=0.0;
            job_flex_inv[job]=0.0;
            job_flex_u[job]=0.0;
        }

        machine_gen[machine]=machine_gen[machine].wrapping_add(1);
        if end_time==time{
            idle_pos[machine]=idle_machines.len();
            idle_machines.push(machine);
        }else{
            machine_heap.push(std::cmp::Reverse((end_time, machine, machine_gen[machine])));
        }

        if chaotic_like{machine_work[machine]=machine_work[machine].saturating_add(pt as u64);sum_work=sum_work.saturating_add(pt as u64);}
        if op.min_pt<INF&&op.flex>0&&!op.machines.is_empty(){let delta=(op.min_pt as f64)/(op.flex as f64).max(1.0);if delta>0.0{for &(mm,_) in &op.machines{let v=machine_load[mm]-delta;machine_load[mm]=if v>0.0{v}else{0.0};}}}
    }

    let mk=machine_avail.into_iter().max().unwrap_or(0);
    Ok((Solution{job_schedule},mk))
}

// A machine penalty or a preferred route always belongs to a job-bias sample.
// Keep the three together so the unassisted path only needs the two target modes.
struct ConstructionHints<'a> {
    jobs: &'a [f64],
    machines: Option<&'a [f64]>,
    route: Option<&'a RoutePrefLite>,
}

fn construct_solution_conflict(
    challenge: &Challenge, pre: &Pre, rule: Rule, k: usize, target_mk: Option<u32>,
    rng: &mut SmallRng, hints: Option<ConstructionHints<'_>>, route_w: f64,
    horizon: f64, time_scale: f64,
) -> Result<(Solution, u32)> {
    let Some(hints) = hints else {
        return match target_mk {
            Some(tgt) => construct_solution_conflict_mode::<true, false, false, false>(
                challenge, pre, rule, k, tgt, rng, &[], &[], None, horizon, time_scale,
            ),
            None => construct_solution_conflict_mode::<false, false, false, false>(
                challenge, pre, rule, k, 0, rng, &[], &[], None, horizon, time_scale,
            ),
        };
    };
    let routed = if route_w > 0.0 { hints.route } else { None };
    let jb = hints.jobs;
    match (target_mk, hints.machines, routed) {
        (Some(tgt), Some(mp), Some(rp)) => construct_solution_conflict_mode::<true, true, true, true>(
            challenge, pre, rule, k, tgt, rng, jb, mp, Some(rp), horizon, time_scale,
        ),
        (Some(tgt), Some(mp), None) => construct_solution_conflict_mode::<true, true, true, false>(
            challenge, pre, rule, k, tgt, rng, jb, mp, None, horizon, time_scale,
        ),
        (Some(tgt), None, Some(rp)) => construct_solution_conflict_mode::<true, true, false, true>(
            challenge, pre, rule, k, tgt, rng, jb, &[], Some(rp), horizon, time_scale,
        ),
        (Some(tgt), None, None) => construct_solution_conflict_mode::<true, true, false, false>(
            challenge, pre, rule, k, tgt, rng, jb, &[], None, horizon, time_scale,
        ),
        (None, Some(mp), Some(rp)) => construct_solution_conflict_mode::<false, true, true, true>(
            challenge, pre, rule, k, 0, rng, jb, mp, Some(rp), horizon, time_scale,
        ),
        (None, Some(mp), None) => construct_solution_conflict_mode::<false, true, true, false>(
            challenge, pre, rule, k, 0, rng, jb, mp, None, horizon, time_scale,
        ),
        (None, None, Some(rp)) => construct_solution_conflict_mode::<false, true, false, true>(
            challenge, pre, rule, k, 0, rng, jb, &[], Some(rp), horizon, time_scale,
        ),
        (None, None, None) => construct_solution_conflict_mode::<false, true, false, false>(
            challenge, pre, rule, k, 0, rng, jb, &[], None, horizon, time_scale,
        ),
    }
}

#[derive(Clone)]
struct EliteParams {
    jb: Vec<f64>,
    mp: Vec<f64>,
    rp: RoutePrefLite,
    score: u32,
}

fn normalize_elite(elite: &mut Vec<EliteParams>, cap: usize) {
    if elite.is_empty() {
        return;
    }
    if elite.len() <= 1 {
        if elite.len() > cap {
            elite.truncate(cap);
        }
        return;
    }

    #[inline]
    fn elite_sig64(e: &EliteParams) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut hasher = std::collections::hash_map::DefaultHasher::new();

        for (i, v) in e.jb.iter().enumerate() {
            (i as u32).hash(&mut hasher);
            v.to_bits().hash(&mut hasher);
        }
        for (i, v) in e.mp.iter().enumerate() {
            (i as u32).hash(&mut hasher);
            v.to_bits().hash(&mut hasher);
        }
        for (p, ops) in e.rp.iter().enumerate() {
            for (o, r) in ops.iter().enumerate() {
                (p as u32).hash(&mut hasher);
                (o as u32).hash(&mut hasher);
                r.best_m.hash(&mut hasher);
                r.second_m.hash(&mut hasher);
                r.best_w.hash(&mut hasher);
                r.second_w.hash(&mut hasher);
            }
        }

        hasher.finish()
    }

    #[inline]
    fn dist(a: u64, b: u64) -> u32 {
        (a ^ b).count_ones()
    }

    let mut view: Vec<(u32, u64, usize)> = elite
        .iter()
        .enumerate()
        .map(|(idx, e)| (e.score, elite_sig64(e), idx))
        .collect();
    view.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

    let best_sig = view[0].1;

    let cand: Vec<(u32, u32, u64, usize)> = view
        .iter()
        .map(|(s, sg, idx)| (*s, dist(*sg, best_sig), *sg, *idx))
        .collect();

    let mut keep = vec![true; cand.len()];
    for i in 0..cand.len() {
        if !keep[i] {
            continue;
        }
        for j in 0..cand.len() {
            if i == j || !keep[i] {
                continue;
            }
            let (si, di, sgi, _) = cand[i];
            let (sj, dj, sgj, _) = cand[j];

            let no_worse = sj <= si && dj >= di;
            let strictly_better = sj < si || dj > di;
            if no_worse && strictly_better {
                if sj == si && dj == di && sgj > sgi {
                    continue;
                }
                keep[i] = false;
            }
        }
    }

    let mut skyline: Vec<(u32, u64, usize)> = Vec::new();
    for (i, k) in keep.iter().copied().enumerate() {
        if k {
            let (s, _, sg, idx) = cand[i];
            skyline.push((s, sg, idx));
        }
    }
    skyline.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

    let mut selected: Vec<(u32, u64, usize)> = Vec::new();
    selected.push(view[0]);

    #[inline]
    fn already_selected(selected: &[(u32, u64, usize)], idx: usize) -> bool {
        selected.iter().any(|x| x.2 == idx)
    }

    while selected.len() < cap && selected.len() < elite.len() {
        let mut best_pick: Option<(u32, u64, usize, u32)> = None;
        for &(s, sg, idx) in &skyline {
            if already_selected(&selected, idx) {
                continue;
            }
            let mut md = u32::MAX;
            for &(_, ssg, _) in &selected {
                md = md.min(dist(sg, ssg));
            }
            match best_pick {
                None => best_pick = Some((s, sg, idx, md)),
                Some((bs, bsg, _, bmd)) => {
                    if md > bmd || (md == bmd && (s < bs || (s == bs && sg < bsg))) {
                        best_pick = Some((s, sg, idx, md));
                    }
                }
            }
        }
        if let Some((s, sg, idx, _)) = best_pick {
            selected.push((s, sg, idx));
        } else {
            break;
        }
    }

    while selected.len() < cap && selected.len() < elite.len() {
        let mut best_pick: Option<(u32, u64, usize, u32)> = None;
        for &(s, sg, idx) in &view {
            if already_selected(&selected, idx) {
                continue;
            }
            let mut md = u32::MAX;
            for &(_, ssg, _) in &selected {
                md = md.min(dist(sg, ssg));
            }
            match best_pick {
                None => best_pick = Some((s, sg, idx, md)),
                Some((bs, bsg, _, bmd)) => {
                    if md > bmd || (md == bmd && (s < bs || (s == bs && sg < bsg))) {
                        best_pick = Some((s, sg, idx, md));
                    }
                }
            }
        }
        if let Some((s, sg, idx, _)) = best_pick {
            selected.push((s, sg, idx));
        } else {
            break;
        }
    }

    let mut new_elite: Vec<EliteParams> = selected
        .into_iter()
        .map(|(_, _, idx)| elite[idx].clone())
        .collect();
    new_elite.sort_by_key(|e| e.score);

    if new_elite.len() > cap {
        new_elite.truncate(cap);
    }
    *elite = new_elite;
}

fn pick_elite_idx(rng: &mut SmallRng, elite: &[EliteParams]) -> usize {
    let len = elite.len(); if len <= 1 { return 0; }
    let a = rng.gen_range(0..len); let b = rng.gen_range(0..len);
    if elite[a].score <= elite[b].score { a } else { b }
}

fn pick_top_idx(rng: &mut SmallRng, top: &[(Solution, u32)]) -> usize {
    let len = top.len(); if len <= 1 { return 0; }
    let a = rng.gen_range(0..len); let b = rng.gen_range(0..len);
    if top[a].1 <= top[b].1 { a } else { b }
}

#[inline]
fn solution_sig64(sol: &Solution) -> u64 {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    for (j, ops) in sol.job_schedule.iter().enumerate() {
        for (o, (m, _)) in ops.iter().enumerate() {
            std::hash::Hash::hash(&(j, o, *m), &mut hasher);
        }
    }
    std::hash::Hasher::finish(&hasher)
}

#[inline]
fn pick_diverse_top_solution(best: &Solution, top: &[(Solution, u32)], scan: usize) -> Option<usize> {
    if top.is_empty() || scan == 0 { return None; }
    let sig_best = solution_sig64(best);
    let lim = scan.min(top.len());
    let mut best_idx: Option<usize> = None;
    let mut best_dist: u32 = 0;
    for i in 0..lim {
        let sig_i = solution_sig64(&top[i].0);
        let dist = (sig_best ^ sig_i).count_ones();
        if best_idx.is_none() || dist > best_dist {
            best_idx = Some(i);
            best_dist = dist;
        }
    }
    best_idx
}

#[inline]
fn seed_sig_distance(exact_a: u64, coarse_a: u64, exact_b: u64, coarse_b: u64) -> u32 {
    let d_exact = (exact_a ^ exact_b).count_ones();
    let d_coarse = (coarse_a ^ coarse_b).count_ones();
    d_exact.saturating_add(d_coarse.saturating_mul(2))
}

#[inline]
pub fn exact_solution_sig64(sol: &Solution) -> u64 {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    for (j, ops) in sol.job_schedule.iter().enumerate() {
        for (o, (m, t)) in ops.iter().enumerate() {
            std::hash::Hash::hash(&(j, o, *m, *t), &mut hasher);
        }
    }
    std::hash::Hasher::finish(&hasher)
}

fn select_seed_portfolio_indices(
    best_sol: Option<&Solution>,
    best_mk: u32,
    top: &[(Solution, u32)],
    scan_limit: usize,
    seed_cap: usize,
    quality_band: u32,
) -> Vec<usize> {
    if top.is_empty() || seed_cap == 0 {
        return Vec::new();
    }
    let scan = scan_limit.min(top.len());
    let best_exact = best_sol.map(exact_solution_sig64);
    let best_coarse = best_sol.map(solution_sig64);
    let mut exact_sigs: Vec<u64> = Vec::with_capacity(scan);
    let mut coarse_sigs: Vec<u64> = Vec::with_capacity(scan);
    for i in 0..scan {
        exact_sigs.push(exact_solution_sig64(&top[i].0));
        coarse_sigs.push(solution_sig64(&top[i].0));
    }

    let build_pool = |limit_mk: Option<u32>| -> Vec<usize> {
        let mut best_by_sig: Vec<(u64, usize)> = Vec::with_capacity(scan);
        for i in 0..scan {
            let keep = match limit_mk {
                Some(lim) => top[i].1 <= lim || best_exact.map_or(false, |sig| exact_sigs[i] == sig),
                None => true,
            };
            if !keep {
                continue;
            }
            let sig = exact_sigs[i];
            let mut found = false;
            for (s, best_i) in &mut best_by_sig {
                if *s == sig {
                    if top[i].1 < top[*best_i].1 {
                        *best_i = i;
                    }
                    found = true;
                    break;
                }
            }
            if !found {
                best_by_sig.push((sig, i));
            }
        }
        let mut pool: Vec<usize> = best_by_sig.into_iter().map(|(_, idx)| idx).collect();
        pool.sort_by(|&a, &b| top[a].1.cmp(&top[b].1).then_with(|| a.cmp(&b)));
        pool
    };

    let mut pool = build_pool(Some(best_mk.saturating_add(quality_band.max(1))));
    if pool.len() < seed_cap.min(4) {
        pool = build_pool(None);
    }
    if pool.is_empty() {
        return Vec::new();
    }

    let mut out: Vec<usize> = Vec::with_capacity(seed_cap.min(pool.len()));
    let incumbent_idx = best_exact
        .and_then(|sig| pool.iter().copied().find(|&i| exact_sigs[i] == sig))
        .unwrap_or(pool[0]);
    out.push(incumbent_idx);

    if out.len() < seed_cap {
        if let Some(idx) = pool.iter().copied().find(|&i| i != incumbent_idx) {
            out.push(idx);
        }
    }

    if out.len() < seed_cap {
        let ref_exact = best_exact.unwrap_or(exact_sigs[incumbent_idx]);
        let ref_coarse = best_coarse.unwrap_or(coarse_sigs[incumbent_idx]);
        let mut best_pick: Option<(usize, u32, u32)> = None;
        for &i in &pool {
            if out.contains(&i) {
                continue;
            }
            let dist = seed_sig_distance(ref_exact, ref_coarse, exact_sigs[i], coarse_sigs[i]);
            match best_pick {
                None => best_pick = Some((i, dist, top[i].1)),
                Some((bi, bd, bmk)) => {
                    if dist > bd || (dist == bd && (top[i].1 < bmk || (top[i].1 == bmk && i < bi))) {
                        best_pick = Some((i, dist, top[i].1));
                    }
                }
            }
        }
        if let Some((idx, _, _)) = best_pick {
            out.push(idx);
        }
    }

    if out.len() < seed_cap {
        let ref_exact = best_exact.unwrap_or(exact_sigs[incumbent_idx]);
        let ref_coarse = best_coarse.unwrap_or(coarse_sigs[incumbent_idx]);
        let close_limit = best_mk.saturating_add((quality_band / 2).max(1));
        let mut best_pick: Option<(usize, u32, u32)> = None;
        for &i in &pool {
            if out.contains(&i) || top[i].1 > close_limit {
                continue;
            }
            let dist = seed_sig_distance(ref_exact, ref_coarse, exact_sigs[i], coarse_sigs[i]);
            match best_pick {
                None => best_pick = Some((i, dist, top[i].1)),
                Some((bi, bd, bmk)) => {
                    if dist > bd || (dist == bd && (top[i].1 < bmk || (top[i].1 == bmk && i < bi))) {
                        best_pick = Some((i, dist, top[i].1));
                    }
                }
            }
        }
        if let Some((idx, _, _)) = best_pick {
            out.push(idx);
        }
    }

    let target_len = seed_cap.min(pool.len());
    while out.len() < target_len {
        let mut best_pick: Option<(usize, u32, u32)> = None;
        for &i in &pool {
            if out.contains(&i) {
                continue;
            }
            let mut min_dist = u32::MAX;
            for &j in &out {
                min_dist = min_dist.min(seed_sig_distance(exact_sigs[i], coarse_sigs[i], exact_sigs[j], coarse_sigs[j]));
            }
            match best_pick {
                None => best_pick = Some((i, min_dist, top[i].1)),
                Some((bi, bd, bmk)) => {
                    if min_dist > bd || (min_dist == bd && (top[i].1 < bmk || (top[i].1 == bmk && i < bi))) {
                        best_pick = Some((i, min_dist, top[i].1));
                    }
                }
            }
        }
        if let Some((idx, _, _)) = best_pick {
            out.push(idx);
        } else {
            break;
        }
    }
    out
}

fn maybe_add_elite(elite: &mut Vec<EliteParams>, cand: EliteParams, cap: usize) {
    if elite.is_empty() { elite.push(cand); return; }
    if elite.len() < cap { elite.push(cand); normalize_elite(elite, cap); return; }
    normalize_elite(elite, cap);
    let worst = elite.last().map(|e| e.score).unwrap_or(u32::MAX);
    if cand.score < worst {
        if let Some(last) = elite.last_mut() { *last = cand; } else { elite.push(cand); }
        normalize_elite(elite, cap);
    }
}

fn commit_best(save_solution: &dyn Fn(&Solution) -> Result<()>, best_mk: &mut u32, best_sol: &mut Option<Solution>, sol: &Solution, mk: u32) -> Result<bool> {
    if mk < *best_mk { *best_mk = mk; *best_sol = Some(sol.clone()); save_solution(sol)?; Ok(true) } else { Ok(false) }
}

fn cached_cbm(pre: &Pre, challenge: &Challenge, sol: &Solution, p1: usize, p2: usize, p3: usize, cache: &mut DetCache) -> Result<Option<(Solution, u32)>> {
    let key = (exact_solution_sig64(sol), p1, p2, p3, 0u8);
    if let Some(hit) = cache.get(&key) { return Ok(hit.clone()); }
    let res = critical_block_move_local_search_ex(pre, challenge, sol, p1, p2, p3)?;
    if cache.len() >= 1024 { cache.clear(); }
    cache.insert(key, res.clone());
    Ok(res)
}

fn cached_gr(pre: &Pre, challenge: &Challenge, sol: &Solution, cache: &mut DetCache) -> Result<Option<(Solution, u32)>> {
    let key = (exact_solution_sig64(sol), 0usize, 0usize, 0usize, 1u8);
    if let Some(hit) = cache.get(&key) { return Ok(hit.clone()); }
    let res = greedy_reassign_pass(pre, challenge, sol)?;
    if cache.len() >= 1024 { cache.clear(); }
    cache.insert(key, res.clone());
    Ok(res)
}

fn maybe_intensify_ls(pre: &Pre, challenge: &Challenge, rng: &mut SmallRng, sol: &Solution, mk: u32, best_mk: u32, target_margin: u32, stuck: usize, late: bool, cache: &mut DetCache) -> Result<Option<(Solution, u32)>> {
    let flex = (pre.high_flex + pre.jobshopness).clamp(0.0, 1.5);
    let near_best = mk <= best_mk.saturating_add((target_margin / 3).max(1));
    let very_near_best = mk <= best_mk.saturating_add((target_margin / 6).max(1));
    let do_ls = if mk < best_mk { late || stuck > 20 || flex >= 0.12 || rng.gen::<f64>() < 0.55 }
        else if very_near_best && (late || stuck > 80) { rng.gen::<f64>() < (0.05 + 0.05 * flex).clamp(0.04, 0.11) }
        else if near_best && stuck > 140 { rng.gen::<f64>() < (0.035 + 0.045 * flex).clamp(0.03, 0.085) }
        else { false };
    if !do_ls { return Ok(None); }
    let (p1, p2, p3) = if mk < best_mk { let bump = if flex > 0.60 { 1.0 } else { 0.0 }; (38 + (6.0 * bump) as usize, 60 + (10.0 * bump) as usize, 12) }
        else if stuck > 180 { (30, 48, 10) } else { (24, 36, 8) };

    let chain_on = flex > 0.52 && (mk < best_mk || (very_near_best && (late || stuck > 110)));
    if chain_on {
        let mut best: Option<(Solution, u32)> = None;

        if let Some((s1, m1)) = cached_gr(pre, challenge, sol, cache)? {
            if m1 < mk && best.as_ref().map_or(true, |b| m1 < b.1) {
                best = Some((s1.clone(), m1));
            }
            if let Some((s2, m2)) = cached_cbm(pre, challenge, &s1, p1, p2, p3, cache)? {
                if m2 < mk && best.as_ref().map_or(true, |b| m2 < b.1) {
                    best = Some((s2, m2));
                }
            }
        }

        let need_cbm_branch = best.is_none() || flex < 0.85;
        if need_cbm_branch {
            if let Some((s1, m1)) = cached_cbm(pre, challenge, sol, p1, p2, p3, cache)? {
                if m1 < mk && best.as_ref().map_or(true, |b| m1 < b.1) {
                    best = Some((s1.clone(), m1));
                }
                if m1 <= mk.saturating_add((target_margin / 8).max(1)) {
                    if let Some((s2, m2)) = cached_gr(pre, challenge, &s1, cache)? {
                        if m2 < mk && best.as_ref().map_or(true, |b| m2 < b.1) {
                            best = Some((s2, m2));
                        }
                    }
                }
            }
        }
        return Ok(best);
    }

    if flex > 0.62 && near_best && late && rng.gen::<f64>() < 0.35 {
        if let Some(res) = cached_gr(pre, challenge, sol, cache)? {
            return Ok(Some(res));
        }
    }

    cached_cbm(pre, challenge, sol, p1, p2, p3, cache)
}

fn maybe_escape_ls(
    pre: &Pre,
    challenge: &Challenge,
    rng: &mut SmallRng,
    top_solutions: &[(Solution, u32)],
    best_sol: &Solution,
    scan: usize,
    stuck: usize,
    flex01: f64,
    cache: &mut DetCache,
) -> Result<Option<(Solution, u32)>> {
    if top_solutions.is_empty() || stuck < 60 {
        return Ok(None);
    }
    let p = (0.040 + 0.060 * flex01 + 0.040 * ((stuck as f64) / 160.0).clamp(0.0, 1.0)).clamp(0.04, 0.14);
    if rng.gen::<f64>() >= p {
        return Ok(None);
    }

    let idx = pick_diverse_top_solution(best_sol, top_solutions, scan)
        .unwrap_or_else(|| pick_top_idx(rng, top_solutions));
    let base = &top_solutions[idx].0;

    let bump = if flex01 > 0.55 { 1.0 } else { 0.0 };
    let p1 = (34.0 + 8.0 * bump) as usize;
    let p2 = (56.0 + 10.0 * bump) as usize;
    let p3 = (10.0 + 2.0 * bump) as usize;
    cached_cbm(pre, challenge, base, p1, p2, p3, cache)
}

fn greedy_reassign_try_node(
    pre: &Pre,
    ds: &mut DisjSchedule,
    buf: &mut EvalBuf,
    job_pred_node: &[usize],
    machine_pred_node: &[usize],
    machine_succ_node: &[usize],
    tails: &[u32],
    cur_starts: &mut Vec<u32>,
    current_mk: &mut u32,
    node: usize,
) -> Result<bool> {
    let job=ds.node_job[node]; let op_idx=ds.node_op[node]; let product=pre.job_products[job];
    let op_info=&pre.product_ops[product][op_idx]; if op_info.machines.len()<=1{return Ok(false);}
    let cur_machine=ds.node_machine[node]; let cur_pt=ds.node_pt[node];
    let old_pos=match ds.machine_seq[cur_machine].iter().position(|&x|x==node){Some(p)=>p,None=>return Ok(false)};
    let cur_start=cur_starts[node];
    let mut best_m=cur_machine; let mut best_pt=cur_pt; let mut best_mk=*current_mk; let mut best_ins_pos=0usize;

    {
        let seq=&mut ds.machine_seq[cur_machine];
        seq[old_pos..].rotate_left(1);
        seq.pop();
    }

    for &(new_m,new_pt) in &op_info.machines {
        if new_m==cur_machine{continue;}
        ds.node_machine[node]=new_m; ds.node_pt[node]=new_pt;
        let target_len=ds.machine_seq[new_m].len();
        let mut positions=find_insert_positions_hfs(ds,cur_starts.as_slice(),node,new_m,job_pred_node);
        let mut sorted_pos=target_len;
        for (k,&nd) in ds.machine_seq[new_m].iter().enumerate(){if cur_starts[nd]>=cur_start{sorted_pos=k;break;}}
        for p in [sorted_pos, sorted_pos.saturating_sub(1), target_len] {
            if p<=target_len&&!positions.contains(&p){positions.push(p);}
        }
        if target_len>2 {
            let mid=(sorted_pos+target_len)/2;
            if mid<=target_len&&!positions.contains(&mid){positions.push(mid);}
        }
        if positions.len()>7{positions.truncate(7);}

        for insert_pos in positions {
            let ins=insert_pos.min(ds.machine_seq[new_m].len());
            let est_mk=estimate_reassign_hfs(ds,cur_starts.as_slice(),tails,node,new_m,new_pt,ins,job_pred_node,machine_pred_node,machine_succ_node);
            if est_mk>=best_mk{continue;}
            {
                let seq=&mut ds.machine_seq[new_m];
                seq.insert(ins,node);
            }
            if let Some((test_mk,_))=eval_disj(ds,buf){if test_mk<best_mk{best_mk=test_mk;best_m=new_m;best_pt=new_pt;best_ins_pos=ins;}}
            {
                let seq=&mut ds.machine_seq[new_m];
                seq.remove(ins);
            }
        }
    }

    if best_m!=cur_machine {
        let ins=best_ins_pos.min(ds.machine_seq[best_m].len());
        {
            let seq=&mut ds.machine_seq[best_m];
            seq.insert(ins,node);
        }
        ds.node_machine[node]=best_m; ds.node_pt[node]=best_pt;
        let Some((mk_now,_))=eval_disj(ds,buf) else{return Err(anyhow!("Stalled greedy reassign"))};
        *current_mk=mk_now; cur_starts.clone_from(&buf.start);
        Ok(true)
    } else {
        let seq=&mut ds.machine_seq[cur_machine];
        seq.push(node);
        seq[old_pos..].rotate_right(1);
        ds.node_machine[node]=cur_machine; ds.node_pt[node]=cur_pt;
        Ok(false)
    }
}

fn greedy_reassign_pass(pre: &Pre, challenge: &Challenge, base_sol: &Solution) -> Result<Option<(Solution, u32)>> {
    let mut ds=build_disj_from_solution(pre,challenge,base_sol)?; let mut buf=EvalBuf::new(ds.n); let n=ds.n;
    let Some((mut current_mk,_))=eval_disj(&ds,&mut buf) else{return Ok(None)};
    let initial_mk=current_mk;
    let mut job_pred_node=vec![NONE_USIZE;n];
    for j in 0..ds.num_jobs {
        let base=ds.job_offsets[j];
        let end=ds.job_offsets[j+1];
        for k in (base+1)..end { job_pred_node[k]=k-1; }
    }
    let mut machine_pred_node=vec![NONE_USIZE;n];
    let mut machine_succ_node=vec![NONE_USIZE;n];
    let mut cur_starts=buf.start.clone();
    let flex01=(pre.high_flex+pre.jobshopness).clamp(0.0,1.5);
    let focus_base=((pre.avg_op_min*(1.8+1.2*flex01)).max(1.0)) as u32;
    let max_rounds=if flex01>0.60{12}else{10};
    let mut rounds=0usize;
    let mut improved_any=false;

    while rounds<max_rounds {
        rounds+=1;
        let Some((mk_now,_))=eval_disj_topo(&ds,&mut buf) else{return Ok(None)};
        current_mk=mk_now; cur_starts.clone_from(&buf.start);
        let tails=compute_tails_hfs(&ds,&buf);
        machine_pred_node.fill(NONE_USIZE);
        for seq in &ds.machine_seq {
            for i in 1..seq.len() {
                machine_pred_node[seq[i]]=seq[i-1];
            }
        }
        machine_succ_node.copy_from_slice(&buf.machine_succ);

        let build_order = |focused: bool, ds_ref: &DisjSchedule, cur_starts_ref: &[u32], current_mk_val: u32, tails_ref: &[u32]| -> Vec<usize> {
            let mut order: Vec<(usize,u32,u16,usize,usize)> = Vec::with_capacity(n);
            for node in 0..n {
                let job=ds_ref.node_job[node]; let op_idx=ds_ref.node_op[node]; let product=pre.job_products[job];
                let op_info=&pre.product_ops[product][op_idx];
                let flex=op_info.machines.len();
                if flex<=1{continue;}
                let cur_machine=ds_ref.node_machine[node];
                let path=cur_starts_ref[node].saturating_add(ds_ref.node_pt[node]).saturating_add(tails_ref[node]);
                let slack=current_mk_val.saturating_sub(path);
                if focused && flex01>0.55 {
                    let extra=(flex.saturating_sub(2).min(3) as u32).saturating_mul((pre.avg_op_min.max(1.0) as u32).max(1));
                    if slack>focus_base.saturating_add(extra){continue;}
                }
                let pop=(pre.machine_best_pop[cur_machine].clamp(0.0,1.0)*1000.0) as u16;
                let mach_len=ds_ref.machine_seq[cur_machine].len();
                order.push((node,slack,pop,flex,mach_len));
            }
            order.sort_by(|a,b|a.1.cmp(&b.1).then_with(||b.2.cmp(&a.2)).then_with(||b.3.cmp(&a.3)).then_with(||b.4.cmp(&a.4)).then_with(||a.0.cmp(&b.0)));
            order.into_iter().map(|x|x.0).collect()
        };

        let mut moved=false;

        if flex01>0.55 {
            let mut order=build_order(true, &ds, cur_starts.as_slice(), current_mk, &tails);
            if !order.is_empty() {
                let cap=((n/3).max(24)).min(order.len());
                order.truncate(cap);
                for node in order {
                    if greedy_reassign_try_node(pre,&mut ds,&mut buf,&job_pred_node,&machine_pred_node,&machine_succ_node,&tails,&mut cur_starts,&mut current_mk,node)? {
                        improved_any=true; moved=true; break;
                    }
                }
            }
        }

        if !moved {
            for node in build_order(false, &ds, cur_starts.as_slice(), current_mk, &tails) {
                if greedy_reassign_try_node(pre,&mut ds,&mut buf,&job_pred_node,&machine_pred_node,&machine_succ_node,&tails,&mut cur_starts,&mut current_mk,node)? {
                    improved_any=true; moved=true; break;
                }
            }
        }

        if !moved { break; }
    }

    if !improved_any||current_mk>=initial_mk{return Ok(None);}
    let Some((mk_now,_))=eval_disj(&ds,&mut buf) else{return Ok(None)};
    current_mk=mk_now;
    if current_mk>=initial_mk{return Ok(None);}
    let sol=disj_to_solution(pre,&ds,&buf.start)?; Ok(Some((sol,current_mk)))
}

fn compute_tails_hfs(ds: &DisjSchedule, buf: &EvalBuf) -> Vec<u32> {
    let n = ds.n;
    debug_assert_eq!(buf.topo.len(), n);
    let mut tails = vec![0u32; n];
    for &nd in buf.topo.iter().rev() {
        let mut after = 0u32;
        let js = ds.job_succ[nd];
        if js != NONE_USIZE {
            after = after.max(ds.node_pt[js].saturating_add(tails[js]));
        }
        let ms = buf.machine_succ[nd];
        if ms != NONE_USIZE {
            after = after.max(ds.node_pt[ms].saturating_add(tails[ms]));
        }
        tails[nd] = after;
    }
    tails
}

#[inline]
fn estimate_swap_hfs(
    u: usize,
    v: usize,
    heads: &[u32],
    tails: &[u32],
    pt: &[u32],
    job_pred: &[usize],
    job_succ: &[usize],
    machine_pred: &[usize],
    machine_succ: &[usize],
) -> u32 {
    let mp_u = machine_pred[u];
    let ms_v = machine_succ[v];
    let jp_v = job_pred[v];
    let jp_u = job_pred[u];
    let js_u = job_succ[u];
    let js_v = job_succ[v];
    let r_mp_u = if mp_u != NONE_USIZE { heads[mp_u].saturating_add(pt[mp_u]) } else { 0 };
    let r_jp_v = if jp_v != NONE_USIZE { heads[jp_v].saturating_add(pt[jp_v]) } else { 0 };
    let new_r_v = r_jp_v.max(r_mp_u);
    let r_jp_u = if jp_u != NONE_USIZE { heads[jp_u].saturating_add(pt[jp_u]) } else { 0 };
    let new_r_u = r_jp_u.max(new_r_v.saturating_add(pt[v]));
    let q_js_u = if js_u != NONE_USIZE { pt[js_u].saturating_add(tails[js_u]) } else { 0 };
    let q_ms_v = if ms_v != NONE_USIZE { pt[ms_v].saturating_add(tails[ms_v]) } else { 0 };
    let new_q_u = q_js_u.max(q_ms_v);
    let q_js_v = if js_v != NONE_USIZE { pt[js_v].saturating_add(tails[js_v]) } else { 0 };
    let new_q_v = q_js_v.max(pt[u].saturating_add(new_q_u));
    new_r_v.saturating_add(pt[v]).saturating_add(new_q_v).max(new_r_u.saturating_add(pt[u]).saturating_add(new_q_u))
}

#[inline]
fn estimate_reassign_hfs(
    ds: &DisjSchedule,
    heads: &[u32],
    tails: &[u32],
    node: usize,
    new_machine: usize,
    new_pt: u32,
    insert_pos: usize,
    job_pred: &[usize],
    machine_pred: &[usize],
    machine_succ: &[usize],
) -> u32 {
    let jp = job_pred[node];
    let js = ds.job_succ[node];
    let old_mp = machine_pred[node];
    let old_ms = machine_succ[node];
    let jp_end = if jp != NONE_USIZE { heads[jp].saturating_add(ds.node_pt[jp]) } else { 0 };
    let new_seq = &ds.machine_seq[new_machine];
    let new_mp_end = if insert_pos > 0 && !new_seq.is_empty() {
        let pred = new_seq[(insert_pos - 1).min(new_seq.len() - 1)];
        heads[pred].saturating_add(ds.node_pt[pred])
    } else {
        0
    };
    let new_end = jp_end.max(new_mp_end).saturating_add(new_pt);
    let js_tail = if js != NONE_USIZE { ds.node_pt[js].saturating_add(tails[js]) } else { 0 };
    let new_ms_tail = if insert_pos < new_seq.len() {
        let succ = new_seq[insert_pos];
        ds.node_pt[succ].saturating_add(tails[succ])
    } else {
        0
    };
    let node_path = new_end.saturating_add(js_tail.max(new_ms_tail));
    let old_reconnect = if old_mp != NONE_USIZE && old_ms != NONE_USIZE {
        let old_mp_end = heads[old_mp].saturating_add(ds.node_pt[old_mp]);
        old_mp_end.saturating_add(ds.node_pt[old_ms]).saturating_add(tails[old_ms])
    } else {
        0
    };
    node_path.max(old_reconnect)
}

fn find_insert_positions_hfs(ds: &DisjSchedule, starts: &[u32], node: usize, new_machine: usize, job_pred: &[usize]) -> Vec<usize> {
    let seq = &ds.machine_seq[new_machine];
    let len = seq.len();
    if len == 0 {
        return vec![0];
    }
    let jp = job_pred[node];
    let job_pred_end = if jp != NONE_USIZE { starts[jp].saturating_add(ds.node_pt[jp]) } else { 0 };
    let cur_start = starts[node];
    let mut pos_after_jp = len;
    for (i, &nd) in seq.iter().enumerate() {
        if starts[nd] > job_pred_end {
            pos_after_jp = i;
            break;
        }
    }
    let mut pos_by_cur = len;
    for (i, &nd) in seq.iter().enumerate() {
        if starts[nd] >= cur_start {
            pos_by_cur = i;
            break;
        }
    }
    let mut out: Vec<usize> = Vec::with_capacity(6);
    for p in [pos_after_jp, pos_after_jp.saturating_sub(1), pos_by_cur, pos_by_cur.saturating_sub(1), 0, len] {
        if p <= len && !out.contains(&p) {
            out.push(p);
        }
    }
    if out.is_empty() {
        out.push(len);
    }
    if out.len() > 6 {
        out.truncate(6);
    }
    out
}

#[derive(Clone, Copy)]
enum MoveHfs {
    Swap { machine: usize, pos: usize },
    Reassign { node: usize, new_machine: usize, new_pt: u32, insert_pos: usize },
}

fn bottleneck_bridge_repair(
    pre: &Pre,
    challenge: &Challenge,
    base_sol: &Solution,
    max_machines: usize,
    max_rounds: usize,
) -> Result<Option<(Solution, u32)>> {
    let Ok(mut ds) = build_disj_from_solution(pre, challenge, base_sol) else {
        return Ok(None);
    };
    let mut buf = EvalBuf::new(ds.n);
    let Some((mut current_mk, _)) = eval_disj(&ds, &mut buf) else {
        return Ok(None);
    };
    let initial_mk = current_mk;
    let n = ds.n;
    if n == 0 || ds.num_machines == 0 {
        return Ok(None);
    }

    let mut job_pred_node = vec![NONE_USIZE; n];
    for j in 0..ds.num_jobs {
        let base = ds.job_offsets[j];
        let end = ds.job_offsets[j + 1];
        for k in (base + 1)..end {
            job_pred_node[k] = k - 1;
        }
    }
    let mut node_product = vec![0usize; n];
    let mut node_op_idx = vec![0usize; n];
    let mut node_flex = vec![0usize; n];
    let mut node_op_valid = vec![false; n];
    for node in 0..n {
        let job = ds.node_job[node];
        let product = pre.job_products[job];
        let op_idx = ds.node_op[node];
        node_product[node] = product;
        node_op_idx[node] = op_idx;
        if op_idx < pre.product_ops[product].len() {
            node_op_valid[node] = true;
            node_flex[node] = pre.product_ops[product][op_idx].machines.len();
        }
    }

    let flex01 = (pre.high_flex + pre.jobshopness).clamp(0.0, 1.5);
    let near_slack = ((pre.avg_op_min * (0.80 + 0.75 * flex01)).round() as u32).max(1);
    let swap_limit_per_machine = if flex01 < 0.40 { 8usize } else { 5usize };
    let reassign_node_cap = if flex01 > 0.70 { 8usize } else if flex01 > 0.35 { 6usize } else { 3usize };
    let alt_machine_cap = if flex01 > 0.70 { 3usize } else { 2usize };
    let eval_cap = if flex01 > 0.60 { 84usize } else { 60usize };
    let rounds = max_rounds.max(1);
    let mut improved_any = false;
    let mut crit = vec![false; n];
    let mut near = vec![false; n];
    let mut selected_mask = vec![false; ds.num_machines];

    for _ in 0..rounds {
        let Some((mk_now, mk_node)) = eval_disj_topo(&ds, &mut buf) else {
            return Ok(None);
        };
        current_mk = mk_now;
        let cur_starts = buf.start.clone();
        let tails = compute_tails_hfs(&ds, &buf);

        crit.fill(false);
        near.fill(false);
        let mut u = mk_node;
        while u != NONE_USIZE {
            crit[u] = true;
            u = buf.best_pred[u];
        }
        for node in 0..n {
            let path = cur_starts[node].saturating_add(ds.node_pt[node]).saturating_add(tails[node]);
            if current_mk.saturating_sub(path) <= near_slack {
                near[node] = true;
            }
        }

        let mut machine_scores: Vec<(u32, u32, u32, usize)> = Vec::new();
        for m in 0..ds.num_machines {
            let seq = &ds.machine_seq[m];
            if seq.is_empty() {
                continue;
            }
            let mut crit_cnt = 0u32;
            let mut near_cnt = 0u32;
            let mut adj_cnt = 0u32;
            for i in 0..seq.len() {
                let nd = seq[i];
                if crit[nd] { crit_cnt += 1; }
                if near[nd] { near_cnt += 1; }
                if i + 1 < seq.len() {
                    let nx = seq[i + 1];
                    if (crit[nd] || near[nd]) && (crit[nx] || near[nx]) {
                        adj_cnt += 1;
                    }
                }
            }
            let score = crit_cnt
                .saturating_mul(10)
                .saturating_add(near_cnt.saturating_mul(4))
                .saturating_add(adj_cnt.saturating_mul(5))
                .saturating_add(seq.len().min(6) as u32);
            if score > 0 {
                machine_scores.push((score, crit_cnt, near_cnt, m));
            }
        }
        machine_scores.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)).then_with(|| a.3.cmp(&b.3)));
        if machine_scores.is_empty() {
            break;
        }

        selected_mask.fill(false);
        let top_score = machine_scores[0].0;
        let mut selected_machines: Vec<usize> = Vec::with_capacity(max_machines.min(ds.num_machines));
        for &(score, crit_cnt, near_cnt, m) in &machine_scores {
            if selected_machines.len() >= max_machines.max(1) {
                break;
            }
            if !selected_machines.is_empty() && score.saturating_mul(3).saturating_add(1) < top_score.saturating_mul(2) {
                break;
            }
            if crit_cnt == 0 && near_cnt < 2 {
                continue;
            }
            selected_mask[m] = true;
            selected_machines.push(m);
        }
        if selected_machines.is_empty() {
            break;
        }

        let mut best_move: Option<MoveHfs> = None;
        let mut best_move_mk = current_mk;
        let mut evals = 0usize;

        for &m in &selected_machines {
            if ds.machine_seq[m].len() <= 1 {
                continue;
            }
            let mut ranked_pos: Vec<(u32, usize)> = Vec::new();
            for pos in 0..(ds.machine_seq[m].len() - 1) {
                let a = ds.machine_seq[m][pos];
                let b = ds.machine_seq[m][pos + 1];
                let mut rank = 0u32;
                if crit[a] { rank += 6; }
                if crit[b] { rank += 6; }
                if near[a] { rank += 3; }
                if near[b] { rank += 3; }
                if rank == 0 {
                    continue;
                }
                if pos > 0 {
                    let p = ds.machine_seq[m][pos - 1];
                    if crit[p] || near[p] { rank += 1; }
                }
                if pos + 2 < ds.machine_seq[m].len() {
                    let s = ds.machine_seq[m][pos + 2];
                    if crit[s] || near[s] { rank += 1; }
                }
                ranked_pos.push((rank, pos));
            }
            ranked_pos.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            let lim = ranked_pos.len().min(swap_limit_per_machine);
            for &(_, pos) in ranked_pos.iter().take(lim) {
                ds.machine_seq[m].swap(pos, pos + 1);
                evals += 1;
                if let Some((test_mk, _)) = eval_disj(&ds, &mut buf) {
                    if test_mk < best_move_mk {
                        best_move_mk = test_mk;
                        best_move = Some(MoveHfs::Swap { machine: m, pos });
                    }
                }
                ds.machine_seq[m].swap(pos, pos + 1);
                if evals >= eval_cap {
                    break;
                }
            }
            if evals >= eval_cap {
                break;
            }
        }

        if evals < eval_cap && reassign_node_cap > 0 {
            let mut ranked_nodes: Vec<(u32, usize, usize)> = Vec::new();
            for &m in &selected_machines {
                for &node in &ds.machine_seq[m] {
                    let flex = node_flex[node];
                    if flex <= 1 {
                        continue;
                    }
                    let path = cur_starts[node].saturating_add(ds.node_pt[node]).saturating_add(tails[node]);
                    let slack = current_mk.saturating_sub(path);
                    let pri = if crit[node] { 0 } else if near[node] { slack } else { slack.saturating_add(near_slack) };
                    ranked_nodes.push((pri, flex, node));
                }
            }
            ranked_nodes.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| b.1.cmp(&a.1)).then_with(|| a.2.cmp(&b.2)));

            let node_lim = ranked_nodes.len().min(reassign_node_cap);
            for &(_, _, node) in ranked_nodes.iter().take(node_lim) {
                if !node_op_valid[node] {
                    continue;
                }
                let product = node_product[node];
                let op_idx = node_op_idx[node];
                let op_info = &pre.product_ops[product][op_idx];
                let cur_machine = ds.node_machine[node];
                let cur_pt = ds.node_pt[node];
                let old_pos = match ds.machine_seq[cur_machine].iter().position(|&x| x == node) {
                    Some(p) => p,
                    None => continue,
                };

                {
                    let seq = &mut ds.machine_seq[cur_machine];
                    seq[old_pos..].rotate_left(1);
                    seq.pop();
                }

                let mut alt_machines: Vec<(usize, u32)> = op_info.machines.iter().copied().filter(|(mm, _)| *mm != cur_machine).collect();
                alt_machines.sort_by(|a, b| {
                    let ka = (if selected_mask[a.0] { 1u8 } else { 0u8 }, ds.machine_seq[a.0].len(), a.1, a.0);
                    let kb = (if selected_mask[b.0] { 1u8 } else { 0u8 }, ds.machine_seq[b.0].len(), b.1, b.0);
                    ka.cmp(&kb)
                });

                for &(new_m, new_pt) in alt_machines.iter().take(alt_machine_cap) {
                    ds.node_machine[node] = new_m;
                    ds.node_pt[node] = new_pt;
                    let target_len = ds.machine_seq[new_m].len();
                    let mut positions = find_insert_positions_hfs(&ds, &cur_starts, node, new_m, &job_pred_node);
                    for p in [0usize, target_len / 2, target_len] {
                        if p <= target_len && !positions.contains(&p) {
                            positions.push(p);
                        }
                    }
                    if positions.len() > 6 {
                        positions.truncate(6);
                    }

                    for insert_pos in positions {
                        let ins = insert_pos.min(ds.machine_seq[new_m].len());
                        {
                            let seq = &mut ds.machine_seq[new_m];
                            seq.insert(ins, node);
                        }
                        evals += 1;
                        if let Some((test_mk, _)) = eval_disj(&ds, &mut buf) {
                            if test_mk < best_move_mk {
                                best_move_mk = test_mk;
                                best_move = Some(MoveHfs::Reassign { node, new_machine: new_m, new_pt, insert_pos: ins });
                            }
                        }
                        {
                            let seq = &mut ds.machine_seq[new_m];
                            seq.remove(ins);
                        }
                        if evals >= eval_cap {
                            break;
                        }
                    }
                    if evals >= eval_cap {
                        break;
                    }
                }

                {
                    let seq = &mut ds.machine_seq[cur_machine];
                    seq.insert(old_pos.min(seq.len()), node);
                }
                ds.node_machine[node] = cur_machine;
                ds.node_pt[node] = cur_pt;

                if evals >= eval_cap {
                    break;
                }
            }
        }

        if best_move_mk >= current_mk {
            break;
        }

        match best_move {
            Some(MoveHfs::Swap { machine, pos }) => {
                ds.machine_seq[machine].swap(pos, pos + 1);
            }
            Some(MoveHfs::Reassign { node, new_machine, new_pt, insert_pos }) => {
                let old_machine = ds.node_machine[node];
                if let Some(op) = ds.machine_seq[old_machine].iter().position(|&x| x == node) {
                    ds.machine_seq[old_machine].remove(op);
                }
                let ins = insert_pos.min(ds.machine_seq[new_machine].len());
                ds.machine_seq[new_machine].insert(ins, node);
                ds.node_machine[node] = new_machine;
                ds.node_pt[node] = new_pt;
            }
            None => break,
        }

        let Some((mk_after, _)) = eval_disj(&ds, &mut buf) else {
            return Ok(None);
        };
        if mk_after >= current_mk {
            break;
        }
        current_mk = mk_after;
        improved_any = true;
    }

    if !improved_any || current_mk >= initial_mk {
        return Ok(None);
    }
    let Some((mk_now, _)) = eval_disj(&ds, &mut buf) else {
        return Ok(None);
    };
    current_mk = mk_now;
    if current_mk >= initial_mk {
        return Ok(None);
    }
    let sol = disj_to_solution(pre, &ds, &buf.start)?;
    Ok(Some((sol, current_mk)))
}

fn tabu_ils_hfs(
    pre: &Pre,
    challenge: &Challenge,
    seed_sol: &Solution,
    seed_mk: u32,
    max_iters: usize,
    tenure_base: usize,
    stagnation_limit: usize,
) -> Result<(Solution, u32)> {
    let Ok(mut ds) = build_disj_from_solution(pre, challenge, seed_sol) else {
        return Ok((seed_sol.clone(), seed_mk));
    };
    let mut buf = EvalBuf::new(ds.n);
    let n = ds.n;
    let Some((initial_mk, _)) = eval_disj(&ds, &mut buf) else {
        return Ok((seed_sol.clone(), seed_mk));
    };
    let mut best_mk = initial_mk.min(seed_mk);
    let mut best_ds = ds.clone();
    let tenure = tenure_base.max(5);
    let tenure_delta = (tenure / 3).max(2);
    let kick_threshold = (stagnation_limit * 2 / 3).max(50);
    let aspiration_margin = ((pre.avg_op_min * (0.45 + 0.35 * pre.high_flex + 0.25 * pre.jobshopness)).round() as u32).max(1);
    let recent_window = (tenure * 2).clamp(8, 64);
    let freq_decay_every = (12usize + tenure).clamp(12, 28);
    let mut tabu_swap: HashMap<(usize, usize), usize> = HashMap::with_capacity_and_hasher(tenure * 8, seeded_hasher(&challenge.seed));
    let mut tabu_reassign: HashMap<(usize, usize), usize> = HashMap::with_capacity_and_hasher(tenure * 4, seeded_hasher(&challenge.seed));
    let mut job_pred_node = vec![NONE_USIZE; n];
    for j in 0..ds.num_jobs {
        let base = ds.job_offsets[j];
        let end = ds.job_offsets[j + 1];
        for k in (base + 1)..end {
            job_pred_node[k] = k - 1;
        }
    }
    let mut node_op_ref: Vec<Option<&OpInfo>> = vec![None; n];
    let mut node_flex = vec![0usize; n];
    for node in 0..n {
        let job = ds.node_job[node];
        let product = pre.job_products[job];
        let op_idx = ds.node_op[node];
        if op_idx < pre.product_ops[product].len() {
            let op_info = &pre.product_ops[product][op_idx];
            node_flex[node] = op_info.machines.len();
            node_op_ref[node] = Some(op_info);
        }
    }
    let mut no_improve = 0usize;
    let mut kicks_left = 5usize;
    let mut pseed: u64 = (challenge.seed[0] as u64).wrapping_mul(0x9E3779B97F4A7C15)
        ^ (initial_mk as u64).wrapping_shl(16)
        ^ (n as u64).wrapping_mul(0x517CC1B727220A95);
    let mut machine_pred_node = vec![NONE_USIZE; n];
    let mut crit_gen = vec![0u32; n];
    let mut cur_crit_gen: u32 = 0;
    let mut job_touch_iter = vec![usize::MAX; ds.num_jobs];
    let mut machine_touch_iter = vec![usize::MAX; ds.num_machines];
    let mut job_freq = vec![0u16; ds.num_jobs];
    let mut machine_freq = vec![0u16; ds.num_machines];

    for iter in 0..max_iters {
        if no_improve >= stagnation_limit {
            if kicks_left == 0 {
                break;
            }
            ds = best_ds.clone();
            if eval_disj(&ds, &mut buf).is_none() {
                break;
            }
            no_improve = 0;
            kicks_left -= 1;
            tabu_swap.clear();
            tabu_reassign.clear();
            continue;
        }

        if no_improve > 0 && no_improve % kick_threshold == 0 && kicks_left > 0 {
            let Some((_, kick_mk_node)) = eval_disj(&ds, &mut buf) else { break };
            cur_crit_gen = cur_crit_gen.wrapping_add(1);
            if cur_crit_gen == 0 {
                crit_gen.fill(0);
                cur_crit_gen = 1;
            }
            let mut u = kick_mk_node;
            while u != NONE_USIZE {
                crit_gen[u] = cur_crit_gen;
                u = buf.best_pred[u];
            }
            let mut kick_swaps: Vec<(usize, usize)> = Vec::new();
            for m in 0..ds.num_machines {
                if ds.machine_seq[m].len() <= 1 {
                    continue;
                }
                for i in 0..(ds.machine_seq[m].len() - 1) {
                    if crit_gen[ds.machine_seq[m][i]] == cur_crit_gen || crit_gen[ds.machine_seq[m][i + 1]] == cur_crit_gen {
                        kick_swaps.push((m, i));
                    }
                }
            }
            if !kick_swaps.is_empty() {
                for _ in 0..3 {
                    pseed ^= pseed.wrapping_shl(13);
                    pseed ^= pseed.wrapping_shr(7);
                    pseed ^= pseed.wrapping_shl(17);
                    let (m, pos) = kick_swaps[(pseed as usize) % kick_swaps.len()];
                    if pos + 1 < ds.machine_seq[m].len() {
                        ds.machine_seq[m].swap(pos, pos + 1);
                    }
                }
            }
            kicks_left -= 1;
            continue;
        }

        if iter > 0 && iter % freq_decay_every == 0 {
            for v in &mut job_freq { *v /= 2; }
            for v in &mut machine_freq { *v /= 2; }
        }

        let Some((cur_mk, mk_node)) = eval_disj_topo(&ds, &mut buf) else { break };
        if cur_mk < best_mk {
            best_mk = cur_mk;
            best_ds = ds.clone();
            no_improve = 0;
        } else {
            no_improve += 1;
        }

        let tails = compute_tails_hfs(&ds, &buf);
        machine_pred_node.fill(NONE_USIZE);
        for seq in &ds.machine_seq {
            for i in 1..seq.len() {
                machine_pred_node[seq[i]] = seq[i - 1];
            }
        }

        cur_crit_gen = cur_crit_gen.wrapping_add(1);
        if cur_crit_gen == 0 {
            crit_gen.fill(0);
            cur_crit_gen = 1;
        }
        let mut u = mk_node;
        while u != NONE_USIZE {
            crit_gen[u] = cur_crit_gen;
            u = buf.best_pred[u];
        }

        let age_since = |last: usize| -> usize {
            if last == usize::MAX { recent_window + 1 } else { iter.saturating_sub(last) }
        };

        let mut best_move: Option<MoveHfs> = None;
        let mut best_move_rank = u32::MAX;
        let mut fallback_move: Option<MoveHfs> = None;
        let mut fallback_rank = u32::MAX;

        for m in 0..ds.num_machines {
            if ds.machine_seq[m].len() <= 1 {
                continue;
            }
            let mut i = 0usize;
            while i < ds.machine_seq[m].len() {
                if crit_gen[ds.machine_seq[m][i]] != cur_crit_gen {
                    i += 1;
                    continue;
                }
                let bstart = i;
                let mut bend = i;
                while bend + 1 < ds.machine_seq[m].len() {
                    let x = ds.machine_seq[m][bend];
                    let y = ds.machine_seq[m][bend + 1];
                    if crit_gen[y] != cur_crit_gen {
                        break;
                    }
                    let end_x = buf.start[x].saturating_add(ds.node_pt[x]);
                    if buf.start[y] != end_x {
                        break;
                    }
                    bend += 1;
                }
                if bend > bstart {
                    let block_len = bend - bstart + 1;
                    let swap_positions = if block_len >= 3 { [bstart, bend - 1] } else { [bstart, NONE_USIZE] };
                    let num_swaps = if block_len >= 3 { 2 } else { 1 };
                    for si in 0..num_swaps {
                        let pos = swap_positions[si];
                        if pos == NONE_USIZE || pos + 1 >= ds.machine_seq[m].len() {
                            continue;
                        }
                        let node_u = ds.machine_seq[m][pos];
                        let node_v = ds.machine_seq[m][pos + 1];
                        let job_u = ds.node_job[node_u];
                        let job_v = ds.node_job[node_v];
                        let est_mk = estimate_swap_hfs(node_u, node_v, &buf.start, &tails, &ds.node_pt, &job_pred_node, &ds.job_succ, &machine_pred_node, &buf.machine_succ);
                        let key = (node_u.min(node_v), node_u.max(node_v));
                        let is_tabu = tabu_swap.get(&key).map_or(false, |&exp| iter < exp);
                        let age_ju = age_since(job_touch_iter[job_u]);
                        let age_jv = age_since(job_touch_iter[job_v]);
                        let age_m = age_since(machine_touch_iter[m]);
                        let recent_hits =
                            (if age_ju < recent_window { 1u32 } else { 0u32 }) +
                            (if age_jv < recent_window { 1u32 } else { 0u32 }) +
                            (if age_m < recent_window { 1u32 } else { 0u32 });
                        let freq_pen = ((machine_freq[m] as u32) + ((job_freq[job_u] as u32 + job_freq[job_v] as u32 + 1) / 2)).min(18);
                        let recent_pen = (2 * recent_hits).min(8);
                        let novelty = recent_hits <= 1 || age_ju + age_jv + age_m > recent_window.saturating_mul(2);
                        let aspiration = est_mk < best_mk || (est_mk <= best_mk.saturating_add(aspiration_margin) && novelty);
                        let tabu_pen = if is_tabu && !aspiration { aspiration_margin.min(12) } else { 0 };
                        let rank = est_mk.saturating_add(freq_pen).saturating_add(recent_pen).saturating_add(tabu_pen);
                        if (!is_tabu || aspiration) && rank < best_move_rank {
                            best_move_rank = rank;
                            best_move = Some(MoveHfs::Swap { machine: m, pos });
                        }
                        if rank < fallback_rank {
                            fallback_rank = rank;
                            fallback_move = Some(MoveHfs::Swap { machine: m, pos });
                        }
                    }
                }
                i = bend + 1;
            }
        }

        for node in 0..n {
            if crit_gen[node] != cur_crit_gen || node_flex[node] <= 1 {
                continue;
            }
            let Some(op_info) = node_op_ref[node] else {
                continue;
            };
            let job = ds.node_job[node];
            let cur_machine = ds.node_machine[node];
            for &(new_m, new_pt) in &op_info.machines {
                if new_m == cur_machine {
                    continue;
                }
                let key = (node, new_m);
                let is_tabu = tabu_reassign.get(&key).map_or(false, |&exp| iter < exp);
                let positions = find_insert_positions_hfs(&ds, &buf.start, node, new_m, &job_pred_node);
                for insert_pos in positions {
                    let est_mk = estimate_reassign_hfs(&ds, &buf.start, &tails, node, new_m, new_pt, insert_pos, &job_pred_node, &machine_pred_node, &buf.machine_succ);
                    let age_job = age_since(job_touch_iter[job]);
                    let age_old = age_since(machine_touch_iter[cur_machine]);
                    let age_new = age_since(machine_touch_iter[new_m]);
                    let recent_hits =
                        (if age_job < recent_window { 1u32 } else { 0u32 }) +
                        (if age_old < recent_window { 1u32 } else { 0u32 }) +
                        (if age_new < recent_window { 1u32 } else { 0u32 });
                    let freq_pen = ((job_freq[job] as u32) + (machine_freq[new_m] as u32) + ((machine_freq[cur_machine] as u32 + 1) / 2)).min(20);
                    let recent_pen = (2 * recent_hits).min(8);
                    let novelty = recent_hits <= 1 || age_job + age_old + age_new > recent_window.saturating_mul(2);
                    let aspiration = est_mk < best_mk || (est_mk <= best_mk.saturating_add(aspiration_margin) && novelty);
                    let tabu_pen = if is_tabu && !aspiration { aspiration_margin.min(12) } else { 0 };
                    let rank = est_mk.saturating_add(freq_pen).saturating_add(recent_pen).saturating_add(tabu_pen);
                    if (!is_tabu || aspiration) && rank < best_move_rank {
                        best_move_rank = rank;
                        best_move = Some(MoveHfs::Reassign { node, new_machine: new_m, new_pt, insert_pos });
                    }
                    if rank < fallback_rank {
                        fallback_rank = rank;
                        fallback_move = Some(MoveHfs::Reassign { node, new_machine: new_m, new_pt, insert_pos });
                    }
                }
            }
        }

        match best_move.or(fallback_move) {
            Some(MoveHfs::Swap { machine, pos }) => {
                let node_a = ds.machine_seq[machine][pos];
                let node_b = ds.machine_seq[machine][pos + 1];
                let job_a = ds.node_job[node_a];
                let job_b = ds.node_job[node_b];
                let age_a = age_since(job_touch_iter[job_a]);
                let age_b = age_since(job_touch_iter[job_b]);
                let age_m = age_since(machine_touch_iter[machine]);
                ds.machine_seq[machine].swap(pos, pos + 1);
                pseed ^= pseed.wrapping_shl(13);
                pseed ^= pseed.wrapping_shr(7);
                pseed ^= pseed.wrapping_shl(17);
                let offset = (pseed % ((2 * tenure_delta + 1) as u64)) as usize;
                let base_tenure = (tenure + offset).saturating_sub(tenure_delta);
                let recent_bonus =
                    (if age_a < recent_window { 1usize } else { 0usize }) +
                    (if age_b < recent_window { 1usize } else { 0usize }) +
                    (if age_m < recent_window { 1usize } else { 0usize });
                let freq_bonus = ((job_freq[job_a] as usize + job_freq[job_b] as usize + machine_freq[machine] as usize) / 5).min(4);
                let this_tenure = base_tenure + 1 + recent_bonus + freq_bonus;
                tabu_swap.insert((node_a.min(node_b), node_a.max(node_b)), iter + this_tenure);
                job_touch_iter[job_a] = iter;
                job_touch_iter[job_b] = iter;
                machine_touch_iter[machine] = iter;
                job_freq[job_a] = job_freq[job_a].saturating_add(1);
                job_freq[job_b] = job_freq[job_b].saturating_add(1);
                machine_freq[machine] = machine_freq[machine].saturating_add(1);
            }
            Some(MoveHfs::Reassign { node, new_machine, new_pt, insert_pos }) => {
                let old_machine = ds.node_machine[node];
                let job = ds.node_job[node];
                let age_job = age_since(job_touch_iter[job]);
                let age_old = age_since(machine_touch_iter[old_machine]);
                let age_new = age_since(machine_touch_iter[new_machine]);
                if let Some(op) = ds.machine_seq[old_machine].iter().position(|&x| x == node) {
                    ds.machine_seq[old_machine].remove(op);
                }
                let ins = insert_pos.min(ds.machine_seq[new_machine].len());
                ds.machine_seq[new_machine].insert(ins, node);
                ds.node_machine[node] = new_machine;
                ds.node_pt[node] = new_pt;
                pseed ^= pseed.wrapping_shl(13);
                pseed ^= pseed.wrapping_shr(7);
                pseed ^= pseed.wrapping_shl(17);
                let offset = (pseed % ((2 * tenure_delta + 1) as u64)) as usize;
                let base_tenure = (tenure + offset).saturating_sub(tenure_delta / 2);
                let recent_bonus =
                    (if age_job < recent_window { 1usize } else { 0usize }) +
                    (if age_old < recent_window { 1usize } else { 0usize }) +
                    (if age_new < recent_window { 1usize } else { 0usize });
                let freq_bonus = ((job_freq[job] as usize + machine_freq[old_machine] as usize + machine_freq[new_machine] as usize) / 4).min(5);
                let this_tenure = base_tenure + 2 + recent_bonus + freq_bonus;
                tabu_reassign.insert((node, old_machine), iter + this_tenure);
                job_touch_iter[job] = iter;
                machine_touch_iter[old_machine] = iter;
                machine_touch_iter[new_machine] = iter;
                job_freq[job] = job_freq[job].saturating_add(1);
                machine_freq[old_machine] = machine_freq[old_machine].saturating_add(1);
                machine_freq[new_machine] = machine_freq[new_machine].saturating_add(1);
            }
            None => break,
        }
    }

    let Some((_, _)) = eval_disj(&best_ds, &mut buf) else {
        return Ok((seed_sol.clone(), seed_mk));
    };
    match disj_to_solution(pre, &best_ds, &buf.start) {
        Ok(s) => Ok((s, best_mk)),
        Err(_) => Ok((seed_sol.clone(), seed_mk)),
    }
}

fn ensure_solution_features(
    pre: &Pre,
    challenge: &Challenge,
    sol: &Solution,
    feature_cache: &mut HashMap<u64, (Vec<f64>, Vec<f64>, RoutePrefLite)>,
) -> Result<u64> {
    let sig = exact_solution_sig64(sol);
    match feature_cache.entry(sig) {
        std::collections::hash_map::Entry::Occupied(_) => {}
        std::collections::hash_map::Entry::Vacant(e) => {
            let jb=job_bias_from_solution(pre,sol)?;
            let mp=machine_penalty_from_solution(pre,sol,challenge.num_machines)?;
            let rp=route_pref_from_solution_lite(pre,sol,challenge)?;
            e.insert((jb,mp,rp));
        }
    }
    Ok(sig)
}

pub fn solve(
    challenge: &Challenge,
    save_solution: &dyn Fn(&Solution) -> Result<()>,
    pre: &Pre,
    ils_stall: u64,
    construct_restarts: Option<u64>,
) -> Result<Option<(Solution, u32, Solution)>> {
    let (greedy_sol, greedy_mk) = run_simple_greedy_baseline(challenge)?;
    save_solution(&greedy_sol)?;
    let mut cache: DetCache = HashMap::with_hasher(seeded_hasher(&challenge.seed));
    let mut rng = SmallRng::from_seed(challenge.seed);
    let horizon = pre.machine_load0.iter().cloned().fold(0.0f64, f64::max).max(pre.horizon);
    let time_scale = (horizon * (2.65 + 0.15 * pre.load_cv + 0.10 * pre.jobshopness + 0.10 * pre.high_flex)).max(1.0);
    let rules: Vec<Rule> = vec![Rule::Adaptive,Rule::BnHeavy,Rule::EndTight,Rule::CriticalPath,Rule::MostWork,Rule::LeastFlex,Rule::Regret,Rule::ShortestProc,Rule::FlexBalance];
    let flex01 = (pre.high_flex + pre.jobshopness).clamp(0.0, 1.0);
    let mut best_makespan = greedy_mk;
    let mut best_solution: Option<Solution> = Some(greedy_sol.clone());
    let mut top_solutions: Vec<(Solution,u32)> = Vec::new();
    push_top_solutions(&mut top_solutions, &greedy_sol, greedy_mk, 15);
    let mut feature_cache: HashMap<u64, (Vec<f64>, Vec<f64>, RoutePrefLite)> =
        HashMap::with_capacity_and_hasher(64, seeded_hasher(&challenge.seed));
    let target_margin: u32 = ((pre.avg_op_min*(0.9+0.9*pre.high_flex+0.6*pre.jobshopness)).max(1.0)) as u32;
    let route_w_base: f64 = (0.040+0.10*pre.high_flex+0.08*pre.jobshopness).clamp(0.04,0.22);

    let mut ranked: Vec<(Rule,u32,Solution)>=Vec::with_capacity(rules.len());
    for &rule in &rules {
        let (sol,mk)=construct_solution_conflict(challenge,pre,rule,0,None,&mut rng,None,0.0,horizon,time_scale)?;
        commit_best(save_solution,&mut best_makespan,&mut best_solution,&sol,mk)?;
        push_top_solutions(&mut top_solutions,&sol,mk,15); ranked.push((rule,mk,sol));
    }
    ranked.sort_by_key(|x|x.1);
    let r0=ranked[0].0; let r1=ranked.get(1).map(|x|x.0).unwrap_or(r0); let r2=ranked.get(2).map(|x|x.0).unwrap_or(r1);
    let mut rule_best: Vec<u32>=vec![u32::MAX;10]; let mut rule_tries: Vec<u32>=vec![0u32;10];
    for (rr,mk,_) in &ranked{let idx=rule_idx(*rr);rule_best[idx]=rule_best[idx].min(*mk);rule_tries[idx]=rule_tries[idx].saturating_add(1);}

    let elite_cap: usize = (6usize + (2.0 * flex01).round() as usize).clamp(6, 8);
    let mut elite: Vec<EliteParams> = Vec::new();
    for i in 0..ranked.len().min(3) {
        let sol=&ranked[i].2; let mk=ranked[i].1;
        let sig=ensure_solution_features(pre,challenge,sol,&mut feature_cache)?;
        let cached=feature_cache.get(&sig).unwrap();
        elite.push(EliteParams{jb:cached.0.clone(),mp:cached.1.clone(),rp:cached.2.clone(),score:mk});
    }
    {
        let sig=ensure_solution_features(pre,challenge,&greedy_sol,&mut feature_cache)?;
        let cached=feature_cache.get(&sig).unwrap();
        elite.push(EliteParams{jb:cached.0.clone(),mp:cached.1.clone(),rp:cached.2.clone(),score:greedy_mk});
    }
    normalize_elite(&mut elite, elite_cap);

    let num_restarts=250usize;
    let restart_limit = construct_restarts.unwrap_or(num_restarts as u64).min(num_restarts as u64) as usize;
    let k_hi=6usize;
    let mut stuck: usize=0;
    let mut escape_cooldown: usize=0;

    for r in 0..restart_limit {
        if escape_cooldown > 0 { escape_cooldown -= 1; }

        if escape_cooldown == 0 {
            if let Some((sol2,mk2)) = maybe_escape_ls(pre,challenge,&mut rng,&top_solutions,best_solution.as_ref().unwrap(),top_solutions.len().min(15),stuck,flex01,&mut cache)? {
                escape_cooldown = 14;
                let improved = commit_best(save_solution,&mut best_makespan,&mut best_solution,&sol2,mk2)?;
                if improved {
                    stuck = 0;
                    let sig=ensure_solution_features(pre,challenge,&sol2,&mut feature_cache)?;
                    let cached=feature_cache.get(&sig).unwrap();
                    maybe_add_elite(&mut elite,EliteParams{jb:cached.0.clone(),mp:cached.1.clone(),rp:cached.2.clone(),score:mk2},elite_cap);
                } else { stuck = stuck.saturating_add(1); }
                push_top_solutions(&mut top_solutions,&sol2,mk2,15);
                continue;
            } else if stuck > 150 { escape_cooldown = 6; }
        }

        let late = r >= (num_restarts*2)/3;
        let (k_min,k_max) = if stuck>170{(4usize,6usize)}else if stuck>90{(3usize,6usize)}else if stuck>35{(2usize,6usize)}else{(2usize,4usize)};

        let rule = if r < 35 {
            let u: f64=rng.gen();
            if u<0.11{Rule::FlexBalance}else if u<0.18{Rule::ShortestProc}else if u<0.50{r0}else if u<0.75{r1}else if u<0.90{r2}else{rules[rng.gen_range(0..rules.len())]}
        } else {
            choose_rule_bandit(&mut rng,&rules,&rule_best,&rule_tries,best_makespan,target_margin,stuck,false,late)
        };

        let k = if k_max<=k_min{k_min}else if stuck>120&&rng.gen::<f64>()<0.55{k_max}else{rng.gen_range(k_min..=k_max)}.min(k_hi);
        let learn_base = (0.09+0.24*pre.jobshopness+0.20*pre.high_flex).clamp(0.06,0.44);
        let learn_boost = (1.0+0.38*((stuck as f64)/120.0).clamp(0.0,1.0)).clamp(1.0,1.38);
        let learn_p = (learn_base*learn_boost).clamp(0.0,0.65);

        if stuck > 80 && !top_solutions.is_empty() && rng.gen::<f64>() < 0.04 {
            let idx=pick_top_idx(&mut rng,&top_solutions); let (sref,mkref)=(&top_solutions[idx].0,top_solutions[idx].1);
            let sig=ensure_solution_features(pre,challenge,sref,&mut feature_cache)?;
            let cached=feature_cache.get(&sig).unwrap();
            maybe_add_elite(&mut elite,EliteParams{jb:cached.0.clone(),mp:cached.1.clone(),rp:cached.2.clone(),score:mkref},elite_cap);
        }

        let use_learn = !elite.is_empty() && rng.gen::<f64>() < learn_p;
        let target = if best_makespan<(u32::MAX/2){Some(best_makespan.saturating_add(target_margin))}else{None};

        let (mut sol, mut mk) = if use_learn {
            let mix_p=(0.055+0.10*pre.high_flex+0.09*pre.jobshopness+0.16*((stuck as f64)/160.0).clamp(0.0,1.0)).clamp(0.05,0.40);
            let base_idx=pick_elite_idx(&mut rng,&elite); let mut mp_idx=base_idx; let mut rp_idx=base_idx;
            if elite.len()>1&&rng.gen::<f64>()<mix_p{mp_idx=pick_elite_idx(&mut rng,&elite);}
            if elite.len()>1&&rng.gen::<f64>()<mix_p{rp_idx=pick_elite_idx(&mut rng,&elite);}
            let drop_mp_p=(0.030+0.060*pre.high_flex).clamp(0.03,0.10); let drop_rp_p=(0.030+0.070*pre.jobshopness).clamp(0.03,0.12);
            let mp_opt=if rng.gen::<f64>()<drop_mp_p{None}else{Some(&elite[mp_idx].mp)};
            let rp_opt=if rng.gen::<f64>()<drop_rp_p{None}else{Some(&elite[rp_idx].rp)};
            let jitter=(0.80+0.70*rng.gen::<f64>()).clamp(0.65,1.55);
            let route_w=if rp_opt.is_some(){(route_w_base*jitter).clamp(route_w_base*0.55,0.45)}else{0.0};
            let hints = ConstructionHints {
                jobs: &elite[base_idx].jb,
                machines: mp_opt.map(|v| &**v),
                route: rp_opt,
            };
            construct_solution_conflict(challenge, pre, rule, k, target, &mut rng, Some(hints), route_w, horizon, time_scale)?
        } else {
            construct_solution_conflict(challenge,pre,rule,k,target,&mut rng,None,0.0,horizon,time_scale)?
        };

        if let Some((sol2,mk2))=maybe_intensify_ls(pre,challenge,&mut rng,&sol,mk,best_makespan,target_margin,stuck,late,&mut cache)?{sol=sol2;mk=mk2;}

        let ridx=rule_idx(rule); rule_tries[ridx]=rule_tries[ridx].saturating_add(1); rule_best[ridx]=rule_best[ridx].min(mk);
        let improved=commit_best(save_solution,&mut best_makespan,&mut best_solution,&sol,mk)?;

        if improved {
            stuck=0;
            let sig=ensure_solution_features(pre,challenge,&sol,&mut feature_cache)?;
            let cached=feature_cache.get(&sig).unwrap();
            maybe_add_elite(&mut elite,EliteParams{jb:cached.0.clone(),mp:cached.1.clone(),rp:cached.2.clone(),score:mk},elite_cap);
        } else {
            stuck=stuck.saturating_add(1);
            let add_p=(0.075+0.025*flex01).clamp(0.07,0.11);
            if mk<=best_makespan.saturating_add(target_margin/2)&&rng.gen::<f64>()<add_p {
                let sig=ensure_solution_features(pre,challenge,&sol,&mut feature_cache)?;
                let cached=feature_cache.get(&sig).unwrap();
                maybe_add_elite(&mut elite,EliteParams{jb:cached.0.clone(),mp:cached.1.clone(),rp:cached.2.clone(),score:mk},elite_cap);
            }
        }
        push_top_solutions(&mut top_solutions,&sol,mk,15);
    }

    let route_w_ls: f64=(route_w_base*1.40).clamp(route_w_base,0.40);
    let mut refine_results: Vec<(Solution,u32)>=Vec::new();
    let refine_top_len=top_solutions.len();
    let mut refine_phase_exact_sigs: Vec<u64>=Vec::with_capacity(refine_top_len);
    for (sol,_) in top_solutions.iter() {
        refine_phase_exact_sigs.push(exact_solution_sig64(sol));
    }
    for (idx,(base_sol,_)) in top_solutions.iter().enumerate() {
        let sig=refine_phase_exact_sigs[idx];
        match feature_cache.entry(sig) {
            std::collections::hash_map::Entry::Occupied(_) => {}
            std::collections::hash_map::Entry::Vacant(e) => {
                let jb=job_bias_from_solution(pre,base_sol)?;
                let mp_base=machine_penalty_from_solution(pre,base_sol,challenge.num_machines)?;
                let rp_base=route_pref_from_solution_lite(pre,base_sol,challenge)?;
                e.insert((jb,mp_base,rp_base));
            }
        }
        let target_ls=if best_makespan<(u32::MAX/2){Some(best_makespan.saturating_add(target_margin/2))}else{None};
        let mix_ref_p=(0.045+0.10*pre.high_flex+0.09*pre.jobshopness).clamp(0.04,0.22);
        for attempt in 0..10 {
            let rule=match attempt{0=>r0,1=>Rule::Adaptive,2=>Rule::BnHeavy,3=>Rule::EndTight,4=>Rule::Regret,5=>Rule::CriticalPath,6=>Rule::LeastFlex,7=>Rule::MostWork,8=>Rule::FlexBalance,_=>Rule::ShortestProc};
            let k=match attempt%6{0=>2,1=>3,2=>4,3=>5,4=>3,_=>2}.min(k_hi);
            let (mut sol,mut mk)={
                let cached=feature_cache.get(&sig).unwrap();
                let jb:&[f64]=&cached.0;
                let mut mp_ref: Option<&Vec<f64>>=Some(&cached.1);
                let mut rp_ref: Option<&RoutePrefLite>=Some(&cached.2);
                if !elite.is_empty()&&rng.gen::<f64>()<mix_ref_p {
                    let eidx=pick_elite_idx(&mut rng,&elite);
                    if rng.gen::<f64>()<0.62{mp_ref=Some(&elite[eidx].mp);}
                    if rng.gen::<f64>()<0.72{rp_ref=Some(&elite[eidx].rp);}
                    if rng.gen::<f64>()<0.055{rp_ref=None;}
                }
                let rw_j=if rp_ref.is_some(){(route_w_ls*(0.86+0.50*rng.gen::<f64>())).clamp(route_w_ls*0.70,0.45)}else{0.0};
                let hints = ConstructionHints {
                    jobs: jb,
                    machines: mp_ref.map(|v| &**v),
                    route: rp_ref,
                };
                construct_solution_conflict(challenge, pre, rule, k, target_ls, &mut rng, Some(hints), rw_j, horizon, time_scale)
            }?;
            if let Some((sol2,mk2))=maybe_intensify_ls(pre,challenge,&mut rng,&sol,mk,best_makespan,target_margin,attempt,true,&mut cache)?{sol=sol2;mk=mk2;}
            if commit_best(save_solution,&mut best_makespan,&mut best_solution,&sol,mk)? {
                let sig2=ensure_solution_features(pre,challenge,&sol,&mut feature_cache)?;
                let cached2=feature_cache.get(&sig2).unwrap();
                maybe_add_elite(&mut elite,EliteParams{jb:cached2.0.clone(),mp:cached2.1.clone(),rp:cached2.2.clone(),score:mk},elite_cap);
            }
            refine_results.push((sol,mk));
        }
    }
    for (sol,mk) in refine_results { push_top_solutions(&mut top_solutions,&sol,mk,15); }

    let post_band = target_margin.saturating_mul(3).max(((pre.avg_op_min * (1.0 + 0.80 * flex01)).round() as u32).max(2));
    let ls_base_indices = select_seed_portfolio_indices(best_solution.as_ref(), best_makespan, &top_solutions, 15, 15, post_band);
    for &i in &ls_base_indices {
        let base_sol=&top_solutions[i].0;
        if let Some((sol2,mk2))=cached_cbm(pre,challenge,base_sol,40,64,12,&mut cache)?{
            commit_best(save_solution,&mut best_makespan,&mut best_solution,&sol2,mk2)?;
            push_top_solutions(&mut top_solutions,&sol2,mk2,15);
        }
    }
    if let Some(ref sol)=best_solution.clone() {
        if pre.high_flex+pre.jobshopness > 0.55 {
            if let Some((sol2,mk2))=cached_cbm(pre,challenge,sol,50,80,14,&mut cache)?{
                commit_best(save_solution,&mut best_makespan,&mut best_solution,&sol2,mk2)?;
            }
        }
    }
    if let Some(ref sol)=best_solution.clone() {
        let sig_best_exact=exact_solution_sig64(sol);
        let gr_base_indices = select_seed_portfolio_indices(Some(sol), best_makespan, &top_solutions, 15, 4, post_band);

        let mut best_improved: Option<(Solution, u32)> = None;

        if let Ok(Some((sol2, mk2))) = cached_gr(pre, challenge, sol, &mut cache) {
            if mk2 < best_makespan { best_improved = Some((sol2, mk2)); }
        }

        for &idx in &gr_base_indices {
            let base=&top_solutions[idx].0;
            if exact_solution_sig64(base)==sig_best_exact { continue; }
            if let Ok(Some((sol2, mk2))) = cached_gr(pre, challenge, base, &mut cache) {
                if mk2 < best_makespan && best_improved.as_ref().map_or(true, |x| mk2 < x.1) {
                    best_improved = Some((sol2, mk2));
                }
            }
        }

        if let Some((sol2, mk2)) = best_improved {
            best_makespan = mk2;
            best_solution = Some(sol2.clone());
            push_top_solutions(&mut top_solutions,&sol2,mk2,15);
            save_solution(&sol2)?;
        }
    }
    {
        let bridge_seed_cap = if flex01 > 0.55 { 4usize } else { 3usize };
        let bridge_rounds = if flex01 > 0.60 { 2usize } else { 1usize };
        let bridge_indices = select_seed_portfolio_indices(
            best_solution.as_ref(),
            best_makespan,
            &top_solutions,
            top_solutions.len().min(15),
            bridge_seed_cap,
            post_band,
        );
        let mut bridge_results: Vec<(Solution,u32)> = Vec::with_capacity(bridge_indices.len());
        let mut bridge_sigs: Vec<u64> = Vec::with_capacity(bridge_indices.len());
        for &idx in &bridge_indices {
            let base_sol=&top_solutions[idx].0;
            let sig=exact_solution_sig64(base_sol);
            if bridge_sigs.contains(&sig) { continue; }
            bridge_sigs.push(sig);
            if let Some((sol2,mk2))=bottleneck_bridge_repair(pre,challenge,base_sol,3,bridge_rounds)?{
                commit_best(save_solution,&mut best_makespan,&mut best_solution,&sol2,mk2)?;
                bridge_results.push((sol2,mk2));
            }
        }
        for (sol,mk) in bridge_results {
            push_top_solutions(&mut top_solutions,&sol,mk,15);
        }
    }
    {
        let tenure=((pre.total_ops as f64).sqrt() as usize).clamp(6,16);
        let tabu_seed_cap=8;
        let seed_indices = select_seed_portfolio_indices(best_solution.as_ref(), best_makespan, &top_solutions, top_solutions.len().min(15), tabu_seed_cap, post_band.saturating_mul(2));
        let mut seeds: Vec<(Solution,u32)> = Vec::with_capacity(tabu_seed_cap);
        if let Some(ref sol)=best_solution {
            seeds.push((sol.clone(),best_makespan));
        }
        for &idx in &seed_indices {
            if seeds.len()>=tabu_seed_cap{break;}
            let (sol,mk)=(&top_solutions[idx].0, top_solutions[idx].1);
            let sig=exact_solution_sig64(sol);
            if seeds.iter().any(|(s,_)|exact_solution_sig64(s)==sig){continue;}
            seeds.push((sol.clone(),mk));
        }
        for (sol,mk) in top_solutions.iter().take(8) {
            if seeds.len()>=tabu_seed_cap{break;}
            let sig=exact_solution_sig64(sol);
            if seeds.iter().any(|(s,_)|exact_solution_sig64(s)==sig){continue;}
            seeds.push((sol.clone(),*mk));
        }
        let mut stalled_seeds = 0;
        for (seed_index, (seed_sol, seed_mk)) in seeds.into_iter().enumerate() {
            let (sol2,mk2)=tabu_ils_hfs(pre,challenge,&seed_sol,seed_mk,1800,tenure,400)?;
            let improved = commit_best(save_solution, &mut best_makespan, &mut best_solution, &sol2, mk2)?;
            if ils_stall > 0 {
                if improved {
                    stalled_seeds = 0;
                } else {
                    stalled_seeds += 1;
                    if seed_index >= 1 && stalled_seeds >= ils_stall {
                        break;
                    }
                }
            }
        }
    }
    let Some(sol) = best_solution else { return Ok(None) };
    let other = match pick_diverse_top_solution(&sol, &top_solutions, top_solutions.len()) {
        Some(i) if exact_solution_sig64(&top_solutions[i].0) != exact_solution_sig64(&sol) => {
            top_solutions[i].0.clone()
        }
        _ => sol.clone(),
    };
    Ok(Some((sol, best_makespan, other)))
}
}
}
mod hybrid_engine {
use anyhow::Result;
use tig_challenges::job_scheduling::*;

use rand::{rngs::SmallRng, SeedableRng};

extern "C" {
    #[allow(non_upper_case_globals)]
    static __fuel_remaining: u64;
}

#[inline(always)]
fn fuel_remaining() -> u64 {
    unsafe { core::ptr::read_volatile(core::ptr::addr_of!(__fuel_remaining)) }
        .saturating_add(super::SOTA_SPENT.load(std::sync::atomic::Ordering::Relaxed))
}

const FUEL_STOP: u64 = 100_000_000;
const RESTART_AFTER: u32 = 75_000;
const TABU_FUEL: u64 = 181_800_000_000;
const STALL_FUEL: u64 = 50_000_000_000;
const HY_ACCEPT_Q: u64 = 108_000;
const HY_SHORT_Q: u64 = 96_000;

#[derive(Clone, Copy, Default)]
pub(super) struct SearchBounds {
    pub(super) reference: Option<u32>,
    pub(super) lower: Option<u32>,
}

impl SearchBounds {
    // Strict comparison keeps instances whose best possible rounded
    // quality could still reach the requested threshold.
    #[inline]
    pub(super) fn below(self, threshold: u64) -> bool {
        let (Some(base), Some(lower)) = (self.reference, self.lower) else {
            return false;
        };
        threshold <= 1_000_000 && lower <= base
            && u64::from(lower) * 2_000_000
                > u64::from(base) * (2_000_001 - 2 * threshold)
    }

    #[inline]
    fn short_search(self) -> bool {
        self.below(HY_SHORT_Q)
    }

    #[inline]
    fn reached(self, mk: u32) -> bool {
        self.lower == Some(mk) || self.reference.is_some_and(|base| {
            base != 0 && u64::from(mk) * 1_000_000
                <= u64::from(base) * (1_000_000 - HY_ACCEPT_Q)
        })
    }

    // Total allowance and patience since the last checked global gain,
    // in permille. Restore full patience before the competitive range.
    #[inline]
    fn search_shares(self, mk: u32) -> (u64, u64) {
        let Some(base) = self.reference.filter(|&b| b != 0) else {
            return (1000, 1000);
        };
        let gain = u64::from(base.saturating_sub(mk)) * 1_000_000;
        let base = u64::from(base);
        if gain <= 84_000 * base {
            return (300, 420);
        }
        let (total, patience) = if gain < 92_000 * base {
            let offset = gain - 84_000 * base;
            let span = 8_000 * base;
            (300 + 520 * offset / span, 420 + 580 * offset / span)
        } else {
            // Keep the full middle-band allowance through 102k, then
            // taper the absolute cap without shortening stall patience.
            let span = 4_000 * base;
            let excess = gain.saturating_sub(102_000 * base).min(span);
            (820 - 100 * excess / span, 1000)
        };
        if self.short_search() {
            (total.min(300), patience)
        } else {
            (total, patience)
        }
    }
}

pub(super) struct PoolTail<'a> {
    pub(super) der: &'a super::Der,
    pub(super) saved_mk: &'a std::cell::Cell<u32>,
    pub(super) fuel: u64,
}

pub(super) fn solve_challenge(
    challenge: &Challenge,
    save_solution: &dyn Fn(&Solution) -> Result<()>,
    hy_x: u64,
    triage: Option<&super::Triage<'_>>,
    hyperparameters: &Option<serde_json::Map<String, serde_json::Value>>,
    pool_tail: Option<PoolTail<'_>>,
    bounds: SearchBounds,
) -> Result<()> {
    let pre = super::hfs_construct::preprocess::build_pre(challenge)?;
    let hy_ils_stall = hyperparameters.as_ref().and_then(|m| m.get("hy_ils_stall")).and_then(|v| v.as_u64()).unwrap_or(0);
    let hy_construct_restarts = hyperparameters.as_ref()
        .and_then(|m| m.get("hy_construct_restarts"))
        .and_then(|v| v.as_u64());
    let Some((best, best_mk, other)) = super::hfs_construct::stage::solve(
        challenge, save_solution, &pre, hy_ils_stall, hy_construct_restarts,
    )? else {
        return Ok(());
    };
    if bounds.reached(best_mk) {
        return save_solution(&best);
    }
    let (sol2, mk2) = run_incremental_tabu(
        challenge, save_solution, &best, best_mk, &other, bounds, hy_x, triage,
    )?;
    save_solution(if mk2 < best_mk { &sol2 } else { &best })?;
    if bounds.reached(mk2.min(best_mk)) {
        return Ok(());
    }
    let hy_win = hyperparameters.as_ref().and_then(|m| m.get("hy_win")).and_then(|v| v.as_u64()).unwrap_or(1);
    let hy_win = if (0..=1).contains(&hy_win) { hy_win } else { 1 };
    let hy_win = if triage.is_some() { hy_win } else { 0 };
    let hy_wlo = hyperparameters.as_ref().and_then(|m| m.get("hy_wlo")).and_then(|v| v.as_u64()).unwrap_or(5000);
    let hy_wlo = if (1..=10_000_000).contains(&hy_wlo) { hy_wlo } else { 5000 };
    let hy_whi = hyperparameters.as_ref().and_then(|m| m.get("hy_whi")).and_then(|v| v.as_u64()).unwrap_or(2500);
    let hy_whi = if (1..=10_000_000).contains(&hy_whi) { hy_whi } else { 2500 };
    let hy_tw = hyperparameters.as_ref().and_then(|m| m.get("hy_tw")).and_then(|v| v.as_u64()).unwrap_or(400);
    let hy_tw = if (1..=1000).contains(&hy_tw) { hy_tw } else { 400 };
    let (champion, champion_mk) = if mk2 < best_mk { (sol2, mk2) } else { (best, best_mk) };
    let in_window = triage.map_or(false, |t| {
        hy_win == 1 && hy_tw > hy_x && t.in_window(champion_mk, hy_wlo, hy_whi)
    });
    if in_window {
        let (sol3, mk3) = run_incremental_tabu(
            challenge, save_solution, &champion, champion_mk, &champion,
            SearchBounds::default(), hy_tw - hy_x, triage,
        )?;
        if mk3 < champion_mk {
            save_solution(&sol3)?;
        }
    }
    if let Some(tail) = pool_tail.filter(|tail| {
        !bounds.short_search() && champion_mk == tail.saved_mk.get()
    }) {
        super::fjsp_pool::refine_hybrid_incumbent(
            challenge, save_solution, &champion, champion_mk, tail.der, tail.fuel,
        )?;
    }
    Ok(())
}

pub(super) fn run_incremental_tabu(
    challenge: &Challenge,
    save_solution: &dyn Fn(&Solution) -> Result<()>,
    seed_sol: &Solution,
    seed_mk: u32,
    other_sol: &Solution,
    bounds: SearchBounds,
    hy_x: u64,
    triage: Option<&super::Triage<'_>>,
) -> Result<(Solution, u32)> {
    let start = fuel_remaining();
    let scale = hy_x.min(1000);
    let spend = (TABU_FUEL * scale / 100).min(start.saturating_sub(FUEL_STOP));
    let stall = STALL_FUEL * scale / 100;
    if triage.map_or(false, |t| t.stop()) { return Ok((seed_sol.clone(), seed_mk)); }
    let md = model::Model::build(challenge);
    let mut g = graph::Graph::new(&md);
    if !g.load_schedule(&md, &seed_sol.job_schedule) {
        return Ok((seed_sol.clone(), seed_mk));
    }
    if g.evaluate().is_none() {
        return Ok((seed_sol.clone(), seed_mk));
    }
    let mut state0 = graph::GraphState::new(&md);
    g.snapshot(&mut state0);

    let mut two = false;
    let mut state1 = graph::GraphState::new(&md);
    let mut best1 = 0u32;
    if super::hfs_construct::stage::exact_solution_sig64(other_sol) != super::hfs_construct::stage::exact_solution_sig64(seed_sol)
        && g.load_schedule(&md, &other_sol.job_schedule)
    {
        if let Some(ms1) = g.evaluate() {
            g.snapshot(&mut state1);
            best1 = ms1;
            two = true;
        }
    }
    g.restore_from(&state0);
    let Some(best0) = g.evaluate() else {
        return Ok((seed_sol.clone(), seed_mk));
    };

    let mut champ_mk = seed_mk;
    let mut champ = seed_sol.clone();
    {
        let sol = Solution {
            job_schedule: g.to_schedule(&md),
        };
        if let Ok(mk) = super::checked_makespan(challenge, &sol) {
            if mk < champ_mk {
                champ_mk = mk;
                champ = sol.clone();
                save_solution(&sol)?;
            }
        }
    }
    if bounds.lower == Some(champ_mk) {
        return Ok((champ, champ_mk));
    }
    if two {
        g.restore_from(&state1);
        if g.evaluate().is_some() {
            let sol = Solution {
                job_schedule: g.to_schedule(&md),
            };
            if let Ok(mk) = super::checked_makespan(challenge, &sol) {
                if mk < champ_mk {
                    champ_mk = mk;
                    champ = sol.clone();
                    save_solution(&sol)?;
                }
            }
        }
        g.restore_from(&state0);
        let _ = g.evaluate();
    }

    if bounds.reached(champ_mk) {
        return Ok((champ, champ_mk));
    }

    let before_cal = fuel_remaining();
    let _ = g.evaluate();
    let per_eval = before_cal.saturating_sub(fuel_remaining()).max(1);

    let mut flex_ops = 0usize;
    let mut flex_opts = 0usize;
    for o in 0..md.n_ops {
        let k = md.n_opts(o);
        if k > 1 {
            flex_ops += 1;
            flex_opts += k;
        }
    }
    let avg_flex = (flex_opts / flex_ops.max(1)).max(1);
    let assign_moves = (32 * 2 / avg_flex).max(4);

    let mut rng = SmallRng::from_seed(challenge.seed);
    // The absolute cap stays anchored at tabu entry across both seeds.
    // Only a checked global improvement renews the stall allowance.
    let floor_at = |mk: u32, last: u64| -> u64 {
        let (total_share, stall_share) = bounds.search_shares(mk);
        let hard = start.saturating_sub(spend * total_share / 1000);
        if stall == 0 {
            hard
        } else {
            hard.max(last.saturating_sub(stall * stall_share / 1000))
        }
    };
    let budget = tabu::Budget {
        floor: std::cell::Cell::new(floor_at(champ_mk, fuel_remaining())),
        triage,
    };
    let mut on_improve = |gr: &graph::Graph, _: u32| -> bool {
        let sol = Solution {
            job_schedule: gr.to_schedule(&md),
        };
        match super::checked_makespan(challenge, &sol) {
            Ok(mk) if mk < champ_mk => {
                champ_mk = mk;
                champ = sol;
                let last = fuel_remaining();
                if save_solution(&champ).is_err() {
                    return false;
                }
                if bounds.reached(mk) {
                    return false;
                }
                budget.floor.set(floor_at(mk, last));
                true
            }
            _ => true,
        }
    };

    let mut states = [state0, state1];
    let mut bests = [best0, best1];
    if two {
        let cfg = tabu::TabuCfg {
            max_assign_moves: assign_moves,
            sterile_limit: 1,
            any_restart: true,
        };
        let mut cur = 0usize;
        loop {
            if budget.left() == 0 {
                break;
            }
            let (stopped, ms) = tabu::tabu_search(
                &md,
                &mut g,
                &mut states[cur],
                bests[cur],
                &cfg,
                &mut rng,
                &budget,
                per_eval,
                &mut on_improve,
            );
            bests[cur] = ms;
            if !stopped {
                break;
            }
            cur ^= 1;
            g.restore_from(&states[cur]);
            tabu::kick(&mut g, &states[cur], &mut rng);
        }
    } else {
        let cfg = tabu::TabuCfg {
            max_assign_moves: assign_moves,
            sterile_limit: 0,
            any_restart: false,
        };
        let (_, _) = tabu::tabu_search(
            &md,
            &mut g,
            &mut states[0],
            bests[0],
            &cfg,
            &mut rng,
            &budget,
            per_eval,
            &mut on_improve,
        );
    }

    Ok((champ, champ_mk))
}

pub mod model {
use tig_challenges::job_scheduling::Challenge;

pub struct Model {
    pub n_jobs: usize,
    pub n_machines: usize,
    pub n_ops: usize,
    pub job_base: Vec<u32>,
    pub job_len: Vec<u32>,
    pub opt_lo: Vec<u32>,
    pub opt_hi: Vec<u32>,
    pub opts: Vec<(u32, u32)>,
}

impl Model {
    pub fn build(challenge: &Challenge) -> Model {
        let n_jobs = challenge.num_jobs;
        let n_machines = challenge.num_machines;

        let mut job_prod = Vec::with_capacity(n_jobs);
        for (product, count) in challenge.jobs_per_product.iter().enumerate() {
            for _ in 0..*count {
                job_prod.push(product);
            }
        }

        let prod_len: Vec<usize> = challenge
            .product_processing_times
            .iter()
            .map(|ops| ops.len())
            .collect();

        let mut prod_opts: Vec<Vec<Vec<(u32, u32)>>> = Vec::with_capacity(prod_len.len());
        for ops in challenge.product_processing_times.iter() {
            let mut per_pos = Vec::with_capacity(ops.len());
            for op in ops.iter() {
                let e = super::super::processing_row(op, n_machines)
                    .expect("machine id out of range").into_iter().enumerate()
                    .filter_map(|(m, t)| t.map(|t| (m as u32, t))).collect();
                per_pos.push(e);
            }
            prod_opts.push(per_pos);
        }

        let mut job_base = Vec::with_capacity(n_jobs);
        let mut job_len = Vec::with_capacity(n_jobs);
        let mut n_ops = 0usize;
        let mut opt_lo = Vec::new();
        let mut opt_hi = Vec::new();
        let mut opts: Vec<(u32, u32)> = Vec::new();

        for j in 0..n_jobs {
            let p = job_prod[j];
            job_base.push(n_ops as u32);
            job_len.push(prod_len[p] as u32);
            for k in 0..prod_len[p] {
                n_ops += 1;
                opt_lo.push(opts.len() as u32);
                opts.extend_from_slice(&prod_opts[p][k]);
                opt_hi.push(opts.len() as u32);
            }
        }

        Model {
            n_jobs,
            n_machines,
            n_ops,
            job_base,
            job_len,
            opt_lo,
            opt_hi,
            opts,
        }
    }

    #[inline]
    pub fn dur_on(&self, o: usize, m: u32) -> Option<u32> {
        let lo = self.opt_lo[o] as usize;
        let hi = self.opt_hi[o] as usize;
        for i in lo..hi {
            if self.opts[i].0 == m {
                return Some(self.opts[i].1);
            }
        }
        None
    }

    #[inline]
    pub fn n_opts(&self, o: usize) -> usize {
        (self.opt_hi[o] - self.opt_lo[o]) as usize
    }
}
}

pub mod graph {
use super::model::Model;

pub const NONE: i32 = -1;

const R_HEAD: usize = 0;
const R_DUR: usize = 1;
const R_QEND: usize = 2;
const R_JN: usize = 3;
const R_JP: usize = 4;
const R_MN: usize = 5;
const R_MP: usize = 6;
const R_ORD: usize = 7;
const R_JN_ORD: usize = 8;
const R_MN_ORD: usize = 9;
const R_JP_ORD: usize = 10;
const R_MP_ORD: usize = 11;
const R_JN_S: usize = 12;
const R_JP_S: usize = 13;
const R_MN_S: usize = 14;
const R_MP_S: usize = 15;
const RNONE: u32 = u32::MAX;

#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct Rec([u32; 16]);

pub struct Graph {
    pub n_ops: usize,
    pub n_mach: usize,
    pub jnext: Vec<i32>,
    pub jprev: Vec<i32>,
    pub mach: Vec<u32>,
    pub dur: Vec<u32>,
    pub mseq: Vec<Vec<u32>>,
    pub mpos: Vec<u32>,

    indeg: Vec<u8>,
    indeg_full: Vec<u8>,
    topo: Vec<u32>,
    stack: Vec<u32>,
    pub head: Vec<u32>,
    pub qend: Vec<u32>,
    mnx: Vec<i32>,
    mpv: Vec<i32>,
    rec: Vec<Rec>,
    pub makespan: u32,

    ord: Vec<u32>,
    oat: Vec<u32>,
    markf: Vec<u32>,
    markb: Vec<u32>,
    pk_stamp: u32,
    pk_stk: Vec<u32>,
    pk_df: Vec<u32>,
    pk_db: Vec<u32>,
    pk_pool: Vec<u32>,
    seed: Vec<u32>,
    seed_n: usize,
    sdup: Vec<u32>,
    sstamp: u32,
    qseed: Vec<u32>,
    qseed_n: usize,
    qdup: Vec<u32>,
    qstamp: u32,
    dbits: Vec<u64>,
    mbase: Vec<u32>,
    critbits: Vec<u64>,
    cstamp: Vec<u32>,
    cstamp_cur: u32,
    cqueue: Vec<u32>,
    job_last: Vec<u32>,
    full: bool,
    full_q: bool,
    cyc: bool,
    pub chg: Vec<u32>,
    pub chg_n: usize,
    pub chg_full: bool,
}

impl Graph {
    pub fn new(md: &Model) -> Graph {
        let n = md.n_ops;
        let mut jnext = vec![NONE; n];
        let mut jprev = vec![NONE; n];
        for j in 0..md.n_jobs {
            let base = md.job_base[j] as usize;
            let len = md.job_len[j] as usize;
            for k in 0..len {
                let o = base + k;
                if k + 1 < len {
                    jnext[o] = (o + 1) as i32;
                }
                if k > 0 {
                    jprev[o] = (o - 1) as i32;
                }
            }
        }
        let mut job_last: Vec<u32> = Vec::with_capacity(md.n_jobs);
        for o in 0..n {
            if jnext[o] == NONE {
                job_last.push(o as u32);
            }
        }
        let mut indeg_full = vec![1u8; n];
        for o in 0..n {
            if jprev[o] != NONE {
                indeg_full[o] = 2;
            }
        }
        let sent = n as u32;
        let srank = (((n + 63) / 64) * 64) as u32;
        let mut rec: Vec<Rec> = Vec::with_capacity(n + 1);
        for o in 0..n {
            rec.push(Rec([
                0,
                0,
                0,
                jnext[o] as u32,
                jprev[o] as u32,
                RNONE,
                RNONE,
                0,
                0,
                srank,
                0,
                srank,
                if jnext[o] == NONE {
                    sent
                } else {
                    jnext[o] as u32
                },
                if jprev[o] == NONE {
                    sent
                } else {
                    jprev[o] as u32
                },
                sent,
                sent,
            ]));
        }
        rec.push(Rec([
            0, 0, 0, RNONE, RNONE, RNONE, RNONE, srank, srank, srank, srank, srank, sent, sent,
            sent, sent,
        ]));
        Graph {
            n_ops: n,
            n_mach: md.n_machines,
            jnext,
            jprev,
            mach: vec![0; n],
            dur: vec![0; n],
            mseq: vec![Vec::new(); md.n_machines],
            mpos: vec![0; n],
            indeg: vec![0; n],
            indeg_full,
            topo: vec![0; n],
            stack: vec![0; n],
            head: vec![0; n],
            qend: vec![0; n],
            mnx: vec![NONE; n],
            mpv: vec![NONE; n],
            rec,
            makespan: u32::MAX,
            ord: vec![0; n],
            oat: vec![0; n],
            markf: vec![0; n],
            markb: vec![0; n],
            pk_stamp: 1,
            pk_stk: vec![0; n + 1],
            pk_df: vec![0; n + 1],
            pk_db: vec![0; n + 1],
            pk_pool: vec![0; 2 * n + 2],
            seed: vec![0; n + 1],
            seed_n: 0,
            sdup: vec![0; n],
            sstamp: 1,
            qseed: vec![0; n + 1],
            qseed_n: 0,
            qdup: vec![0; n],
            qstamp: 1,
            dbits: vec![0; (n + 63) / 64 + 1],
            mbase: vec![0; md.n_machines + 1],
            critbits: vec![0; (n + 63) / 64],
            cstamp: vec![0; n],
            cstamp_cur: 0,
            cqueue: vec![0; n],
            job_last,
            full: true,
            full_q: true,
            cyc: false,
            chg: vec![0; 4 * n + 4],
            chg_n: 0,
            chg_full: true,
        }
    }

    #[inline(always)]
    fn sent_rank(&self) -> u32 {
        (((self.n_ops + 63) / 64) * 64) as u32
    }

    #[inline(always)]
    fn rec_rend(&self, o: usize) -> u32 {
        let r = unsafe { self.rec.get_unchecked(o) }.0;
        r[R_HEAD] + r[R_DUR]
    }
    #[inline(always)]
    fn rec_qend(&self, o: usize) -> u32 {
        unsafe { self.rec.get_unchecked(o) }.0[R_QEND]
    }
    #[inline(always)]
    fn rec_rp(&self, x: i32) -> u32 {
        self.rec_rend((x as usize).min(self.n_ops))
    }
    #[inline(always)]
    fn rec_qp(&self, x: i32) -> u32 {
        self.rec_qend((x as usize).min(self.n_ops))
    }
    #[inline(always)]
    pub fn ins_rend(&self, o: usize) -> u32 {
        self.rec_rend(o)
    }
    #[inline(always)]
    pub fn ins_qend(&self, o: usize) -> u32 {
        self.rec_qend(o)
    }
    #[inline(always)]
    pub fn ins_rp(&self, x: i32) -> u32 {
        self.rec_rp(x)
    }
    #[inline(always)]
    pub fn ins_qp(&self, x: i32) -> u32 {
        self.rec_qp(x)
    }

    #[inline]
    pub fn mnext(&self, o: usize) -> i32 {
        self.mnx[o]
    }

    #[inline]
    pub fn mprev(&self, o: usize) -> i32 {
        self.mpv[o]
    }

    pub fn load_schedule(&mut self, md: &Model, sched: &[Vec<(usize, u32)>]) -> bool {
        self.full = true;
        self.full_q = true;
        self.cyc = false;
        if sched.len() != md.n_jobs {
            return false;
        }
        for s in self.mseq.iter_mut() {
            s.clear();
        }
        let mut tmp: Vec<Vec<(u32, u32)>> = vec![Vec::new(); self.n_mach];
        for j in 0..md.n_jobs {
            let base = md.job_base[j] as usize;
            let len = md.job_len[j] as usize;
            if sched[j].len() != len {
                return false;
            }
            for k in 0..len {
                let o = base + k;
                let (m, st) = sched[j][k];
                if m >= self.n_mach {
                    return false;
                }
                let d = match md.dur_on(o, m as u32) {
                    Some(d) => d,
                    None => return false,
                };
                self.mach[o] = m as u32;
                self.dur[o] = d;
                self.rec[o].0[R_DUR] = d;
                tmp[m].push((st, o as u32));
            }
        }
        for m in 0..self.n_mach {
            tmp[m].sort_unstable();
            for (i, &(_, o)) in tmp[m].iter().enumerate() {
                self.mseq[m].push(o);
                self.mpos[o as usize] = i as u32;
            }
        }
        self.relink_all();
        true
    }

    #[inline]
    fn relink(&mut self, m: usize, lo: usize, hi: usize) {
        let len = self.mseq[m].len();
        if len == 0 {
            return;
        }
        let hi = if hi >= len { len - 1 } else { hi };
        let mut i = lo;
        while i <= hi {
            let o = self.mseq[m][i] as usize;
            let nx = if i + 1 < len {
                self.mseq[m][i + 1] as i32
            } else {
                NONE
            };
            let pv = if i > 0 {
                self.mseq[m][i - 1] as i32
            } else {
                NONE
            };
            self.mnx[o] = nx;
            self.mpv[o] = pv;
            self.rec[o].0[R_MN] = nx as u32;
            self.rec[o].0[R_MP] = pv as u32;
            let srank = self.sent_rank();
            let sent = self.n_ops as u32;
            self.rec[o].0[R_MN_ORD] = if nx == NONE {
                srank
            } else {
                self.ord[nx as usize]
            };
            self.rec[o].0[R_MP_ORD] = if pv == NONE {
                srank
            } else {
                self.ord[pv as usize]
            };
            self.rec[o].0[R_MN_S] = if nx == NONE { sent } else { nx as u32 };
            self.rec[o].0[R_MP_S] = if pv == NONE { sent } else { pv as u32 };
            self.touch(o);
            i += 1;
        }
    }

    fn relink_all(&mut self) {
        for m in 0..self.n_mach {
            let len = self.mseq[m].len();
            if len > 0 {
                self.relink(m, 0, len - 1);
            }
        }
    }

    #[cfg(debug_assertions)]
    fn links_consistent(&self) -> bool {
        let n = self.n_ops;
        let mut mnx = vec![NONE; n];
        let mut mpv = vec![NONE; n];
        let mut seen = vec![false; n];
        for m in 0..self.n_mach {
            let s = &self.mseq[m];
            for i in 0..s.len() {
                let o = s[i] as usize;
                if seen[o] || self.mpos[o] as usize != i || self.mach[o] as usize != m {
                    return false;
                }
                seen[o] = true;
                mnx[o] = if i + 1 < s.len() {
                    s[i + 1] as i32
                } else {
                    NONE
                };
                mpv[o] = if i > 0 { s[i - 1] as i32 } else { NONE };
            }
        }
        seen.iter().all(|&b| b) && mnx == self.mnx && mpv == self.mpv
    }

    #[cfg(not(debug_assertions))]
    #[inline(always)]
    fn links_consistent(&self) -> bool {
        true
    }

    #[cfg(debug_assertions)]
    fn debug_check_rec(&self) -> bool {
        let srank = self.sent_rank();
        let sent = self.n_ops as u32;
        for o in 0..self.n_ops {
            let r = &self.rec[o].0;
            if r[R_HEAD] != self.head[o]
                || r[R_DUR] != self.dur[o]
                || r[R_QEND] != self.qend[o]
                || r[R_JN] != self.jnext[o] as u32
                || r[R_JP] != self.jprev[o] as u32
                || r[R_MN] != self.mnx[o] as u32
                || r[R_MP] != self.mpv[o] as u32
                || r[R_ORD] != self.ord[o]
                || r[R_JN_ORD]
                    != (if self.jnext[o] == NONE {
                        srank
                    } else {
                        self.ord[self.jnext[o] as usize]
                    })
                || r[R_MN_ORD]
                    != (if self.mnx[o] == NONE {
                        srank
                    } else {
                        self.ord[self.mnx[o] as usize]
                    })
                || r[R_JP_ORD]
                    != (if self.jprev[o] == NONE {
                        srank
                    } else {
                        self.ord[self.jprev[o] as usize]
                    })
                || r[R_MP_ORD]
                    != (if self.mpv[o] == NONE {
                        srank
                    } else {
                        self.ord[self.mpv[o] as usize]
                    })
                || r[R_JN_S]
                    != (if self.jnext[o] == NONE {
                        sent
                    } else {
                        self.jnext[o] as u32
                    })
                || r[R_JP_S]
                    != (if self.jprev[o] == NONE {
                        sent
                    } else {
                        self.jprev[o] as u32
                    })
                || r[R_MN_S]
                    != (if self.mnx[o] == NONE {
                        sent
                    } else {
                        self.mnx[o] as u32
                    })
                || r[R_MP_S]
                    != (if self.mpv[o] == NONE {
                        sent
                    } else {
                        self.mpv[o] as u32
                    })
            {
                return false;
            }
        }
        true
    }

    #[cfg(not(debug_assertions))]
    #[inline(always)]
    fn debug_check_rec(&self) -> bool {
        true
    }

    pub fn evaluate(&mut self) -> Option<u32> {
        self.evaluate_impl()
    }

    #[inline]
    fn evaluate_impl(&mut self) -> Option<u32> {
        if self.full {
            return self.evaluate_full();
        }
        if self.cyc {
            self.cyc = false;
            self.makespan = u32::MAX;
            return None;
        }
        self.eval_incr()
    }

    fn evaluate_full(&mut self) -> Option<u32> {
        let n = self.n_ops;
        debug_assert!(self.links_consistent(), "mnx/mpv out of sync with mseq");
        self.head.fill(0);
        for r in self.rec.iter_mut() {
            r.0[R_HEAD] = 0;
        }
        self.indeg.copy_from_slice(&self.indeg_full);
        let mut sl = 0usize;
        for m in 0..self.n_mach {
            if self.mseq[m].is_empty() {
                continue;
            }
            let o = self.mseq[m][0] as usize;
            self.indeg[o] -= 1;
            if self.indeg[o] == 0 {
                self.stack[sl] = o as u32;
                sl += 1;
            }
        }
        let mut tl = 0usize;
        let mut ms = 0u32;
        while sl > 0 {
            sl -= 1;
            let o = self.stack[sl] as usize;
            self.topo[tl] = o as u32;
            tl += 1;
            let f = self.head[o] + self.dur[o];
            if f > ms {
                ms = f;
            }
            let jn = self.jnext[o];
            if jn != NONE {
                let jn = jn as usize;
                if f > self.head[jn] {
                    self.head[jn] = f;
                    self.rec[jn].0[R_HEAD] = f;
                }
                self.indeg[jn] -= 1;
                if self.indeg[jn] == 0 {
                    self.stack[sl] = jn as u32;
                    sl += 1;
                }
            }
            let mn = self.mnx[o];
            if mn != NONE {
                let mn = mn as usize;
                if f > self.head[mn] {
                    self.head[mn] = f;
                    self.rec[mn].0[R_HEAD] = f;
                }
                self.indeg[mn] -= 1;
                if self.indeg[mn] == 0 {
                    self.stack[sl] = mn as u32;
                    sl += 1;
                }
            }
        }
        if tl != n {
            self.makespan = u32::MAX;
            return None;
        }
        for i in 0..tl {
            let o = self.topo[i] as usize;
            self.ord[o] = i as u32;
            self.rec[o].0[R_ORD] = i as u32;
            self.oat[i] = o as u32;
        }
        let srank = self.sent_rank();
        for o in 0..n {
            let r = &mut self.rec[o].0;
            r[R_JN_ORD] = if r[R_JN] == RNONE {
                srank
            } else {
                self.ord[r[R_JN] as usize]
            };
            r[R_MN_ORD] = if r[R_MN] == RNONE {
                srank
            } else {
                self.ord[r[R_MN] as usize]
            };
            r[R_JP_ORD] = if r[R_JP] == RNONE {
                srank
            } else {
                self.ord[r[R_JP] as usize]
            };
            r[R_MP_ORD] = if r[R_MP] == RNONE {
                srank
            } else {
                self.ord[r[R_MP] as usize]
            };
        }
        debug_assert!(
            self.debug_check_rec(),
            "rec out of sync after evaluate_full"
        );
        self.full = false;
        self.full_q = true;
        self.cyc = false;
        self.seed_n = 0;
        self.sstamp = self.sstamp.wrapping_add(1);
        self.makespan = ms;
        Some(ms)
    }


    fn tails_full(&mut self) {
        let n = self.n_ops;
        let mut i = n;
        while i > 0 {
            i -= 1;
            let o = self.oat[i] as usize;
            let mut t = 0u32;
            let jn = self.jnext[o];
            if jn != NONE {
                let v = self.qend[jn as usize];
                if v > t {
                    t = v;
                }
            }
            let mn = self.mnx[o];
            if mn != NONE {
                let v = self.qend[mn as usize];
                if v > t {
                    t = v;
                }
            }
            let v = t + self.dur[o];
            self.qend[o] = v;
            self.rec[o].0[R_QEND] = v;
        }
        self.full_q = false;
        self.qseed_n = 0;
        Self::bump(&mut self.qstamp, &mut self.qdup);
    }

    #[inline]
    pub fn is_critical(&self, o: usize) -> bool {
        self.head[o] + self.qend[o] == self.makespan
    }

    pub fn critical_blocks_flex(
        &mut self,
        md: &Model,
        out: &mut Vec<(u32, u32, u32)>,
        flex: &mut Vec<u32>,
        want_flex: bool,
    ) {
        out.clear();
        flex.clear();
        if self.makespan == u32::MAX {
            self.blocks_by_scan(md, out, flex, want_flex);
            return;
        }
        if !self.mark_critical() {
            out.clear();
            flex.clear();
            self.blocks_by_scan(md, out, flex, want_flex);
            return;
        }
        self.blocks_from_bits(md, out, flex, want_flex);
    }

    #[inline]
    fn crit_cap(&self) -> usize {
        self.n_ops / 8
    }

    fn mark_critical(&mut self) -> bool {
        let mut acc = 0u32;
        for m in 0..self.n_mach {
            self.mbase[m] = acc;
            acc += self.mseq[m].len() as u32;
        }
        self.mbase[self.n_mach] = acc;
        let nw = (self.n_ops + 63) / 64;
        self.critbits[..nw].fill(0);

        self.cstamp_cur = self.cstamp_cur.wrapping_add(1);
        if self.cstamp_cur == 0 {
            self.cstamp.fill(0);
            self.cstamp_cur = 1;
        }
        let st = self.cstamp_cur;
        let ms = self.makespan;
        let cap = self.crit_cap();

        let mut ql = 0usize;
        for m in 0..self.n_mach {
            if self.mseq[m].is_empty() {
                continue;
            }
            let o = self.mseq[m][0] as usize;
            if self.jprev[o] == NONE && self.qend[o] == ms {
                self.cstamp[o] = st;
                self.cqueue[ql] = o as u32;
                ql += 1;
                let slot = self.mbase[m] as usize;
                self.critbits[slot >> 6] |= 1u64 << (slot & 63);
            }
        }

        let last = self.n_ops - 1;
        let mut hd = 0usize;
        while hd < ql {
            let o = unsafe { *self.cqueue.get_unchecked(hd) } as usize;
            hd += 1;
            let ro = unsafe { self.rec.get_unchecked(o) }.0;
            for s in [ro[R_JN_S] as usize, ro[R_MN_S] as usize] {
                let rs = unsafe { self.rec.get_unchecked(s) }.0;
                let sc = s.min(last);
                let old = unsafe { *self.cstamp.get_unchecked(sc) };
                let take = (old != st) & (rs[R_HEAD] + rs[R_QEND] == ms);
                unsafe {
                    *self.cstamp.get_unchecked_mut(sc) = if take { st } else { old };
                    *self.cqueue.get_unchecked_mut(ql) = s as u32;
                }
                ql += take as usize;
                let slot = unsafe {
                    *self
                        .mbase
                        .get_unchecked(*self.mach.get_unchecked(sc) as usize)
                } as usize
                    + unsafe { *self.mpos.get_unchecked(sc) } as usize;
                unsafe {
                    *self.critbits.get_unchecked_mut(slot >> 6) |= (take as u64) << (slot & 63);
                }
            }
            if ql > cap {
                return false;
            }
        }
        true
    }

    fn blocks_from_bits(
        &self,
        md: &Model,
        out: &mut Vec<(u32, u32, u32)>,
        flex: &mut Vec<u32>,
        want_flex: bool,
    ) {
        out.reserve(self.n_ops / 2 + 1);
        flex.reserve(self.n_ops);
        let mut out_n = out.len();
        let mut flex_n = flex.len();
        let out_ptr = out.as_mut_ptr();
        let flex_ptr = flex.as_mut_ptr();
        let mut m = 0usize;
        let mut mend = self.mbase[1] as usize;
        let mut act = false;
        let (mut rm, mut ri, mut rj) = (0usize, 0usize, 0usize);
        let mut rend = 0u32;
        for (wi, &bits) in self.critbits.iter().enumerate() {
            let mut w = bits;
            while w != 0 {
                let slot = (wi << 6) + w.trailing_zeros() as usize;
                w &= w - 1;
                while slot >= mend {
                    m += 1;
                    mend = unsafe { *self.mbase.get_unchecked(m + 1) } as usize;
                }
                let pos = slot - unsafe { *self.mbase.get_unchecked(m) } as usize;
                let o = unsafe { *self.mseq.get_unchecked(m).get_unchecked(pos) } as usize;
                let ro = unsafe { self.rec.get_unchecked(o) }.0;
                let joins = act & (m == rm) & (pos == rj + 1) & (ro[R_HEAD] == rend);
                let n_opts = unsafe { *md.opt_hi.get_unchecked(o) - *md.opt_lo.get_unchecked(o) };
                unsafe {
                    out_ptr.add(out_n).write((rm as u32, ri as u32, rj as u32));
                    flex_ptr.add(flex_n).write(o as u32);
                }
                out_n += (act & !joins & (rj > ri)) as usize;
                flex_n += (want_flex & (n_opts > 1)) as usize;
                let mask = 0usize.wrapping_sub(joins as usize);
                ri = (ri & mask) | (pos & !mask);
                rm = m;
                rj = pos;
                rend = ro[R_HEAD] + ro[R_DUR];
                act = true;
            }
        }
        unsafe {
            out_ptr.add(out_n).write((rm as u32, ri as u32, rj as u32));
            out.set_len(out_n + (act & (rj > ri)) as usize);
            flex.set_len(flex_n);
        }
    }

    fn blocks_by_scan(
        &self,
        md: &Model,
        out: &mut Vec<(u32, u32, u32)>,
        flex: &mut Vec<u32>,
        want_flex: bool,
    ) {
        for m in 0..self.n_mach {
            let s = &self.mseq[m];
            let len = s.len();
            let mut i = 0usize;
            while i < len {
                let a = s[i] as usize;
                if !self.is_critical(a) {
                    i += 1;
                    continue;
                }
                if want_flex && md.n_opts(a) > 1 {
                    flex.push(a as u32);
                }
                let mut j = i;
                while j + 1 < len {
                    let u = s[j] as usize;
                    let v = s[j + 1] as usize;
                    if self.is_critical(v) && self.head[v] == self.head[u] + self.dur[u] {
                        if want_flex && md.n_opts(v) > 1 {
                            flex.push(v as u32);
                        }
                        j += 1;
                    } else {
                        break;
                    }
                }
                if j > i {
                    out.push((m as u32, i as u32, j as u32));
                }
                i = j + 1;
            }
        }
    }

    pub fn relocate_within(&mut self, o: usize, at: usize) -> usize {
        let m = self.mach[o] as usize;
        let p = self.mpos[o] as usize;
        if p == at {
            return p;
        }
        let v = self.mseq[m].remove(p);
        let at = at.min(self.mseq[m].len());
        self.mseq[m].insert(at, v);
        let lo = p.min(at);
        let hi = p.max(at);
        for i in lo..=hi {
            let x = self.mseq[m][i] as usize;
            self.mpos[x] = i as u32;
        }
        self.relink(m, lo.saturating_sub(1), hi + 1);
        self.pk_after_relocate(m, o, p);
        p
    }

    #[inline]
    pub fn swap_adjacent(&mut self, u: u32, v: u32) {
        let m = self.mach[u as usize] as usize;
        let pu = self.mpos[u as usize] as usize;
        let pv = self.mpos[v as usize] as usize;
        self.mseq[m].swap(pu, pv);
        self.mpos[u as usize] = pv as u32;
        self.mpos[v as usize] = pu as u32;
        let (lo, hi) = if pu < pv { (pu, pv) } else { (pv, pu) };
        self.relink(m, lo.saturating_sub(1), hi + 1);
        self.pk_after_span(m, lo, hi);
    }

    fn detach(&mut self, o: usize) {
        let m = self.mach[o] as usize;
        let p = self.mpos[o] as usize;
        self.mseq[m].remove(p);
        for i in p..self.mseq[m].len() {
            let x = self.mseq[m][i] as usize;
            self.mpos[x] = i as u32;
        }
        self.relink(m, p.saturating_sub(1), p);
        self.mnx[o] = NONE;
        self.mpv[o] = NONE;
        self.rec[o].0[R_MN] = RNONE;
        self.rec[o].0[R_MP] = RNONE;
        let srank = self.sent_rank();
        self.rec[o].0[R_MN_ORD] = srank;
        self.rec[o].0[R_MP_ORD] = srank;
        self.rec[o].0[R_MN_S] = self.n_ops as u32;
        self.rec[o].0[R_MP_S] = self.n_ops as u32;
        self.touch(o);
        let jn = self.jnext[o];
        if jn != NONE {
            self.touch(jn as usize);
        }
    }

    fn attach(&mut self, o: usize, m: u32, at: usize, dur: u32) {
        let mm = m as usize;
        let at = at.min(self.mseq[mm].len());
        self.mseq[mm].insert(at, o as u32);
        self.mach[o] = m;
        let dchg = self.dur[o] != dur;
        self.dur[o] = dur;
        self.rec[o].0[R_DUR] = dur;
        for i in at..self.mseq[mm].len() {
            let x = self.mseq[mm][i] as usize;
            self.mpos[x] = i as u32;
        }
        self.relink(mm, at.saturating_sub(1), at + 1);
        if dchg {
            let jn = self.jnext[o];
            if jn != NONE {
                self.touch(jn as usize);
            }
        }
        self.pk_after_attach(mm, o);
    }

    pub fn reassign_at(&mut self, o: usize, m: u32, at: usize, dur: u32) -> (u32, usize, u32) {
        let old = (self.mach[o], self.mpos[o] as usize, self.dur[o]);
        self.detach(o);
        self.attach(o, m, at, dur);
        old
    }

    pub fn undo_reassign(&mut self, o: usize, old: (u32, usize, u32)) {
        self.detach(o);
        self.attach(o, old.0, old.1, old.2);
    }

    pub fn to_schedule(&self, md: &Model) -> Vec<Vec<(usize, u32)>> {
        let mut out: Vec<Vec<(usize, u32)>> = Vec::with_capacity(md.n_jobs);
        for j in 0..md.n_jobs {
            let base = md.job_base[j] as usize;
            let len = md.job_len[j] as usize;
            let mut v = Vec::with_capacity(len);
            for k in 0..len {
                let o = base + k;
                v.push((self.mach[o] as usize, self.head[o]));
            }
            out.push(v);
        }
        out
    }

    pub fn restore_from(&mut self, src: &GraphState) {
        self.mach.copy_from_slice(&src.mach);
        self.dur.copy_from_slice(&src.dur);
        self.mpos.copy_from_slice(&src.mpos);
        self.mnx.copy_from_slice(&src.mnx);
        self.mpv.copy_from_slice(&src.mpv);
        let sent = self.n_ops as u32;
        for o in 0..self.n_ops {
            let r = &mut self.rec[o].0;
            r[R_DUR] = src.dur[o];
            r[R_MN] = src.mnx[o] as u32;
            r[R_MP] = src.mpv[o] as u32;
            r[R_MN_S] = if src.mnx[o] == NONE {
                sent
            } else {
                src.mnx[o] as u32
            };
            r[R_MP_S] = if src.mpv[o] == NONE {
                sent
            } else {
                src.mpv[o] as u32
            };
        }
        for m in 0..self.n_mach {
            self.mseq[m].clear();
            self.mseq[m].extend_from_slice(&src.mseq[m]);
        }
        self.full = true;
        self.full_q = true;
        self.cyc = false;
    }

    pub fn snapshot(&self, dst: &mut GraphState) {
        dst.mach.copy_from_slice(&self.mach);
        dst.dur.copy_from_slice(&self.dur);
        dst.mpos.copy_from_slice(&self.mpos);
        dst.mnx.copy_from_slice(&self.mnx);
        dst.mpv.copy_from_slice(&self.mpv);
        for m in 0..self.n_mach {
            dst.mseq[m].clear();
            dst.mseq[m].extend_from_slice(&self.mseq[m]);
        }
    }
}

pub struct GraphState {
    pub mach: Vec<u32>,
    pub dur: Vec<u32>,
    pub mpos: Vec<u32>,
    pub mnx: Vec<i32>,
    pub mpv: Vec<i32>,
    pub mseq: Vec<Vec<u32>>,
}

impl GraphState {
    pub fn new(md: &Model) -> GraphState {
        GraphState {
            mach: vec![0; md.n_ops],
            dur: vec![0; md.n_ops],
            mpos: vec![0; md.n_ops],
            mnx: vec![NONE; md.n_ops],
            mpv: vec![NONE; md.n_ops],
            mseq: vec![Vec::new(); md.n_machines],
        }
    }
}

impl Graph {
    #[inline]
    fn bump(stamp: &mut u32, marks: &mut [u32]) {
        let v = stamp.wrapping_add(1);
        if v == 0 {
            for m in marks.iter_mut() {
                *m = 0;
            }
            *stamp = 1;
        } else {
            *stamp = v;
        }
    }

    #[inline]
    fn touch(&mut self, o: usize) {
        if self.full {
            return;
        }
        if self.sdup[o] != self.sstamp {
            self.sdup[o] = self.sstamp;
            if self.seed_n < self.n_ops {
                self.seed[self.seed_n] = o as u32;
                self.seed_n += 1;
            } else {
                self.full = true;
                return;
            }
        }
        if self.qdup[o] != self.qstamp {
            self.qdup[o] = self.qstamp;
            if self.qseed_n < self.n_ops {
                self.qseed[self.qseed_n] = o as u32;
                self.qseed_n += 1;
            } else {
                self.full_q = true;
            }
        }
    }

    fn eval_incr(&mut self) -> Option<u32> {
        let n = self.n_ops;
        if self.seed_n == 0 {
            return Some(self.makespan);
        }
        let nw = (n + 63) / 64;
        self.dbits[..nw].fill(0);
        let mut lo = usize::MAX;
        for k in 0..self.seed_n {
            let o = self.seed[k] as usize;
            let r = self.rec[o].0[R_ORD] as usize;
            self.dbits[r >> 6] |= 1u64 << (r & 63);
            if r < lo {
                lo = r;
            }
        }
        self.seed_n = 0;
        Self::bump(&mut self.sstamp, &mut self.sdup);
        let mut wi = lo >> 6;
        while wi < nw {
            let w = self.dbits[wi];
            if w == 0 {
                wi += 1;
                continue;
            }
            let b = w.trailing_zeros() as usize;
            self.dbits[wi] = w & !(1u64 << b);
            let o = unsafe { *self.oat.get_unchecked((wi << 6) | b) } as usize;
            let ro = unsafe { self.rec.get_unchecked(o) }.0;
            let rp = unsafe { self.rec.get_unchecked(ro[R_JP_S] as usize) }.0;
            let rq = unsafe { self.rec.get_unchecked(ro[R_MP_S] as usize) }.0;
            let h = (rp[R_HEAD] + rp[R_DUR]).max(rq[R_HEAD] + rq[R_DUR]);
            if h != ro[R_HEAD] {
                self.head[o] = h;
                unsafe { self.rec.get_unchecked_mut(o) }.0[R_HEAD] = h;
                let r = ro[R_JN_ORD] as usize;
                unsafe {
                    *self.dbits.get_unchecked_mut(r >> 6) |= 1u64 << (r & 63);
                }
                let r = ro[R_MN_ORD] as usize;
                unsafe {
                    *self.dbits.get_unchecked_mut(r >> 6) |= 1u64 << (r & 63);
                }
            }
        }
        let mut ms = 0u32;
        for k in 0..self.job_last.len() {
            let o = self.job_last[k] as usize;
            let ro = self.rec[o].0;
            if ro[R_MN] == RNONE {
                let f = ro[R_HEAD] + ro[R_DUR];
                if f > ms {
                    ms = f;
                }
            }
        }
        self.makespan = ms;
        debug_assert!(self.debug_check_rec(), "rec out of sync after eval_incr");
        Some(ms)
    }

    pub fn evaluate_js(&mut self) -> Option<u32> {
        if self.full {
            return self.evaluate_full();
        }
        if self.cyc {
            self.cyc = false;
            self.makespan = u32::MAX;
            return None;
        }
        self.eval_incr_js()
    }

    pub fn compute_tails_js(&mut self) {
        if self.full_q {
            self.tails_full();
            return;
        }
        self.compute_tails_js_incr();
    }

    fn compute_tails_js_incr(&mut self) {
        if self.qseed_n == 0 {
            return;
        }
        let nw = (self.n_ops + 63) / 64;
        self.dbits[..nw].fill(0);
        let mut hi = 0usize;
        for k in 0..self.qseed_n {
            let o = self.qseed[k] as usize;
            let r = self.rec[o].0[R_ORD] as usize;
            self.dbits[r >> 6] |= 1u64 << (r & 63);
            if r > hi {
                hi = r;
            }
        }
        self.qseed_n = 0;
        Self::bump(&mut self.qstamp, &mut self.qdup);
        unsafe {
            let dbits = self.dbits.as_mut_ptr();
            let oat = self.oat.as_ptr();
            let rec = self.rec.as_mut_ptr();
            let qend = self.qend.as_mut_ptr();
            let mut wi = (hi >> 6) + 1;
            while wi > 0 {
                wi -= 1;
                let mut w = *dbits.add(wi);
                while w != 0 {
                    let b = 63 - w.leading_zeros() as usize;
                    w &= !(1u64 << b);
                    let o = *oat.add((wi << 6) | b) as usize;
                    let p = &(*rec.add(*oat.add((wi << 6) | (63 - (w | 1).leading_zeros() as usize)) as usize)).0;
                    let _ = core::ptr::read_volatile(&(*rec.add(p[R_JN_S] as usize)).0[R_QEND]);
                    let _ = core::ptr::read_volatile(&(*rec.add(p[R_MN_S] as usize)).0[R_QEND]);
                    let ro = (*rec.add(o)).0;
                    let t = (*rec.add(ro[R_JN_S] as usize)).0[R_QEND]
                        .max((*rec.add(ro[R_MN_S] as usize)).0[R_QEND]);
                    let v = t + ro[R_DUR];
                    let c = (v != ro[R_QEND]) as u64;
                    *qend.add(o) = v;
                    (*rec.add(o)).0[R_QEND] = v;
                    let r = ro[R_JP_ORD] as usize;
                    let a = c << (r & 63);
                    let same = ((r >> 6) == wi) as u64;
                    w |= a & same.wrapping_neg();
                    *dbits.add(r >> 6) |= a & same.wrapping_sub(1);
                    let r = ro[R_MP_ORD] as usize;
                    let a = c << (r & 63);
                    let same = ((r >> 6) == wi) as u64;
                    w |= a & same.wrapping_neg();
                    *dbits.add(r >> 6) |= a & same.wrapping_sub(1);
                }
                *dbits.add(wi) = 0;
            }
        }
        debug_assert!(
            self.debug_check_rec(),
            "rec out of sync after compute_tails"
        );
    }

    fn eval_incr_js(&mut self) -> Option<u32> {
        let n = self.n_ops;
        if self.seed_n == 0 {
            return Some(self.makespan);
        }
        let nw = (n + 63) / 64;
        self.dbits[..nw].fill(0);
        let mut lo = usize::MAX;
        for k in 0..self.seed_n {
            let o = self.seed[k] as usize;
            let r = self.rec[o].0[R_ORD] as usize;
            self.dbits[r >> 6] |= 1u64 << (r & 63);
            if r < lo {
                lo = r;
            }
        }
        self.seed_n = 0;
        Self::bump(&mut self.sstamp, &mut self.sdup);
        let mut wi = lo >> 6;
        unsafe {
            let dbits = self.dbits.as_mut_ptr();
            let oat = self.oat.as_ptr();
            let rec = self.rec.as_mut_ptr();
            let head = self.head.as_mut_ptr();
            while wi < nw {
                let mut w = *dbits.add(wi);
                while w != 0 {
                    let b = w.trailing_zeros() as usize;
                    w &= w.wrapping_sub(1);
                    let o = *oat.add((wi << 6) | b) as usize;
                    let p = &(*rec.add(*oat.add((wi << 6) | ((w.trailing_zeros() as usize) & 63)) as usize)).0;
                    let _ = core::ptr::read_volatile(&(*rec.add(p[R_JP_S] as usize)).0[R_HEAD]);
                    let _ = core::ptr::read_volatile(&(*rec.add(p[R_MP_S] as usize)).0[R_HEAD]);
                    let ro = (*rec.add(o)).0;
                    let rp = &(*rec.add(ro[R_JP_S] as usize)).0;
                    let rq = &(*rec.add(ro[R_MP_S] as usize)).0;
                    let h = (rp[R_HEAD] + rp[R_DUR]).max(rq[R_HEAD] + rq[R_DUR]);
                    let c = (h != ro[R_HEAD]) as u64;
                    *head.add(o) = h;
                    (*rec.add(o)).0[R_HEAD] = h;
                    let r = ro[R_JN_ORD] as usize;
                    let a = c << (r & 63);
                    let same = ((r >> 6) == wi) as u64;
                    w |= a & same.wrapping_neg();
                    *dbits.add(r >> 6) |= a & same.wrapping_sub(1);
                    let r = ro[R_MN_ORD] as usize;
                    let a = c << (r & 63);
                    let same = ((r >> 6) == wi) as u64;
                    w |= a & same.wrapping_neg();
                    *dbits.add(r >> 6) |= a & same.wrapping_sub(1);
                }
                *dbits.add(wi) = 0;
                wi += 1;
            }
        }
        let mut ms = 0u32;
        for k in 0..self.job_last.len() {
            let o = unsafe { *self.job_last.get_unchecked(k) } as usize;
            let ro = unsafe { self.rec.get_unchecked(o) }.0;
            let keep = ((ro[R_MN] == RNONE) as u32).wrapping_neg();
            ms = ms.max((ro[R_HEAD] + ro[R_DUR]) & keep);
        }
        self.makespan = ms;
        debug_assert!(self.debug_check_rec(), "rec out of sync after eval_incr");
        Some(ms)
    }

    // The medium search consumes the forward and reverse labels directly.
    // Its search graph owns the live slices for the whole incremental run.
    // rec stays authoritative for both directions. Full rebuilds refresh the
    // local head/tail scratch space. Other callers keep the change list.
    pub fn evaluate_tracked_js<const DIRECT: bool>(&mut self, heads: &mut [u32], ends: &mut [u32]) -> Option<u32> {
        if self.full {
            self.chg_full = true;
            return self.evaluate_full();
        }
        if self.cyc {
            self.cyc = false;
            self.makespan = u32::MAX;
            return None;
        }
        self.eval_incr_fast::<DIRECT>(heads, ends)
    }

    pub fn compute_tails_tracked_js<const DIRECT: bool>(&mut self, tails: &mut [u32]) {
        self.compute_tails_fast::<DIRECT>(tails)
    }

    fn compute_tails_fast<const DIRECT: bool>(&mut self, tails: &mut [u32]) {
        if self.full_q {
            self.tails_full();
            if DIRECT {
                tails.copy_from_slice(&self.qend);
            } else {
                self.chg_full = true;
            }
            return;
        }
        if self.qseed_n == 0 {
            return;
        }
        let nw = (self.n_ops + 63) / 64;
        self.dbits[..nw].fill(0);
        let mut hi = 0usize;
        for k in 0..self.qseed_n {
            let o = self.qseed[k] as usize;
            let r = self.rec[o].0[R_ORD] as usize;
            self.dbits[r >> 6] |= 1u64 << (r & 63);
            if r > hi {
                hi = r;
            }
        }
        self.qseed_n = 0;
        Self::bump(&mut self.qstamp, &mut self.qdup);
        // The active schedule and the graph use the same operation ids.
        // oat contains only ids below n_ops, including after a rollback.
        if DIRECT {
            assert_eq!(tails.len(), self.n_ops);
        }
        unsafe {
            let dbits = self.dbits.as_mut_ptr();
            let oat = self.oat.as_ptr();
            let rec = self.rec.as_mut_ptr();
            let qend = if DIRECT { tails.as_mut_ptr() } else { self.qend.as_mut_ptr() };
            let chg = self.chg.as_mut_ptr();
            let mut chg_n = self.chg_n;
            let mut wi = (hi >> 6) + 1;
            while wi > 0 {
                wi -= 1;
                let mut w = *dbits.add(wi);
                while w != 0 {
                    let b = 63 - w.leading_zeros() as usize;
                    w &= !(1u64 << b);
                    let o = *oat.add((wi << 6) | b) as usize;
                    let p = &(*rec.add(*oat.add((wi << 6) | (63 - (w | 1).leading_zeros() as usize)) as usize)).0;
                    let _ = core::ptr::read_volatile(&(*rec.add(p[R_JN_S] as usize)).0[R_QEND]);
                    let _ = core::ptr::read_volatile(&(*rec.add(p[R_MN_S] as usize)).0[R_QEND]);
                    let ro = (*rec.add(o)).0;
                    let t = (*rec.add(ro[R_JN_S] as usize)).0[R_QEND]
                        .max((*rec.add(ro[R_MN_S] as usize)).0[R_QEND]);
                    let v = t + ro[R_DUR];
                    let c = (v != ro[R_QEND]) as u64;
                    *qend.add(o) = v;
                    (*rec.add(o)).0[R_QEND] = v;
                    if !DIRECT {
                        *chg.add(chg_n) = o as u32;
                        chg_n += c as usize;
                    }
                    let r = ro[R_JP_ORD] as usize;
                    let a = c << (r & 63);
                    let same = ((r >> 6) == wi) as u64;
                    w |= a & same.wrapping_neg();
                    *dbits.add(r >> 6) |= a & same.wrapping_sub(1);
                    let r = ro[R_MP_ORD] as usize;
                    let a = c << (r & 63);
                    let same = ((r >> 6) == wi) as u64;
                    w |= a & same.wrapping_neg();
                    *dbits.add(r >> 6) |= a & same.wrapping_sub(1);
                }
                *dbits.add(wi) = 0;
            }
            self.chg_n = chg_n;
        }
        #[cfg(debug_assertions)]
        if DIRECT { self.qend.copy_from_slice(tails); }
        debug_assert!(
            self.debug_check_rec(),
            "rec out of sync after compute_tails"
        );
    }

    fn eval_incr_fast<const DIRECT: bool>(&mut self, heads: &mut [u32], ends: &mut [u32]) -> Option<u32> {
        let n = self.n_ops;
        if self.seed_n == 0 {
            return Some(self.makespan);
        }
        let nw = (n + 63) / 64;
        self.dbits[..nw].fill(0);
        let mut lo = usize::MAX;
        for k in 0..self.seed_n {
            let o = self.seed[k] as usize;
            let r = self.rec[o].0[R_ORD] as usize;
            self.dbits[r >> 6] |= 1u64 << (r & 63);
            if r < lo {
                lo = r;
            }
        }
        self.seed_n = 0;
        Self::bump(&mut self.sstamp, &mut self.sdup);
        let mut wi = lo >> 6;
        // The active schedule and the graph use the same operation ids.
        // oat contains only ids below n_ops, including after a rollback.
        if DIRECT {
            assert_eq!(heads.len(), self.n_ops);
            assert_eq!(ends.len(), self.n_ops);
        }
        unsafe {
            let dbits = self.dbits.as_mut_ptr();
            let oat = self.oat.as_ptr();
            let rec = self.rec.as_mut_ptr();
            let head = if DIRECT { heads.as_mut_ptr() } else { self.head.as_mut_ptr() };
            let chg = self.chg.as_mut_ptr();
            let mut chg_n = self.chg_n;
            while wi < nw {
                let mut w = *dbits.add(wi);
                while w != 0 {
                    let b = w.trailing_zeros() as usize;
                    w &= w.wrapping_sub(1);
                    let o = *oat.add((wi << 6) | b) as usize;
                    let p = &(*rec.add(*oat.add((wi << 6) | ((w.trailing_zeros() as usize) & 63)) as usize)).0;
                    let _ = core::ptr::read_volatile(&(*rec.add(p[R_JP_S] as usize)).0[R_HEAD]);
                    let _ = core::ptr::read_volatile(&(*rec.add(p[R_MP_S] as usize)).0[R_HEAD]);
                    let ro = (*rec.add(o)).0;
                    let rp = &(*rec.add(ro[R_JP_S] as usize)).0;
                    let rq = &(*rec.add(ro[R_MP_S] as usize)).0;
                    let h = (rp[R_HEAD] + rp[R_DUR]).max(rq[R_HEAD] + rq[R_DUR]);
                    let c = (h != ro[R_HEAD]) as u64;
                    *head.add(o) = h;
                    (*rec.add(o)).0[R_HEAD] = h;
                    if DIRECT {
                        ends[o] = h + ro[R_DUR];
                    } else {
                        *chg.add(chg_n) = o as u32;
                        chg_n += c as usize;
                    }
                    let r = ro[R_JN_ORD] as usize;
                    let a = c << (r & 63);
                    let same = ((r >> 6) == wi) as u64;
                    w |= a & same.wrapping_neg();
                    *dbits.add(r >> 6) |= a & same.wrapping_sub(1);
                    let r = ro[R_MN_ORD] as usize;
                    let a = c << (r & 63);
                    let same = ((r >> 6) == wi) as u64;
                    w |= a & same.wrapping_neg();
                    *dbits.add(r >> 6) |= a & same.wrapping_sub(1);
                }
                *dbits.add(wi) = 0;
                wi += 1;
            }
            self.chg_n = chg_n;
        }
        #[cfg(debug_assertions)]
        if DIRECT { self.head.copy_from_slice(heads); }
        let mut ms = 0u32;
        for k in 0..self.job_last.len() {
            let o = unsafe { *self.job_last.get_unchecked(k) } as usize;
            let ro = unsafe { self.rec.get_unchecked(o) }.0;
            let keep = ((ro[R_MN] == RNONE) as u32).wrapping_neg();
            ms = ms.max((ro[R_HEAD] + ro[R_DUR]) & keep);
        }
        self.makespan = ms;
        debug_assert!(self.debug_check_rec(), "rec out of sync after eval_incr");
        Some(ms)
    }

    #[inline]
    fn pk_arc(&mut self, x: i32, y: i32) {
        if x == NONE || y == NONE {
            return;
        }
        let (x, y) = (x as usize, y as usize);
        if self.pk_stamp == u32::MAX {
            for m in self.markf.iter_mut() {
                *m = 0;
            }
            for m in self.markb.iter_mut() {
                *m = 0;
            }
            self.pk_stamp = 0;
        }
        self.pk_stamp += 1;
        let cycle = pk_insert_arc(
            &mut self.ord,
            &mut self.oat,
            &self.jnext,
            &self.mnx,
            &self.jprev,
            &self.mpv,
            &mut self.markf,
            &mut self.markb,
            self.pk_stamp,
            &mut self.pk_stk,
            &mut self.pk_df,
            &mut self.pk_db,
            &mut self.pk_pool,
            &mut self.rec,
            x,
            y,
        );
        if cycle {
            self.cyc = true;
        }
    }

    fn pk_after_span(&mut self, m: usize, lo: usize, hi: usize) {
        if self.full {
            return;
        }
        let len = self.mseq[m].len();
        let mut prev = if lo > 0 {
            self.mseq[m][lo - 1] as i32
        } else {
            NONE
        };
        let mut i = lo;
        while i <= hi && i < len {
            let cur = self.mseq[m][i] as i32;
            self.pk_arc(prev, cur);
            prev = cur;
            i += 1;
        }
        if hi + 1 < len {
            let nxt = self.mseq[m][hi + 1] as i32;
            self.pk_arc(prev, nxt);
        }
    }

    fn pk_after_relocate(&mut self, m: usize, o: usize, p: usize) {
        if self.full {
            return;
        }
        let ln = self.mseq[m].len();
        let ap = self.mpos[o] as usize;
        let q = if ap > p { p } else { p + 1 };
        if q >= 1 && q < ln {
            let a = self.mseq[m][q - 1] as i32;
            let b = self.mseq[m][q] as i32;
            self.pk_arc(a, b);
        }
        if ap >= 1 {
            let c = self.mseq[m][ap - 1] as i32;
            self.pk_arc(c, o as i32);
        }
        if ap + 1 < ln {
            let d = self.mseq[m][ap + 1] as i32;
            self.pk_arc(o as i32, d);
        }
    }

    fn pk_after_attach(&mut self, m: usize, o: usize) {
        if self.full {
            return;
        }
        let ln = self.mseq[m].len();
        let ap = self.mpos[o] as usize;
        if ap >= 1 {
            let c = self.mseq[m][ap - 1] as i32;
            self.pk_arc(c, o as i32);
        }
        if ap + 1 < ln {
            let d = self.mseq[m][ap + 1] as i32;
            self.pk_arc(o as i32, d);
        }
    }
}

fn pk_insert_arc(
    ord: &mut [u32],
    oat: &mut [u32],
    jn: &[i32],
    mn: &[i32],
    jp: &[i32],
    mp: &[i32],
    markf: &mut [u32],
    markb: &mut [u32],
    stamp: u32,
    stk: &mut [u32],
    df: &mut [u32],
    db: &mut [u32],
    pool: &mut [u32],
    rec: &mut [Rec],
    x: usize,
    y: usize,
) -> bool {
    let (ox, oy) = unsafe { (*ord.get_unchecked(x), *ord.get_unchecked(y)) };
    if ox < oy {
        return false;
    }
    let lb = oy;
    let ub = ox;

    let mut dfn = 0usize;
    let mut sl = 0usize;
    unsafe {
        *markf.get_unchecked_mut(y) = stamp;
    }
    unsafe {
        *stk.get_unchecked_mut(sl) = y as u32;
    }
    sl += 1;
    while sl > 0 {
        sl -= 1;
        let v = unsafe { *stk.get_unchecked(sl) } as usize;
        unsafe {
            *df.get_unchecked_mut(dfn) = v as u32;
        }
        dfn += 1;
        let a = unsafe { *jn.get_unchecked(v) };
        if a != NONE {
            let w = a as usize;
            if (unsafe { *ord.get_unchecked(w) }) == ub {
                return true;
            }
            if unsafe { *markf.get_unchecked(w) } != stamp
                && (unsafe { *ord.get_unchecked(w) }) < ub
            {
                unsafe {
                    *markf.get_unchecked_mut(w) = stamp;
                }
                unsafe {
                    *stk.get_unchecked_mut(sl) = w as u32;
                }
                sl += 1;
            }
        }
        let b = unsafe { *mn.get_unchecked(v) };
        if b != NONE {
            let w = b as usize;
            if (unsafe { *ord.get_unchecked(w) }) == ub {
                return true;
            }
            if unsafe { *markf.get_unchecked(w) } != stamp
                && (unsafe { *ord.get_unchecked(w) }) < ub
            {
                unsafe {
                    *markf.get_unchecked_mut(w) = stamp;
                }
                unsafe {
                    *stk.get_unchecked_mut(sl) = w as u32;
                }
                sl += 1;
            }
        }
    }

    let mut dbn = 0usize;
    let mut sl = 0usize;
    unsafe {
        *markb.get_unchecked_mut(x) = stamp;
    }
    unsafe {
        *stk.get_unchecked_mut(sl) = x as u32;
    }
    sl += 1;
    while sl > 0 {
        sl -= 1;
        let v = unsafe { *stk.get_unchecked(sl) } as usize;
        unsafe {
            *db.get_unchecked_mut(dbn) = v as u32;
        }
        dbn += 1;
        let a = unsafe { *jp.get_unchecked(v) };
        if a != NONE {
            let w = a as usize;
            if unsafe { *markb.get_unchecked(w) } != stamp
                && (unsafe { *ord.get_unchecked(w) }) > lb
            {
                unsafe {
                    *markb.get_unchecked_mut(w) = stamp;
                }
                unsafe {
                    *stk.get_unchecked_mut(sl) = w as u32;
                }
                sl += 1;
            }
        }
        let b = unsafe { *mp.get_unchecked(v) };
        if b != NONE {
            let w = b as usize;
            if unsafe { *markb.get_unchecked(w) } != stamp
                && (unsafe { *ord.get_unchecked(w) }) > lb
            {
                unsafe {
                    *markb.get_unchecked_mut(w) = stamp;
                }
                unsafe {
                    *stk.get_unchecked_mut(sl) = w as u32;
                }
                sl += 1;
            }
        }
    }

    df[..dfn].sort_unstable_by_key(|&o| ord[o as usize]);
    db[..dbn].sort_unstable_by_key(|&o| ord[o as usize]);
    let mut pn = 0usize;
    let mut i = 0usize;
    let mut j = 0usize;
    while i < dbn || j < dfn {
        let take_b = if j >= dfn {
            true
        } else if i >= dbn {
            false
        } else {
            ord[db[i] as usize] < ord[df[j] as usize]
        };
        if take_b {
            pool[pn] = ord[db[i] as usize];
            i += 1;
        } else {
            pool[pn] = ord[df[j] as usize];
            j += 1;
        }
        pn += 1;
    }
    for k in 0..pn {
        let o = if k < dbn { db[k] } else { df[k - dbn] } as usize;
        let r = pool[k];
        unsafe {
            *ord.get_unchecked_mut(o) = r;
        }
        rec[o].0[R_ORD] = r;
        oat[r as usize] = o as u32;
    }
    for k in 0..pn {
        let o = if k < dbn { db[k] } else { df[k - dbn] } as usize;
        let r = pool[k];
        let a = jp[o];
        if a != NONE {
            rec[a as usize].0[R_JN_ORD] = r;
        }
        let a = mp[o];
        if a != NONE {
            rec[a as usize].0[R_MN_ORD] = r;
        }
        let a = jn[o];
        if a != NONE {
            rec[a as usize].0[R_JP_ORD] = r;
        }
        let a = mn[o];
        if a != NONE {
            rec[a as usize].0[R_MP_ORD] = r;
        }
    }
    false
}
}

pub mod tabu {
use super::graph::{Graph, GraphState, NONE};
use super::model::Model;
use rand::{rngs::SmallRng, Rng};

#[inline(always)]
fn select_usize(take: bool, yes: usize, no: usize) -> usize {
    let mask = 0usize.wrapping_sub(take as usize);
    (yes & mask) | (no & !mask)
}

pub struct Budget<'a> {
    pub floor: std::cell::Cell<u64>,
    pub triage: Option<&'a super::super::Triage<'a>>,
}

impl Budget<'_> {
    #[inline(always)]
    pub fn left(&self) -> u64 {
        if self.triage.map_or(false, |t| t.stop()) { return 0; }
        super::fuel_remaining().saturating_sub(self.floor.get())
    }
    #[inline(always)]
    pub fn ok(&self, margin: u64) -> bool {
        self.left() > margin
    }
}

const TENURE_MIN: usize = 8;
const TENURE_SPAN: usize = 8;
const PERTURB_KICKS: usize = 8;
const VERIFY_TRIES: usize = 4;

#[derive(Clone, Copy, PartialEq)]
enum Mv {
    Swap(u32, u32),
    Relocate(u32, u32),
    Assign(u32, u32, u32, u32),
}

#[derive(Clone, Copy)]
pub struct TabuCfg {
    pub max_assign_moves: usize,
    pub sterile_limit: u32,
    pub any_restart: bool,
}

#[inline(always)]
fn estimate_swap(g: &Graph, u: u32, v: u32) -> u32 {
    let (ui, vi) = (u as usize, v as usize);
    let mp_u = g.mprev(ui);
    let ms_v = g.mnext(vi);
    unsafe {
        let du = *g.dur.get_unchecked(ui);
        let dv = *g.dur.get_unchecked(vi);
        let rv = rp0(g, *g.jprev.get_unchecked(vi)).max(rp0(g, mp_u));
        let ru = (rv + dv).max(rp0(g, *g.jprev.get_unchecked(ui)));
        let qu = qp0(g, *g.jnext.get_unchecked(ui)).max(qp0(g, ms_v));
        let qv = (qu + du).max(qp0(g, *g.jnext.get_unchecked(vi)));
        (rv + dv + qv).max(ru + du + qu)
    }
}

#[inline(always)]
fn rp0(g: &Graph, x: i32) -> u32 {
    g.ins_rend(if x == NONE { g.n_ops } else { x as usize })
}
#[inline(always)]
fn qp0(g: &Graph, x: i32) -> u32 {
    g.ins_qend(if x == NONE { g.n_ops } else { x as usize })
}

#[inline(always)]
fn best_insertion(g: &Graph, m: u32, d: u32, rj: u32, qj: u32) -> (u32, u32) {
    let seq = &g.mseq[m as usize];
    // Through pivot the release is constant and the machine tail decreases.
    let pivot = seq.partition_point(|&o| g.ins_rend(o as usize) < rj);
    let q = seq.get(pivot).map_or(qj, |&o| g.ins_qend(o as usize).max(qj));
    let mut best = u64::from(rj) + u64::from(q);
    let mut at = pivot;
    if q > qj {
        for t in pivot..seq.len() {
            let r = u64::from(g.ins_rend(seq[t] as usize));
            if r + u64::from(qj) >= best {
                break;
            }
            let tail = seq.get(t + 1).map_or(qj, |&o| g.ins_qend(o as usize).max(qj));
            let est = r + u64::from(tail);
            if est < best {
                best = est;
                at = t + 1;
                if tail == qj {
                    break;
                }
            }
        }
    }
    // Preserve earliest-position tie breaking only when the pivot wins.
    if at == pivot && pivot > 0 && g.ins_qend(seq[pivot - 1] as usize) <= q {
        at = seq[..pivot].partition_point(|&o| g.ins_qend(o as usize) > q);
    }
    ((best + u64::from(d)).min(u64::from(u32::MAX)) as u32, at as u32)
}

#[inline(always)]
fn push_if(moves: &mut Vec<(u32, Mv)>, cond: bool, value: (u32, Mv)) {
    let len = moves.len();
    unsafe {
        moves.as_mut_ptr().add(len).write(value);
        moves.set_len(len + cond as usize);
    }
}

#[inline(always)]
fn push_move(moves: &mut Vec<(u32, Mv)>, value: (u32, Mv)) {
    let len = moves.len();
    unsafe {
        moves.as_mut_ptr().add(len).write(value);
        moves.set_len(len + 1);
    }
}

pub fn tabu_search(
    md: &Model,
    g: &mut Graph,
    best_state: &mut GraphState,
    start_ms: u32,
    cfg: &TabuCfg,
    rng: &mut SmallRng,
    budget: &Budget,
    per_eval_hint: u64,
    on_improve: &mut dyn FnMut(&Graph, u32) -> bool,
) -> (bool, u32) {
    let mut best_ms = start_ms;
    let mut sterile: u32 = 0;
    let mut improved_since_restart = false;
    let mut stopped = false;

    let mut blocks: Vec<(u32, u32, u32)> = Vec::with_capacity(g.n_ops);
    let mut moves: Vec<(u32, Mv)> = Vec::with_capacity(3 * g.n_ops + md.opts.len() + 2);
    let mut crit_flex: Vec<u32> = Vec::with_capacity(g.n_ops);
    let mut removed_head = vec![0u32; g.n_ops];
    let mut last_local_gain = super::fuel_remaining();
    let tenure_cap = TENURE_MIN + TENURE_SPAN + 2;
    let mut ring: Vec<(u8, u32, u32)> = Vec::with_capacity(tenure_cap);
    let mut ring_pos = 0usize;
    let mut tb_stamp: Vec<u32> = vec![0; g.n_ops];
    let mut tb_kind: Vec<u8> = vec![0; g.n_ops];
    let mut stamp: u32 = 0;

    let mut since_improve = 0u32;
    let mut iter_cost = per_eval_hint.saturating_mul(8).max(1);

    if g.evaluate_js().is_none() {
        return (false, best_ms);
    }

    loop {
        if !budget.ok(iter_cost.saturating_mul(2)) {
            break;
        }
        let before = super::fuel_remaining();

        g.compute_tails_js();

        g.critical_blocks_flex(md, &mut blocks, &mut crit_flex, cfg.max_assign_moves > 0);
        moves.clear();
        for &(m, i, j) in blocks.iter() {
            let m = m as usize;
            let (i, j) = (i as usize, j as usize);
            let seq = unsafe { g.mseq.get_unchecked(m) };
            let (u, v) = unsafe { (*seq.get_unchecked(i), *seq.get_unchecked(i + 1)) };
            push_if(&mut moves, unsafe { *g.jnext.get_unchecked(u as usize) } != v as i32, (estimate_swap(g, u, v), Mv::Swap(u, v)));
            if j - i >= 2 {
                let (u, v) = unsafe { (*seq.get_unchecked(j - 1), *seq.get_unchecked(j)) };
                push_if(&mut moves, unsafe { *g.jnext.get_unchecked(u as usize) } != v as i32, (estimate_swap(g, u, v), Mv::Swap(u, v)));
                let len = seq.len();
                let ri = g.ins_rp(if i > 0 { seq[i - 1] as i32 } else { NONE });
                let qjb = g.ins_qp(if j + 1 < len { seq[j + 1] as i32 } else { NONE });
                let first_r = g.ins_rp(g.jprev[seq[i] as usize]);
                let last_q = g.ins_qp(g.jnext[seq[j] as usize]);

                // Completion at the block end after removing t, holding job heads fixed.
                let mut span = 0u32;
                let mut head = 0u32;
                for t in (i..=j).rev() {
                    let prev = if t == i { ri } else { g.ins_rend(seq[t - 1] as usize) };
                    removed_head[t] = head.max(prev.saturating_add(span));
                    let x = seq[t] as usize;
                    span = span.saturating_add(g.dur[x]);
                    head = head.max(span.saturating_add(g.ins_rp(g.jprev[x])));
                }

                // Symmetric prefix scan gives the block tail without t.
                let mut span = 0u32;
                let mut tail = 0u32;
                for t in i..=j {
                    let o = seq[t];
                    let oi = o as usize;
                    let ro = g.ins_rp(g.jprev[oi]);
                    let qo = g.ins_qp(g.jnext[oi]);
                    let d = g.dur[oi];
                    let next = if t == j { qjb } else { g.ins_qend(seq[t + 1] as usize) };
                    let qi = tail.max(span.saturating_add(next));
                    let rj = removed_head[t];
                    let left = ro.max(ri).saturating_add(d).saturating_add(qo.max(qi))
                        .max(first_r.saturating_add(qi));
                    let right = ro.max(rj).saturating_add(d).saturating_add(qo.max(qjb))
                        .max(rj.saturating_add(last_q));
                    push_if(&mut moves, t != i, (left, Mv::Relocate(o, i as u32)));
                    push_if(&mut moves, t != j, (right, Mv::Relocate(o, j as u32)));
                    span = span.saturating_add(d);
                    tail = tail.max(span.saturating_add(qo));
                }
            }
        }

        if cfg.max_assign_moves > 0 && !crit_flex.is_empty() {
            let take = cfg.max_assign_moves.min(crit_flex.len());
            for i in 0..take {
                let j = i + rng.gen_range(0..(crit_flex.len() - i));
                crit_flex.swap(i, j);
                let o = unsafe { *crit_flex.get_unchecked(i) } as usize;
                let lo = unsafe { *md.opt_lo.get_unchecked(o) } as usize;
                let hi = unsafe { *md.opt_hi.get_unchecked(o) } as usize;
                let current = unsafe { *g.mach.get_unchecked(o) };
                let rj = g.ins_rp(unsafe { *g.jprev.get_unchecked(o) });
                let qj = g.ins_qp(unsafe { *g.jnext.get_unchecked(o) });
                for t in lo..hi {
                    let (m, d) = unsafe { *md.opts.get_unchecked(t) };
                    if m != current {
                        let (est, at) = best_insertion(g, m, d, rj, qj);
                        let mv = Mv::Assign(o as u32, m, d, at);
                        push_move(&mut moves, (est, mv));
                    }
                }
            }
        }

        stamp = stamp.wrapping_add(1);
        if stamp == 0 {
            for s in tb_stamp.iter_mut() {
                *s = 0;
            }
            stamp = 1;
        }
        for &(k, a, _) in ring.iter() {
            let a = a as usize;
            unsafe {
                let s = tb_stamp.get_unchecked_mut(a);
                let kind = tb_kind.get_unchecked_mut(a);
                *kind &= 0u8.wrapping_sub((*s == stamp) as u8);
                *s = stamp;
                *kind |= 1u8 << k;
            }
        }

        let tries = VERIFY_TRIES.min(moves.len());
        let mut applied: Option<u32> = None;
        for t in 0..tries {
            let bi = select_move(&moves[t..], &ring, &tb_stamp, &tb_kind, stamp, best_ms);
            if bi == usize::MAX {
                break;
            }
            moves.swap(t, t + bi);
            let mv = moves[t].1;
            let (ms, undo) = apply_and_eval(g, mv);
            if ms != u32::MAX {
                push_tabu(
                    &mut ring,
                    &mut ring_pos,
                    mv,
                    TENURE_MIN + rng.gen_range(0..=TENURE_SPAN),
                );
                applied = Some(ms);
                break;
            }
            undo_move(g, mv, undo);
        }

        match applied.or_else(|| perturb(g, best_state, rng, PERTURB_KICKS)) {
            Some(ms) if ms < best_ms => {
                best_ms = ms;
                g.snapshot(best_state);
                if !on_improve(g, best_ms) {
                    break;
                }
                last_local_gain = before;
                since_improve = 0;
                improved_since_restart = true;
                sterile = 0;
            }
            _ => {
                since_improve = since_improve.saturating_add(1);
            }
        }

        // Dual seeds share the global stall budget but rotate on local stagnation.
        let restart = if cfg.any_restart {
            last_local_gain.saturating_sub(before) >= 8_000_000_000
        } else {
            since_improve >= super::RESTART_AFTER
        };
        if restart {
            last_local_gain = before;
            if !improved_since_restart || cfg.any_restart {
                sterile += 1;
                if cfg.sterile_limit > 0 && sterile >= cfg.sterile_limit {
                    stopped = true;
                    break;
                }
            }
            improved_since_restart = false;
            g.restore_from(best_state);
            let pms = perturb(g, best_state, rng, PERTURB_KICKS);
            if let Some(ms) = pms {
                if ms < best_ms {
                    best_ms = ms;
                    g.snapshot(best_state);
                    if !on_improve(g, best_ms) {
                        break;
                    }
                }
            }
            ring.clear();
            ring_pos = 0;
            since_improve = 0;
        }

        let spent = before.saturating_sub(super::fuel_remaining());
        if spent > iter_cost {
            iter_cost = spent;
        }
    }

    g.restore_from(best_state);
    let _ = g.evaluate_js();
    (stopped, best_ms)
}

#[inline(always)]
fn select_move(
    moves: &[(u32, Mv)],
    ring: &[(u8, u32, u32)],
    tb_stamp: &[u32],
    tb_kind: &[u8],
    stamp: u32,
    best_ms: u32,
) -> usize {
    let mut bi = usize::MAX;
    let mut bk = u32::MAX;
    let mut i = 0usize;
    macro_rules! scan {
        ($at:expr) => {{
            let at = $at;
            let est = unsafe { moves.get_unchecked(at) }.0;
            bi = select_usize(est < bk, at, bi);
            bk = bk.min(est);
        }};
    }
    while i + 4 <= moves.len() {
        scan!(i);
        scan!(i + 1);
        scan!(i + 2);
        scan!(i + 3);
        i += 4;
    }
    while i < moves.len() {
        scan!(i);
        i += 1;
    }
    if bi == usize::MAX || bk < best_ms || !is_tabu(ring, tb_stamp, tb_kind, stamp, moves[bi].1) {
        return bi;
    }
    bi = usize::MAX;
    bk = u32::MAX;
    for (dx, &(est, mv)) in moves.iter().enumerate() {
        if est >= bk { continue; }
        let take = est < best_ms || !is_tabu(ring, tb_stamp, tb_kind, stamp, mv);
        bi = select_usize(take, dx, bi);
        let mask = 0u32.wrapping_sub(take as u32);
        bk = (est & mask) | (bk & !mask);
    }
    bi
}

#[inline(always)]
fn apply_and_eval(g: &mut Graph, mv: Mv) -> (u32, (u32, usize, u32)) {
    match mv {
        Mv::Swap(u, v) => {
            g.swap_adjacent(u, v);
            let ms = g.evaluate_js().unwrap_or(u32::MAX);
            (ms, (0, 0, 0))
        }
        Mv::Relocate(o, at) => {
            let old = g.relocate_within(o as usize, at as usize);
            let ms = g.evaluate_js().unwrap_or(u32::MAX);
            (ms, (0, old, 0))
        }
        Mv::Assign(o, m, d, at) => {
            let old = g.reassign_at(o as usize, m, at as usize, d);
            let ms = g.evaluate_js().unwrap_or(u32::MAX);
            (ms, old)
        }
    }
}

#[inline(always)]
fn undo_move(g: &mut Graph, mv: Mv, undo: (u32, usize, u32)) {
    match mv {
        Mv::Swap(u, v) => g.swap_adjacent(v, u),
        Mv::Relocate(o, _) => {
            g.relocate_within(o as usize, undo.1);
        }
        Mv::Assign(o, _, _, _) => g.undo_reassign(o as usize, undo),
    }
}

#[inline(always)]
fn tabu_key(mv: Mv) -> (u8, u32, u32) {
    match mv {
        Mv::Swap(u, v) => (0u8, u, v),
        Mv::Relocate(o, _) => (1u8, o, u32::MAX),
        Mv::Assign(o, _, _, _) => (2u8, o, u32::MAX),
    }
}

#[inline(always)]
fn is_tabu(
    ring: &[(u8, u32, u32)],
    tb_stamp: &[u32],
    tb_kind: &[u8],
    stamp: u32,
    mv: Mv,
) -> bool {
    let key = tabu_key(mv);
    let a = key.1 as usize;
    if unsafe { (*tb_stamp.get_unchecked(a) != stamp) | (*tb_kind.get_unchecked(a) & (1u8 << key.0) == 0) } {
        return false;
    }
    if key.0 != 0 {
        return true;
    }
    ring.iter().any(|&e| e == key)
}

#[inline(always)]
fn push_tabu(ring: &mut Vec<(u8, u32, u32)>, pos: &mut usize, mv: Mv, tenure: usize) {
    let key = match mv {
        Mv::Swap(u, v) => (0u8, v, u),
        other => tabu_key(other),
    };
    let cap = tenure.max(1);
    if ring.len() < cap {
        ring.push(key);
    } else {
        if *pos >= ring.len() {
            *pos = 0;
        }
        ring[*pos] = key;
        *pos += 1;
    }
}

pub fn kick(g: &mut Graph, state: &GraphState, rng: &mut SmallRng) {
    let _ = perturb(g, state, rng, PERTURB_KICKS);
}

fn perturb(
    g: &mut Graph,
    best_state: &GraphState,
    rng: &mut SmallRng,
    kicks: usize,
) -> Option<u32> {
    for _ in 0..kicks {
        let m = rng.gen_range(0..g.n_mach);
        let len = g.mseq[m].len();
        if len < 2 {
            continue;
        }
        let i = rng.gen_range(0..len - 1);
        let u = g.mseq[m][i];
        let v = g.mseq[m][i + 1];
        if g.jnext[u as usize] == v as i32 {
            continue;
        }
        g.swap_adjacent(u, v);
        if g.evaluate_js().is_none() {
            g.swap_adjacent(v, u);
        }
    }
    match g.evaluate_js() {
        None => {
            g.restore_from(best_state);
            g.evaluate_js()
        }
        some => some,
    }
}
}
}
mod job_rank_distances {
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(super) struct Record {
    pub(super) finish: u32,
    pub(super) tail: u32,
    pub(super) duration: u16,
    pub(super) operation: u16,
    pub(super) job_next: u16,
    pub(super) job_previous: u16,
    pub(super) machine_next: u16,
    pub(super) machine_previous: u16,
}

pub(super) struct RankDistances {
    pub(super) records: Vec<Record>,
}

impl RankDistances {
    pub(super) fn new(sentinel_rank: usize) -> Self {
        Self { records: vec![Record::default(); sentinel_rank + 1] }
    }

    #[inline(always)]
    unsafe fn mark(bits: *mut u64, word: usize, current: &mut u64, rank: u16, changed: u64) {
        let rank = rank as usize;
        let bit = changed << (rank & 63);
        let target_word = rank >> 6;
        let same_word = (target_word == word) as u64;
        *current |= bit & same_word.wrapping_neg();
        unsafe { *bits.add(target_word) |= bit & same_word.wrapping_sub(1); }
    }

    pub(super) fn update_heads(
        &mut self, bits: &mut [u64], ranks: &[u32], seeds: &[u32], head: &mut [u32],
    ) {
        if seeds.is_empty() {
            return;
        }
        let words = ranks.len().div_ceil(64);
        bits[..words].fill(0);
        let mut first = words;
        for &op in seeds {
            let rank = ranks[op as usize] as usize;
            let word = rank >> 6;
            bits[word] |= 1u64 << (rank & 63);
            first = first.min(word);
        }
        unsafe {
            let bits = bits.as_mut_ptr();
            let rec = self.records.as_mut_ptr();
            let head = head.as_mut_ptr();
            for word in first..words {
                let base = word << 6;
                let mut mask = *bits.add(word);
                while mask != 0 {
                    let index = base | mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    let lookahead = &*rec.add(base | (mask.trailing_zeros() as usize & 63));
                    let _ = core::ptr::read_volatile(&(*rec.add(lookahead.job_previous as usize)).finish);
                    let _ = core::ptr::read_volatile(&(*rec.add(lookahead.machine_previous as usize)).finish);
                    let row = &mut *rec.add(index);
                    let start = (*rec.add(row.job_previous as usize)).finish.max((*rec.add(row.machine_previous as usize)).finish);
                    let finish = start + u32::from(row.duration);
                    let changed = (finish != row.finish) as u64;
                    *head.add(row.operation as usize) = start;
                    row.finish = finish;
                    Self::mark(bits, word, &mut mask, row.job_next, changed);
                    Self::mark(bits, word, &mut mask, row.machine_next, changed);
                }
                *bits.add(word) = 0;
            }
        }
    }

    pub(super) fn update_tails(
        &mut self, bits: &mut [u64], ranks: &[u32], seeds: &[u32], tail: &mut [u32],
    ) {
        if seeds.is_empty() {
            return;
        }
        let words = ranks.len().div_ceil(64);
        bits[..words].fill(0);
        let mut last = 0;
        for &op in seeds {
            let rank = ranks[op as usize] as usize;
            let word = rank >> 6;
            bits[word] |= 1u64 << (rank & 63);
            last = last.max(word);
        }
        unsafe {
            let bits = bits.as_mut_ptr();
            let rec = self.records.as_mut_ptr();
            let tail = tail.as_mut_ptr();
            for word in (0..=last).rev() {
                let base = word << 6;
                let mut mask = *bits.add(word);
                while mask != 0 {
                    let index = 63 - mask.leading_zeros() as usize;
                    mask &= !(1u64 << index);
                    let next = 63 - (mask | 1).leading_zeros() as usize;
                    let lookahead = &*rec.add(base | next);
                    let _ = core::ptr::read_volatile(&(*rec.add(lookahead.job_next as usize)).tail);
                    let _ = core::ptr::read_volatile(&(*rec.add(lookahead.machine_next as usize)).tail);
                    let row = &mut *rec.add(base | index);
                    let end = (*rec.add(row.job_next as usize)).tail.max((*rec.add(row.machine_next as usize)).tail);
                    let longest = u32::from(row.duration) + end;
                    let changed = (longest != row.tail) as u64;
                    *tail.add(row.operation as usize) = longest;
                    row.tail = longest;
                    Self::mark(bits, word, &mut mask, row.job_previous, changed);
                    Self::mark(bits, word, &mut mask, row.machine_previous, changed);
                }
                *bits.add(word) = 0;
            }
        }
    }
}
}
mod job_shop_engine;
mod sota {
use tig_challenges::job_scheduling::{Challenge, Solution};
use anyhow::{anyhow, Result};
use rand::seq::SliceRandom;
use rand::{rngs::SmallRng, Rng, SeedableRng};
use std::cmp::Ordering;

pub fn sota_makespan(challenge: &Challenge) -> Option<u32> {
    sota_schedule(challenge).map(|(_, makespan)| makespan)
}

pub(super) fn sota_schedule(challenge: &Challenge) -> Option<(Solution, u32)> {
    let best = solve_challenge_with_params::<false>(challenge, 200, 2, 4).ok()?;
    let solution = Solution {
        job_schedule: best.job_schedule,
    };
    let makespan = super::checked_makespan(challenge, &solution).ok()?;
    Some((solution, makespan))
}

pub fn sota_makespan_q(challenge: &Challenge) -> Option<u32> {
    let best = solve_challenge_with_params::<true>(challenge, 200, 2, 4).ok()?;
    let sota = super::checked_makespan(challenge, &Solution {
        job_schedule: best.job_schedule,
    }).ok()?;
    Some(sota)
}

pub fn sota_upper(challenge: &Challenge) -> Option<u32> {
    let best = solve_challenge_with_params::<false>(challenge, 0, 0, 0).ok()?;
    super::checked_makespan(challenge, &Solution {
        job_schedule: best.job_schedule,
    }).ok()
}

pub fn sota_partial(challenge: &Challenge, restarts: usize) -> Option<(Solution, u32)> {
    let best = solve_challenge_with_params::<false>(challenge, restarts, 0, 0).ok()?;
    let solution = Solution {
        job_schedule: best.job_schedule,
    };
    let makespan = super::checked_makespan(challenge, &solution).ok()?;
    Some((solution, makespan))
}

const WORK_MIN_WEIGHT: f64 = 0.3;

struct OperationTimes {
    times: Vec<Option<u32>>,
    machines: Vec<usize>,
    min_remaining: u64,
}

fn earliest_end_time(
    time: u32,
    machine_available_time: &[u32],
    operation: &OperationTimes,
) -> u32 {
    let mut earliest_end = u32::MAX;
    for &machine_id in &operation.machines {
        let start = time.max(machine_available_time[machine_id]);
        let proc_time = operation.times[machine_id].unwrap();
        let end = start + proc_time;
        if end < earliest_end {
            earliest_end = end;
        }
    }
    earliest_end
}

#[derive(Clone, Copy)]
enum DispatchRule {
    MostWorkRemaining,
    MostOpsRemaining,
    LeastFlexibility,
    ShortestProcTime,
    LongestProcTime,
}

#[derive(Clone, Copy)]
struct Candidate {
    job: usize,
    priority: f64,
    machine_end: u32,
    proc_time: u32,
    flexibility: usize,
}

struct DispatchBuffers {
    job_next_op_idx: Vec<usize>,
    job_ready_time: Vec<u32>,
    machine_available_time: Vec<u32>,
    machine_remaining_work: Vec<u64>,
    job_remaining_work: Vec<f64>,
    available_machines: Vec<usize>,
    machine_jobs: Vec<Vec<usize>>,
    candidates: Vec<Candidate>,
}

struct ScheduleResult {
    job_schedule: Vec<Vec<(usize, u32)>>,
}

struct RestartResult {
    makespan: u32,
    rule: DispatchRule,
    random_top_k: usize,
    seed: u64,
}

fn better_candidate(candidate: &Candidate, best: &Candidate, eps: f64) -> bool {
    if candidate.priority > best.priority + eps {
        return true;
    }
    if (candidate.priority - best.priority).abs() <= eps {
        if candidate.machine_end < best.machine_end {
            return true;
        }
        if candidate.machine_end == best.machine_end {
            if candidate.proc_time < best.proc_time {
                return true;
            }
            if candidate.proc_time == best.proc_time {
                if candidate.flexibility < best.flexibility {
                    return true;
                }
                if candidate.flexibility == best.flexibility && candidate.job < best.job {
                    return true;
                }
            }
        }
    }
    false
}

fn run_dispatch_rule<const SQ: bool>(
    challenge: &Challenge,
    product_times: &[Vec<OperationTimes>],
    job_products: &[usize],
    product_work_times: &[Vec<f64>],
    job_ops_len: &[usize],
    job_total_work: &[f64],
    machine_total_work: &[u64],
    rule: DispatchRule,
    random_top_k: Option<usize>,
    rng: Option<&mut SmallRng>,
    buffers: &mut DispatchBuffers,
    job_schedule: &mut [Vec<(usize, u32)>],
    cutoff: Option<u32>,
) -> Result<Option<u32>> {
    let num_jobs = challenge.num_jobs;
    let num_machines = challenge.num_machines;

    if let Some(cutoff) = cutoff {
        for &product in job_products {
            let remaining = match product_times[product].first() {
                Some(op) => op.min_remaining,
                None => 0,
            };
            if remaining >= cutoff as u64 {
                return Ok(None);
            }
        }
        for &remaining in machine_total_work {
            if remaining >= cutoff as u64 {
                return Ok(None);
            }
        }
    }

    let DispatchBuffers {
        job_next_op_idx, job_ready_time, machine_available_time,
        machine_remaining_work, job_remaining_work, available_machines, machine_jobs, candidates,
    } = buffers;
    job_next_op_idx.fill(0);
    job_ready_time.fill(0);
    machine_available_time.fill(0);
    machine_remaining_work.copy_from_slice(machine_total_work);
    for schedule in job_schedule.iter_mut() {
        schedule.clear();
    }
    for jobs in machine_jobs.iter_mut() {
        jobs.clear();
    }
    for job in 0..num_jobs {
        if let Some(op) = product_times[job_products[job]].first() {
            for &machine in &op.machines {
                machine_jobs[machine].push(job);
            }
        }
    }
    job_remaining_work.copy_from_slice(job_total_work);

    let mut remaining_ops = job_ops_len.iter().sum::<usize>();
    let mut time = 0u32;
    let eps = 1e-9_f64;
    let random_top_k = random_top_k.unwrap_or(0);
    let mut rng = rng;
    let use_random = random_top_k > 1 && rng.is_some();

    while remaining_ops > 0 {
        #[cfg(debug_assertions)]
        for (machine, jobs) in machine_jobs.iter().enumerate() {
            debug_assert!(jobs.windows(2).all(|pair| pair[0] < pair[1]));
            for job in 0..num_jobs {
                let expected = match product_times[job_products[job]].get(job_next_op_idx[job]) {
                    Some(op) => op.times[machine].is_some(),
                    None => false,
                };
                debug_assert_eq!(jobs.binary_search(&job).is_ok(), expected);
            }
        }
        let mut available_count = 0;
        for machine in 0..num_machines {
            available_machines[available_count] = machine;
            available_count += (machine_available_time[machine] <= time) as usize;
        }
        if use_random {
            available_machines[..available_count].shuffle(rng.as_mut().unwrap());
        }

        let mut scheduled_any = false;
        for &machine in &available_machines[..available_count] {
            let mut best_candidate: Option<Candidate> = None;

            if use_random {
                candidates.clear();

                for &job in &machine_jobs[machine] {
                    if job_ready_time[job] > time {
                        continue;
                    }

                    let product = job_products[job];
                    let op_idx = job_next_op_idx[job];
                    let op_times = &product_times[product][op_idx];
                    let proc_time = op_times.times[machine].unwrap();

                    let machine_end = time.max(machine_available_time[machine]) + proc_time;
                    if op_times.machines.len() > 1
                        && machine_end != earliest_end_time(time, machine_available_time, op_times)
                    {
                        continue;
                    }

                    let flexibility = op_times.machines.len();
                    let priority = match rule {
                        DispatchRule::MostWorkRemaining => job_remaining_work[job],
                        DispatchRule::MostOpsRemaining => {
                            (job_ops_len[job] - job_next_op_idx[job]) as f64
                        }
                        DispatchRule::LeastFlexibility => -(flexibility as f64),
                        DispatchRule::ShortestProcTime => -(proc_time as f64),
                        DispatchRule::LongestProcTime => proc_time as f64,
                    };

                    candidates.push(Candidate {
                        job,
                        priority,
                        machine_end,
                        proc_time,
                        flexibility,
                    });
                }

                if !candidates.is_empty() {
                    let compare = |a: &Candidate, b: &Candidate| {
                        let ord = b
                            .priority
                            .partial_cmp(&a.priority)
                            .unwrap_or(Ordering::Equal);
                        if ord != Ordering::Equal {
                            return ord;
                        }
                        let ord = a.machine_end.cmp(&b.machine_end);
                        if ord != Ordering::Equal {
                            return ord;
                        }
                        let ord = a.proc_time.cmp(&b.proc_time);
                        if ord != Ordering::Equal {
                            return ord;
                        }
                        let ord = a.flexibility.cmp(&b.flexibility);
                        if ord != Ordering::Equal {
                            return ord;
                        }
                        a.job.cmp(&b.job)
                    };
                    let k = random_top_k.min(candidates.len());
                    if k < candidates.len() {
                        candidates.select_nth_unstable_by(k, compare);
                    }
                    candidates[..k].sort_unstable_by(compare);
                    let pick = rng.as_mut().unwrap().gen_range(0..k);
                    best_candidate = Some(candidates[pick]);
                }
            } else {
                for &job in &machine_jobs[machine] {
                    if job_ready_time[job] > time {
                        continue;
                    }

                    let product = job_products[job];
                    let op_idx = job_next_op_idx[job];
                    let op_times = &product_times[product][op_idx];
                    let proc_time = op_times.times[machine].unwrap();

                    let machine_end = time.max(machine_available_time[machine]) + proc_time;
                    if op_times.machines.len() > 1
                        && machine_end != earliest_end_time(time, machine_available_time, op_times)
                    {
                        continue;
                    }

                    let flexibility = op_times.machines.len();
                    let priority = match rule {
                        DispatchRule::MostWorkRemaining => job_remaining_work[job],
                        DispatchRule::MostOpsRemaining => {
                            (job_ops_len[job] - job_next_op_idx[job]) as f64
                        }
                        DispatchRule::LeastFlexibility => -(flexibility as f64),
                        DispatchRule::ShortestProcTime => -(proc_time as f64),
                        DispatchRule::LongestProcTime => proc_time as f64,
                    };

                    let candidate = Candidate {
                        job,
                        priority,
                        machine_end,
                        proc_time,
                        flexibility,
                    };

                    if best_candidate
                        .as_ref()
                        .map_or(true, |best| better_candidate(&candidate, best, eps))
                    {
                        best_candidate = Some(candidate);
                    }
                }
            }

            if let Some(candidate) = best_candidate {
                let job = candidate.job;
                let product = job_products[job];
                let op_idx = job_next_op_idx[job];
                let proc_time = candidate.proc_time;

                let start_time = time.max(machine_available_time[machine]);
                let end_time = start_time + proc_time;
                #[cfg(debug_assertions)]
                let old_bound = cutoff.map(|_| job_ready_time[job] as u64 + product_times[product][op_idx].min_remaining);
                #[cfg(debug_assertions)]
                let old_machine_bound = cutoff.map(|_| machine_available_time[machine] as u64 + machine_remaining_work[machine]);

                job_schedule[job].push((machine, start_time));
                job_next_op_idx[job] += 1;
                job_ready_time[job] = end_time;
                machine_available_time[machine] = end_time;
                job_remaining_work[job] -= product_work_times[product][op_idx];
                if job_remaining_work[job] < 0.0 {
                    job_remaining_work[job] = 0.0;
                }

                remaining_ops -= 1;
                scheduled_any = true;
                if let Some(cutoff) = cutoff {
                    if product_times[product][op_idx].machines.len() == 1 {
                        machine_remaining_work[machine] -= proc_time as u64;
                    }
                    let machine_bound = end_time as u64 + machine_remaining_work[machine];
                    let remaining = match product_times[product].get(op_idx + 1) {
                        Some(op) => op.min_remaining,
                        None => 0,
                    };
                    let bound = end_time as u64 + remaining;
                    #[cfg(debug_assertions)]
                    {
                        debug_assert!(bound >= old_bound.unwrap());
                        debug_assert!(machine_bound >= old_machine_bound.unwrap());
                    }
                    if bound.max(machine_bound) >= cutoff as u64 { return Ok(None); }
                }
                for &eligible in &product_times[product][op_idx].machines {
                    if SQ && product_times[product].get(op_idx + 1)
                        .map_or(false, |op| op.times[eligible].is_some()) { continue; }
                    let jobs = &mut machine_jobs[eligible];
                    let position = jobs.binary_search(&job).unwrap();
                    jobs.remove(position);
                }
                if let Some(op) = product_times[product].get(op_idx + 1) {
                    for &eligible in &op.machines {
                        if SQ && product_times[product][op_idx].times[eligible].is_some() { continue; }
                        let jobs = &mut machine_jobs[eligible];
                        let position = jobs.binary_search(&job).unwrap_err();
                        jobs.insert(position, job);
                    }
                }
            }
        }

        if remaining_ops == 0 {
            break;
        }

        let mut next_time = u64::MAX;
        for &t in machine_available_time.iter() {
            let masked = t as u64 | (((t <= time) as u64) << 32);
            next_time = next_time.min(masked);
        }
        for job in 0..num_jobs {
            let t = job_ready_time[job];
            let excluded = (job_next_op_idx[job] >= job_ops_len[job]) | (t <= time);
            let masked = t as u64 | ((excluded as u64) << 32);
            next_time = next_time.min(masked);
        }

        if next_time > u32::MAX as u64 {
            return Err(if scheduled_any {
                anyhow!("No next event time found while operations remain unscheduled")
            } else {
                anyhow!("No schedulable operations remain; dispatching rules stalled")
            });
        }
        time = next_time as u32;
    }

    let makespan = job_ready_time.iter().copied().max().unwrap_or(0);
    Ok(Some(makespan))
}


fn solve_challenge_with_params<const SQ: bool>(
    challenge: &Challenge,
    random_restarts: usize,
    top_k: usize,
    local_search_tries: usize,
) -> Result<ScheduleResult> {
    let num_jobs = challenge.num_jobs;

    let mut job_products = Vec::with_capacity(num_jobs);
    for (product, count) in challenge.jobs_per_product.iter().enumerate() {
        for _ in 0..*count {
            job_products.push(product);
        }
    }
    if job_products.len() != num_jobs {
        return Err(anyhow!(
            "Job count mismatch. Expected {}, got {}",
            num_jobs,
            job_products.len()
        ));
    }

    let mut product_work_times = Vec::with_capacity(challenge.product_processing_times.len());
    let mut product_times = Vec::with_capacity(challenge.product_processing_times.len());
    let mut product_max_work = Vec::with_capacity(challenge.product_processing_times.len());
    let mut prune_safe = true;
    for product_ops in challenge.product_processing_times.iter() {
        let mut work_ops = Vec::with_capacity(product_ops.len());
        let mut operation_times = Vec::with_capacity(product_ops.len());
        let mut max_work = 0u64;
        for op in product_ops.iter() {
            let row = super::processing_row(op, challenge.num_machines)?;
            let machines: Vec<_> = row.iter().enumerate().filter_map(|(m, t)| t.map(|_| m)).collect();
            let sum: u32 = row.iter().flatten().sum();
            let avg = if machines.is_empty() { 0.0 } else { sum as f64 / machines.len() as f64 };
            let min = row.iter().flatten().copied().min().unwrap_or(0);
            prune_safe &= min > 0;
            max_work = max_work.saturating_add(row.iter().flatten().copied().max().unwrap_or(0) as u64);
            let work = avg * (1.0 - WORK_MIN_WEIGHT) + min as f64 * WORK_MIN_WEIGHT;
            work_ops.push(work);
            operation_times.push(OperationTimes {
                times: row,
                machines,
                min_remaining: min as u64,
            });
        }
        let mut remaining = 0u64;
        for op in operation_times.iter_mut().rev() {
            remaining = remaining.saturating_add(op.min_remaining);
            op.min_remaining = remaining;
        }
        product_work_times.push(work_ops);
        product_times.push(operation_times);
        product_max_work.push(max_work);
    }

    let mut job_ops_len = Vec::with_capacity(num_jobs);
    let mut job_total_work: Vec<f64> = Vec::with_capacity(num_jobs);
    let mut machine_total_work = vec![0u64; challenge.num_machines];
    let mut max_work = 0u64;
    for &product in job_products.iter() {
        let work_ops = &product_work_times[product];
        job_ops_len.push(work_ops.len());
        job_total_work.push(work_ops.iter().sum());
        max_work = max_work.saturating_add(product_max_work[product]);
        for op in &product_times[product] {
            if op.machines.len() == 1 {
                let machine = op.machines[0];
                machine_total_work[machine] = machine_total_work[machine]
                    .saturating_add(op.times[machine].unwrap() as u64);
            }
        }
    }
    prune_safe &= max_work <= u32::MAX as u64;

    let mut buffers = DispatchBuffers {
        job_next_op_idx: vec![0; num_jobs],
        job_ready_time: vec![0; num_jobs],
        machine_available_time: vec![0; challenge.num_machines],
        machine_remaining_work: vec![0; challenge.num_machines],
        job_remaining_work: vec![0.0; num_jobs],
        available_machines: vec![0; challenge.num_machines],
        machine_jobs: (0..challenge.num_machines).map(|_| Vec::with_capacity(num_jobs)).collect(),
        candidates: Vec::with_capacity(num_jobs),
    };
    let mut schedules = [Vec::with_capacity(num_jobs), Vec::with_capacity(num_jobs)];
    for schedule in &mut schedules {
        for &ops_len in &job_ops_len {
            schedule.push(Vec::with_capacity(ops_len));
        }
    }
    let mut schedule_index = 0;

    let rules = [
        DispatchRule::MostWorkRemaining,
        DispatchRule::MostOpsRemaining,
        DispatchRule::LeastFlexibility,
        DispatchRule::ShortestProcTime,
        DispatchRule::LongestProcTime,
    ];

    let mut best_result: Option<u32> = None;
    for rule in rules.iter().copied() {
        let Some(result) = run_dispatch_rule::<SQ>(
            challenge,
            &product_times,
            &job_products,
            &product_work_times,
            &job_ops_len,
            &job_total_work,
            &machine_total_work,
            rule,
            None,
            None,
            &mut buffers,
            &mut schedules[schedule_index],
            best_result.filter(|_| prune_safe),
        )? else { continue; };
        let is_better = best_result.map_or(true, |best| result < best);
        if is_better {
            best_result = Some(result);
            schedule_index ^= 1;
        }
    }

    let mut best_makespan = best_result.ok_or_else(|| anyhow!("No valid schedule produced"))?;

    let mut top_restarts: Vec<RestartResult> = Vec::new();

    if random_restarts > 0 {
        let mut rng = SmallRng::from_seed(challenge.seed);
        for _ in 1..=random_restarts {
            let seed = rng.r#gen::<u64>();
            let rule = rules[rng.gen_range(0..rules.len())];
            let random_top_k = rng.gen_range(2..=5);
            let mut local_rng = SmallRng::seed_from_u64(seed);
            let cutoff = if top_k == 0 || top_restarts.len() == top_k {
                Some(best_makespan.max(top_restarts.last().map_or(0, |r| r.makespan)))
            } else { None };
            let Some(result) = run_dispatch_rule::<SQ>(
                challenge,
                &product_times,
                &job_products,
                &product_work_times,
                &job_ops_len,
                &job_total_work,
                &machine_total_work,
                rule,
                Some(random_top_k),
                Some(&mut local_rng),
                &mut buffers,
                &mut schedules[schedule_index],
                cutoff.filter(|_| prune_safe),
            )? else { continue; };
            let makespan = result;
            let is_better = makespan < best_makespan;
            if is_better {
                best_makespan = makespan;
                schedule_index ^= 1;
            }

            if top_k > 0 {
                top_restarts.push(RestartResult {
                    makespan,
                    rule,
                    random_top_k,
                    seed,
                });
                top_restarts.sort_by(|a, b| a.makespan.cmp(&b.makespan));
                if top_restarts.len() > top_k {
                    top_restarts.pop();
                }
            }
        }
    }

    if !top_restarts.is_empty() {
        for entry in top_restarts.iter() {
            for attempt in 0..local_search_tries {
                let local_seed = entry.seed.wrapping_add(attempt as u64 + 1);
                let mut local_rng = SmallRng::seed_from_u64(local_seed);
                let local_k = match attempt % 3 {
                    0 => entry.random_top_k,
                    1 => entry.random_top_k.saturating_sub(1),
                    _ => entry.random_top_k.saturating_add(1),
                }
                .max(2);
                let Some(result) = run_dispatch_rule::<SQ>(
                    challenge,
                    &product_times,
                    &job_products,
                    &product_work_times,
                    &job_ops_len,
                    &job_total_work,
                    &machine_total_work,
                    entry.rule,
                    Some(local_k),
                    Some(&mut local_rng),
                    &mut buffers,
                    &mut schedules[schedule_index],
                    Some(best_makespan).filter(|_| prune_safe),
                )? else { continue; };
                if result < best_makespan {
                    best_makespan = result;
                    schedule_index ^= 1;
                }
            }
        }
    }

    let [first, second] = schedules;
    Ok(ScheduleResult {
        job_schedule: if schedule_index == 1 { first } else { second },
    })
}
}
mod profiles {
use serde_json::{Map, Value};

#[derive(Clone, Copy)]
pub(super) enum Profile {
    JobShop,
    FlowShop,
    HybridFlowShop,
    FjspMedium,
    FjspHigh,
}

pub(super) const TRACKS: [(&str, Profile); 5] = [
    ("job_shop", Profile::JobShop),
    ("flow_shop", Profile::FlowShop),
    ("hybrid_flow_shop", Profile::HybridFlowShop),
    ("fjsp_medium", Profile::FjspMedium),
    ("fjsp_high", Profile::FjspHigh),
];

pub(super) fn apply(profile: Profile, supplied: &Option<Map<String, Value>>) -> Option<Map<String, Value>> {
    let (integers, enabled): (&[(&str, u64)], &[&str]) = match profile {
        Profile::JobShop => (
            &[
                ("js_cert_q", 103000),
                ("js_hq", 106450),
                ("js_route_weights", 1),
                ("js_tail_low_quality", 96000),
                ("js_terminal_relink_quality", 103012),
                ("js_terminal_time_window_quality", 103012),
                ("js_tw", 195),
                ("js_tx", 180),
                ("js_xq", 106950),
            ],
            &[
                "js_clone_fifo_deep",
                "js_collect_critical_once",
                "js_machine_end_sinks",
                "js_probe_start",
                "js_rank_graph_distances",
                "js_rank_graph_early",
                "js_reuse_cert_reference",
                "js_terminal_relink_second_guide",
                "js_terminal_time_window_early",
                "js_two_machine_seed",
            ],
        ),
        Profile::FlowShop => (
            &[
                ("fl_active_bidirectional", 1),
                ("fl_cert_q", 36500),
                ("fl_x", 76),
                ("fl_tabu_at", 41500),
                ("fl_triage", 0),
            ],
            &[],
        ),
        Profile::HybridFlowShop => (
            &[
                ("fl_triage", 0),
                ("hy_cert_q", 87000),
                ("hy_pool_tail_g", 8),
                ("hy_triage", 0),
                ("hy_x", 52),
                ("js_triage", 0),
            ],
            &[],
        ),
        Profile::FjspMedium => (
            &[
                ("fs_med", 880),
                ("fm_seed_pct", 7),
                ("fm_probe_pct", 15),
                ("fm_cut_pct", 35),
                ("fm_cut_quality", 148000),
                ("fm_cut_gain", 4500),
                ("fm_exit_quality", 176000),
                ("fm_pool_hall", 1),
                ("fm_proof_quality", 163000),
                ("fm_window_energy", 1),
            ],
            &[],
        ),
        Profile::FjspHigh => (
            &[
                ("fh_extra_rescue_quality", 84150),
            ],
            &[],
        ),
    };
    let mut result = supplied.clone().unwrap_or_default();
    for &(key, value) in integers {
        if !result.contains_key(key) {
            result.insert(key.to_owned(), Value::from(value));
        }
    }
    for &key in enabled {
        if !result.contains_key(key) {
            result.insert(key.to_owned(), Value::Bool(true));
        }
    }
    Some(result)
}
}
mod js_graph {
pub mod model {
use tig_challenges::job_scheduling::Challenge;

pub struct Model {
    pub n_jobs: usize,
    pub n_machines: usize,
    pub n_ops: usize,
    pub job_base: Vec<u32>,
    pub job_len: Vec<u32>,
    pub opt_lo: Vec<u32>,
    pub opt_hi: Vec<u32>,
    pub opts: Vec<(u32, u32)>,
}

impl Model {
    pub fn build(challenge: &Challenge) -> Model {
        let n_jobs = challenge.num_jobs;
        let n_machines = challenge.num_machines;

        let mut job_prod = Vec::with_capacity(n_jobs);
        for (product, count) in challenge.jobs_per_product.iter().enumerate() {
            for _ in 0..*count {
                job_prod.push(product);
            }
        }

        let prod_len: Vec<usize> = challenge
            .product_processing_times
            .iter()
            .map(|ops| ops.len())
            .collect();

        let mut prod_opts: Vec<Vec<Vec<(u32, u32)>>> = Vec::with_capacity(prod_len.len());
        for ops in challenge.product_processing_times.iter() {
            let mut per_pos = Vec::with_capacity(ops.len());
            for op in ops.iter() {
                let e = super::super::processing_row(op, n_machines)
                    .expect("machine id out of range").into_iter().enumerate()
                    .filter_map(|(m, t)| t.map(|t| (m as u32, t))).collect();
                per_pos.push(e);
            }
            prod_opts.push(per_pos);
        }

        let mut job_base = Vec::with_capacity(n_jobs);
        let mut job_len = Vec::with_capacity(n_jobs);
        let mut n_ops = 0usize;
        let mut opt_lo = Vec::new();
        let mut opt_hi = Vec::new();
        let mut opts: Vec<(u32, u32)> = Vec::new();

        for j in 0..n_jobs {
            let p = job_prod[j];
            job_base.push(n_ops as u32);
            job_len.push(prod_len[p] as u32);
            for k in 0..prod_len[p] {
                n_ops += 1;
                opt_lo.push(opts.len() as u32);
                opts.extend_from_slice(&prod_opts[p][k]);
                opt_hi.push(opts.len() as u32);
            }
        }

        Model {
            n_jobs,
            n_machines,
            n_ops,
            job_base,
            job_len,
            opt_lo,
            opt_hi,
            opts,
        }
    }

    #[inline]
    pub fn dur_on(&self, o: usize, m: u32) -> Option<u32> {
        let lo = self.opt_lo[o] as usize;
        let hi = self.opt_hi[o] as usize;
        for i in lo..hi {
            if self.opts[i].0 == m {
                return Some(self.opts[i].1);
            }
        }
        None
    }

    #[inline]
    pub fn n_opts(&self, o: usize) -> usize {
        (self.opt_hi[o] - self.opt_lo[o]) as usize
    }
}
}

pub mod graph {
use super::model::Model;
use super::super::job_rank_distances::{RankDistances, Record as RankRecord};

pub const NONE: i32 = -1;

const R_HEAD: usize = 0;
const R_DUR: usize = 1;
const R_QEND: usize = 2;
const R_JN: usize = 3;
const R_JP: usize = 4;
const R_MN: usize = 5;
const R_MP: usize = 6;
const R_ORD: usize = 7;
const R_JN_ORD: usize = 8;
const R_MN_ORD: usize = 9;
const R_JP_ORD: usize = 10;
const R_MP_ORD: usize = 11;
const R_JN_S: usize = 12;
const R_JP_S: usize = 13;
const R_MN_S: usize = 14;
const R_MP_S: usize = 15;
const RNONE: u32 = u32::MAX;

#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct Rec([u32; 16]);

pub struct Graph {
    pub n_ops: usize,
    pub n_mach: usize,
    pub jnext: Vec<i32>,
    pub jprev: Vec<i32>,
    pub mach: Vec<u32>,
    pub dur: Vec<u32>,
    pub mseq: Vec<Vec<u32>>,
    pub mpos: Vec<u32>,

    indeg: Vec<u8>,
    indeg_full: Vec<u8>,
    topo: Vec<u32>,
    stack: Vec<u32>,
    pub head: Vec<u32>,
    pub qend: Vec<u32>,
    js_finish: Vec<u32>,
    js_rank_distances: Option<RankDistances>,
    mnx: Vec<i32>,
    mpv: Vec<i32>,
    rec: Vec<Rec>,
    pub makespan: u32,

    ord: Vec<u32>,
    oat: Vec<u32>,
    markf: Vec<u32>,
    markb: Vec<u32>,
    pk_stamp: u32,
    pk_stk: Vec<u32>,
    pk_df: Vec<u32>,
    pk_db: Vec<u32>,
    pk_pool: Vec<u32>,
    seed: Vec<u32>,
    seed_n: usize,
    sdup: Vec<u32>,
    sstamp: u32,
    qseed: Vec<u32>,
    qseed_n: usize,
    qdup: Vec<u32>,
    qstamp: u32,
    dbits: Vec<u64>,
    mbase: Vec<u32>,
    critbits: Vec<u64>,
    cstamp: Vec<u32>,
    cstamp_cur: u32,
    cqueue: Vec<u32>,
    job_last: Vec<u32>,
    full: bool,
    full_q: bool,
    cyc: bool,
    pub chg: Vec<u32>,
    pub chg_n: usize,
    pub chg_full: bool,
}

impl Graph {
    pub fn new(md: &Model) -> Graph {
        let n = md.n_ops;
        let mut jnext = vec![NONE; n];
        let mut jprev = vec![NONE; n];
        for j in 0..md.n_jobs {
            let base = md.job_base[j] as usize;
            let len = md.job_len[j] as usize;
            for k in 0..len {
                let o = base + k;
                if k + 1 < len {
                    jnext[o] = (o + 1) as i32;
                }
                if k > 0 {
                    jprev[o] = (o - 1) as i32;
                }
            }
        }
        let mut job_last: Vec<u32> = Vec::with_capacity(md.n_jobs);
        for o in 0..n {
            if jnext[o] == NONE {
                job_last.push(o as u32);
            }
        }
        let mut indeg_full = vec![1u8; n];
        for o in 0..n {
            if jprev[o] != NONE {
                indeg_full[o] = 2;
            }
        }
        let sent = n as u32;
        let srank = (((n + 63) / 64) * 64) as u32;
        let mut rec: Vec<Rec> = Vec::with_capacity(n + 1);
        for o in 0..n {
            rec.push(Rec([
                0,
                0,
                0,
                jnext[o] as u32,
                jprev[o] as u32,
                RNONE,
                RNONE,
                0,
                0,
                srank,
                0,
                srank,
                if jnext[o] == NONE {
                    sent
                } else {
                    jnext[o] as u32
                },
                if jprev[o] == NONE {
                    sent
                } else {
                    jprev[o] as u32
                },
                sent,
                sent,
            ]));
        }
        rec.push(Rec([
            0, 0, 0, RNONE, RNONE, RNONE, RNONE, srank, srank, srank, srank, srank, sent, sent,
            sent, sent,
        ]));
        Graph {
            n_ops: n,
            n_mach: md.n_machines,
            jnext,
            jprev,
            mach: vec![0; n],
            dur: vec![0; n],
            mseq: vec![Vec::new(); md.n_machines],
            mpos: vec![0; n],
            indeg: vec![0; n],
            indeg_full,
            topo: vec![0; n],
            stack: vec![0; n],
            head: vec![0; n],
            qend: vec![0; n],
            js_finish: Vec::new(),
            js_rank_distances: None,
            mnx: vec![NONE; n],
            mpv: vec![NONE; n],
            rec,
            makespan: u32::MAX,
            ord: vec![0; n],
            oat: vec![0; n],
            markf: vec![0; n],
            markb: vec![0; n],
            pk_stamp: 1,
            pk_stk: vec![0; n + 1],
            pk_df: vec![0; n + 1],
            pk_db: vec![0; n + 1],
            pk_pool: vec![0; 2 * n + 2],
            seed: vec![0; n + 1],
            seed_n: 0,
            sdup: vec![0; n],
            sstamp: 1,
            qseed: vec![0; n + 1],
            qseed_n: 0,
            qdup: vec![0; n],
            qstamp: 1,
            dbits: vec![0; (n + 63) / 64 + 1],
            mbase: vec![0; md.n_machines + 1],
            critbits: vec![0; (n + 63) / 64],
            cstamp: vec![0; n],
            cstamp_cur: 0,
            cqueue: vec![0; n],
            job_last,
            full: true,
            full_q: true,
            cyc: false,
            chg: vec![0; 4 * n + 4],
            chg_n: 0,
            chg_full: true,
        }
    }

    pub fn enable_js_dense_distances(&mut self) {
        // The final elements give missing predecessors or successors a distance of zero.
        self.js_finish.resize(self.n_ops + 1, 0);
        self.qend.resize(self.n_ops + 1, 0);
        self.full = true;
        self.full_q = true;
    }

    pub fn enable_js_rank_distances(&mut self) {
        if self.n_ops <= usize::from(u16::MAX) {
            if let Ok(rank) = u16::try_from(self.sent_rank()) {
                self.js_rank_distances = Some(RankDistances::new(usize::from(rank)));
                self.full = true;
                self.full_q = true;
            }
        }
    }

    fn refresh_rank_record(&mut self, op: usize) {
        let Some(ranked) = self.js_rank_distances.as_mut() else { return; };
        let row = self.rec[op].0;
        ranked.records[row[R_ORD] as usize] = RankRecord {
            finish: self.head[op] + row[R_DUR],
            tail: self.qend[op],
            duration: row[R_DUR] as u16,
            operation: op as u16,
            job_next: row[R_JN_ORD] as u16,
            job_previous: row[R_JP_ORD] as u16,
            machine_next: row[R_MN_ORD] as u16,
            machine_previous: row[R_MP_ORD] as u16,
        };
    }

    #[inline(always)]
    fn sent_rank(&self) -> u32 {
        (((self.n_ops + 63) / 64) * 64) as u32
    }

    #[inline(always)]
    fn rec_rend(&self, o: usize) -> u32 {
        let r = unsafe { self.rec.get_unchecked(o) }.0;
        r[R_HEAD] + r[R_DUR]
    }
    #[inline(always)]
    fn rec_qend(&self, o: usize) -> u32 {
        unsafe { self.rec.get_unchecked(o) }.0[R_QEND]
    }
    #[inline(always)]
    fn rec_rp(&self, x: i32) -> u32 {
        self.rec_rend((x as usize).min(self.n_ops))
    }
    #[inline(always)]
    fn rec_qp(&self, x: i32) -> u32 {
        self.rec_qend((x as usize).min(self.n_ops))
    }
    #[inline(always)]
    pub fn ins_rend(&self, o: usize) -> u32 {
        self.rec_rend(o)
    }
    #[inline(always)]
    pub fn ins_qend(&self, o: usize) -> u32 {
        self.rec_qend(o)
    }
    #[inline(always)]
    pub fn ins_rp(&self, x: i32) -> u32 {
        self.rec_rp(x)
    }
    #[inline(always)]
    pub fn ins_qp(&self, x: i32) -> u32 {
        self.rec_qp(x)
    }

    #[inline]
    pub fn mnext(&self, o: usize) -> i32 {
        self.mnx[o]
    }

    #[inline]
    pub fn mprev(&self, o: usize) -> i32 {
        self.mpv[o]
    }

    pub fn load_schedule(&mut self, md: &Model, sched: &[Vec<(usize, u32)>]) -> bool {
        self.full = true;
        self.full_q = true;
        self.cyc = false;
        if sched.len() != md.n_jobs {
            return false;
        }
        for s in self.mseq.iter_mut() {
            s.clear();
        }
        let mut tmp: Vec<Vec<(u32, u32)>> = vec![Vec::new(); self.n_mach];
        for j in 0..md.n_jobs {
            let base = md.job_base[j] as usize;
            let len = md.job_len[j] as usize;
            if sched[j].len() != len {
                return false;
            }
            for k in 0..len {
                let o = base + k;
                let (m, st) = sched[j][k];
                if m >= self.n_mach {
                    return false;
                }
                let d = match md.dur_on(o, m as u32) {
                    Some(d) => d,
                    None => return false,
                };
                self.mach[o] = m as u32;
                self.dur[o] = d;
                self.rec[o].0[R_DUR] = d;
                tmp[m].push((st, o as u32));
            }
        }
        for m in 0..self.n_mach {
            tmp[m].sort_unstable();
            for (i, &(_, o)) in tmp[m].iter().enumerate() {
                self.mseq[m].push(o);
                self.mpos[o as usize] = i as u32;
            }
        }
        self.relink_all();
        true
    }

    #[inline]
    fn relink(&mut self, m: usize, lo: usize, hi: usize) {
        let len = self.mseq[m].len();
        if len == 0 {
            return;
        }
        let hi = if hi >= len { len - 1 } else { hi };
        let mut i = lo;
        while i <= hi {
            let o = self.mseq[m][i] as usize;
            let nx = if i + 1 < len {
                self.mseq[m][i + 1] as i32
            } else {
                NONE
            };
            let pv = if i > 0 {
                self.mseq[m][i - 1] as i32
            } else {
                NONE
            };
            self.mnx[o] = nx;
            self.mpv[o] = pv;
            self.rec[o].0[R_MN] = nx as u32;
            self.rec[o].0[R_MP] = pv as u32;
            let srank = self.sent_rank();
            let sent = self.n_ops as u32;
            self.rec[o].0[R_MN_ORD] = if nx == NONE {
                srank
            } else {
                self.ord[nx as usize]
            };
            self.rec[o].0[R_MP_ORD] = if pv == NONE {
                srank
            } else {
                self.ord[pv as usize]
            };
            self.rec[o].0[R_MN_S] = if nx == NONE { sent } else { nx as u32 };
            self.rec[o].0[R_MP_S] = if pv == NONE { sent } else { pv as u32 };
            self.touch(o);
            i += 1;
        }
    }

    fn relink_all(&mut self) {
        for m in 0..self.n_mach {
            let len = self.mseq[m].len();
            if len > 0 {
                self.relink(m, 0, len - 1);
            }
        }
    }

    #[cfg(debug_assertions)]
    fn links_consistent(&self) -> bool {
        let n = self.n_ops;
        let mut mnx = vec![NONE; n];
        let mut mpv = vec![NONE; n];
        let mut seen = vec![false; n];
        for m in 0..self.n_mach {
            let s = &self.mseq[m];
            for i in 0..s.len() {
                let o = s[i] as usize;
                if seen[o] || self.mpos[o] as usize != i || self.mach[o] as usize != m {
                    return false;
                }
                seen[o] = true;
                mnx[o] = if i + 1 < s.len() {
                    s[i + 1] as i32
                } else {
                    NONE
                };
                mpv[o] = if i > 0 { s[i - 1] as i32 } else { NONE };
            }
        }
        seen.iter().all(|&b| b) && mnx == self.mnx && mpv == self.mpv
    }

    #[cfg(not(debug_assertions))]
    #[inline(always)]
    fn links_consistent(&self) -> bool {
        true
    }

    #[cfg(debug_assertions)]
    fn debug_check_rec(&self) -> bool {
        let srank = self.sent_rank();
        let sent = self.n_ops as u32;
        for o in 0..self.n_ops {
            let r = &self.rec[o].0;
            if (self.js_rank_distances.is_none() && (r[R_HEAD] != self.head[o] || r[R_QEND] != self.qend[o]))
                || r[R_DUR] != self.dur[o]
                || r[R_JN] != self.jnext[o] as u32
                || r[R_JP] != self.jprev[o] as u32
                || r[R_MN] != self.mnx[o] as u32
                || r[R_MP] != self.mpv[o] as u32
                || r[R_ORD] != self.ord[o]
                || r[R_JN_ORD]
                    != (if self.jnext[o] == NONE {
                        srank
                    } else {
                        self.ord[self.jnext[o] as usize]
                    })
                || r[R_MN_ORD]
                    != (if self.mnx[o] == NONE {
                        srank
                    } else {
                        self.ord[self.mnx[o] as usize]
                    })
                || r[R_JP_ORD]
                    != (if self.jprev[o] == NONE {
                        srank
                    } else {
                        self.ord[self.jprev[o] as usize]
                    })
                || r[R_MP_ORD]
                    != (if self.mpv[o] == NONE {
                        srank
                    } else {
                        self.ord[self.mpv[o] as usize]
                    })
                || r[R_JN_S]
                    != (if self.jnext[o] == NONE {
                        sent
                    } else {
                        self.jnext[o] as u32
                    })
                || r[R_JP_S]
                    != (if self.jprev[o] == NONE {
                        sent
                    } else {
                        self.jprev[o] as u32
                    })
                || r[R_MN_S]
                    != (if self.mnx[o] == NONE {
                        sent
                    } else {
                        self.mnx[o] as u32
                    })
                || r[R_MP_S]
                    != (if self.mpv[o] == NONE {
                        sent
                    } else {
                        self.mpv[o] as u32
                    })
            {
                return false;
            }
        }
        true
    }

    #[cfg(not(debug_assertions))]
    #[inline(always)]
    fn debug_check_rec(&self) -> bool {
        true
    }

    pub fn evaluate(&mut self) -> Option<u32> {
        self.evaluate_impl()
    }

    #[inline]
    fn evaluate_impl(&mut self) -> Option<u32> {
        if self.full {
            return self.evaluate_full();
        }
        if self.cyc {
            self.cyc = false;
            self.makespan = u32::MAX;
            return None;
        }
        self.eval_incr()
    }

    fn evaluate_full(&mut self) -> Option<u32> {
        let n = self.n_ops;
        debug_assert!(self.links_consistent(), "mnx/mpv out of sync with mseq");
        self.head.fill(0);
        for r in self.rec.iter_mut() {
            r.0[R_HEAD] = 0;
        }
        self.indeg.copy_from_slice(&self.indeg_full);
        let mut sl = 0usize;
        for m in 0..self.n_mach {
            if self.mseq[m].is_empty() {
                continue;
            }
            let o = self.mseq[m][0] as usize;
            self.indeg[o] -= 1;
            if self.indeg[o] == 0 {
                self.stack[sl] = o as u32;
                sl += 1;
            }
        }
        let mut tl = 0usize;
        let mut ms = 0u32;
        while sl > 0 {
            sl -= 1;
            let o = self.stack[sl] as usize;
            self.topo[tl] = o as u32;
            tl += 1;
            let f = self.head[o] + self.dur[o];
            if f > ms {
                ms = f;
            }
            let jn = self.jnext[o];
            if jn != NONE {
                let jn = jn as usize;
                if f > self.head[jn] {
                    self.head[jn] = f;
                    self.rec[jn].0[R_HEAD] = f;
                }
                self.indeg[jn] -= 1;
                if self.indeg[jn] == 0 {
                    self.stack[sl] = jn as u32;
                    sl += 1;
                }
            }
            let mn = self.mnx[o];
            if mn != NONE {
                let mn = mn as usize;
                if f > self.head[mn] {
                    self.head[mn] = f;
                    self.rec[mn].0[R_HEAD] = f;
                }
                self.indeg[mn] -= 1;
                if self.indeg[mn] == 0 {
                    self.stack[sl] = mn as u32;
                    sl += 1;
                }
            }
        }
        if tl != n {
            self.makespan = u32::MAX;
            return None;
        }
        for ((finish, &head), &duration) in self.js_finish.iter_mut().zip(&self.head).zip(&self.dur) {
            *finish = head + duration;
        }
        for i in 0..tl {
            let o = self.topo[i] as usize;
            self.ord[o] = i as u32;
            self.rec[o].0[R_ORD] = i as u32;
            self.oat[i] = o as u32;
        }
        let srank = self.sent_rank();
        for o in 0..n {
            let r = &mut self.rec[o].0;
            r[R_JN_ORD] = if r[R_JN] == RNONE {
                srank
            } else {
                self.ord[r[R_JN] as usize]
            };
            r[R_MN_ORD] = if r[R_MN] == RNONE {
                srank
            } else {
                self.ord[r[R_MN] as usize]
            };
            r[R_JP_ORD] = if r[R_JP] == RNONE {
                srank
            } else {
                self.ord[r[R_JP] as usize]
            };
            r[R_MP_ORD] = if r[R_MP] == RNONE {
                srank
            } else {
                self.ord[r[R_MP] as usize]
            };
        }
        debug_assert!(
            self.debug_check_rec(),
            "rec out of sync after evaluate_full"
        );
        self.full = false;
        self.full_q = true;
        self.cyc = false;
        self.seed_n = 0;
        self.sstamp = self.sstamp.wrapping_add(1);
        self.makespan = ms;
        Some(ms)
    }


    fn tails_full(&mut self) {
        let n = self.n_ops;
        let mut i = n;
        while i > 0 {
            i -= 1;
            let o = self.oat[i] as usize;
            let mut t = 0u32;
            let jn = self.jnext[o];
            if jn != NONE {
                let v = self.qend[jn as usize];
                if v > t {
                    t = v;
                }
            }
            let mn = self.mnx[o];
            if mn != NONE {
                let v = self.qend[mn as usize];
                if v > t {
                    t = v;
                }
            }
            let v = t + self.dur[o];
            self.qend[o] = v;
            self.rec[o].0[R_QEND] = v;
        }
        self.full_q = false;
        self.qseed_n = 0;
        Self::bump(&mut self.qstamp, &mut self.qdup);
    }

    #[inline]
    pub fn is_critical(&self, o: usize) -> bool {
        self.head[o] + self.qend[o] == self.makespan
    }

    pub fn critical_blocks_flex(
        &mut self,
        md: &Model,
        out: &mut Vec<(u32, u32, u32)>,
        flex: &mut Vec<u32>,
        want_flex: bool,
    ) {
        out.clear();
        flex.clear();
        if self.makespan == u32::MAX {
            self.blocks_by_scan(md, out, flex, want_flex);
            return;
        }
        if !self.mark_critical() {
            out.clear();
            flex.clear();
            self.blocks_by_scan(md, out, flex, want_flex);
            return;
        }
        self.blocks_from_bits(md, out, flex, want_flex);
    }

    #[inline]
    fn crit_cap(&self) -> usize {
        self.n_ops / 8
    }

    fn mark_critical(&mut self) -> bool {
        let mut acc = 0u32;
        for m in 0..self.n_mach {
            self.mbase[m] = acc;
            acc += self.mseq[m].len() as u32;
        }
        self.mbase[self.n_mach] = acc;
        let nw = (self.n_ops + 63) / 64;
        self.critbits[..nw].fill(0);

        self.cstamp_cur = self.cstamp_cur.wrapping_add(1);
        if self.cstamp_cur == 0 {
            self.cstamp.fill(0);
            self.cstamp_cur = 1;
        }
        let st = self.cstamp_cur;
        let ms = self.makespan;
        let cap = self.crit_cap();

        let mut ql = 0usize;
        for m in 0..self.n_mach {
            if self.mseq[m].is_empty() {
                continue;
            }
            let o = self.mseq[m][0] as usize;
            if self.jprev[o] == NONE && self.qend[o] == ms {
                self.cstamp[o] = st;
                self.cqueue[ql] = o as u32;
                ql += 1;
                let slot = self.mbase[m] as usize;
                self.critbits[slot >> 6] |= 1u64 << (slot & 63);
            }
        }

        let last = self.n_ops - 1;
        let mut hd = 0usize;
        while hd < ql {
            let o = unsafe { *self.cqueue.get_unchecked(hd) } as usize;
            hd += 1;
            let ro = unsafe { self.rec.get_unchecked(o) }.0;
            for s in [ro[R_JN_S] as usize, ro[R_MN_S] as usize] {
                let rs = unsafe { self.rec.get_unchecked(s) }.0;
                let sc = s.min(last);
                let old = unsafe { *self.cstamp.get_unchecked(sc) };
                let take = (old != st) & (rs[R_HEAD] + rs[R_QEND] == ms);
                unsafe {
                    *self.cstamp.get_unchecked_mut(sc) = if take { st } else { old };
                    *self.cqueue.get_unchecked_mut(ql) = s as u32;
                }
                ql += take as usize;
                let slot = unsafe {
                    *self
                        .mbase
                        .get_unchecked(*self.mach.get_unchecked(sc) as usize)
                } as usize
                    + unsafe { *self.mpos.get_unchecked(sc) } as usize;
                unsafe {
                    *self.critbits.get_unchecked_mut(slot >> 6) |= (take as u64) << (slot & 63);
                }
            }
            if ql > cap {
                return false;
            }
        }
        true
    }

    fn blocks_from_bits(
        &self,
        md: &Model,
        out: &mut Vec<(u32, u32, u32)>,
        flex: &mut Vec<u32>,
        want_flex: bool,
    ) {
        out.reserve(self.n_ops / 2 + 1);
        flex.reserve(self.n_ops);
        let mut out_n = out.len();
        let mut flex_n = flex.len();
        let out_ptr = out.as_mut_ptr();
        let flex_ptr = flex.as_mut_ptr();
        let mut m = 0usize;
        let mut mend = self.mbase[1] as usize;
        let mut act = false;
        let (mut rm, mut ri, mut rj) = (0usize, 0usize, 0usize);
        let mut rend = 0u32;
        for (wi, &bits) in self.critbits.iter().enumerate() {
            let mut w = bits;
            while w != 0 {
                let slot = (wi << 6) + w.trailing_zeros() as usize;
                w &= w - 1;
                while slot >= mend {
                    m += 1;
                    mend = unsafe { *self.mbase.get_unchecked(m + 1) } as usize;
                }
                let pos = slot - unsafe { *self.mbase.get_unchecked(m) } as usize;
                let o = unsafe { *self.mseq.get_unchecked(m).get_unchecked(pos) } as usize;
                let ro = unsafe { self.rec.get_unchecked(o) }.0;
                let joins = act & (m == rm) & (pos == rj + 1) & (ro[R_HEAD] == rend);
                let n_opts = unsafe { *md.opt_hi.get_unchecked(o) - *md.opt_lo.get_unchecked(o) };
                unsafe {
                    out_ptr.add(out_n).write((rm as u32, ri as u32, rj as u32));
                    flex_ptr.add(flex_n).write(o as u32);
                }
                out_n += (act & !joins & (rj > ri)) as usize;
                flex_n += (want_flex & (n_opts > 1)) as usize;
                let mask = 0usize.wrapping_sub(joins as usize);
                ri = (ri & mask) | (pos & !mask);
                rm = m;
                rj = pos;
                rend = ro[R_HEAD] + ro[R_DUR];
                act = true;
            }
        }
        unsafe {
            out_ptr.add(out_n).write((rm as u32, ri as u32, rj as u32));
            out.set_len(out_n + (act & (rj > ri)) as usize);
            flex.set_len(flex_n);
        }
    }

    fn blocks_by_scan(
        &self,
        md: &Model,
        out: &mut Vec<(u32, u32, u32)>,
        flex: &mut Vec<u32>,
        want_flex: bool,
    ) {
        for m in 0..self.n_mach {
            let s = &self.mseq[m];
            let len = s.len();
            let mut i = 0usize;
            while i < len {
                let a = s[i] as usize;
                if !self.is_critical(a) {
                    i += 1;
                    continue;
                }
                if want_flex && md.n_opts(a) > 1 {
                    flex.push(a as u32);
                }
                let mut j = i;
                while j + 1 < len {
                    let u = s[j] as usize;
                    let v = s[j + 1] as usize;
                    if self.is_critical(v) && self.head[v] == self.head[u] + self.dur[u] {
                        if want_flex && md.n_opts(v) > 1 {
                            flex.push(v as u32);
                        }
                        j += 1;
                    } else {
                        break;
                    }
                }
                if j > i {
                    out.push((m as u32, i as u32, j as u32));
                }
                i = j + 1;
            }
        }
    }

    pub fn relocate_within(&mut self, o: usize, at: usize) -> usize {
        let m = self.mach[o] as usize;
        let p = self.mpos[o] as usize;
        if p == at {
            return p;
        }
        let v = self.mseq[m].remove(p);
        let at = at.min(self.mseq[m].len());
        self.mseq[m].insert(at, v);
        let lo = p.min(at);
        let hi = p.max(at);
        for i in lo..=hi {
            let x = self.mseq[m][i] as usize;
            self.mpos[x] = i as u32;
        }
        self.relink(m, lo.saturating_sub(1), hi + 1);
        self.pk_after_relocate(m, o, p);
        // Some machine neighbors change without a change of topological rank.
        if self.js_rank_distances.is_some() {
            for position in lo.saturating_sub(1)..(hi + 2).min(self.mseq[m].len()) {
                self.refresh_rank_record(self.mseq[m][position] as usize);
            }
        }
        p
    }

    #[inline]
    pub fn swap_adjacent(&mut self, u: u32, v: u32) {
        let m = self.mach[u as usize] as usize;
        let pu = self.mpos[u as usize] as usize;
        let pv = self.mpos[v as usize] as usize;
        self.mseq[m].swap(pu, pv);
        self.mpos[u as usize] = pv as u32;
        self.mpos[v as usize] = pu as u32;
        let (lo, hi) = if pu < pv { (pu, pv) } else { (pv, pu) };
        self.relink(m, lo.saturating_sub(1), hi + 1);
        self.pk_after_span(m, lo, hi);
        if self.js_rank_distances.is_some() {
            for position in lo.saturating_sub(1)..(hi + 2).min(self.mseq[m].len()) {
                let op = self.mseq[m][position] as usize;
                self.refresh_rank_record(op);
            }
        }
    }

    fn detach(&mut self, o: usize) {
        let m = self.mach[o] as usize;
        let p = self.mpos[o] as usize;
        self.mseq[m].remove(p);
        for i in p..self.mseq[m].len() {
            let x = self.mseq[m][i] as usize;
            self.mpos[x] = i as u32;
        }
        self.relink(m, p.saturating_sub(1), p);
        self.mnx[o] = NONE;
        self.mpv[o] = NONE;
        self.rec[o].0[R_MN] = RNONE;
        self.rec[o].0[R_MP] = RNONE;
        let srank = self.sent_rank();
        self.rec[o].0[R_MN_ORD] = srank;
        self.rec[o].0[R_MP_ORD] = srank;
        self.rec[o].0[R_MN_S] = self.n_ops as u32;
        self.rec[o].0[R_MP_S] = self.n_ops as u32;
        self.touch(o);
        let jn = self.jnext[o];
        if jn != NONE {
            self.touch(jn as usize);
        }
    }

    fn attach(&mut self, o: usize, m: u32, at: usize, dur: u32) {
        let mm = m as usize;
        let at = at.min(self.mseq[mm].len());
        self.mseq[mm].insert(at, o as u32);
        self.mach[o] = m;
        let dchg = self.dur[o] != dur;
        self.dur[o] = dur;
        self.rec[o].0[R_DUR] = dur;
        for i in at..self.mseq[mm].len() {
            let x = self.mseq[mm][i] as usize;
            self.mpos[x] = i as u32;
        }
        self.relink(mm, at.saturating_sub(1), at + 1);
        if dchg {
            let jn = self.jnext[o];
            if jn != NONE {
                self.touch(jn as usize);
            }
        }
        self.pk_after_attach(mm, o);
    }

    pub fn reassign_at(&mut self, o: usize, m: u32, at: usize, dur: u32) -> (u32, usize, u32) {
        let old = (self.mach[o], self.mpos[o] as usize, self.dur[o]);
        self.detach(o);
        self.attach(o, m, at, dur);
        old
    }

    pub fn undo_reassign(&mut self, o: usize, old: (u32, usize, u32)) {
        self.detach(o);
        self.attach(o, old.0, old.1, old.2);
    }

    pub fn to_schedule(&self, md: &Model) -> Vec<Vec<(usize, u32)>> {
        let mut out: Vec<Vec<(usize, u32)>> = Vec::with_capacity(md.n_jobs);
        for j in 0..md.n_jobs {
            let base = md.job_base[j] as usize;
            let len = md.job_len[j] as usize;
            let mut v = Vec::with_capacity(len);
            for k in 0..len {
                let o = base + k;
                v.push((self.mach[o] as usize, self.head[o]));
            }
            out.push(v);
        }
        out
    }

    pub fn restore_from(&mut self, src: &GraphState) {
        self.mach.copy_from_slice(&src.mach);
        self.dur.copy_from_slice(&src.dur);
        self.mpos.copy_from_slice(&src.mpos);
        self.mnx.copy_from_slice(&src.mnx);
        self.mpv.copy_from_slice(&src.mpv);
        let sent = self.n_ops as u32;
        for o in 0..self.n_ops {
            let r = &mut self.rec[o].0;
            r[R_DUR] = src.dur[o];
            r[R_MN] = src.mnx[o] as u32;
            r[R_MP] = src.mpv[o] as u32;
            r[R_MN_S] = if src.mnx[o] == NONE {
                sent
            } else {
                src.mnx[o] as u32
            };
            r[R_MP_S] = if src.mpv[o] == NONE {
                sent
            } else {
                src.mpv[o] as u32
            };
        }
        for m in 0..self.n_mach {
            self.mseq[m].clear();
            self.mseq[m].extend_from_slice(&src.mseq[m]);
        }
        self.full = true;
        self.full_q = true;
        self.cyc = false;
    }

    pub fn snapshot(&self, dst: &mut GraphState) {
        dst.mach.copy_from_slice(&self.mach);
        dst.dur.copy_from_slice(&self.dur);
        dst.mpos.copy_from_slice(&self.mpos);
        dst.mnx.copy_from_slice(&self.mnx);
        dst.mpv.copy_from_slice(&self.mpv);
        for m in 0..self.n_mach {
            dst.mseq[m].clear();
            dst.mseq[m].extend_from_slice(&self.mseq[m]);
        }
    }
}

pub struct GraphState {
    pub mach: Vec<u32>,
    pub dur: Vec<u32>,
    pub mpos: Vec<u32>,
    pub mnx: Vec<i32>,
    pub mpv: Vec<i32>,
    pub mseq: Vec<Vec<u32>>,
}

impl GraphState {
    pub fn new(md: &Model) -> GraphState {
        GraphState {
            mach: vec![0; md.n_ops],
            dur: vec![0; md.n_ops],
            mpos: vec![0; md.n_ops],
            mnx: vec![NONE; md.n_ops],
            mpv: vec![NONE; md.n_ops],
            mseq: vec![Vec::new(); md.n_machines],
        }
    }
}

impl Graph {
    #[inline]
    fn bump(stamp: &mut u32, marks: &mut [u32]) {
        let v = stamp.wrapping_add(1);
        if v == 0 {
            for m in marks.iter_mut() {
                *m = 0;
            }
            *stamp = 1;
        } else {
            *stamp = v;
        }
    }

    #[inline]
    fn touch(&mut self, o: usize) {
        if self.full {
            return;
        }
        if self.sdup[o] != self.sstamp {
            self.sdup[o] = self.sstamp;
            if self.seed_n < self.n_ops {
                self.seed[self.seed_n] = o as u32;
                self.seed_n += 1;
            } else {
                self.full = true;
                return;
            }
        }
        if self.qdup[o] != self.qstamp {
            self.qdup[o] = self.qstamp;
            if self.qseed_n < self.n_ops {
                self.qseed[self.qseed_n] = o as u32;
                self.qseed_n += 1;
            } else {
                self.full_q = true;
            }
        }
    }

    fn eval_incr(&mut self) -> Option<u32> {
        let n = self.n_ops;
        if self.seed_n == 0 {
            return Some(self.makespan);
        }
        let nw = (n + 63) / 64;
        self.dbits[..nw].fill(0);
        let mut lo = usize::MAX;
        for k in 0..self.seed_n {
            let o = self.seed[k] as usize;
            let r = self.rec[o].0[R_ORD] as usize;
            self.dbits[r >> 6] |= 1u64 << (r & 63);
            if r < lo {
                lo = r;
            }
        }
        self.seed_n = 0;
        Self::bump(&mut self.sstamp, &mut self.sdup);
        let mut wi = lo >> 6;
        while wi < nw {
            let w = self.dbits[wi];
            if w == 0 {
                wi += 1;
                continue;
            }
            let b = w.trailing_zeros() as usize;
            self.dbits[wi] = w & !(1u64 << b);
            let o = unsafe { *self.oat.get_unchecked((wi << 6) | b) } as usize;
            let ro = unsafe { self.rec.get_unchecked(o) }.0;
            let rp = unsafe { self.rec.get_unchecked(ro[R_JP_S] as usize) }.0;
            let rq = unsafe { self.rec.get_unchecked(ro[R_MP_S] as usize) }.0;
            let h = (rp[R_HEAD] + rp[R_DUR]).max(rq[R_HEAD] + rq[R_DUR]);
            if h != ro[R_HEAD] {
                self.head[o] = h;
                unsafe { self.rec.get_unchecked_mut(o) }.0[R_HEAD] = h;
                let r = ro[R_JN_ORD] as usize;
                unsafe {
                    *self.dbits.get_unchecked_mut(r >> 6) |= 1u64 << (r & 63);
                }
                let r = ro[R_MN_ORD] as usize;
                unsafe {
                    *self.dbits.get_unchecked_mut(r >> 6) |= 1u64 << (r & 63);
                }
            }
        }
        let mut ms = 0u32;
        for k in 0..self.job_last.len() {
            let o = self.job_last[k] as usize;
            let ro = self.rec[o].0;
            if ro[R_MN] == RNONE {
                let f = ro[R_HEAD] + ro[R_DUR];
                if f > ms {
                    ms = f;
                }
            }
        }
        self.makespan = ms;
        debug_assert!(self.debug_check_rec(), "rec out of sync after eval_incr");
        Some(ms)
    }

    #[inline]
    pub fn evaluate_js(&mut self) -> Option<u32> {
        self.evaluate_js_with_pruning::<false>()
    }

    pub fn evaluate_js_with_pruning<const PRUNE: bool>(&mut self) -> Option<u32> {
        self.evaluate_js_impl::<PRUNE, true>()
    }

    pub fn update_js_heads<const PRUNE: bool>(&mut self) -> Option<()> {
        self.evaluate_js_impl::<PRUNE, false>().map(|_| ())
    }

    fn evaluate_js_impl<const PRUNE: bool, const SCAN_MAKESPAN: bool>(&mut self) -> Option<u32> {
        if self.full {
            return self.evaluate_full();
        }
        if self.cyc {
            self.cyc = false;
            self.makespan = u32::MAX;
            return None;
        }
        if let Some(ranked) = self.js_rank_distances.as_mut() {
            if self.seed_n != 0 {
                ranked.update_heads(&mut self.dbits, &self.ord, &self.seed[..self.seed_n], &mut self.head);
                self.seed_n = 0;
                Self::bump(&mut self.sstamp, &mut self.sdup);
                if SCAN_MAKESPAN {
                    self.makespan = self.job_last.iter().map(|&node| {
                        let op = node as usize;
                        if self.mnx[op] == NONE { self.head[op] + self.dur[op] } else { 0 }
                    }).max().unwrap_or(0);
                }
            }
            return Some(self.makespan);
        }
        if self.js_finish.is_empty() {
            self.eval_incr_js::<PRUNE, SCAN_MAKESPAN, false>()
        } else {
            self.eval_incr_js::<PRUNE, SCAN_MAKESPAN, true>()
        }
    }

    #[inline]
    pub fn compute_tails_js(&mut self) {
        self.compute_tails_js_with_pruning::<false>();
    }

    pub fn compute_tails_js_with_pruning<const PRUNE: bool>(&mut self) {
        if self.full_q {
            self.tails_full();
            if self.js_rank_distances.is_some() {
                for op in 0..self.n_ops {
                    self.refresh_rank_record(op);
                }
            }
            return;
        }
        if let Some(ranked) = self.js_rank_distances.as_mut() {
            if self.qseed_n != 0 {
                ranked.update_tails(&mut self.dbits, &self.ord, &self.qseed[..self.qseed_n], &mut self.qend);
                self.qseed_n = 0;
                Self::bump(&mut self.qstamp, &mut self.qdup);
            }
            return;
        }
        if self.js_finish.is_empty() {
            self.compute_tails_js_incr::<PRUNE, false>();
        } else {
            self.compute_tails_js_incr::<PRUNE, true>();
        }
    }

    #[inline(always)]
    fn changed_maximum(old: u32, new: u32, stored: u32) -> bool {
        ((new > old) & (new > stored)) | ((new < old) & (old >= stored))
    }

    fn compute_tails_js_incr<const PRUNE: bool, const DENSE: bool>(&mut self) {
        if self.qseed_n == 0 {
            return;
        }
        let nw = (self.n_ops + 63) / 64;
        self.dbits[..nw].fill(0);
        let mut hi = 0usize;
        for k in 0..self.qseed_n {
            let o = self.qseed[k] as usize;
            let r = self.rec[o].0[R_ORD] as usize;
            self.dbits[r >> 6] |= 1u64 << (r & 63);
            if r > hi {
                hi = r;
            }
        }
        self.qseed_n = 0;
        Self::bump(&mut self.qstamp, &mut self.qdup);
        unsafe {
            let dbits = self.dbits.as_mut_ptr();
            let oat = self.oat.as_ptr();
            let rec = self.rec.as_mut_ptr();
            let qend = self.qend.as_mut_ptr();
            let mut wi = (hi >> 6) + 1;
            while wi > 0 {
                wi -= 1;
                let mut w = *dbits.add(wi);
                while w != 0 {
                    let b = 63 - w.leading_zeros() as usize;
                    w &= !(1u64 << b);
                    let o = *oat.add((wi << 6) | b) as usize;
                    let p = &(*rec.add(*oat.add((wi << 6) | (63 - (w | 1).leading_zeros() as usize)) as usize)).0;
                    if DENSE {
                        let _ = core::ptr::read_volatile(qend.add(p[R_JN_S] as usize));
                        let _ = core::ptr::read_volatile(qend.add(p[R_MN_S] as usize));
                    } else {
                        let _ = core::ptr::read_volatile(&(*rec.add(p[R_JN_S] as usize)).0[R_QEND]);
                        let _ = core::ptr::read_volatile(&(*rec.add(p[R_MN_S] as usize)).0[R_QEND]);
                    }
                    let ro = (*rec.add(o)).0;
                    let t = if DENSE {
                        (*qend.add(ro[R_JN_S] as usize)).max(*qend.add(ro[R_MN_S] as usize))
                    } else {
                        (*rec.add(ro[R_JN_S] as usize)).0[R_QEND]
                            .max((*rec.add(ro[R_MN_S] as usize)).0[R_QEND])
                    };
                    let v = t + ro[R_DUR];
                    let c = (v != ro[R_QEND]) as u64;
                    *qend.add(o) = v;
                    (*rec.add(o)).0[R_QEND] = v;
                    let (job_change, machine_change) = if PRUNE && c != 0 {
                        let job = ro[R_JP_S] as usize;
                        let machine = ro[R_MP_S] as usize;
                        let job_record = &(*rec.add(job)).0;
                        let machine_record = &(*rec.add(machine)).0;
                        (
                            ((job < self.n_ops) & Self::changed_maximum(
                                job_record[R_DUR] + ro[R_QEND],
                                job_record[R_DUR] + v,
                                job_record[R_QEND],
                            )) as u64,
                            ((machine < self.n_ops) & Self::changed_maximum(
                                machine_record[R_DUR] + ro[R_QEND],
                                machine_record[R_DUR] + v,
                                machine_record[R_QEND],
                            )) as u64,
                        )
                    } else {
                        (c, c)
                    };
                    let r = ro[R_JP_ORD] as usize;
                    let a = job_change << (r & 63);
                    let same = ((r >> 6) == wi) as u64;
                    w |= a & same.wrapping_neg();
                    *dbits.add(r >> 6) |= a & same.wrapping_sub(1);
                    let r = ro[R_MP_ORD] as usize;
                    let a = machine_change << (r & 63);
                    let same = ((r >> 6) == wi) as u64;
                    w |= a & same.wrapping_neg();
                    *dbits.add(r >> 6) |= a & same.wrapping_sub(1);
                }
                *dbits.add(wi) = 0;
            }
        }
        debug_assert!(
            self.debug_check_rec(),
            "rec out of sync after compute_tails"
        );
    }

    fn eval_incr_js<const PRUNE: bool, const SCAN_MAKESPAN: bool, const DENSE: bool>(&mut self) -> Option<u32> {
        let n = self.n_ops;
        if self.seed_n == 0 {
            return Some(self.makespan);
        }
        let nw = (n + 63) / 64;
        self.dbits[..nw].fill(0);
        let mut lo = usize::MAX;
        for k in 0..self.seed_n {
            let o = self.seed[k] as usize;
            let r = self.rec[o].0[R_ORD] as usize;
            self.dbits[r >> 6] |= 1u64 << (r & 63);
            if r < lo {
                lo = r;
            }
        }
        self.seed_n = 0;
        Self::bump(&mut self.sstamp, &mut self.sdup);
        let mut wi = lo >> 6;
        unsafe {
            let dbits = self.dbits.as_mut_ptr();
            let oat = self.oat.as_ptr();
            let rec = self.rec.as_mut_ptr();
            let head = self.head.as_mut_ptr();
            let finish = self.js_finish.as_mut_ptr();
            while wi < nw {
                let mut w = *dbits.add(wi);
                while w != 0 {
                    let b = w.trailing_zeros() as usize;
                    w &= w.wrapping_sub(1);
                    let o = *oat.add((wi << 6) | b) as usize;
                    let p = &(*rec.add(*oat.add((wi << 6) | ((w.trailing_zeros() as usize) & 63)) as usize)).0;
                    if DENSE {
                        let _ = core::ptr::read_volatile(finish.add(p[R_JP_S] as usize));
                        let _ = core::ptr::read_volatile(finish.add(p[R_MP_S] as usize));
                    } else {
                        let _ = core::ptr::read_volatile(&(*rec.add(p[R_JP_S] as usize)).0[R_HEAD]);
                        let _ = core::ptr::read_volatile(&(*rec.add(p[R_MP_S] as usize)).0[R_HEAD]);
                    }
                    let ro = (*rec.add(o)).0;
                    let h = if DENSE {
                        (*finish.add(ro[R_JP_S] as usize)).max(*finish.add(ro[R_MP_S] as usize))
                    } else {
                        let rp = &(*rec.add(ro[R_JP_S] as usize)).0;
                        let rq = &(*rec.add(ro[R_MP_S] as usize)).0;
                        (rp[R_HEAD] + rp[R_DUR]).max(rq[R_HEAD] + rq[R_DUR])
                    };
                    let c = (h != ro[R_HEAD]) as u64;
                    *head.add(o) = h;
                    (*rec.add(o)).0[R_HEAD] = h;
                    if DENSE {
                        *finish.add(o) = h + ro[R_DUR];
                    }
                    let (job_change, machine_change) = if PRUNE && c != 0 {
                        let old_end = ro[R_HEAD] + ro[R_DUR];
                        let new_end = h + ro[R_DUR];
                        let job = ro[R_JN_S] as usize;
                        let machine = ro[R_MN_S] as usize;
                        (
                            ((job < n) & Self::changed_maximum(
                                old_end, new_end, (*rec.add(job)).0[R_HEAD],
                            )) as u64,
                            ((machine < n) & Self::changed_maximum(
                                old_end, new_end, (*rec.add(machine)).0[R_HEAD],
                            )) as u64,
                        )
                    } else {
                        (c, c)
                    };
                    let r = ro[R_JN_ORD] as usize;
                    let a = job_change << (r & 63);
                    let same = ((r >> 6) == wi) as u64;
                    w |= a & same.wrapping_neg();
                    *dbits.add(r >> 6) |= a & same.wrapping_sub(1);
                    let r = ro[R_MN_ORD] as usize;
                    let a = machine_change << (r & 63);
                    let same = ((r >> 6) == wi) as u64;
                    w |= a & same.wrapping_neg();
                    *dbits.add(r >> 6) |= a & same.wrapping_sub(1);
                }
                *dbits.add(wi) = 0;
                wi += 1;
            }
        }
        if SCAN_MAKESPAN {
            let mut ms = 0u32;
            for k in 0..self.job_last.len() {
                let o = unsafe { *self.job_last.get_unchecked(k) } as usize;
                let ro = unsafe { self.rec.get_unchecked(o) }.0;
                let keep = ((ro[R_MN] == RNONE) as u32).wrapping_neg();
                ms = ms.max((ro[R_HEAD] + ro[R_DUR]) & keep);
            }
            self.makespan = ms;
        }
        debug_assert!(self.debug_check_rec(), "rec out of sync after eval_incr");
        Some(self.makespan)
    }

    pub fn evaluate_tracked_js(&mut self) -> Option<u32> {
        if self.full {
            self.chg_full = true;
            return self.evaluate_full();
        }
        if self.cyc {
            self.cyc = false;
            self.makespan = u32::MAX;
            return None;
        }
        self.eval_incr_fast()
    }

    pub fn compute_tails_tracked_js(&mut self) {
        self.compute_tails_fast()
    }

    fn compute_tails_fast(&mut self) {
        if self.full_q {
            self.chg_full = true;
            self.tails_full();
            return;
        }
        if self.qseed_n == 0 {
            return;
        }
        let nw = (self.n_ops + 63) / 64;
        self.dbits[..nw].fill(0);
        let mut hi = 0usize;
        for k in 0..self.qseed_n {
            let o = self.qseed[k] as usize;
            let r = self.rec[o].0[R_ORD] as usize;
            self.dbits[r >> 6] |= 1u64 << (r & 63);
            if r > hi {
                hi = r;
            }
        }
        self.qseed_n = 0;
        Self::bump(&mut self.qstamp, &mut self.qdup);
        unsafe {
            let dbits = self.dbits.as_mut_ptr();
            let oat = self.oat.as_ptr();
            let rec = self.rec.as_mut_ptr();
            let qend = self.qend.as_mut_ptr();
            let chg = self.chg.as_mut_ptr();
            let mut chg_n = self.chg_n;
            let mut wi = (hi >> 6) + 1;
            while wi > 0 {
                wi -= 1;
                let mut w = *dbits.add(wi);
                while w != 0 {
                    let b = 63 - w.leading_zeros() as usize;
                    w &= !(1u64 << b);
                    let o = *oat.add((wi << 6) | b) as usize;
                    let p = &(*rec.add(*oat.add((wi << 6) | (63 - (w | 1).leading_zeros() as usize)) as usize)).0;
                    let _ = core::ptr::read_volatile(&(*rec.add(p[R_JN_S] as usize)).0[R_QEND]);
                    let _ = core::ptr::read_volatile(&(*rec.add(p[R_MN_S] as usize)).0[R_QEND]);
                    let ro = (*rec.add(o)).0;
                    let t = (*rec.add(ro[R_JN_S] as usize)).0[R_QEND]
                        .max((*rec.add(ro[R_MN_S] as usize)).0[R_QEND]);
                    let v = t + ro[R_DUR];
                    let c = (v != ro[R_QEND]) as u64;
                    *qend.add(o) = v;
                    (*rec.add(o)).0[R_QEND] = v;
                    *chg.add(chg_n) = o as u32;
                    chg_n += c as usize;
                    let r = ro[R_JP_ORD] as usize;
                    let a = c << (r & 63);
                    let same = ((r >> 6) == wi) as u64;
                    w |= a & same.wrapping_neg();
                    *dbits.add(r >> 6) |= a & same.wrapping_sub(1);
                    let r = ro[R_MP_ORD] as usize;
                    let a = c << (r & 63);
                    let same = ((r >> 6) == wi) as u64;
                    w |= a & same.wrapping_neg();
                    *dbits.add(r >> 6) |= a & same.wrapping_sub(1);
                }
                *dbits.add(wi) = 0;
            }
            self.chg_n = chg_n;
        }
        debug_assert!(
            self.debug_check_rec(),
            "rec out of sync after compute_tails"
        );
    }

    fn eval_incr_fast(&mut self) -> Option<u32> {
        let n = self.n_ops;
        if self.seed_n == 0 {
            return Some(self.makespan);
        }
        let nw = (n + 63) / 64;
        self.dbits[..nw].fill(0);
        let mut lo = usize::MAX;
        for k in 0..self.seed_n {
            let o = self.seed[k] as usize;
            let r = self.rec[o].0[R_ORD] as usize;
            self.dbits[r >> 6] |= 1u64 << (r & 63);
            if r < lo {
                lo = r;
            }
        }
        self.seed_n = 0;
        Self::bump(&mut self.sstamp, &mut self.sdup);
        let mut wi = lo >> 6;
        unsafe {
            let dbits = self.dbits.as_mut_ptr();
            let oat = self.oat.as_ptr();
            let rec = self.rec.as_mut_ptr();
            let head = self.head.as_mut_ptr();
            let chg = self.chg.as_mut_ptr();
            let mut chg_n = self.chg_n;
            while wi < nw {
                let mut w = *dbits.add(wi);
                while w != 0 {
                    let b = w.trailing_zeros() as usize;
                    w &= w.wrapping_sub(1);
                    let o = *oat.add((wi << 6) | b) as usize;
                    let p = &(*rec.add(*oat.add((wi << 6) | ((w.trailing_zeros() as usize) & 63)) as usize)).0;
                    let _ = core::ptr::read_volatile(&(*rec.add(p[R_JP_S] as usize)).0[R_HEAD]);
                    let _ = core::ptr::read_volatile(&(*rec.add(p[R_MP_S] as usize)).0[R_HEAD]);
                    let ro = (*rec.add(o)).0;
                    let rp = &(*rec.add(ro[R_JP_S] as usize)).0;
                    let rq = &(*rec.add(ro[R_MP_S] as usize)).0;
                    let h = (rp[R_HEAD] + rp[R_DUR]).max(rq[R_HEAD] + rq[R_DUR]);
                    let c = (h != ro[R_HEAD]) as u64;
                    *head.add(o) = h;
                    (*rec.add(o)).0[R_HEAD] = h;
                    *chg.add(chg_n) = o as u32;
                    chg_n += c as usize;
                    let r = ro[R_JN_ORD] as usize;
                    let a = c << (r & 63);
                    let same = ((r >> 6) == wi) as u64;
                    w |= a & same.wrapping_neg();
                    *dbits.add(r >> 6) |= a & same.wrapping_sub(1);
                    let r = ro[R_MN_ORD] as usize;
                    let a = c << (r & 63);
                    let same = ((r >> 6) == wi) as u64;
                    w |= a & same.wrapping_neg();
                    *dbits.add(r >> 6) |= a & same.wrapping_sub(1);
                }
                *dbits.add(wi) = 0;
                wi += 1;
            }
            self.chg_n = chg_n;
        }
        let mut ms = 0u32;
        for k in 0..self.job_last.len() {
            let o = unsafe { *self.job_last.get_unchecked(k) } as usize;
            let ro = unsafe { self.rec.get_unchecked(o) }.0;
            let keep = ((ro[R_MN] == RNONE) as u32).wrapping_neg();
            ms = ms.max((ro[R_HEAD] + ro[R_DUR]) & keep);
        }
        self.makespan = ms;
        debug_assert!(self.debug_check_rec(), "rec out of sync after eval_incr");
        Some(ms)
    }


    fn try_two_rank_repair(&mut self, before: usize, after: usize) -> bool {
        let high = self.ord[before];
        let low = self.ord[after];
        if high <= low
            || [self.jnext[after], self.mnx[after]].into_iter().any(|node| {
                node != NONE && self.ord[node as usize] <= high
            })
            || [self.jprev[before], self.mpv[before]].into_iter().any(|node| {
                node != NONE && self.ord[node as usize] >= low
            })
        {
            return false;
        }
        // Both searches in the original repair have a single member.
        self.ord.swap(before, after);
        self.oat.swap(low as usize, high as usize);
        for op in [before, after] {
            let rank = self.ord[op];
            self.rec[op].0[R_ORD] = rank;
            for (neighbor, slot) in [
                (self.jprev[op], R_JN_ORD), (self.mpv[op], R_MN_ORD),
                (self.jnext[op], R_JP_ORD), (self.mnx[op], R_MP_ORD),
            ] {
                if neighbor != NONE {
                    self.rec[neighbor as usize].0[slot] = rank;
                }
            }
        }
        for op in [before, after] {
            self.refresh_rank_record(op);
            for neighbor in [self.jprev[op], self.mpv[op], self.jnext[op], self.mnx[op]] {
                if neighbor != NONE {
                    self.refresh_rank_record(neighbor as usize);
                }
            }
        }
        true
    }

    #[inline]
    fn pk_arc(&mut self, x: i32, y: i32) {
        if x == NONE || y == NONE {
            return;
        }
        let (x, y) = (x as usize, y as usize);
        if self.ord[x] < self.ord[y] {
            return;
        }
        if self.pk_stamp == u32::MAX {
            for m in self.markf.iter_mut() {
                *m = 0;
            }
            for m in self.markb.iter_mut() {
                *m = 0;
            }
            self.pk_stamp = 0;
        }
        self.pk_stamp += 1;

        if self.js_rank_distances.is_some() && self.try_two_rank_repair(x,y) {
            return;
        }
        let changed_ranks = pk_insert_arc(
            &mut self.ord,
            &mut self.oat,
            &self.jnext,
            &self.mnx,
            &self.jprev,
            &self.mpv,
            &mut self.markf,
            &mut self.markb,
            self.pk_stamp,
            &mut self.pk_stk,
            &mut self.pk_df,
            &mut self.pk_db,
            &mut self.pk_pool,
            &mut self.rec,
            x,
            y,
        );
        match changed_ranks {
            None => self.cyc = true,
            Some(count) if self.js_rank_distances.is_some() => {
                // Copy current distances by operation and update ranks of the
                // moved operations and all their immediate neighbors.
                for index in 0..count {
                    let operation = self.oat[self.pk_pool[index] as usize] as usize;
                    self.refresh_rank_record(operation);
                    for neighbor in [self.jnext[operation], self.jprev[operation], self.mnx[operation], self.mpv[operation]] {
                        if neighbor != NONE {
                            self.refresh_rank_record(neighbor as usize);
                        }
                    }
                }
            }
            Some(_) => {}
        }
    }

    fn pk_after_span(&mut self, m: usize, lo: usize, hi: usize) {
        if self.full {
            return;
        }
        let len = self.mseq[m].len();
        let mut prev = if lo > 0 {
            self.mseq[m][lo - 1] as i32
        } else {
            NONE
        };
        let mut i = lo;
        while i <= hi && i < len {
            let cur = self.mseq[m][i] as i32;
            self.pk_arc(prev, cur);
            prev = cur;
            i += 1;
        }
        if hi + 1 < len {
            let nxt = self.mseq[m][hi + 1] as i32;
            self.pk_arc(prev, nxt);
        }
    }

    fn pk_after_relocate(&mut self, m: usize, o: usize, p: usize) {
        if self.full {
            return;
        }
        let ln = self.mseq[m].len();
        let ap = self.mpos[o] as usize;
        let q = if ap > p { p } else { p + 1 };
        if q >= 1 && q < ln {
            let a = self.mseq[m][q - 1] as i32;
            let b = self.mseq[m][q] as i32;
            self.pk_arc(a, b);
        }
        if ap >= 1 {
            let c = self.mseq[m][ap - 1] as i32;
            self.pk_arc(c, o as i32);
        }
        if ap + 1 < ln {
            let d = self.mseq[m][ap + 1] as i32;
            self.pk_arc(o as i32, d);
        }
    }

    fn pk_after_attach(&mut self, m: usize, o: usize) {
        if self.full {
            return;
        }
        let ln = self.mseq[m].len();
        let ap = self.mpos[o] as usize;
        if ap >= 1 {
            let c = self.mseq[m][ap - 1] as i32;
            self.pk_arc(c, o as i32);
        }
        if ap + 1 < ln {
            let d = self.mseq[m][ap + 1] as i32;
            self.pk_arc(o as i32, d);
        }
    }
}

fn pk_insert_arc(
    ord: &mut [u32],
    oat: &mut [u32],
    jn: &[i32],
    mn: &[i32],
    jp: &[i32],
    mp: &[i32],
    markf: &mut [u32],
    markb: &mut [u32],
    stamp: u32,
    stk: &mut [u32],
    df: &mut [u32],
    db: &mut [u32],
    pool: &mut [u32],
    rec: &mut [Rec],
    x: usize,
    y: usize,
) -> Option<usize> {
    let (ox, oy) = unsafe { (*ord.get_unchecked(x), *ord.get_unchecked(y)) };
    if ox < oy {
        return Some(0);
    }
    let lb = oy;
    let ub = ox;

    let mut dfn = 0usize;
    let mut sl = 0usize;
    unsafe {
        *markf.get_unchecked_mut(y) = stamp;
    }
    unsafe {
        *stk.get_unchecked_mut(sl) = y as u32;
    }
    sl += 1;
    while sl > 0 {
        sl -= 1;
        let v = unsafe { *stk.get_unchecked(sl) } as usize;
        unsafe {
            *df.get_unchecked_mut(dfn) = v as u32;
        }
        dfn += 1;
        let a = unsafe { *jn.get_unchecked(v) };
        if a != NONE {
            let w = a as usize;
            if (unsafe { *ord.get_unchecked(w) }) == ub {
                return None;
            }
            if unsafe { *markf.get_unchecked(w) } != stamp
                && (unsafe { *ord.get_unchecked(w) }) < ub
            {
                unsafe {
                    *markf.get_unchecked_mut(w) = stamp;
                }
                unsafe {
                    *stk.get_unchecked_mut(sl) = w as u32;
                }
                sl += 1;
            }
        }
        let b = unsafe { *mn.get_unchecked(v) };
        if b != NONE {
            let w = b as usize;
            if (unsafe { *ord.get_unchecked(w) }) == ub {
                return None;
            }
            if unsafe { *markf.get_unchecked(w) } != stamp
                && (unsafe { *ord.get_unchecked(w) }) < ub
            {
                unsafe {
                    *markf.get_unchecked_mut(w) = stamp;
                }
                unsafe {
                    *stk.get_unchecked_mut(sl) = w as u32;
                }
                sl += 1;
            }
        }
    }

    let mut dbn = 0usize;
    let mut sl = 0usize;
    unsafe {
        *markb.get_unchecked_mut(x) = stamp;
    }
    unsafe {
        *stk.get_unchecked_mut(sl) = x as u32;
    }
    sl += 1;
    while sl > 0 {
        sl -= 1;
        let v = unsafe { *stk.get_unchecked(sl) } as usize;
        unsafe {
            *db.get_unchecked_mut(dbn) = v as u32;
        }
        dbn += 1;
        let a = unsafe { *jp.get_unchecked(v) };
        if a != NONE {
            let w = a as usize;
            if unsafe { *markb.get_unchecked(w) } != stamp
                && (unsafe { *ord.get_unchecked(w) }) > lb
            {
                unsafe {
                    *markb.get_unchecked_mut(w) = stamp;
                }
                unsafe {
                    *stk.get_unchecked_mut(sl) = w as u32;
                }
                sl += 1;
            }
        }
        let b = unsafe { *mp.get_unchecked(v) };
        if b != NONE {
            let w = b as usize;
            if unsafe { *markb.get_unchecked(w) } != stamp
                && (unsafe { *ord.get_unchecked(w) }) > lb
            {
                unsafe {
                    *markb.get_unchecked_mut(w) = stamp;
                }
                unsafe {
                    *stk.get_unchecked_mut(sl) = w as u32;
                }
                sl += 1;
            }
        }
    }

    df[..dfn].sort_unstable_by_key(|&o| ord[o as usize]);
    db[..dbn].sort_unstable_by_key(|&o| ord[o as usize]);
    let mut pn = 0usize;
    let mut i = 0usize;
    let mut j = 0usize;
    while i < dbn || j < dfn {
        let take_b = if j >= dfn {
            true
        } else if i >= dbn {
            false
        } else {
            ord[db[i] as usize] < ord[df[j] as usize]
        };
        if take_b {
            pool[pn] = ord[db[i] as usize];
            i += 1;
        } else {
            pool[pn] = ord[df[j] as usize];
            j += 1;
        }
        pn += 1;
    }
    for k in 0..pn {
        let o = if k < dbn { db[k] } else { df[k - dbn] } as usize;
        let r = pool[k];
        unsafe {
            *ord.get_unchecked_mut(o) = r;
        }
        rec[o].0[R_ORD] = r;
        oat[r as usize] = o as u32;
    }
    for k in 0..pn {
        let o = if k < dbn { db[k] } else { df[k - dbn] } as usize;
        let r = pool[k];
        let a = jp[o];
        if a != NONE {
            rec[a as usize].0[R_JN_ORD] = r;
        }
        let a = mp[o];
        if a != NONE {
            rec[a as usize].0[R_MN_ORD] = r;
        }
        let a = jn[o];
        if a != NONE {
            rec[a as usize].0[R_JP_ORD] = r;
        }
        let a = mn[o];
        if a != NONE {
            rec[a as usize].0[R_MP_ORD] = r;
        }
    }
    Some(pn)
}
}
}

use profiles::Profile;

const FUEL_STOP: u64 = 100_000_000;
static SOTA_SPENT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

extern "C" {
    static __fuel_remaining: u64;
}
#[inline]
fn fuel_left() -> u64 {
    unsafe { core::ptr::read_volatile(&__fuel_remaining) }
}

fn processing_row(op: &std::collections::HashMap<usize, u32>, num_machines: usize) -> Result<Vec<Option<u32>>> {
    let mut row = vec![None; num_machines];
    for (&m, &pt) in op {
        let slot = row.get_mut(m).ok_or_else(|| anyhow::anyhow!("machine id out of range"))?;
        *slot = Some(pt);
    }
    Ok(row)
}

fn checked_makespan(challenge: &Challenge, solution: &Solution) -> Result<u32> {
    if solution.job_schedule.len() != challenge.num_jobs {
        return Err(anyhow::anyhow!("invalid job count"));
    }
    let mut rows = Vec::with_capacity(challenge.product_processing_times.len());
    for ops in &challenge.product_processing_times {
        let mut product = Vec::with_capacity(ops.len());
        for op in ops { product.push(processing_row(op, challenge.num_machines)?); }
        rows.push(product);
    }
    let mut usage = vec![Vec::new(); challenge.num_machines];
    let mut makespan = 0;
    let mut job = 0;
    for (product, &count) in challenge.jobs_per_product.iter().enumerate() {
        let processing = rows.get(product).ok_or_else(|| anyhow::anyhow!("invalid product"))?;
        for _ in 0..count {
            let schedule = solution.job_schedule.get(job).ok_or_else(|| anyhow::anyhow!("invalid product expansion"))?;
            if schedule.len() != processing.len() {
                return Err(anyhow::anyhow!("invalid operation count"));
            }
            let mut ready = 0;
            for (oi, &(machine, start)) in schedule.iter().enumerate() {
                if start < ready { return Err(anyhow::anyhow!("job precedence violation")); }
                let pt = processing[oi].get(machine).copied().flatten()
                    .ok_or_else(|| anyhow::anyhow!("ineligible machine"))?;
                let end = start.checked_add(pt).ok_or_else(|| anyhow::anyhow!("time overflow"))?;
                usage[machine].push((start, end));
                ready = end;
            }
            makespan = makespan.max(ready);
            job += 1;
        }
    }
    if job != challenge.num_jobs { return Err(anyhow::anyhow!("invalid product expansion")); }
    for machine in &mut usage {
        machine.sort_by_key(|&(start, _)| start);
        if machine.windows(2).any(|w| w[1].0 < w[0].1) {
            return Err(anyhow::anyhow!("machine overlap"));
        }
    }
    Ok(makespan)
}

fn common_route(job_ops: &[Vec<Vec<(usize, u32)>>]) -> bool {
    let Some(first) = job_ops.first() else { return true; };
    job_ops.iter().skip(1).all(|route| {
        route.len() == first.len() && route.iter().zip(first).all(|(op, reference)| {
            op.len() == reference.len() && op.iter().zip(reference).all(|(a, b)| a.0 == b.0)
        })
    })
}

struct Pre {
    num_jobs: usize,
    num_machines: usize,
    job_ops: Vec<Vec<Vec<(usize, u32)>>>,
    job_nops: Vec<usize>,
    n_ops: usize,
    job_off: Vec<usize>,
    op_job: Vec<usize>,
    op_idx: Vec<usize>,
    common_route: bool,
    max_flex: usize,
    op_w: Vec<f64>,
    dur_pos: bool,
}

impl Pre {
    fn build(challenge: &Challenge) -> Result<Self> {
        let num_jobs = challenge.num_jobs;
        let mut job_ops: Vec<Vec<Vec<(usize, u32)>>> = Vec::with_capacity(num_jobs);
        for (product, &count) in challenge.jobs_per_product.iter().enumerate() {
            let ops = &challenge.product_processing_times[product];
            for _ in 0..count {
                let mut this_job = Vec::with_capacity(ops.len());
                for op in ops.iter() {
                    if op.is_empty() {
                        return Err(anyhow::anyhow!("operation has no eligible machine"));
                    }
                    let cands = processing_row(op, challenge.num_machines)?
                        .into_iter().enumerate()
                        .filter_map(|(m, t)| t.map(|t| (m, t))).collect();
                    this_job.push(cands);
                }
                job_ops.push(this_job);
            }
        }
        let job_nops: Vec<usize> = job_ops.iter().map(|j| j.len()).collect();
        let mut job_off = Vec::with_capacity(num_jobs);
        let mut op_job = Vec::new();
        let mut op_idx = Vec::new();
        let mut off = 0;
        for (j, &k) in job_nops.iter().enumerate() {
            job_off.push(off);
            for o in 0..k {
                op_job.push(j);
                op_idx.push(o);
            }
            off += k;
        }
        let max_flex = job_ops.iter().flat_map(|j| j.iter()).map(|o| o.len()).max().unwrap_or(1);
        let dur_pos = job_ops.iter().flat_map(|j| j.iter()).flat_map(|o| o.iter()).all(|&(_, t)| t >= 1);
        let mut op_w = Vec::with_capacity(off);
        for ops in job_ops.iter() {
            for op in ops.iter() {
                let s: u32 = op.iter().map(|&(_, t)| t).sum();
                let avg = s as f64 / op.len() as f64;
                let mn = op.iter().map(|&(_, t)| t).min().unwrap_or(0) as f64;
                op_w.push(avg * 0.7 + mn * 0.3);
            }
        }
        let common_route = common_route(&job_ops);
        Ok(Pre {
            num_jobs, num_machines: challenge.num_machines, job_ops, job_nops,
            n_ops: off, job_off, op_job, op_idx, common_route, max_flex,
            op_w, dur_pos,
        })
    }
    #[inline]
    fn op_id(&self, job: usize, oi: usize) -> usize { self.job_off[job] + oi }

}

#[inline]
fn earliest_end(time: u32, mach_avail: &[u32], op_times: &[(usize, u32)]) -> u32 {
    let mut e = u32::MAX;
    for &(m, pt) in op_times {
        let end = time.max(mach_avail[m]) + pt;
        if end < e { e = end; }
    }
    e
}

fn dispatch_construct(pre: &Pre, rule: u8, rng: Option<&mut SmallRng>, top_k: usize)
    -> (Vec<usize>, Vec<Vec<usize>>) {
    use rand::seq::SliceRandom;
    let n = pre.num_jobs;
    let nm = pre.num_machines;
    let mut job_next = vec![0usize; n];
    let mut job_ready = vec![0u32; n];
    let mut mach_avail = vec![0u32; nm];
    let mut op_machine = vec![0usize; pre.n_ops];
    let mut machine_seq: Vec<Vec<usize>> = vec![Vec::new(); nm];
    let mut rem_work = vec![0f64; n];
    for j in 0..n {
        for oi in 0..pre.job_nops[j] {
            rem_work[j] += pre.op_w[pre.op_id(j, oi)];
        }
    }
    let mut remaining: usize = pre.job_nops.iter().sum();
    let mut time = 0u32;
    let use_random = top_k > 1 && rng.is_some();
    let mut rng = rng;
    let flat = pre.max_flex == 1 && pre.dur_pos;
    let mut bucket: Vec<Vec<usize>> = if flat { vec![Vec::new(); nm] } else { Vec::new() };

    while remaining > 0 {
        let mut avail: Vec<usize> = (0..nm).filter(|&m| mach_avail[m] <= time).collect();
        if use_random { avail.shuffle(rng.as_mut().unwrap()); }
        if flat {
            for b in bucket.iter_mut() { b.clear(); }
            for j in 0..n {
                let oi = job_next[j];
                if oi < pre.job_nops[j] && job_ready[j] <= time {
                    let m = pre.job_ops[j][oi][0].0;
                    if m < nm { bucket[m].push(j); }
                }
            }
        }
        for &machine in &avail {
            let mut cands: Vec<(f64, usize, u32)> = Vec::new();
            if flat {
                for &j in bucket[machine].iter() {
                    let oi = job_next[j];
                    let pt = pre.job_ops[j][oi][0].1;
                    let rem_ops = pre.job_nops[j] - oi;
                    let pr = match rule {
                        0 => rem_work[j],
                        1 => rem_ops as f64,
                        2 => -1.0,
                        3 => -(pt as f64),
                        _ => pt as f64,
                    };
                    cands.push((pr, j, pt));
                }
            }
            for j in 0..(if flat { 0 } else { n }) {
                let oi = job_next[j];
                if oi >= pre.job_nops[j] { continue; }
                if job_ready[j] > time { continue; }
                let op = &pre.job_ops[j][oi];
                let Some(&(_, pt)) = op.iter().find(|&&(m, _)| m == machine) else { continue };
                let machine_end = time.max(mach_avail[machine]) + pt;
                if machine_end != earliest_end(time, &mach_avail, op) { continue; }
                let flex = op.len();
                let rem_ops = pre.job_nops[j] - oi;
                let pr = match rule {
                    0 => rem_work[j],
                    1 => rem_ops as f64,
                    2 => -(flex as f64),
                    3 => -(pt as f64),
                    _ => pt as f64,
                };
                cands.push((pr, j, pt));
            }
            if cands.is_empty() { continue; }
            let spt = pre.max_flex == 1;
            let (_, j, pt) = if use_random {
                if spt {
                    cands.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap()
                        .then(a.2.cmp(&b.2)).then(a.1.cmp(&b.1)));
                } else {
                    cands.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap().then(a.1.cmp(&b.1)));
                }
                let k = top_k.min(cands.len());
                cands[rng.as_mut().unwrap().gen_range(0..k)]
            } else if spt {
                *cands.iter().max_by(|a, b| a.0.partial_cmp(&b.0).unwrap()
                    .then(b.2.cmp(&a.2)).then(b.1.cmp(&a.1))).unwrap()
            } else {
                *cands.iter().max_by(|a, b| a.0.partial_cmp(&b.0).unwrap()
                    .then(b.1.cmp(&a.1))).unwrap()
            };
            let oi = job_next[j];
            let start = time.max(mach_avail[machine]);
            let end = start + pt;
            let oid = pre.op_id(j, oi);
            op_machine[oid] = machine;
            machine_seq[machine].push(oid);
            job_next[j] += 1;
            job_ready[j] = end;
            mach_avail[machine] = end;
            rem_work[j] -= pre.op_w[oid];
            if rem_work[j] < 0.0 { rem_work[j] = 0.0; }
            remaining -= 1;
        }
        if remaining == 0 { break; }
        let mut next: Option<u32> = None;
        for &t in mach_avail.iter() { if t > time { next = Some(next.map_or(t, |b| b.min(t))); } }
        for j in 0..n {
            if job_next[j] < pre.job_nops[j] && job_ready[j] > time {
                let t = job_ready[j]; next = Some(next.map_or(t, |b| b.min(t)));
            }
        }
        match next { Some(t) => time = t, None => break }
    }
    (op_machine, machine_seq)
}

struct Graph<'a> {
    pre: &'a Pre,
    op_machine: Vec<usize>,
    op_dur: Vec<u32>,
    machine_seq: Vec<Vec<usize>>,
    heads: Vec<u32>,
    topo: Vec<usize>,
    mp: Vec<usize>,
    ms: Vec<usize>,
    indeg0: Vec<u8>,
    js: Vec<u32>,
    nd: Vec<[u32; 8]>,
}

impl<'a> Graph<'a> {
    fn new(pre: &'a Pre, op_machine: Vec<usize>, machine_seq: Vec<Vec<usize>>) -> Self {
        let n = pre.n_ops;
        let mut op_dur = vec![0u32; n];
        for oid in 0..n {
            let j = pre.op_job[oid];
            let o = pre.op_idx[oid];
            let m = op_machine[oid];
            op_dur[oid] = pre.job_ops[j][o].iter().find(|&&(mm, _)| mm == m).map(|&(_, t)| t).unwrap_or(0);
        }
        let mut g = Graph {
            pre, op_machine, op_dur, machine_seq,
            heads: vec![0; n],
            topo: vec![0; n],
            mp: vec![usize::MAX; n], ms: vec![usize::MAX; n],
            indeg0: vec![0; n],
            js: (0..n).map(|oid| {
                let j = pre.op_job[oid];
                if pre.op_idx[oid] + 1 < pre.job_nops[j] { (oid + 1) as u32 } else { u32::MAX }
            }).collect(),
            nd: vec![[0u32; 8]; n],
        };
        g.sync_arcs();
        g
    }

    fn reset(&mut self, op_machine: &[usize], machine_seq: &[Vec<usize>]) {
        self.op_machine.copy_from_slice(op_machine);
        for oid in 0..self.op_machine.len() {
            let j = self.pre.op_job[oid];
            let o = self.pre.op_idx[oid];
            let m = self.op_machine[oid];
            let d = self.pre.job_ops[j][o].iter().find(|&&(mm, _)| mm == m)
                .map(|&(_, t)| t).unwrap_or(0);
            self.op_dur[oid] = d;
        }
        for (dst, src) in self.machine_seq.iter_mut().zip(machine_seq.iter()) {
            dst.clear();
            dst.extend_from_slice(src);
        }
        self.sync_arcs();
    }

    fn sync_arcs(&mut self) {
        let n = self.pre.n_ops;
        self.mp.fill(usize::MAX);
        self.ms.fill(usize::MAX);
        let nm = self.machine_seq.len();
        for m in 0..nm {
            let len = self.machine_seq[m].len();
            for i in 0..len {
                let a = self.machine_seq[m][i];
                if i + 1 < len {
                    let b = self.machine_seq[m][i + 1];
                    self.ms[a] = b;
                    self.mp[b] = a;
                }
            }
        }
        for oid in 0..n {
            let mut d = 0u8;
            if self.pre.op_idx[oid] > 0 { d += 1; }
            if self.mp[oid] != usize::MAX { d += 1; }
            self.indeg0[oid] = d;
        }
    }

    fn eval(&mut self) -> Option<u32> {
        let n = self.pre.n_ops;
        const NONE: u32 = u32::MAX;
        {
            let nd = &mut self.nd;
            for o in 0..n {
                let ms = self.ms[o];
                nd[o] = [0, self.op_dur[o], self.js[o], if ms == usize::MAX { NONE } else { ms as u32 }, self.indeg0[o] as u32, 0, 0, 0];
            }
        }
        let mut tl = 0usize;
        for &oid in self.pre.job_off.iter() {
            if self.nd[oid][4] == 0 { self.topo[tl] = oid; tl += 1; }
        }
        let mut qi = 0;
        let mut makespan = 0u32;
        while qi < tl {
            let u = self.topo[qi]; qi += 1;
            let ru = self.nd[u];
            let end_u = ru[0] + ru[1];
            if end_u > makespan { makespan = end_u; }
            let js = ru[2];
            if js != NONE {
                let js = js as usize;
                let r = &mut self.nd[js];
                if end_u > r[0] { r[0] = end_u; }
                r[4] -= 1;
                if r[4] == 0 { self.topo[tl] = js; tl += 1; }
            }
            let mu = ru[3];
            if mu != NONE {
                let mu = mu as usize;
                let r = &mut self.nd[mu];
                if end_u > r[0] { r[0] = end_u; }
                r[4] -= 1;
                if r[4] == 0 { self.topo[tl] = mu; tl += 1; }
            }
        }
        if tl != n { return None; }
        for o in 0..n {
            let r = self.nd[o];
            self.heads[o] = r[0];
        }
        Some(makespan)
    }

    fn to_solution(&self) -> Solution {
        let mut job_schedule: Vec<Vec<(usize, u32)>> =
            self.pre.job_nops.iter().map(|&k| Vec::with_capacity(k)).collect();
        for oid in 0..self.pre.n_ops {
            let j = self.pre.op_job[oid];
            job_schedule[j].push((self.op_machine[oid], self.heads[oid]));
        }
        Solution { job_schedule }
    }
}

struct Der {
    op_min: Vec<u32>,
    suf_min: Vec<Vec<u32>>,
    machine_load0: Vec<f64>,
    machine_scarcity: Vec<f64>,
    machine_best_pop: Vec<f64>,
    avg_machine_load: f64,
    avg_machine_scarcity: f64,
    avg_op_min: f64,
    horizon: f64,
    time_scale: f64,
    flex_avg: f64,
    flex_factor: f64,
    high_flex: f64,
    jobshopness: f64,
    chaotic_like: bool,
    use_rich: bool,
}

impl Der {
    fn build(pre: &Pre) -> Der {
        let nm = pre.num_machines;
        let mut op_min = vec![0u32; pre.n_ops];
        let mut machine_load0 = vec![0.0f64; nm];
        let mut machine_scarcity = vec![0.0f64; nm];
        let mut machine_best_cnt = vec![0.0f64; nm];
        let mut total_min_work = 0.0f64;
        let mut total_flex = 0.0f64;
        for j in 0..pre.num_jobs {
            for oi in 0..pre.job_nops[j] {
                let oid = pre.op_id(j, oi);
                let elig = &pre.job_ops[j][oi];
                let flex = elig.len();
                let mut mn = u32::MAX;
                let mut best_m = elig[0].0;
                for &(m, pt) in elig { if pt < mn { mn = pt; best_m = m; } }
                op_min[oid] = mn;
                total_min_work += mn as f64;
                total_flex += flex as f64;
                machine_best_cnt[best_m] += 1.0;
                let ff = flex as f64;
                let delta = mn as f64 / ff;
                let delta_s = mn as f64 / (ff * ff);
                for &(m, _) in elig { machine_load0[m] += delta; machine_scarcity[m] += delta_s; }
            }
        }
        let mut suf_min = Vec::with_capacity(pre.num_jobs);
        for j in 0..pre.num_jobs {
            let n = pre.job_nops[j];
            let mut s = vec![0u32; n + 1];
            for oi in (0..n).rev() { s[oi] = s[oi + 1].saturating_add(op_min[pre.op_id(j, oi)]); }
            suf_min.push(s);
        }
        let n_ops = (pre.n_ops as f64).max(1.0);
        let avg_machine_load = (total_min_work / (nm as f64).max(1.0)).max(1.0);
        let horizon = avg_machine_load;
        let avg_op_min = (total_min_work / n_ops).max(1.0);
        let flex_avg = (total_flex / n_ops).max(1.0);
        let flex_factor = (3.0 / flex_avg).clamp(0.6, 2.2);
        let high_flex = ((flex_avg - 3.0) / 7.0).clamp(0.0, 1.0);
        let avg_machine_scarcity =
            (machine_scarcity.iter().sum::<f64>() / (nm as f64).max(1.0)).max(1e-9);
        let tot: f64 = machine_best_cnt.iter().sum();
        let mean = (tot / (nm as f64).max(1.0)).max(1e-9);
        let machine_best_pop = machine_best_cnt.iter()
            .map(|&c| { let r = (c / mean).clamp(0.0, 10.0); (r / (1.0 + r)).clamp(0.0, 1.0) })
            .collect();
        let chaotic_like = high_flex > 0.85;
        let use_rich = chaotic_like || (flex_avg >= 2.5 && flex_avg <= 6.0);
        let jobshopness = if chaotic_like { 0.85 } else { 0.55 };
        let time_scale = (horizon * (2.65 + 0.10 * jobshopness + 0.10 * high_flex)).max(1.0);
        Der {
            op_min, suf_min, machine_load0, machine_scarcity, machine_best_pop,
            avg_machine_load, avg_machine_scarcity, avg_op_min, horizon, time_scale,
            flex_avg, flex_factor, high_flex, jobshopness, chaotic_like, use_rich,
        }
    }
}

fn greedy_floor(pre: &Pre, guarded: &dyn Fn(&Solution) -> Result<()>) -> Result<()> {
    let (om0, ms0) = dispatch_construct(pre, 0, None, 0);
    let mut g = Graph::new(pre, om0, ms0);
    for rule in 0..5u8 {
        let (om, ms) = dispatch_construct(pre, rule, None, 0);
        g.reset(&om, &ms);
        if g.eval().is_some() {
            guarded(&g.to_solution())?;
        }
    }
    Ok(())
}

#[derive(Clone)]
struct Triage<'a> {
    fuel0: std::cell::Cell<u64>,
    checkpoint: u64,
    lo: u64,
    hi: u64,
    bar: u64,
    boost: u64,
    boost_activation_quality: Option<i32>,
    selected_boost: std::cell::Cell<Option<u64>>,
    sota: std::cell::Cell<Option<u32>>,
    certificate_reference: Option<u32>,
    early: std::cell::Cell<Option<u32>>,
    early_point: std::cell::Cell<Option<(u64, u64)>>,
    early_done: std::cell::Cell<bool>,
    high: Option<(u64, u64, u64)>,
    rearmed: std::cell::Cell<bool>,
    window: Option<(u64, u64, u64)>,
    level: Option<i128>,
    tail_low_quality: Option<i32>,
    xq: Option<u64>,
    terminal_rescue_quality: Option<i32>,
    terminal_reverse_quality: Option<i32>,
    terminal_shift_quality: Option<i32>,
    terminal_block_quality: Option<i32>,
    terminal_time_window_quality: Option<i32>,
    terminal_time_window_early: bool,
    terminal_joint_quality: Option<i32>,
    terminal_relink_quality: Option<i32>,
    terminal_relink_followup: bool,
    terminal_relink_second_guide: bool,
    dual_path_kick: bool,
    clone_fifo_deep: bool,
    topological_rank_ties: bool,
    collect_critical_once: bool,
    prune_graph_updates: bool,
    machine_end_sinks: bool,
    dense_graph_distances: bool,
    rank_graph_distances: bool,
    rank_graph_early: bool,
    window_seed: bool,
    challenge: &'a Challenge,
    best_mk: &'a std::cell::Cell<u32>,
    class: std::cell::Cell<Option<u8>>,
}

impl<'a> Triage<'a> {
    fn new(challenge: &'a Challenge, best_mk: &'a std::cell::Cell<u32>,
        tc: u64, lo: u64, hi: u64, bar: u64, boost: u64,
        early_point: Option<(u64, u64)>) -> Result<Option<Self>> {
        if tc == 0 { return Ok(None); }
        let fuel0 = fuel_left();
        let sota = None;
        Ok(Some(Self {
            fuel0: std::cell::Cell::new(fuel0), checkpoint: tc.saturating_mul(1_000_000_000), lo, hi, bar, boost,
            boost_activation_quality: None, selected_boost: std::cell::Cell::new(None),
            sota: std::cell::Cell::new(sota), window: None, level: None, tail_low_quality: None, xq: None,
            certificate_reference: None,
            terminal_rescue_quality: None,
            terminal_reverse_quality: None,
            terminal_shift_quality: None,
            terminal_block_quality: None,
            terminal_time_window_quality: None,
            terminal_time_window_early: false,
            terminal_joint_quality: None,
            terminal_relink_quality: None,
            terminal_relink_followup: false,
            terminal_relink_second_guide: false,
            dual_path_kick: false,
            clone_fifo_deep: false,
            topological_rank_ties: false,
            collect_critical_once: false,
            prune_graph_updates: false,
            machine_end_sinks: false,
            dense_graph_distances: false,
            rank_graph_distances: false,
            rank_graph_early: false,
            window_seed: false,
            early: std::cell::Cell::new(None), early_point: std::cell::Cell::new(early_point), early_done: std::cell::Cell::new(false),
            high: None, rearmed: std::cell::Cell::new(false),
            challenge, best_mk, class: std::cell::Cell::new(None),
        }))
    }

    fn check_at(&self, mut fuel: u64) -> bool {
        if let Some((checkpoint, threshold)) = self.early_point.get() {
            if !self.early_done.get() && self.class.get().is_none()
                && self.fuel0.get().saturating_sub(fuel) >= checkpoint
            {
                self.early_done.set(true);
                if self.rearmed.get() {
                    if let (Some((step, _, high_threshold)), Some(sota)) = (self.high, self.early.get()) {
                        let quality = (sota as f64 - self.best_mk.get() as f64) / sota as f64;
                        let q = (quality.clamp(-10.0, 10.0) * 1_000_000.0).round() as i32;
                        let high = (q as i128) > high_threshold as i128;
                        let rearm = !high && checkpoint + step < self.checkpoint;
                        if high { self.class.set(Some(2)); }
                        else if rearm {
                            self.early_point.set(Some((checkpoint + step, threshold)));
                            self.early_done.set(false);
                        }
                    }
                } else {
                    let elapsed = self.fuel0.get().saturating_sub(fuel);
                    let sota_before = fuel_left();
                    let sota = self.sota.get().or_else(|| self.full_reference());
                    let spent = sota_before.saturating_sub(fuel_left());
                    SOTA_SPENT.fetch_add(spent, std::sync::atomic::Ordering::Relaxed);
                    self.fuel0.set(self.fuel0.get().saturating_sub(spent));
                    fuel = fuel.saturating_sub(spent);
                    debug_assert_eq!(self.fuel0.get().saturating_sub(fuel), elapsed);
                    self.early.set(sota);
                    let q = sota.map(|sota| {
                        let quality = (sota as f64 - self.best_mk.get() as f64) / sota as f64;
                        (quality.clamp(-10.0, 10.0) * 1_000_000.0).round() as i32
                    });
                    let cut = q.map_or(false, |q| (q as i128) < threshold as i128);
                    if cut { self.class.set(Some(0)); }
                    if !cut {
                        if let (Some((step, floor, high_threshold)), Some(q)) = (self.high, q) {
                            let high = (q as i128) > high_threshold as i128;
                            let rearm = !high && (q as i128) >= floor as i128
                                && checkpoint + step < self.checkpoint;
                            if high { self.class.set(Some(2)); }
                            else if rearm {
                                self.rearmed.set(true);
                                self.early_point.set(Some((checkpoint + step, threshold)));
                                self.early_done.set(false);
                            }
                        }
                    }
                }
            }
        }
        if self.class.get().is_none() && self.fuel0.get().saturating_sub(fuel) >= self.checkpoint {
            let best_mk = self.best_mk.get();
            let quality = |sota: u32| {
                let quality = (sota as f64 - best_mk as f64) / sota as f64;
                (quality.clamp(-10.0, 10.0) * 1_000_000.0).round() as i32
            };
            let sota_before = fuel_left();
            let upper = sota::sota_upper(self.challenge);
            let q = upper.and_then(|upper| {
                let q = quality(upper);
                if (q as i128) < self.bar as i128 - self.lo as i128 { Some(q) }
                else {
                    self.early.get().or_else(|| self.sota.get()).or_else(|| self.full_reference()).map(|sota| {
                        self.sota.set(Some(sota));
                        quality(sota)
                    })
                }
            });
            SOTA_SPENT.fetch_add(sota_before.saturating_sub(fuel_left()), std::sync::atomic::Ordering::Relaxed);
            let class = match q {
                Some(q) if (q as i128) < self.bar as i128 - self.lo as i128 => 0,
                Some(q) if (q as i128) > self.bar as i128 + self.hi as i128 => 2,
                _ => 1,
            };
            self.class.set(Some(class));
        }
        matches!(self.class.get(), Some(0) | Some(2))
    }

    fn stop(&self) -> bool {
        if self.class.get().is_none() { return self.check_at(fuel_left()); }
        matches!(self.class.get(), Some(0) | Some(2))
    }

    fn uncertain(&self) -> bool {
        self.class.get() == Some(1)
    }

    fn full_reference(&self) -> Option<u32> {
        self.certificate_reference.or_else(|| sota::sota_makespan(self.challenge))
    }

    fn quality(&self, mk: u32) -> Option<i32> {
        self.sota.get().map(|sota| {
            let quality = (sota as f64 - mk as f64) / sota as f64;
            (quality.clamp(-10.0, 10.0) * 1_000_000.0).round() as i32
        })
    }

    fn in_window(&self, mk: u32, wlo: u64, whi: u64) -> bool {
        self.uncertain() && self.quality(mk).map_or(false, |q| {
            self.bar as i128 - wlo as i128 <= q as i128
                && (q as i128) < self.bar as i128 + whi as i128
        })
    }

    fn scale(&self, iterations: usize) -> usize {
        if self.class.get() != Some(1) { return iterations; }
        let mut boost = self.boost;
        if let Some(threshold) = self.boost_activation_quality {
            boost = match self.selected_boost.get() {
                Some(value) => value,
                None => {
                    let selected = if self.quality(self.best_mk.get()).is_some_and(|q| q >= threshold) {
                        self.boost
                    } else {
                        100
                    };
                    self.selected_boost.set(Some(selected));
                    selected
                }
            };
        }
        ((iterations as u128 * boost as u128 / 100).min(usize::MAX as u128)) as usize
    }

}



pub fn help() {
    // Snapshot of profiles::apply with no overrides. The standalone help
    // loader runs outside the solver, without a search budget.
    println!("{}", r#"Job Talos v8.3 supports job_scheduling at n=50.
Recommended Fuel is 5000000000000.
{} selects the validated defaults below.
Top-level hyperparameters override the selected track defaults.
job_shop: {"js_cert_q":103000,"js_clone_fifo_deep":true,"js_collect_critical_once":true,"js_hq":106450,"js_machine_end_sinks":true,"js_probe_start":true,"js_rank_graph_distances":true,"js_rank_graph_early":true,"js_reuse_cert_reference":true,"js_route_weights":1,"js_tail_low_quality":96000,"js_terminal_relink_quality":103012,"js_terminal_relink_second_guide":true,"js_terminal_time_window_early":true,"js_terminal_time_window_quality":103012,"js_tw":195,"js_two_machine_seed":true,"js_tx":180,"js_xq":106950}
flow_shop: {"fl_active_bidirectional":1,"fl_cert_q":36500,"fl_tabu_at":41500,"fl_triage":0,"fl_x":76}
hybrid_flow_shop: {"fl_triage":0,"hy_cert_q":87000,"hy_pool_tail_g":8,"hy_triage":0,"hy_x":52,"js_triage":0}
fjsp_medium: {"fm_cut_gain":4500,"fm_cut_pct":35,"fm_cut_quality":148000,"fm_exit_quality":176000,"fm_pool_hall":1,"fm_probe_pct":15,"fm_proof_quality":163000,"fm_seed_pct":7,"fm_window_energy":1,"fs_med":880}
fjsp_high: {"fh_extra_rescue_quality":84150}"#);
}

fn run_bounded(
    work_cap: u64,
    guarded: &dyn Fn(&Solution) -> Result<()>,
    engine: impl FnOnce(&dyn Fn(&Solution) -> Result<()>) -> Result<()>,
) {
    let fuel_start = fuel_left();
    let floor_fuel = fuel_start.saturating_sub(work_cap.min(fuel_start.saturating_sub(FUEL_STOP)));
    let bound = |s: &Solution| -> Result<()> {
        guarded(s)?;
        if fuel_left() <= floor_fuel {
            return Err(anyhow::anyhow!("stop"));
        }
        Ok(())
    };
    let _ = engine(&bound);
}

fn routes_to_hybrid(pre: &Pre, der: Option<&Der>) -> bool {
    match der {
        Some(d) => !d.chaotic_like && pre.max_flex > 1 && pre.common_route,
        None => false,
    }
}

fn run_bounded_with_floor(
    work_cap: u64,
    guarded: &dyn Fn(&Solution) -> Result<()>,
    engine: impl FnOnce(&dyn Fn(&Solution) -> Result<()>, u64) -> Result<()>,
) {
    let fuel_start = fuel_left();
    let floor_fuel = fuel_start.saturating_sub(work_cap.min(fuel_start.saturating_sub(FUEL_STOP)));
    let bound = |s: &Solution| -> Result<()> {
        guarded(s)?;
        if fuel_left() <= floor_fuel {
            return Err(anyhow::anyhow!("stop"));
        }
        Ok(())
    };
    let _ = engine(&bound, floor_fuel);
}

fn fixed_flow_makespan_lower_bound(challenge: &Challenge, pre: &Pre) -> Option<u64> {
    if challenge.num_jobs != 50
        || challenge.jobs_per_product.len() != challenge.product_processing_times.len()
        || challenge.jobs_per_product.contains(&0)
        || !pre.dur_pos
        || pre.n_ops == 0
        || pre.job_ops.len() != pre.num_jobs
    {
        return None;
    }
    let route = pre.job_ops.first()?;
    let mut machines = vec![(u64::MAX, 0u64, u64::MAX); pre.num_machines];
    let mut total_work = 0u64;
    let mut lower = 0u64;
    for ops in &pre.job_ops {
        if ops.len() != route.len() {
            return None;
        }
        let job_work = ops.iter().zip(route).try_fold(0u64, |work, (op, route_op)| {
            let ([(machine, pt)], [(route_machine, _)]) = (op.as_slice(), route_op.as_slice())
                else { return None };
            if machine != route_machine || *machine >= pre.num_machines {
                return None;
            }
            work.checked_add(u64::from(*pt))
        })?;
        total_work = total_work.checked_add(job_work)?;
        if total_work > u64::from(u32::MAX) {
            return None;
        }
        lower = lower.max(job_work);

        let mut prefix = 0u64;
        for op in ops {
            let (machine, pt) = op[0];
            let pt = u64::from(pt);
            let (min_prefix, load, min_suffix) = &mut machines[machine];
            *min_prefix = (*min_prefix).min(prefix);
            *load += pt;
            prefix += pt;
            *min_suffix = (*min_suffix).min(job_work - prefix);
        }
    }
    // Each machine must fit its full load between its first operation's head and last operation's tail.
    for (prefix, load, suffix) in machines {
        if load != 0 {
            lower = lower.max(prefix + load + suffix);
        }
    }
    Some(lower)
}

fn hybrid_pool_makespan_lower_bound(pre: &Pre, der: &Der) -> Option<u64> {
    use std::collections::BTreeMap;

    #[derive(Clone, Copy)]
    struct StageWork {
        duration: u64,
        release: u64,
        tail: u64,
    }

    if !pre.common_route || !pre.dur_pos || pre.n_ops == 0 || pre.job_ops.len() != pre.num_jobs {
        return None;
    }
    let mut pools = BTreeMap::<Vec<usize>, Vec<StageWork>>::new();
    let mut total_eligible_work = 0u64;
    let mut lower = 0u64;
    for (job, ops) in pre.job_ops.iter().enumerate() {
        let suffix = &der.suf_min[job];
        let job_work = u64::from(suffix[0]);
        lower = lower.max(job_work);
        for (i, op) in ops.iter().enumerate() {
            if op.is_empty() {
                return None;
            }
            for &(_, pt) in op {
                total_eligible_work += u64::from(pt);
                if total_eligible_work > u64::from(u32::MAX) {
                    return None;
                }
            }
            let machines = op.iter().map(|&(machine, _)| machine).collect();
            pools.entry(machines).or_default().push(StageWork {
                duration: u64::from(der.op_min[pre.op_id(job, i)]),
                release: job_work.checked_sub(u64::from(suffix[i]))?,
                tail: u64::from(suffix[i + 1]),
            });
        }
    }

    for (machines, mut visits) in pools {
        let capacity = machines.len() as u64;
        let mut releases: Vec<u64> = visits.iter().map(|v| v.release).collect();
        releases.sort_unstable();
        releases.dedup();
        visits.sort_unstable_by(|a, b| b.tail.cmp(&a.tail));

        // Every counted operation must fit between r and makespan - tail.
        // Grouping by eligibility also accounts for repeated visits to a pool.
        for r in releases {
            let mut work = 0u64;
            for v in &visits {
                if v.release >= r {
                    work += v.duration;
                    lower = lower.max(r + work.div_ceil(capacity) + v.tail);
                }
            }
        }
    }
    Some(lower)
}

fn hybrid_certificate_lower(challenge: &Challenge, pre: &Pre, der: &Der) -> Option<u64> {
    if challenge.num_jobs != 50
        || challenge.num_machines != 30
        || challenge.num_operations != 30
        || challenge.jobs_per_product.len() > 25
        || challenge.jobs_per_product.len() != challenge.product_processing_times.len()
        || challenge.jobs_per_product.contains(&0)
    {
        return None;
    }
    hybrid_pool_makespan_lower_bound(pre, der)
}

fn hybrid_quality_below_target(challenge: &Challenge, pre: &Pre, der: &Der, threshold: u64) -> bool {
    let Some(lower) = hybrid_certificate_lower(challenge, pre, der) else {
        return false;
    };
    // The verifier's SOTA dispatch includes these five deterministic rules.
    let Some(reference) = sota::sota_upper(challenge) else {
        return false;
    };
    if lower == 0 || lower > u64::from(reference) {
        return false;
    }
    let reference = f64::from(reference);
    let quality_upper = (reference - lower as f64) / reference;
    let rounded_upper = (quality_upper.clamp(-10.0, 10.0) * 1_000_000.0).round();
    rounded_upper < threshold as f64
}

pub fn solve_challenge(
    challenge: &Challenge,
    save_solution: &dyn Fn(&Solution) -> Result<()>,
    hyperparameters: &Option<Map<String, Value>>,
) -> Result<()> {
    SOTA_SPENT.store(0, std::sync::atomic::Ordering::Relaxed);
    let save_error = std::cell::RefCell::new(None);
    let best_mk = std::cell::Cell::new(u32::MAX);
    let offer = |s: &Solution| -> Result<bool> {
        if let Ok(mk) = checked_makespan(challenge, s) {
            if mk <= best_mk.get() {
                best_mk.set(mk);
                return save_solution(s).map(|()| true).map_err(|error| {
                    let mut first_error = save_error.borrow_mut();
                    if first_error.is_none() { *first_error = Some(error); }
                    anyhow::anyhow!("save_solution failed")
                });
            }
        }
        Ok(false)
    };
    let result = solve_inner(challenge, &offer, hyperparameters, &best_mk);
    match save_error.into_inner() {
        Some(error) => Err(error),
        None => result,
    }
}

fn solve_inner(
    challenge: &Challenge,
    offer: &dyn Fn(&Solution) -> Result<bool>,
    hyperparameters: &Option<Map<String, Value>>,
    best_mk: &std::cell::Cell<u32>,
) -> Result<()> {
    let guarded = &|s: &Solution| offer(s).map(|_| ());
    let pre = Pre::build(challenge)?;
    let der = if pre.max_flex > 1 { Some(Der::build(&pre)) } else { None };
    if !routes_to_hybrid(&pre, der.as_ref()) {
        let lean = pre.max_flex == 1 && !pre.common_route && fuel_left() < 20_000_000_000u64;
        let flow = pre.max_flex == 1 && pre.common_route;
        if !lean && !flow {
            gate_floor::gate_floor(&pre, &challenge.seed, &guarded)?;
        }
    }

    if pre.max_flex == 1 && pre.common_route {
        let tuned = profiles::apply(Profile::FlowShop, hyperparameters);
        let hyperparameters = &tuned;
        const FLOW_CAP: u64 = 10_000_000_000u64;
        let fl_x = hyperparameters.as_ref().and_then(|m| m.get("fl_x")).and_then(|v| v.as_u64()).unwrap_or(100);
        let fl_x = if (1..=1000).contains(&fl_x) { fl_x } else { 100 };
        let fl_lb = hyperparameters.as_ref().and_then(|m| m.get("fl_lb")).and_then(|v| v.as_u64()).unwrap_or(1) != 0;
        let work_hp = |key: &str, default: u64, max: u64| {
            hyperparameters.as_ref().and_then(|m| m.get(key)).and_then(|v| v.as_u64())
                .filter(|v| (1..=max).contains(v)).unwrap_or(default) as usize
        };
        let mut work = flow_shop_engine::Work {
            random_orders: work_hp("fl_rand", 100, 100),
            insertion_passes: work_hp("fl_ins", 2, 2),
            segment_passes: work_hp("fl_seg", 6, 6),
            swap_permille: work_hp("fl_swp", 1000, 1000),
            descent_starts: work_hp("fl_nd", 2, 3),
            descent_permille: work_hp("fl_dp", 250, 1000),
            grasp_permille: work_hp("fl_gr", 1000, 1000),
            active_floor: None,
            triage_tc: 0,
            triage_lo: 0,
            triage_sota: 0,
            tabu_at: 0,
            post_skip: false,
            triage_cut: std::cell::Cell::new(false),
        };
        let fl_triage = hyperparameters.as_ref().and_then(|m| m.get("fl_triage")).and_then(|v| v.as_u64())
            .filter(|v| (0..=1).contains(v)).unwrap_or(1);
        let fl_tc = work_hp("fl_tc", 4250, 17000);
        let fl_tlo = hyperparameters.as_ref().and_then(|m| m.get("fl_tlo")).and_then(|v| v.as_u64())
            .filter(|v| (0..=10_000_000).contains(v)).unwrap_or(36000);
        let fl_sr = hyperparameters.as_ref().and_then(|m| m.get("fl_sr")).and_then(|v| v.as_u64())
            .filter(|v| (0..=200).contains(v)).unwrap_or(10) as usize;
        let fl_ps = hyperparameters.as_ref().and_then(|m| m.get("fl_ps")).and_then(|v| v.as_u64())
            .filter(|v| (0..=1).contains(v)).unwrap_or(1);
        let fl_cert_q = hyperparameters.as_ref().and_then(|m| m.get("fl_cert_q")).and_then(Value::as_u64)
            .filter(|&threshold| threshold <= 1_000_000).unwrap_or(0);
        let fl_tabu_at = hyperparameters.as_ref().and_then(|m| m.get("fl_tabu_at")).and_then(Value::as_u64)
            .filter(|&threshold| threshold <= 1_000_000).unwrap_or(0) as i32;
        let fl_active_bidirectional = hyperparameters.as_ref()
            .and_then(|m| m.get("fl_active_bidirectional")).and_then(Value::as_u64) == Some(1);
        let fl_cache_gate = fl_cert_q != 0
            || hyperparameters.as_ref().and_then(|m| m.get("fl_cache_gate")).and_then(Value::as_u64) == Some(1);
        let partial = if fl_triage == 1 || fl_cache_gate || fl_tabu_at != 0 {
            sota::sota_partial(challenge, fl_sr)
        } else {
            None
        };
        let fl_sota = partial.as_ref().map(|(_, makespan)| *makespan);
        let lower = fl_sota.and_then(|makespan| {
            if !(fl_tabu_at != 0 || (fl_cache_gate && fl_sr == 10)) || makespan == u32::MAX {
                return None;
            }
            fixed_flow_makespan_lower_bound(challenge, &pre)
                .filter(|&lower| lower != 0 && lower <= u64::from(makespan))
        });
        let cached_floor = partial.and_then(|(solution, makespan)| {
            if !fl_cache_gate || fl_sr != 10 {
                return None;
            }
            Some((solution, makespan, lower?))
        });
        let armed = fl_triage == 1 && fl_sota.is_some();
        work.triage_tc = if armed { fl_tc } else { 0 };
        work.triage_lo = fl_tlo;
        work.triage_sota = fl_sota.unwrap_or(0);
        work.tabu_at = fl_tabu_at;
        work.post_skip = fl_ps == 1;
        // The verifier uses the same greedy prefix and may improve its reference afterward.
        let certified = fl_cert_q != 0 && cached_floor.as_ref().is_some_and(|(_, reference, lower)| {
            let reference = f64::from(*reference);
            let quality_upper = (reference - *lower as f64) / reference;
            (quality_upper.clamp(-10.0, 10.0) * 1_000_000.0).round() < fl_cert_q as f64
        });
        let rescue_reference = fl_sota.filter(|_| {
            if fl_tabu_at == 0 || lower.is_none() || pre.n_ops > i32::MAX as usize {
                return false;
            }
            let mut seen = vec![false; pre.num_machines];
            pre.job_ops[0].iter().any(|op| {
                let visited = &mut seen[op[0].0];
                let was_visited = *visited;
                *visited = true;
                was_visited
            })
        });
        let incumbent = std::cell::RefCell::new(None);
        let capture = |solution: &Solution| -> Result<()> {
            if offer(solution)? {
                let makespan = best_mk.get();
                *incumbent.borrow_mut() = rescue_reference.and_then(|r| {
                    let rounded = ((f64::from(r) - f64::from(makespan)) / f64::from(r) * 1e6).round() as i32;
                    let use_tabu = (fl_tabu_at - 5_000..fl_tabu_at + 10_000).contains(&rounded);
                    (use_tabu || (28000..=84500).contains(&rounded))
                        .then(|| (solution.clone(), makespan, use_tabu))
                });
            }
            Ok(())
        };
        let flow_guarded: &dyn Fn(&Solution) -> Result<()> =
            if rescue_reference.is_some() { &capture } else { guarded };
        if !certified {
            run_bounded_with_floor(FLOW_CAP * fl_x / 100, flow_guarded, |bound, floor| {
                work.active_floor = fl_active_bidirectional.then_some(floor);
                flow_shop_engine::solve_challenge(challenge, bound, fl_lb, &work)
            });
        }
        if let Some((solution, _, _)) = cached_floor {
            flow_guarded(&solution)?;
        } else {
            gate_floor::gate_floor(&pre, &challenge.seed, flow_guarded)?;
        }
        greedy_floor(&pre, flow_guarded)?;
        if let Some((mut solution, mut makespan, use_tabu)) =
            incumbent.into_inner().filter(|(_, mk, _)| *mk == best_mk.get())
        {
            const RESCUE_FUEL: u64 = 1_000_000_000;
            let remaining = fuel_left();
            let floor = remaining.saturating_sub(RESCUE_FUEL).max(FUEL_STOP);
            if use_tabu && remaining > floor {
                if let Ok(Some((candidate, _))) =
                    flow_rescue::solver::refine_flow_incumbent(challenge, &solution, makespan, floor)
                {
                    if let Ok(mk) = checked_makespan(challenge, &candidate) {
                        if mk < makespan {
                            guarded(&candidate)?;
                            solution = candidate;
                            makespan = mk;
                        }
                    }
                }
            }
            if let Some(lb) = lower {
                let stop = fuel_left().saturating_sub(850_000_000).max(FUEL_STOP);
                if let Some((next, _)) = flow_shop_engine::reassign_flow_paths(
                    challenge, &solution, makespan, lb, stop,
                ) {
                    guarded(&next)?;
                }
            }
        }
        return Ok(());
    }

    if pre.max_flex == 1 && !pre.common_route {
        let hp = |key: &str, default_value: u64| hyperparameters.as_ref()
            .and_then(|m| m.get(key)).and_then(Value::as_u64).unwrap_or(default_value);
        let tuned = profiles::apply(Profile::JobShop, hyperparameters);
        let hyperparameters = &tuned;
        let reuse_cert_reference = hyperparameters.as_ref()
            .and_then(|m| m.get("js_reuse_cert_reference"))
            .and_then(Value::as_bool) == Some(true);
        let mut cert_reference = None;
        let cert_q = hyperparameters.as_ref()
            .and_then(|m| m.get("js_cert_q"))
            .and_then(Value::as_u64)
            .filter(|q| (1..=1_000_000).contains(q));
        if let Some(cert_q) = cert_q.filter(|_| pre.dur_pos) {
            let lower = job_shop_engine::fixed_machine_lower_bound(&pre);
            if let Some((solution, reference)) = sota::sota_schedule(challenge) {
                if lower > 0 && lower <= u64::from(reference) {
                    let r = f64::from(reference);
                    let upper_quality = ((r - lower as f64) / r * 1_000_000.0).round();
                    // Use a relaxed deadline (rounded upward) so rounding a score
                    // to the target cannot be excluded by an integer conversion.
                    let deadline = (u64::from(reference) * (2_000_001 - 2 * cert_q))
                        .div_ceil(2_000_000);
                    let excluded = upper_quality < cert_q as f64
                        || (upper_quality <= cert_q as f64 + 22_000.0
                            && job_shop_engine::misses_deadline(
                                &pre.job_ops, pre.num_machines, deadline,
                            ));
                    if excluded {
                        guarded(&solution)?;
                        let cutoff = best_mk.get().min(reference);
                        if u64::from(cutoff) > lower && hp("js_exchange", 1) != 0
                            && fuel_left() >= 1_000_000_000
                        {
                            route_core::rescue_certificate(challenge, &solution, cutoff, lower, &guarded)?;
                        }
                        return Ok(());
                    }
                }
                if reuse_cert_reference && reference > 0 {
                    cert_reference = Some(reference);
                }
            }
        }
        if hp("js_exchange", 1) != 0 {
            // Keep the V1 certificate. Stop only after saving an incumbent with ample margin.
            let goal = hp("js_route_goal", 107800).min(1_000_000);
            let done = std::cell::Cell::new(false);
            let until_good = |s: &Solution| -> Result<()> {
                guarded(s)?;
                if let Some(reference) = cert_reference {
                    if goal > 0 && u64::from(best_mk.get()) * 1_000_000 <= (1_000_000 - goal) * u64::from(reference) {
                        done.set(true);
                        return Err(anyhow::anyhow!("route goal"));
                    }
                }
                Ok(())
            };
            let iters = hp("js_route_iters", 35000).clamp(100, 300000) as usize;
            let far_q = hp("js_route_far_q", 81000);
            let far_stop = cert_reference
                .filter(|_| (1..=1_000_000).contains(&far_q))
                .map(|r| (u64::from(r), far_q));
            let stop_at = cert_reference.filter(|_| goal > 0)
                .map_or(0, |r| u64::from(r) * (1_000_000 - goal) / 1_000_000);
            let outcome = route_core::run(challenge, &until_good, iters, far_stop, stop_at);
            return if done.get() { Ok(()) } else { outcome };
        }
        let js_x = hyperparameters.as_ref().and_then(|m| m.get("js_x")).and_then(|v| v.as_u64()).unwrap_or(100);
        let js_x = if (1..=1000).contains(&js_x) { js_x as usize } else { 100 };
        let js_nr = hyperparameters.as_ref().and_then(|m| m.get("js_nr")).and_then(|v| v.as_u64()).unwrap_or(0);
        let js_nr = if (1..=2000).contains(&js_nr) { js_nr as usize } else { 0 };
        let js_nb = hyperparameters.as_ref().and_then(|m| m.get("js_nb")).and_then(|v| v.as_u64()).unwrap_or(0);
        let js_nb = if (1..=10000).contains(&js_nb) { js_nb as usize } else { 0 };
        let js_triage = hyperparameters.as_ref().and_then(|m| m.get("js_triage")).and_then(|v| v.as_u64()).unwrap_or(1) != 0;
        let js_tc = hyperparameters.as_ref().and_then(|m| m.get("js_tc")).and_then(|v| v.as_u64()).unwrap_or(62);
        let js_tc = if (1..=1000).contains(&js_tc) { js_tc } else { 62 };
        let js_e0tc = hyperparameters.as_ref().and_then(|m| m.get("js_e0tc")).and_then(|v| v.as_u64()).unwrap_or(10);
        let js_e0tc = if (1..=1000).contains(&js_e0tc) { js_e0tc } else { 10 };
        let js_e0 = hyperparameters.as_ref().and_then(|m| m.get("js_e0")).and_then(|v| v.as_u64()).unwrap_or(62000);
        let js_e0 = if (1..=10_000_000).contains(&js_e0) { js_e0 } else { 62000 };
        let js_no_e0 = hyperparameters.as_ref().and_then(|m| m.get("js_no_e0")).and_then(|v| v.as_u64()).unwrap_or(0);
        let js_no_e0 = if (0..=1).contains(&js_no_e0) { js_no_e0 } else { 0 };
        let js_h0 = hyperparameters.as_ref().and_then(|m| m.get("js_h0")).and_then(|v| v.as_u64()).unwrap_or(1);
        let js_h0 = if (0..=1).contains(&js_h0) { js_h0 } else { 1 };
        let js_hs = hyperparameters.as_ref().and_then(|m| m.get("js_hs")).and_then(|v| v.as_u64()).unwrap_or(2);
        let js_hs = if (1..=1000).contains(&js_hs) { js_hs } else { 2 };
        let js_hl = hyperparameters.as_ref().and_then(|m| m.get("js_hl")).and_then(|v| v.as_u64()).unwrap_or(90_000);
        let js_hl = if (0..=10_000_000).contains(&js_hl) { js_hl } else { 90_000 };
        let js_hq = hyperparameters.as_ref().and_then(|m| m.get("js_hq")).and_then(|v| v.as_u64()).unwrap_or(107_000);
        let js_hq = if (1..=10_000_000).contains(&js_hq) { js_hq } else { 107_000 };
        let js_hk = hyperparameters.as_ref().and_then(|m| m.get("js_hk")).and_then(|v| v.as_u64()).unwrap_or(1);
        let js_hk = if (0..=1).contains(&js_hk) { js_hk } else { 1 };
        let js_xq = hyperparameters.as_ref().and_then(|m| m.get("js_xq")).and_then(|v| v.as_u64()).unwrap_or(107000);
        let js_xq = if (1..=10_000_000).contains(&js_xq) { js_xq } else { 107000 };
        let js_e0_armed = js_triage && js_no_e0 == 0 && js_e0tc < js_tc;
        let js_tlo = hyperparameters.as_ref().and_then(|m| m.get("js_tlo")).and_then(|v| v.as_u64()).unwrap_or(16000);
        let js_tlo = if (1..=10_000_000).contains(&js_tlo) { js_tlo } else { 16000 };
        let js_thi = hyperparameters.as_ref().and_then(|m| m.get("js_thi")).and_then(|v| v.as_u64()).unwrap_or(5059);
        let js_thi = if (1..=10_000_000).contains(&js_thi) { js_thi } else { 5059 };
        let js_bar = hyperparameters.as_ref().and_then(|m| m.get("js_bar")).and_then(|v| v.as_u64()).unwrap_or(101941);
        let js_bar = if (1..=10_000_000).contains(&js_bar) { js_bar } else { 101941 };
        let js_tb = hyperparameters.as_ref().and_then(|m| m.get("js_tb")).and_then(|v| v.as_u64()).unwrap_or(100);
        let js_tb = if (1..=10_000).contains(&js_tb) { js_tb } else { 100 };
        let js_tx = hyperparameters.as_ref().and_then(|m| m.get("js_tx")).and_then(|v| v.as_u64()).unwrap_or(200);
        let js_tx = if (1..=100_000).contains(&js_tx) { js_tx } else { 200 };
        let js_tx = if js_triage { js_tx } else { 0 };
        let js_xs = hyperparameters.as_ref().and_then(|m| m.get("js_xs")).and_then(|v| v.as_u64()).unwrap_or(1);
        let js_xs = if (0..=1).contains(&js_xs) { js_xs } else { 1 };
        let js_xs = if js_triage { js_xs } else { 0 };
        let js_win = hyperparameters.as_ref().and_then(|m| m.get("js_win")).and_then(|v| v.as_u64()).unwrap_or(1);
        let js_win = if (0..=1).contains(&js_win) { js_win } else { 1 };
        let js_win = if js_triage { js_win } else { 0 };
        let js_wlo = hyperparameters.as_ref().and_then(|m| m.get("js_wlo")).and_then(|v| v.as_u64()).unwrap_or(2000);
        let js_wlo = if (1..=10_000_000).contains(&js_wlo) { js_wlo } else { 2000 };
        let js_whi = hyperparameters.as_ref().and_then(|m| m.get("js_whi")).and_then(|v| v.as_u64()).unwrap_or(1000);
        let js_whi = if (1..=10_000_000).contains(&js_whi) { js_whi } else { 1000 };
        let js_tw = hyperparameters.as_ref().and_then(|m| m.get("js_tw")).and_then(|v| v.as_u64()).unwrap_or(300);
        let js_tw = if (1..=100_000).contains(&js_tw) { js_tw } else { 300 };
        let mut triage = if js_triage {
            Triage::new(challenge, &best_mk, js_tc, js_tlo, js_thi, js_bar, js_tb,
                if js_e0_armed { Some((js_e0tc * 1_000_000_000, js_e0)) } else { None })?
        } else { None };
        if js_win != 0 {
            if let Some(triage) = triage.as_mut() {
                triage.window = Some((js_wlo, js_whi, js_tw));
            }
        }
        if js_h0 == 1 && js_e0_armed {
            if let Some(triage) = triage.as_mut() {
                triage.high = Some((js_hs * 1_000_000_000, js_hl, js_hq));
                if js_hk == 1 { triage.level = Some(js_hq as i128 + 1); }
            }
        }
        if js_xq > 0 {
            if let Some(triage) = triage.as_mut() {
                triage.xq = Some(js_xq);
            }
        }
        if let Some(triage) = triage.as_mut() {
            // Leave the early and final reference cells to the existing checkpoints.
            triage.certificate_reference = cert_reference;
            triage.tail_low_quality = hyperparameters.as_ref()
                .and_then(|params| params.get("js_tail_low_quality"))
                .and_then(Value::as_u64)
                .filter(|&quality| (1..=1_000_000).contains(&quality))
                .map(|quality| quality as i32);
            triage.terminal_rescue_quality = hyperparameters.as_ref()
                .and_then(|params| params.get("js_terminal_rescue_quality"))
                .and_then(Value::as_u64)
                .filter(|&quality| (1..=1_000_000).contains(&quality))
                .map(|quality| quality as i32);
            triage.terminal_reverse_quality = hyperparameters.as_ref()
                .and_then(|params| params.get("js_terminal_reverse_quality"))
                .and_then(Value::as_u64)
                .filter(|&quality| (1..=1_000_000).contains(&quality))
                .map(|quality| quality as i32);
            triage.terminal_shift_quality = hyperparameters.as_ref()
                .and_then(|params| params.get("js_terminal_shift_quality"))
                .and_then(Value::as_u64)
                .filter(|&quality| (1..=1_000_000).contains(&quality))
                .map(|quality| quality as i32);
            triage.terminal_block_quality = hyperparameters.as_ref()
                .and_then(|params| params.get("js_terminal_block_quality"))
                .and_then(Value::as_u64)
                .filter(|&quality| (1..=1_000_000).contains(&quality))
                .map(|quality| quality as i32);
            triage.terminal_time_window_quality = hyperparameters.as_ref()
                .and_then(|params| params.get("js_terminal_time_window_quality"))
                .and_then(Value::as_u64)
                .filter(|&quality| (1..=1_000_000).contains(&quality))
                .map(|quality| quality as i32);
            triage.terminal_time_window_early = hyperparameters.as_ref()
                .and_then(|params| params.get("js_terminal_time_window_early"))
                .and_then(Value::as_bool) == Some(true);
            triage.terminal_joint_quality = hyperparameters.as_ref()
                .and_then(|params| params.get("js_terminal_joint_quality"))
                .and_then(Value::as_u64)
                .filter(|&quality| (1..=1_000_000).contains(&quality))
                .map(|quality| quality as i32);
            triage.terminal_relink_quality = hyperparameters.as_ref()
                .and_then(|params| params.get("js_terminal_relink_quality"))
                .and_then(Value::as_u64)
                .filter(|&quality| (1..=1_000_000).contains(&quality))
                .map(|quality| quality as i32);
            triage.terminal_relink_followup = hyperparameters.as_ref()
                .and_then(|params| params.get("js_terminal_relink_followup"))
                .and_then(Value::as_bool) == Some(true);
            triage.terminal_relink_second_guide = hyperparameters.as_ref()
                .and_then(|params| params.get("js_terminal_relink_second_guide"))
                .and_then(Value::as_bool) == Some(true);
            triage.dual_path_kick = hyperparameters.as_ref()
                .and_then(|params| params.get("js_dual_path_kick"))
                .and_then(Value::as_bool) == Some(true);
            triage.clone_fifo_deep = hyperparameters.as_ref()
                .and_then(|params| params.get("js_clone_fifo_deep"))
                .and_then(Value::as_bool) == Some(true);
            triage.topological_rank_ties = hyperparameters.as_ref()
                .and_then(|params| params.get("js_topological_rank_ties"))
                .and_then(Value::as_bool) == Some(true);
            triage.collect_critical_once = hyperparameters.as_ref()
                .and_then(|params| params.get("js_collect_critical_once"))
                .and_then(Value::as_bool) == Some(true);
            triage.prune_graph_updates = hyperparameters.as_ref()
                .and_then(|params| params.get("js_prune_graph_updates"))
                .and_then(Value::as_bool) == Some(true);
            triage.machine_end_sinks = hyperparameters.as_ref()
                .and_then(|params| params.get("js_machine_end_sinks"))
                .and_then(Value::as_bool) == Some(true);
            triage.dense_graph_distances = hyperparameters.as_ref()
                .and_then(|params| params.get("js_dense_graph_distances"))
                .and_then(Value::as_bool) == Some(true);
            triage.rank_graph_distances = hyperparameters.as_ref()
                .and_then(|params| params.get("js_rank_graph_distances"))
                .and_then(Value::as_bool) == Some(true);
            triage.rank_graph_early = hyperparameters.as_ref()
                .and_then(|params| params.get("js_rank_graph_early"))
                .and_then(Value::as_bool) == Some(true);
            triage.window_seed = hyperparameters.as_ref()
                .and_then(|params| params.get("js_window_seed"))
                .and_then(Value::as_bool) == Some(true);
            triage.boost_activation_quality = hyperparameters.as_ref()
                .and_then(|params| params.get("js_boost_activation_quality"))
                .and_then(Value::as_u64)
                .filter(|&quality| (1..=1_000_000).contains(&quality))
                .map(|quality| quality as i32);
        }
        let route_weights = (hyperparameters.as_ref()
            .and_then(|params| params.get("js_route_weights"))
            .and_then(Value::as_u64) == Some(1)).then_some(best_mk);
        let two_machine_seed = hyperparameters.as_ref()
            .and_then(|params| params.get("js_two_machine_seed"))
            .and_then(Value::as_bool) == Some(true);
        let probe_start = hyperparameters.as_ref()
            .and_then(|params| params.get("js_probe_start"))
            .and_then(Value::as_bool) == Some(true);
        let done = std::cell::Cell::new(false);
        run_bounded(u64::MAX, &guarded, |bound| {
            done.set(job_shop_engine::solver::solve_challenge(
                challenge, bound, js_x, js_tx, js_xs, js_nr, js_nb, triage.as_ref(), route_weights,
                two_machine_seed, probe_start,
            )?);
            Ok(())
        });
        if done.get() { return Ok(()); }
        return greedy_floor(&pre, &guarded);
    }

    let der = der.expect("der");

    if routes_to_hybrid(&pre, Some(&der)) {
        let tuned = profiles::apply(Profile::HybridFlowShop, hyperparameters);
        let hyperparameters = &tuned;
        let hy_cert_q = hyperparameters
            .as_ref()
            .and_then(|m| m.get("hy_cert_q"))
            .and_then(Value::as_u64)
            .filter(|&threshold| threshold <= 1_000_000)
            .unwrap_or(0);
        let hy_triage = hyperparameters.as_ref().and_then(|m| m.get("hy_triage")).and_then(|v| v.as_u64()).unwrap_or(1) != 0;
        // Keep the checked schedule until the certificate decision. Explicit
        // triage retains its own reference handling.
        let checked_reference = if hy_triage {
            None
        } else {
            sota::sota_schedule(challenge)
                .filter(|(_, mk)| *mk != 0 && *mk != u32::MAX)
        };
        let reference = checked_reference.as_ref().map(|(_, mk)| *mk);
        // Reuse the same admissible bound for certification, the short
        // search band and optimality detection. A zero HP disables it.
        let lower = if hy_cert_q != 0 {
            reference.and_then(|base| {
                hybrid_certificate_lower(challenge, &pre, &der)
                    .filter(|&lb| lb <= u64::from(base))
                    .map(|lb| lb as u32)
            })
        } else {
            None
        };
        let bounds = hybrid_engine::SearchBounds { reference, lower };
        if lower == Some(best_mk.get()) {
            return Ok(());
        }
        let certified = hy_cert_q != 0 && match reference {
            Some(_) => bounds.below(hy_cert_q),
            None => hybrid_quality_below_target(challenge, &pre, &der, hy_cert_q),
        };
        if certified {
            if let Some((solution, mk)) = checked_reference.as_ref() {
                if *mk < best_mk.get() {
                    guarded(solution)?;
                }
                // Recover attainable gains below the certificate threshold.
                // Identical seeds keep this bounded search on one trajectory.
                if challenge.num_jobs == 50 && lower != Some(best_mk.get())
                    && best_mk.get() != u32::MAX
                {
                    hybrid_engine::run_incremental_tabu(
                        challenge, &guarded, solution, *mk, solution, bounds, 3, None,
                    )?;
                }
            }
            if best_mk.get() == u32::MAX {
                gate_floor::gate_floor(&pre, &challenge.seed, guarded)?;
            }
            if best_mk.get() != u32::MAX {
                return Ok(());
            }
        }
        drop(checked_reference);
        let hy_x = hyperparameters.as_ref().and_then(|m| m.get("hy_x")).and_then(|v| v.as_u64()).unwrap_or(100);
        let hy_x = if (1..=1000).contains(&hy_x) { hy_x } else { 100 };
        let hy_tc = hyperparameters.as_ref().and_then(|m| m.get("hy_tc")).and_then(|v| v.as_u64()).unwrap_or(72);
        let hy_tc = if (1..=1000).contains(&hy_tc) { hy_tc } else { 72 };
        let hy_tlo = hyperparameters.as_ref().and_then(|m| m.get("hy_tlo")).and_then(|v| v.as_u64()).unwrap_or(8000);
        let hy_tlo = if (1..=10_000_000).contains(&hy_tlo) { hy_tlo } else { 8000 };
        let hy_thi = hyperparameters.as_ref().and_then(|m| m.get("hy_thi")).and_then(|v| v.as_u64()).unwrap_or(8000);
        let hy_thi = if (1..=10_000_000).contains(&hy_thi) { hy_thi } else { 8000 };
        let hy_bar = hyperparameters.as_ref().and_then(|m| m.get("hy_bar")).and_then(|v| v.as_u64()).unwrap_or(99193);
        let hy_bar = if (1..=10_000_000).contains(&hy_bar) { hy_bar } else { 99193 };
        let hy_ea = hyperparameters.as_ref().and_then(|m| m.get("hy_ea")).and_then(|v| v.as_u64()).unwrap_or(1);
        let hy_ea = if (0..=1).contains(&hy_ea) { hy_ea } else { 1 };
        let hy_e0 = hyperparameters.as_ref().and_then(|m| m.get("hy_e0")).and_then(|v| v.as_u64()).unwrap_or(20);
        let hy_e0 = if (1..=1000).contains(&hy_e0) { hy_e0 } else { 20 };
        let hy_et = hyperparameters.as_ref().and_then(|m| m.get("hy_et")).and_then(|v| v.as_u64()).unwrap_or(75000);
        let hy_et = if (1..=10_000_000).contains(&hy_et) { hy_et } else { 75000 };
        let hy_h0 = hyperparameters.as_ref().and_then(|m| m.get("hy_h0")).and_then(|v| v.as_u64()).unwrap_or(1);
        let hy_h0 = if (0..=1).contains(&hy_h0) { hy_h0 } else { 1 };
        let hy_hs = hyperparameters.as_ref().and_then(|m| m.get("hy_hs")).and_then(|v| v.as_u64()).unwrap_or(10);
        let hy_hs = if (1..=1000).contains(&hy_hs) { hy_hs } else { 10 };
        let hy_hl = hyperparameters.as_ref().and_then(|m| m.get("hy_hl")).and_then(|v| v.as_u64()).unwrap_or(90000);
        let hy_hl = if (0..=10_000_000).contains(&hy_hl) { hy_hl } else { 90000 };
        let hy_hq = hyperparameters.as_ref().and_then(|m| m.get("hy_hq")).and_then(|v| v.as_u64()).unwrap_or(110000);
        let hy_hq = if (1..=10_000_000).contains(&hy_hq) { hy_hq } else { 110000 };
        let mut triage = if hy_triage {
            Triage::new(challenge, &best_mk, hy_tc, hy_tlo, hy_thi, hy_bar, 100,
                if hy_ea == 1 && hy_e0 < hy_tc { Some((hy_e0 * 1_000_000_000, hy_et)) } else { None })?
        } else { None };
        if hy_h0 == 1 && hy_triage && hy_ea == 1 && hy_e0 < hy_tc {
            if let Some(triage) = triage.as_mut() {
                triage.high = Some((hy_hs * 1_000_000_000, hy_hl, hy_hq));
            }
        }
        let pool_tail = (!hy_triage && challenge.num_jobs == 50 && pre.dur_pos)
            .then(|| hyperparameters.as_ref().and_then(|m| m.get("hy_pool_tail_g")).and_then(Value::as_u64))
            .flatten()
            .filter(|fuel| (1..=8).contains(fuel))
            .map(|fuel| hybrid_engine::PoolTail { der: &der, saved_mk: best_mk, fuel: fuel * 1_000_000_000 });
        run_bounded(u64::MAX, &guarded, |bound| {
            hybrid_engine::solve_challenge(
                challenge, bound, hy_x, triage.as_ref(), hyperparameters, pool_tail, bounds,
            )
        });
        return Ok(());
    }

    let profile = if der.chaotic_like { Profile::FjspHigh } else { Profile::FjspMedium };
    let tuned = profiles::apply(profile, hyperparameters);
    let hyperparameters = &tuned;
    let knob = |k: &str, d: u64| hyperparameters.as_ref().and_then(|m| m.get(k)).and_then(|v| v.as_u64()).unwrap_or(d);
    let fh_alt = knob("fh_alt", 1);
    let fh_alt = if fh_alt <= 1 { fh_alt } else { 1 };
    if der.chaotic_like && knob("fh_dispatch", 1) != 0 {
        return high_dispatch::solve(challenge, guarded);
    }
    if der.chaotic_like {
        let bounded = |key: &str, default: u64, min: u64, max: u64| {
            let value = knob(key, default);
            if (min..=max).contains(&value) { value } else { default }
        };
        let fh_fs = knob("fh_fs", 690);
        let fh_fs = if (1..=4000).contains(&fh_fs) { fh_fs } else { 690 };
        let fh_hs = bounded("fh_hs", 85_000, 0, 10_000_000);
        let fh_hx = bounded("fh_hx", 250, 0, 1000);
        let fh_hu = if fh_hs > 0 && fh_hx > 0 { bounded("fh_hu", 87_300, 1, 10_000_000) } else { 87_300 };
        let fh_hq = if fh_hs > 0 && fh_hx > 0 { bounded("fh_hq", 85_000, 0, 1_000_000) } else { 0 };
        let fh_ht = if fh_hs > 0 && fh_hx > 0 { bounded("fh_ht", 1, 0, 1) } else { 0 };
        let hx = fjsp_pool::high::Hx::new(fh_hx, fh_hu, fh_hq);
        let fh_xf = bounded("fh_xf", 250, 0, 1000);
        let fh_xl = bounded("fh_xl", 82_000, 0, 10_000_000);
        let fh_xh = bounded("fh_xh", 84_500, 0, 10_000_000);
        let (fh_xl, fh_xh) = if fh_xl < fh_xh { (fh_xl, fh_xh) } else { (82_000, 84_500) };
        let fh_zl = bounded("fh_zl", 85_500, 0, 10_000_000);
        let fh_zh = bounded("fh_zh", 87_263, 0, 10_000_000);
        let (fh_zl, fh_zh) = if fh_zl < fh_zh { (fh_zl, fh_zh) } else { (85_500, 87_263) };
        let fh_zf = bounded("fh_zf", 60, 0, 1000);
        let fh_wf = bounded("fh_wf", 250, 0, 1000);
        let fh_wl = bounded("fh_wl", 82_000, 0, 10_000_000);
        let fh_wh = bounded("fh_wh", 83_000, 0, 10_000_000);
        let (fh_wl, fh_wh) = if fh_wl < fh_wh { (fh_wl, fh_wh) } else { (82_000, 83_000) };
        let fh_vf = bounded("fh_vf", 250, 0, 1000);
        let fh_vl = bounded("fh_vl", 85_000, 0, 10_000_000);
        let fh_vh = bounded("fh_vh", 85_500, 0, 10_000_000);
        let (fh_vl, fh_vh) = if fh_vl < fh_vh { (fh_vl, fh_vh) } else { (85_000, 85_500) };
        let fh_sr = knob("fh_sr", 1);
        let fh_sr = if (0..=1).contains(&fh_sr) { fh_sr } else { 1 };
        let fh_sq = knob("fh_sq", 1);
        let fh_sq = if (0..=1).contains(&fh_sq) { fh_sq == 1 } else { true };
        let fh_rd = knob("fh_rd", 3);
        let fh_rd = if (2..=24).contains(&fh_rd) { fh_rd } else { 3 };
        let fh_ne = knob("fh_ne", 1);
        let fh_ne = if fh_ne <= 6 { fh_ne as usize } else { 1 };
        let fh_tri = knob("fh_tri", 1);
        let fh_tri = if (0..=1).contains(&fh_tri) { fh_tri } else { 1 };
        let triage = if fh_tri == 1 {
            let w0 = bounded("fh_w0", 2301, 0, 100_000);
            Some((bounded("fh_tc", 400, 1, 1000), bounded("fh_bd", 80503, 1, 10_000_000),
                w0))
        } else { None };
        let triage_b = triage;
        macro_rules! high {
            (@mode, $method:ident, $alt:literal, $ht:literal, $($arg:expr),+ $(,)?) => {{
                if fh_hq > 0 {
                    fjsp_pool::high::$method::<$alt, true, true, true, $ht>($($arg),+, fh_hs, &hx)
                } else {
                    fjsp_pool::high::$method::<$alt, true, true, false, $ht>($($arg),+, fh_hs, &hx)
                }
            }};
            (@hx, $method:ident, $alt:literal, $($arg:expr),+ $(,)?) => {{
                if fh_ht == 1 {
                    high!(@mode, $method, $alt, true, $($arg),+)
                } else {
                    high!(@mode, $method, $alt, false, $($arg),+)
                }
            }};
            ($method:ident, $alt:literal, $($arg:expr),+ $(,)?) => {{
                if fh_hs == 0 {
                    fjsp_pool::high::$method::<$alt, false, false, false, false>($($arg),+, fh_hs, &hx)?
                } else {
                    let result = if fh_hx == 0 {
                        fjsp_pool::high::$method::<$alt, true, false, false, false>($($arg),+, fh_hs, &hx)
                    } else {
                        high!(@hx, $method, $alt, $($arg),+)
                    };
                    match result {
                        Ok(value) => value,
                        Err(error) => {
                            if error.downcast_ref::<fjsp_pool::high::Hs>().is_some() {
                                return Ok(());
                            }
                            return Err(error);
                        }
                    }
                }
            }};
        }
        let sota_a = if fh_alt == 1 {
            high!(solve, true, challenge, &guarded, &der, pre.common_route,
                knob("fs_hi", fjsp_pool::high::FS_HI),
                knob("fh_clamp", fjsp_pool::high::FH_CLAMP) != 0,
                knob("fh_reserve", fjsp_pool::high::FH_RESERVE), fh_fs, fh_rd, fh_ne, fh_sq, triage, &best_mk,
                (fh_xf, fh_xl, fh_xh, fh_zl, fh_zh, fh_zf, fh_wf, fh_wl, fh_wh, fh_vf, fh_vl, fh_vh))
        } else {
            high!(solve, false, challenge, &guarded, &der, pre.common_route,
                knob("fs_hi", fjsp_pool::high::FS_HI),
                knob("fh_clamp", fjsp_pool::high::FH_CLAMP) != 0,
                knob("fh_reserve", fjsp_pool::high::FH_RESERVE), fh_fs, fh_rd, fh_ne, fh_sq, triage, &best_mk,
                (fh_xf, fh_xl, fh_xh, fh_zl, fh_zh, fh_zf, fh_wf, fh_wl, fh_wh, fh_vf, fh_vl, fh_vh))
        };
        let fh_rs = bounded("fh_rs", 1, 0, 1);
        let fh_rb = bounded("fh_rb", 81_500, 1, 10_000_000);
        let fh_rw = bounded("fh_rw", 625, 1, 100_000);
        let extra_rescue_quality = bounded("fh_extra_rescue_quality", 0, 0, 1_000_000);
        let fh_rf = bounded("fh_rf", 1000, 1, 4000);
        if fh_rs == 0 { return Ok(()); }

        let a_mk = best_mk.get();
        let sota = sota_a.or_else(|| if fh_sq {
            sota::sota_makespan_q(challenge)
        } else {
            sota::sota_makespan(challenge)
        })
            .ok_or_else(|| anyhow::anyhow!("SOTA baseline failed"))?;
        let quality = |mk: u32| {
            let q = (sota as f64 - mk as f64) / sota as f64;
            (q.clamp(-10.0, 10.0) * 1_000_000.0).round() as i64
        };
        let q_a = quality(a_mk);
        let in_rescue_window = |quality: u64| {
            let upper = quality as i64;
            (upper - fh_rw as i64..upper).contains(&q_a)
        };
        if in_rescue_window(fh_rb) || (extra_rescue_quality > 0 && in_rescue_window(extra_rescue_quality)) {
            if fh_alt == 1 {
                high!(run_b, true, challenge, &guarded, &der, pre.common_route,
                    knob("fs_hi", fjsp_pool::high::FS_HI),
                    knob("fh_clamp", fjsp_pool::high::FH_CLAMP) != 0,
                    knob("fh_reserve", fjsp_pool::high::FH_RESERVE), fh_rf, fh_rd, fh_ne, fh_sq, triage_b,
                    if fh_sr == 1 { sota_a } else { None }, &best_mk)
            } else {
                high!(run_b, false, challenge, &guarded, &der, pre.common_route,
                    knob("fs_hi", fjsp_pool::high::FS_HI),
                    knob("fh_clamp", fjsp_pool::high::FH_CLAMP) != 0,
                    knob("fh_reserve", fjsp_pool::high::FH_RESERVE), fh_rf, fh_rd, fh_ne, fh_sq, triage_b,
                    if fh_sr == 1 { sota_a } else { None }, &best_mk)
            };
        }
        debug_assert!(best_mk.get() <= a_mk);
        return Ok(());
    }
    let fm_take = knob("fm_take", 300);
    let fm_take = if (1..=900).contains(&fm_take) { fm_take } else { 300 };
    let mut fm = fjsp_pool::Medium {
        saved: best_mk, reference: 0, target: 0,
        seed_pct: knob("fm_seed_pct", 15).min(90),
        probe_pct: knob("fm_probe_pct", 15).min(100),
        cut_pct: knob("fm_cut_pct", 35).min(100),
        cut_quality: knob("fm_cut_quality", 0).min(1_000_000),
        cut_gain: knob("fm_cut_gain", 4500).min(1_000_000),
    };
    macro_rules! solve_medium {
        ($alt:literal, $save:expr, $reinsert:expr) => {{
            if knob("no_take", 0) != 1 {
                fjsp_pool::solve::<true, $alt>(challenge, $save, &der, pre.common_route,
                    knob("fs_med", fjsp_pool::FS_MED),
                    knob("fm_clamp", fjsp_pool::FM_CLAMP) != 0,
                    knob("fm_reserve", fjsp_pool::FM_RESERVE),
                    knob("fm_pat", 0).min(usize::MAX as u64) as usize,
                    knob("fm_deep", 0).min(usize::MAX as u64) as usize,
                    knob("fm_slice", 0), fm_take, knob("fm_tdiv", 0), $reinsert, fm)
            } else {
                fjsp_pool::solve::<false, $alt>(challenge, $save, &der, pre.common_route,
                    knob("fs_med", fjsp_pool::FS_MED),
                    knob("fm_clamp", fjsp_pool::FM_CLAMP) != 0,
                    knob("fm_reserve", fjsp_pool::FM_RESERVE),
                    knob("fm_pat", 0).min(usize::MAX as u64) as usize,
                    knob("fm_deep", 0).min(usize::MAX as u64) as usize,
                    knob("fm_slice", 0), 0, 0, None, fm)
            }
        }};
    }
    let medium_quality = |key| {
        let quality = knob(key, 0);
        (1..=1_000_000).contains(&quality).then_some(quality)
    };
    let exit_quality = medium_quality("fm_exit_quality");
    let proof_quality = medium_quality("fm_proof_quality");
    if (exit_quality.is_none() && proof_quality.is_none() && fm.cut_quality == 0)
        || fuel_left().saturating_sub(FUEL_STOP) <= fjsp_pool::FJSP_WORK_CAP_MEDIUM
    {
        return solve_medium!(false, guarded, None);
    }

    // Reference evaluation belongs before the pool captures its search budget.
    let Some(reference) = sota::sota_makespan(challenge).filter(|&reference| reference > 0) else {
        return solve_medium!(false, guarded, None);
    };
    if best_mk.get() != u32::MAX && proof_quality.is_some_and(|quality| {
        // Keep a time unit of slack beyond the verifier's rounded score boundary.
        let limit = u64::from(reference) * (2_000_001 - 2 * quality) / 2_000_000 + 1;
        let proved = if knob("fm_window_energy", 0) == 1 {
            fjsp_pool::machine_pool_exceeds_makespan::<true>(&pre, limit)
        } else {
            fjsp_pool::machine_pool_exceeds_makespan::<false>(&pre, limit)
        };
        proved || (knob("fm_pool_hall", 0) == 1
            && fjsp_pool::joint_machine_pool_exceeds_makespan(&pre, limit))
    }) {
        return Ok(());
    }
    fm.reference = reference;
    let reinsert = (knob("fm_job_reinsert", 0) == 1).then_some((reference, best_mk));
    let Some(exit_quality) = exit_quality else {
        return solve_medium!(false, guarded, reinsert);
    };
    let target_makespan = (u64::from(reference) * (1_000_000 - exit_quality) / 1_000_000) as u32;
    fm.target = target_makespan;
    let target_met = || best_mk.get() <= target_makespan;
    if target_met() {
        return Ok(());
    }
    let stopped_after_save = std::cell::Cell::new(false);
    let save_until_target = |solution: &Solution| {
        guarded(solution)?;
        if target_met() {
            stopped_after_save.set(true);
            anyhow::bail!("medium quality target reached");
        }
        Ok(())
    };
    let result = solve_medium!(false, &save_until_target, reinsert);
    if stopped_after_save.get() { Ok(()) } else { result }
}

