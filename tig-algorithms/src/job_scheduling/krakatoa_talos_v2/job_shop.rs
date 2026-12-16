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
        // For the best and worst ranked candidates the power is exactly one or zero.
        let weighted = if frac == 0.0 || frac == 1.0 {frac} else {frac.powf(exp)};
        let w = flat + sharp * weighted;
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

#[inline]
fn score_candidate_specialized<const RULE: u8>(
    pre: &Pre, job: usize, product: usize, op_idx: usize,
    ops_rem: usize, op: &OpInfo, machine: usize, pt: u32, time: u32,
    target_mk: Option<u32>, best_end: u32, second_end: u32, best_cnt_total: usize,
    progress: f64, job_bias: f64, machine_penalty: f64, dynamic_load: f64,
    route_pref: Option<&RoutePrefLite>, route_w: f64, jitter: f64,
) -> f64 {
    if RULE == 0 {
        score_candidate_adaptive(pre, job, product, op_idx, ops_rem, op, machine, pt, time, target_mk, best_end, second_end, best_cnt_total, progress, job_bias, machine_penalty, dynamic_load, route_pref, route_w, jitter)
    } else if RULE == 1 {
        score_candidate_bn_heavy(pre, job, product, op_idx, ops_rem, op, machine, pt, time, target_mk, best_end, second_end, best_cnt_total, progress, job_bias, machine_penalty, dynamic_load, route_pref, route_w, jitter)
    } else if RULE == 2 {
        score_candidate_end_tight(pre, job, product, op_idx, ops_rem, op, machine, pt, time, target_mk, best_end, second_end, best_cnt_total, progress, job_bias, machine_penalty, dynamic_load, route_pref, route_w, jitter)
    } else if RULE == 3 {
        score_candidate_critical_path(pre, job, product, op_idx, ops_rem, op, machine, pt, time, target_mk, best_end, second_end, best_cnt_total, progress, job_bias, machine_penalty, dynamic_load, route_pref, route_w, jitter)
    } else if RULE == 4 {
        score_candidate_most_work(pre, job, product, op_idx, ops_rem, op, machine, pt, time, target_mk, best_end, second_end, best_cnt_total, progress, job_bias, machine_penalty, dynamic_load, route_pref, route_w, jitter)
    } else if RULE == 5 {
        score_candidate_least_flex(pre, job, product, op_idx, ops_rem, op, machine, pt, time, target_mk, best_end, second_end, best_cnt_total, progress, job_bias, machine_penalty, dynamic_load, route_pref, route_w, jitter)
    } else if RULE == 6 {
        score_candidate_regret(pre, job, product, op_idx, ops_rem, op, machine, pt, time, target_mk, best_end, second_end, best_cnt_total, progress, job_bias, machine_penalty, dynamic_load, route_pref, route_w, jitter)
    } else if RULE == 7 {
        score_candidate_shortest_proc(pre, job, product, op_idx, ops_rem, op, machine, pt, time, target_mk, best_end, second_end, best_cnt_total, progress, job_bias, machine_penalty, dynamic_load, route_pref, route_w, jitter)
    } else {
        score_candidate_flex_balance(pre, job, product, op_idx, ops_rem, op, machine, pt, time, target_mk, best_end, second_end, best_cnt_total, progress, job_bias, machine_penalty, dynamic_load, route_pref, route_w, jitter)
    }
}

#[inline]
fn construct_solution_conflict_dispatch<const USE_JB: bool, const USE_MP: bool, const USE_ROUTE: bool, const CHAOTIC: bool>(
    challenge: &Challenge, pre: &Pre, rule: Rule, k: usize, target_mk: Option<u32>,
    rng: &mut SmallRng, job_bias: Option<&[f64]>, machine_penalty: Option<&[f64]>,
    route_pref: Option<&RoutePrefLite>, route_w: f64,
) -> Result<(Solution, u32, f64)> {
    match rule {
        Rule::Adaptive => construct_solution_conflict_impl::<0, USE_JB, USE_MP, USE_ROUTE, CHAOTIC>(challenge, pre, k, target_mk, rng, job_bias, machine_penalty, route_pref, route_w),
        Rule::BnHeavy => construct_solution_conflict_impl::<1, USE_JB, USE_MP, USE_ROUTE, CHAOTIC>(challenge, pre, k, target_mk, rng, job_bias, machine_penalty, route_pref, route_w),
        Rule::EndTight => construct_solution_conflict_impl::<2, USE_JB, USE_MP, USE_ROUTE, CHAOTIC>(challenge, pre, k, target_mk, rng, job_bias, machine_penalty, route_pref, route_w),
        Rule::CriticalPath => construct_solution_conflict_impl::<3, USE_JB, USE_MP, USE_ROUTE, CHAOTIC>(challenge, pre, k, target_mk, rng, job_bias, machine_penalty, route_pref, route_w),
        Rule::MostWork => construct_solution_conflict_impl::<4, USE_JB, USE_MP, USE_ROUTE, CHAOTIC>(challenge, pre, k, target_mk, rng, job_bias, machine_penalty, route_pref, route_w),
        Rule::LeastFlex => construct_solution_conflict_impl::<5, USE_JB, USE_MP, USE_ROUTE, CHAOTIC>(challenge, pre, k, target_mk, rng, job_bias, machine_penalty, route_pref, route_w),
        Rule::Regret => construct_solution_conflict_impl::<6, USE_JB, USE_MP, USE_ROUTE, CHAOTIC>(challenge, pre, k, target_mk, rng, job_bias, machine_penalty, route_pref, route_w),
        Rule::ShortestProc => construct_solution_conflict_impl::<7, USE_JB, USE_MP, USE_ROUTE, CHAOTIC>(challenge, pre, k, target_mk, rng, job_bias, machine_penalty, route_pref, route_w),
        Rule::FlexBalance => construct_solution_conflict_impl::<8, USE_JB, USE_MP, USE_ROUTE, CHAOTIC>(challenge, pre, k, target_mk, rng, job_bias, machine_penalty, route_pref, route_w),
    }
}

fn construct_solution_conflict(
    challenge: &Challenge, pre: &Pre, rule: Rule, k: usize, target_mk: Option<u32>,
    rng: &mut SmallRng, job_bias: Option<&[f64]>, machine_penalty: Option<&[f64]>,
    route_pref: Option<&RoutePrefLite>, route_w: f64,
) -> Result<(Solution, u32, f64)> {
    let use_jb = job_bias.is_some();
    let use_mp = machine_penalty.is_some();
    let use_route = route_pref.is_some() && route_w > 0.0;
    match (pre.chaotic_like, use_jb, use_mp, use_route) {
        (false, false, false, false) => construct_solution_conflict_dispatch::<false, false, false, false>(challenge, pre, rule, k, target_mk, rng, job_bias, machine_penalty, route_pref, route_w),
        (false, false, false, true) => construct_solution_conflict_dispatch::<false, false, true, false>(challenge, pre, rule, k, target_mk, rng, job_bias, machine_penalty, route_pref, route_w),
        (false, false, true, false) => construct_solution_conflict_dispatch::<false, true, false, false>(challenge, pre, rule, k, target_mk, rng, job_bias, machine_penalty, route_pref, route_w),
        (false, false, true, true) => construct_solution_conflict_dispatch::<false, true, true, false>(challenge, pre, rule, k, target_mk, rng, job_bias, machine_penalty, route_pref, route_w),
        (false, true, false, false) => construct_solution_conflict_dispatch::<true, false, false, false>(challenge, pre, rule, k, target_mk, rng, job_bias, machine_penalty, route_pref, route_w),
        (false, true, false, true) => construct_solution_conflict_dispatch::<true, false, true, false>(challenge, pre, rule, k, target_mk, rng, job_bias, machine_penalty, route_pref, route_w),
        (false, true, true, false) => construct_solution_conflict_dispatch::<true, true, false, false>(challenge, pre, rule, k, target_mk, rng, job_bias, machine_penalty, route_pref, route_w),
        (false, true, true, true) => construct_solution_conflict_dispatch::<true, true, true, false>(challenge, pre, rule, k, target_mk, rng, job_bias, machine_penalty, route_pref, route_w),
        (true, false, false, false) => construct_solution_conflict_dispatch::<false, false, false, true>(challenge, pre, rule, k, target_mk, rng, job_bias, machine_penalty, route_pref, route_w),
        (true, false, false, true) => construct_solution_conflict_dispatch::<false, false, true, true>(challenge, pre, rule, k, target_mk, rng, job_bias, machine_penalty, route_pref, route_w),
        (true, false, true, false) => construct_solution_conflict_dispatch::<false, true, false, true>(challenge, pre, rule, k, target_mk, rng, job_bias, machine_penalty, route_pref, route_w),
        (true, false, true, true) => construct_solution_conflict_dispatch::<false, true, true, true>(challenge, pre, rule, k, target_mk, rng, job_bias, machine_penalty, route_pref, route_w),
        (true, true, false, false) => construct_solution_conflict_dispatch::<true, false, false, true>(challenge, pre, rule, k, target_mk, rng, job_bias, machine_penalty, route_pref, route_w),
        (true, true, false, true) => construct_solution_conflict_dispatch::<true, false, true, true>(challenge, pre, rule, k, target_mk, rng, job_bias, machine_penalty, route_pref, route_w),
        (true, true, true, false) => construct_solution_conflict_dispatch::<true, true, false, true>(challenge, pre, rule, k, target_mk, rng, job_bias, machine_penalty, route_pref, route_w),
        (true, true, true, true) => construct_solution_conflict_dispatch::<true, true, true, true>(challenge, pre, rule, k, target_mk, rng, job_bias, machine_penalty, route_pref, route_w),
    }
}

#[inline]
fn construct_solution_conflict_impl<const RULE: u8, const USE_JB: bool, const USE_MP: bool, const USE_ROUTE: bool, const CHAOTIC: bool>(
    challenge: &Challenge, pre: &Pre, k: usize, target_mk: Option<u32>,
    rng: &mut SmallRng, job_bias: Option<&[f64]>, machine_penalty: Option<&[f64]>,
    route_pref: Option<&RoutePrefLite>, route_w: f64,
) -> Result<(Solution, u32, f64)> {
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
    let chaotic_like = CHAOTIC;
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
    let mut job_bias_cur: Vec<f64> = if USE_JB { vec![0.0; num_jobs] } else { Vec::new() };
    let job_bias = if USE_JB { job_bias.unwrap_or(&[]) } else { &[][..] };
    let machine_penalty = if USE_MP { machine_penalty.unwrap_or(&[]) } else { &[][..] };
    let route_pref = if USE_ROUTE { route_pref } else { None };
    let route_w = if USE_ROUTE { route_w } else { 0.0 };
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
                if ready_by_machine[m].is_empty() { continue; }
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
                        if USE_JB { job_bias_cur[job] = job_bias.get(job).copied().unwrap_or(0.0); }
                        let op = &pre.product_ops[product][op_idx];
                        if op.flex == 0 || op.machines.is_empty() || op.min_pt >= INF {
                            job_best_end[job] = INF;
                            job_second_end[job] = INF;
                            job_best_cnt_total[job] = 0;
                            job_best_cnt_idle[job] = 0;
                        } else {
                            let (best_end, second_end, best_cnt_total, best_cnt_idle) =
                                if op.machines.len()==1 && time.saturating_add(pt)<INF {
                                    (time+pt, INF, 1, 1)
                                } else {
                                    best_second_and_counts(time,&machine_avail,op)
                                };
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
                    let jb = if USE_JB { job_bias_cur[job] } else { 0.0 };
                    let tie_idle = op.flex >= 2 && job_best_cnt_idle[job] > 1;
                    let tie_frac = if tie_idle {
                        ((job_best_cnt_idle[job].saturating_sub(1) as f64) / (op.flex as f64).max(1.0)).clamp(0.0, 1.0)
                    } else { 0.0 };
                    let mp_eff = if USE_MP {
                        if tie_frac > 0.0 {
                            (machine_penalty.get(m).copied().unwrap_or(0.0) * (0.72 + 0.20*progress) + (0.10 + 0.16*(1.0-progress))*tie_frac).clamp(0.0, 1.0)
                        } else {
                            machine_penalty.get(m).copied().unwrap_or(0.0)
                        }
                    } else { 0.0 };
                    let route_w_eff = if USE_ROUTE {
                        if tie_frac > 0.0 {
                            route_w * (0.60 + 0.22*progress - 0.16*tie_frac).clamp(0.36, 0.82)
                        } else {
                            route_w
                        }
                    } else { 0.0 };
                    let jitter = if k > 0 { rng.gen::<f64>()*1e-9 } else { 0.0 };
                    let dynamic_load_m = machine_load[m];
                    let base = score_candidate_specialized::<RULE>(pre, job, product, op_idx, ops_rem, op, m, pt, time, target_mk, job_best_end[job], job_second_end[job], job_best_cnt_total[job], progress, jb, mp_eff, dynamic_load_m, route_pref, route_w_eff, jitter);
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
    let mut left_pt_sum = unsafe { at(pt, at(seq, run_start)) };
    let mut right_pt_sum = unsafe { at(pt, at(seq, run_end)) };
    for d in 1..=max_dist {
        let pos = run_start;
        let to = run_start + d;
        left_pt_sum += unsafe { at(pt, at(seq, to)) };
        let node_u = unsafe { at(seq, pos) };
        let node_v = unsafe { at(seq, to) };
        let est_mk = if d == 1 {
            estimate_swap_mk(node_u, node_v, heads, tails, pt, job_pred, job_succ, machine_pred, machine_succ)
        } else {
            estimate_block_insertion_backward(pos, to, seq, heads, tails, pt, left_pt_sum, job_pred, job_succ, machine_pred, machine_succ)
        };
        let lu = unsafe { at(node_local, node_u) };
        let lv = unsafe { at(node_local, node_v) };
        let (a, b) = if lu < lv { (lu, lv) } else { (lv, lu) };
        let tabu_idx = pair_base + b * (b - 1) / 2 + a;
        let is_tabu = unsafe { at(tabu_expiry, tabu_idx) } > iter;
        let aspiration = est_mk < best_global_mk;
        let adj_mk = est_mk.saturating_sub(div_bonus);
        take_adj_move(!is_tabu || aspiration, adj_mk, (m, pos, to, est_mk), best_move_key, best_move, best_tie_n, tseed);
        take_adj_move(true, adj_mk, (m, pos, to, est_mk), relaxed_key, relaxed_move, relaxed_tie_n, tseed);
        if EXPAND && d > 1 {
            let extra = estimate_block_insertion_forward(pos.min(to),pos.max(to),seq,heads,tails,pt,left_pt_sum,
                    job_pred,job_succ,machine_pred,machine_succ);
            let score=extra.saturating_sub(div_bonus);
            take_adj_move(!is_tabu || extra<best_global_mk,score,(m,to,pos,extra),
                          best_move_key,best_move,best_tie_n,tseed);
            take_adj_move(true,score,(m,to,pos,extra),relaxed_key,relaxed_move,relaxed_tie_n,tseed);
        }


        if block_len > 2 {
            let pos = run_end;
            let to = run_end - d;
            right_pt_sum += unsafe { at(pt, at(seq, to)) };
            let node_u = unsafe { at(seq, pos) };
            let node_v = unsafe { at(seq, to) };
            let est_mk = if d == 1 {
                estimate_swap_mk(node_v, node_u, heads, tails, pt, job_pred, job_succ, machine_pred, machine_succ)
            } else {
                estimate_block_insertion_forward(to, pos, seq, heads, tails, pt, right_pt_sum, job_pred, job_succ, machine_pred, machine_succ)
            };
            let lu = unsafe { at(node_local, node_u) };
            let lv = unsafe { at(node_local, node_v) };
            let (a, b) = if lu < lv { (lu, lv) } else { (lv, lu) };
            let tabu_idx = pair_base + b * (b - 1) / 2 + a;
            let is_tabu = unsafe { at(tabu_expiry, tabu_idx) } > iter;
            let aspiration = est_mk < best_global_mk;
            let adj_mk = est_mk.saturating_sub(div_bonus);
            take_adj_move(!is_tabu || aspiration, adj_mk, (m, pos, to, est_mk), best_move_key, best_move, best_tie_n, tseed);
            take_adj_move(true, adj_mk, (m, pos, to, est_mk), relaxed_key, relaxed_move, relaxed_tie_n, tseed);
        if EXPAND && d > 1 {
            let extra = estimate_block_insertion_backward(pos.min(to),pos.max(to),seq,heads,tails,pt,right_pt_sum,
                    job_pred,job_succ,machine_pred,machine_succ);
            let score=extra.saturating_sub(div_bonus);
            take_adj_move(!is_tabu || extra<best_global_mk,score,(m,to,pos,extra),
                          best_move_key,best_move,best_tie_n,tseed);
            take_adj_move(true,score,(m,to,pos,extra),relaxed_key,relaxed_move,relaxed_tie_n,tseed);
        }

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
                let x = node_local[u];
                let y = node_local[v];
                let b = x.max(y);
                let expiry = tabu_expiry[pair_base + b * (b - 1) / 2 + x.min(y)];
                let score = estimate.saturating_sub(div_bonus);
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

type HGraph = hybrid_engine::graph::Graph;
type HModel = hybrid_engine::model::Model;
#[path = "ember_hfs_construct.rs"]
mod hfs_construct;
#[path = "ember_fjsp_engine.rs"]
mod hybrid_engine;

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
    let mk = hg.evaluate_js()?;
    hg.compute_tails_js();
    let mut node = NONE_USIZE;
    for &u in sinks {
        if unsafe { *hg.head.get_unchecked(u) + *pt.get_unchecked(u) } == mk { node = u; break; }
    }
    if node == NONE_USIZE { return None; }
    Some((mk, node))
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
    tabu_path_search::<EXPAND,OUTSIDE,false>(pre,challenge,base_sol,max_iterations,tenure_base,0)
}
fn tabu_path_search<const EXPAND:bool, const OUTSIDE:bool,const ALTERNATE:bool>(pre: &Pre, challenge: &Challenge, base_sol: &Solution, max_iterations: usize, tenure_base: usize, target: u32) -> Result<Option<(Solution, u32)>> {
    let mut ds = build_disj_from_solution(pre, challenge, base_sol)?;
    if ds.node_pt.iter().any(|&p| p == 0) { return tabu_search_phase_legacy(pre, challenge, base_sol, max_iterations, tenure_base); }
    let bound = job_shop_lower_bound(pre, challenge.num_machines);
    let cp_job_first = !ALTERNATE || !OUTSIDE;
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
    let crit_ml = ds.machine_seq.iter().map(|q| q.len()).max().unwrap_or(0).max(1);
    let mut crit_flat = vec![0usize; ds.num_machines * crit_ml];
    let mut crit_cnt = vec![0usize; ds.num_machines];
    let mut machine_last_pick = vec![0usize; ds.num_machines];
    let mut best_global_pos = node_local.clone();
    let mut guided_kicks: Vec<(u32, usize, usize)> = Vec::with_capacity(ds.num_machines);
    let mut guided_used_machine = vec![0u8; ds.num_machines];
    for j in 0..ds.num_jobs { let base = ds.job_offsets[j]; let end = ds.job_offsets[j+1]; for k in (base+1)..end { job_pred_node[k] = k-1; } }
    rebuild_machine_pred_nodes(&ds, &mut machine_pred_node);
    let hm = HModel::build(challenge);
    let mut hg = HGraph::new(&hm);
    let sinks: Vec<usize> = (0..n).filter(|&u| ds.job_succ[u] == NONE_USIZE).collect();
    let mut path_buf: Vec<usize> = Vec::with_capacity(ds.num_machines * 8);
    match reload_inc(&ds, &mut current_pos, &mut node_machine, &mut machine_pred_node, &mut prep, &mut hg, &hm, &sinks) {
        Some((mk0, node0)) => { cur_mk = mk0; mk_node = node0; }
        None => return Ok(None),
    }
    let kick_step = (max_no_improve / 4).max(1); let diversify_threshold = (max_no_improve/3).max(20); let diversify_unit = (pre.avg_op_min * (0.10 + 0.16*pre.jobshopness + 0.06*pre.high_flex)).max(1.0) as u32; let mut kicks_left = 4usize;
    let limit = if (1..=5000).contains(&n) && max_iterations >= 200_000 { max_iterations * 5 / 8 } else { max_iterations };
    for iter in 0..limit {
        if ALTERNATE && iter % 256 == 0 && independent::exhausted() {
            break;
        }

        if cur_mk as u64 == bound || cur_mk <= target { break; }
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

        crit_cnt.fill(0);
        walk_crit(&hg.head, &prep.pt_s, &job_pred_node, &machine_pred_node, mk_node, &node_machine, &current_pos, &mut crit_cnt, &mut crit_flat, crit_ml, cp_job_first);
        let diversify = ((no_improve.saturating_sub(diversify_threshold) as f64) / (max_no_improve.saturating_sub(diversify_threshold).max(1) as f64)).clamp(0.0, 1.0);
        let div_scale = (diversify_unit as f64) * diversify;
        let use_insertions = n <= 5000 || no_improve >= diversify_threshold / 2;
        let mut best_move: Option<(usize,usize,usize,u32)> = None; let mut best_move_key = u32::MAX;
        let mut relaxed_move: Option<(usize,usize,usize,u32)> = None; let mut relaxed_key = u32::MAX;
        let mut best_tie_n = 0u64; let mut relaxed_tie_n = 0u64;
        for m in 0..ds.num_machines {
            let cnt = crit_cnt[m];
            if cnt < 2 { continue; }
            let positions = &crit_flat[(m + 1) * crit_ml - cnt..(m + 1) * crit_ml];
            let seq = &ds.machine_seq[m];
            let mut run_start = positions[0];
            let mut run_end = positions[0];
            let mut prev_pos = positions[0];
            let mut prev_node = seq[prev_pos];
            for idx in 1..positions.len() {
                let pos = positions[idx];
                let node = seq[pos];
                if pos == prev_pos + 1 && hg.head[node] == hg.head[prev_node].saturating_add(ds.node_pt[prev_node]) {
                    run_end = pos;
                } else {
                    if run_end > run_start {
                        consider_n5_block::<EXPAND,OUTSIDE,_,_>(
                            m, run_start, run_end, seq, iter, use_insertions, best_global_mk, div_scale,
                            &hg.head, &hg.qend, &prep.pt_s, &job_pred_node, &prep.job_succ_s, &machine_pred_node, &prep.machine_succ_s,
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
                relocate_machine_seq(&mut ds.machine_seq[m], from, to);
                {
                    let seq = &ds.machine_seq[m];
                    let (lo2, hi2) = if from < to { (from, to) } else { (to, from) };
                    let s0 = lo2.saturating_sub(1);
                    let e0 = (hi2 + 1).min(seq.len() - 1);
                    for i in s0..=e0 {
                        prep.machine_succ_s[seq[i]] = if i + 1 < seq.len() { seq[i + 1] as u32 } else { n as u32 };
                    }
                }
                if from + 1 == to || to + 1 == from { hg.swap_adjacent(node_a as u32, node_b as u32); } else { hg.relocate_within(node_a, to); }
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
                match eval_inc(&mut hg, &sinks, &prep.pt_s) {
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
        // Unsequenced machines have no arcs yet. The same forward and
        // backward labels serve all candidates for this selection round.
        if !sbp_heads_tails_excl(&ds, NONE_USIZE, &mut b) { return None; }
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
                            let e=t.max(b.head[nd]).saturating_add(ds.node_pt[nd]);
                            let c=e.saturating_add(b.tail[nd]);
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

fn job_shop_lower_bound(pre: &Pre, machines: usize) -> u64 {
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

// Assign the expensive portfolio only after trying a reference-based walk.
// In the uncertain region keep the original seeds and repair trajectories.
// An improvement is verified before the search can terminate.
pub fn solve(
    c: &Challenge, save: &dyn Fn(&Solution) -> Result<()>,
    pre: &Pre, effort: &EffortConfig, reference: &Solution, base: u32,
) -> Result<()> {
    let best = std::cell::Cell::new(base);
    let elite = std::cell::RefCell::new(None::<Solution>);
    let donor = std::cell::RefCell::new(None::<Solution>);
    let keep = |solution: &Solution| -> Result<()> {
        let span = c.evaluate_makespan(solution)?;
        if span < best.get() {
            save(solution)?;
            best.set(span);
            if u64::from(span)*1000 <= u64::from(base)*905 {
                *donor.borrow_mut()=elite.replace(Some(solution.clone()));
            }
        }
        Ok(())
    };
    solve_reference(c,&keep,pre,effort,reference,base)?;
    let ratio = |v:u32| u64::from(v)*10_000/u64::from(base.max(1));
    let span=best.get();
    if !(8937..=9005).contains(&ratio(span)) || pre.total_ops>5000 ||
       job_shop_lower_bound(pre,c.num_machines)*1000 > u64::from(base)*895 ||
       !pre.product_ops.iter().flatten().all(|op| op.machines.len()==1 && op.min_pt>0) {
        return Ok(());
    }
    // Incumbents agree on most local orders. Switch stretches on the critical
    // path and verify the complete disjunctive graph after each switch.
    let start=elite.borrow().clone().unwrap_or_else(||reference.clone());
    let guide=donor.borrow().clone().unwrap_or_else(||reference.clone());
    let mut current=start;
    for (salt,parent) in [(2,&guide),(17,reference)] {
        if let Some((child,_))=partition_repair(pre,c,&current,parent,salt,145){
            keep(&child)?;
            current=child;
        }
    }
    if ratio(best.get())>8936 {
        if let Some((child,_))=active_repair(pre,c,&current,18)?{keep(&child)?;}
    }
    // A large gap to the resource bound leaves room for a different machine
    // ordering. Continue the independent portfolio there, with its own budget.
    let bound=job_shop_lower_bound(pre,c.num_machines);
    let wide_gap=u64::from(span).saturating_sub(bound)*1000 >= u64::from(base)*30;
    if ratio(best.get())>8936 && (ratio(span)<=8970 || wide_gap) {
        let budget=if wide_gap {340_000_000_000} else {148_000_000_000};
        independent::repair(c,pre,effort,base,best.get(),budget,save)?;
    }
    Ok(())
}

// Remove two jobs from a feasible machine order and close up the remaining
// schedule. Reinsert each route into the earliest free interval on its fixed
// machine. This can move operations across several critical blocks at once.
fn reinsert_job_pair(pre: &Pre, machines: usize, origin: &Solution, first: usize, second: usize,
                     ordered: &[(u32, usize, usize)]) -> (Solution, u32) {
    let mut result = origin.clone();
    let mut machine_ready = vec![0; machines];
    let mut job_ready = vec![0; origin.job_schedule.len()];
    let mut calendars = vec![Vec::<(u32, u32)>::new(); machines];
    for &(_, j, k) in ordered {
        if j == first || j == second { continue; }
        let machine = origin.job_schedule[j][k].0;
        let begin = machine_ready[machine].max(job_ready[j]);
        let end = begin + pre.product_ops[pre.job_products[j]][k].min_pt;
        result.job_schedule[j][k].1 = begin;
        calendars[machine].push((begin, end));
        machine_ready[machine] = end;
        job_ready[j] = end;
    }
    for j in [first, second] {
        for (k, slot) in result.job_schedule[j].iter_mut().enumerate() {
            let duration = pre.product_ops[pre.job_products[j]][k].min_pt;
            let calendar = &mut calendars[slot.0];
            let mut begin = job_ready[j];
            let mut pos = calendar.partition_point(|&(_, end)| end <= begin);
            while pos < calendar.len() && calendar[pos].0 < begin + duration {
                begin = calendar[pos].1;
                pos += 1;
            }
            slot.1 = begin;
            job_ready[j] = begin + duration;
            calendar.insert(pos, (begin, job_ready[j]));
        }
    }
    (result, job_ready.into_iter().max().unwrap_or(0))
}

fn reinsert_bottleneck_jobs(c: &Challenge, pre: &Pre, origin: &Solution, span: u32)
    -> Result<Option<(Solution, u32)>> {
    if c.num_jobs < 2 { return Ok(None); }
    let ds = build_disj_from_solution(pre, c, origin)?;
    let mut eval = EvalBuf::new(ds.n);
    let Some((compressed, _)) = eval_disj_topo(&ds, &mut eval) else { return Ok(None) };
    let mut tail = vec![0u32; ds.n + 1];
    for &u in eval.topo.iter().rev() {
        tail[u] = ds.node_pt[u] + tail[ds.job_succ[u].min(ds.n)].max(tail[eval.machine_succ[u].min(ds.n)]);
    }
    let mut jobs: Vec<_> = (0..ds.num_jobs).collect();
    jobs.sort_by_cached_key(|&j| {
        let ops = ds.job_offsets[j]..ds.job_offsets[j + 1];
        let critical_work: u32 = ops.filter(|&u| eval.start[u] + tail[u] == compressed)
            .map(|u| ds.node_pt[u]).sum();
        (std::cmp::Reverse(critical_work), j)
    });
    let mut ordered = Vec::with_capacity(ds.n);
    for (j, row) in origin.job_schedule.iter().enumerate() {
        ordered.extend(row.iter().enumerate().map(|(k, &(_, t))| (t,j,k)));
    }
    ordered.sort_unstable();
    let mut winner = None;
    let mut best = u32::MAX;
    for &a in jobs.iter().take(4) {
        for &b in jobs.iter().take(6) {
            if a == b { continue; }
            let (trial, value) = reinsert_job_pair(pre, c.num_machines, origin, a, b, &ordered);
            if trial.job_schedule != origin.job_schedule && value < best {
                winner = Some(trial);
                best = value;
            }
        }
    }
    if let Some(trial) = winner {
        if best <= span + span / 50 {
            if let Some((improved, mk)) = tabu_search_variant::<true,true>(pre, c, &trial, 16_000, 17)? {
                if mk < span { return Ok(Some((improved,mk))); }
            }
            if best < span { return Ok(Some((trial,best))); }
        }
    }
    Ok(None)
}

fn solve_reference(
    c: &Challenge, save: &dyn Fn(&Solution) -> Result<()>,
    pre: &Pre, effort: &EffortConfig, reference: &Solution, base: u32,
) -> Result<()> {
    let lb = job_shop_lower_bound(pre, c.num_machines);
    if lb >= u64::from(base) { return Ok(()); }
    // With this certified lower bound the deep search cannot reach the
    // competitive region. The short reference walk still supplies a schedule.
    let low_potential = lb * 1000 > u64::from(base) * 895;
    let best = std::cell::RefCell::new((reference.clone(), base));
    let runner_up = std::cell::RefCell::new(None);
    let history = std::cell::RefCell::new(Vec::new());
    let complete = std::cell::Cell::new(false);
    let accept = |candidate: &Solution| -> Result<()> {
        let span = c.evaluate_makespan(candidate)?;
        if span < best.borrow().1 {
            save(candidate)?;
            if u64::from(span)*1000 <= u64::from(base)*916 {
                history.borrow_mut().push((candidate.clone(),span));
            }
            *runner_up.borrow_mut() = Some(best.replace((candidate.clone(),span)));
            if u64::from(span) == lb || u64::from(span)*10000 <= u64::from(base)*8918 {
                complete.set(true);
                return Err(anyhow!("verified incumbent reached search target"));
            }
        }
        Ok(())
    };
    let repair = tabu_search_phase(pre,c,reference,effort.job_shop_iters.min(18_000),19)?;
    if let Some((s,_))=repair {
        let status = accept(&s);
        if complete.get() {return Ok(());}
        status?;
    }
    if low_potential {return Ok(());}
    let (seed, span) = best.borrow().clone();
    if pre.total_ops <= 5000 && pre.product_ops.iter().flatten().all(|op| op.machines.len()==1 && op.min_pt>0) {
        if let Some((child,_)) = reinsert_bottleneck_jobs(c,pre,&seed,span)? {
            let status = accept(&child);
            if complete.get() {return Ok(());}
            status?;
        }
    }
    let (warm_start, pilot) = best.borrow().clone();
    let status = deep_search(c, &accept, pre, effort, base, &warm_start, pilot);
    if complete.get() {return Ok(());}
    status?;
    let (current, span) = best.into_inner();
    let relative = u64::from(span) * 1000 / u64::from(base.max(1));
    if !(891..=909).contains(&relative) {return Ok(());}
    let mut winner = (current.clone(),span);
    // The previous best is usually only a few moves away. Use the furthest
    // competitive schedule as a guide so recombination changes whole blocks.
    if (892..=896).contains(&relative) {
        let key = ts_seed_key(pre,c.num_machines,&current);
        let donor = history.into_inner().into_iter()
            .filter(|(_,m)| *m>span && *m<=span+span/52)
            .max_by_key(|(s,m)| {
                let distance=ts_seed_key_distance(&key,&ts_seed_key(pre,c.num_machines,s));
                distance*1000 / (1+(*m-span)/12)
            });
        if let Some((donor,dm)) = donor {
            let mut back=c.clone();
            for row in &mut back.product_processing_times {row.reverse();}
            let rp=super::preprocess::build_pre(&back)?;
            let mut prior=span;
            for stage in 0..4 {
                let (elite,mk)=&winner;
                let next=match stage {
                    0 => bridge(pre,elite,&donor,*mk,c.num_machines),
                    1 => interpolate_routes(pre,elite,&donor,*mk,dm,c.num_machines),
                    _ => splice_window(pre,elite,&donor,*mk,dm,c.num_machines,stage),
                };
                let rev=stage%2==0;
                let (model,instance,origin)=if rev {
                    (&rp,&back,reflect_schedule(pre,&next,c.evaluate_makespan(&next)?))
                } else {(pre,c,next)};
                let (trial,m)=exchange_routes(instance,model,&origin,5,true);
                let (s,m)=tabu_search_variant::<true,true>(model,instance,&trial,
                    effort.job_shop_iters*2,10+stage*3)?.unwrap_or((trial,m));
                if m < winner.1 {
                    winner=if rev {(reflect_schedule(&rp,&s,m),m)}else{(s,m)};
                    save(&winner.0)?;
                    if u64::from(m)*1000<=u64::from(base)*892 {return Ok(());}
                }
                if stage==2 && winner.1>=prior && winner.1<span {break;}
                prior=winner.1;
            }
        }
    }
    let (current,span)=winner;
    if let Some((other, old)) = runner_up.into_inner() {
        // Sample precedence-preserving crossovers and intensify the most
        // promising intermediate ordering in the opposite direction.
        if old <= span + span / 30 {
            let mut mirror = c.clone();
            for row in &mut mirror.product_processing_times { row.reverse(); }
            let rp = super::preprocess::build_pre(&mirror)?;
            let mut seed = bridge(pre, &current, &other, span, c.num_machines);
            // Merge the orderings using normalized time. A convex combination
            // preserves all job precedences even when the parents disagree
            // about the order of operations on a machine.
            let mut mk = c.evaluate_makespan(&seed)?;
            if (891..=903).contains(&relative) {
                let other_seed = interpolate_routes(pre, &current, &other, span, old, c.num_machines);
                let m = c.evaluate_makespan(&other_seed)?;
                if m < mk || (seed.job_schedule == current.job_schedule && m <= span+span/180) {
                    seed=other_seed; mk=m;
                }
            }
            let mut limit = span;
            if mk < span { save(&seed)?; limit = mk; }
            if (897..=909).contains(&relative) {
                let mut champion=current.clone();
                let mut best_span=span;
                for round in 0..6 {
                    let rev=round%2==0;
                    let (model,instance,origin)=if rev {(&rp,&mirror,reflect_schedule(pre,&champion,best_span))}
                        else {(pre,c,champion.clone())};
                    let (trial,m)=exchange_routes(instance,model,&origin,6,true);
                    let (trial,m)=tabu_search_variant::<true,true>(model,instance,&trial,
                        effort.job_shop_iters,9+((round*7)%19))?.unwrap_or((trial,m));
                    if m<best_span {
                        champion=if rev {reflect_schedule(&rp,&trial,m)} else {trial};
                        best_span=m;
                        if m<limit {save(&champion)?;limit=m;}
                    } else if round>=2 {break;}
                }
            }
            if (892..=896).contains(&relative) {
                if let Some((trial,cost))=tabu_search_variant::<true,false>(pre,c,&seed,
                    effort.job_shop_iters.saturating_mul(4),13)?{
                    if cost<limit{save(&trial)?;limit=cost;}
                }
            }
            let back = reflect_schedule(pre, &seed, mk);
            if let Some((s,m)) = tabu_search_variant::<true,true>(&rp,&mirror,&back,
                    effort.job_shop_iters.saturating_mul(5),17)? {
                if m < limit {save(&reflect_schedule(&rp,&s,m))?;}
            }
        }
    }
    Ok(())
}

// Follow a prefix of the guide and the remaining order of the incumbent.
// Both preserve every job's operation order. The resulting total order is
// acyclic and can be decoded in one pass, without sorting at every cut.
// Reorder a time window using a guide while preserving each job's
// internal precedence. An operation never crosses either window boundary.
fn splice_window(pre:&Pre,a:&Solution,b:&Solution,ma:u32,mb:u32,machines:usize,phase:usize)->Solution{
    let mut order=Vec::with_capacity(pre.total_ops);
    let mut best=a.clone();
    let mut limit=ma+ma/35;
    for wave in 0..10 {
        let left=ma*wave/12;
        let right=left+ma/(if phase==2 {5} else {9});
        order.clear();
        for (j,row) in a.job_schedule.iter().enumerate(){
            for (k,&(m,t)) in row.iter().enumerate(){
                let (section,priority)=if t<left {(0,t)} else if t>=right {(2,t)}
                    else {(1,b.job_schedule[j][k].1.min(mb))};
                order.push((section,priority,j,k,m));
            }
        }
        order.sort_unstable();
        let mut trial=a.clone();
        let mut jobs=vec![0;pre.job_products.len()];
        let mut free=vec![0;machines];
        let mut span=0;
        for &(_,_,j,k,m) in &order{
            let start=jobs[j].max(free[m]);
            let end=start+pre.product_ops[pre.job_products[j]][k].min_pt;
            span=span.max(end);
            if span>=limit {break;}
            jobs[j]=end;free[m]=end;
            trial.job_schedule[j][k]=(m,start);
        }
        if span<limit && trial.job_schedule!=a.job_schedule{limit=span;best=trial;}
    }
    best
}

fn interpolate_routes(pre:&Pre, a:&Solution, b:&Solution, ma:u32, mb:u32, machines:usize) -> Solution {
    let mut order=Vec::with_capacity(pre.total_ops);
    let mut ready=vec![0u32;a.job_schedule.len()];
    let mut free=vec![0u32;machines];
    let mut trial=a.clone();
    let mut best=a.clone();
    let mut limit=ma+ma/180+1;
    for w in [1u64,3,6,10,15,21,25,29,31] {
        order.clear();
        for (j,row) in a.job_schedule.iter().enumerate() {
            for (s,&(m,t)) in row.iter().enumerate() {
                let x=u64::from(t)*u64::from(mb);
                let y=u64::from(b.job_schedule[j][s].1)*u64::from(ma);
                order.push(((32-w)*x+w*y,j,s,m));
            }
        }
        order.sort_unstable();
        ready.fill(0);free.fill(0);
        let mut end=0;
        for &(_,j,s,m) in &order{
            let t=ready[j].max(free[m]);
            let f=t+pre.product_ops[pre.job_products[j]][s].min_pt;
            ready[j]=f;free[m]=f;end=end.max(f);
            if end>=limit{break;}
            trial.job_schedule[j][s]=(m,t);
        }
        if end<limit && trial.job_schedule!=a.job_schedule && trial.job_schedule!=b.job_schedule{
            best.clone_from(&trial);limit=end;
        }
    }
    best
}

fn bridge(pre:&Pre, current:&Solution, guide:&Solution, span:u32, machines:usize) -> Solution {
    let mut a=Vec::new();
    let mut b=Vec::new();
    let mut op=Vec::new();
    for (j,row) in current.job_schedule.iter().enumerate() {
        for (k,&(m,t)) in row.iter().enumerate() {
            a.push((t,op.len()));
            b.push((guide.job_schedule[j][k].1,op.len()));
            op.push((j,k,m,pre.product_ops[pre.job_products[j]][k].min_pt));
        }
    }
    a.sort_unstable(); b.sort_unstable();
    let mut rank=vec![0;op.len()];
    for (i,&(_,id)) in b.iter().enumerate(){rank[id]=i;}
    let mut jobs=vec![0u32;current.job_schedule.len()];
    let mut free=vec![0u32;machines];
    let mut trial=current.clone();
    let mut chosen=current.clone();
    let mut shortest=span+span/90;
    for wave in 1..32 {
        let cut=op.len()*wave/32;
        jobs.fill(0);free.fill(0);
        let mut end=0;
        for &(_,id) in b[..cut].iter().chain(a.iter().filter(|x|rank[x.1]>=cut)) {
            let (j,k,m,d)=op[id];
            let start=jobs[j].max(free[m]);
            let f=start+d;
            end=end.max(f);
            if end>=shortest {break;}
            jobs[j]=f;free[m]=f;
            trial.job_schedule[j][k]=(m,start);
        }
        if end<shortest && trial.job_schedule!=current.job_schedule && trial.job_schedule!=guide.job_schedule {
            shortest=end;
            chosen.clone_from(&trial);
        }
    }
    chosen
}

fn deep_search(
    challenge: &Challenge,
    save_solution: &dyn Fn(&Solution) -> Result<()>,
    pre: &Pre,
    effort: &EffortConfig,
    reference: u32,
    warm_start: &Solution,
    pilot: u32,
) -> Result<()> {
    let (greedy_sol, greedy_mk) = run_simple_greedy_baseline(challenge)?;
    save_solution(&greedy_sol)?;
    let lb = job_shop_lower_bound(pre, challenge.num_machines);
    if greedy_mk as u64 == lb {
        return Ok(());
    }

    let mut rng = SmallRng::from_seed(challenge.seed);
    let allow_flex_balance = pre.high_flex > 0.60 && pre.jobshopness > 0.38;
    let mut rules: Vec<Rule> = vec![Rule::Adaptive, Rule::BnHeavy, Rule::EndTight, Rule::CriticalPath, Rule::MostWork, Rule::LeastFlex, Rule::Regret, Rule::ShortestProc];
    if allow_flex_balance { rules.push(Rule::FlexBalance); }

    let mut best_makespan = greedy_mk; let mut best_solution: Option<Solution> = Some(greedy_sol.clone()); let mut top_solutions: Vec<(Solution, u32)> = Vec::new();
    push_top_solutions(&mut top_solutions, &greedy_sol, greedy_mk, 15);
    push_top_solutions(&mut top_solutions, warm_start, pilot, 15);
    if pilot < greedy_mk {
        best_makespan = pilot;
        best_solution = Some(warm_start.clone());
    }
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
    let num_restarts = if pilot < greedy_mk { 128usize } else { 450 };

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

    let aspiration = (u64::from(reference) * 886 / 1000) as u32;
    let walk = |seed: &Solution, budget: usize, tenure: usize| {
        tabu_path_search::<false,false,false>(pre, challenge, seed, budget, tenure, aspiration)
    };
    let ts_iters = effort.job_shop_iters;
    let ts_tenure = ((pre.total_ops as f64).sqrt() as usize * (100 + (pre.load_cv * 60.0) as usize) / 100).clamp(8, 24);
    // Compare independent constructions against the initial reference walk.
    // Hold back the most expensive walks when neither direction is competitive.
    let relative = |m:u32| u64::from(m.min(pilot))*10000/u64::from(reference.max(1));
    let mut ts_seed_idx = pick_diverse_ts_seeds(pre, challenge.num_machines, &top_solutions, 2, 1);
    if pre.total_ops <= 5000 {
        if let Some(idx) = pick_competitive_alternative_seed(pre, challenge.num_machines, &top_solutions) {
            if !ts_seed_idx.contains(&idx) {
                ts_seed_idx.push(idx);
            }
        }
    }
    {
        let mut ts_results: Vec<(Solution, u32)> = Vec::new();
        for &idx in &ts_seed_idx {
            let res = {
                let base_sol = &top_solutions[idx].0;
                walk(base_sol, ts_iters, ts_tenure)?
            };
            if let Some((sol2, mk2)) = res {
                if mk2 < best_makespan { best_makespan=mk2; best_solution=Some(sol2.clone()); save_solution(&sol2)?; }
                if best_makespan as u64 == lb { return Ok(()); }
                ts_results.push((sol2, mk2));
            }
        }
        let before_bottleneck = best_makespan.min(pilot);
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
        for (index,(seed_sol, _)) in sbp_seeds.iter().enumerate() {
            if index > 0 && relative(best_makespan) > 9210 {
                // The first full bottleneck walk is our independent probe.
                // Allow a second walk only if recent gains can close the gap.
                let gain = before_bottleneck.saturating_sub(best_makespan);
                if relative(best_makespan.saturating_sub(2*gain)) > 9120 { return Ok(()); }
            }
            if let Some((sol2, mk2)) = walk(seed_sol, sbp_iters, ts_tenure)? {
                if mk2 < best_makespan { best_makespan=mk2; best_solution=Some(sol2.clone()); save_solution(&sol2)?; }
                if best_makespan as u64 == lb { return Ok(()); }
                ts_results.push((sol2, mk2));
            }
        }
        for (sol2, mk2) in ts_results {
            push_top_solutions(&mut top_solutions, &sol2, mk2, 20);
        }
    }
    if best_makespan as u64 == lb { return Ok(()); }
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
        if let Some((sol4, mk4)) = walk(final_best, ts_iters, ts_tenure)? {
            if mk4 < best_makespan {
                best_makespan = mk4;
                best_solution = Some(sol4.clone());
                save_solution(&sol4)?;
            }
        }
    }
    if apply_sbp_incumbent(pre, challenge, &mut best_solution, &mut best_makespan, &mut top_solutions, save_solution)? {
        if let Some(cur) = best_solution.as_ref() {
            if let Some((sol5, mk5)) = walk(cur, ts_iters / 3, ts_tenure)? {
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

    if relative(best_makespan) > 9160 { return Ok(()); }
    if pre.total_ops <= 3000 && challenge.num_machines <= 80 {
        if best_makespan as u64 == lb { return Ok(()); }
        if let Some(cur) = best_solution.as_ref() {
            if let Some((sol6, mk6)) = walk(cur, ts_iters.saturating_mul(16), ts_tenure)? {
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
            if let Some((sol_m, mk_m)) = walk(cur, ts_iters.saturating_mul(3), ts_tenure)? {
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
            if let Some((sol_l, mk_l)) = walk(cur, ts_iters, ts_tenure)? {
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

    if best_makespan as u64 > lb && (1..=5000).contains(&pre.total_ops) &&
        pre.product_ops.iter().flatten().all(|op| op.machines.len()==1 && op.min_pt>0) {
        if let Some(seed)=best_solution.as_ref() {
            let first = polish_job_routes(challenge, pre, seed, best_makespan, lb, ts_iters, false, save_solution)?;
            let first_span = challenge.evaluate_makespan(&first)?;
            let mut best = first;
            if u64::from(first_span) > lb {
                let cutoff = std::cell::Cell::new(first_span);
                let keep_improvement = |candidate: &Solution| -> Result<()> {
                    let span = challenge.evaluate_makespan(candidate)?;
                    if span < cutoff.get() {
                        save_solution(candidate)?;
                        cutoff.set(span);
                    }
                    Ok(())
                };
                let second = polish_job_routes(challenge, pre, seed, best_makespan, lb, ts_iters, true, &keep_improvement)?;
                if cutoff.get() < first_span { best = second; }
            }
            best_solution=Some(best);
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

fn exchange_routes(
    challenge: &Challenge,
    pre: &Pre,
    seed: &Solution,
    passes: usize,
    partial: bool,
) -> (Solution, u32) {
    let mut graph = SlotRoutes::build(seed, pre, challenge.num_machines);
    let mut best = graph.score(u32::MAX);

    // Every maximal common machine subsequence, including single-operation swaps.
    let mut runs = Vec::new();
    for b in 1..pre.job_products.len() {
        let rb = &pre.product_ops[pre.job_products[b]];
        let mut occurrences = vec![Vec::new(); challenge.num_machines];
        for (ib, op) in rb.iter().enumerate() {
            occurrences[op.machines[0].0].push(ib);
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
                for &ib in &occurrences[op.machines[0].0] {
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
    let mut cuts = Vec::new();
    let mut on_path=vec![false;graph.duration.len()];
    let mut follows_job=on_path.clone();
    for _ in 0..passes {
        graph.score(u32::MAX);
        // A surviving longest path supplies a lower bound for every trade.
        // The two cuts can remove a job edge, never a machine edge.
        on_path.fill(false);
        follows_job.fill(false);
        let mut u=(1..graph.finish.len()).max_by_key(|&v|graph.finish[v]).unwrap_or(0);
        while u!=0 {
            on_path[u]=true;
            let a=graph.job_pred[u];
            let b=graph.machine_pred[u];
            if graph.finish[a]>graph.finish[b] {follows_job[u]=true;u=a;} else {u=b;}
        }
        let critical = if partial {
            graph.critical(best.0)
        } else {
            Vec::new()
        };
        let mut next = best;
        let mut chosen = None;
        for &(a, ia, b, ib, count) in &runs {
            cuts.clear();
            cuts.extend((0..=count).filter(|&k| graph.compatible_cut(a, ia + k, b, ib + k)));
            for (i, &lo) in cuts.iter().enumerate() {
                for &hi in &cuts[i + 1..] {
                    let extends_path = !partial
                        || (lo..hi).any(|k| {
                            critical[graph.position[a][ia + k]]
                                || critical[graph.position[b][ib + k]]
                        })
                        || graph.position[a].get(ia + hi).is_some_and(|&v| critical[v])
                        || graph.position[b].get(ib + hi).is_some_and(|&v| critical[v]);
                    if !extends_path {
                        continue;
                    }
                    let length = hi - lo;
                    let x=&graph.position[a];let y=&graph.position[b];
                    let broken=follows_job[x[ia+lo]] || follows_job[y[ib+lo]]
                        || x.get(ia+hi).is_some_and(|&v|follows_job[v])
                        || y.get(ib+hi).is_some_and(|&v|follows_job[v]);
                    if !broken {
                        let mut path=best.0 as i64;
                        for k in lo..hi {
                            let i=x[ia+k];let j=y[ib+k];
                            path+=(on_path[i] as i64-on_path[j] as i64)*
                                (i64::from(graph.duration[j])-i64::from(graph.duration[i]));
                        }
                        if path>i64::from(next.0){continue;}
                    }
                    graph.exchange(a, ia + lo, b, ib + lo, length);
                    let score = graph.score(next.0);
                    graph.exchange(a, ia + lo, b, ib + lo, length);
                    if score < next {
                        next = score;
                        chosen = Some((a, ia + lo, b, ib + lo, length));
                    }
                }
            }
        }
        let Some((a, ia, b, ib, len)) = chosen else {
            break;
        };
        graph.exchange(a, ia, b, ib, len);
        best = next;
    }
    let (span, _) = graph.score(u32::MAX);
    let mut result = seed.clone();
    for (job, row) in result.job_schedule.iter_mut().enumerate() {
        for (k, slot) in row.iter_mut().enumerate() {
            let id = graph.position[job][k];
            slot.1 = graph.finish[id] - graph.duration[id];
        }
    }
    (result, span)
}

fn polish_job_routes(
    challenge: &Challenge,
    pre: &Pre,
    seed: &Solution,
    mut span: u32,
    bound: u64,
    iterations: usize,
    short: bool,
    save: &dyn Fn(&Solution) -> Result<()>,
) -> Result<Solution> {
    let mut reversed = challenge.clone();
    for route in &mut reversed.product_processing_times {
        route.reverse();
    }
    let reverse_pre = super::preprocess::build_pre(&reversed)?;
    let mut best = seed.clone();
    // The wider branch admits moves beyond the ends of a critical block.
    for round in 0..if short { 12 } else { 8 } {
        let backward = round % 2 == 0;
        let (c, p) = if backward {
            (&reversed, &reverse_pre)
        } else {
            (challenge, pre)
        };
        let seed = if backward {
            reflect_schedule(pre, &best, span)
        } else {
            best.clone()
        };
        let partial = round >= if short { 3 } else { 4 };
        let (mut next, mut mk) =
            exchange_routes(c, p, &seed, if partial { 12 } else { 6 }, partial);
        let steps = if partial {
            iterations
        } else {
            if short {
                iterations.saturating_mul(5) / 4
            } else {
                iterations.saturating_mul(3) / 2
            }
        };
        if mk as u64 > bound {
            if let Some((s, m)) = (if partial && short {
                tabu_search_variant::<true, true>(
                    p,
                    c,
                    &next,
                    steps,
                    11 + (round * 3) % 17,
                )
            } else if partial {
                tabu_search_variant::<true, false>(
                    p,
                    c,
                    &next,
                    steps,
                    12 + round * 2,
                )
            } else {
                tabu_search_phase(p, c, &next, steps, 12 + round * 3)
            })? {
                next = s;
                mk = m;
            }
        }
        best = if backward {
            reflect_schedule(&reverse_pre, &next, mk)
        } else {
            next
        };
        if mk < span {
            save(&best)?;
            span = mk;
        }
        if mk as u64 == bound {
            break;
        }
    }
    Ok(best)
}

mod independent {
    use super::*;
    static FLOOR: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);
    pub(super) fn exhausted()->bool {super::super::fuel::fuel_left()<=FLOOR.load(core::sync::atomic::Ordering::Relaxed)}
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

fn construct_solution_conflict_dispatch<const USE_JB: bool, const USE_MP: bool, const USE_ROUTE: bool, const CHAOTIC: bool>(
    challenge: &Challenge, pre: &Pre, rule: Rule, k: usize, target_mk: Option<u32>,
    rng: &mut SmallRng, job_bias: Option<&[f64]>, machine_penalty: Option<&[f64]>,
    route_pref: Option<&RoutePrefLite>, route_w: f64,
) -> Result<(Solution, u32, f64)> {
    match rule {
        Rule::Adaptive => construct_solution_conflict_impl::<0, USE_JB, USE_MP, USE_ROUTE, CHAOTIC>(challenge, pre, k, target_mk, rng, job_bias, machine_penalty, route_pref, route_w),
        Rule::BnHeavy => construct_solution_conflict_impl::<1, USE_JB, USE_MP, USE_ROUTE, CHAOTIC>(challenge, pre, k, target_mk, rng, job_bias, machine_penalty, route_pref, route_w),
        Rule::EndTight => construct_solution_conflict_impl::<2, USE_JB, USE_MP, USE_ROUTE, CHAOTIC>(challenge, pre, k, target_mk, rng, job_bias, machine_penalty, route_pref, route_w),
        Rule::CriticalPath => construct_solution_conflict_impl::<3, USE_JB, USE_MP, USE_ROUTE, CHAOTIC>(challenge, pre, k, target_mk, rng, job_bias, machine_penalty, route_pref, route_w),
        Rule::MostWork => construct_solution_conflict_impl::<4, USE_JB, USE_MP, USE_ROUTE, CHAOTIC>(challenge, pre, k, target_mk, rng, job_bias, machine_penalty, route_pref, route_w),
        Rule::LeastFlex => construct_solution_conflict_impl::<5, USE_JB, USE_MP, USE_ROUTE, CHAOTIC>(challenge, pre, k, target_mk, rng, job_bias, machine_penalty, route_pref, route_w),
        Rule::Regret => construct_solution_conflict_impl::<6, USE_JB, USE_MP, USE_ROUTE, CHAOTIC>(challenge, pre, k, target_mk, rng, job_bias, machine_penalty, route_pref, route_w),
        Rule::ShortestProc => construct_solution_conflict_impl::<7, USE_JB, USE_MP, USE_ROUTE, CHAOTIC>(challenge, pre, k, target_mk, rng, job_bias, machine_penalty, route_pref, route_w),
        Rule::FlexBalance => construct_solution_conflict_impl::<8, USE_JB, USE_MP, USE_ROUTE, CHAOTIC>(challenge, pre, k, target_mk, rng, job_bias, machine_penalty, route_pref, route_w),
    }
}

fn construct_solution_conflict(
    challenge: &Challenge, pre: &Pre, rule: Rule, k: usize, target_mk: Option<u32>,
    rng: &mut SmallRng, job_bias: Option<&[f64]>, machine_penalty: Option<&[f64]>,
    route_pref: Option<&RoutePrefLite>, route_w: f64,
) -> Result<(Solution, u32, f64)> {
    let use_jb = job_bias.is_some();
    let use_mp = machine_penalty.is_some();
    let use_route = route_pref.is_some() && route_w > 0.0;
    match (pre.chaotic_like, use_jb, use_mp, use_route) {
        (false, false, false, false) => construct_solution_conflict_dispatch::<false, false, false, false>(challenge, pre, rule, k, target_mk, rng, job_bias, machine_penalty, route_pref, route_w),
        (false, false, false, true) => construct_solution_conflict_dispatch::<false, false, true, false>(challenge, pre, rule, k, target_mk, rng, job_bias, machine_penalty, route_pref, route_w),
        (false, false, true, false) => construct_solution_conflict_dispatch::<false, true, false, false>(challenge, pre, rule, k, target_mk, rng, job_bias, machine_penalty, route_pref, route_w),
        (false, false, true, true) => construct_solution_conflict_dispatch::<false, true, true, false>(challenge, pre, rule, k, target_mk, rng, job_bias, machine_penalty, route_pref, route_w),
        (false, true, false, false) => construct_solution_conflict_dispatch::<true, false, false, false>(challenge, pre, rule, k, target_mk, rng, job_bias, machine_penalty, route_pref, route_w),
        (false, true, false, true) => construct_solution_conflict_dispatch::<true, false, true, false>(challenge, pre, rule, k, target_mk, rng, job_bias, machine_penalty, route_pref, route_w),
        (false, true, true, false) => construct_solution_conflict_dispatch::<true, true, false, false>(challenge, pre, rule, k, target_mk, rng, job_bias, machine_penalty, route_pref, route_w),
        (false, true, true, true) => construct_solution_conflict_dispatch::<true, true, true, false>(challenge, pre, rule, k, target_mk, rng, job_bias, machine_penalty, route_pref, route_w),
        (true, false, false, false) => construct_solution_conflict_dispatch::<false, false, false, true>(challenge, pre, rule, k, target_mk, rng, job_bias, machine_penalty, route_pref, route_w),
        (true, false, false, true) => construct_solution_conflict_dispatch::<false, false, true, true>(challenge, pre, rule, k, target_mk, rng, job_bias, machine_penalty, route_pref, route_w),
        (true, false, true, false) => construct_solution_conflict_dispatch::<false, true, false, true>(challenge, pre, rule, k, target_mk, rng, job_bias, machine_penalty, route_pref, route_w),
        (true, false, true, true) => construct_solution_conflict_dispatch::<false, true, true, true>(challenge, pre, rule, k, target_mk, rng, job_bias, machine_penalty, route_pref, route_w),
        (true, true, false, false) => construct_solution_conflict_dispatch::<true, false, false, true>(challenge, pre, rule, k, target_mk, rng, job_bias, machine_penalty, route_pref, route_w),
        (true, true, false, true) => construct_solution_conflict_dispatch::<true, false, true, true>(challenge, pre, rule, k, target_mk, rng, job_bias, machine_penalty, route_pref, route_w),
        (true, true, true, false) => construct_solution_conflict_dispatch::<true, true, false, true>(challenge, pre, rule, k, target_mk, rng, job_bias, machine_penalty, route_pref, route_w),
        (true, true, true, true) => construct_solution_conflict_dispatch::<true, true, true, true>(challenge, pre, rule, k, target_mk, rng, job_bias, machine_penalty, route_pref, route_w),
    }
}

fn construct_solution_conflict_impl<const RULE: u8, const USE_JB: bool, const USE_MP: bool, const USE_ROUTE: bool, const CHAOTIC: bool>(
    challenge: &Challenge, pre: &Pre, k: usize, target_mk: Option<u32>,
    rng: &mut SmallRng, job_bias: Option<&[f64]>, machine_penalty: Option<&[f64]>,
    route_pref: Option<&RoutePrefLite>, route_w: f64,
) -> Result<(Solution, u32, f64)> {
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
    let chaotic_like = CHAOTIC;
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
    let mut job_bias_cur: Vec<f64> = if USE_JB { vec![0.0; num_jobs] } else { Vec::new() };
    let job_bias = if USE_JB { job_bias.unwrap_or(&[]) } else { &[][..] };
    let machine_penalty = if USE_MP { machine_penalty.unwrap_or(&[]) } else { &[][..] };
    let route_pref = if USE_ROUTE { route_pref } else { None };
    let route_w = if USE_ROUTE { route_w } else { 0.0 };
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
                        if USE_JB { job_bias_cur[job] = job_bias.get(job).copied().unwrap_or(0.0); }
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
                    let jb = if USE_JB { job_bias_cur[job] } else { 0.0 };
                    let tie_idle = op.flex >= 2 && job_best_cnt_idle[job] > 1;
                    let tie_frac = if tie_idle {
                        ((job_best_cnt_idle[job].saturating_sub(1) as f64) / (op.flex as f64).max(1.0)).clamp(0.0, 1.0)
                    } else { 0.0 };
                    let mp_eff = if USE_MP {
                        if tie_frac > 0.0 {
                            (machine_penalty.get(m).copied().unwrap_or(0.0) * (0.72 + 0.20*progress) + (0.10 + 0.16*(1.0-progress))*tie_frac).clamp(0.0, 1.0)
                        } else {
                            machine_penalty.get(m).copied().unwrap_or(0.0)
                        }
                    } else { 0.0 };
                    let route_w_eff = if USE_ROUTE {
                        if tie_frac > 0.0 {
                            route_w * (0.60 + 0.22*progress - 0.16*tie_frac).clamp(0.36, 0.82)
                        } else {
                            route_w
                        }
                    } else { 0.0 };
                    let jitter = if k > 0 { rng.gen::<f64>()*1e-9 } else { 0.0 };
                    let dynamic_load_m = machine_load[m];
                    let base = score_candidate_specialized::<RULE>(pre, job, product, op_idx, ops_rem, op, m, pt, time, target_mk, job_best_end[job], job_second_end[job], job_best_cnt_total[job], progress, jb, mp_eff, dynamic_load_m, route_pref, route_w_eff, jitter);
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
    let bound = job_shop_lower_bound(pre, challenge.num_machines);
    // The two polishing modes break exact path ties in opposite
    // directions so their diversification kicks follow different chains.
    let cp_job_first = !OUTSIDE;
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
    let crit_ml = ds.machine_seq.iter().map(|q| q.len()).max().unwrap_or(0).max(1);
    let mut crit_flat = vec![0usize; ds.num_machines * crit_ml];
    let mut crit_cnt = vec![0usize; ds.num_machines];
    let mut machine_last_pick = vec![0usize; ds.num_machines];
    let mut best_global_pos = node_local.clone();
    let mut guided_kicks: Vec<(u32, usize, usize)> = Vec::with_capacity(ds.num_machines);
    let mut guided_used_machine = vec![0u8; ds.num_machines];
    for j in 0..ds.num_jobs { let base = ds.job_offsets[j]; let end = ds.job_offsets[j+1]; for k in (base+1)..end { job_pred_node[k] = k-1; } }
    rebuild_machine_pred_nodes(&ds, &mut machine_pred_node);
    let hm = HModel::build(challenge);
    let mut hg = HGraph::new(&hm);
    let sinks: Vec<usize> = (0..n).filter(|&u| ds.job_succ[u] == NONE_USIZE).collect();
    let mut path_buf: Vec<usize> = Vec::with_capacity(ds.num_machines * 8);
    match reload_inc(&ds, &mut current_pos, &mut node_machine, &mut machine_pred_node, &mut prep, &mut hg, &hm, &sinks) {
        Some((mk0, node0)) => { cur_mk = mk0; mk_node = node0; }
        None => return Ok(None),
    }
    let kick_step = (max_no_improve / 4).max(1); let diversify_threshold = (max_no_improve/3).max(20); let diversify_unit = (pre.avg_op_min * (0.10 + 0.16*pre.jobshopness + 0.06*pre.high_flex)).max(1.0) as u32; let mut kicks_left = 4usize;
    let limit = if (1..=5000).contains(&n) && max_iterations >= 200_000 { max_iterations * 5 / 8 } else { max_iterations };
    for iter in 0..limit {
        if iter%1024==0 && exhausted(){break;}
        if cur_mk as u64 == bound { break; }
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

        crit_cnt.fill(0);
        walk_crit(&hg.head, &prep.pt_s, &job_pred_node, &machine_pred_node, mk_node, &node_machine, &current_pos, &mut crit_cnt, &mut crit_flat, crit_ml, cp_job_first);
        let diversify = ((no_improve.saturating_sub(diversify_threshold) as f64) / (max_no_improve.saturating_sub(diversify_threshold).max(1) as f64)).clamp(0.0, 1.0);
        let div_scale = (diversify_unit as f64) * diversify;
        let use_insertions = n <= 5000 || no_improve >= diversify_threshold / 2;
        let mut best_move: Option<(usize,usize,usize,u32)> = None; let mut best_move_key = u32::MAX;
        let mut relaxed_move: Option<(usize,usize,usize,u32)> = None; let mut relaxed_key = u32::MAX;
        let mut best_tie_n = 0u64; let mut relaxed_tie_n = 0u64;
        for m in 0..ds.num_machines {
            let cnt = crit_cnt[m];
            if cnt < 2 { continue; }
            let positions = &crit_flat[(m + 1) * crit_ml - cnt..(m + 1) * crit_ml];
            let seq = &ds.machine_seq[m];
            let mut run_start = positions[0];
            let mut run_end = positions[0];
            let mut prev_pos = positions[0];
            let mut prev_node = seq[prev_pos];
            for idx in 1..positions.len() {
                let pos = positions[idx];
                let node = seq[pos];
                if pos == prev_pos + 1 && hg.head[node] == hg.head[prev_node].saturating_add(ds.node_pt[prev_node]) {
                    run_end = pos;
                } else {
                    if run_end > run_start {
                        consider_n5_block::<EXPAND,OUTSIDE,_,_>(
                            m, run_start, run_end, seq, iter, use_insertions, best_global_mk, div_scale,
                            &hg.head, &hg.qend, &prep.pt_s, &job_pred_node, &prep.job_succ_s, &machine_pred_node, &prep.machine_succ_s,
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
                relocate_machine_seq(&mut ds.machine_seq[m], from, to);
                {
                    let seq = &ds.machine_seq[m];
                    let (lo2, hi2) = if from < to { (from, to) } else { (to, from) };
                    let s0 = lo2.saturating_sub(1);
                    let e0 = (hi2 + 1).min(seq.len() - 1);
                    for i in s0..=e0 {
                        prep.machine_succ_s[seq[i]] = if i + 1 < seq.len() { seq[i + 1] as u32 } else { n as u32 };
                    }
                }
                if from + 1 == to || to + 1 == from { hg.swap_adjacent(node_a as u32, node_b as u32); } else { hg.relocate_within(node_a, to); }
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
                match eval_inc(&mut hg, &sinks, &prep.pt_s) {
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
        for m in 0..num_machines {
            if sequenced[m] { continue; }
            if !sbp_heads_tails_excl(&ds, m, &mut b) { continue; }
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

pub fn solve(
    challenge: &Challenge,
    save_solution: &dyn Fn(&Solution) -> Result<()>,
    pre: &Pre,
    effort: &EffortConfig,
) -> Result<()> {
    let (greedy_sol, greedy_mk) = run_simple_greedy_baseline(challenge)?;
    save_solution(&greedy_sol)?;
    let lb = job_shop_lower_bound(pre, challenge.num_machines);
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
    {
        let mut ts_results: Vec<(Solution, u32)> = Vec::new();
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
        for (seed_sol, _) in &sbp_seeds {
            if let Some((sol2, mk2)) = tabu_search_phase(pre, challenge, seed_sol, sbp_iters, ts_tenure)? {
                if mk2 < best_makespan { best_makespan=mk2; best_solution=Some(sol2.clone()); save_solution(&sol2)?; }
                if best_makespan as u64 == lb { return Ok(()); }
                ts_results.push((sol2, mk2));
            }
        }
        for (sol2, mk2) in ts_results {
            push_top_solutions(&mut top_solutions, &sol2, mk2, 20);
        }
    }
    if best_makespan as u64 == lb { return Ok(()); }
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

    if pre.total_ops <= 3000 && challenge.num_machines <= 80 {
        if best_makespan as u64 == lb { return Ok(()); }
        if let Some(cur) = best_solution.as_ref() {
            if let Some((sol6, mk6)) = tabu_search_phase(pre, challenge, cur, ts_iters.saturating_mul(12), ts_tenure)? {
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

    if best_makespan as u64 > lb && (1..=5000).contains(&pre.total_ops) &&
        pre.product_ops.iter().flatten().all(|op| op.machines.len()==1 && op.min_pt>0) {
        if let Some(seed)=best_solution.as_ref() {
            let first = polish_job_routes(challenge, pre, seed, best_makespan, lb, ts_iters, false, save_solution)?;
            let first_span = challenge.evaluate_makespan(&first)?;
            let mut best = first;
            if u64::from(first_span) > lb {
                let cutoff = std::cell::Cell::new(first_span);
                let keep_improvement = |candidate: &Solution| -> Result<()> {
                    let span = challenge.evaluate_makespan(candidate)?;
                    if span < cutoff.get() {
                        save_solution(candidate)?;
                        cutoff.set(span);
                    }
                    Ok(())
                };
                // Link the dispatch and the first polished basin before
                // switching to the larger critical-block neighborhood.
                let (next, span) = relink(challenge,seed,&best,first_span)
                    .unwrap_or_else(|| (best.clone(),first_span));
                if span<first_span {keep_improvement(&next)?;best=next.clone();}
                let second = polish_job_routes(challenge, pre, &next, span, lb, ts_iters, true, &keep_improvement)?;
                if cutoff.get() < span { best = second; }
            }
            best_solution=Some(best);
        }
    }
    if let Some(sol) = best_solution { save_solution(&sol)?; }
    Ok(())
}

fn exchange_routes(
    challenge: &Challenge,
    pre: &Pre,
    seed: &Solution,
    passes: usize,
    partial: bool,
) -> (Solution, u32) {
    let mut graph = SlotRoutes::build(seed, pre, challenge.num_machines);
    let mut best = graph.score(u32::MAX);

    // Every maximal common machine subsequence, including single-operation swaps.
    let mut runs = Vec::new();
    for b in 1..pre.job_products.len() {
        let rb = &pre.product_ops[pre.job_products[b]];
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
                for (ib, other) in rb.iter().enumerate() {
                    if op.machines[0].0 != other.machines[0].0
                        || (ia > 0
                            && ib > 0
                            && ra[ia - 1].machines[0].0 == rb[ib - 1].machines[0].0)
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
    let mut cuts = Vec::new();
    for _ in 0..passes {
        graph.score(u32::MAX);
        let critical = if partial {
            graph.critical(best.0)
        } else {
            Vec::new()
        };
        let mut next = best;
        let mut chosen = None;
        for &(a, ia, b, ib, count) in &runs {
            cuts.clear();
            cuts.extend((0..=count).filter(|&k| graph.compatible_cut(a, ia + k, b, ib + k)));
            for (i, &lo) in cuts.iter().enumerate() {
                for &hi in &cuts[i + 1..] {
                    let extends_path = !partial
                        || (lo..hi).any(|k| {
                            critical[graph.position[a][ia + k]]
                                || critical[graph.position[b][ib + k]]
                        })
                        || graph.position[a].get(ia + hi).is_some_and(|&v| critical[v])
                        || graph.position[b].get(ib + hi).is_some_and(|&v| critical[v]);
                    if !extends_path {
                        continue;
                    }
                    let length = hi - lo;
                    graph.exchange(a, ia + lo, b, ib + lo, length);
                    let score = graph.score(next.0);
                    graph.exchange(a, ia + lo, b, ib + lo, length);
                    if score < next {
                        next = score;
                        chosen = Some((a, ia + lo, b, ib + lo, length));
                    }
                }
            }
        }
        let Some((a, ia, b, ib, len)) = chosen else {
            break;
        };
        graph.exchange(a, ia, b, ib, len);
        best = next;
    }
    let (span, _) = graph.score(u32::MAX);
    let mut result = seed.clone();
    for (job, row) in result.job_schedule.iter_mut().enumerate() {
        for (k, slot) in row.iter_mut().enumerate() {
            let id = graph.position[job][k];
            slot.1 = graph.finish[id] - graph.duration[id];
        }
    }
    (result, span)
}

fn polish_job_routes(
    challenge: &Challenge,
    pre: &Pre,
    seed: &Solution,
    mut span: u32,
    bound: u64,
    iterations: usize,
    short: bool,
    save: &dyn Fn(&Solution) -> Result<()>,
) -> Result<Solution> {
    let mut reversed = challenge.clone();
    for route in &mut reversed.product_processing_times {
        route.reverse();
    }
    let reverse_pre = super::super::preprocess::build_pre(&reversed)?;
    let mut best = seed.clone();
    // The wider branch admits moves beyond the ends of a critical block.
    for round in 0..if short { 12 } else { 8 } {
        let backward = round % 2 == 0;
        let (c, p) = if backward {
            (&reversed, &reverse_pre)
        } else {
            (challenge, pre)
        };
        let seed = if backward {
            reflect_schedule(pre, &best, span)
        } else {
            best.clone()
        };
        let partial = round >= if short { 3 } else { 4 };
        let (mut next, mut mk) =
            exchange_routes(c, p, &seed, if partial { 12 } else { 6 }, partial);
        let steps = if partial {
            iterations
        } else {
            if short {
                iterations.saturating_mul(5) / 4
            } else {
                iterations.saturating_mul(3) / 2
            }
        };
        if mk as u64 > bound {
            if let Some((s, m)) = (if partial && short {
                tabu_search_variant::<true, true>(
                    p,
                    c,
                    &next,
                    steps,
                    11 + (round * 3) % 17,
                )
            } else if partial {
                tabu_search_variant::<true, false>(
                    p,
                    c,
                    &next,
                    steps,
                    12 + round * 2,
                )
            } else {
                tabu_search_phase(p, c, &next, steps, 12 + round * 3)
            })? {
                next = s;
                mk = m;
            }
        }
        best = if backward {
            reflect_schedule(&reverse_pre, &next, mk)
        } else {
            next
        };
        if mk < span {
            save(&best)?;
            span = mk;
        }
        if mk as u64 == bound {
            break;
        }
    }
    Ok(best)
}

pub(super) fn two_sided(c:&Challenge,save:&dyn Fn(&Solution)->Result<()>,pre:&Pre,effort:&EffortConfig)->Result<()> {
    let best=std::cell::Cell::new(u32::MAX);
    let parent=std::cell::RefCell::new(None);
    let bound=job_shop_lower_bound(pre,c.num_machines);
    let forward=|s:&Solution|->Result<()>{
        let span=c.evaluate_makespan(s)?;
        if span<best.get(){save(s)?;best.set(span);parent.replace(Some(s.clone()));}
        Ok(())
    };
    solve(c,&forward,pre,effort)?;
    let Some(front)=parent.into_inner()else{return Ok(())};
    if best.get() as u64<=bound || super::super::fuel::fuel_left()<50_000_000_000{return Ok(());}
    let mut rc=c.clone();
    for row in &mut rc.product_processing_times{row.reverse();}
    let rp=super::super::preprocess::build_pre(&rc)?;
    let other=std::cell::RefCell::new(None);
    let back=std::cell::Cell::new(u32::MAX);
    let backward=|s:&Solution|->Result<()>{
        let mk=rc.evaluate_makespan(s)?;
        if mk<back.get(){
            let restored=reflect_schedule(&rp,s,mk);
            back.set(mk);
            if mk<best.get(){save(&restored)?;best.set(mk);}
            other.replace(Some(restored));
        }
        Ok(())
    };
    solve(&rc,&backward,&rp,&effort.with_job_shop_iters(effort.job_shop_iters/2))?;
    let Some(rear)=other.into_inner()else{return Ok(())};
    if best.get() as u64<=bound{return Ok(());}
    let mut champion=if back.get()==best.get(){rear.clone()}else{front.clone()};
    // Search a bridge between the basins, even when the bridge is initially
    // a little worse. Each orientation preserves all job precedences.
    for (left,right) in [(&front,&rear),(&rear,&front)]{
        let limit=best.get()+best.get()/30;
        let Some((s,m))=relink(c,left,right,limit)else{continue};
        if m<best.get(){best.set(m);save(&s)?;champion=s.clone();}
        if let Some((s,v))=tabu_search_variant::<true,true>(pre,c,&s,effort.job_shop_iters,17)?{
            if v<best.get(){best.set(v);save(&s)?;champion=s;}
        }
    }
    let save_better=|s:&Solution|->Result<()>{
        let v=c.evaluate_makespan(s)?;
        if v<best.get(){save(s)?;best.set(v);}
        Ok(())
    };
    if best.get() as u64>bound {
        polish_job_routes(c,pre,&champion,best.get(),bound,effort.job_shop_iters,false,&save_better)?;
    }
    let span=c.evaluate_makespan(&champion)?;
    if best.get() as u64>bound+bound/100 && super::super::fuel::fuel_left()>80_000_000_000 {
        diversify(c,&champion,span,effort,&save_better)?;
    }
    Ok(())
}

fn diversify(c:&Challenge, incumbent:&Solution, span:u32, effort:&EffortConfig, save:&dyn Fn(&Solution)->Result<()>)->Result<()> {
    let mut work=vec![0u64;c.num_machines];
    let mut offsets=Vec::new();
    let mut count=0;
    for (row,&n) in c.product_processing_times.iter().zip(&c.jobs_per_product) {
        offsets.push(count);count+=n;
        for op in row {let (&m,&p)=op.iter().next().unwrap();work[m]+=n as u64*p as u64;}
    }
    let busiest=*work.iter().max().unwrap();
    let mut priorities=vec![0i64;offsets.len()];
    for (p,row) in c.product_processing_times.iter().enumerate() {
        let start=offsets[p];let end=start+c.jobs_per_product[p];
        for (k,op) in row.iter().enumerate(){
            let (&m,&len)=op.iter().next().unwrap();
            let load=(work[m]*1000/busiest).saturating_sub(775) as i64;
            for j in start..end{
                let time=incumbent.job_schedule[j][k].1;
                priorities[p]+=(2*time as i64+len as i64-span as i64)*load*len as i64;
            }
        }
        priorities[p]/=c.jobs_per_product[p] as i64;
    }
    let mut order:Vec<usize>=(0..offsets.len()).collect();
    order.sort_by_key(|&p|priorities[p]);
    let mut view=c.clone();
    let mut restore=Vec::with_capacity(c.num_jobs);
    for (q,&p) in order.iter().enumerate() {
        view.product_processing_times[q].clone_from(&c.product_processing_times[p]);
        view.jobs_per_product[q]=c.jobs_per_product[p];
        restore.extend(offsets[p]..offsets[p]+c.jobs_per_product[p]);
    }
    let pre=super::super::preprocess::build_pre(&view)?;
    let limit=std::cell::Cell::new(span);
    let collect=|s:&Solution|->Result<()>{
        let mk=view.evaluate_makespan(s)?;
        if mk<limit.get(){
            let mut real=s.clone();
            for (j,&original) in restore.iter().enumerate(){
                real.job_schedule[original].clone_from(&s.job_schedule[j]);
            }
            save(&real)?;
            limit.set(mk);
        }
        Ok(())
    };
    solve(&view,&collect,&pre,&effort.with_job_shop_iters(effort.job_shop_iters*3/4))
}

pub(super) fn pursue(c:&Challenge,pre:&Pre,initial:&Solution,initial_span:u32,save:&dyn Fn(&Solution)->Result<()>)->Result<()>{
    let bound=job_shop_lower_bound(pre,c.num_machines) as u32;
    if initial_span<=bound{return Ok(());}
    let mut rc=c.clone();
    for row in &mut rc.product_processing_times {row.reverse();}
    let rp=super::super::preprocess::build_pre(&rc)?;
    let mut champion=initial.clone();
    let mut span=initial_span;
    let mut explorer=champion.clone();
    let mut stalled=0;
    let mut previous=span;
    let floor=super::super::fuel::fuel_left().saturating_sub(155_000_000_000).max(28_000_000_000);
    for stage in 0..8 {
        if span<=bound || super::super::fuel::fuel_left()<=floor{break;}
        let reverse=stage%2==0;
        let (job,p)=if reverse{(&rc,&rp)}else{(c,pre)};
        let mut start=champion.clone();
        if stage>=2 && stalled>0 {
            let limit=span+span/45;
            if let Some((s,_))=relink(c,&explorer,&champion,limit){start=s;}
        }
        if reverse {start=reflect_schedule(pre,&start,c.evaluate_makespan(&start)?);}
        // One orientation can get stuck at an equality of machine and job
        // predecessors. Alternate the tie rule independently of orientation.
        let wide=(stage/2)%2!=0;
        let tenure=[17,24,12,28,19,14,23,21][stage];
        let budget=if stalled>=2 {690000}else{480000};
        let candidate=if wide{
            tabu_search_variant::<true,true>(p,job,&start,budget,tenure)?
        }else{
            tabu_search_variant::<false,false>(p,job,&start,budget,tenure)?
        };
        if let Some((s,mk))=candidate{
            let front=if reverse{reflect_schedule(&rp,&s,mk)}else{s};
            if mk<span{
                save(&front)?;
                explorer=champion;champion=front;span=mk;
            }else{explorer=front;}
        }
        if span<previous {stalled=0;}else{stalled+=1;}
        if stalled>=3{
            // Diversify with an independently constructed bottleneck order.
            if let Some((s,mk))=sbp_construct_seed(pre,c,&champion,true,2+stage%3){
                if mk<span{save(&s)?;champion=s.clone();span=mk;}
                explorer=s;
            }
        }
        previous=span;
    }
    Ok(())
}

fn relink(
    c: &Challenge,
    left: &Solution,
    right: &Solution,
    limit: u32,
) -> Option<(Solution, u32)> {
    let mut a = Vec::new();
    let mut b = Vec::new();
    let mut op = Vec::new();
    let mut last = 0;
    for (p, &copies) in c.jobs_per_product.iter().enumerate() {
        for j in last..last + copies {
            for (k, step) in c.product_processing_times[p].iter().enumerate() {
                let (m, t) = left.job_schedule[j][k];
                if right.job_schedule[j][k].0 != m {
                    return None;
                }
                a.push((t, op.len()));
                b.push((right.job_schedule[j][k].1, op.len()));
                op.push((m, j, k, step[&m]));
            }
        }
        last += copies;
    }
    a.sort_unstable();
    b.sort_unstable();
    let mut where_is = vec![0; op.len()];
    for (i, &(_, u)) in a.iter().enumerate() {
        where_is[u] = i;
    }
    let mut machines = vec![0; c.num_machines];
    let mut jobs = vec![0; c.num_jobs];
    let mut best = limit;
    let mut result = None;
    let mut changed = false;
    // Checkpoints have a bounded cost even if the parents disagree
    // on nearly every machine. Empty waves need no evaluation.
    let stride = op.len().div_ceil(120);
    for (i, &(_, u)) in b.iter().enumerate() {
        let at = where_is[u];
        let m = op[u].0;
        for r in (i..at).rev() {
            let v = a[r].1;
            changed |= op[v].0 == m;
            where_is[v] = r + 1;
            a[r + 1] = a[r];
        }
        a[i] = (0, u);
        where_is[u] = i;
        if !changed || i % stride != 0 {
            continue;
        }
        changed = false;
        jobs.fill(0);
        machines.fill(0);
        let mut span = 0;
        for (start, v) in &mut a {
            let (m, j, _, p) = op[*v];
            *start = jobs[j].max(machines[m]);
            let end = *start + p;
            if end >= best {
                span = best;
                break;
            }
            span = span.max(end);
            jobs[j] = end;
            machines[m] = end;
        }
        if span < best {
            best = span;
            let mut sol = left.clone();
            for &(t, v) in &a {
                let (m, j, k, _) = op[v];
                sol.job_schedule[j][k] = (m, t);
            }
            result = Some((sol, span));
        }
    }
    result
}
    pub(super) fn repair(c:&Challenge,pre:&Pre,effort:&EffortConfig,base:u32,incumbent:u32,
                         budget:u64,save:&dyn Fn(&Solution)->Result<()>)->Result<()> {
        let floor=super::super::fuel::fuel_left().saturating_sub(budget).max(100_000_000);
        let best=std::cell::Cell::new(incumbent);
        let parent=std::cell::RefCell::new(None);
        let done=std::cell::Cell::new(false);
        let goal=(u64::from(base)*8932/10000) as u32;
        let offer=|s:&Solution|->Result<()> {
            let span=c.evaluate_makespan(s)?;
            if span<best.get(){save(s)?;best.set(span);parent.replace(Some(s.clone()));}
            if best.get()<=goal||exhausted(){done.set(true);return Err(anyhow!("end of independent repair"));}
            Ok(())
        };
        FLOOR.store(floor,core::sync::atomic::Ordering::Relaxed);
        let result=two_sided(c,&offer,pre,effort).and_then(|()|{
            let start=parent.borrow().clone();
            if !exhausted() {
                if let Some(s)=start {pursue(c,pre,&s,best.get(),&offer)?;}
            }
            Ok(())
        });
        let stop=done.get()||exhausted();
        FLOOR.store(0,core::sync::atomic::Ordering::Relaxed);
        if stop{Ok(())}else{result}
    }
}
/// Recombine short, independently switchable stretches of machine order.
/// Every trial is decoded as a precedence graph. Cyclic trials are discarded.
fn partition_repair(pre:&Pre, c:&Challenge, start:&Solution, guide:&Solution, salt:usize, steps:usize)
    -> Option<(Solution,u32)> {
    let mut ds=build_disj_from_solution(pre,c,start).ok()?;
    if ds.n==0 || ds.n>5000 {return None;}
    let mut buf=EvalBuf::new(ds.n);
    let (initial,mut sink)=eval_disj(&ds,&mut buf)?;
    let guide_graph=build_disj_from_solution(pre,c,guide).ok()?;
    if guide_graph.node_machine!=ds.node_machine{return None;}
    let mut rank=vec![0;ds.n];
    for row in &guide_graph.machine_seq {
        for (i,&v) in row.iter().enumerate(){rank[v]=i;}
    }
    let mut random=SmallRng::from_seed(c.seed);
    for _ in 0..salt {let _:u32=random.gen();}
    let mut owner=vec![usize::MAX;ds.n];
    let mut blocks=Vec::new();
    for (m,row) in ds.machine_seq.iter().enumerate(){
        let mut at=0;
        while at<row.len(){
            let end=(at+random.gen_range(3..=8)).min(row.len());
            let old=row[at..end].to_vec();
            let mut order=old.clone();
            order.sort_unstable_by_key(|&v|rank[v]);
            if old!=order {
                for &v in &old{owner[v]=blocks.len();}
                blocks.push((m,at,old,order));
            }
            at=end;
        }
    }
    if blocks.is_empty(){return None;}
    let score=|buf:&EvalBuf,mk:u32|{
        // Completion of the last jobs breaks ties between equal-length schedules.
        let mut load=0u64;
        for j in 0..ds.num_jobs{
            if ds.job_offsets[j]==ds.job_offsets[j+1]{continue;}
            let u=ds.job_offsets[j+1]-1;
            load+=u64::from((buf.start[u]+ds.node_pt[u]).saturating_sub(mk.saturating_sub(mk/20)));
        }
        (mk,load)
    };
    let mut bits=vec![false;blocks.len()];let mut elite=bits.clone();
    let mut cur=score(&buf,initial);let mut best=cur;
    let mut expiry=vec![0usize;blocks.len()];
    let mut critical=Vec::new();
    let mut mark=vec![0;blocks.len()];
    let mut visit=1usize;
    let set=|lanes:&mut Vec<Vec<usize>>,b:usize,active:bool|{
        let (m,pos,a,d)=&blocks[b];
        lanes[*m][*pos..*pos+a.len()].copy_from_slice(if active {d} else {a});
    };
    for step in 0..steps{
        if step>0 && step%89==0{
            for b in 0..bits.len(){if bits[b]!=elite[b]{set(&mut ds.machine_seq,b,elite[b]);}}
            bits.clone_from(&elite);expiry.fill(0);
            let (mk,u)=eval_disj(&ds,&mut buf)?;sink=u;cur=score(&buf,mk);
        }
        critical.clear();visit+=1;
        let mut u=sink;
        while u!=NONE_USIZE{
            let b=owner[u];
            if b!=usize::MAX && mark[b]!=visit && expiry[b]<=step{
                mark[b]=visit;critical.push(b);
            }
            u=buf.best_pred[u];
        }
        if critical.is_empty() || step%9==0 {critical.push(random.gen_range(0..bits.len()));}
        let mut chosen=None;
        let mut value=(u32::MAX,u64::MAX);
        let offset=random.gen_range(0..critical.len());
        for trial in 0..critical.len().min(6){
            let b=critical[(trial+offset)%critical.len()];
            set(&mut ds.machine_seq,b,!bits[b]);
            if let Some((mk,_))=eval_disj(&ds,&mut buf){
                let quality=score(&buf,mk);
                if quality<value{chosen=Some(b);value=quality;}
            }
            set(&mut ds.machine_seq,b,bits[b]);
        }
        if let Some(b)=chosen{
            if value.0<=best.0+initial/70 && (value<=cur || step%5==0){
                bits[b]=!bits[b];set(&mut ds.machine_seq,b,bits[b]);
                expiry[b]=step+9;cur=value;
                if cur<best {best=cur;elite.clone_from(&bits);}
            }else{expiry[b]=step+3;}
        }
        sink=eval_disj(&ds,&mut buf)?.1;
    }
    if best.0>=initial{return None;}
    for b in 0..bits.len(){if bits[b]!=elite[b]{set(&mut ds.machine_seq,b,elite[b]);}}
    let (mk,_)=eval_disj(&ds,&mut buf)?;
    Some((disj_to_solution(pre,&ds,&buf.start).ok()?,mk))
}

// Giffler--Thompson construction. On the first machine that would finish
// an operation, allow an operation becoming ready during that interval to
// take its place. Longest paths from the incumbent guide these choices.
fn active_repair(pre: &Pre, c: &Challenge, start: &Solution, trials: usize)
    -> Result<Option<(Solution,u32)>> {
    let reverse = {
        let mut view=c.clone();
        for row in &mut view.product_processing_times {row.reverse();}
        view
    };
    let rp=super::preprocess::build_pre(&reverse)?;
    let mut best=start.clone();
    let initial=c.evaluate_makespan(start)?;
    let mut best_mk=initial;
    let mut rng=SmallRng::from_seed(c.seed);
    for direction in 0..2 {
        let (model,view,origin)=if direction==0 {(pre,c,best.clone())}
            else {(&rp,&reverse,reflect_schedule(pre,&best,best_mk))};
        let ds=build_disj_from_solution(model,view,&origin)?;
        let mut buf=EvalBuf::new(ds.n);
        let Some((base,_))=eval_disj_topo(&ds,&mut buf) else {continue;};
        let mut tail=vec![0u32;ds.n+1];
        for &u in buf.topo.iter().rev(){
            let j=ds.job_succ[u].min(ds.n);
            let m=buf.machine_succ[u].min(ds.n);
            tail[u]=ds.node_pt[u]+tail[j].max(tail[m]);
        }
        let mut job_work=vec![0u32;ds.n+1];
        for u in (0..ds.n).rev(){job_work[u]=ds.node_pt[u]+job_work[ds.job_succ[u].min(ds.n)];}
        let mut chosen:Vec<(u32,Solution)>=Vec::new();
        let mut priority=vec![0i64;ds.n];
        let mut next=vec![0;ds.num_jobs];
        let mut job_ready=vec![0;ds.num_jobs];
        let mut lane_ready=vec![0;ds.num_machines];
        let mut trial=origin.clone();
        let scale=model.avg_op_min.max(1.0) as i64;
        for run in 0..trials{
            let amplitude=[1,3,5,9,18,27][run%6]*scale;
            let bias=(run/6)%4;
            for j in 0..ds.num_jobs{
                let shift=rng.gen_range(-amplitude..=amplitude);
                for u in ds.job_offsets[j]..ds.job_offsets[j+1]{
                    let q=i64::from(tail[u]);
                    let slack=i64::from(base.saturating_sub(buf.start[u]+tail[u]));
                    let w=i64::from(job_work[u]);
                    let base=match bias {0=>q,1=>q+slack/2,2=>q+w/10,_=>q+slack-w/16};
                    priority[u]=base+shift/2+rng.gen_range(-amplitude..=amplitude);
                }
            }
            next.clone_from_slice(&ds.job_offsets[..ds.num_jobs]);
            job_ready.fill(0);lane_ready.fill(0);
            for _ in 0..ds.n{
                let mut pivot=(u32::MAX,0usize);
                for j in 0..ds.num_jobs{
                    let u=next[j];if u==ds.job_offsets[j+1]{continue;}
                    let m=ds.node_machine[u];
                    let end=lane_ready[m].max(job_ready[j])+ds.node_pt[u];
                    pivot=pivot.min((end,m));
                }
                let (first_end,m)=pivot;
                let mut best_key=i64::MIN;
                let mut selected=0;
                for j in 0..ds.num_jobs{
                    let u=next[j];if u==ds.job_offsets[j+1]||ds.node_machine[u]!=m{continue;}
                    let begin=lane_ready[m].max(job_ready[j]);
                    if begin>=first_end{continue;}
                    let key=priority[u] - i64::from(begin-lane_ready[m])*(run%3) as i64;
                    if key>best_key{best_key=key;selected=j;}
                }
                if best_key==i64::MIN{return Ok(None);}
                let u=next[selected];
                let begin=lane_ready[m].max(job_ready[selected]);
                let end=begin+ds.node_pt[u];
                trial.job_schedule[selected][ds.node_op[u]]=(m,begin);
                next[selected]+=1;job_ready[selected]=end;lane_ready[m]=end;
            }
            let span=*job_ready.iter().max().unwrap_or(&base);
            if chosen.iter().all(|x|x.0!=span) &&
                (chosen.len()<3 || span<chosen.last().unwrap().0) {
                chosen.push((span,trial.clone()));chosen.sort_by_key(|x|x.0);chosen.truncate(3);
            }
        }
        for (k,(span,seed)) in chosen.into_iter().enumerate(){
            let (out,value)=tabu_search_variant::<true,true>(model,view,&seed,24_000,11+7*k)?
                .unwrap_or((seed,span));
            if value<best_mk {
                best=if direction==0 {out}else{reflect_schedule(model,&out,value)};
                best_mk=value;
            }
        }
    }
    Ok((best_mk<initial).then_some((best,best_mk)))
}
