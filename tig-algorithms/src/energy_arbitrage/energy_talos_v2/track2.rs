use anyhow::{anyhow, Result};
use rand::{rngs::SmallRng, Rng, SeedableRng};
use serde_json::{Map, Value};
use tig_challenges::energy_arbitrage::constants as C;
use tig_challenges::energy_arbitrage::*;

const EPS: f64 = 1e-12;
const MAX_FLOW_ADJUST_ITERS: usize = 500;
const GLOBAL_SCALE_BSEARCH_ITERS: usize = 32;

pub fn help() {
    println!("Hyperparameter dp_cache (default 1) precomputes regular DP transitions; dp_cache=0 disables it.");
    println!("Hyperparameter scenario_feedback (default 1 for the frozen T2 configuration) refines line prices on public model scenarios.");
    println!(
        "wasserwert: Bellman-DP-Wasserwert je Batterie ueber DA-Preise, online \
         gegen RT-Preis; wertgewichtetes Netz-Weichklopfen. \
         hp (per-track defaults, see track_defaults): grid, samples, lp_iters, lp_step, \
         plan_rounds, nu_avg, refill, gate_k, cong_prem, ..."
    );
}

fn hp_usize(hp: &Option<Map<String, Value>>, key: &str, default: usize) -> usize {
    hp.as_ref()
        .and_then(|m| m.get(key))
        .and_then(|v| v.as_u64().or_else(|| v.as_f64().map(|f| f.round().max(0.0) as u64)))
        .map(|v| v as usize)
        .unwrap_or(default)
}

fn hp_f64(hp: &Option<Map<String, Value>>, key: &str, default: f64) -> f64 {
    hp.as_ref()
        .and_then(|m| m.get(key))
        .and_then(|v| v.as_f64())
        .unwrap_or(default)
}

pub fn solve_challenge(
    challenge: &Challenge,
    save_solution: &dyn Fn(&Solution) -> Result<()>,
    hyperparameters: &Option<Map<String, Value>>,
) -> Result<()> {
    let td = track_defaults(challenge.num_batteries, challenge.num_steps);
    let grid = hp_usize(hyperparameters, "grid", 96).clamp(16, 512);
    let samples = hp_usize(hyperparameters, "samples", 24).clamp(4, 256);
    let lp_iters = hp_usize(hyperparameters, "lp_iters", td.lp_iters).min(1000);
    let lp_step = hp_f64(hyperparameters, "lp_step", td.lp_step).max(0.0);
    let plan_rounds = hp_usize(hyperparameters, "plan_rounds", td.plan_rounds).min(20);
    let cong_prem = hp_f64(hyperparameters, "cong_prem", 0.0).max(0.0);
    let opts = Opts {
        dp_exact: hp_usize(hyperparameters, "dp_exact", 0) != 0,
        gate_exact_only: hp_usize(hyperparameters, "gate_exact_only", 0) != 0,
        dp_cache: hp_usize(hyperparameters, "dp_cache", 1) != 0,
        lp_repeat_cache: hp_usize(hyperparameters, "lp_repeat_cache", 0) != 0,
        lp_secant: hp_usize(hyperparameters, "lp_secant", 0) != 0,
        nu_avg: hp_usize(hyperparameters, "nu_avg", td.nu_avg) != 0,
        nu_warm: hp_usize(hyperparameters, "nu_warm", 0) != 0,
        lp_sched: hp_usize(hyperparameters, "lp_sched", 0),
        lp_norm: hp_usize(hyperparameters, "lp_norm", 0) != 0,
        plan_price_min: hp_f64(hyperparameters, "plan_price_min", C::LAMBDA_MIN),
        samples,
        refill: hp_usize(hyperparameters, "refill", td.refill) != 0,
        gate_k: hp_usize(hyperparameters, "gate_k", td.gate_k).min(64),
        nu_damp: hp_f64(hyperparameters, "nu_damp", 1.0).clamp(0.05, 1.0),
        sdp_k: hp_usize(hyperparameters, "sdp_k", td.sdp_k).min(256),
        cap_q: hp_f64(hyperparameters, "cap_q", 0.0).clamp(0.0, 1.0),
        lp_exact: hp_usize(hyperparameters, "lp_exact", td.lp_exact).min(3),
        lp_seg: hp_usize(hyperparameters, "lp_seg", td.lp_seg).min(32),
        live_lp_seg: hp_usize(hyperparameters, "live_lp_seg", 0).min(6),
        live_lp_knots: hp_usize(hyperparameters, "live_lp_knots", 0) != 0,
        nu_scale: hp_f64(hyperparameters, "nu_scale", td.nu_scale).max(0.0),
        grp: hp_usize(hyperparameters, "grp", 0).min(2),
        grp_theta: hp_f64(hyperparameters, "grp_theta", 0.15).clamp(0.01, 1.0),
        grp_relax: hp_f64(hyperparameters, "grp_relax", 1.0).clamp(0.1, 10.0),
        grp_max: hp_usize(hyperparameters, "grp_max", 8).max(2),
        mpc_n: hp_usize(hyperparameters, "mpc_n", 0),
        mpc_r: hp_usize(hyperparameters, "mpc_r", 1).clamp(1, 5),
        res_k: hp_usize(hyperparameters, "res_k", 0).min(64),
        res_w: hp_f64(hyperparameters, "res_w", 0.5).clamp(0.0, 1.0),
        qw: [0.0; 32],
        qn: 0,
        exact_lp_geometry: None,
        net_caps: None,
    };
    let mut opts = opts;
    let sdp_q = hp_usize(hyperparameters, "sdp_q", td.sdp_q).min(5);
    let sdp_qj = hp_usize(hyperparameters, "sdp_qj", td.sdp_qj).min(3);
    let feedback = ScenarioFeedback {
        tournament: hp_usize(hyperparameters, "feedback_tournament", 0) != 0,
        conditional: hp_usize(hyperparameters, "feedback_conditional", 1) != 0,
        persistent: hp_usize(hyperparameters, "feedback_persistent", 0) != 0,
        fit_pairs: hp_usize(hyperparameters, "feedback_fit_pairs", 2).clamp(2, 5),
        gate_pairs: hp_usize(hyperparameters, "feedback_gate_pairs", 3).clamp(2, 5),
        half_width: hp_usize(hyperparameters, "feedback_half_width", 4).min(12),
        headroom_mode: hp_usize(hyperparameters, "headroom_mode", 0).min(3),
        headroom_blend: hp_f64(hyperparameters, "headroom_blend", 0.6).clamp(0.0, 1.0),
        headroom_width: hp_usize(hyperparameters, "headroom_width", 0).min(6),
        headroom_tariff: hp_usize(hyperparameters, "headroom_tariff", 0).min(2),
        headroom_force: hp_usize(hyperparameters, "headroom_force", 0) != 0,
    };
    let live_exact_base = hp_usize(hyperparameters, "live_exact_base", 0) != 0;
    let recourse = LiveRecourse {
        mode: hp_usize(hyperparameters, "rt_recourse", 0).min(3),
        steps: hp_usize(hyperparameters, "rt_recourse_stride", 1).clamp(1, 8),
        paths: match hp_usize(hyperparameters, "rt_recourse_paths", 3) { 0 | 1 => 1, _ => 3 },
        strength: hp_f64(hyperparameters, "rt_recourse_strength", 0.65).clamp(0.0, 1.0),
        min_loss: hp_f64(hyperparameters, "rt_recourse_min_loss", 0.2).clamp(0.0, 100.0),
        derivative_batteries: hp_usize(hyperparameters, "rt_derivative_batteries", 0).min(16),
        derivative_price: hp_f64(hyperparameters, "rt_derivative_price", 1.0).clamp(0.0, 4.0),
        forecast_segments: hp_usize(hyperparameters, "rt_recourse_segments", 1).clamp(1, 2),
        pair_mode: hp_usize(hyperparameters, "rt_pair_mode", 0).min(3),
        pair_fraction: hp_f64(hyperparameters, "rt_pair_fraction", 0.45).clamp(0.05, 1.0),
        pair_limit: hp_usize(hyperparameters, "rt_pair_limit", 2).clamp(1, 4),
        pair_stride: hp_usize(hyperparameters, "rt_pair_stride", 1).clamp(1, 8),
        cache_recourse: hp_usize(hyperparameters, "rt_cache_recourse", 0) != 0,
    };
    let research_grid = hp_usize(hyperparameters, "research_grid", 0) != 0;
    let net_cap_mode = hp_usize(hyperparameters, "dp_net_cap_mode", 0).min(2);
    let net_cap_strength = hp_f64(hyperparameters, "dp_net_cap_strength", 0.6).clamp(0.0, 1.0);
    let net_cap_post = hp_usize(hyperparameters, "dp_net_cap_post", 0) != 0;
    let net_cap_risk = hp_f64(hyperparameters, "dp_net_cap_risk", 0.40).clamp(0.0, 2.0);

    let prem = expected_congestion_premium(challenge, cong_prem);
    let scen: Vec<Vec<Vec<f64>>> = if sdp_q > 0 {
        let (paths, w) = quadrature_paths(challenge, &prem, sdp_q, sdp_qj);
        opts.qn = w.len();
        opts.qw[..w.len()].copy_from_slice(&w);
        paths
    } else if opts.sdp_k > 0 {
        sample_rt_paths(challenge, opts.sdp_k, 0x51)
    } else {
        vec![expected_path(challenge, &prem)]
    };

    let paired_gate = plan_rounds > 0 && lp_iters > 0
            && challenge.num_batteries == 20
            && challenge.num_steps == 96
            && (grid == 28 || (research_grid && grid <= 96))
            && samples == 4
            && opts.gate_k == 8
            && sdp_q == 5
            && sdp_qj == 2
            && opts.lp_seg == 1
            && plan_rounds == 3
            && lp_iters == 40
            && cong_prem == 1.0;
    if paired_gate {
        opts.exact_lp_geometry = Some(build_exact_lp_geometry(challenge));
    }
    let net_caps = if net_cap_mode > 0 && net_cap_strength > 0.0 {
        let caps = |geometry: &ExactLpGeometry| public_network_caps(
            challenge, geometry, &prem, net_cap_mode, net_cap_strength, net_cap_risk,
        );
        Some(std::sync::Arc::new(opts.exact_lp_geometry.as_ref()
            .map_or_else(|| caps(&build_exact_lp_geometry(challenge)), caps)))
    } else {
        None
    };
    if !net_cap_post {
        opts.net_caps = net_caps.clone();
    }
    let (plans, nu_prof): (Vec<Plan>, Vec<Vec<f64>>) = if plan_rounds > 0 && lp_iters > 0 {
        let baseline = build_plans_netaware(challenge, grid, plan_rounds, lp_iters, lp_step, &prem, &scen, &opts, paired_gate);
        if paired_gate && opts.lp_exact == 2 && lp_step == 30.0
            && hp_usize(hyperparameters, "scenario_feedback", 1) != 0
        {
            refine_scenario_feedback(challenge, grid, lp_iters, lp_step, &prem, &scen, &opts, &feedback, baseline)
        } else {
            baseline
        }
    } else {
        (
            (0..challenge.num_batteries).map(|b| build_plan(challenge, b, grid, &scen, &opts)).collect(),
            vec![vec![0.0f64; challenge.network.num_lines]; challenge.num_steps],
        )
    };
    let plans = if opts.grp > 0 && lp_iters > 0 {
        build_plans_grouped(challenge, grid, lp_iters, lp_step, &prem, &scen, &opts, plans, &nu_prof)
    } else {
        plans
    };
    let plans = if opts.res_k > 0 { blend_reserve(challenge, grid, &nu_prof, &opts, plans) } else { plans };
    let plans = match net_caps.as_deref().filter(|_| net_cap_post) {
        Some(caps) => apply_capacity_value_correction(challenge, plans, &scen, &nu_prof, caps, &opts),
        None => plans,
    };
    let fleet_weight = hp_f64(hyperparameters, "fleet_value_weight", 0.0).clamp(0.0, 1.0);
    let fleet_clip = hp_f64(hyperparameters, "fleet_value_clip", 18.0).clamp(0.0, 80.0);
    let fleet = if fleet_weight > 0.0 && fleet_clip > 0.0 {
        let stride = hp_usize(hyperparameters, "fleet_capacity_stride", 8).clamp(1, 24);
        let shadow = hp_f64(hyperparameters, "fleet_shadow_weight", 0.50).clamp(0.0, 1.0);
        let capacity = hp_f64(hyperparameters, "fleet_capacity_weight", 1.0).clamp(0.0, 1.0);
        let mode = hp_usize(hyperparameters, "fleet_region_mode", 0).min(3);
        let build = |geometry: &ExactLpGeometry| {
            let all = || vec![(0..challenge.num_batteries).collect()];
            let make = |groups: Vec<Vec<usize>>, reserve: bool| {
                groups.into_iter().filter_map(|members| {
                    build_fleet_plan(challenge, geometry, &scen, &nu_prof, &opts, stride, shadow,
                                     capacity, &members, reserve).map(|plan| FleetRegion { members, plan })
                }).collect::<Vec<_>>()
            };
            let cut = if mode > 0 {
                select_fleet_regions(challenge, geometry, (mode == 3).then_some(nu_prof.as_slice()))
            } else {
                None
            };
            if mode == 3 {
                let contested = cut.and_then(|(line, members)| {
                    let gate = sustained_fleet_pressure(&nu_prof, line);
                    if gate.iter().any(|&active| active) { Some((make(members, false), gate)) } else { None }
                });
                FleetModels { normal: make(all(), false), contested }
            } else {
                let groups = cut.map(|(_, groups)| groups).unwrap_or_else(all);
                let reserve = mode == 2 && groups.len() > 1;
                FleetModels { normal: make(groups, reserve), contested: None }
            }
        };
        Some(opts.exact_lp_geometry.as_ref().map_or_else(|| build(&build_exact_lp_geometry(challenge)), build))
    } else {
        None
    };

    let plans_cell = std::cell::RefCell::new(plans);
    let nu_carry = std::cell::RefCell::new(vec![0.0f64; challenge.network.num_lines]);
    let policy = |c: &Challenge, s: &State| -> Result<Vec<f64>> {
        if opts.mpc_n > 0 && lp_iters > 0 && s.time_step > 0 && s.time_step % opts.mpc_n == 0 && s.time_step + 2 < c.num_steps {
            let newp = {
                let cur = plans_cell.borrow();
                let nu_now = nu_carry.borrow().clone();
                replan_mpc(c, s, &cur, grid, lp_iters, lp_step, &prem, &scen, &opts, &nu_now)
            };
            if let Some(p) = newp {
                *plans_cell.borrow_mut() = p;
            }
        }
        let plans = plans_cell.borrow();
        let base = if live_exact_base {
            decide_exact(c, s, &plans, opts.refill)?
        } else {
            decide(c, s, &plans, samples, opts.refill)?
        };
        if lp_iters == 0 {
            Ok(base)
        } else {
            let correction = fleet.as_ref().and_then(|models| {
                FleetCorrection::new(models.at(s.time_step), c, s, &plans, fleet_weight, fleet_clip)
            });
            let action = decide_lp(c, s, &plans, lp_iters, lp_step, &base, &opts, &nu_carry, correction.as_ref())?;
            if recourse.mode == 0 || recourse.strength == 0.0 {
                return Ok(action);
            }
            Ok(improve_live_dispatch(c, s, &plans, &opts, &prem, &recourse, &base, action, correction.as_ref()))
        }
    };
    let solution = challenge.grid_optimize(&policy)?;
    save_solution(&solution)?;
    Ok(())
}

struct TrackDefaults {
    lp_step: f64,
    lp_iters: usize,
    sdp_k: usize,
    sdp_q: usize,
    sdp_qj: usize,
    nu_avg: usize,
    refill: usize,
    gate_k: usize,
    plan_rounds: usize,
    lp_exact: usize,
    lp_seg: usize,
    nu_scale: f64,
}

fn track_defaults(num_batteries: usize, num_steps: usize) -> TrackDefaults {
    let _ = num_steps;
    match num_batteries {
        0..=14 => TrackDefaults { lp_step: 10.0, lp_iters: 100, sdp_k: 128, nu_avg: 1, refill: 1, gate_k: 20, plan_rounds: 8, lp_exact: 2, lp_seg: 4, nu_scale: 4.0, sdp_q: 0, sdp_qj: 0 },
        15..=29 => TrackDefaults { lp_step: 30.0, lp_iters: 40, sdp_k: 128, nu_avg: 1, refill: 1, gate_k: 20, plan_rounds: 3, lp_exact: 2, lp_seg: 2, nu_scale: 4.0, sdp_q: 0, sdp_qj: 0 },
        30..=49 => TrackDefaults { lp_step: 0.3, lp_iters: 200, sdp_k: 16, nu_avg: 1, refill: 0, gate_k: 0, plan_rounds: 3, lp_exact: 2, lp_seg: 4, nu_scale: 4.0, sdp_q: 3, sdp_qj: 2 },
        50..=79 => TrackDefaults { lp_step: 3.0, lp_iters: 200, sdp_k: 8, nu_avg: 1, refill: 0, gate_k: 0, plan_rounds: 2, lp_exact: 2, lp_seg: 2, nu_scale: 4.0, sdp_q: 5, sdp_qj: 2 },
        _ => TrackDefaults { lp_step: 3.0, lp_iters: 400, sdp_k: 0, nu_avg: 0, refill: 0, gate_k: 0, plan_rounds: 3, lp_exact: 2, lp_seg: 4, nu_scale: 4.0, sdp_q: 5, sdp_qj: 2 },
    }
}

#[derive(Clone)]
struct Opts {
    dp_exact: bool,
    dp_cache: bool,
    gate_exact_only: bool,
    lp_repeat_cache: bool,
    lp_secant: bool,
    nu_avg: bool,
    nu_warm: bool,
    lp_sched: usize,
    lp_norm: bool,
    plan_price_min: f64,
    samples: usize,
    refill: bool,
    gate_k: usize,
    nu_damp: f64,
    sdp_k: usize,
    cap_q: f64,
    lp_exact: usize,
    lp_seg: usize,
    live_lp_seg: usize,
    live_lp_knots: bool,
    nu_scale: f64,
    grp: usize,
    grp_theta: f64,
    grp_relax: f64,
    grp_max: usize,
    mpc_n: usize,
    mpc_r: usize,
    res_k: usize,
    res_w: f64,
    qw: [f64; 32],
    qn: usize,
    exact_lp_geometry: Option<ExactLpGeometry>,
    net_caps: Option<std::sync::Arc<Vec<Vec<(f64, f64)>>>>,
}

#[derive(Clone)]
struct ExactLpGeometry {
    nodes: Vec<usize>,
    pb: Vec<f64>,
    exogenous_injections: Vec<Vec<f64>>,
    exo_flow: Vec<Vec<f64>>,
    potential_lines: Vec<Vec<usize>>,
}

fn build_exact_lp_geometry(challenge: &Challenge) -> ExactLpGeometry {
    let net = &challenge.network;
    let m = challenge.num_batteries;
    let l = net.num_lines;
    let nodes: Vec<usize> = challenge.batteries.iter().map(|bt| bt.node).collect();
    let mut pb = vec![0.0f64; l * m];
    for ln in 0..l {
        super::wide::gather::<false>(&mut pb[ln * m..ln * m + m], &net.ptdf[ln], &nodes, &[]);
    }
    let envelopes: Vec<Option<(f64, f64)>> = (0..l).map(|ln| {
        let mut lower = 0.0f64;
        let mut upper = 0.0f64;
        for (i, battery) in challenge.batteries.iter().enumerate() {
            let p = pb[ln * m + i];
            if !p.is_finite()
                || !battery.power_charge_mw.is_finite()
                || !battery.power_discharge_mw.is_finite()
                || battery.power_charge_mw < 0.0
                || battery.power_discharge_mw < 0.0
            {
                return None;
            }
            let charge = -p * battery.power_charge_mw;
            let discharge = p * battery.power_discharge_mw;
            if !charge.is_finite() || !discharge.is_finite() {
                return None;
            }
            lower += charge.min(discharge);
            upper += charge.max(discharge);
        }
        if lower.is_finite() && upper.is_finite() {
            Some((lower, upper))
        } else {
            None
        }
    }).collect();
    let exogenous_injections: Vec<Vec<f64>> = challenge.exogenous_injections.iter()
        .take(challenge.num_steps).cloned().collect();
    let exo_flow: Vec<Vec<f64>> = exogenous_injections.iter().map(|input| {
        let mut inj = vec![0.0; net.num_nodes];
        let mut sum = 0.0;
        for k in 0..net.num_nodes {
            if k != net.slack_bus { inj[k] = input[k]; sum += inj[k]; }
        }
        inj[net.slack_bus] = -sum;
        (0..l).map(|ln| super::wide::dot_acc(-0.0, &net.ptdf[ln][..net.num_nodes], &inj[..net.num_nodes])).collect()
    }).collect();
    let potential_lines: Vec<Vec<usize>> = exo_flow.iter().map(|flow| {
        (0..l).filter(|&ln| {
            let Some((lower, upper)) = envelopes[ln] else { return true; };
            let limit = net.flow_limits[ln];
            let threshold = limit * (1.0 - 0.5 * 1e-9);
            let low = flow[ln] + lower;
            let high = flow[ln] + upper;
            let margin = 1e-9 * (1.0 + flow[ln].abs() + lower.abs() + upper.abs());
            let redundant = limit.is_finite() && limit > 0.0
                && threshold.is_finite() && flow[ln].is_finite()
                && low.is_finite() && high.is_finite() && margin.is_finite()
                && low > -threshold + margin
                && high < threshold - margin;
            !redundant
        }).collect()
    }).collect();
    ExactLpGeometry { nodes, pb, exogenous_injections, exo_flow, potential_lines }
}

fn public_network_caps(
    challenge: &Challenge, geometry: &ExactLpGeometry, premium: &[Vec<f64>],
    mode: usize, strength: f64, risk: f64,
) -> Vec<Vec<(f64, f64)>> {
    let h = challenge.num_steps;
    let m = challenge.num_batteries;
    let nominal: Vec<_> = challenge.batteries.iter()
        .map(|b| (b.power_charge_mw, b.power_discharge_mw)).collect();
    let mut result: Vec<_> = nominal.iter().map(|&cap| vec![cap; h]).collect();
    let mut participation = vec![[0.35; 2]; m];
    let now_price = |t: usize, node: usize| challenge.market.day_ahead_prices[t][node] + premium[t][node];
    for t in 0..h {
        if mode == 2 {
            let start = t.saturating_sub(6);
            let end = (t + 7).min(h);
            for (i, b) in challenge.batteries.iter().enumerate() {
                let center = (start..end).map(|j| now_price(j, b.node)).sum::<f64>()
                    / (end - start) as f64;
                let width = 5.0 + center.abs() * challenge.market.params.volatility;
                let bias = (0.5 + 0.5 * (now_price(t, b.node) - center) / width).clamp(0.0, 1.0);
                participation[i] = [0.76 - 0.64 * bias, 0.12 + 0.64 * bias];
            }
        }
        for &line in &geometry.potential_lines[t] {
            let limit = challenge.network.flow_limits[line];
            let flow = geometry.exo_flow[t][line];
            if !limit.is_finite() || limit <= EPS || !flow.is_finite() {
                continue;
            }
            let impact = &geometry.pb[line * m..(line + 1) * m];
            let mut expected = [0.0; 2];
            let mut variance = [0.0; 2];
            for (i, (&a, &(charge, discharge))) in impact.iter().zip(&nominal).enumerate() {
                for (action, signed) in [-a * charge, a * discharge].into_iter().enumerate() {
                    let side = usize::from(signed > 0.0);
                    let reach = signed.abs();
                    let p = participation[i][action];
                    expected[side] += p * reach;
                    variance[side] += p * (1.0 - p) * reach * reach;
                }
            }
            for (i, (&a, &(charge, discharge))) in impact.iter().zip(&nominal).enumerate() {
                for (action, signed) in [-a * charge, a * discharge].into_iter().enumerate() {
                    let own = signed.abs();
                    if own <= EPS {
                        continue;
                    }
                    let side = usize::from(signed > 0.0);
                    let p = participation[i][action];
                    let rival = expected[side] - p * own;
                    let cross_credit = if mode == 2 {
                        // Allow a fraction of opposite fleet usage to release capacity.
                        // Exclude this battery's mutually exclusive opposite action.
                        let other_power = if action == 0 { discharge } else { charge };
                        let other_own = participation[i][1 - action] * a.abs() * other_power;
                        0.30 * (expected[1 - side] - other_own).max(0.0)
                    } else {
                        0.0
                    };
                    let uncertainty = (variance[side] - p * (1.0 - p) * own * own).max(0.0).sqrt();
                    let total = (own + rival + risk * uncertainty - cross_credit).max(own);
                    let oriented = if side == 1 { flow } else { -flow };
                    let fraction = ((limit - oriented).max(0.0) / total).clamp(0.10, 1.0);
                    let multiplier = 1.0 - strength * (1.0 - fraction);
                    if action == 0 {
                        result[i][t].0 = result[i][t].0.min(charge * multiplier);
                    } else {
                        result[i][t].1 = result[i][t].1.min(discharge * multiplier);
                    }
                }
            }
        }
    }
    for (caps, nominal_cap) in result.iter_mut().zip(nominal) {
        if caps.iter().all(|&cap| cap == nominal_cap) {
            caps.clear();
        }
    }
    result
}

#[derive(Clone)]
struct Plan {
    node: usize,
    soc_min: f64,
    soc_max: f64,
    g: usize,
    dsoc: f64,
    v: Vec<f64>,
    h: usize,
}

#[inline]
fn step_profit(u: f64, price: f64, cap: f64) -> f64 {
    if u == 0.0 {
        return 0.0;
    }
    let dt = C::DELTA_T;
    let revenue = u * price * dt;
    let abs_u = u.abs();
    let tx = C::KAPPA_TX * abs_u * dt;
    let db = (abs_u * dt) / cap;
    let deg = C::KAPPA_DEG * db.powf(C::BETA_DEG);
    revenue - tx - deg
}

#[inline]
fn soc_to_action(delta_soc: f64, eta_c: f64, eta_d: f64) -> f64 {
    let dt = C::DELTA_T;
    if delta_soc > 0.0 {
        -(delta_soc / (eta_c * dt))
    } else if delta_soc < 0.0 {
        (-delta_soc) * eta_d / dt
    } else {
        0.0
    }
}

fn expected_congestion_premium(challenge: &Challenge, scale: f64) -> Vec<Vec<f64>> {
    let net = &challenge.network;
    let h = challenge.num_steps;
    let n = net.num_nodes;
    let mut prem = vec![vec![0.0f64; n]; h];
    if scale <= 0.0 {
        return prem;
    }
    let e_prem = scale * C::GAMMA_PRICE / (2.0 * std::f64::consts::PI).sqrt();
    for t in 1..h {
        let flows = net.compute_flows(&challenge.exogenous_injections[t - 1]);
        let mut keep = vec![1.0f64; n];
        for l in 0..net.num_lines {
            let r = flows[l].abs() / (net.congestion_threshold * net.flow_limits[l]).max(EPS);
            let p_l = r.powi(10).min(1.0);
            let (from, to) = net.lines[l];
            keep[from] *= 1.0 - p_l;
            keep[to] *= 1.0 - p_l;
        }
        for i in 0..n {
            prem[t][i] = e_prem * (1.0 - keep[i]);
        }
    }
    prem
}

fn plan_prices(challenge: &Challenge, i: usize, scen: &[Vec<Vec<f64>>], nu_prof: Option<&[Vec<f64>]>, price_min: f64, nu_scale: f64) -> Vec<Vec<f64>> {
    let node = challenge.batteries[i].node;
    let net = &challenge.network;
    let nl = net.num_lines;
    let col: Vec<f64> = if nu_prof.is_some() { (0..nl).map(|ln| net.ptdf[ln][node]).collect() } else { Vec::new() };
    let cong: Vec<f64> = (0..challenge.num_steps)
        .map(|t| match nu_prof {
            None => 0.0,
            Some(nu) => nu_scale * super::wide::dot_acc(-0.0, &col, &nu[t][..nl]),
        })
        .collect();
    scen.iter()
        .map(|path| (0..challenge.num_steps).map(|t| (path[t][node] - cong[t]).max(price_min)).collect())
        .collect()
}

fn build_plan(challenge: &Challenge, i: usize, g: usize, scen: &[Vec<Vec<f64>>], opts: &Opts) -> Plan {
    let b = &challenge.batteries[i];
    build_plan_priced(challenge, i, g, &plan_prices(challenge, i, scen, None, opts.plan_price_min, 1.0), (b.power_charge_mw, b.power_discharge_mw), opts)
}

#[inline]
fn interp_row(v: &[f64], base: usize, g: usize, soc_min: f64, dsoc: f64, soc: f64) -> f64 {
    let x = ((soc - soc_min) / dsoc).clamp(0.0, (g - 1) as f64);
    let g0 = x.floor() as usize;
    let g1 = (g0 + 1).min(g - 1);
    let frac = x - g0 as f64;
    v[base + g0] * (1.0 - frac) + v[base + g1] * frac
}

fn build_plan_priced(challenge: &Challenge, i: usize, g: usize, prices: &[Vec<f64>], pcap: (f64, f64), opts: &Opts) -> Plan {
    let caps = opts.net_caps.as_deref().and_then(|caps| caps.get(i))
        .filter(|row| !row.is_empty()).map(Vec::as_slice);
    build_plan_with_caps(challenge, i, g, prices, pcap, caps, opts)
}

fn build_plan_with_caps(
    challenge: &Challenge, i: usize, g: usize, prices: &[Vec<f64>], pcap: (f64, f64),
    caps: Option<&[(f64, f64)]>, opts: &Opts,
) -> Plan {
    let b = &challenge.batteries[i];
    let p = BatParams {
        soc_min: b.soc_min_mwh,
        soc_max: b.soc_max_mwh,
        cap: b.capacity_mwh,
        deg_cap: b.capacity_mwh,
        eta_c: b.efficiency_charge,
        eta_d: b.efficiency_discharge,
        p_chg: pcap.0.min(b.power_charge_mw).max(0.0),
        p_dis: pcap.1.min(b.power_discharge_mw).max(0.0),
    };
    build_plan_core(b.node, &p, challenge.num_steps, g, prices, caps, opts)
}

fn apply_capacity_value_correction(
    challenge: &Challenge, mut plans: Vec<Plan>, scen: &[Vec<Vec<f64>>], nu_prof: &[Vec<f64>],
    caps: &[Vec<(f64, f64)>], opts: &Opts,
) -> Vec<Plan> {
    for (i, plan) in plans.iter_mut().enumerate() {
        if caps[i].is_empty() {
            continue;
        }
        let battery = &challenge.batteries[i];
        let power = (battery.power_charge_mw, battery.power_discharge_mw);
        let prices = plan_prices(challenge, i, scen, Some(nu_prof), opts.plan_price_min, opts.nu_scale);
        let plain = build_plan_with_caps(challenge, i, plan.g, &prices, power, None, opts);
        let limited = build_plan_with_caps(challenge, i, plan.g, &prices, power, Some(&caps[i]), opts);
        for ((output, original), constrained) in plan.v.chunks_mut(plan.g)
            .zip(plain.v.chunks(plan.g)).zip(limited.v.chunks(plan.g)) {
            // Center each row so the adjustment changes marginal inventory value only.
            let center = constrained[plan.g / 2] - original[plan.g / 2];
            for ((v, &base), &cap) in output.iter_mut().zip(original).zip(constrained) {
                *v += (cap - base) - center;
            }
        }
    }
    plans
}

fn sustained_fleet_pressure(profile: &[Vec<f64>], line: usize) -> Vec<bool> {
    (0..profile.len()).map(|t| {
        let start = t + 1;
        let end = (start + 6).min(profile.len());
        let window = &profile[start..end];
        let (mut positive, mut negative) = (0, 0);
        for row in window {
            let shadow = row[line];
            if shadow > 0.12 { positive += 1; }
            else if shadow < -0.12 { negative += 1; }
        }
        positive.max(negative) >= 3 && positive.min(negative) == 0
    }).collect()
}

fn select_fleet_regions(
    challenge: &Challenge, geometry: &ExactLpGeometry, economy: Option<&[Vec<f64>]>,
) -> Option<(usize, Vec<Vec<usize>>)> {
    let m = challenge.num_batteries;
    let horizon = challenge.num_steps;
    let min_size = m.div_ceil(4).max(3);
    if m < 2 * min_size || horizon == 0 {
        return None;
    }
    let mut best_score = 0.0;
    let mut best = None;
    let mut order: Vec<usize> = (0..m).collect();
    for (line, &limit) in challenge.network.flow_limits.iter().enumerate() {
        if !limit.is_finite() || limit <= EPS {
            continue;
        }
        let economic_weight = if let Some(profile) = economy {
            let persistent = sustained_fleet_pressure(profile, line);
            let duty = persistent.iter().filter(|&&active| active).count() as f64 / horizon as f64;
            let magnitude = profile.iter().map(|row| row[line].abs().min(20.0)).sum::<f64>() / horizon as f64;
            duty * magnitude
        } else {
            1.0
        };
        if economic_weight <= EPS {
            continue;
        }
        let row = &geometry.pb[line * m..(line + 1) * m];
        let (positive, negative) = row.iter().zip(&challenge.batteries).fold((0.0, 0.0), |(hi, lo), (&k, b)| {
            let charge = -k * b.power_charge_mw;
            let discharge = k * b.power_discharge_mw;
            (hi + charge.max(discharge), lo + charge.min(discharge))
        });
        let pressure = geometry.exo_flow.iter().map(|flow| {
            ((flow[line] + positive).max(-flow[line] - negative) / limit - 1.0).clamp(0.0, 1.0)
        }).sum::<f64>() / horizon as f64;
        if pressure <= EPS {
            continue;
        }
        order.sort_unstable_by(|&i, &j| row[i].total_cmp(&row[j]).then(i.cmp(&j)));
        for cut in min_size..=m - min_size {
            let gap = row[order[cut]] - row[order[cut - 1]];
            let balance = 4.0 * (cut * (m - cut)) as f64 / (m * m) as f64;
            let score = economic_weight * pressure * gap * balance / limit;
            if score > best_score {
                best_score = score;
                best = Some((line, order[..cut].to_vec(), order[cut..].to_vec()));
            }
        }
    }
    best.map(|(line, mut left, mut right)| {
        left.sort_unstable();
        right.sort_unstable();
        (line, vec![left, right])
    })
}

fn regional_base_flow(
    challenge: &Challenge, geometry: &ExactLpGeometry, t: usize, dir: f64, members: &[usize],
) -> Vec<f64> {
    let m = challenge.num_batteries;
    let start = t.saturating_sub(4);
    let end = (t + 5).min(challenge.num_steps);
    let price = &challenge.market.day_ahead_prices;
    let outside: Vec<f64> = challenge.batteries.iter().enumerate().map(|(i, b)| {
        if members.binary_search(&i).is_ok() {
            return 0.0;
        }
        let center = (start..end).map(|k| price[k][b.node]).sum::<f64>() / (end - start) as f64;
        let width = 5.0 + center.abs() * challenge.market.params.volatility;
        let appetite = (0.5 + dir * (price[t][b.node] - center) / (2.0 * width)).clamp(0.0, 1.0);
        let rated = if dir > 0.0 { b.power_discharge_mw } else { b.power_charge_mw };
        dir * rated * (0.12 + 0.24 * appetite)
    }).collect();
    let changes: Vec<f64> = geometry.pb.chunks_exact(m)
        .map(|row| super::wide::dot_acc(-0.0, row, &outside)).collect();
    let base = &geometry.exo_flow[t];
    let fraction = base.iter().zip(&changes).zip(&challenge.network.flow_limits)
        .fold(1.0_f64, |fraction, ((&flow, &change), &limit)| {
            if change.abs() <= EPS {
                fraction
            } else {
                let remaining = (limit * (1.0 - 1e-7) - change.signum() * flow).max(0.0);
                fraction.min(remaining / change.abs())
            }
        });
    base.iter().zip(changes).map(|(&flow, change)| flow + fraction * change).collect()
}

fn fleet_power_limit(
    challenge: &Challenge, geometry: &ExactLpGeometry, t: usize, dir: f64, upper: &[f64], base: &[f64],
) -> f64 {
    let m = upper.len();
    let limits = &challenge.network.flow_limits;
    let feasible_lines = &geometry.potential_lines[t];
    let mut rows = Vec::new();
    let mut rhs = Vec::new();
    let mut range = Vec::new();
    let mut marked = vec![false; limits.len()];
    let objective = vec![1.0; m];
    let mut power = upper.to_vec();
    for _ in 0..=feasible_lines.len() {
        let mut added = false;
        for &line in feasible_lines {
            let row = &geometry.pb[line * m..(line + 1) * m];
            let limit = limits[line] * (1.0 - 1e-9);
            let flow = base[line] + dir * super::wide::dot_acc(-0.0, row, &power);
            if flow.abs() <= limit + 1e-8 {
                continue;
            }
            if marked[line] {
                return 0.0;
            }
            rows.push(row.iter().map(|&value| dir * value).collect());
            rhs.push(limit - base[line]);
            range.push(2.0 * limit);
            marked[line] = true;
            added = true;
        }
        if !added {
            return power.iter().sum();
        }
        let Some((solution, _)) = solve_bounded_lp(&rows, &rhs, &range, &objective, upper) else {
            return 0.0;
        };
        power = solution;
    }
    0.0
}

fn build_fleet_plan(
    challenge: &Challenge, geometry: &ExactLpGeometry, scen: &[Vec<Vec<f64>>], nu_prof: &[Vec<f64>],
    opts: &Opts, stride: usize, shadow: f64, capacity_weight: f64, members: &[usize], reserve: bool,
) -> Option<Plan> {
    let h = challenge.num_steps;
    let batteries = &challenge.batteries;
    let group = || members.iter().map(|&i| &batteries[i]);
    let m = members.len();
    let cap = group().map(|b| b.capacity_mwh).sum::<f64>();
    let soc_min = group().map(|b| b.soc_min_mwh).sum::<f64>();
    let soc_max = group().map(|b| b.soc_max_mwh).sum::<f64>();
    if h < 2 || cap <= EPS || soc_max - soc_min <= EPS {
        return None;
    }
    let mut charge = vec![0.0; batteries.len()];
    let mut discharge = vec![0.0; batteries.len()];
    for &i in members {
        charge[i] = batteries[i].power_charge_mw;
        discharge[i] = batteries[i].power_discharge_mw;
    }
    let p = BatParams {
        soc_min, soc_max, cap,
        deg_cap: cap / (m as f64).powf(1.0 / C::BETA_DEG),
        eta_c: group().map(|b| b.efficiency_charge * b.capacity_mwh).sum::<f64>() / cap,
        eta_d: group().map(|b| b.efficiency_discharge * b.capacity_mwh).sum::<f64>() / cap,
        p_chg: charge.iter().sum(), p_dis: discharge.iter().sum(),
    };
    let caps = if capacity_weight > 0.0 {
        let mut caps = vec![(p.p_chg, p.p_dis); h];
        for (block, limits) in caps.chunks_mut(stride).enumerate() {
            let sample = (block * stride + limits.len() / 2).min(h - 1);
            let exterior = |dir, upper: &[f64]| {
                let public = &geometry.exo_flow[sample];
                let forecast;
                let flow = if reserve {
                    forecast = regional_base_flow(challenge, geometry, sample, dir, members);
                    forecast.as_slice()
                } else {
                    public.as_slice()
                };
                fleet_power_limit(challenge, geometry, sample, dir, upper, flow)
            };
            let c = exterior(-1.0, &charge);
            let d = exterior(1.0, &discharge);
            limits.fill((p.p_chg + capacity_weight * (c - p.p_chg),
                         p.p_dis + capacity_weight * (d - p.p_dis)));
        }
        Some(caps)
    } else {
        None
    };
    let mut mean_ptdf = vec![0.0; challenge.network.num_lines];
    for (l, mean) in mean_ptdf.iter_mut().enumerate() {
        *mean = group().map(|b| b.capacity_mwh * challenge.network.ptdf[l][b.node]).sum::<f64>() / cap;
    }
    let congestion: Vec<f64> = nu_prof.iter().map(|nu| {
        shadow * opts.nu_scale * super::wide::dot_acc(-0.0, &mean_ptdf, nu)
    }).collect();
    let prices: Vec<Vec<f64>> = scen.iter().map(|path| {
        path.iter().zip(&congestion).map(|(prices, &offset)| {
            let mean = group().map(|b| prices[b.node] * b.capacity_mwh).sum::<f64>() / cap;
            (mean - offset).max(opts.plan_price_min)
        }).collect()
    }).collect();
    Some(build_plan_core(0, &p, h, 25, &prices, caps.as_deref(), opts))
}

struct FleetRegion {
    members: Vec<usize>,
    plan: Plan,
}

struct FleetModels {
    normal: Vec<FleetRegion>,
    contested: Option<(Vec<FleetRegion>, Vec<bool>)>,
}

impl FleetModels {
    fn at(&self, t: usize) -> &[FleetRegion] {
        if let Some((regions, gate)) = &self.contested {
            if gate[t] {
                return regions;
            }
        }
        &self.normal
    }
}

struct RegionalCorrection<'a> {
    region: &'a FleetRegion,
    stock: f64,
    reference: f64,
    local_slope: f64,
}

struct FleetCorrection<'a> {
    regions: Vec<RegionalCorrection<'a>>,
    slopes: Vec<f64>,
    next: usize,
    weight: f64,
    clip: f64,
}

impl<'a> FleetCorrection<'a> {
    fn new(
        regions: &'a [FleetRegion], challenge: &Challenge, state: &State,
        plans: &[Plan], weight: f64, clip: f64,
    ) -> Option<Self> {
        let next = state.time_step + 1;
        if next >= challenge.num_steps || regions.is_empty() {
            return None;
        }
        let sampled_slope = |plan: &Plan, stock: f64, span: f64| {
            let lo = (stock - span).max(plan.soc_min);
            let hi = (stock + span).min(plan.soc_max);
            (interp_v(plan, next, hi) - interp_v(plan, next, lo)) / (hi - lo).max(EPS)
        };
        let mut corrections = Vec::with_capacity(regions.len());
        let mut slopes = vec![0.0; challenge.num_batteries];
        for region in regions {
            let plan = &region.plan;
            let stock = region.members.iter().map(|&i| state.socs[i]).sum::<f64>();
            let mut local_slope = 0.0;
            let mut cap = 0.0;
            for &i in &region.members {
                let b = &challenge.batteries[i];
                local_slope += b.capacity_mwh * sampled_slope(&plans[i], state.socs[i], 0.025 * b.capacity_mwh);
                cap += b.capacity_mwh;
            }
            local_slope /= cap.max(EPS);
            let slope = (weight * (sampled_slope(plan, stock, plan.dsoc) - local_slope)).clamp(-clip, clip);
            for &i in &region.members {
                slopes[i] = slope;
            }
            corrections.push(RegionalCorrection {
                region, stock, local_slope, reference: interp_v(plan, next, stock),
            });
        }
        Some(Self { regions: corrections, slopes, next, weight, clip })
    }

    fn value(&self, challenge: &Challenge, state: &State, action: &[f64]) -> f64 {
        self.regions.iter().map(|c| {
            let after = c.region.members.iter().map(|&i| {
                apply_soc(&challenge.batteries[i], action[i], state.socs[i])
            }).sum::<f64>();
            let change = after - c.stock;
            let correction = self.weight * (interp_v(&c.region.plan, self.next, after) - c.reference
                - c.local_slope * change);
            let bound = self.clip * change.abs();
            correction.clamp(-bound, bound)
        }).sum()
    }
}

#[derive(Clone, Copy)]
struct BatParams {
    soc_min: f64,
    soc_max: f64,
    cap: f64,
    deg_cap: f64,
    eta_c: f64,
    eta_d: f64,
    p_chg: f64,
    p_dis: f64,
}

fn build_plan_core(node: usize, p: &BatParams, h: usize, g: usize, prices: &[Vec<f64>], caps_t: Option<&[(f64, f64)]>, opts: &Opts) -> Plan {
    if opts.dp_cache && h > 1 && caps_t.is_none() {
        build_plan_core_stationary(node, p, h, g, prices, opts)
    } else if opts.dp_cache && h > 1 {
        build_plan_core_cached(node, p, h, g, prices, caps_t, opts)
    } else {
        build_plan_core_uncached(node, p, h, g, prices, caps_t, opts)
    }
}

fn build_plan_core_uncached(node: usize, p: &BatParams, h: usize, g: usize, prices: &[Vec<f64>], caps_t: Option<&[(f64, f64)]>, opts: &Opts) -> Plan {
    let soc_min = p.soc_min;
    let soc_max = p.soc_max;
    let cap = p.deg_cap;
    let eta_c = p.eta_c;
    let eta_d = p.eta_d;
    let range = (soc_max - soc_min).max(EPS);
    let dsoc = range / (g as f64 - 1.0);
    let k = prices.len().max(1);
    let dt = C::DELTA_T;

    let mut v = vec![0.0f64; (h + 1) * g];
    let mut best = vec![0.0f64; k];
    let mut step_prices = vec![0.0f64; k];
    let mut cands: Vec<(f64, f64)> = Vec::with_capacity(64);
    for t in (0..h).rev() {
        for kk in 0..k { step_prices[kk] = prices[kk][t]; }
        let (p_chg, p_dis) = match caps_t {
            Some(c) => (p.p_chg.min(c[t].0).max(0.0), p.p_dis.min(c[t].1).max(0.0)),
            None => (p.p_chg, p.p_dis),
        };
        let max_charge_dsoc = eta_c * p_chg * dt;
        let max_dis_dsoc = p_dis * dt / eta_d;
        let up = ((max_charge_dsoc / dsoc).floor() as usize).max(1);
        let down = ((max_dis_dsoc / dsoc).floor() as usize).max(1);
        let next = (t + 1) * g;
        let cur = t * g;
        for gi in 0..g {
            let soc = soc_min + gi as f64 * dsoc;
            cands.clear();
            let hi = (gi + up).min(g - 1);
            for gt in (gi + 1)..=hi {
                let target = soc_min + gt as f64 * dsoc;
                let u = soc_to_action(target - soc, eta_c, eta_d);
                if -u > p_chg + EPS {
                    continue;
                }
                cands.push((u, v[next + gt]));
            }
            let lo = gi.saturating_sub(down);
            for gt in lo..gi {
                let target = soc_min + gt as f64 * dsoc;
                let u = soc_to_action(target - soc, eta_c, eta_d);
                if u > p_dis + EPS {
                    continue;
                }
                cands.push((u, v[next + gt]));
            }
            if opts.dp_exact {
                let tc = (soc + max_charge_dsoc).min(soc_max);
                if tc - soc > EPS {
                    cands.push((soc_to_action(tc - soc, eta_c, eta_d), interp_row(&v, next, g, soc_min, dsoc, tc)));
                }
                let td = (soc - max_dis_dsoc).max(soc_min);
                if soc - td > EPS {
                    cands.push((soc_to_action(td - soc, eta_c, eta_d), interp_row(&v, next, g, soc_min, dsoc, td)));
                }
            }
            for bk in best.iter_mut() {
                *bk = v[next + gi];
            }
            for &(u, cont) in &cands {
                let abs_u = u.abs();
                let cost = C::KAPPA_TX * abs_u * dt + C::KAPPA_DEG * ((abs_u * dt) / cap).powf(C::BETA_DEG);
                let rev = u * dt;
                relax(&mut best, &step_prices, rev, cost, cont);
            }
            v[cur + gi] = scen_mean(&best, opts);
        }
    }
    Plan { node, soc_min, soc_max, g, dsoc, v, h }
}

#[inline(always)]
fn relax(best: &mut [f64], prices: &[f64], rev: f64, cost: f64, cont: f64) {
    let n = best.len().min(prices.len());
    let m = n - n % 8;
    let (b8, br) = best[..n].split_at_mut(m);
    let (p8, pr) = prices[..n].split_at(m);
    for (bc, pc) in b8.chunks_exact_mut(8).zip(p8.chunks_exact(8)) {
        let bc: &mut [f64; 8] = bc.try_into().unwrap();
        let pc: &[f64; 8] = pc.try_into().unwrap();
        for j in 0..8 {
            let val = rev * pc[j] - cost + cont;
            bc[j] = if val > bc[j] { val } else { bc[j] };
        }
    }
    let m4 = br.len() - br.len() % 4;
    let (b4, br) = br.split_at_mut(m4);
    let (p4, pr) = pr.split_at(m4);
    for (bc, pc) in b4.chunks_exact_mut(4).zip(p4.chunks_exact(4)) {
        let bc: &mut [f64; 4] = bc.try_into().unwrap();
        let pc: &[f64; 4] = pc.try_into().unwrap();
        for j in 0..4 {
            let val = rev * pc[j] - cost + cont;
            bc[j] = if val > bc[j] { val } else { bc[j] };
        }
    }
    for (b, &pv) in br.iter_mut().zip(pr) {
        let val = rev * pv - cost + cont;
        *b = if val > *b { val } else { *b };
    }
}

fn build_plan_core_stationary(node: usize, p: &BatParams, h: usize, g: usize, prices: &[Vec<f64>], opts: &Opts) -> Plan {
    let soc_min = p.soc_min;
    let soc_max = p.soc_max;
    let dsoc = (soc_max - soc_min).max(EPS) / (g as f64 - 1.0);
    let k = prices.len().max(1);
    let dt = C::DELTA_T;
    let max_charge_dsoc = p.eta_c * p.p_chg * dt;
    let max_dis_dsoc = p.p_dis * dt / p.eta_d;
    let up = ((max_charge_dsoc / dsoc).floor() as usize).max(1);
    let down = ((max_dis_dsoc / dsoc).floor() as usize).max(1);
    let mut actions: Vec<(f64, f64, usize, Option<f64>)> = Vec::new();
    let mut starts = Vec::with_capacity(g + 1);
    let cost = |u: f64| {
        let abs_u = u.abs();
        C::KAPPA_TX * abs_u * dt + C::KAPPA_DEG * ((abs_u * dt) / p.deg_cap).powf(C::BETA_DEG)
    };
    for gi in 0..g {
        starts.push(actions.len());
        let soc = soc_min + gi as f64 * dsoc;
        for gt in (gi + 1)..=(gi + up).min(g - 1) {
            let target = soc_min + gt as f64 * dsoc;
            let u = soc_to_action(target - soc, p.eta_c, p.eta_d);
            if -u <= p.p_chg + EPS { actions.push((u * dt, cost(u), gt, None)); }
        }
        for gt in gi.saturating_sub(down)..gi {
            let target = soc_min + gt as f64 * dsoc;
            let u = soc_to_action(target - soc, p.eta_c, p.eta_d);
            if u <= p.p_dis + EPS { actions.push((u * dt, cost(u), gt, None)); }
        }
        if opts.dp_exact {
            for target in [(soc + max_charge_dsoc).min(soc_max), (soc - max_dis_dsoc).max(soc_min)] {
                if (target - soc).abs() > EPS {
                    let u = soc_to_action(target - soc, p.eta_c, p.eta_d);
                    let x = ((target - soc_min) / dsoc).clamp(0.0, (g - 1) as f64);
                    let g0 = x.floor() as usize;
                    actions.push((u * dt, cost(u), g0, Some(x - g0 as f64)));
                }
            }
        }
    }
    starts.push(actions.len());
    let mut v = vec![0.0; (h + 1) * g];
    let mut best = vec![0.0; k];
    let mut step_prices = vec![0.0; if k > 1 { k } else { 0 }];
    let mut acts: Vec<(f64, f64, f64)> = Vec::new();
    let mut cidx: Vec<(usize, usize, f64, bool)> = Vec::new();
    let mut sp: Vec<usize> = Vec::with_capacity(g + 1);
    if k > 1 {
        for gi in 0..g {
            sp.push(acts.len());
            for &(rev, cost, gt, frac) in &actions[starts[gi]..starts[gi + 1]] {
                acts.push((rev, cost, 0.0));
                cidx.push(match frac {
                    None => (gt, gt, 0.0, false),
                    Some(f) => (gt, (gt + 1).min(g - 1), f, true),
                });
            }
            while (acts.len() - sp[gi]) % 4 != 0 {
                acts.push((0.0, f64::INFINITY, 0.0));
                cidx.push((gi, gi, 0.0, false));
            }
        }
        sp.push(acts.len());
    }
    for t in (0..h).rev() {
        if k > 1 { for kk in 0..k { step_prices[kk] = prices[kk][t]; } }
        let next = (t + 1) * g;
        if k > 1 {
            let (vcur, vnext) = v.split_at_mut(next);
            let vn = &vnext[..g];
            let vrow = &mut vcur[t * g..t * g + g];
            let gl = g - 1;
            for gi in 0..g {
                best.fill(vn[gi]);
                let (s0, e0) = (sp[gi], sp[gi + 1]);
                for (a, ci) in acts[s0..e0].chunks_exact_mut(4).zip(cidx[s0..e0].chunks_exact(4)) {
                    for q in 0..4 {
                        let (gt, gt2, f, has) = ci[q];
                        let (x0, x1) = unsafe { (*vn.get_unchecked(gt.min(gl)), *vn.get_unchecked(gt2.min(gl))) };
                        let c1 = x0 * (1.0 - f) + x1 * f;
                        a[q].2 = if has { c1 } else { x0 };
                    }
                }
                super::wide::relax_multi(&mut best, &step_prices, &acts[s0..e0]);
                vrow[gi] = scen_mean(&best, opts);
            }
            continue;
        }
        for gi in 0..g {
            best.fill(v[next + gi]);
            for &(rev, cost, gt, frac) in &actions[starts[gi]..starts[gi + 1]] {
                let cont = match frac {
                    None => v[next + gt],
                    Some(f) => v[next + gt] * (1.0 - f) + v[next + (gt + 1).min(g - 1)] * f,
                };
                if k == 1 {
                    let val = rev * prices[0][t] - cost + cont;
                    if val > best[0] { best[0] = val; }
                } else {
                    relax(&mut best, &step_prices, rev, cost, cont);
                }
            }
            v[t * g + gi] = scen_mean(&best, opts);
        }
    }
    Plan { node, soc_min, soc_max, g, dsoc, v, h }
}

fn build_plan_core_cached(node: usize, p: &BatParams, h: usize, g: usize, prices: &[Vec<f64>], caps_t: Option<&[(f64, f64)]>, opts: &Opts) -> Plan {
    let soc_min = p.soc_min;
    let soc_max = p.soc_max;
    let cap = p.deg_cap;
    let eta_c = p.eta_c;
    let eta_d = p.eta_d;
    let range = (soc_max - soc_min).max(EPS);
    let dsoc = range / (g as f64 - 1.0);
    let k = prices.len().max(1);
    let dt = C::DELTA_T;

    let mut v = vec![0.0f64; (h + 1) * g];
    let mut best = vec![0.0f64; k];
    let mut step_prices = vec![0.0f64; k];
    let transition = |u: f64| {
        let abs_u = u.abs();
        C::KAPPA_TX * abs_u * dt + C::KAPPA_DEG * ((abs_u * dt) / cap).powf(C::BETA_DEG)
    };
    let (cache_charge, cache_discharge) = match caps_t {
        Some(c) => c.iter().take(h).fold((0.0f64, 0.0f64), |(a,b), &(x,y)|
            (a.max(p.p_chg.min(x).max(0.0)), b.max(p.p_dis.min(y).max(0.0)))),
        None => (p.p_chg, p.p_dis),
    };
    let cache_up = ((eta_c * cache_charge * dt / dsoc).floor() as usize).max(1);
    let cache_down = ((cache_discharge * dt / eta_d / dsoc).floor() as usize).max(1);
    let mut row_start = Vec::with_capacity(g + 1);
    let mut row_lo = Vec::with_capacity(g);
    let mut transitions: Vec<(f64, f64)> = Vec::new();
    for gi in 0..g {
        let lo = gi.saturating_sub(cache_down);
        let hi = (gi + cache_up).min(g - 1);
        row_start.push(transitions.len());
        row_lo.push(lo);
        let soc = soc_min + gi as f64 * dsoc;
        for gt in lo..=hi {
            let target = soc_min + gt as f64 * dsoc;
            let u = soc_to_action(target - soc, eta_c, eta_d);
            transitions.push((u, transition(u)));
        }
    }
    row_start.push(transitions.len());
    let mut cands: Vec<(f64, f64, f64)> = Vec::with_capacity(64);
    for t in (0..h).rev() {
        for kk in 0..k { step_prices[kk] = prices[kk][t]; }
        let (p_chg, p_dis) = match caps_t {
            Some(c) => (p.p_chg.min(c[t].0).max(0.0), p.p_dis.min(c[t].1).max(0.0)),
            None => (p.p_chg, p.p_dis),
        };
        let max_charge_dsoc = eta_c * p_chg * dt;
        let max_dis_dsoc = p_dis * dt / eta_d;
        let up = ((max_charge_dsoc / dsoc).floor() as usize).max(1);
        let down = ((max_dis_dsoc / dsoc).floor() as usize).max(1);
        let next = (t + 1) * g;
        let cur = t * g;
        for gi in 0..g {
            let soc = soc_min + gi as f64 * dsoc;
            cands.clear();
            let hi = (gi + up).min(g - 1);
            for gt in (gi + 1)..=hi {
                let (u, cost) = transitions[row_start[gi] + gt - row_lo[gi]];
                if -u > p_chg + EPS {
                    continue;
                }
                cands.push((u, v[next + gt], cost));
            }
            let lo = gi.saturating_sub(down);
            for gt in lo..gi {
                let (u, cost) = transitions[row_start[gi] + gt - row_lo[gi]];
                if u > p_dis + EPS {
                    continue;
                }
                cands.push((u, v[next + gt], cost));
            }
            if opts.dp_exact {
                let tc = (soc + max_charge_dsoc).min(soc_max);
                if tc - soc > EPS {
                    let u = soc_to_action(tc - soc, eta_c, eta_d);
                    cands.push((u, interp_row(&v, next, g, soc_min, dsoc, tc), transition(u)));
                }
                let td = (soc - max_dis_dsoc).max(soc_min);
                if soc - td > EPS {
                    let u = soc_to_action(td - soc, eta_c, eta_d);
                    cands.push((u, interp_row(&v, next, g, soc_min, dsoc, td), transition(u)));
                }
            }
            for bk in best.iter_mut() {
                *bk = v[next + gi];
            }
            for &(u, cont, cost) in &cands {
                let rev = u * dt;
                relax(&mut best, &step_prices, rev, cost, cont);
            }
            v[cur + gi] = scen_mean(&best, opts);
        }
    }
    Plan { node, soc_min, soc_max, g, dsoc, v, h }
}

#[inline]
fn interp_v(plan: &Plan, t: usize, soc: f64) -> f64 {
    if t >= plan.h {
        return 0.0;
    }
    let x = ((soc - plan.soc_min) / plan.dsoc).clamp(0.0, (plan.g - 1) as f64);
    let g0 = x.floor() as usize;
    let g1 = (g0 + 1).min(plan.g - 1);
    let frac = x - g0 as f64;
    let base = t * plan.g;
    plan.v[base + g0] * (1.0 - frac) + plan.v[base + g1] * frac
}

#[inline]
fn v_slope(plan: &Plan, t: usize, soc: f64) -> f64 {
    if t + 1 > plan.h {
        return 0.0;
    }
    let x = ((soc - plan.soc_min) / plan.dsoc).clamp(0.0, (plan.g - 1) as f64);
    let g0 = (x.floor() as usize).min(plan.g - 2);
    let base = (t + 1) * plan.g;
    ((plan.v[base + g0 + 1] - plan.v[base + g0]) / plan.dsoc).max(0.0)
}

#[inline]
fn action_value(challenge: &Challenge, state: &State, plans: &[Plan], action: &[f64]) -> f64 {
    let t = state.time_step;
    let mut tot = 0.0;
    for (i, b) in challenge.batteries.iter().enumerate() {
        let plan = &plans[i];
        let u = action[i];
        let dsoc_c = b.efficiency_charge * (-u).max(0.0) * C::DELTA_T;
        let dsoc_d = u.max(0.0) * C::DELTA_T / b.efficiency_discharge;
        let soc_next =
            (state.socs[i] + dsoc_c - dsoc_d).clamp(plan.soc_min, plan.soc_max);
        tot += step_profit(u, state.rt_prices[plan.node], b.capacity_mwh)
            + interp_v(plan, t + 1, soc_next);
    }
    tot
}

fn lp_dispatch(
    challenge: &Challenge,
    state: &State,
    plans: &[Plan],
    iters: usize,
    step0: f64,
    base_action: &[f64],
    opts: &Opts,
    nu0: Option<&[f64]>,
    planning: bool,
) -> (Vec<f64>, Vec<f64>) {
    lp_dispatch_inventory(challenge, state, plans, iters, step0, base_action, opts, nu0, planning, None)
}

fn lp_dispatch_inventory(
    challenge: &Challenge, state: &State, plans: &[Plan], iters: usize, step0: f64,
    base_action: &[f64], opts: &Opts, nu0: Option<&[f64]>, planning: bool,
    fleet: Option<&FleetCorrection<'_>>,
) -> (Vec<f64>, Vec<f64>) {
    let t = state.time_step;
    let m = challenge.num_batteries;
    let l = challenge.network.num_lines;
    let net = &challenge.network;
    let dt = C::DELTA_T;
    let tx = C::KAPPA_TX;
    let value = |action: &[f64]| {
        let value = action_value(challenge, state, plans, action);
        fleet.map_or(value, |correction| value + correction.value(challenge, state, action))
    };

    let exact = match opts.lp_exact { 1 => !planning, 2 => true, 3 => planning, _ => false };
    if exact {
        let live_override = !planning && opts.live_lp_seg > 0;
        let segments = if live_override { opts.live_lp_seg } else { opts.lp_seg };
        if let Some((u, nu)) = lp_exact_dispatch_cached(
            challenge, state, plans, segments, opts.exact_lp_geometry.as_ref(),
            opts.lp_exact == 2 && iters == 40 && step0 == 30.0,
            live_override, live_override && opts.live_lp_knots, None, fleet,
        ) {
            let base_val = value(base_action);
            let act = if is_flow_feasible(challenge, state, &u) {
                Some(u)
            } else {
                let av: Vec<f64> = (0..m).map(|i| u[i].abs()).collect();
                enforce_flow_feasibility(challenge, state, u, &av, opts.refill).ok()
            };
            return match act {
                Some(a) if value(&a) > base_val => (a, nu),
                _ => (base_action.to_vec(), nu),
            };
        }
    }

    let exo_inj = {
        let mut inj = vec![0.0; net.num_nodes];
        for i in 0..net.num_nodes {
            if i != net.slack_bus { inj[i] = state.exogenous_injections[i]; }
        }
        let mut sum = 0.0;
        for i in 0..net.num_nodes {
            if i != net.slack_bus { sum += inj[i]; }
        }
        inj[net.slack_bus] = -sum;
        inj
    };
    let exo_flow: Vec<f64> = (0..l)
        .map(|ln| (0..net.num_nodes).map(|k| net.ptdf[ln][k] * exo_inj[k]).sum::<f64>())
        .collect();

    let mut a_dis = vec![0.0; m];
    let mut a_chg = vec![0.0; m];
    let mut node = vec![0usize; m];
    let mut lo = vec![0.0; m];
    let mut hi = vec![0.0; m];
    for (i, b) in challenge.batteries.iter().enumerate() {
        let fleet_slope = fleet.map_or(0.0, |correction| correction.slopes[i]);
        node[i] = b.node;
        let (min_b, max_b) = state.action_bounds[i];
        lo[i] = min_b;
        hi[i] = max_b;
        let rt = state.rt_prices[b.node];
        let (w_dis, w_chg) = if opts.lp_secant {
            let plan = &plans[i];
            let soc = state.socs[i];
            let d_dis = (max_b * dt / b.efficiency_discharge).min(soc - plan.soc_min);
            let d_chg = (b.efficiency_charge * (-min_b) * dt).min(plan.soc_max - soc);
            let v0 = interp_v(plan, t + 1, soc);
            let wd = if d_dis > EPS { (v0 - interp_v(plan, t + 1, soc - d_dis)) / d_dis } else { v_slope(plan, t, soc) };
            let wc = if d_chg > EPS { (interp_v(plan, t + 1, soc + d_chg) - v0) / d_chg } else { v_slope(plan, t, soc) };
            (wd.max(0.0), wc.max(0.0))
        } else {
            let w = v_slope(&plans[i], t, state.socs[i]);
            (w, w)
        };
        a_dis[i] = dt * (rt - tx - (w_dis + fleet_slope) / b.efficiency_discharge);
        a_chg[i] = dt * ((w_chg + fleet_slope) * b.efficiency_charge - rt - tx);
    }

    let denom: Vec<f64> = (0..l)
        .map(|ln| {
            if opts.lp_norm {
                (0..m).map(|i| net.ptdf[ln][node[i]].abs() * hi[i].max(-lo[i])).sum::<f64>()
            } else {
                net.flow_limits[ln].max(EPS)
            }
        })
        .collect();
    let mut nu = match nu0 {
        Some(n) if opts.nu_warm && n.len() == l => n.to_vec(),
        _ => vec![0.0f64; l],
    };
    let mut best_action = base_action.to_vec();
    let mut best_val = value(base_action);
    let mut nu_sum = vec![0.0f64; l];
    let mut n_it = 0usize;

    let mut u = vec![0.0f64; m];
    let mut av = vec![0.0f64; m];
    let mut flow = exo_flow.clone();
    let ptdf_b: Vec<Vec<f64>> = (0..m).map(|i| (0..l).map(|ln| net.ptdf[ln][node[i]]).collect()).collect();
    for it in 0..iters {
        let mut changed = it == 0 || !opts.lp_repeat_cache;
        for i in 0..m {
            let sh: f64 = nu[..l].iter().zip(&ptdf_b[i][..l]).map(|(&n, &p)| n * p).sum();
            let ad = a_dis[i] - sh;
            let ac = a_chg[i] + sh;
            let (next_u, next_av) = if ad > 0.0 && ad >= ac {
                (hi[i], (a_dis[i] * hi[i]).max(0.0))
            } else if ac > 0.0 {
                (lo[i], (a_chg[i] * (-lo[i])).max(0.0))
            } else { (0.0, 0.0) };
            changed |= u[i].to_bits() != next_u.to_bits() || av[i].to_bits() != next_av.to_bits();
            u[i] = next_u;
            av[i] = next_av;
        }
        if changed {
        if let Ok(feas) = enforce_flow_feasibility(challenge, state, u.clone(), &av, opts.refill) {
            let val = value(&feas);
            if val > best_val {
                best_val = val;
                best_action = feas;
            }
        }
        flow.clone_from(&exo_flow);
        for i in 0..m {
            if u[i] == 0.0 { continue; }
            let ui = u[i];
            for (f, &p) in flow[..l].iter_mut().zip(&ptdf_b[i][..l]) { *f += p * ui; }
        }
        }
        let step = match opts.lp_sched {
            1 => step0,
            2 => step0 / (1.0 + it as f64).sqrt(),
            _ => step0 / (1.0 + it as f64),
        };
        let mut maxviol = 0.0f64;
        for ln in 0..l {
            let lim = net.flow_limits[ln];
            let over = flow[ln] - flow[ln].clamp(-lim, lim);
            let rel = over.abs() / lim.max(EPS);
            if rel > maxviol { maxviol = rel; }
            if denom[ln] > EPS {
                nu[ln] += step * over / denom[ln];
            }
        }
        if opts.nu_avg { for ln in 0..l { nu_sum[ln] += nu[ln]; } }
        n_it += 1;
        if maxviol < 1e-6 { break; }
    }
    if opts.nu_avg && n_it > 0 {
        for ln in 0..l { nu[ln] = nu_sum[ln] / n_it as f64; }
    }
    (best_action, nu)
}

#[inline(always)]
fn row_sub(row: &mut [f64], prow: &[f64], f: f64) {
    let n = row.len().min(prow.len());
    let m = n - n % 8;
    let (r8, rr) = row[..n].split_at_mut(m);
    let (p8, pr) = prow[..n].split_at(m);
    for (rc, pc) in r8.chunks_exact_mut(8).zip(p8.chunks_exact(8)) {
        let rc: &mut [f64; 8] = rc.try_into().unwrap();
        let pc: &[f64; 8] = pc.try_into().unwrap();
        for j in 0..8 { rc[j] -= f * pc[j]; }
    }
    for (r, &pv) in rr.iter_mut().zip(pr) { *r -= f * pv; }
}

fn solve_bounded_lp(a: &[Vec<f64>], b: &[f64], sb: &[f64], c: &[f64], ub: &[f64]) -> Option<(Vec<f64>, Vec<f64>)> {
    const TOL: f64 = 1e-9;
    const PIV: f64 = 1e-10;
    let r = a.len();
    let n = c.len();
    if r == 0 {
        let x = (0..n).map(|j| if ub[j] > 0.0 && c[j] > TOL { ub[j] } else { 0.0 }).collect();
        return Some((x, Vec::new()));
    }
    let nc = n + r;
    let mut t = vec![0.0f64; r * nc];
    for i in 0..r {
        t[i * nc..i * nc + n].copy_from_slice(&a[i][..n]);
        t[i * nc + n + i] = 1.0;
    }
    let mut d: Vec<f64> = (0..nc).map(|j| if j < n { c[j] } else { 0.0 }).collect();
    let ubx: Vec<f64> = (0..nc).map(|j| if j < n { ub[j] } else { sb[j - n] }).collect();
    let mut xb: Vec<f64> = b.to_vec();
    for i in 0..r {
        if xb[i] < -TOL || xb[i] > sb[i] + TOL {
            return None;
        }
    }
    let mut basis: Vec<usize> = (0..r).map(|i| n + i).collect();
    let mut is_basic = vec![false; nc];
    for i in 0..r {
        is_basic[n + i] = true;
    }
    let mut at_upper = vec![false; nc];
    let max_iter = 60 * (nc + 1) + 200;
    let mut prow_buf: Vec<f64> = Vec::with_capacity(nc);
    let mut col_buf: Vec<f64> = Vec::with_capacity(r);
    let mut nz_i: Vec<usize> = Vec::new();
    let mut nz_f: Vec<f64> = Vec::new();
    let mut degenerate = 0usize;
    let mut bland = false;
    let mut converged = false;
    for _ in 0..max_iter {
        let mut enter: Option<usize> = None;
        if bland {
            for j in 0..nc {
                if is_basic[j] || ubx[j] <= 0.0 {
                    continue;
                }
                let gain = if at_upper[j] { -d[j] } else { d[j] };
                if gain > TOL {
                    enter = Some(j);
                    break;
                }
            }
        } else {
            let mut best = TOL;
            let mut ent = usize::MAX;
            let (ib, ub_, au, dd) = (&is_basic[..nc], &ubx[..nc], &at_upper[..nc], &d[..nc]);
            let m8 = nc - nc % 8;
            let mut j0 = 0;
            unsafe {
                while j0 < m8 {
                    for q in 0..8 {
                        let j = j0 + q;
                        let dj = *dd.get_unchecked(j);
                        let nd = -dj;
                        let gain = if *au.get_unchecked(j) { nd } else { dj };
                        let take = !(*ib.get_unchecked(j) | (*ub_.get_unchecked(j) <= 0.0)) & (gain > best);
                        ent = if take { j } else { ent };
                        best = if take { gain } else { best };
                    }
                    j0 += 8;
                }
            }
            for j in m8..nc {
                let nd = -dd[j];
                let gain = if au[j] { nd } else { dd[j] };
                let take = !(ib[j] | (ub_[j] <= 0.0)) & (gain > best);
                ent = if take { j } else { ent };
                best = if take { gain } else { best };
            }
            if ent != usize::MAX { enter = Some(ent); }
        }
        let Some(j) = enter else {
            converged = true;
            break;
        };
        let dir = if at_upper[j] { -1.0 } else { 1.0 };
        let mut theta = ubx[j];
        let mut leave: Option<(usize, bool)> = None;
        if !bland {
            let (xs, bs) = (&xb[..r], &basis[..r]);
            let mut li = usize::MAX;
            let mut lup = false;
            for i in 0..r {
                let (tij, ubb) = unsafe { (*t.get_unchecked(i * nc + j), *ubx.get_unchecked(bs[i])) };
                let alpha = tij * dir;
                let x = xs[i];
                let thp = (x / alpha).max(0.0);
                let thn = ((ubb - x) / (-alpha)).max(0.0);
                let pos = alpha > PIV;
                let neg = alpha < -PIV;
                let th = super::wide::sel(pos, thp, thn);
                let take = (pos | neg) & (th < theta);
                theta = super::wide::sel(take, th, theta);
                li = if take { i } else { li };
                lup = if take { neg } else { lup };
            }
            if li != usize::MAX {
                leave = Some((li, lup));
            }
        } else {
        for i in 0..r {
            let alpha = t[i * nc + j] * dir;
            if alpha > PIV {
                let th = (xb[i] / alpha).max(0.0);
                if th < theta || (bland && th == theta && leave.map_or(false, |(li, _)| basis[i] < basis[li])) {
                    theta = th;
                    leave = Some((i, false));
                }
            } else if alpha < -PIV {
                let th = ((ubx[basis[i]] - xb[i]) / (-alpha)).max(0.0);
                if th < theta || (bland && th == theta && leave.map_or(false, |(li, _)| basis[i] < basis[li])) {
                    theta = th;
                    leave = Some((i, true));
                }
            }
        }
        }
        if theta <= 1e-13 {
            degenerate += 1;
            if degenerate > 30 {
                bland = true;
            }
        } else {
            degenerate = 0;
        }
        for (i, x) in xb[..r].iter_mut().enumerate() {
            *x -= unsafe { *t.get_unchecked(i * nc + j) } * dir * theta;
        }
        match leave {
            None => {
                at_upper[j] = !at_upper[j];
            }
            Some((rr, up)) => {
                let p = t[rr * nc + j];
                let inv = 1.0 / p;
                super::wide::scale(&mut t[rr * nc..rr * nc + nc], inv);
                prow_buf.clear();
                prow_buf.extend_from_slice(&t[rr * nc..rr * nc + nc]);
                col_buf.clear();
                col_buf.resize(r, 0.0);
                for (i, cv) in col_buf.iter_mut().enumerate() {
                    let v = unsafe { *t.get_unchecked(i * nc + j) };
                    *cv = if i == rr { 0.0 } else { v };
                }
                super::wide::nonzeros(&col_buf, &mut nz_i, &mut nz_f);
                super::wide::rows_sub(&mut t, nc, &nz_i, &nz_f, &prow_buf);
                let f = d[j];
                if f != 0.0 { row_sub(&mut d, &prow_buf, f); }
                let old = basis[rr];
                xb[rr] = (if at_upper[j] { ubx[j] } else { 0.0 }) + dir * theta;
                is_basic[old] = false;
                at_upper[old] = up;
                is_basic[j] = true;
                at_upper[j] = false;
                basis[rr] = j;
            }
        }
    }
    if !converged {
        return None;
    }
    let mut x = vec![0.0f64; nc];
    for j in 0..nc {
        if !is_basic[j] && at_upper[j] {
            x[j] = ubx[j];
        }
    }
    for i in 0..r {
        x[basis[i]] = xb[i].clamp(0.0, ubx[basis[i]]);
    }
    let y: Vec<f64> = (0..r).map(|i| -d[n + i]).collect();
    x.truncate(n);
    Some((x, y))
}

type FixedColumns = [(f64, f64); 2];

#[inline]
fn fixed_battery_columns(b: &Battery, plan: &Plan, state: &State, i: usize) -> FixedColumns {
    let (lo, hi) = state.action_bounds[i];
    let soc = state.socs[i];
    let rt = state.rt_prices[b.node];
    let dt = C::DELTA_T;
    let deg = |u: f64| C::KAPPA_DEG * ((u * dt) / b.capacity_mwh).powf(C::BETA_DEG);
    let v_prev = interp_v(plan, state.time_step + 1, soc);
    [(1.0f64, hi), (-1.0f64, -lo)].map(|(sgn, du)| {
        if du <= EPS {
            return (du, 0.0);
        }
        let ua = 0.0 * du;
        let ubound = 1.0 * du;
        let soc_b = if sgn > 0.0 { soc - ubound * dt / b.efficiency_discharge }
            else { soc + ubound * b.efficiency_charge * dt };
        let v_b = interp_v(plan, state.time_step + 1, soc_b.clamp(plan.soc_min, plan.soc_max));
        let rev = sgn * rt * dt * du - C::KAPPA_TX * dt * du - (deg(ubound) - deg(ua));
        (du, (rev + v_b - v_prev) / du)
    })
}

fn lp_exact_dispatch(
    challenge: &Challenge, state: &State, plans: &[Plan], seg: usize,
    geometry: Option<&ExactLpGeometry>, fixed_single_segment: bool,
    live_override: bool, live_knots: bool,
) -> Option<(Vec<f64>, Vec<f64>)> {
    lp_exact_dispatch_cached(challenge, state, plans, seg, geometry, fixed_single_segment,
                             live_override, live_knots, None, None)
}

fn lp_exact_dispatch_cached(
    challenge: &Challenge, state: &State, plans: &[Plan], seg: usize,
    geometry: Option<&ExactLpGeometry>, fixed_single_segment: bool,
    live_override: bool, live_knots: bool, columns: Option<&[FixedColumns]>,
    fleet: Option<&FleetCorrection<'_>>,
) -> Option<(Vec<f64>, Vec<f64>)> {
    let t = state.time_step;
    let m = challenge.num_batteries;
    let net = &challenge.network;
    let l = net.num_lines;
    let dt = C::DELTA_T;
    let tx = C::KAPPA_TX;
    let geometry = geometry.filter(|cache| {
        t < challenge.num_steps
            && cache.nodes.len() == m
            && cache.pb.len() == l * m
            && cache.nodes.iter().zip(&challenge.batteries)
                .all(|(&node, battery)| node == battery.node)
            && cache.exogenous_injections.get(t).map_or(false, |input| {
                input.len() == state.exogenous_injections.len()
                    && input.iter().zip(&state.exogenous_injections)
                        .all(|(&a, &b)| a.to_bits() == b.to_bits())
            })
            && cache.exo_flow.get(t).map_or(false, |flow| flow.len() == l)
    });
    let use_fixed_columns = fixed_single_segment
        && seg == 1
        && m == 20
        && challenge.num_steps == 96
        && challenge.batteries.len() == 20
        && geometry.is_some();
    let s_per = seg.max(1);
    let mut use_screened_lines = use_fixed_columns || (live_override && geometry.is_some());
    let column_capacity = if use_fixed_columns { 0 } else { 2 * s_per * m };
    let mut fixed_col_b = [0usize; 40];
    let mut fixed_col_sgn = [0.0f64; 40];
    let mut fixed_ub = [0.0f64; 40];
    let mut fixed_c = [0.0f64; 40];
    let mut fixed_len = 0usize;
    let mut col_b: Vec<usize> = Vec::with_capacity(column_capacity);
    let mut col_sgn: Vec<f64> = Vec::with_capacity(column_capacity);
    let mut ub: Vec<f64> = Vec::with_capacity(column_capacity);
    let mut c: Vec<f64> = Vec::with_capacity(column_capacity);
    let mut knots = Vec::new();
    let mut curves: Vec<(f64, f64)> = Vec::new();
    for (i, b) in challenge.batteries.iter().enumerate() {
        let fleet_slope = fleet.map_or(0.0, |correction| correction.slopes[i]);
        let plan = &plans[i];
        let (lo, hi) = state.action_bounds[i];
        if use_screened_lines {
            use_screened_lines = lo.is_finite() && hi.is_finite() && lo <= hi
                && b.power_charge_mw.is_finite() && b.power_charge_mw >= 0.0
                && b.power_discharge_mw.is_finite() && b.power_discharge_mw >= 0.0
                && lo >= -b.power_charge_mw && hi <= b.power_discharge_mw;
        }
        if use_fixed_columns {
            let cols = columns.map_or_else(|| fixed_battery_columns(b, plan, state, i), |all| all[i]);
            for (sgn, (bound, slope)) in [1.0, -1.0].into_iter().zip(cols) {
                if bound <= EPS {
                    continue;
                }
                fixed_col_b[fixed_len] = i;
                fixed_col_sgn[fixed_len] = sgn;
                fixed_ub[fixed_len] = bound;
                fixed_c[fixed_len] = if fleet_slope == 0.0 { slope } else if sgn > 0.0 {
                    slope - fleet_slope * dt / b.efficiency_discharge
                } else {
                    slope + fleet_slope * dt * b.efficiency_charge
                };
                fixed_len += 1;
            }
            continue;
        }
        let rt = state.rt_prices[b.node];
        let soc = state.socs[i];
        let cap = b.capacity_mwh;
        if seg == 0 {
            let w = v_slope(plan, t, soc) + fleet_slope;
            if hi > EPS {
                col_b.push(i); col_sgn.push(1.0); ub.push(hi);
                c.push(dt * (rt - tx - w / b.efficiency_discharge));
            }
            if -lo > EPS {
                col_b.push(i); col_sgn.push(-1.0); ub.push(-lo);
                c.push(dt * (w * b.efficiency_charge - rt - tx));
            }
            continue;
        }
        let deg = |u: f64| C::KAPPA_DEG * ((u * dt) / cap).powf(C::BETA_DEG);
        for (sgn, bound) in [(1.0f64, hi), (-1.0f64, -lo)] {
            if bound <= EPS {
                continue;
            }
            let du = bound / s_per as f64;
            let mut v_prev = interp_v(plan, t + 1, soc);
            let rt = if fleet_slope == 0.0 { rt } else if sgn > 0.0 {
                rt - fleet_slope / b.efficiency_discharge
            } else {
                rt - fleet_slope * b.efficiency_charge
            };
            if live_knots {
                let signed_energy = if sgn > 0.0 { dt / b.efficiency_discharge } else { -dt * b.efficiency_charge };
                knots.clear();
                if t + 1 < plan.h && s_per > 1 {
                    let row = &plan.v[(t + 1) * plan.g..(t + 2) * plan.g];
                    let endpoint = soc - signed_energy * bound;
                    let from = ((soc.min(endpoint) - plan.soc_min) / plan.dsoc).floor() as usize;
                    let to = ((soc.max(endpoint) - plan.soc_min) / plan.dsoc).ceil() as usize;
                    for k in (from + 1)..to.min(plan.g - 1) {
                        let u = (soc - (plan.soc_min + k as f64 * plan.dsoc)) / signed_energy;
                        if u > EPS && u < bound - EPS {
                            let bend = (2.0 * row[k] - row[k - 1] - row[k + 1]).abs();
                            knots.push((u, bend));
                        }
                    }
                    knots.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.total_cmp(&b.0)));
                    knots.truncate(s_per - 1);
                    knots.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
                }
                knots.push((bound, 0.0));
                curves.clear();
                let mut previous = 0.0;
                for &(u, _) in &knots {
                    let v = interp_v(plan, t + 1, soc - signed_energy * u);
                    let width = u - previous;
                    let gain = sgn * rt * dt * width - tx * dt * width - (deg(u) - deg(previous)) + v - v_prev;
                    // Pool increasing slopes so independent LP columns cannot
                    // consume a later, higher-slope segment before an earlier one.
                    let mut segment = (width, gain);
                    while let Some(&(width, gain)) = curves.last() {
                        if gain / width >= segment.1 / segment.0 {
                            break;
                        }
                        curves.pop();
                        segment.0 += width;
                        segment.1 += gain;
                    }
                    curves.push(segment);
                    previous = u;
                    v_prev = v;
                }
                for &(width, gain) in &curves {
                    col_b.push(i);
                    col_sgn.push(sgn);
                    ub.push(width);
                    c.push(gain / width);
                }
                continue;
            }
            let mut slopes: Vec<f64> = Vec::with_capacity(s_per);
            for s in 0..s_per {
                let ua = s as f64 * du;
                let ubound = (s + 1) as f64 * du;
                let soc_b = if sgn > 0.0 { soc - ubound * dt / b.efficiency_discharge } else { soc + ubound * b.efficiency_charge * dt };
                let v_b = interp_v(plan, t + 1, soc_b.clamp(plan.soc_min, plan.soc_max));
                let rev = sgn * rt * dt * du - tx * dt * du - (deg(ubound) - deg(ua));
                slopes.push((rev + v_b - v_prev) / du);
                v_prev = v_b;
            }
            slopes.sort_unstable_by(|a, b2| b2.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
            for sl in slopes {
                col_b.push(i); col_sgn.push(sgn); ub.push(du); c.push(sl);
            }
        }
    }
    let (col_b, col_sgn, ub, c): (&[usize], &[f64], &[f64], &[f64]) =
        if use_fixed_columns {
            (
                &fixed_col_b[..fixed_len],
                &fixed_col_sgn[..fixed_len],
                &fixed_ub[..fixed_len],
                &fixed_c[..fixed_len],
            )
        } else {
            (&col_b, &col_sgn, &ub, &c)
        };
    let n = c.len();
    let exo_flow_owned: Vec<f64>;
    let exo_flow: &[f64] = if let Some(cache) = geometry {
        &cache.exo_flow[t]
    } else {
        exo_flow_owned = {
            let mut inj = vec![0.0; net.num_nodes];
            let mut sum = 0.0;
            for k in 0..net.num_nodes {
                if k != net.slack_bus { inj[k] = state.exogenous_injections[k]; sum += inj[k]; }
            }
            inj[net.slack_bus] = -sum;
            (0..l).map(|ln| super::wide::dot_acc(-0.0, &net.ptdf[ln][..net.num_nodes], &inj[..net.num_nodes])).collect()
        };
        &exo_flow_owned
    };
    const SHRINK: f64 = 1e-9;
    let mut rows: Vec<usize> = Vec::new();
    let mut in_rows = vec![false; l];
    let mut u = vec![0.0f64; m];
    let mut nu = vec![0.0f64; l];
    let mut a: Vec<Vec<f64>> = Vec::new();
    let mut b: Vec<f64> = Vec::new();
    let mut sb: Vec<f64> = Vec::new();
    let pb_owned: Vec<f64>;
    let pb: &[f64] = if let Some(cache) = geometry {
        &cache.pb
    } else {
        let mut pb = vec![0.0f64; l * m];
        let nodes: Vec<usize> = challenge.batteries.iter().map(|bt| bt.node).collect();
        for ln in 0..l {
            super::wide::gather::<false>(&mut pb[ln * m..ln * m + m], &net.ptdf[ln], &nodes, &[]);
        }
        pb_owned = pb;
        &pb_owned
    };
    let screened_lines = if use_screened_lines {
        geometry.and_then(|cache| cache.potential_lines.get(t))
            .map(|lines| lines.as_slice())
    } else {
        None
    };
    let scan_len = screened_lines.map_or(l, |lines| lines.len());
    for _round in 0..(l + 1) {
        let (x, y) = solve_bounded_lp(&a, &b, &sb, c, ub)?;
        for i in 0..m { u[i] = 0.0; }
        super::wide::scatter_add(&mut u[..m], &col_b[..n], &col_sgn[..n], &x[..n]);
        for i in 0..m {
            let (lo, hi) = state.action_bounds[i];
            u[i] = u[i].clamp(lo, hi);
        }
        for ln in 0..l { nu[ln] = 0.0; }
        for (k, &ln) in rows.iter().enumerate() { nu[ln] = y[k]; }
        let mut added = false;
        for index in 0..scan_len {
            let ln = screened_lines.map_or(index, |lines| lines[index]);
            if in_rows[ln] { continue; }
            let prow = &pb[ln * m..ln * m + m];
            let f = super::wide::dot_acc(exo_flow[ln], prow, &u[..m]);
            let lim = net.flow_limits[ln];
            if f.abs() > lim * (1.0 - 0.5 * SHRINK) {
                rows.push(ln);
                let mut arow = vec![0.0f64; n];
                super::wide::gather::<true>(&mut arow, prow, &col_b[..n], &col_sgn[..n]);
                a.push(arow);
                b.push(net.flow_limits[ln] * (1.0 - SHRINK) - exo_flow[ln]);
                sb.push(2.0 * net.flow_limits[ln] * (1.0 - SHRINK));
                in_rows[ln] = true;
                added = true;
            }
        }
        if !added {
            return Some((u, nu));
        }
    }
    None
}

fn decide_lp(
    challenge: &Challenge,
    state: &State,
    plans: &[Plan],
    iters: usize,
    step0: f64,
    base_action: &[f64],
    opts: &Opts,
    nu_carry: &std::cell::RefCell<Vec<f64>>,
    fleet: Option<&FleetCorrection<'_>>,
) -> Result<Vec<f64>> {
    let (action, nu) = {
        let prev = nu_carry.borrow();
        lp_dispatch_inventory(challenge, state, plans, iters, step0, base_action, opts, Some(&prev), false, fleet)
    };
    *nu_carry.borrow_mut() = nu;
    Ok(action)
}

fn calc_bounds(b: &Battery, soc: f64) -> (f64, f64) {
    let dt = C::DELTA_T;
    let headroom = (b.soc_max_mwh - soc).max(0.0);
    let available = (soc - b.soc_min_mwh).max(0.0);
    let max_charge_soc = if b.efficiency_charge > 0.0 { headroom / (b.efficiency_charge * dt) } else { 0.0 };
    let max_dis_soc = if b.efficiency_discharge > 0.0 { available * b.efficiency_discharge / dt } else { 0.0 };
    let max_charge = max_charge_soc.min(b.power_charge_mw).max(0.0);
    let max_dis = max_dis_soc.min(b.power_discharge_mw).max(0.0);
    (-max_charge, max_dis)
}

fn apply_soc(b: &Battery, u: f64, soc: f64) -> f64 {
    let dt = C::DELTA_T;
    let c = (-u).max(0.0);
    let d = u.max(0.0);
    (soc + b.efficiency_charge * c * dt - d * dt / b.efficiency_discharge)
        .clamp(b.soc_min_mwh, b.soc_max_mwh)
}

fn build_plan_eff(challenge: &Challenge, i: usize, g: usize, scen: &[Vec<Vec<f64>>], nu_prof: &[Vec<f64>], pcap: (f64, f64), opts: &Opts) -> Plan {
    build_plan_priced(challenge, i, g, &plan_prices(challenge, i, scen, Some(nu_prof), opts.plan_price_min, opts.nu_scale), pcap, opts)
}

fn expected_path(challenge: &Challenge, prem: &[Vec<f64>]) -> Vec<Vec<f64>> {
    (0..challenge.num_steps)
        .map(|t| (0..challenge.network.num_nodes).map(|k| challenge.market.day_ahead_prices[t][k] + prem[t][k]).collect())
        .collect()
}

#[inline]
fn scen_mean(best: &[f64], opts: &Opts) -> f64 {
    if opts.qn > 0 && opts.qn == best.len() {
        super::wide::dot_acc(-0.0, best, &opts.qw[..opts.qn])
    } else {
        super::wide::sum_acc(-0.0, best) / best.len().max(1) as f64
    }
}

fn quadrature_paths(challenge: &Challenge, prem: &[Vec<f64>], nq: usize, nj: usize) -> (Vec<Vec<Vec<f64>>>, Vec<f64>) {
    let mp = &challenge.market.params;
    let (sigma, p, alpha) = (mp.volatility, mp.jump_probability, mp.tail_index);
    let (xs, xw): (Vec<f64>, Vec<f64>) = match nq {
        1 => (vec![0.0], vec![1.0]),
        2 | 3 => (vec![-3f64.sqrt(), 0.0, 3f64.sqrt()], vec![1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0]),
        _ => (
            vec![-2.856970013872806, -1.355626179974266, 0.0, 1.355626179974266, 2.856970013872806],
            vec![0.011257411327721, 0.222075922005613, 0.533333333333333, 0.222075922005613, 0.011257411327721],
        ),
    };
    let e = 1.0 - 1.0 / alpha.max(1.0001);
    let slice = |a: f64, b: f64| -> (f64, f64) { (((1.0 - a).powf(e) - (1.0 - b).powf(e)) / e / (b - a), b - a) };
    let jumps: Vec<(f64, f64)> = match nj {
        0 => vec![],
        1 => vec![slice(0.0, 1.0)],
        2 => vec![slice(0.0, 0.9), slice(0.9, 1.0)],
        _ => vec![slice(0.0, 0.9), slice(0.9, 0.99), slice(0.99, 1.0)],
    };
    let pj = if jumps.is_empty() { 0.0 } else { p };
    let (h, n) = (challenge.num_steps, challenge.network.num_nodes);
    let da = &challenge.market.day_ahead_prices;
    let mut paths = Vec::new();
    let mut w = Vec::new();
    for (&x, &wx) in xs.iter().zip(&xw) {
        let mut add = |jx: f64, wj: f64| {
            paths.push(
                (0..h)
                    .map(|t| (0..n).map(|k| (da[t][k] * (1.0 + sigma * x) + prem[t][k] + da[t][k] * jx).clamp(C::LAMBDA_MIN, C::LAMBDA_MAX)).collect())
                    .collect(),
            );
            w.push(wx * wj);
        };
        add(0.0, 1.0 - pj);
        for &(mx, mass) in &jumps {
            add(mx, pj * mass);
        }
    }
    (paths, w)
}

fn antithetic_gate_paths(
    challenge: &Challenge,
    scenario_seed: [u8; 32],
    pairs: usize,
) -> Vec<Vec<Vec<f64>>> {
    let (h, n) = (challenge.num_steps, challenge.network.num_nodes);
    let net = &challenge.network;
    let mp = &challenge.market.params;
    let common_scale = C::RHO_SPATIAL.sqrt();
    let node_scale = (1.0 - C::RHO_SPATIAL).sqrt();
    // Midpoint uniforms keep both U and 1-U strictly inside (0, 1).
    let uniform = |rng: &mut SmallRng| {
        ((rng.r#gen::<u64>() >> 12) as f64 + 0.5)
            * (1.0 / 4_503_599_627_370_496.0)
    };
    let normal_pair = |rng: &mut SmallRng| {
        let radius = (-2.0 * uniform(rng).ln()).sqrt();
        let (s, c) = (2.0 * std::f64::consts::PI * uniform(rng)).sin_cos();
        (radius * c, radius * s)
    };
    let probabilities: Vec<Vec<f64>> = (0..h).map(|t| {
        if t == 0 {
            vec![0.0; net.num_lines]
        } else {
            net.compute_flows(&challenge.exogenous_injections[t - 1])
                .iter().enumerate().map(|(ln, &flow)| {
                    (flow.abs() / (net.congestion_threshold * net.flow_limits[ln])).powf(10.0)
                }).collect()
        }
    }).collect();
    let mut rng = SmallRng::from_seed(scenario_seed);
    let mut paths = Vec::with_capacity(2 * pairs);
    for _ in 0..pairs {
        let mut pair_paths = [Vec::with_capacity(h), Vec::with_capacity(h)];
        let mut eps = vec![0.0; n];
        for t in 0..h {
            let mut congested = vec![[false; 2]; n];
            if t > 0 {
                for ln in 0..net.num_lines {
                    let u = uniform(&mut rng);
                    let (from, to) = net.lines[ln];
                    for (side, draw) in [(0usize, u), (1usize, 1.0 - u)] {
                        if probabilities[t][ln] > draw {
                            congested[from][side] = true;
                            congested[to][side] = true;
                        }
                    }
                }
            }
            let (z_common, z_premium) = normal_pair(&mut rng);
            for shocks in eps.chunks_mut(2) {
                let (x, y) = normal_pair(&mut rng);
                shocks[0] = x;
                if shocks.len() > 1 { shocks[1] = y; }
            }
            let mut prices = [vec![0.0; n], vec![0.0; n]];
            for i in 0..n {
                let da = challenge.market.day_ahead_prices[t][i];
                let xi = common_scale * z_common + node_scale * eps[i];
                let trigger = uniform(&mut rng);
                let pareto = uniform(&mut rng);
                for (side, sign, uj, up) in [
                    (0usize, 1.0, trigger, pareto),
                    (1usize, -1.0, 1.0 - trigger, 1.0 - pareto),
                ] {
                    let mut price = da * (1.0 + C::MU_BIAS + mp.volatility * sign * xi);
                    if congested[i][side] {
                        price += C::GAMMA_PRICE * (sign * z_premium).max(0.0);
                    }
                    if uj < mp.jump_probability {
                        let u = up.max(1e-10);
                        price += da * (1.0 - u).powf(-1.0 / mp.tail_index);
                    }
                    prices[side][i] = price.clamp(C::LAMBDA_MIN, C::LAMBDA_MAX);
                }
            }
            let [p0, p1] = prices;
            pair_paths[0].push(p0);
            pair_paths[1].push(p1);
        }
        let [p0, p1] = pair_paths;
        paths.push(p0);
        paths.push(p1);
    }
    paths
}

fn sample_rt_paths(challenge: &Challenge, k: usize, salt: u8) -> Vec<Vec<Vec<f64>>> {
    use rand::{rngs::SmallRng, SeedableRng};
    let h = challenge.num_steps;
    let n = challenge.network.num_nodes;
    (0..k)
        .map(|s| {
            let mut seed = challenge.seed;
            for (j, byte) in seed.iter_mut().enumerate() {
                *byte ^= (s as u8).wrapping_mul(0x9D).wrapping_add(j as u8).wrapping_mul(0x5B) ^ salt;
            }
            let mut rng = SmallRng::from_seed(seed);
            let mut path = Vec::with_capacity(h);
            path.push(challenge.market.generate_rt_prices(&mut rng, 0, &vec![false; n]));
            for t in 1..h {
                let cong = challenge.network.generate_congestion_indicators(&mut rng, &challenge.exogenous_injections[t - 1]);
                path.push(challenge.market.generate_rt_prices(&mut rng, t, &cong));
            }
            path
        })
        .collect()
}

fn forward_plan(challenge: &Challenge, plans: &[Plan], iters: usize, step0: f64, da: &[Vec<f64>], opts: &Opts) -> (Vec<Vec<f64>>, f64, Vec<Vec<f64>>) {
    let socs0: Vec<f64> = challenge.batteries.iter().map(|b| b.soc_initial_mwh).collect();
    forward_plan_from(challenge, plans, iters, step0, da, opts, 0, &socs0, None)
}

fn forward_gate_profit(
    challenge: &Challenge,
    plans: &[Plan],
    iters: usize,
    step0: f64,
    da: &[Vec<f64>],
    opts: &Opts,
    mut dual_trace: Option<&mut [Vec<f64>]>,
    mut action_trace: Option<&mut [Vec<f64>]>,
) -> f64 {
    let m = challenge.num_batteries;
    let mut state = State {
        time_step: 0,
        socs: challenge.batteries.iter().map(|b| b.soc_initial_mwh).collect(),
        rt_prices: Vec::with_capacity(challenge.network.num_nodes),
        exogenous_injections: Vec::with_capacity(challenge.network.num_nodes),
        action_bounds: vec![(0.0, 0.0); m],
        total_profit: 0.0,
    };
    let mut nu_prev: Option<Vec<f64>> = None;
    let mut profit = 0.0f64;
    for t in 0..challenge.num_steps {
        state.time_step = t;
        state.rt_prices.clone_from(&da[t]);
        state.exogenous_injections.clone_from(&challenge.exogenous_injections[t]);
        for i in 0..m {
            state.action_bounds[i] = calc_bounds(&challenge.batteries[i], state.socs[i]);
        }
        // In the synthetic price paths only, accept a feasible exact LP directly.
        // Keep the incumbent economic comparison for live dispatch and as fallback.
        let fit = if opts.gate_exact_only && opts.lp_exact == 2 {
            lp_exact_dispatch_cached(challenge, &state, plans, opts.lp_seg,
                opts.exact_lp_geometry.as_ref(), iters == 40 && step0 == 30.0,
                false, false, None, None)
                .filter(|(u,_)| is_flow_feasible(challenge, &state, u))
        } else { None };
        let (action, nu) = fit.unwrap_or_else(|| {
            let base = decide(challenge, &state, plans, opts.samples, opts.refill)
                .unwrap_or_else(|_| vec![0.0; m]);
            lp_dispatch(challenge, &state, plans, iters, step0, &base, opts, nu_prev.as_deref(), true)
        });
        if let Some(trace) = dual_trace.as_deref_mut() {
            trace[t].clone_from(&nu);
        }
        if let Some(trace) = action_trace.as_deref_mut() {
            trace[t].clone_from(&action);
        }
        nu_prev = Some(nu);
        for (i, b) in challenge.batteries.iter().enumerate() {
            profit += step_profit(action[i], da[t][b.node], b.capacity_mwh);
            state.socs[i] = apply_soc(b, action[i], state.socs[i]);
        }
    }
    profit
}

struct ScenarioFeedback {
    conditional: bool,
    tournament: bool,
    persistent: bool,
    fit_pairs: usize,
    gate_pairs: usize,
    half_width: usize,
    headroom_mode: usize,
    headroom_blend: f64,
    headroom_width: usize,
    headroom_tariff: usize,
    headroom_force: bool,
}

// Use the same soft price regimes in synthetic dispatch and Bellman quadrature.
fn high_price_weight(price: f64, center: f64, width: f64) -> f64 {
    0.5 + 0.5 * ((price - center) / width).clamp(-1.0, 1.0)
}

fn conditional_shadow_spread(
    challenge: &Challenge,
    fit_prices: &[Vec<Vec<f64>>],
    fit_duals: &[Vec<Vec<f64>>],
    premium: &[Vec<f64>],
    half_width: usize,
) -> Vec<Vec<f64>> {
    let h = challenge.num_steps;
    let m = challenge.num_batteries;
    let net = &challenge.network;
    // Project only occupied lines, then correlate the nodal shadow and price
    // from the same simulated action and time step.
    let mut shadows = vec![vec![vec![0.0; m]; h]; fit_duals.len()];
    for (path, snapshots) in shadows.iter_mut().zip(fit_duals) {
        for (weights, duals) in path.iter_mut().zip(snapshots) {
            for (line, &dual) in duals.iter().enumerate().filter(|(_, dual)| **dual != 0.0) {
                for (i, battery) in challenge.batteries.iter().enumerate() {
                    weights[i] += net.ptdf[line][battery.node] * dual;
                }
            }
        }
    }
    let avg_shadows: Vec<Vec<f64>> = (0..h)
        .map(|t| {
            (0..m)
                .map(|i| shadows.iter().map(|path| path[t][i]).sum::<f64>() / shadows.len() as f64)
                .collect()
        })
        .collect();
    (0..m).map(|i| {
        let node = challenge.batteries[i].node;
        (0..h).map(|t| {
            let start = t.saturating_sub(half_width);
            let end = (t + half_width + 1).min(h);
            let mut high_sum = 0.0;
            let mut low_sum = 0.0;
            let mut high_mass = 0.0;
            let mut low_mass = 0.0;
            for k in start..end {
                let da = challenge.market.day_ahead_prices[k][node];
                let center = da + premium[k][node];
                let width = (da.abs() * challenge.market.params.volatility).max(1e-9);
                for (prices, shadow) in fit_prices.iter().zip(&shadows) {
                    let high = high_price_weight(prices[k][node], center, width);
                    let centered_shadow = shadow[k][i] - avg_shadows[k][i];
                    let low = 1.0 - high;
                    high_sum += high * centered_shadow;
                    low_sum += low * centered_shadow;
                    high_mass += high;
                    low_mass += low;
                }
            }
            // Time centering keeps the spread from borrowing congestion between
            // different sections of the day. One neutral pseudo-observation per
            // group damps small windows at the endpoints.
            high_sum / (high_mass + 1.0) - low_sum / (low_mass + 1.0)
        }).collect()
    }).collect()
}

// For each synthetic dispatch, hold the other batteries' powers fixed and
// measure how much charging or discharging one battery could independently do.
fn fit_directional_headroom(
    challenge: &Challenge,
    geometry: &ExactLpGeometry,
    actions: &[Vec<Vec<f64>>],
) -> Vec<Vec<Vec<(f64, f64)>>> {
    let net = &challenge.network;
    let m = challenge.num_batteries;
    let nominal: Vec<(f64, f64)> = challenge.batteries.iter()
        .map(|b| (b.power_charge_mw, b.power_discharge_mw)).collect();
    actions.iter().map(|path| path.iter().enumerate().map(|(t, action)| {
        let mut directions = nominal.clone();
        for &line in &geometry.potential_lines[t] {
            let sensitivity = &geometry.pb[line * m..(line + 1) * m];
            let current = super::wide::dot_acc(geometry.exo_flow[t][line], sensitivity, action);
            let limit = net.flow_limits[line];
            for (i, &a) in sensitivity.iter().enumerate() {
                if a.abs() <= 1e-12 {
                    continue;
                }
                let without_battery = (current - a * action[i]) * a.signum();
                let charge = ((limit + without_battery) / a.abs()).max(0.0);
                let discharge = ((limit - without_battery) / a.abs()).max(0.0);
                directions[i].0 = directions[i].0.min(charge);
                directions[i].1 = directions[i].1.min(discharge);
            }
        }
        directions
    }).collect()).collect()
}

fn forecast_directional_headroom(
    challenge: &Challenge, battery: usize, fit_prices: &[Vec<Vec<f64>>],
    fit_caps: &[Vec<Vec<(f64, f64)>>], dp_prices: &[Vec<Vec<f64>>],
    premium: &[Vec<f64>], cfg: &ScenarioFeedback,
) -> Vec<Vec<(f64, f64)>> {
    let b = &challenge.batteries[battery];
    let horizon = challenge.num_steps;
    let regime = |price: f64, t: usize| {
        let da = challenge.market.day_ahead_prices[t][b.node];
        let width = (da.abs() * challenge.market.params.volatility).max(1e-9);
        high_price_weight(price, da + premium[t][b.node], width)
    };
    dp_prices.iter().map(|path| (0..horizon).map(|t| {
        let point = regime(path[t][b.node], t);
        let start = t.saturating_sub(cfg.headroom_width);
        let end = (t + cfg.headroom_width + 1).min(horizon);
        let mut total = 0.0;
        let mut charge = 0.0;
        let mut discharge = 0.0;
        for k in start..end {
            let time_weight = 1.0 / (1 + t.abs_diff(k)) as f64;
            for (price_path, cap_path) in fit_prices.iter().zip(fit_caps) {
                let observed = regime(price_path[k][b.node], k);
                let similarity = match cfg.headroom_mode {
                    2 => (1.0 - (point - observed).abs()).powi(2),
                    3 => {
                        let same_side = (point >= 0.5) == (observed >= 0.5);
                        if same_side { 1.0 } else { 0.125 }
                    }
                    _ => 1.0,
                };
                let weight = time_weight * similarity;
                let (cap_c, cap_d) = cap_path[k][battery];
                charge += weight * cap_c;
                discharge += weight * cap_d;
                total += weight;
            }
        }
        let blend = cfg.headroom_blend;
        if total <= EPS {
            return (b.power_charge_mw, b.power_discharge_mw);
        }
        (
            b.power_charge_mw * (1.0 - blend) + blend * charge / total,
            b.power_discharge_mw * (1.0 - blend) + blend * discharge / total,
        )
    }).collect()).collect()
}

fn build_plan_scenario_headroom(
    challenge: &Challenge, battery: usize, grid: usize, prices: &[Vec<f64>],
    caps: &[Vec<(f64, f64)>], opts: &Opts,
) -> Plan {
    let b = &challenge.batteries[battery];
    let h = challenge.num_steps;
    let (soc_min, soc_max) = (b.soc_min_mwh, b.soc_max_mwh);
    let dsoc = (soc_max - soc_min).max(EPS) / (grid - 1) as f64;
    let dt = C::DELTA_T;
    let mut values = vec![0.0; (h + 1) * grid];
    let mut best = vec![0.0; prices.len()];
    let cost = |u: f64| {
        let e = u.abs() * dt;
        C::KAPPA_TX * e + C::KAPPA_DEG * (e / b.capacity_mwh).powf(C::BETA_DEG)
    };
    let up = ((b.power_charge_mw * b.efficiency_charge * dt / dsoc).floor() as usize).min(grid - 1);
    let down = ((b.power_discharge_mw * dt / b.efficiency_discharge / dsoc).floor() as usize).min(grid - 1);
    let transitions: Vec<Vec<(usize, f64, f64)>> = (0..grid).map(|gi| {
        let lo = gi.saturating_sub(down);
        let hi = (gi + up).min(grid - 1);
        (lo..=hi).filter(|&next| next != gi).map(|next| {
            let u = soc_to_action((next as f64 - gi as f64) * dsoc, b.efficiency_charge, b.efficiency_discharge);
            (next, u, cost(u))
        }).collect()
    }).collect();
    let mut rows = vec![(0.0, 0.0, 0.0); prices.len()];
    let public_caps = opts.net_caps.as_deref().and_then(|caps| caps.get(battery))
        .filter(|row| !row.is_empty());
    for t in (0..h).rev() {
        for (k, &(charge, discharge)) in caps.iter().map(|cap| &cap[t]).enumerate() {
            let (charge, discharge) = if let Some(public) = public_caps {
                (charge.min(public[t].0), discharge.min(public[t].1))
            } else {
                (charge, discharge)
            };
            rows[k] = (prices[k][t], -charge, discharge);
        }
        let start = t * grid;
        let next = start + grid;
        for (gi, moves) in transitions.iter().enumerate() {
            let soc = soc_min + gi as f64 * dsoc;
            best.fill(values[next + gi]);
            for &(to, u, transaction_cost) in moves {
                let continuation = values[next + to] - transaction_cost;
                for (result, &(price, lo, hi)) in best.iter_mut().zip(&rows) {
                    if u >= lo - EPS && u <= hi + EPS {
                        *result = result.max(u * dt * price + continuation);
                    }
                }
            }
            if opts.dp_exact {
                for (result, &(price, lo, hi)) in best.iter_mut().zip(&rows) {
                    let c = (soc + (-lo) * b.efficiency_charge * dt).min(soc_max);
                    let d = (soc - hi * dt / b.efficiency_discharge).max(soc_min);
                    for target in [c, d] {
                        if (target - soc).abs() <= EPS {
                            continue;
                        }
                        let u = soc_to_action(target - soc, b.efficiency_charge, b.efficiency_discharge);
                        let continuation = interp_row(&values, next, grid, soc_min, dsoc, target);
                        *result = result.max(u * dt * price - cost(u) + continuation);
                    }
                }
            }
            values[start + gi] = scen_mean(&best, opts);
        }
    }
    Plan { node: b.node, soc_min, soc_max, g: grid, dsoc, v: values, h }
}

fn conditioned_plan_prices(
    challenge: &Challenge, battery: usize, dp_prices: &[Vec<Vec<f64>>],
    profile: &[Vec<f64>], premium: &[Vec<f64>], spread: &[f64], opts: &Opts,
) -> Vec<Vec<f64>> {
    const SECOND_PASS_WEIGHT: f64 = 0.8;
    let node = challenge.batteries[battery].node;
    let mut prices = plan_prices(challenge, battery, dp_prices, Some(profile), f64::NEG_INFINITY, opts.nu_scale);
    let mut weights = vec![0.0; prices.len()];
    for (t, &shadow_spread) in spread.iter().enumerate() {
        let da = challenge.market.day_ahead_prices[t][node];
        let center = da + premium[t][node];
        let width = (da.abs() * challenge.market.params.volatility).max(1e-9);
        for (output, path) in weights.iter_mut().zip(dp_prices) {
            *output = high_price_weight(path[t][node], center, width);
        }
        let mean = scen_mean(&weights, opts);
        let slope = SECOND_PASS_WEIGHT * opts.nu_scale * shadow_spread;
        for (path, &weight) in prices.iter_mut().zip(&weights) {
            path[t] = (path[t] - slope * (weight - mean)).max(opts.plan_price_min);
        }
    }
    prices
}

fn refine_scenario_feedback(
    challenge: &Challenge,
    grid: usize,
    iters: usize,
    step0: f64,
    premium: &[Vec<f64>],
    dp_prices: &[Vec<Vec<f64>>],
    opts: &Opts,
    feedback: &ScenarioFeedback,
    baseline: (Vec<Plan>, Vec<Vec<f64>>),
) -> (Vec<Plan>, Vec<Vec<f64>>) {
    const SECOND_PASS_WEIGHT: f64 = 0.8;
    let half_width = feedback.half_width;
    // Separate fixed streams for fitting, policy selection and the original gate.
    // Each stream only generates synthetic prices from the public market model.
    let fit_paths = antithetic_gate_paths(challenge, [0x5D; 32], feedback.fit_pairs);
    let gate_paths = antithetic_gate_paths(challenge, [0xE1; 32], feedback.gate_pairs);
    let estimate_profile = |plans: &[Plan], capture_actions: bool| {
        let mut sums = vec![vec![0.0; challenge.network.num_lines]; challenge.num_steps];
        let mut fit_duals = Vec::with_capacity(fit_paths.len());
        let mut schedules = Vec::new();
        for path in &fit_paths {
            let mut trace = vec![Vec::new(); challenge.num_steps];
            let mut actions = if capture_actions {
                vec![Vec::new(); challenge.num_steps]
            } else {
                Vec::new()
            };
            forward_gate_profit(
                challenge, plans, iters, step0, path, opts, Some(&mut trace),
                capture_actions.then_some(actions.as_mut_slice()),
            );
            for (row, snapshot) in sums.iter_mut().zip(&trace) {
                for (sum, &dual) in row.iter_mut().zip(snapshot) {
                    *sum += dual;
                }
            }
            fit_duals.push(trace);
            if capture_actions {
                schedules.push(actions);
            }
        }
        // Smooth signed line duals before their fixed PTDF projection into nodal prices.
        let profile = (0..sums.len())
            .map(|t| {
                let start = t.saturating_sub(half_width);
                let end = (t + half_width + 1).min(sums.len());
                if feedback.persistent {
                    return (0..challenge.network.num_lines).map(|line| {
                        let center = sums[t][line];
                        if center == 0.0 {
                            return 0.0;
                        }
                        let sign = center.signum();
                        let same_sign = |k: &usize| {
                            sums[*k][line] != 0.0 && sums[*k][line].signum() == sign
                        };
                        let mut sum = center;
                        let mut count = 1;
                        for k in (start..t).rev().take_while(same_sign)
                            .chain((t + 1..end).take_while(same_sign))
                        {
                            sum += sums[k][line];
                            count += 1;
                        }
                        sum / (count * fit_paths.len()) as f64
                    }).collect();
                }
                let weight = 1.0 / ((end - start) * fit_paths.len()) as f64;
                let mut average = vec![0.0; challenge.network.num_lines];
                for row in &sums[start..end] {
                    for (output, &dual) in average.iter_mut().zip(row) {
                        *output += weight * dual;
                    }
                }
                average
            })
            .collect::<Vec<_>>();
        (profile, fit_duals, schedules)
    };
    let rebuild = |profile: &[Vec<f64>]| {
        challenge.batteries.iter().enumerate()
            .map(|(i, battery)| {
                let caps = (battery.power_charge_mw, battery.power_discharge_mw);
                build_plan_eff(challenge, i, grid, dp_prices, profile, caps, opts)
            })
            .collect::<Vec<_>>()
    };
    let prefix = if feedback.tournament { 4 } else { gate_paths.len() };
    let score_range = |plans: &[Plan], start: usize, end: usize| {
        gate_paths[start..end].iter()
            .map(|path| forward_gate_profit(challenge, plans, iters, step0, path, opts, None, None))
            .collect::<Vec<_>>()
    };
    let score = |plans: &[Plan]| score_range(plans, 0, prefix);
    let finite = |profile: &[Vec<f64>]| profile.iter().flatten().all(|dual| dual.is_finite());

    let (first, _, _) = estimate_profile(&baseline.0, false);
    if !finite(&first) {
        return baseline;
    }
    let first_plans = rebuild(&first);
    let use_headroom = feedback.headroom_mode > 0 && feedback.headroom_blend > 0.0;
    let (mut second, fit_duals, schedules) = estimate_profile(&first_plans, use_headroom);
    if !finite(&second) {
        return baseline;
    }
    for (second_row, first_row) in second.iter_mut().zip(&first) {
        for (second_dual, &first_dual) in second_row.iter_mut().zip(first_row) {
            *second_dual = SECOND_PASS_WEIGHT * *second_dual
                + (1.0 - SECOND_PASS_WEIGHT) * first_dual;
        }
    }
    let second_plans = rebuild(&second);
    let reference = score(&baseline.0);
    let gain = |plans: &[Plan]| {
        // Prefer the incumbent when an apparent gain is concentrated in one pair.
        paired_gate_stats(&score(plans), &reference)
            .map_or(f64::NEG_INFINITY, |(mean, se)| mean - 0.5 * se)
    };
    let first_gain = gain(&first_plans);
    let second_gain = gain(&second_plans);
    let spread = if feedback.conditional || (use_headroom && feedback.headroom_tariff == 1) {
        conditional_shadow_spread(challenge, &fit_paths, &fit_duals, premium, half_width)
    } else {
        Vec::new()
    };
    let mut conditioned = None;
    let mut best_gain = first_gain.max(second_gain).max(0.0);
    if feedback.conditional {
        let conditional_plans: Vec<Plan> = challenge.batteries.iter().enumerate().map(|(i, battery)| {
            let prices = conditioned_plan_prices(challenge, i, dp_prices, &second, premium, &spread[i], opts);
            build_plan_priced(
                challenge, i, grid, &prices, (battery.power_charge_mw, battery.power_discharge_mw), opts,
            )
        }).collect();
        let conditional_gain = gain(&conditional_plans);
        if conditional_gain > best_gain {
            best_gain = conditional_gain;
            conditioned = Some(conditional_plans);
        }
    }
    if use_headroom {
        if let Some(geometry) = opts.exact_lp_geometry.as_ref() {
            let fitting_caps = fit_directional_headroom(challenge, geometry, &schedules);
            let constrained: Vec<Plan> = challenge.batteries.iter().enumerate().map(|(i, _)| {
                let prices = match feedback.headroom_tariff {
                    1 => conditioned_plan_prices(challenge, i, dp_prices, &second, premium, &spread[i], opts),
                    2 => plan_prices(challenge, i, dp_prices, None, opts.plan_price_min, opts.nu_scale),
                    _ => plan_prices(challenge, i, dp_prices, Some(&second), opts.plan_price_min, opts.nu_scale),
                };
                let caps = forecast_directional_headroom(challenge, i, &fit_paths, &fitting_caps, dp_prices, premium, feedback);
                build_plan_scenario_headroom(challenge, i, grid, &prices, &caps, opts)
            }).collect();
            if feedback.headroom_force || gain(&constrained) > best_gain {
                return (constrained, second);
            }
        }
    }
    let proposed = if let Some(conditioned) = conditioned {
        (conditioned, second)
    } else if second_gain > first_gain.max(0.0) {
        (second_plans, second)
    } else if first_gain > 0.0 {
        (first_plans, first)
    } else {
        return baseline;
    };
    if feedback.tournament && prefix < gate_paths.len() {
        let incumbent = score_range(&baseline.0, prefix, gate_paths.len());
        let challenger = score_range(&proposed.0, prefix, gate_paths.len());
        let holdout_gain: f64 = challenger.iter().zip(&incumbent).map(|(a,b)| a-b).sum::<f64>()
            / challenger.len() as f64;
        if best_gain * prefix as f64 + holdout_gain * (gate_paths.len() - prefix) as f64 <= 0.0 {
            return baseline;
        }
    }
    proposed
}

fn forward_plan_from(challenge: &Challenge, plans: &[Plan], iters: usize, step0: f64, da: &[Vec<f64>], opts: &Opts, t0: usize, socs0: &[f64], nu0: Option<&[f64]>) -> (Vec<Vec<f64>>, f64, Vec<Vec<f64>>) {
    let h = challenge.num_steps;
    let l = challenge.network.num_lines;
    let m = challenge.num_batteries;
    let mut socs: Vec<f64> = socs0.to_vec();
    let mut nu_prof = vec![vec![0.0f64; l]; h];
    let mut acts: Vec<Vec<f64>> = Vec::with_capacity(h);
    let mut profit = 0.0f64;
    for _ in 0..t0.min(h) {
        acts.push(vec![0.0; m]);
    }
    for t in t0..h {
        let action_bounds: Vec<(f64, f64)> =
            (0..m).map(|i| calc_bounds(&challenge.batteries[i], socs[i])).collect();
        let state = State {
            time_step: t,
            socs: socs.clone(),
            rt_prices: da[t].clone(),
            exogenous_injections: challenge.exogenous_injections[t].clone(),
            action_bounds,
            total_profit: 0.0,
        };
        let base = decide(challenge, &state, plans, opts.samples, opts.refill).unwrap_or_else(|_| vec![0.0; m]);
        let nu_prev = if t > t0 { Some(&nu_prof[t - 1][..]) } else { nu0 };
        let (action, nu) = lp_dispatch(challenge, &state, plans, iters, step0, &base, opts, nu_prev, true);
        nu_prof[t] = nu;
        for (i, b) in challenge.batteries.iter().enumerate() {
            profit += step_profit(action[i], da[t][b.node], b.capacity_mwh);
            socs[i] = apply_soc(b, action[i], socs[i]);
        }
        acts.push(action);
    }
    (nu_prof, profit, acts)
}

fn power_caps(challenge: &Challenge, acts: &[Vec<f64>], q: f64) -> Vec<(f64, f64)> {
    (0..challenge.num_batteries)
        .map(|i| {
            let b = &challenge.batteries[i];
            let quant = |mut xs: Vec<f64>, nominal: f64| -> f64 {
                if xs.len() < 4 {
                    return nominal;
                }
                xs.sort_unstable_by(|a, c| a.partial_cmp(c).unwrap_or(std::cmp::Ordering::Equal));
                let idx = ((xs.len() as f64 - 1.0) * q).round() as usize;
                xs[idx.min(xs.len() - 1)].min(nominal)
            };
            let dis: Vec<f64> = acts.iter().map(|a| a[i]).filter(|&u| u > EPS).collect();
            let chg: Vec<f64> = acts.iter().map(|a| -a[i]).filter(|&u| u > EPS).collect();
            (quant(chg, b.power_charge_mw), quant(dis, b.power_discharge_mw))
        })
        .collect()
}

fn paired_gate_stats(candidate: &[f64], incumbent: &[f64]) -> Option<(f64, f64)> {
    let k = candidate.len();
    if k < 4 || k % 2 != 0 || incumbent.len() < k {
        return None;
    }
    let pairs = k / 2;
    let mut sum = 0.0f64;
    for (profit, reference) in candidate.chunks_exact(2)
        .zip(incumbent[..k].chunks_exact(2))
    {
        let d0 = profit[0] - reference[0];
        let d1 = profit[1] - reference[1];
        let delta = 0.5 * d0 + 0.5 * d1;
        if !d0.is_finite() || !d1.is_finite() || !delta.is_finite() {
            return None;
        }
        sum += delta;
    }
    let mean = sum / pairs as f64;
    let sum_sq = candidate.chunks_exact(2)
        .zip(incumbent[..k].chunks_exact(2))
        .map(|(profit, reference)| {
            let delta = 0.5 * (profit[0] - reference[0])
                + 0.5 * (profit[1] - reference[1]);
            let centered = delta - mean;
            centered * centered
        })
        .sum::<f64>();
    let se = (sum_sq / (pairs as f64 * (pairs - 1) as f64)).sqrt();
    if mean.is_finite() && se.is_finite()
        && (mean - 2.0 * se).is_finite()
        && (mean + 2.0 * se).is_finite()
    {
        Some((mean, se))
    } else {
        None
    }
}

fn build_plans_netaware(challenge: &Challenge, grid: usize, rounds: usize, iters: usize, step0: f64, prem: &[Vec<f64>], scen: &[Vec<Vec<f64>>], opts: &Opts, paired_gate: bool) -> (Vec<Plan>, Vec<Vec<f64>>) {
    let m = challenge.num_batteries;
    let sequential_gate = paired_gate
        && m == 20
        && challenge.num_steps == 96
        && opts.lp_exact == 2
        && step0 == 30.0
        && opts.exact_lp_geometry.as_ref().map_or(false, |cache| {
            let h = challenge.num_steps;
            let l = challenge.network.num_lines;
            cache.nodes.len() == m
                && cache.pb.len() == l * m
                && cache.nodes.iter().zip(&challenge.batteries)
                    .all(|(&node, battery)| node == battery.node)
                && cache.exogenous_injections.len() == h
                && cache.exo_flow.len() == h
                && (0..h).all(|t| {
                    let input = &challenge.exogenous_injections[t];
                    cache.exo_flow[t].len() == l
                        && cache.exogenous_injections[t].len() == input.len()
                        && cache.exogenous_injections[t].iter().zip(input)
                            .all(|(&a, &b)| a.to_bits() == b.to_bits())
                })
        });
    let exp_path = expected_path(challenge, prem);
    let gate_scen = if paired_gate {
        antithetic_gate_paths(challenge, [0xA7; 32], 4)
    } else {
        sample_rt_paths(challenge, opts.gate_k, 0)
    };
    let gate = |plans: &[Plan], p_exp: f64| -> f64 {
        if gate_scen.is_empty() {
            p_exp
        } else {
            gate_scen.iter().map(|path| forward_plan(challenge, plans, iters, step0, path, opts).1).sum::<f64>() / gate_scen.len() as f64
        }
    };
    let gate_profit = |plans: &[Plan], path: &[Vec<f64>]| -> f64 {
        if sequential_gate {
            forward_gate_profit(challenge, plans, iters, step0, path, opts, None, None)
        } else {
            forward_plan(challenge, plans, iters, step0, path, opts).1
        }
    };
    let nominal: Vec<(f64, f64)> = challenge.batteries.iter().map(|b| (b.power_charge_mw, b.power_discharge_mw)).collect();
    let mut cur: Vec<Plan> = (0..m).map(|b| build_plan(challenge, b, grid, scen, opts)).collect();
    let (mut nu_prof, p0, mut acts) = forward_plan(challenge, &cur, iters, step0, &exp_path, opts);
    let mut best_plans = cur.clone();
    let mut best_gate_profits: Vec<f64> = if paired_gate {
        gate_scen.iter()
            .map(|path| gate_profit(&cur, path))
            .collect()
    } else {
        Vec::new()
    };
    let mut best_exp_profit = p0;
    let mut best_gate_valid = vec![true; best_gate_profits.len()];
    let mut best_p = if paired_gate {
        best_gate_profits.iter().copied().sum::<f64>() / gate_scen.len() as f64
    } else {
        gate(&cur, p0)
    };
    let mut best_nu = nu_prof.clone();
    for _ in 0..rounds {
        let pcap = if opts.cap_q > 0.0 { power_caps(challenge, &acts, opts.cap_q) } else { nominal.clone() };
        cur = (0..m).map(|b| build_plan_eff(challenge, b, grid, scen, &nu_prof, pcap[b], opts)).collect();
        let (nu_k, pk, acts_k) = forward_plan(challenge, &cur, iters, step0, &exp_path, opts);
        acts = acts_k;
        let a = opts.nu_damp;
        for t in 0..nu_prof.len() {
            for ln in 0..nu_prof[t].len() {
                nu_prof[t][ln] = (1.0 - a) * nu_prof[t][ln] + a * nu_k[t][ln];
            }
        }
        let (gk, take, gate_profits) = if paired_gate {
            let mut profits = Vec::with_capacity(gate_scen.len());
            let mut finite_stats = true;
            let mut rejected = false;
            let mut accepted_early = false;
            let expected_delta = pk - best_exp_profit;
            let expected_finite = sequential_gate
                && pk.is_finite()
                && best_exp_profit.is_finite()
                && expected_delta.is_finite();
            for (index, path) in gate_scen.iter().enumerate() {
                profits.push(gate_profit(&cur, path));
                if sequential_gate && !best_gate_valid[index] {
                    best_gate_profits[index] = gate_profit(&best_plans, path);
                    best_gate_valid[index] = true;
                }
                let k = profits.len();
                if finite_stats && (k == 4 || k == 6) {
                    match paired_gate_stats(&profits, &best_gate_profits) {
                        Some((mean, se)) => {
                            if mean + 2.0 * se < 0.0 {
                                rejected = true;
                                break;
                            }
                            if expected_finite {
                                let pairs = k / 2;
                                let mut all_positive = true;
                                let mut all_negative = true;
                                for omitted in 0..pairs {
                                    let mut sum = 0.0f64;
                                    for pair in 0..pairs {
                                        if pair == omitted {
                                            continue;
                                        }
                                        let j = 2 * pair;
                                        sum += 0.5 * (profits[j] - best_gate_profits[j])
                                            + 0.5 * (profits[j + 1] - best_gate_profits[j + 1]);
                                    }
                                    let leave_mean = sum / (pairs - 1) as f64;
                                    all_positive &= leave_mean.is_finite() && leave_mean > 0.0;
                                    all_negative &= leave_mean.is_finite() && leave_mean < 0.0;
                                }
                                if expected_delta > 0.0 && all_positive {
                                    accepted_early = true;
                                    break;
                                }
                                if expected_delta < 0.0 && all_negative {
                                    rejected = true;
                                    break;
                                }
                            }
                        }
                        None => finite_stats = false,
                    }
                }
            }
            if rejected {
                continue;
            }
            if accepted_early {
                let gk = profits.iter().copied().sum::<f64>() / profits.len() as f64;
                (gk, true, profits)
            } else {
                if sequential_gate {
                    best_p = best_gate_profits.iter().copied().sum::<f64>()
                        / gate_scen.len() as f64;
                }
                let gk = profits.iter().copied().sum::<f64>() / gate_scen.len() as f64;
                let take = if finite_stats {
                    match paired_gate_stats(&profits, &best_gate_profits) {
                        Some((mean, se)) => mean - 2.0 * se > 0.0
                            || (expected_finite && mean > 0.0 && expected_delta > 0.0),
                        None => gk > best_p,
                    }
                } else {
                    gk > best_p
                };
                (gk, take, profits)
            }
        } else {
            let gk = gate(&cur, pk);
            (gk, gk > best_p, Vec::new())
        };
        if take {
            best_p = gk;
            best_plans = cur.clone();
            best_nu = nu_prof.clone();
            if paired_gate {
                best_exp_profit = pk;
                let evaluated = gate_profits.len();
                best_gate_profits = gate_profits;
                best_gate_profits.resize(gate_scen.len(), 0.0);
                best_gate_valid.fill(false);
                best_gate_valid[..evaluated].fill(true);
            }
        }
    }
    (best_plans, best_nu)
}

fn decide_exact(challenge: &Challenge, state: &State, plans: &[Plan], refill: bool) -> Result<Vec<f64>> {
    let (actions, gains) = independent_exact_actions(challenge, state, plans);
    enforce_flow_feasibility(challenge, state, actions, &gains, refill)
}

fn independent_exact_actions(challenge: &Challenge, state: &State, plans: &[Plan]) -> (Vec<f64>, Vec<f64>) {
    challenge.batteries.iter().enumerate().map(|(i, battery)| {
        let plan = &plans[i];
        independent_exact_battery(battery, plan, state.time_step + 1, state.socs[i],
                                  state.rt_prices[plan.node], state.action_bounds[i])
    }).unzip()
}

fn independent_exact_battery(
    battery: &Battery, plan: &Plan, t_next: usize, soc: f64, price: f64, (lo, hi): (f64, f64),
) -> (f64, f64) {
    let dt = C::DELTA_T;
    let degradation = C::KAPPA_DEG * (dt / battery.capacity_mwh).powi(2);
    let hold = interp_v(plan, t_next, soc);
    let mut best = hold;
    let mut chosen = 0.0;
    for (lower, upper, sign, energy) in [
        (lo, 0.0, -1.0, dt * battery.efficiency_charge),
        (0.0, hi, 1.0, dt / battery.efficiency_discharge),
    ] {
        if lower >= upper || energy <= 0.0 || !energy.is_finite() {
            continue;
        }
        let mut try_segment = |u_min: f64, u_max: f64, slope: f64| {
            if u_min > u_max {
                return;
            }
            let linear = dt * (price - sign * C::KAPPA_TX) - energy * slope;
            let action = (linear / (2.0 * degradation)).clamp(u_min, u_max);
            let value = step_profit(action, price, battery.capacity_mwh)
                + interp_v(plan, t_next, soc - energy * action);
            if value > best {
                chosen = action;
                best = value;
            }
        };
        if t_next >= plan.h {
            try_segment(lower, upper, 0.0);
        } else {
            let row = &plan.v[t_next * plan.g..(t_next + 1) * plan.g];
            let point = |u: f64| (soc - energy * u - plan.soc_min) / plan.dsoc;
            let first = (point(upper).floor() as usize).min(plan.g - 2);
            let end = (point(lower).ceil() as usize).min(plan.g - 1);
            for k in first..end {
                let grid_low = plan.soc_min + k as f64 * plan.dsoc;
                let u_min = lower.max((soc - grid_low - plan.dsoc) / energy);
                let u_max = upper.min((soc - grid_low) / energy);
                try_segment(u_min, u_max, (row[k + 1] - row[k]) / plan.dsoc);
            }
        }
    }
    (chosen, best - hold)
}

struct LiveRecourse {
    mode: usize,
    steps: usize,
    paths: usize,
    strength: f64,
    min_loss: f64,
    forecast_segments: usize,
    derivative_batteries: usize,
    derivative_price: f64,
    pair_mode: usize,
    pair_fraction: f64,
    pair_limit: usize,
    pair_stride: usize,
    cache_recourse: bool,
}

#[derive(Default)]
struct ForecastCache {
    stocks: Vec<u64>,
    independent: Vec<(f64, f64)>,
    columns: Vec<Option<FixedColumns>>,
}

impl ForecastCache {
    fn independent(&mut self, c: &Challenge, s: &State, plans: &[Plan]) -> (Vec<f64>, Vec<f64>) {
        if self.stocks.is_empty() {
            self.stocks.extend(s.socs.iter().map(|soc| soc.to_bits()));
            let (actions, gains) = independent_exact_actions(c, s, plans);
            self.independent.extend(actions.iter().copied().zip(gains.iter().copied()));
            self.columns.resize(self.stocks.len(), None);
            return (actions, gains);
        }
        c.batteries.iter().enumerate().map(|(i, battery)| {
            if self.stocks[i] == s.socs[i].to_bits() {
                self.independent[i]
            } else {
                let plan = &plans[i];
                independent_exact_battery(battery, plan, s.time_step + 1, s.socs[i],
                                          s.rt_prices[plan.node], s.action_bounds[i])
            }
        }).unzip()
    }

    fn columns(&mut self, c: &Challenge, s: &State, plans: &[Plan]) -> Vec<FixedColumns> {
        c.batteries.iter().enumerate().map(|(i, b)| {
            if self.stocks[i] == s.socs[i].to_bits() {
                *self.columns[i].get_or_insert_with(|| fixed_battery_columns(b, &plans[i], s, i))
            } else {
                fixed_battery_columns(b, &plans[i], s, i)
            }
        }).collect()
    }
}

struct RecourseValue {
    network_loss: f64,
    continuation: f64,
    price_tilt: Vec<f64>,
    line_tilt: Vec<f64>,
}

fn next_price_forecasts(
    challenge: &Challenge, premium: &[Vec<f64>], t: usize, paths: usize,
) -> Vec<(f64, Vec<f64>)> {
    let params = &challenge.market.params;
    let mean_jump = params.jump_probability * params.tail_index / (params.tail_index - 1.0).max(0.01);
    let common_shock = params.volatility * C::RHO_SPATIAL.sqrt();
    let quadrature: &[(f64, f64)] = if paths == 1 {
        &[(0.0, 1.0)]
    } else {
        &[(-1.7320508075688772, 1.0 / 6.0), (0.0, 2.0 / 3.0), (1.7320508075688772, 1.0 / 6.0)]
    };
    quadrature.iter().map(|&(z, weight)| {
        let prices = challenge.market.day_ahead_prices[t].iter().zip(&premium[t])
            .map(|(&da, &congestion)| {
                (da * (1.0 + C::MU_BIAS + mean_jump + common_shock * z) + congestion)
                    .clamp(C::LAMBDA_MIN, C::LAMBDA_MAX)
            }).collect();
        (weight, prices)
    }).collect()
}

fn next_dispatch_recourse(
    challenge: &Challenge, state: &State, plans: &[Plan], opts: &Opts, cfg: &LiveRecourse,
    forecasts: &[(f64, Vec<f64>)], action: &[f64], estimate_tilt: bool,
    caches: &mut [ForecastCache],
) -> Option<RecourseValue> {
    let t = state.time_step + 1;
    let net = &challenge.network;
    let mut next = State {
        time_step: t,
        socs: challenge.batteries.iter().enumerate()
            .map(|(i, b)| apply_soc(b, action[i], state.socs[i])).collect(),
        exogenous_injections: challenge.exogenous_injections[t].clone(),
        rt_prices: Vec::new(),
        action_bounds: Vec::new(),
        total_profit: state.total_profit,
    };
    next.action_bounds = challenge.batteries.iter().zip(&next.socs)
        .map(|(b, &soc)| calc_bounds(b, soc)).collect();
    let mut out = RecourseValue {
        network_loss: 0.0, continuation: 0.0,
        price_tilt: if estimate_tilt { vec![0.0; net.num_nodes] } else { Vec::new() },
        line_tilt: if estimate_tilt && cfg.pair_mode >= 2 {
            vec![0.0; net.num_lines]
        } else {
            Vec::new()
        },
    };
    let geometry = opts.exact_lp_geometry.as_ref()?;
    let possible = &geometry.potential_lines[t];
    let m = challenge.num_batteries;
    for (path, (weight, prices)) in forecasts.iter().enumerate() {
        next.rt_prices.clone_from(prices);
        let mut cache = caches.get_mut(path);
        let (unconstrained, gains) = match &mut cache {
            Some(cache) => cache.independent(challenge, &next, plans),
            None => independent_exact_actions(challenge, &next, plans),
        };
        let free_value = action_value(challenge, &next, plans, &unconstrained);
        let free_hits_limit = possible.iter().any(|&line| {
            let impact = &geometry.pb[line * m..(line + 1) * m];
            super::wide::dot_acc(geometry.exo_flow[t][line], impact, &unconstrained).abs()
                > net.flow_limits[line] * (1.0 + C::EPS_FLOW)
        });
        if !free_hits_limit {
            out.continuation += weight * free_value;
            continue;
        }

        // Compare the LP against a feasible softening of the independent optimum
        // under the same sampled prices and the same end-of-next-step stock table.
        let softened = enforce_flow_feasibility(challenge, &next, unconstrained, &gains, opts.refill).ok()?;
        let mut feasible_value = action_value(challenge, &next, plans, &softened);
        let columns = if cfg.forecast_segments == 1 {
            cache.map(|cache| cache.columns(challenge, &next, plans))
        } else {
            None
        };
        if let Some((dispatch, dual)) = lp_exact_dispatch_cached(
            challenge, &next, plans, cfg.forecast_segments, Some(geometry), true, true, false,
            columns.as_deref(), None,
        ) {
            if is_flow_feasible(challenge, &next, &dispatch) {
                feasible_value = feasible_value.max(action_value(challenge, &next, plans, &dispatch));
            }
            if estimate_tilt {
                for (line, (total, &price)) in out.line_tilt.iter_mut().zip(&dual).enumerate() {
                    if price.abs() > EPS {
                        let impact = &geometry.pb[line * m..(line + 1) * m];
                        let constrained_flow = super::wide::dot_acc(
                            geometry.exo_flow[t][line], impact, &dispatch,
                        );
                        *total += weight * price.abs() * constrained_flow.signum();
                    }
                }
                for (&price, ptdf) in dual.iter().zip(&net.ptdf) {
                    if price.abs() > EPS {
                        for (total, &sensitivity) in out.price_tilt.iter_mut().zip(ptdf) {
                            *total += weight * price * sensitivity / C::DELTA_T;
                        }
                    }
                }
            }
        }
        out.continuation += weight * feasible_value;
        out.network_loss += weight * (free_value - feasible_value).max(0.0);
    }
    if out.continuation.is_finite() && out.network_loss.is_finite() {
        Some(out)
    } else {
        None
    }
}

struct PairMove {
    first: usize,
    second: usize,
    action: Vec<f64>,
    rank: f64,
}

fn pair_moves(
    challenge: &Challenge, state: &State, plans: &[Plan], geometry: &ExactLpGeometry,
    cfg: &LiveRecourse, expected: &RecourseValue, incumbent: &[f64],
) -> Vec<PairMove> {
    let m = incumbent.len();
    let flow = compute_flows(challenge, state, incumbent);
    let limits = &challenge.network.flow_limits;
    let around_current = cfg.pair_mode == 1;
    let mut lines: Vec<_> = if around_current {
        flow.iter().zip(limits).enumerate()
            .filter(|&(_, (f, limit))| f.abs() >= 0.86 * limit)
            .map(|(line, (f, limit))| (line, f / limit.max(1e-8)))
            .collect()
    } else {
        expected.line_tilt.iter().copied().enumerate()
            .filter(|(_, pressure)| pressure.abs() > 1e-8).collect()
    };
    lines.sort_unstable_by(|a, b| b.1.abs().total_cmp(&a.1.abs()).then_with(|| a.0.cmp(&b.0)));
    let battery_value = |i: usize, action: f64| {
        let plan = &plans[i];
        let battery = &challenge.batteries[i];
        step_profit(action, state.rt_prices[plan.node], battery.capacity_mwh)
            + interp_v(plan, state.time_step + 1, apply_soc(battery, action, state.socs[i]))
    };
    let old_value: Vec<_> = (0..m).map(|i| battery_value(i, incumbent[i])).collect();
    let available = |i: usize, direction: f64| {
        let (lo, hi) = state.action_bounds[i];
        if direction > 0.0 { hi - incumbent[i] } else { incumbent[i] - lo }
    };
    let mut moves = Vec::new();
    for (line, pressure) in lines.into_iter().take(2) {
        let impact = &geometry.pb[line * m..(line + 1) * m];
        let mut order: Vec<_> = (0..m)
            .filter(|&i| impact[i].abs() > 1e-7)
            .map(|i| {
                let preferred = pressure * impact[i];
                let room = if around_current {
                    available(i, 1.0).max(available(i, -1.0))
                } else {
                    available(i, preferred)
                };
                (i, room * impact[i].abs())
            }).filter(|(_, reach)| *reach > 1e-8).collect();
        order.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        order.truncate(6);
        for (k, &(i, _)) in order.iter().enumerate() {
            for &(j, _) in &order[k + 1..] {
                let (ai, aj) = (impact[i], impact[j]);
                let dirs = if around_current {
                    let norm = ai.abs().max(aj.abs());
                    [Some((aj / norm, -ai / norm)), Some((-aj / norm, ai / norm))]
                } else {
                    [Some(((pressure * ai).signum(), (pressure * aj).signum())), None]
                };
                for (di, dj) in dirs.into_iter().flatten() {
                    let mut width = (available(i, di) / di.abs()).min(available(j, dj) / dj.abs());
                    for (l, (&f, &limit)) in flow.iter().zip(limits).enumerate() {
                        let delta = geometry.pb[l * m + i] * di + geometry.pb[l * m + j] * dj;
                        if delta.abs() > 1e-10 {
                            let headroom = limit * (1.0 + 0.25 * C::EPS_FLOW) - delta.signum() * f;
                            width = width.min(headroom / delta.abs());
                        }
                    }
                    let width = cfg.pair_fraction * width;
                    if width * di.abs().min(dj.abs()) <= 1e-5 {
                        continue;
                    }
                    let ui = incumbent[i] + width * di;
                    let uj = incumbent[j] + width * dj;
                    let stock_relief = if around_current { 0.0 } else { pressure * width * (ai * di + aj * dj) };
                    let rank = battery_value(i, ui) - old_value[i] + battery_value(j, uj) - old_value[j]
                        + cfg.strength * stock_relief;
                    let mut action = incumbent.to_vec();
                    action[i] = ui;
                    action[j] = uj;
                    moves.push(PairMove { first: i, second: j, action, rank });
                }
            }
        }
    }
    moves.sort_unstable_by(|a, b| b.rank.total_cmp(&a.rank)
        .then_with(|| a.first.cmp(&b.first)).then_with(|| a.second.cmp(&b.second)));
    moves.dedup_by(|a, b| a.action == b.action);
    moves.truncate(cfg.pair_limit);
    moves
}

fn joint_pair_dispatch(
    challenge: &Challenge, state: &State, plans: &[Plan], opts: &Opts, cfg: &LiveRecourse,
    forecasts: &[(f64, Vec<f64>)], incumbent: &[f64], pair: &PairMove, baseline_loss: f64,
) -> Option<Vec<f64>> {
    let geometry = opts.exact_lp_geometry.as_ref()?;
    let loss = |action: &[f64]| next_dispatch_recourse(
        challenge, state, plans, opts, cfg, forecasts, action, false,
        &mut [],
    ).map(|recourse| recourse.network_loss);
    let mut first = incumbent.to_vec();
    first[pair.first] = pair.action[pair.first];
    let mut second = incumbent.to_vec();
    second[pair.second] = pair.action[pair.second];
    // Deduct the separable effects already captured by R30's single-battery probes.
    let interaction = loss(&pair.action)? - loss(&first)? - loss(&second)? + baseline_loss;
    if interaction.abs() < 0.05 {
        return None;
    }
    let mut biased = state.clone();
    for i in [pair.first, pair.second] {
        let price = &mut biased.rt_prices[challenge.batteries[i].node];
        let signed_mw = pair.action[i] - incumbent[i];
        *price -= (0.5 * interaction / (signed_mw * C::DELTA_T)).clamp(-36.0, 36.0);
    }
    lp_exact_dispatch(challenge, &biased, plans, opts.live_lp_seg.max(opts.lp_seg).max(1),
                      Some(geometry), true, true, opts.live_lp_knots).map(|(action, _)| action)
}

fn improve_live_dispatch(
    challenge: &Challenge, state: &State, plans: &[Plan], opts: &Opts, premium: &[Vec<f64>],
    cfg: &LiveRecourse, base: &[f64], incumbent: Vec<f64>,
    fleet: Option<&FleetCorrection<'_>>,
) -> Vec<f64> {
    let t = state.time_step;
    let Some(geometry) = opts.exact_lp_geometry.as_ref() else { return incumbent; };
    if t + 1 >= challenge.num_steps || t % cfg.steps != 0 || geometry.potential_lines[t + 1].is_empty() {
        return incumbent;
    }
    let forecasts = next_price_forecasts(challenge, premium, t + 1, cfg.paths);
    let mut caches: Vec<_> = if cfg.cache_recourse {
        (0..forecasts.len()).map(|_| ForecastCache::default()).collect()
    } else {
        Vec::new()
    };
    let Some(expected) = next_dispatch_recourse(
        challenge, state, plans, opts, cfg, &forecasts, &incumbent, cfg.mode > 1,
        &mut caches,
    ) else { return incumbent; };
    if expected.network_loss <= cfg.min_loss {
        return incumbent;
    }
    let estimate = |action: &[f64], next: &RecourseValue| -> f64 {
        let parent = action_value(challenge, state, plans, action);
        let value = if cfg.mode == 3 {
            // Fallback mode blends the existing stock valuation with the
            // explicitly reoptimized one-step continuation.
            let immediate = challenge.compute_profit(state, action);
            (1.0 - cfg.strength) * parent + cfg.strength * (immediate + next.continuation)
        } else {
            parent - cfg.strength * next.network_loss
        };
        fleet.map_or(value, |model| value + model.value(challenge, state, action))
    };
    let base_value = estimate(&incumbent, &expected);
    let mut best = None;
    let mut best_value = base_value;
    let mut candidates = vec![base.to_vec(), incumbent.iter().map(|u| 0.75 * u).collect()];
    if cfg.mode > 1 {
        // The next market's line dual prices a unit of battery movement that
        // competes with other batteries. Offer a current feasible schedule
        // tilted toward shifting this movement earlier, then score at true
        // current prices and forecast next prices.
        let mut biased = state.clone();
        for (p, &tilt) in biased.rt_prices.iter_mut().zip(&expected.price_tilt) {
            *p += cfg.strength * tilt.clamp(-16.0, 16.0);
        }
        let segments = opts.live_lp_seg.max(opts.lp_seg).max(1);
        if let Some((action, _)) = lp_exact_dispatch_cached(
            challenge, &biased, plans, segments, Some(geometry), true, true, opts.live_lp_knots,
            None, fleet,
        ) {
            candidates.push(action);
        }
    }
    if cfg.derivative_batteries > 0 && cfg.derivative_price > 0.0 {
        // Price the marginal loss imposed by shared capacity on the next step.
        // Probe a hypothetical stock in the direction with more available movement.
        let mut order: Vec<usize> = (0..challenge.num_batteries).collect();
        let importance = |i: usize| {
            let b = &challenge.batteries[i];
            expected.price_tilt[b.node].abs() * (b.power_charge_mw + b.power_discharge_mw)
        };
        order.sort_by(|&i, &j| importance(j).total_cmp(&importance(i)));
        let mut bump = incumbent.clone();
        let mut nodal = vec![(0.0, 0usize); challenge.network.num_nodes];
        for &i in order.iter().take(cfg.derivative_batteries) {
            let b = &challenge.batteries[i];
            let (lo, hi) = state.action_bounds[i];
            let positive = hi - incumbent[i];
            let negative = incumbent[i] - lo;
            let size = 0.2 * (hi - lo);
            let delta = if positive >= negative { size.min(positive) } else { -size.min(negative) };
            if delta.abs() < 1e-6 { continue; }
            bump[i] = incumbent[i] + delta;
            let probe = next_dispatch_recourse(challenge, state, plans, opts, cfg, &forecasts, &bump, false, &mut caches);
            bump[i] = incumbent[i];
            if let Some(probe) = probe {
                let derivative = (probe.network_loss - expected.network_loss) / (delta * C::DELTA_T);
                nodal[b.node].0 += derivative;
                nodal[b.node].1 += 1;
            }
        }
        let mut biased = state.clone();
        for (price, (sum, count)) in biased.rt_prices.iter_mut().zip(nodal) {
            if count > 0 { *price -= cfg.derivative_price * (sum / count as f64).clamp(-36.0, 36.0); }
        }
        if let Some((action, _)) = lp_exact_dispatch_cached(
            challenge, &biased, plans, opts.live_lp_seg.max(opts.lp_seg).max(1), Some(geometry), true, true, opts.live_lp_knots,
            None, fleet,
        ) { candidates.push(action); }
    }
    if cfg.pair_mode > 0 && t % cfg.pair_stride == 0 {
        let proposals = pair_moves(challenge, state, plans, geometry, cfg, &expected, &incumbent);
        if cfg.pair_mode == 3 {
            if let Some(pair) = proposals.first().filter(|p| is_flow_feasible(challenge, state, &p.action)) {
                if let Some(action) = joint_pair_dispatch(
                    challenge, state, plans, opts, cfg, &forecasts, &incumbent, pair, expected.network_loss,
                ) {
                    candidates.push(action);
                }
            }
        }
        candidates.extend(proposals.into_iter().map(|proposal| proposal.action));
    }
    for alternative in candidates {
        if alternative.iter().zip(&incumbent).all(|(a, b)| (*a - *b).abs() <= 1e-8)
            || !is_flow_feasible(challenge, state, &alternative)
        {
            continue;
        }
        if cfg.mode != 3 {
            let base = action_value(challenge, state, plans, &alternative);
            let upper = fleet.map_or(base, |model| base + model.value(challenge, state, &alternative));
            if upper <= best_value + 1e-8 {
                continue;
            }
        }
        let Some(next) = next_dispatch_recourse(challenge, state, plans, opts, cfg, &forecasts, &alternative, false, &mut caches) else {
            continue;
        };
        let value = estimate(&alternative, &next);
        if value > best_value + 1e-8 {
            best_value = value;
            best = Some(alternative);
        }
    }
    best.unwrap_or(incumbent)
}

fn decide(
    challenge: &Challenge,
    state: &State,
    plans: &[Plan],
    n_samples: usize,
    refill: bool,
) -> Result<Vec<f64>> {
    let t = state.time_step;
    let mut action = vec![0.0; challenge.num_batteries];
    let mut av = vec![0.0; challenge.num_batteries];
    for (i, b) in challenge.batteries.iter().enumerate() {
        let plan = &plans[i];
        let node = plan.node;
        let price = state.rt_prices[node];
        let soc = state.socs[i];
        let (min_b, max_b) = state.action_bounds[i];
        let cap = b.capacity_mwh;
        let eta_c = b.efficiency_charge;
        let eta_d = b.efficiency_discharge;

        let hold_val = interp_v(plan, t + 1, soc);
        let mut best_u = 0.0;
        let mut best_val = hold_val;
        let t1 = t + 1;
        if (plan.g >= 1) & (t1 < plan.h) & (plan.v.len() >= (t1 + 1) * plan.g) & (plan.soc_min <= plan.soc_max) {
            use super::wide::sel;
            let (smin, smax, dsoc) = (plan.soc_min, plan.soc_max, plan.dsoc);
            let gm = (plan.g - 1) as f64;
            let row = &plan.v[t1 * plan.g..(t1 + 1) * plan.g];
            let dt = C::DELTA_T;
            for s in 0..=n_samples {
                let u = min_b + (max_b - min_b) * (s as f64 / n_samples as f64);
                let dsoc_c = eta_c * (-u).max(0.0) * dt;
                let dsoc_d = u.max(0.0) * dt / eta_d;
                let sn = soc + dsoc_c - dsoc_d;
                let sn = if sn < smin { smin } else { sn };
                let soc_next = if sn > smax { smax } else { sn };
                let revenue = u * price * dt;
                let abs_u = u.abs();
                let tx = C::KAPPA_TX * abs_u * dt;
                let db = (abs_u * dt) / cap;
                let deg = C::KAPPA_DEG * db.powf(C::BETA_DEG);
                let sp = sel(u == 0.0, 0.0, revenue - tx - deg);
                let x = (soc_next - smin) / dsoc;
                let x = if x < 0.0 { 0.0 } else { x };
                let x = if x > gm { gm } else { x };
                let g0 = x.floor() as usize;
                let g1 = (g0 + 1).min(plan.g - 1);
                let frac = x - g0 as f64;
                let (v0, v1) = unsafe { (*row.get_unchecked(g0), *row.get_unchecked(g1)) };
                let val = sp + (v0 * (1.0 - frac) + v1 * frac);
                let take = val > best_val;
                best_val = sel(take, val, best_val);
                best_u = sel(take, u, best_u);
            }
        } else {
        for s in 0..=n_samples {
            let u = min_b + (max_b - min_b) * (s as f64 / n_samples as f64);
            let dsoc_c = eta_c * (-u).max(0.0) * C::DELTA_T;
            let dsoc_d = u.max(0.0) * C::DELTA_T / eta_d;
            let soc_next = (soc + dsoc_c - dsoc_d).clamp(plan.soc_min, plan.soc_max);
            let val = step_profit(u, price, cap) + interp_v(plan, t + 1, soc_next);
            if val > best_val {
                best_val = val;
                best_u = u;
            }
        }
        }
        action[i] = best_u.clamp(min_b, max_b);
        av[i] = (best_val - hold_val).max(0.0);
    }
    enforce_flow_feasibility(challenge, state, action, &av, refill)
}

struct Violation {
    line: usize,
    flow: f64,
    amount: f64,
}

fn compute_flows(challenge: &Challenge, state: &State, action: &[f64]) -> Vec<f64> {
    let inj = challenge.compute_total_injections(state, action);
    let nn = challenge.network.num_nodes;
    (0..challenge.network.num_lines)
        .map(|l| super::wide::dot_acc(-0.0, &challenge.network.ptdf[l][..nn], &inj[..nn]))
        .collect()
}

fn most_violated_line(challenge: &Challenge, flows: &[f64]) -> Option<Violation> {
    let lims = &challenge.network.flow_limits;
    if lims.len() >= flows.len() {
        let mut bl = usize::MAX;
        let mut bf = 0.0;
        let mut ba = 0.0;
        for (l, (&flow, &limit)) in flows.iter().zip(&lims[..flows.len()]).enumerate() {
            let v = flow.abs() - limit;
            let take = (v > C::EPS_FLOW * limit) & ((bl == usize::MAX) | (v > ba));
            bl = if take { l } else { bl };
            bf = super::wide::sel(take, flow, bf);
            ba = super::wide::sel(take, v, ba);
        }
        return if bl == usize::MAX { None } else { Some(Violation { line: bl, flow: bf, amount: ba }) };
    }
    let mut best: Option<Violation> = None;
    for (l, &flow) in flows.iter().enumerate() {
        let limit = challenge.network.flow_limits[l];
        let v = flow.abs() - limit;
        if v > C::EPS_FLOW * limit {
            let c = Violation { line: l, flow, amount: v };
            match best {
                Some(ref cur) if c.amount <= cur.amount => {}
                _ => best = Some(c),
            }
        }
    }
    best
}

fn is_flow_feasible(challenge: &Challenge, state: &State, action: &[f64]) -> bool {
    most_violated_line(challenge, &compute_flows(challenge, state, action)).is_none()
}

fn soften(challenge: &Challenge, v: &Violation, action: &mut [f64], av: &[f64]) -> bool {
    let dir = v.flow.signum();
    if dir.abs() <= EPS {
        return false;
    }
    let mut worsening: Vec<(usize, f64, f64)> = Vec::new();
    let mut strength = 0.0;
    for (i, b) in challenge.batteries.iter().enumerate() {
        let ptdf = challenge.network.ptdf[v.line][b.node];
        let sc = dir * (ptdf * action[i]);
        if sc > EPS {
            strength += sc;
            let relief = (dir * ptdf).abs() * action[i].abs();
            let lpr = if relief > EPS {
                av[i].max(0.0) / relief
            } else {
                f64::INFINITY
            };
            worsening.push((i, sc, lpr));
        }
    }
    if worsening.is_empty() || strength <= EPS {
        return false;
    }
    worsening.sort_unstable_by(|a, b| a.2.partial_cmp(&b.2).unwrap_or(std::cmp::Ordering::Equal));
    let mut remaining = v.amount;
    let mut changed = false;
    for (i, contribution, _) in worsening {
        if remaining <= EPS {
            break;
        }
        let cut_frac = (remaining / contribution).clamp(0.0, 1.0);
        if cut_frac <= EPS {
            continue;
        }
        action[i] *= 1.0 - cut_frac;
        remaining -= cut_frac * contribution;
        changed = true;
    }
    changed
}

fn refill_pass(challenge: &Challenge, action: &mut [f64], target: &[f64], av: &[f64], flows: &mut [f64]) {
    let net = &challenge.network;
    let mut order: Vec<(usize, f64)> = (0..action.len())
        .filter(|&i| target[i].abs() > action[i].abs() + EPS)
        .map(|i| (i, av[i].max(0.0) / target[i].abs().max(EPS)))
        .collect();
    order.sort_unstable_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    for (i, _) in order {
        let node = challenge.batteries[i].node;
        let dir = target[i].signum();
        let mut room = target[i].abs() - action[i].abs();
        for ln in 0..net.num_lines {
            let p = net.ptdf[ln][node] * dir;
            if p.abs() <= EPS {
                continue;
            }
            let lim = net.flow_limits[ln];
            let head = if p > 0.0 { lim - flows[ln] } else { lim + flows[ln] } - 1e-9 * lim;
            room = room.min(head.max(0.0) / p.abs());
            if room <= EPS {
                break;
            }
        }
        if room > EPS {
            let new_u = if dir > 0.0 { (action[i] + room).min(target[i]) } else { (action[i] - room).max(target[i]) };
            let du = new_u - action[i];
            action[i] = new_u;
            for ln in 0..net.num_lines {
                flows[ln] += net.ptdf[ln][node] * du;
            }
        }
    }
}

fn enforce_flow_feasibility(
    challenge: &Challenge,
    state: &State,
    mut action: Vec<f64>,
    av: &[f64],
    refill: bool,
) -> Result<Vec<f64>> {
    let net = &challenge.network;
    let mut flows = compute_flows(challenge, state, &action);
    if most_violated_line(challenge, &flows).is_none() { return Ok(action); }
    let target = if refill { action.clone() } else { Vec::new() };
    let mut prev = action.clone();
    let ptdf_min_len = net.ptdf[..net.num_lines].iter().map(|r| r.len()).min().unwrap_or(usize::MAX);
    let mut softened = false;
    for _ in 0..MAX_FLOW_ADJUST_ITERS {
        let Some(v) = most_violated_line(challenge, &flows) else {
            break;
        };
        if !soften(challenge, &v, &mut action, av) {
            break;
        }
        softened = true;
        for (i, b) in challenge.batteries.iter().enumerate() {
            let du = action[i] - prev[i];
            if du != 0.0 && ptdf_min_len > b.node {
                let nl = net.num_lines;
                let rows = &net.ptdf[..nl];
                let fl = &mut flows[..nl];
                unsafe {
                    let m8 = nl - nl % 8;
                    let mut ln = 0;
                    while ln < m8 {
                        for q in 0..8 {
                            *fl.get_unchecked_mut(ln + q) += *rows.get_unchecked(ln + q).get_unchecked(b.node) * du;
                        }
                        ln += 8;
                    }
                    while ln < nl {
                        *fl.get_unchecked_mut(ln) += *rows.get_unchecked(ln).get_unchecked(b.node) * du;
                        ln += 1;
                    }
                }
                prev[i] = action[i];
            } else if du != 0.0 {
                for ln in 0..net.num_lines {
                    flows[ln] += net.ptdf[ln][b.node] * du;
                }
                prev[i] = action[i];
            }
        }
    }
    if refill && softened && most_violated_line(challenge, &flows).is_none() {
        refill_pass(challenge, &mut action, &target, av, &mut flows);
    }
    if is_flow_feasible(challenge, state, &action) {
        return Ok(action);
    }
    let zero = vec![0.0; action.len()];
    if !is_flow_feasible(challenge, state, &zero) {
        return Err(anyhow!("grid infeasible even with zero battery actions"));
    }
    let base = action;
    let (mut low, mut high) = (0.0, 1.0);
    for _ in 0..GLOBAL_SCALE_BSEARCH_ITERS {
        let mid = 0.5 * (low + high);
        let scaled: Vec<f64> = base.iter().map(|u| mid * u).collect();
        if is_flow_feasible(challenge, state, &scaled) {
            low = mid;
        } else {
            high = mid;
        }
    }
    Ok(base.into_iter().map(|u| low * u).collect())
}

fn build_plans_grouped(challenge: &Challenge, grid: usize, iters: usize, step0: f64, prem: &[Vec<f64>], scen: &[Vec<Vec<f64>>], opts: &Opts, plans: Vec<Plan>, nu_prof: &[Vec<f64>]) -> Vec<Plan> {
    let net = &challenge.network;
    let m = challenge.num_batteries;
    let h = challenge.num_steps;
    let l = net.num_lines;
    let dt = C::DELTA_T;
    let exp_path = expected_path(challenge, prem);
    let gate_scen = sample_rt_paths(challenge, opts.gate_k, 0);
    let gate = |p: &[Plan], p_exp: f64| -> f64 {
        if gate_scen.is_empty() {
            p_exp
        } else {
            gate_scen.iter().map(|path| forward_plan(challenge, p, iters, step0, path, opts).1).sum::<f64>() / gate_scen.len() as f64
        }
    };
    let (_, p_exp, acts) = forward_plan(challenge, &plans, iters, step0, &exp_path, opts);
    let p_cur = gate(&plans, p_exp);
    let exo_flow: Vec<Vec<f64>> = (0..h)
        .map(|t| {
            (0..l)
                .map(|ln| (0..net.num_nodes).filter(|&k| k != net.slack_bus).map(|k| net.ptdf[ln][k] * challenge.exogenous_injections[t][k]).sum::<f64>())
                .collect()
        })
        .collect();
    let mut binding = vec![false; l];
    for t in 0..h {
        for ln in 0..l {
            let mut f = exo_flow[t][ln];
            for i in 0..m {
                f += net.ptdf[ln][challenge.batteries[i].node] * acts[t][i];
            }
            if f.abs() >= net.flow_limits[ln] * (1.0 - 1e-3) {
                binding[ln] = true;
            }
        }
    }
    fn find(p: &mut [usize], i: usize) -> usize {
        let mut r = i;
        while p[r] != r {
            r = p[r];
        }
        let mut x = i;
        while p[x] != r {
            let nx = p[x];
            p[x] = r;
            x = nx;
        }
        r
    }
    let theta = opts.grp_theta;
    let mut parent: Vec<usize> = (0..m).collect();
    for ln in 0..l {
        if !binding[ln] {
            continue;
        }
        for sgn in [1.0f64, -1.0] {
            let mut first: Option<usize> = None;
            for i in 0..m {
                if net.ptdf[ln][challenge.batteries[i].node] * sgn >= theta {
                    match first {
                        None => first = Some(i),
                        Some(f0) => {
                            let a = find(&mut parent, f0);
                            let b = find(&mut parent, i);
                            if a != b {
                                parent[b] = a;
                            }
                        }
                    }
                }
            }
        }
    }
    let mut clusters: Vec<Vec<usize>> = vec![Vec::new(); m];
    for i in 0..m {
        let r = find(&mut parent, i);
        clusters[r].push(i);
    }
    let orig = plans.clone();
    let mut out = plans;
    let mut changed = false;
    let nu_opt = if opts.grp == 2 { Some(nu_prof) } else { None };
    for members in clusters.iter().filter(|c| c.len() >= 2 && c.len() <= opts.grp_max) {
        let n = members.len() as f64;
        let cap: f64 = members.iter().map(|&i| challenge.batteries[i].capacity_mwh).sum();
        let share = |i: usize| challenge.batteries[i].capacity_mwh / cap.max(EPS);
        let p = BatParams {
            soc_min: members.iter().map(|&i| challenge.batteries[i].soc_min_mwh).sum(),
            soc_max: members.iter().map(|&i| challenge.batteries[i].soc_max_mwh).sum(),
            cap,
            deg_cap: cap * n.powf(-1.0 / C::BETA_DEG),
            eta_c: members.iter().map(|&i| share(i) * challenge.batteries[i].efficiency_charge).sum(),
            eta_d: members.iter().map(|&i| share(i) * challenge.batteries[i].efficiency_discharge).sum(),
            p_chg: members.iter().map(|&i| challenge.batteries[i].power_charge_mw).sum(),
            p_dis: members.iter().map(|&i| challenge.batteries[i].power_discharge_mw).sum(),
        };
        let mut prices = vec![vec![0.0f64; h]; scen.len().max(1)];
        for &i in members {
            let pi = plan_prices(challenge, i, scen, nu_opt, opts.plan_price_min, opts.nu_scale);
            for kk in 0..pi.len().min(prices.len()) {
                for t in 0..h {
                    prices[kk][t] += share(i) * pi[kk][t];
                }
            }
        }
        let mut caps = vec![(p.p_chg, p.p_dis); h];
        for ln in 0..l {
            if !binding[ln] {
                continue;
            }
            let pbar: f64 = members.iter().map(|&i| share(i) * net.ptdf[ln][challenge.batteries[i].node]).sum();
            if pbar.abs() < theta {
                continue;
            }
            let lim = net.flow_limits[ln];
            for t in 0..h {
                let e = exo_flow[t][ln];
                let (dis_room, chg_room) = if pbar > 0.0 { ((lim - e) / pbar, (lim + e) / pbar) } else { ((lim + e) / -pbar, (lim - e) / -pbar) };
                caps[t].0 = caps[t].0.min((chg_room * opts.grp_relax).max(0.0));
                caps[t].1 = caps[t].1.min((dis_room * opts.grp_relax).max(0.0));
            }
        }
        let vg = build_plan_core(challenge.batteries[members[0]].node, &p, h, grid, &prices, Some(&caps), opts);
        let kf = prices.len() as f64;
        let mut traj = vec![0.0f64; h + 1];
        let mut s: f64 = members.iter().map(|&i| challenge.batteries[i].soc_initial_mwh).sum();
        traj[0] = s;
        for t in 0..h {
            let price = prices.iter().map(|pk| pk[t]).sum::<f64>() / kf;
            let max_chg = ((p.soc_max - s).max(0.0) / (p.eta_c * dt)).min(caps[t].0).max(0.0);
            let max_dis = ((s - p.soc_min).max(0.0) * p.eta_d / dt).min(caps[t].1).max(0.0);
            let mut best_u = 0.0;
            let mut best_v = interp_v(&vg, t + 1, s);
            for j in 0..=opts.samples {
                let u = -max_chg + (max_chg + max_dis) * (j as f64 / opts.samples as f64);
                let sn = (s + p.eta_c * (-u).max(0.0) * dt - u.max(0.0) * dt / p.eta_d).clamp(p.soc_min, p.soc_max);
                let val = step_profit(u, price, p.deg_cap) + interp_v(&vg, t + 1, sn);
                if val > best_v {
                    best_v = val;
                    best_u = u;
                }
            }
            s = (s + p.eta_c * (-best_u).max(0.0) * dt - best_u.max(0.0) * dt / p.eta_d).clamp(p.soc_min, p.soc_max);
            traj[t + 1] = s;
        }
        for &i in members {
            let pl = &mut out[i];
            let others = 1.0 - share(i);
            for t in 0..h {
                let s_o = traj[t] * others;
                let base_v = interp_v(&vg, t, s_o);
                for gi in 0..pl.g {
                    let soc = pl.soc_min + gi as f64 * pl.dsoc;
                    pl.v[t * pl.g + gi] = interp_v(&vg, t, s_o + soc) - base_v;
                }
            }
        }
        changed = true;
    }
    if !changed {
        return out;
    }
    let (_, pe_new, _) = forward_plan(challenge, &out, iters, step0, &exp_path, opts);
    if gate(&out, pe_new) > p_cur { out } else { orig }
}

fn replan_mpc(challenge: &Challenge, state: &State, plans: &[Plan], grid: usize, iters: usize, step0: f64, prem: &[Vec<f64>], scen: &[Vec<Vec<f64>>], opts: &Opts, nu_now: &[f64]) -> Option<Vec<Plan>> {
    let t0 = state.time_step;
    let m = challenge.num_batteries;
    let exp_path = expected_path(challenge, prem);
    let gate_scen = sample_rt_paths(challenge, opts.gate_k, 0);
    let roll = |p: &[Plan]| -> (Vec<Vec<f64>>, f64) {
        let (nu, pe, _) = forward_plan_from(challenge, p, iters, step0, &exp_path, opts, t0, &state.socs, Some(nu_now));
        let val = if gate_scen.is_empty() {
            pe
        } else {
            gate_scen.iter().map(|path| forward_plan_from(challenge, p, iters, step0, path, opts, t0, &state.socs, Some(nu_now)).1).sum::<f64>() / gate_scen.len() as f64
        };
        (nu, val)
    };
    let (mut nu_prof, mut best_p) = roll(plans);
    let nominal: Vec<(f64, f64)> = challenge.batteries.iter().map(|b| (b.power_charge_mw, b.power_discharge_mw)).collect();
    let mut best: Option<Vec<Plan>> = None;
    for _ in 0..opts.mpc_r {
        let cur: Vec<Plan> = (0..m).map(|b| build_plan_eff(challenge, b, grid, scen, &nu_prof, nominal[b], opts)).collect();
        let (nu_k, pk) = roll(&cur);
        let a = opts.nu_damp;
        for t in t0..nu_prof.len() {
            for ln in 0..nu_prof[t].len() {
                nu_prof[t][ln] = (1.0 - a) * nu_prof[t][ln] + a * nu_k[t][ln];
            }
        }
        if pk > best_p {
            best_p = pk;
            best = Some(cur);
        }
    }
    best
}

fn blend_reserve(challenge: &Challenge, grid: usize, nu_prof: &[Vec<f64>], opts: &Opts, mut plans: Vec<Plan>) -> Vec<Plan> {
    let paths = sample_rt_paths(challenge, opts.res_k, 0x77);
    if paths.is_empty() {
        return plans;
    }
    let nu_opt = if nu_prof.iter().any(|r| r.iter().any(|&x| x != 0.0)) { Some(nu_prof) } else { None };
    let kf = paths.len() as f64;
    let w = opts.res_w;
    for i in 0..challenge.num_batteries {
        let b = &challenge.batteries[i];
        let mut acc = vec![0.0f64; plans[i].v.len()];
        for path in &paths {
            let prices = plan_prices(challenge, i, std::slice::from_ref(path), nu_opt, opts.plan_price_min, opts.nu_scale);
            let p = build_plan_priced(challenge, i, grid, &prices, (b.power_charge_mw, b.power_discharge_mw), opts);
            for (a, v) in acc.iter_mut().zip(p.v.iter()) {
                *a += v;
            }
        }
        for (v, a) in plans[i].v.iter_mut().zip(acc.iter()) {
            *v = (1.0 - w) * *v + w * a / kf;
        }
    }
    plans
}

pub fn solve_search_challenge(
    challenge: &Challenge,
    save_solution: &dyn Fn(&Solution) -> Result<()>,
    hyperparameters: &Option<Map<String, Value>>,
    search: Option<&Map<String, Value>>,
) -> Result<()> {
    let Some(search) = search else {
        return solve_challenge(challenge, save_solution, hyperparameters);
    };
    let mut effective = hyperparameters.clone().unwrap_or_default();
    effective.extend(search.iter().map(|(key, value)| (key.clone(), value.clone())));
    solve_challenge(challenge, save_solution, &Some(effective))
}
