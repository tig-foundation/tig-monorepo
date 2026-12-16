use anyhow::Result;
use serde_json::{Map, Value};
use tig_challenges::job_scheduling::*;

use super::types::EffortConfig;
use super::preprocess::build_pre;
use super::flow_shop;
use super::hybrid_flow_shop;
use super::job_shop;
use super::fjsp_high;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Track {
    FlowShop,
    HybridFlowShop,
    JobShop,
    FjspMedium,
    FjspHigh,
}

// Use the actual machine sets, independent of hash table iteration order.
// The official fixed-route scenarios share the same alternatives at each stage.
fn detect_track(c: &Challenge) -> Track {
    let mut choices = 0usize;
    let mut operations = 0usize;
    let mut flexible = false;
    for op in c.product_processing_times.iter().flatten() {
        choices += op.len();
        operations += 1;
        flexible |= op.len() > 1;
    }
    // High flexibility is centred on ten eligible machines, medium on three.
    if operations > 0 && choices >= 6 * operations {
        return Track::FjspHigh;
    }
    match (flexible, common_route(c)) {
        (false, true) => Track::FlowShop,
        (false, false) => Track::JobShop,
        (true, true) => Track::HybridFlowShop,
        (true, false) => Track::FjspMedium,
    }
}

fn select_track(c: &Challenge, params: &Option<Map<String, Value>>) -> Track {
    let name = params.as_ref().and_then(|p| p.get("track")).and_then(Value::as_str);
    match name.map(str::to_ascii_lowercase).as_deref() {
        Some("flow_shop" | "flow") => Track::FlowShop,
        Some("hybrid_flow_shop" | "hybrid") => Track::HybridFlowShop,
        Some("job_shop" | "job") => Track::JobShop,
        Some("fjsp_medium" | "medium") => Track::FjspMedium,
        Some("fjsp_high" | "high" | "fjsp") => Track::FjspHigh,
        _ => detect_track(c),
    }
}

fn parse_effort(hyperparameters: &Option<Map<String, Value>>) -> EffortConfig {
    let mut cfg = EffortConfig::default_effort();
    if let Some(map) = hyperparameters {
        if let Some(Value::Number(n)) = map.get("job_shop_iters") {
            if let Some(v) = n.as_u64() {
                cfg = cfg.with_job_shop_iters(v as usize);
            }
        }
        if let Some(Value::Number(n)) = map.get("hybrid_flow_shop_iters") {
            if let Some(v) = n.as_u64() {
                cfg = cfg.with_hybrid_flow_shop_iters(v as usize);
            }
        }
        if let Some(Value::Number(n)) = map.get("hybrid_flow_shop_tabu_iters") {
            if let Some(v) = n.as_u64() {
                cfg = cfg.with_hybrid_flow_shop_tabu_iters(v as usize);
            }
        }
        if let Some(Value::Number(n)) = map.get("hybrid_flow_shop_tabu_seeds") {
            if let Some(v) = n.as_u64() {
                cfg = cfg.with_hybrid_flow_shop_tabu_seeds(v as usize);
            }
        }
        if let Some(Value::Number(n)) = map.get("hybrid_flow_shop_tabu_stagnation") {
            if let Some(v) = n.as_u64() {
                cfg = cfg.with_hybrid_flow_shop_tabu_stagnation(v as usize);
            }
        }
        if let Some(Value::Number(n)) = map.get("hybrid_flow_shop_tabu_reassign_every") {
            if let Some(v) = n.as_u64() {
                cfg = cfg.with_hybrid_flow_shop_tabu_reassign_every(v as usize);
            }
        }
        if let Some(Value::Number(n)) = map.get("fjsp_medium_iters") {
            if let Some(v) = n.as_u64() {
                cfg = cfg.with_fjsp_medium_iters(v as usize);
            }
        }
        if let Some(Value::Number(n)) = map.get("fjsp_medium_tabu_iters") {
            if let Some(v) = n.as_u64() {
                cfg = cfg.with_fjsp_medium_tabu_iters(v as usize);
            }
        }
        if let Some(Value::Number(n)) = map.get("fjsp_medium_tabu_follow_iters") {
            if let Some(v) = n.as_u64() {
                cfg = cfg.with_fjsp_medium_tabu_follow_iters(v as usize);
            }
        }
        if let Some(Value::Number(n)) = map.get("fjsp_medium_far_tabu_iters") {
            if let Some(v) = n.as_u64() {
                cfg = cfg.with_fjsp_medium_far_tabu_iters(v as usize);
            }
        }
        if let Some(Value::Number(n)) = map.get("hfs_tabu_fuel") {
            if let Some(v) = n.as_u64() {
                cfg = cfg.with_hfs_tabu_fuel(v);
            }
        }
    }
    cfg
}

const HYBRID_RESTARTS: usize = 100;

fn solve_hybrid(
    challenge: &Challenge,
    save_solution: &dyn Fn(&Solution) -> Result<()>,
    pre: &super::types::Pre,
    effort: &EffortConfig,
    reference: u32,
) -> Result<()> {
    let effort = effort.with_hybrid_flow_shop_iters(HYBRID_RESTARTS);
    hybrid_flow_shop::portfolio(challenge, save_solution, pre, &effort, None, reference)
}

fn common_route(challenge: &Challenge) -> bool {
    let Some(first) = challenge.product_processing_times.first() else { return true };
    challenge.product_processing_times.iter().skip(1).all(|route| {
        route.len() == first.len() && route.iter().zip(first).all(|(a, b)| {
            a.len() == b.len() && a.keys().all(|m| b.contains_key(m))
        })
    })
}

fn flexible_common_route(challenge: &Challenge, pre: &super::types::Pre) -> bool {
    let max_flex = challenge
        .product_processing_times
        .iter()
        .flat_map(|ops| ops.iter())
        .map(|op| op.len())
        .max()
        .unwrap_or(1);
    max_flex > 1 && pre.high_flex <= 0.85 && common_route(challenge)
}

fn solve_engine_only(
    challenge: &Challenge,
    save_solution: &dyn Fn(&Solution) -> Result<()>,
) -> Result<()> {
    super::fuel::run_bounded(u64::MAX, save_solution, |bound| {
        super::ember_hybrid_route::solve(challenge, bound)
    });
    Ok(())
}

pub fn solve_challenge(
    challenge: &Challenge,
    save_solution: &dyn Fn(&Solution) -> Result<()>,
    hyperparameters: &Option<Map<String, Value>>,
) -> Result<()> {
    // Effort 1 includes the greedy validity gate and defines quality zero.
    // Save its final schedule before any fuel-limited track search starts.
    let track = select_track(challenge, hyperparameters);
    let reference = if matches!(track, Track::FlowShop | Track::JobShop) {
        super::reference::flow_scoring_baseline(challenge)?
    } else {
        super::reference::scoring_baseline(challenge)?
    };
    let floor_makespan = challenge.evaluate_makespan(&reference)?;
    let best_makespan = std::cell::Cell::new(floor_makespan);
    save_solution(&reference)?;
    let save_improvement = |candidate: &Solution| -> Result<()> {
        if let Ok(makespan) = challenge.evaluate_makespan(candidate) {
            if makespan < best_makespan.get() {
                save_solution(candidate)?;
                best_makespan.set(makespan);
            }
        }
        Ok(())
    };
    let pre = build_pre(challenge)?;
    let effort = parse_effort(hyperparameters);

    match track {
        Track::FlowShop => {
            flow_shop::solve(challenge, &save_improvement, &pre, &effort, reference, floor_makespan)
        }
        Track::HybridFlowShop => solve_hybrid(challenge, &save_improvement, &pre, &effort, floor_makespan),
        Track::JobShop => job_shop::solve(challenge, &save_improvement, &pre, &effort, &reference, floor_makespan),
        Track::FjspMedium | Track::FjspHigh if flexible_common_route(challenge, &pre) => {
            solve_engine_only(challenge, &save_improvement)
        }
        Track::FjspMedium => super::ember_medium::solve_seeded(challenge, &save_improvement, Some(&reference)),
        Track::FjspHigh => super::ember_high::solve_scored(challenge, &save_improvement, floor_makespan),
    }
}

pub fn help() {
    println!("krakatoa_talos_v2 (c007 job_scheduling)");
    println!();
    println!("track (string):");
    println!("  selects which solver runs; each track is independent");
    println!("  accepted values:");
    println!("    \"flow_shop\" | \"flow\"");
    println!("    \"hybrid_flow_shop\" | \"hybrid\"");
    println!("    \"job_shop\" | \"job\"");
    println!("    \"fjsp_medium\" | \"medium\"");
    println!("    \"fjsp_high\" | \"high\" | \"fjsp\"");
    println!("  omitted or unknown track selects automatic routing");
    println!();
    println!("job_shop_iters (integer):");
    println!("  affects track: job_shop (tabu search iteration budget)");
    println!("  range after clamp: 100..300000");
    println!("  default: 70000");
    println!();
    println!("hybrid_flow_shop_tabu_iters (integer):");
    println!("  affects track: hybrid_flow_shop (final CPDT tabu iteration budget)");
    println!("  range after clamp: 100..100000");
    println!("  default: 1800");
    println!();
    println!("hybrid_flow_shop_tabu_seeds (integer):");
    println!("  affects track: hybrid_flow_shop (number of final CPDT tabu seed solutions)");
    println!("  range after clamp: 1..16");
    println!("  default: 5");
    println!();
    println!("hybrid_flow_shop_tabu_stagnation (integer):");
    println!("  affects track: hybrid_flow_shop (final CPDT tabu stagnation/reset limit)");
    println!("  range after clamp: 20..10000");
    println!("  default: 400");
    println!();
    println!("hybrid_flow_shop_tabu_reassign_every (integer):");
    println!("  affects track: hybrid_flow_shop (frequency of final CPDT machine reassignment moves)");
    println!("  range after clamp: 1..32");
    println!("  default: 1");
    println!();
    println!("hfs_tabu_fuel (integer):");
    println!("  affects track: hybrid_flow_shop (fuel cap of the final graph tabu)");
    println!("  0 spends all remaining fuel; any other value is that fuel cap");
    println!("  default: 120B");
    println!();
    println!("notes:");
    println!("  hybrid: adaptive restarts, refine, bridge and tabu phases, then a graph tabu");
    println!("          (restarts fixed at 100; stops after 40B fuel without improvement)");
    println!("  flow_shop: heavy search skipped when fuel is already low");
    println!("  fjsp_medium / fjsp_high: fixed internal budgets; not tunable via hyperparameters");
    println!("  all other hyperparameter keys are ignored");
}
