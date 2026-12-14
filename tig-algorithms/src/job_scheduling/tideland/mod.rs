// A precommit selects one algorithm before the route is known. Infer the
// appropriate scheduling method from the route and machine sets themselves.
use anyhow::{ensure, Result};
use fuel::fuel_left;
use serde_json::{Map, Value};
use tig_challenges::job_scheduling::{Challenge, Solution};
mod dispatch;
mod ember_fjsp_engine;
mod ember_hybrid_engine;
mod ember_medium;
mod flow_shop;
mod fuel;
mod hfs_construct;
mod hybrid_flow_shop;
mod infra_shared;
mod job_shop;
mod ordered;
mod preprocess;
mod reference;
mod routes;
mod types;

pub fn help() {
    println!("Automatic routing on all five 50-job scheduling tracks. Leave the parameter map empty by default. On fjsp_high the optional effort accepts 1, 3, or 5 for the search iteration multiplier. A larger value increases runtime and remains subject to the configured fuel limit.");
}

fn common_route(c: &ordered::Challenge) -> bool {
    let Some(first) = c.product_processing_times.first() else {
        return false;
    };
    c.product_processing_times.iter().skip(1).all(|p| {
        first.len() == p.len()
            && first
                .iter()
                .zip(p)
                .all(|(a, b)| a.len() == b.len() && a.keys().all(|m| b.contains_key(m)))
    })
}

pub fn solve_challenge(
    c: &Challenge,
    save: &dyn Fn(&Solution) -> Result<()>,
    hp: &Option<Map<String, Value>>,
) -> Result<()> {
    ensure!(c.num_jobs == 50 && c.num_machines <= 32);
    let alternatives = c
        .product_processing_times
        .iter()
        .flatten()
        .map(|row| row.len())
        .max()
        .unwrap_or(0);
    if alternatives >= 7 {
        let (bound, initial) = dispatch::dispatch(c);
        save(&initial)?;
        let effort = match hp
            .as_ref()
            .and_then(|m| m.get("effort"))
            .and_then(Value::as_u64)
        {
            Some(3) => 3,
            Some(5) => 5,
            _ => 1,
        };
        return routes::flexible(c, save, bound as i32, effort);
    }
    let ordered = ordered::Challenge::from_input(c)?;
    let c = &ordered;
    let shared = common_route(c);
    let fixed = alternatives == 1;
    let initial = if shared && fixed {
        reference::flow_scoring_baseline(c)?
    } else {
        reference::scoring_baseline(c)?
    };
    let limit = c.evaluate_makespan(&initial)?;
    save(&initial)?;
    let record = std::cell::Cell::new(limit);
    let submit = |plan: &Solution| -> Result<()> {
        if let Ok(span) = c.evaluate_makespan(plan) {
            if span < record.get() {
                save(plan)?;
                record.set(span);
            }
        }
        Ok(())
    };
    if !fixed && !shared {
        return ember_medium::solve_seeded(c, &submit, Some(&initial));
    }
    let pre = preprocess::build_pre(c)?;
    let effort = types::EffortConfig::default_effort();
    if !shared {
        return job_shop::solve(c, &submit, &pre, &effort);
    }
    if fixed {
        return flow_shop::solve(c, &submit, &pre, &effort, initial, limit);
    }
    let effort = effort.with_hybrid_flow_shop_iters(100);
    hybrid_flow_shop::solve_seeded(c, &submit, &pre, &effort, None)
}
