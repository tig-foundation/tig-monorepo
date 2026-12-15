use anyhow::Result;
use serde_json::{Map, Value};
use std::cell::Cell;
use tig_challenges::job_scheduling::{Challenge, Solution};

#[path = "high_ember.rs"]
mod ember_high;
#[path = "high_reference.rs"]
mod reference;

pub(super) fn solve_challenge(
    challenge: &Challenge,
    save_solution: &dyn Fn(&Solution) -> Result<()>,
    _hyperparameters: &Option<Map<String, Value>>,
) -> Result<()> {
    let reference = reference::scoring_baseline(challenge)?;
    let best_makespan = Cell::new(challenge.evaluate_makespan(&reference)?);
    save_solution(&reference)?;
    ember_high::solve(challenge, &|candidate| {
        if let Ok(makespan) = challenge.evaluate_makespan(candidate) {
            if makespan < best_makespan.get() {
                save_solution(candidate)?;
                best_makespan.set(makespan);
            }
        }
        Ok(())
    })
}
