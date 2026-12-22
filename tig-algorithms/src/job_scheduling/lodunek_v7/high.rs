use anyhow::Result;
use serde_json::{Map, Value};
use tig_challenges::job_scheduling::{Challenge, Solution};

#[path = "high_ember.rs"]
mod ember_high;
#[path = "relocate.rs"]
mod relocate;

pub(super) fn solve_challenge(
    challenge: &Challenge,
    save_solution: &dyn Fn(&Solution) -> Result<()>,
    hyperparameters: &Option<Map<String, Value>>,
) -> Result<()> {
    let reference = super::scoring_baseline(challenge)?;
    let floor = challenge.evaluate_makespan(&reference)?;
    save_solution(&reference)?;
    let span = std::cell::Cell::new(floor);
    let incumbent = std::cell::RefCell::new(reference);
    let stage = hyperparameters
        .as_ref()
        .and_then(|m| m.get("stage"))
        .and_then(Value::as_str);
    let screen = (!matches!(stage, Some("donor" | "full")) && challenge.num_jobs == 50).then_some(floor);
    ember_high::solve(challenge, screen, &|candidate| {
        if let Ok(makespan) = challenge.evaluate_makespan(candidate) {
            if makespan < span.get() {
                save_solution(candidate)?;
                span.set(makespan);
                incumbent.replace(candidate.clone());
            }
        }
        Ok(())
    })?;
    polish(
        challenge,
        incumbent.into_inner(),
        span.get(),
        Some(floor),
        hyperparameters,
        save_solution,
    )
}

pub(super) fn polish(
    challenge: &Challenge,
    seed: Solution,
    span: u32,
    high_reference: Option<u32>,
    hyperparameters: &Option<Map<String, Value>>,
    save_solution: &dyn Fn(&Solution) -> Result<()>,
) -> Result<()> {
    let stage = hyperparameters
        .as_ref()
        .and_then(|m| m.get("stage"))
        .and_then(Value::as_str);
    if stage == Some("donor") || super::fuel_left() < 500_000_000 {
        return Ok(());
    }
    let (rounds, budget) = match high_reference {
        Some(floor)
            if (907_000 * floor as u64..=924_000 * floor as u64)
                .contains(&(1_000_000 * span as u64)) =>
        {
            (160, 2_400_000_000)
        }
        Some(_) => (48, 750_000_000),
        None => (280, 5_000_000_000),
    };
    let reserve = super::fuel_left().saturating_sub(budget).max(300_000_000);
    let Some((new_span, candidate)) = relocate::repair(
        challenge,
        seed,
        span,
        rounds,
        high_reference.is_some(),
        reserve,
    ) else {
        return Ok(());
    };
    if new_span < span && challenge.evaluate_makespan(&candidate).ok() == Some(new_span) {
        save_solution(&candidate)?;
    }
    Ok(())
}
