use anyhow::Result;
use serde_json::{Map, Value};
use tig_challenges::job_scheduling::{Challenge, Solution};

#[path = "bidirectional.rs"]
mod bidirectional;
#[path = "medium.rs"]
mod medium;
#[path = "high.rs"]
mod high;
#[path = "job_v3.rs"]
mod job_v3;

fn route(challenge: &Challenge) -> fn(
    &Challenge,
    &dyn Fn(&Solution) -> Result<()>,
    &Option<Map<String, Value>>,
) -> Result<()> {
    let routes = &challenge.product_processing_times;
    let Some(first) = routes.first() else {
        return bidirectional::solve_challenge;
    };
    let common_route = routes.iter().skip(1).all(|route| {
        route.len() == first.len() && route.iter().zip(first).all(|(op, reference)| {
            op.len() == reference.len() && op.keys().all(|machine| reference.contains_key(machine))
        })
    });
    if common_route {
        return bidirectional::solve_challenge;
    }
    let operations = routes.iter().flatten();
    let maximum_eligibility = operations.clone().map(|op| op.len()).max().unwrap_or(0);
    if maximum_eligibility == 1 && operations.clone().all(|op| op.len() == 1) {
        return job_v3::solve_challenge;
    }
    if maximum_eligibility <= 1 {
        return bidirectional::solve_challenge;
    }
    let (eligibility, count) = operations.fold((0, 0), |(total, count), op| {
        (total + op.len(), count + 1)
    });
    if eligibility >= 7 * count {
        high::solve_challenge
    } else {
        medium::solve_challenge
    }
}

pub fn solve_challenge(
    challenge: &Challenge,
    save_solution: &dyn Fn(&Solution) -> Result<()>,
    hyperparameters: &Option<Map<String, Value>>,
) -> Result<()> {
    route(challenge)(challenge, save_solution, hyperparameters)
}

pub fn help() {
    println!("Use {} for all five tracks at 5T fuel.", "{}");
}
