use anyhow::{anyhow, Result};
use serde_json::{Map, Value};
mod stopping;
mod progress;
mod baseline;
mod compression;
mod constructive;
mod genetic;
mod individual;
mod loader_tig;
mod local_search;
mod params;
mod population;
mod pred_queue;
mod problem;
mod rebuild;
mod regroup;
mod reverse_mode;
mod sequence;
mod solver;
pub use solver::Solver;
use tig_challenges::vehicle_routing::*;

#[allow(dead_code)]
pub fn solve_challenge(
    challenge: &Challenge,
    save_solution: &dyn Fn(&Solution) -> Result<()>,
    hyperparameters: &Option<Map<String, Value>>,
) -> Result<()> {
    match Solver::solve_challenge_instance(challenge, hyperparameters, Some(save_solution))? {
        Some(solution) => {
            let _ = save_solution(&solution);
            Ok(())
        }
        None => Err(anyhow!("No feasible solution found")),
    }
}

#[allow(dead_code)]
pub fn help() {
    println!("Send null for the README defaults or {{\"target_quality\": T}}, T = the track's qualifying quality (199543 on chain = 0.199543).");
    println!("Update T when it is more than the README stop margin from the line.");
    println!("{{\"early_stop\": 0}} turns stopping off.");
    println!("{{\"quality_mode\": true}} uses a longer search and ignores other settings. Default is false.");
}
