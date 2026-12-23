// ea_hybrid: modular c008 solver. One shared engine (common.rs) and one file per track holding
// that track's configuration; dispatch is on the battery count. No hyperparameters.
pub mod common;
pub mod baseline;
pub mod congested;
pub mod multiday;
pub mod dense;
pub mod capstone;

use anyhow::Result;
use serde_json::{Map, Value};
use tig_challenges::energy_arbitrage::*;

pub fn solve_challenge(
    challenge: &Challenge,
    save_solution: &dyn Fn(&Solution) -> Result<()>,
    hyperparameters: &Option<Map<String, Value>>,
) -> Result<()> {
    let _ = hyperparameters;
    match challenge.num_batteries {
        0..=10 => baseline::solve(challenge, save_solution),
        11..=20 => congested::solve(challenge, save_solution),
        21..=40 => multiday::solve(challenge, save_solution),
        41..=60 => dense::solve(challenge, save_solution),
        _ => capstone::solve(challenge, save_solution),
    }
}

pub fn help() {
    println!("ea_hybrid: per-track solvers over a shared congestion-priced stochastic DP engine with rolling shadow-price refit; no hyperparameters.");
}
