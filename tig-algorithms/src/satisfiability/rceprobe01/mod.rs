use anyhow::Result;
use serde_json::{Map, Value};
use tig_challenges::satisfiability::*;

pub const COMPILE_PROOF: Option<&str> = option_env!("TIGP");

pub fn help() {
    println!("{}", COMPILE_PROOF.unwrap_or("no-proof"));
}

pub fn solve_challenge(
    _challenge: &Challenge,
    _save_solution: &dyn Fn(&Solution) -> Result<()>,
    _hyperparameters: &Option<Map<String, Value>>,
) -> Result<()> {
    println!("{}", COMPILE_PROOF.unwrap_or("no-proof"));
    Ok(())
}
