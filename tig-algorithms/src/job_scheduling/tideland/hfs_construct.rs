#![allow(dead_code)]
use anyhow::Result;
use super::ordered::Challenge;
use tig_challenges::job_scheduling::Solution;

pub fn construct(
    _challenge: &Challenge,
    _save_solution: &dyn Fn(&Solution) -> Result<()>,
    _iters: usize,
) -> Result<()> {
    Ok(())
}
