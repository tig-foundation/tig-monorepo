// satchel - quadratic knapsack solver.
// Dispatch by (num_items, budget fraction) to a dedicated per-track engine:
// iterated local search + dynamic-programming refinement, with population search
// and an exact branch-and-bound core on the hardest tracks. Randomisation is seeded
// only from the public instance seed. Tuning is read in from_map; defaults ship.

mod exchange;
mod kernels;
pub mod track1;
pub mod track2;
pub mod track3;
pub mod track4;
pub mod track5;

use anyhow::Result;
use serde_json::{Map, Value};
use tig_challenges::knapsack::*;

#[derive(Clone, Debug, Default)]
pub struct Hparams {}

impl Hparams {
    pub fn for_track1() -> Self { Self::default() }
    pub fn for_track2() -> Self { Self::default() }
    pub fn for_track4() -> Self { Self::default() }
    pub fn for_track3() -> Self { Self::default() }
    pub fn for_track5() -> Self { Self::default() }
}

pub fn help() {
    println!("Use 5T and null on all five tracks. Omit hyperparameter overrides.");
}

fn compute_budget_pct(challenge: &Challenge) -> u32 {
    let sum_w: u64 = challenge.weights.iter().map(|&w| w as u64).sum();
    if sum_w > 0 {
        ((challenge.max_weight as u64) * 100 / sum_w) as u32
    } else {
        10
    }
}

pub fn solve_challenge(
    challenge: &Challenge,
    save:      &dyn Fn(&Solution) -> Result<()>,
    hp:        &Option<Map<String, Value>>,
) -> Result<()> {

    let n          = challenge.num_items;
    let budget_pct = compute_budget_pct(challenge);

    let finish = |solution: &Solution| {
        let improved = exchange::improve(challenge, solution);
        save(improved.as_ref().unwrap_or(solution))
    };
    match (n, budget_pct) {
        (1000, b) if b <= 7  => track1::solve(challenge, &finish, hp),
        (1000, b) if b <= 17 => track2::solve(challenge, &finish, hp),
        (1000, _)            => kernels::with_rows(challenge, || track3::solve(challenge, &finish, hp)),

        (5000, b) if b <= 17 => track4::solve(challenge, &finish, hp),
        (5000, _)            => track5::solve(challenge, &finish, hp),

        _ => Err(anyhow::anyhow!(
            "QKBP dispatcher: unknown track config \
             (num_items={}, budget_pct={}). \
             Expected num_items in {{1000, 5000}}.",
            n, budget_pct
        )),
    }

}