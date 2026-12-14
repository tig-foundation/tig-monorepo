// T2 uses the same small-instance engine with a different search budget.
use anyhow::Result;
use serde_json::{Map, Value};
use tig_challenges::knapsack::{Challenge, Solution};

pub fn solve(
    challenge: &Challenge,
    save: &dyn Fn(&Solution) -> Result<()>,
    _hp: &Option<Map<String, Value>>,
) -> Result<()> {
    save(&super::track1::oriented::run(challenge, true))
}
