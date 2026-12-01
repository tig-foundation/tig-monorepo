use tig_challenges::satisfiability::Challenge;

#[path = "donor_kernel.rs"]
mod donor_kernel;
#[path = "donor_pairs.rs"]
mod donor_pairs;
#[path = "donor_talos.rs"]
mod donor_talos;
#[path = "donor_v8.rs"]
mod donor_v8;

const DONOR_SEARCH_BUDGET: f64 = 400_000_000_000.0;

fn verified_assignment(challenge: &Challenge, vars: Vec<bool>) -> Option<Vec<bool>> {
    super::is_witness(challenge, &vars).then_some(vars)
}

pub(super) fn solve(challenge: &Challenge) -> Option<Vec<bool>> {
    donor_talos::solve(challenge).or_else(|| donor_v8::solve(challenge))
}

#[path = "track3.rs"]
mod track3;
pub(super) use track3::witness as track3_witness;
