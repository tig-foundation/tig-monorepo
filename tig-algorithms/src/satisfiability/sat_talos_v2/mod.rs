// TIG C001 submission: all solver sources are included in this folder.
use anyhow::Result;
use serde_json::{Map, Value};
use tig_challenges::satisfiability::{Challenge, Solution};

mod fuel;
mod track1;
mod track2;
mod track3;
mod track4;
mod track5;

pub fn help() {
    println!(
        "{}",
        r#"sat_talos_v2 — C001 satisfiability
Omit hyperparameters or pass {} to select the following defaults.

Track  Variables  Ratio  Default hyperparameters
T1          5000   4267  {"max_fuel_high":160000000000}
T2          7500   4267  {"max_fuel_high":250000000000}
T3         10000   4267  {"max_fuel_high":155000000000,"rescue_max_fuel_high":100000000000}
T4        100000   4150  {}
T5        100000   4200  {}

T1 accepts max_fuel_high alone as a nonnegative number for the composite's primary
search. Other objects select the compatibility route. It accepts t4_fuel_b (u64)
for the complementary search and max_fuel_high (number), check_interval (usize),
stagnation_limit (usize), max_reinits (usize), sel_variant (u64), and
probe_max_flips (u64) for the fallback. With t4_fuel_b alone, the fallback uses
the cached search.
T2 accepts max_fuel_high (number) for the main search budget.
T3 accepts max_fuel_high (number), rescue_max_fuel_high (nonnegative number), and
check_interval (usize). A valid rescue budget overrides the rescue phase only.
With explicit max_fuel_high alone, the rescue reuses the main budget. If only the
rescue budget is given, the inherited primary budget is 180000000000.
T4 and T5 use instance-derived settings.

Nonempty objects pass directly to each solver. The measured configuration uses
an outer Fuel allowance of 5000000000000 on all tracks. The TIG runtime enforces
that allowance across all phases."#
    );
}

pub fn solve_challenge(
    challenge: &Challenge,
    save_solution: &dyn Fn(&Solution) -> Result<()>,
    hyperparameters: &Option<Map<String, Value>>,
) -> Result<()> {
    let n = challenge.num_variables;
    let m = challenge.clauses.len();
    let defaults;
    let hp = match hyperparameters {
        Some(values) if !values.is_empty() => hyperparameters,
        _ => {
            let mut values = Map::new();
            let primary_fuel = match n {
                ..=5_000 => Some(160_000_000_000_u64),
                5_001..=7_500 => Some(250_000_000_000),
                7_501..=10_000 => {
                    values.insert("rescue_max_fuel_high".into(), Value::from(100_000_000_000_u64));
                    Some(155_000_000_000)
                }
                _ => None,
            };
            if let Some(fuel) = primary_fuel {
                values.insert("max_fuel_high".into(), Value::from(fuel));
            }
            defaults = Some(values);
            &defaults
        }
    };

    if n <= 5_000 {
        track1::solve_challenge(challenge, save_solution, hp)
    } else if n <= 7_500 {
        track2::solve_challenge(challenge, save_solution, hp)
    } else if n <= 10_000 {
        track3::solve_challenge(challenge, save_solution, hp)
    } else if (m as f64) / (n.max(1) as f64) < 4.175 {
        track4::solve_challenge(challenge, save_solution, hp)
    } else {
        track5::solve_challenge(challenge, save_solution, hp)
    }
}
