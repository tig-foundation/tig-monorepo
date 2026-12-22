use anyhow::Result;
use serde_json::{Map, Value};
use tig_challenges::job_scheduling::{Challenge, Solution};

#[path = "flow.rs"]
mod flow;
#[path = "high.rs"]
mod high;
#[path = "high_reference.rs"]
mod high_reference;
#[path = "hybrid.rs"]
mod hybrid;
#[path = "job_v3.rs"]
mod job_v3;
#[path = "medium.rs"]
mod medium;
#[path = "splice.rs"]
mod splice;
use high_reference::{greedy_baseline, scoring_baseline};
extern "C" {
    #[allow(non_upper_case_globals)]
    static __fuel_remaining: u64;
}
#[inline]
fn fuel_left() -> u64 {
    unsafe { core::ptr::read_volatile(&__fuel_remaining) }
}
#[derive(Clone, Copy, PartialEq, Eq)]
enum Family {
    High,
    Medium,
    Flow,
    Hybrid,
    Job,
}

impl Family {
    fn detect(c: &Challenge) -> Self {
        let routes = &c.product_processing_times;
        let common = routes.first().is_some_and(|first| {
            routes.iter().skip(1).all(|route| {
                route.len() == first.len()
                    && route.iter().zip(first).all(|(op, other)| {
                        op.len() == other.len() && op.keys().all(|m| other.contains_key(m))
                    })
            })
        });
        let mut count = 0;
        let mut choices = 0;
        let mut rigid = true;
        for op in routes.iter().flatten() {
            count += 1;
            choices += op.len();
            rigid &= op.len() == 1;
        }
        match (common, rigid) {
            (true, true) => Self::Flow,
            (true, false) => Self::Hybrid,
            (false, true) => Self::Job,
            _ if choices >= 7 * count => Self::High,
            _ => Self::Medium,
        }
    }
}

pub fn solve_challenge(
    challenge: &Challenge,
    save_solution: &dyn Fn(&Solution) -> Result<()>,
    hyperparameters: &Option<Map<String, Value>>,
) -> Result<()> {
    let initial = greedy_baseline(challenge)?;
    let best = std::cell::Cell::new(challenge.evaluate_makespan(&initial)?);
    save_solution(&initial)?;
    let keep = |candidate: &Solution| {
        let Ok(span) = challenge.evaluate_makespan(candidate) else {
            return Ok(());
        };
        if span < best.get() {
            save_solution(candidate)?;
            best.set(span);
        }
        Ok(())
    };
    let stage = hyperparameters
        .as_ref()
        .and_then(|params| params.get("stage"))
        .and_then(Value::as_str);
    if stage == Some("start") || fuel_left() < 2_000_000_000 {
        return Ok(());
    }
    let family = Family::detect(challenge);
    if stage == Some("short") {
        let state = flow::cut::Best::new(challenge, &keep);
        state.offer(&initial)?;
        return state.refine(0, !matches!(family, Family::Flow | Family::Job));
    }
    let solve = match family {
        Family::High => high::solve_challenge,
        Family::Medium => medium::solve_challenge,
        Family::Job => job_v3::solve_challenge,
        Family::Flow => {
            let screen = !matches!(stage, Some("donor" | "full"));
            return flow::solve_challenge(challenge, &keep, hyperparameters, &initial, best.get(), screen);
        }
        Family::Hybrid => hybrid::solve_challenge,
    };
    solve(challenge, &keep, hyperparameters)
}

pub fn help() {
    println!("Use {{}} for all five tracks at 5T fuel.");
}
