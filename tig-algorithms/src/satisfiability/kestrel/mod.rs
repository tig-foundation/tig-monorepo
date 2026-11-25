#![allow(dead_code,unused_variables,unused_mut,unused_imports,non_snake_case,clippy::all)]
pub mod tekinon;
pub mod sp_bcp;
pub mod screen;

use anyhow::Result;
use serde_json::{Map, Value};
use tig_challenges::satisfiability::{Challenge, Solution};

pub fn help() {
    println!("kestrel - SP cluster-screened hybrid multi-restart probSAT, SP-BCP front-end, and register-resident SSE2 SP+SLS");
}

pub fn verified(ch: &Challenge, s: &Solution) -> bool {
    s.variables.len() == ch.num_variables
        && ch.clauses.iter().all(|cl| {
            cl.iter().any(|&lit| {
                let v = lit.unsigned_abs() as usize;
                v > 0 && v <= ch.num_variables && s.variables[v - 1] == (lit > 0)
            })
        })
}

fn finish_with_fallback(ch: &Challenge, save: &dyn Fn(&Solution) -> Result<()>, maybe_sol: Option<Vec<bool>>) -> Result<()> {
    if let Some(vars) = maybe_sol {
        let sol = Solution { variables: vars };
        if verified(ch, &sol) {
            return save(&sol);
        }
    }
    save(&Solution { variables: vec![false; ch.num_variables] })
}

fn t1_checkpoints() -> Vec<(u64, usize, u64, usize)> {
    vec![
        (4_194_304, 21, 0, 0),
        (8_388_608, 18, 0, 0),
        (12_582_912, 11, 0, 0),
        (16_777_216, 10, 0, 0),
        (25_165_824, 8, 0, 0),
        (33_554_432, 7, 0, 0),
        (67_108_864, 4, 0, 0),
        (536_870_912, 1, 0, 0),
    ]
}

fn t2_checkpoints() -> Vec<(u64, usize, u64, usize)> {
    vec![
        (1 << 21, usize::MAX, 0, 0),
        (4_194_304, 43, 0, 0),
        (1 << 23, 27, 1 << 21, 47),
        (16_777_216, 17, 0, 0),
        (29_360_128, 11, 0, 0),
        (1 << 25, 8, 0, 0),
        (1 << 26, 6, 0, 0),
        (109_051_904, 3, 0, 0),
        (1 << 28, 2, 0, 0),
    ]
}

fn valid_3sat_clauses(ch: &Challenge) -> bool {
    ch.num_variables > 0
        && ch.clauses.iter().all(|c| {
            c.len() == 3
                && c.iter().all(|&l| {
                    let v = l.unsigned_abs() as usize;
                    v > 0 && v <= ch.num_variables
                })
        })
}

pub fn solve_challenge(
    ch: &Challenge,
    save: &dyn Fn(&Solution) -> Result<()>,
    _hp: &Option<Map<String, Value>>,
) -> Result<()> {
    let key = (ch.num_variables, ch.clauses.len());
    let seed = u64::from_le_bytes(ch.seed[..8].try_into().unwrap());
    let arm = "inv_ab_hybrid";

    if key == (5000, 21335) {
        let mut p = tekinon::P::for_instance(ch.num_variables, ch.clauses.len());
        p.sp = false;
        p.attempts = 1;
        p.max_flips = 4_000_000_000;
        p.giveup = t1_checkpoints();
        let (x, ok, _st) = tekinon::run_t12_arm(ch, &p, seed, 1.1e-3, arm);
        return finish_with_fallback(ch, save, if ok { Some(x) } else { None });
    }
    if key == (7500, 32002) {
        let mut p = tekinon::P::for_instance(ch.num_variables, ch.clauses.len());
        p.sp = false;
        p.attempts = 1;
        p.max_flips = 3_000_000_000;
        p.giveup = t2_checkpoints();
        let (x, ok, _st) = tekinon::run_t12_arm(ch, &p, seed, 1.2e-3, arm);
        return finish_with_fallback(ch, save, if ok { Some(x) } else { None });
    }
    if key == (10000, 42670) {
        let mut p = sp_bcp::Params::arm(3, false);
        p.trajectories = 2;
        p.max_total_updates = 20_000_000;
        p.max_total_cdcl = 4_000;
        p.max_total_sls = 12_000_000;
        let (cand, _st) = sp_bcp::probe(ch, &p, sp_bcp::seed(ch));
        return finish_with_fallback(ch, save, cand);
    }
    if key == (100000, 415000) {
        let status = tekinon::solve_large_t4(ch, save)?;
        return match status {
            tekinon::C27Status::Solved => Ok(()),
            _ => finish_with_fallback(ch, save, None),
        };
    }
    if key == (100000, 420000) {
        let status = tekinon::solve_large_t5(ch, save)?;
        return match status {
            tekinon::C27Status::Solved => Ok(()),
            _ => finish_with_fallback(ch, save, None),
        };
    }
    if ch.num_variables <= 10_000 {
        if valid_3sat_clauses(ch) {
            let p = tekinon::P::for_instance(ch.num_variables, ch.clauses.len());
            let (x, ok, _st) = tekinon::run_sls_lean(ch, &p, seed);
            finish_with_fallback(ch, save, if ok { Some(x) } else { None })
        } else {
            finish_with_fallback(ch, save, None)
        }
    } else {
        let status = tekinon::solve_large_t4(ch, save)?;
        match status {
            tekinon::C27Status::Solved => Ok(()),
            _ => finish_with_fallback(ch, save, None),
        }
    }
}
