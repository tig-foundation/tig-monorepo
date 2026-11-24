use anyhow::{anyhow, Result};
use serde_json::{Map, Value};
use tig_challenges::energy_arbitrage::*;

pub mod hyperparameters;
pub mod kernels;
pub mod linepulse_engine;
pub mod talos_t1;
pub mod track_t1;
pub mod track_t3;
pub mod track_t5;
pub mod wasserwert;
pub mod wide;

// stormvault3 = stormvault2 with s=baseline solved by energy_talos_v1's baseline engine (c008_a060, talos_t1.rs, copied unchanged).
// stormvault2 = stormvault (harimox by tilk, re-routed, new per-track defaults) with s=multiday solved by
// linepulse's engine (c008_a058, linepulse_engine.rs, copied unchanged). harimox's engine files are unchanged.
//
//  track      batteries  harimox engine   stormvault3 engine + defaults (on top of the engine's harimox defaults)
//  baseline     <= 15    track_t1         talos_t1 (energy_talos_v1's track_t1) + harimox track_t1 defaults; engine 1 = track_t1
//  congested   16-30     wasserwert       track_t3
//  multiday    31-50     track_t3         linepulse_engine (no hyperparameters); engine 3 = track_t3 + TRACK_MULTIDAY
//  dense       51-80     wasserwert       track_t5 + TRACK_DENSE
//  capstone    81-150    track_t5         track_t5 + TRACK_CAPSTONE
//
// Every hyperparameter stays overridable: a key sent by the runner always wins over these defaults.
// Optional hyperparameter "engine" (1 = track_t1, 2 = wasserwert, 3 = track_t3, 5 = track_t5, 6 = linepulse_engine, 7 = talos_t1)
// forces an engine; the track defaults below are then still applied for the instance's track.
// linepulse_engine ignores every hyperparameter.

use hyperparameters::{f, n};

// ---- per-track defaults (stormvault2, unchanged in stormvault3) ---------------------------------------------------------------
fn track_multiday() -> Vec<(&'static str, Value)> {
    vec![
        ("dp_soc_cap", n(15)),
        ("ct_decay", n(1)),
        ("ct_eta", f(0.02)),
        ("ct_fit_levels", n(13)),
        ("ct_rebuild", n(10)),
        ("ct_replan", n(20)),
        ("ct_rounds", n(60)),
        ("dp_action_levels", n(9)),
    ]
}

fn track_dense() -> Vec<(&'static str, Value)> {
    vec![("rt_prem_scale", f(1.0))]
}

fn track_capstone() -> Vec<(&'static str, Value)> {
    vec![
        ("rt_prem_scale", f(1.0)),
        ("dp_action_levels", n(9)),
        ("dp_power_scale", f(0.45)),
        ("dp_soc_levels", n(29)),
        ("dp_value_curv_coef", f(0.75)),
        ("pilot_gamma", f(0.6)),
        ("pilot_prem_scale", f(0.8)),
        ("pilot_prem_win", n(1)),
        ("pilot_soc_levels", n(25)),
        ("policy_action_levels", n(69)),
        ("prem_split", f(0.3)),
    ]
}
// -----------------------------------------------------------------------------------------------------

fn merge_hp(
    user_hp: &Option<Map<String, Value>>,
    defaults: Vec<(&str, Value)>,
) -> Option<Map<String, Value>> {
    let mut m = user_hp.clone().unwrap_or_default();
    for (k, v) in defaults {
        m.entry(k.to_string()).or_insert(v);
    }
    Some(m)
}

pub fn solve_challenge(
    challenge: &Challenge,
    save_solution: &dyn Fn(&Solution) -> Result<()>,
    user_hp: &Option<Map<String, Value>>,
) -> Result<()> {
    let (default_engine, track_defaults) = match challenge.num_batteries {
        nb if nb <= 15 => (7, vec![]),
        nb if nb <= 30 => (3, vec![]),
        nb if nb <= 50 => (6, track_multiday()),
        nb if nb <= 80 => (5, track_dense()),
        nb if nb <= 150 => (5, track_capstone()),
        nb => return Err(anyhow!("stormvault3: unsupported num_batteries={}", nb)),
    };
    let engine = user_hp
        .as_ref()
        .and_then(|m| m.get("engine"))
        .and_then(|v| v.as_u64())
        .map(|v| v as usize)
        .unwrap_or(default_engine);
    let hp = merge_hp(user_hp, track_defaults);
    match engine {
        1 => {
            let hp = merge_hp(&hp, hyperparameters::track_t1_defaults());
            track_t1::solve_challenge(challenge, save_solution, &hp)
        }
        3 => {
            let hp = merge_hp(&hp, hyperparameters::track_t3_defaults());
            track_t3::solve_challenge(challenge, save_solution, &hp)
        }
        5 => {
            let hp = merge_hp(&hp, hyperparameters::track_t5_defaults());
            track_t5::solve_challenge(challenge, save_solution, &hp)
        }
        6 => linepulse_engine::solve_challenge(challenge, save_solution, &hp),
        7 => {
            let hp = merge_hp(&hp, hyperparameters::track_t1_defaults());
            talos_t1::solve_challenge(challenge, save_solution, &hp)
        }
        _ => wasserwert::solve_challenge(challenge, save_solution, &hp),
    }
}

pub fn help() {
    println!("stormvault3 - send {{}} or null on every track; s=multiday runs linepulse_engine (no hyperparameters),");
    println!("s=baseline runs talos_t1 (energy_talos_v1's baseline engine, harimox track_t1 keys apply; engine 1 = old path),");
    println!("every harimox hyperparameter still applies to the other engines, see README.md.");
}
