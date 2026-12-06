// TIG VRPTW track dispatcher. The three largest sizes share the decomposition engine.
use anyhow::Result;
use serde_json::{Map, Value};
use tig_challenges::vehicle_routing::{Challenge, Solution};
#[allow(dead_code)]
mod track_600;
#[allow(dead_code)]
mod track_800;
#[allow(dead_code)]
mod track_1000;
mod route_cycles;
mod repair;

// Mirror the live benchmark profiles for null hyperparameters. Explicit values
// replace individual defaults, including within nested search phases.
fn resolved_hyperparameters(
    num_nodes: usize,
    supplied: &Option<Map<String, Value>>,
) -> Option<Map<String, Value>> {
    let profile = match num_nodes {
        600 => r#"{"allow_swap3":true,"decomp_nb_phases":8,"decomp_target_size":200,"exploration_level":4,"granularity":30,"granularity2":40,"max_credit_deterioration":20,"swapstar_capa_filter":0.5}"#,
        800 => r#"{"allow_swap3":true,"decomp_nb_phases":30,"decomp_target_size":200,"exploration_level":4,"granularity":32,"granularity2":40,"max_credit_deterioration":15,"swapstar_capa_filter":0.45}"#,
        1000 => r#"{"allow_swap3":true,"exploration_level":4}"#,
        2000 | 3000 => r#"{"allow_swap3":true,"exploration_level":4,"decomp_nb_phases":4,"decomp_target_size":200,"granularity":30,"granularity2":40}"#,
        _ => return supplied.clone(),
    };
    let mut merged: Map<String, Value> =
        serde_json::from_str(profile).expect("valid built-in VRPTW benchmark profile");
    if let Some(overrides) = supplied {
        for (key, value) in overrides {
            merged.insert(key.clone(), value.clone());
        }
    }
    Some(merged)
}

pub fn solve_challenge(
    challenge: &Challenge,
    save_solution: &dyn Fn(&Solution) -> Result<()>,
    hyperparameters: &Option<Map<String, Value>>,
) -> Result<()> {
    if matches!(challenge.num_nodes, 600 | 800 | 1000 | 2000 | 3000) {
        Solver::solve_challenge_instance(challenge, hyperparameters, Some(save_solution))?
            .ok_or_else(|| anyhow::anyhow!("No feasible solution found"))?;
        return Ok(());
    }
    let hyperparameters = resolved_hyperparameters(challenge.num_nodes, hyperparameters);
    match challenge.num_nodes {
        600 => track_600::solve_challenge(challenge, save_solution, &hyperparameters),
        800 => track_800::solve_challenge(challenge, save_solution, &hyperparameters),
        1000 | 2000 | 3000 => track_1000::solve_challenge(challenge, save_solution, &hyperparameters),
        // Preserve legacy auxiliary sizes with their original root gates.
        _ => track_600::solve_challenge(challenge, save_solution, &hyperparameters),
    }
}

fn dist_from_quality(baseline: i64, quality_ppm: i64) -> i64 {
    (baseline * (1_000_000 - quality_ppm) + baseline / 2) / 1_000_000
}

fn enrich_with_stops(
    base: &Option<Map<String, Value>>,
    baseline: i64,
    target_ppm: i64,
    num_nodes: usize,
) -> Option<Map<String, Value>> {
    let mut map = base.clone().unwrap_or_default();
    if map.get("early_stop").and_then(Value::as_f64) == Some(0.0) {
        return Some(map);
    }
    // For 1000-node, track_1000 has its own GainStop mechanism that is DISABLED when
    // stop_distance != 0. Skip enrichment so GainStop can operate normally.
    if num_nodes == 1000 {
        return Some(map);
    }
    let buffer = match num_nodes { 2000 => 2_000, 3000 => 900, _ => 0 };
    if matches!(num_nodes, 2000 | 3000) {
        map.insert("route_reference".into(), Value::from(baseline));
    }
    let stop_dist = dist_from_quality(baseline, target_ppm + buffer);
    map.entry("stop_distance".to_owned()).or_insert(Value::from(stop_dist));
    map.entry("fuel_use".to_owned()).or_insert(Value::from(1.0f64));
    if matches!(num_nodes, 600 | 800) {
        if num_nodes == 600 {
            map.entry("nb_master_starts".to_owned()).or_insert(Value::from(1usize));
        }
        map.insert("pace_baseline".into(), Value::from(baseline));
    }
    Some(map)
}

// The remaining improvement observed during decomposition falls roughly
// inversely with work. Recheck after each complete phase, retaining a
// feasibility-checked incumbent and reserving extra work for close misses.
fn beyond_reach(baseline: i64, cost: i64, stop: i64, spent: u64, nodes: usize, recent_gain: i64) -> bool {
    if baseline <= 0 || stop <= 0 || spent < 14_000_000_000 {
        return false;
    }
    let work = (spent / 1_000_000_000) as i64;
    // Give the first sweep more latitude. The residual attainable gain
    // contracts once the initial route assignment has been refined.
    let gain_scale = if nodes == 600 {
        if work <= 25 { 465_000 } else { 425_000 }
    } else { 610_000 };
    // Recent gains distinguish an improving assignment from a plateau.
    // Clip the bonus so the large initial construction gain decays quickly.
    let momentum = (recent_gain * 1_000_000 / baseline).clamp(0, 4_000);
    let remaining = gain_scale / work + 1_500 + momentum;
    (cost - stop) * 1_000_000 > remaining * baseline
}

pub struct Solver;
impl Solver {
    pub fn solve_challenge_instance(
        challenge: &Challenge,
        hyperparameters: &Option<Map<String, Value>>,
        save_solution: Option<&dyn Fn(&Solution) -> Result<()>>,
    ) -> Result<Option<Solution>> {
        Self::run_profile(challenge, hyperparameters, save_solution, false)
    }

    fn run_profile(
        challenge: &Challenge,
        hyperparameters: &Option<Map<String, Value>>,
        save_solution: Option<&dyn Fn(&Solution) -> Result<()>>,
        alternate: bool,
    ) -> Result<Option<Solution>> {
        let requested = hyperparameters;
        let hyperparameters = resolved_hyperparameters(challenge.num_nodes, hyperparameters);
        if matches!(challenge.num_nodes, 600 | 800 | 1000 | 2000 | 3000) {
            let (baseline, target_ppm) = track_1000::baseline_for_stopping(challenge);
            let target_ppm = if matches!(challenge.num_nodes, 600 | 800) {
                let target = requested.as_ref().and_then(|m| m.get("target_quality"))
                    .and_then(Value::as_f64).filter(|x| x.is_finite() && *x > 0.0 && *x <= 1_000_000.0)
                    .map(|x| if x <= 1.0 { x * 1_000_000.0 } else { x })
                    .map(|x| x.round() as i64)
                    .unwrap_or(if challenge.num_nodes == 600 { 204_000 } else { 191_000 });
                target + if challenge.num_nodes == 600 { 1_000 } else { 2_000 }
            } else {
                target_ppm
            };
            let hp_stop = enrich_with_stops(&hyperparameters, baseline, target_ppm, challenge.num_nodes);
            let best = std::cell::RefCell::new(None::<(i64, Solution)>);
            let archive = |candidate: &Solution| -> Result<()> {
                let cost = candidate.routes.iter().flat_map(|r| r.windows(2))
                    .map(|e| i64::from(challenge.distance_matrix[e[0]][e[1]])).sum::<i64>();
                if best.borrow().as_ref().is_none_or(|(incumbent, _)| cost < *incumbent) {
                    if let Some(save) = save_solution { save(candidate)?; }
                    *best.borrow_mut() = Some((cost, candidate.clone()));
                }
                Ok(())
            };
            let primary = match challenge.num_nodes {
                600 => track_600::Solver::solve_challenge_instance(challenge, &hp_stop, Some(&archive)),
                800 => track_800::Solver::solve_challenge_instance(challenge, &hp_stop, Some(&archive)),
                _ => track_1000::Solver::solve_challenge_instance(challenge, &hp_stop, Some(&archive)),
            }?;
            if let Some(solution) = primary { archive(&solution)?; }
            let best_quality = |cost: i64| -> i64 { ((baseline - cost) * 1_000_000 + baseline / 2) / baseline };
            let at_target = best.borrow().as_ref().is_some_and(|(cost, _)| best_quality(*cost) >= target_ppm);
            if at_target { return Ok(best.into_inner().map(|(_, s)| s)); }
            let margin = match challenge.num_nodes {
                600 => 6_500,
                800 => 8_500,
                1000 => 2_400, 2000 => 3_800, 3000 => 4_200,
                _ => 5_000,
            };
            // A weak first partition can be trapped by its route boundaries.
            // When local repair is unlikely to bridge the gap, first try another
            // construction family, retaining the original feasible incumbent.
            if challenge.num_nodes == 600 && best.borrow().as_ref().is_some_and(|(cost,_)|
                (margin+1..=10_000).contains(&(target_ppm - best_quality(*cost)))) {
                let mut second = hp_stop.clone().unwrap_or_default();
                second.insert("nb_master_starts".into(), Value::from(5));
                second.insert("diversify_start".into(), Value::Bool(true));
                if let Some(sol) = track_600::Solver::solve_challenge_instance(challenge, &Some(second), Some(&archive))? {
                    archive(&sol)?;
                }
                if best.borrow().as_ref().is_some_and(|(cost,_)| best_quality(*cost) >= target_ppm) {
                    return Ok(best.into_inner().map(|(_,s)|s));
                }
            }
            // A smaller neighbourhood changes which exchanges survive and
            // advances the population to the deeper phases sooner. Use it
            // only when the original route partition is too far from target
            // for local polishing, and retain both runs in the same archive.
            if challenge.num_nodes == 800 && !alternate && requested.as_ref().is_none_or(|m| m.is_empty())
                && best.borrow().as_ref().is_some_and(|(cost, _)|
                    (margin + 1..=13_000).contains(&(target_ppm - best_quality(*cost)))) {
                let mut narrow = Map::new();
                for (key, value) in [("granularity", 25), ("granularity2", 35),
                    ("max_credit_deterioration", 10), ("decomp_nb_phases", 11),
                    ("l4_permille", 600)] {
                    narrow.insert(key.to_owned(), Value::from(value));
                }
                narrow.insert("swapstar_capa_filter".into(), Value::from(0.30));
                if let Some(solution) = Self::run_profile(
                    challenge, &Some(narrow), Some(&archive), true)? {
                    archive(&solution)?;
                }
                return Ok(best.into_inner().map(|(_, s)| s));
            }
            if best.borrow().as_ref()
                .is_some_and(|(cost, _)| best_quality(*cost) < target_ppm - margin) {
                return Ok(best.into_inner().map(|(_, s)| s));
            }
            let reference = std::cell::Cell::new(None);
            let seed = best.borrow().as_ref().map(|(_, s)| s.clone());
            let alternative_seed = if challenge.num_nodes == 3000 { seed.clone() } else { None };
            if let Some(seed) = seed {
                if let Some(solution) = track_1000::Solver::refine_with_reference(challenge, &hp_stop, &seed, &archive, &reference)? {
                    archive(&solution)?;
                }
            }
            let at_target = best.borrow().as_ref().is_some_and(|(cost, _)| best_quality(*cost) >= target_ppm);
            if at_target { return Ok(best.into_inner().map(|(_, s)| s)); }
            let current = best.borrow().as_ref().map(|(_, s)| s.clone());
            if let Some(current) = current {
                let seed = if challenge.num_nodes <= 1000 {
                    route_cycles::improve(challenge, &current)
                } else { current };
                archive(&seed)?;
                let effort = match challenge.num_nodes {
                    600 => 900, 800 => 1200, 1000 => 3800, _ => 2200,
                };
                archive(&repair::improve(challenge, &seed, effort))?;
            }
            let repair_seed = best.borrow().as_ref().and_then(|(cost, s)| {
                let (baseline,target) = reference.get()?;
                let quality=((baseline-*cost)*1_000_000+baseline/2)/baseline;
                (target-5_000..=target+250).contains(&quality).then(|| s.clone())
            });
            // Repartition close misses around feasible cross-route exchanges.
            // Use a separate phase schedule so a stalled incumbent can escape.
            if matches!(challenge.num_nodes,600 | 800) {
                let close = best.borrow().as_ref().and_then(|(cost,s)| {
                    let (base, target) = reference.get()?;
                    let q = ((base - *cost) * 1_000_000 + base / 2) / base;
                    let line = if challenge.num_nodes == 600 { target } else { target - 1_000 };
                    let width = if challenge.num_nodes == 600 { 1_650 } else { 2_000 };
                    (line-width..line).contains(&q).then(|| s.clone())
                });
                if let Some(seed) = close {
                    let mut hp = rescue_options(&hp_stop).unwrap_or_default();
                    hp.insert("sub_it_permille".into(), Value::from(2_600));
                    hp.insert("sub_it_l4_permille".into(), Value::from(4_500));
                    hp.insert("sub_mu_permille".into(), Value::from(1_300));
                    if let Some(sol) = track_1000::Solver::refine(challenge, &Some(hp), &seed, &archive)? {
                        archive(&sol)?;
                    }
                }
            }
            if let Some(seed) = repair_seed.filter(|_|matches!(challenge.num_nodes,2000 | 3000)) {
                let seed = alternative_seed.unwrap_or(seed);
                let options = rescue_options(&hp_stop);
                if let Some(solution) = track_1000::Solver::refine(challenge, &options, &seed, &archive)? {
                    archive(&solution)?;
                }
            }
            // Reconsider the best plan, not the earlier seed. A small remaining
            // deficit on the largest jobs can justify exploring a broader grouping.
            if challenge.num_nodes == 3000 {
                let restart = best.borrow().as_ref().and_then(|(cost,sol)| {
                    let gap = target_ppm - best_quality(*cost);
                    (1..=2_800).contains(&gap).then(|| sol.clone())
                });
                if let Some(seed) = restart {
                    let mut hp = rescue_options(&hp_stop).unwrap_or_default();
                    hp.insert("wide_finish".into(),Value::Bool(true));
                    hp.insert("sub_it_permille".into(),Value::from(2_400));
                    hp.insert("sub_it_l4_permille".into(),Value::from(3_600));
                    hp.insert("sub_mu_permille".into(),Value::from(1_200));
                    if let Some(sol) = track_1000::Solver::refine(challenge, &Some(hp), &seed, &archive)? {
                        archive(&sol)?;
                    }
                }
            }
            return Ok(best.into_inner().map(|(_, s)| s));
        }
        match challenge.num_nodes {
            600 => track_600::Solver::solve_challenge_instance(challenge, &hyperparameters, save_solution),
            800 => track_800::Solver::solve_challenge_instance(challenge, &hyperparameters, save_solution),
            1000 | 2000 | 3000 => track_1000::Solver::solve_challenge_instance(challenge, &hyperparameters, save_solution),
            _ => track_600::Solver::solve_challenge_instance(challenge, &hyperparameters, save_solution),
        }
    }
}

pub fn help() {
    track_600::help();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn null_uses_track_profile_and_partial_overrides_take_precedence() {
        let defaults = resolved_hyperparameters(800, &None).unwrap();
        assert_eq!(defaults["decomp_nb_phases"], 30);
        assert_eq!(defaults["granularity"], 32);
        assert_eq!(defaults["exploration_level"], 4);

        let overrides: Map<String, Value> = serde_json::from_str(
            r#"{"granularity":44,"exploration_level":5}"#,
        ).unwrap();
        let merged = resolved_hyperparameters(800, &Some(overrides)).unwrap();
        assert_eq!(merged["granularity"], 44);
        assert_eq!(merged["exploration_level"], 5);
        assert_eq!(merged["decomp_nb_phases"], 30);
    }

    #[test]
    fn unsupported_sizes_keep_existing_hyperparameter_behavior() {
        assert!(resolved_hyperparameters(500, &None).is_none());
        let supplied: Map<String, Value> =
            serde_json::from_str(r#"{"exploration_level":2}"#).unwrap();
        assert_eq!(resolved_hyperparameters(500, &Some(supplied.clone())), Some(supplied));
    }
}

fn rescue_options(options: &Option<Map<String, Value>>) -> Option<Map<String, Value>> {
    let mut map = options.clone().unwrap_or_default();
    map.insert("cutoff_rescue".into(), Value::Bool(true));
    Some(map)
}
