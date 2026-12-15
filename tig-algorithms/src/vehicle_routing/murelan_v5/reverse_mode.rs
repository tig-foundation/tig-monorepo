use super::{progress, rebuild, regroup};
use super::stopping::Stopping;
use super::constructive::Constructive;
use super::genetic::{canonical_routes, Genetic, MIN_FRESH_STARTS, REPAIR_FACTORS};
use super::individual::Individual;
use super::local_search::LocalSearch;
use super::params::Params;
use super::problem::Problem;
use super::sequence::Sequence;
use anyhow::Result;
use rand::rngs::SmallRng;
use rand::seq::SliceRandom;
use rand::SeedableRng;
use serde_json::{Map, Value};
use std::sync::Arc;
use tig_challenges::vehicle_routing::*;

const MAX_PENALTY: usize = 10_000;
const NB_MASTER_STARTS: usize = 5;
const RESCUE_FUEL_RESERVE: u64 = 250_000_000_000;
const RESCUE_MAX_CLIENTS: usize = 240;
const RESCUE_MAX_GROUPS: usize = 2;
/// Below this node count a subproblem is handed back unchanged instead of being re-solved.
const MIN_SUBPROBLEM_NODES: usize = 5;
/// Upper bound on the number of solutions carried between phases.
const MAX_CARRIED: usize = 64;

/// What one block of a phase leaves for the next phase: its distinct feasible solutions
/// (global ids, best first) and the routes it started from. A block too small to be searched
/// has no solution of its own and always contributes its starting routes.
struct BlockDonors {
    donors: Vec<Vec<Vec<usize>>>,
    fallback: Vec<Vec<usize>>,
}

/// Joins the j-th solution of every block into complete solutions, a block with fewer
/// solutions contributing its starting routes. Returns only solutions that visit every client
/// exactly once.
fn assemble_carried(
    blocks: &[BlockDonors],
    k: usize,
    nb_nodes: usize,
) -> Vec<Vec<Vec<usize>>> {
    let depth = blocks
        .iter()
        .map(|block| block.donors.len())
        .max()
        .unwrap_or(0)
        .min(k);
    let mut out: Vec<Vec<Vec<usize>>> = Vec::with_capacity(depth);
    let mut seen = vec![false; nb_nodes];
    for j in 0..depth {
        let mut routes: Vec<Vec<usize>> = Vec::new();
        for block in blocks {
            match block.donors.get(j) {
                Some(solution) => routes.extend(solution.iter().cloned()),
                None => {
                    routes.extend(block.fallback.iter().cloned());
                }
            }
        }
        seen.fill(false);
        let mut covered = 0usize;
        let mut well_formed = true;
        for route in &routes {
            let len = route.len();
            if len < 3 || route[0] != 0 || route[len - 1] != 0 {
                well_formed = false;
                break;
            }
            for &id in &route[1..len - 1] {
                if id == 0 || id >= nb_nodes || seen[id] {
                    well_formed = false;
                    break;
                }
                seen[id] = true;
                covered += 1;
            }
            if !well_formed {
                break;
            }
        }
        if !well_formed || covered + 1 != nb_nodes {
            continue;
        }
        out.push(routes);
    }
    out
}

/// Restricts every carried solution to the clients of `sub`, keeping each route's order, and
/// returns at most `cap` of them that are distinct, differ from `seed_sub_routes` and are
/// feasible on `sub` (every client once, fleet, capacity, time windows).
fn restrict_carried(
    carried: &[Vec<Vec<usize>>],
    sub: &Problem,
    global_to_local: &[usize],
    seed_sub_routes: &[Vec<usize>],
    cap: usize,
    repair: Option<Params>,
) -> Vec<Vec<Vec<usize>>> {
    let mut out: Vec<Vec<Vec<usize>>> = Vec::new();
    if cap == 0 {
        return out;
    }
    let nb_nodes = sub.nb_nodes;
    let seed_key = canonical_routes(seed_sub_routes);
    let mut keys: Vec<Vec<Vec<usize>>> = Vec::new();
    let mut seen = vec![false; nb_nodes];
    let mut fragments = Vec::new();
    for solution in carried {
        if out.len() >= cap {
            break;
        }
        seen.fill(false);
        let mut covered = 0usize;
        let mut well_formed = true;
        let mut routes: Vec<Vec<usize>> = Vec::new();
        for route in solution {
            let len = route.len();
            if len < 3 || route[0] != 0 || route[len - 1] != 0 {
                well_formed = false;
                break;
            }
            let mut local: Vec<usize> = vec![0];
            for &gid in &route[1..len - 1] {
                let lid = match global_to_local.get(gid) {
                    Some(&lid) => lid,
                    None => {
                        well_formed = false;
                        break;
                    }
                };
                if lid == usize::MAX {
                    continue;
                }
                if lid == 0 || lid >= nb_nodes || seen[lid] {
                    well_formed = false;
                    break;
                }
                seen[lid] = true;
                covered += 1;
                local.push(lid);
            }
            if !well_formed {
                break;
            }
            if local.len() > 1 {
                local.push(0);
                routes.push(local);
            }
        }
        if !well_formed || covered + 1 != nb_nodes {
            continue;
        }
        if routes.len() > sub.nb_vehicles {
            if repair.is_some() && routes.len() == sub.nb_vehicles + 1 && fragments.len() < 3 {
                fragments.push(routes);
            }
            continue;
        }
        let mut capa_ok = true;
        let mut tw_ok = true;
        for route in &routes {
            let mut seq = Sequence::singleton(sub, route[0]);
            for &id in &route[1..] {
                seq = Sequence::join2(sub, &seq, &Sequence::singleton(sub, id));
            }
            capa_ok &= seq.load <= sub.max_capacity;
            tw_ok &= seq.tw == 0;
        }
        if !capa_ok {
            continue;
        }
        if !tw_ok {
            continue;
        }
        let key = canonical_routes(&routes);
        if key == seed_key {
            continue;
        }
        if keys.contains(&key) {
            continue;
        }
        keys.push(key);
        out.push(routes);
    }
    let Some(params) = repair else { return out };
    if out.len() < cap {
        for routes in fragments {
            if let Some(fitted) = regroup::fit_fleet(sub, params, routes) {
                let key = canonical_routes(&fitted);
                if key != seed_key && !keys.contains(&key) {
                    out.push(fitted);
                    break;
                }
            }
        }
    }
    out
}

/// `value * permille / 1000`, rounded to nearest, saturating instead of overflowing.
#[inline]
fn scale_permille(value: usize, permille: usize) -> usize {
    value.saturating_mul(permille).saturating_add(500) / 1000
}

/// A route is `[depot, clients..., depot]`, so the client count is `len - 2`.
#[inline]
fn nb_clients_in_route(route: &[usize]) -> usize {
    route.len().saturating_sub(2)
}

fn route_barycenter(data: &Problem, route: &[usize]) -> (f64, f64) {
    let mut sx = 0.0;
    let mut sy = 0.0;
    let mut cnt = 0usize;
    for &id in route.iter().skip(1).take(nb_clients_in_route(route)) {
        sx += data.node_positions[id].0 as f64;
        sy += data.node_positions[id].1 as f64;
        cnt += 1;
    }
    (sx / cnt as f64, sy / cnt as f64)
}

fn spread_centers(points: &[(f64, f64)], order: &[usize], count: usize) -> Vec<usize> {
    let mut nearest = vec![f64::INFINITY; points.len()];
    let mut centers = Vec::with_capacity(count);
    let mut next = order[0];
    for _ in 0..count {
        centers.push(next);
        let (x, y) = points[next];
        for (distance, &(rx, ry)) in nearest.iter_mut().zip(points) {
            *distance = distance.min((rx - x).powi(2) + (ry - y).powi(2));
        }
        nearest[next] = f64::NEG_INFINITY;
        next = order.iter().copied().max_by(|&a, &b| nearest[a].total_cmp(&nearest[b])).unwrap();
    }
    centers
}

fn cluster_route_indices(
    data: &Problem,
    routes: &[Vec<usize>],
    k: usize,
    rng: &mut SmallRng,
    spread: bool,
    prioritize_regret: bool,
) -> Vec<Vec<usize>> {
    let m = routes.len();
    if m == 0 {
        return Vec::new();
    }
    debug_assert!(
        routes.iter().all(|r| r.len() > 2),
        "Reverse-mode decomposition should not receive empty routes"
    );
    let kk = k.max(1).min(m);

    let barycenters: Vec<(f64, f64)> = routes.iter().map(|r| route_barycenter(data, r)).collect();
    let route_clients: Vec<usize> = routes.iter().map(|r| nb_clients_in_route(r)).collect();

    let mut route_indices: Vec<usize> = (0..m).collect();
    route_indices.shuffle(rng);
    let center_routes = if spread {
        spread_centers(&barycenters, &route_indices, kk)
    } else {
        route_indices[..kk].to_vec()
    };

    if prioritize_regret {
        return rebuild::partition(&barycenters, &route_clients, &center_routes);
    }
    let mut assigned = vec![false; m];
    let mut clusters: Vec<Vec<usize>> = vec![Vec::new(); kk];
    let mut cluster_clients: Vec<usize> = vec![0; kk];

    for c in 0..kk {
        let rid = center_routes[c];
        assigned[rid] = true;
        clusters[c].push(rid);
        cluster_clients[c] += route_clients[rid];
    }

    let ordered_candidates: Vec<Vec<usize>> = center_routes
        .iter()
        .map(|&center_rid| {
            let (cx, cy) = barycenters[center_rid];
            let mut cand: Vec<(f64, usize)> = (0..m)
                .filter(|&rid| rid != center_rid)
                .map(|rid| {
                    let (x, y) = barycenters[rid];
                    let dx = x - cx;
                    let dy = y - cy;
                    (dx * dx + dy * dy, rid)
                })
                .collect();
            cand.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
            cand.into_iter().map(|(_, rid)| rid).collect()
        })
        .collect();

    let mut candidate_pos = vec![0usize; kk];
    let mut remaining = m - kk;
    while remaining > 0 {
        let mut best_cluster: Option<usize> = None;

        for c in 0..kk {
            while candidate_pos[c] < ordered_candidates[c].len()
                && assigned[ordered_candidates[c][candidate_pos[c]]]
            {
                candidate_pos[c] += 1;
            }
            if candidate_pos[c] == ordered_candidates[c].len() {
                continue;
            }
            if best_cluster.is_none() || cluster_clients[c] < cluster_clients[best_cluster.unwrap()]
            {
                best_cluster = Some(c);
            }
        }

        let c = best_cluster.expect("At least one cluster should still have assignable routes");
        let rid = ordered_candidates[c][candidate_pos[c]];
        candidate_pos[c] += 1;
        assigned[rid] = true;
        clusters[c].push(rid);
        cluster_clients[c] += route_clients[rid];
        remaining -= 1;
    }

    clusters
}

fn rescue_groups(data: &Problem, routes: &[Vec<usize>], clusters: &[Vec<usize>]) -> Vec<bool> {
    let mut ranked = Vec::new();
    for (cluster_id, group) in clusters.iter().enumerate() {
        let clients: usize = group
            .iter()
            .map(|&id| nb_clients_in_route(&routes[id]))
            .sum();
        if clients + 1 < MIN_SUBPROBLEM_NODES || clients > RESCUE_MAX_CLIENTS {
            continue;
        }
        let detour: i64 = group.iter().map(|&id| route_detour(data, &routes[id])).sum();
        ranked.push((detour, cluster_id));
    }
    ranked.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let mut selected = vec![false; clusters.len()];
    for (_, cluster_id) in ranked.into_iter().take(RESCUE_MAX_GROUPS) {
        selected[cluster_id] = true;
    }
    selected
}

fn route_detour(data: &Problem, route: &[usize]) -> i64 {
    let length: i64 = route
        .windows(2)
        .map(|arc| i64::from(data.dm(arc[0], arc[1])))
        .sum();
    let farthest = route.iter().map(|&node| data.dm(0, node)).max().unwrap_or(0);
    length - 2 * i64::from(farthest)
}

/// Builds a standalone `Problem` over `clients`, plus the local-to-global node index map.
/// Local index 0 is always the depot, so `local_to_global[0] == 0`.
fn build_subproblem(
    data: &Problem,
    clients: &[usize],
    vehicles_hint: usize,
) -> (Problem, Vec<usize>) {
    let mut local_to_global = Vec::with_capacity(clients.len() + 1);
    local_to_global.push(0);
    local_to_global.extend_from_slice(clients);

    let nb_nodes = local_to_global.len();
    let mut node_positions = Vec::with_capacity(nb_nodes);
    let mut node_data = Vec::with_capacity(nb_nodes);
    for &gid in &local_to_global {
        node_positions.push(data.node_positions[gid]);
        node_data.push(data.node_data[gid]);
    }

    let mut distance_matrix = vec![0i32; nb_nodes * nb_nodes];
    for i in 0..nb_nodes {
        let gi = local_to_global[i];
        for j in 0..nb_nodes {
            let gj = local_to_global[j];
            distance_matrix[i * nb_nodes + j] = data.dm(gi, gj);
        }
    }

    let total_demand: i64 = clients.iter().map(|&id| data.nd(id).demand as i64).sum();
    let lb_vehicles =
        ((total_demand + data.max_capacity as i64 - 1) / data.max_capacity as i64) as usize;
    let nb_vehicles = vehicles_hint
        .max(lb_vehicles)
        .max(1)
        .min(clients.len().max(1));

    (
        Problem {
            seed: data.seed,
            nb_nodes,
            nb_vehicles,
            lb_vehicles,
            fixed_distance_offset: 0,
            max_capacity: data.max_capacity,
            distance_matrix,
            distance_matrix_transposed: None,
            node_positions,
            node_data,
        },
        local_to_global,
    )
}

fn map_sub_routes_to_global(
    sub_routes: &[Vec<usize>],
    local_to_global: &[usize],
) -> Vec<Vec<usize>> {
    sub_routes
        .iter()
        .map(|r| r.iter().map(|&lid| local_to_global[lid]).collect())
        .collect()
}

/// Rebuilt routes for the clusters already processed, followed by the untouched base routes
/// of the clusters from `next_cluster_idx` onwards.
fn build_progressive_master_routes(
    phase_base_routes: &[Vec<usize>],
    clusters: &[Vec<usize>],
    rebuilt_routes: &[Vec<usize>],
    next_cluster_idx: usize,
) -> Vec<Vec<usize>> {
    let mut routes = rebuilt_routes.to_vec();
    for route_group in clusters.iter().skip(next_cluster_idx) {
        for &rid in route_group {
            routes.push(phase_base_routes[rid].clone());
        }
    }
    routes
}

unsafe extern "C" {
    static __fuel_remaining: u64;
}
#[inline(always)]
pub(super) fn fuel_left() -> u64 {
    unsafe { core::ptr::read_volatile(core::ptr::addr_of!(__fuel_remaining)) }
}

struct MasterState {
    routes: Vec<Vec<usize>>,
    ind: Individual,
}

fn promote_if_improved(
    save_solution: Option<&dyn Fn(&Solution) -> Result<()>>,
    incumbent: &mut MasterState,
    candidate_routes: &[Vec<usize>],
    candidate_ind: &Individual,
) {
    if candidate_ind.cost < incumbent.ind.cost {
        incumbent.routes = candidate_routes.to_vec();
        incumbent.ind = candidate_ind.clone();
        if let Some(save) = save_solution {
            let _ = save(&Solution {
                routes: incumbent.routes.clone(),
            });
        }
    }
}

fn increase_penalties_for_infeasibility(params: &mut Params, ind: &Individual) {
    let had_capa = ind.load_excess > 0;
    let had_tw = ind.tw_violation > 0;
    if had_capa {
        params.penalty_capa = (2 * params.penalty_capa).min(MAX_PENALTY);
    }
    if had_tw {
        params.penalty_tw = (2 * params.penalty_tw).min(MAX_PENALTY);
    }
}

pub(super) fn solve_reversed_mode(
    data: Problem,
    mut params: Params,
    hyperparameters: &Option<Map<String, Value>>,
    save_solution: Option<&dyn Fn(&Solution) -> Result<()>>,
    mut stopping: Option<Stopping>,
    quality: bool,
) -> Result<Option<Solution>> {
    let mut rng = SmallRng::from_seed(data.seed);
    let data_arc = Arc::new(data);

    let mut ls = LocalSearch::new(Arc::clone(&data_arc), params);
    let mut best_constructive_feasible: Option<(Vec<Vec<usize>>, Individual)> = None;
    let mut best_ls_repair_feasible: Option<(Vec<Vec<usize>>, Individual)> = None;

    for run_idx in 0..NB_MASTER_STARTS {
        let randomize = run_idx > 0;
        let constructed_routes = Constructive::build_routes(data_arc.as_ref(), &mut rng, randomize);
        let constructed_ind =
            Individual::new_from_routes(data_arc.as_ref(), &params, constructed_routes.clone());
        if constructed_ind.load_excess == 0 && constructed_ind.tw_violation == 0 {
            let replace = best_constructive_feasible
                .as_ref()
                .map_or(true, |(_, best)| constructed_ind.cost < best.cost);
            if replace {
                best_constructive_feasible = Some((constructed_routes.clone(), constructed_ind));
            }
        }

        let routes_after_ls = ls.run_from_routes(&constructed_routes, &[], params, &mut rng);
        let mut candidate_ind =
            Individual::new_from_routes(data_arc.as_ref(), &params, routes_after_ls.clone());
        let mut candidate_routes = routes_after_ls;

        if candidate_ind.load_excess > 0 || candidate_ind.tw_violation > 0 {
            increase_penalties_for_infeasibility(&mut params, &candidate_ind);
            for factor in REPAIR_FACTORS {
                let repaired_routes = ls.continue_repair(&mut rng, params, factor);
                let repaired_ind = Individual::new_from_routes(
                    data_arc.as_ref(),
                    &params,
                    repaired_routes.clone(),
                );
                if repaired_ind.load_excess == 0 && repaired_ind.tw_violation == 0 {
                    candidate_routes = repaired_routes;
                    candidate_ind = repaired_ind;
                    break;
                }
            }
        }

        if candidate_ind.load_excess == 0 && candidate_ind.tw_violation == 0 {
            let replace = best_ls_repair_feasible
                .as_ref()
                .map_or(true, |(_, best)| candidate_ind.cost < best.cost);
            if replace {
                best_ls_repair_feasible = Some((candidate_routes, candidate_ind));
            }
        }
    }

    let mut incumbent = if let Some((routes, ind)) = best_ls_repair_feasible {
        MasterState { routes, ind }
    } else if let Some((routes, ind)) = best_constructive_feasible {
        MasterState { routes, ind }
    } else {
        panic!("No feasible constructive solution found among the reversed-mode starts");
    };

    if let Some(save) = save_solution {
        let _ = save(&Solution {
            routes: incumbent.routes.clone(),
        });
    }

    let fuel_start = fuel_left();
    let fuel_budget = ((fuel_start as f64) * params.fuel_use).max(1.0) as u64;

    let deep = data_arc.nb_nodes == 3000 && stopping.is_some() && params.exploration_level == 4;
    let mut exploration_schedule: Vec<usize> = Vec::new();
    if params.exploration_level == 0 {
        for _ in 0..params.decomp_nb_phases {
            exploration_schedule.push(0);
        }
    } else {
        let rung_permille = [
            params.l1_permille,
            params.l2_permille,
            params.l3_permille,
            params.l4_permille,
        ];
        for level in 1..=params.exploration_level {
            let permille = match rung_permille.get(level - 1) {
                Some(&value) => value,
                None => 1000,
            };
            let nb_phases = (params.decomp_nb_phases * permille + 500) / 1000;
            for _ in 0..progress::phases(level, nb_phases, deep) {
                exploration_schedule.push(level);
            }
        }
    }

    let carry_k = params.inh_k.min(MAX_CARRIED);
    let carry_min_level = params.inh_min_level.max(1);
    let carry_active = carry_k > 0 && params.exploration_level > 0;
    let mut carried: Vec<Vec<Vec<usize>>> = Vec::new();

    // The schedule can grow while the loop runs, hence the index rather than an iterator.
    let mut phase_idx = 0usize;
    let mut ot_rounds: i64 = 0;
    let mut last_gain = i64::MAX;
    let mut spread_used = false;
    let mut extra = 0;
    let mut stalls = 0;
    let mut phase_reserve = 0;
    loop {
        if (deep || quality) && fuel_left() <= RESCUE_FUEL_RESERVE {
            return Ok(Some(Solution { routes: incumbent.routes }));
        }
        let finished = phase_idx >= exploration_schedule.len();
        if !finished && phase_idx > 0 && data_arc.nb_nodes >= 2000
            && stopping.as_ref().is_some_and(|policy| {
                policy.unlikely(incumbent.ind.cost, phase_idx, last_gain)
            })
        {
            if data_arc.nb_nodes == 2000 {
                let available = fuel_left();
                let polish = (fuel_start.saturating_sub(available) / 10).min(9_000_000_000);
                if polish > 0 && available > RESCUE_FUEL_RESERVE + polish {
                    rebuild_routes(&ls, &params, &mut incumbent, &mut rng, save_solution, available - polish);
                }
            }
            return Ok(Some(Solution { routes: incumbent.routes }));
        }
        if finished && quality {
            phase_reserve = RESCUE_FUEL_RESERVE + 100_000_000_000;
        } else if finished && phase_reserve == 0 {
            let available = fuel_left();
            let budget = progress::budget(data_arc.nb_nodes, fuel_start.saturating_sub(available));
            phase_reserve = available.saturating_sub(budget).max(RESCUE_FUEL_RESERVE);
        }
        let extending = finished && params.exploration_level == 4
            && !exploration_schedule.is_empty() && fuel_left() > phase_reserve
            && if quality {
                extra < 18 && (extra < 9 || stalls < 4)
            } else {
                stopping.as_ref().is_some_and(|policy| policy.extend(incumbent.ind.cost, extra, stalls))
            };
        let rescue = finished && !extending;
        let sub_exploration_level = match exploration_schedule.get(phase_idx) {
            Some(&level) => level,
            None if extending => 4,
            None if matches!(data_arc.nb_nodes, 2000 | 3000)
                && fuel_left() >= RESCUE_FUEL_RESERVE
                && stopping.as_ref().is_some_and(|policy| policy.can_rescue(incumbent.ind.cost)) =>
            {
                match exploration_schedule.last() {
                    Some(&level) => level,
                    None => break,
                }
            }
            None => break,
        };
        let spent = fuel_start.saturating_sub(fuel_left());
        let prog = (spent as f64) / (fuel_budget as f64);
        if params.giveup_distance > 0
            && params.giveup_at > 0.0
            && prog >= params.giveup_at
            && (incumbent.ind.cost as i64) > params.giveup_distance
        {
            break;
        }
        if params.stop_distance > 0 && (incumbent.ind.cost as i64) <= params.stop_distance {
            break;
        }
        if stopping.as_mut().map_or(false, |a| a.settled(incumbent.ind.cost as i64, phase_idx, exploration_schedule.len())) {
            break;
        }
        let phase_base_routes = incumbent.routes.clone();
        let continuing = extending && !quality
            && ((data_arc.nb_nodes == 800 && extra < 3) || (data_arc.nb_nodes == 2000 && extra < 4));
        let varied = extending && !continuing;
        let size = if quality && extending {
            [160, 240, 200][extra % 3]
        } else if varied && extra % 2 == 0 {
            160
        } else {
            params.decomp_target_size
        };
        let k = ((data_arc.nb_nodes as f64) / size as f64).round() as usize;
        let phase_cost = incumbent.ind.cost;
        let spread = !spread_used
            && !finished
            && phase_idx > 0
            && data_arc.nb_nodes == 800
            && stopping.as_ref().is_some_and(|policy| policy.repartition(phase_cost, last_gain));
        spread_used |= spread;
        let regret = varied && extra % 3 == 1;
        let clusters = if extending && !continuing && extra % 3 == 0 {
            regroup::groups(&ls, &phase_base_routes, k, &mut rng)
        } else {
            cluster_route_indices(&data_arc, &phase_base_routes, k, &mut rng, spread || regret, regret)
        };
        let reserve = if extending {
            phase_reserve
        } else if deep || quality {
            RESCUE_FUEL_RESERVE
        } else {
            0
        };
        let rescue_selected =
            rescue.then(|| rescue_groups(data_arc.as_ref(), &phase_base_routes, &clusters));
        let mut residual_free_routes =
            (data_arc.nb_vehicles as i32) - (phase_base_routes.len() as i32);
        // Carried solutions are offered to this phase's searches if it sits on a receiving rung,
        // and this phase leaves its own for the next one if that one does.
        let receive =
            !rescue && carry_active && sub_exploration_level >= carry_min_level && !carried.is_empty();
        let export = !rescue && carry_active
            && match exploration_schedule.get(phase_idx + 1) {
                Some(&next_level) => next_level >= carry_min_level,
                None => sub_exploration_level >= carry_min_level && (quality || ot_rounds < params.ot_max
                    || (stopping.is_some() && matches!(data_arc.nb_nodes, 800 | 2000))),
            };
        let mut blocks: Vec<BlockDonors> = Vec::new();

        let mut rebuilt_routes: Vec<Vec<usize>> = Vec::new();
        let mut progressive_cost = incumbent.ind.cost;
        for (cid, route_group) in clusters.iter().enumerate() {
            if (reserve > 0 && fuel_left() <= reserve)
                || rescue_selected.as_ref().is_some_and(|selected| {
                    !selected[cid] || fuel_left() < RESCUE_FUEL_RESERVE
                })
            {
                rebuilt_routes.extend(
                    route_group.iter().map(|&rid| phase_base_routes[rid].clone()),
                );
                continue;
            }
            let mut clients: Vec<usize> = Vec::new();
            for &rid in route_group {
                clients.extend_from_slice(
                    &phase_base_routes[rid][1..phase_base_routes[rid].len().saturating_sub(1)],
                );
            }
            if clients.is_empty() {
                continue;
            }

            let (sub_problem, local_to_global) = build_subproblem(
                data_arc.as_ref(),
                &clients,
                ((route_group.len() as i32) + residual_free_routes).max(1) as usize,
            );
            if sub_problem.nb_nodes < MIN_SUBPROBLEM_NODES {
                if export {
                    blocks.push(BlockDonors {
                        donors: Vec::new(),
                        fallback: route_group
                            .iter()
                            .map(|&rid| phase_base_routes[rid].clone())
                            .collect(),
                    });
                }
                rebuilt_routes.extend(
                    route_group
                        .iter()
                        .map(|&rid| phase_base_routes[rid].clone()),
                );
                continue;
            }
            let mut global_to_local = vec![usize::MAX; data_arc.nb_nodes];
            for (lid, &gid) in local_to_global.iter().enumerate() {
                global_to_local[gid] = lid;
            }
            let seed_sub_routes: Vec<Vec<usize>> = route_group
                .iter()
                .map(|&rid| {
                    phase_base_routes[rid]
                        .iter()
                        .map(|&gid| global_to_local[gid])
                        .collect()
                })
                .collect();
            let mut params_sub =
                Params::initialize_at_level(hyperparameters, sub_exploration_level, &sub_problem);
            params_sub.decomp_nb_phases = 0;
            if params.sub_mu_permille != 1000 {
                params_sub.mu_start =
                    scale_permille(params_sub.mu_start, params.sub_mu_permille).max(1);
            }
            let it_permille = match params.sub_it_l4_permille {
                Some(value) if sub_exploration_level >= 4 => value,
                _ => params.sub_it_permille,
            };
            if it_permille != 1000 {
                params_sub.max_it_noimprov =
                    scale_permille(params_sub.max_it_noimprov, it_permille);
                params_sub.max_it_total = scale_permille(params_sub.max_it_total, it_permille);
            }
            if quality && extending && extra % 3 == 2 {
                params_sub.allow_swap3 = true;
                params_sub.granularity = 30;
                params_sub.granularity2 = 40;
            } else if varied || (deep && sub_exploration_level >= 3) {
                params_sub.granularity = params_sub.granularity.min(20);
                params_sub.granularity2 = params_sub.granularity2.min(30);
                params_sub.allow_swap3 = false;
            }
            if rescue {
                params_sub.max_it_noimprov = params_sub.max_it_noimprov.min(100);
                params_sub.max_it_total = params_sub.max_it_total.min(240);
                params_sub.mu_start = params_sub.mu_start.min(10);
            }
            let seed_sub_ind =
                Individual::new_from_routes(&sub_problem, &params_sub, seed_sub_routes.clone());
            debug_assert!(
                seed_sub_ind.load_excess == 0 && seed_sub_ind.tw_violation == 0,
                "Invariant violated: subproblem seed should always be feasible in reversed mode"
            );
            let seed_sub_route_count = seed_sub_routes.len();
            let mix = !quality || extending;
            let migrants = if receive {
                let cap = carry_k.min(params_sub.mu_start.saturating_sub(MIN_FRESH_STARTS));
                restrict_carried(&carried, &sub_problem, &global_to_local, &seed_sub_routes, cap,
                    mix.then_some(params_sub))
            } else {
                Vec::new()
            };
            let mut sub_ga = Genetic::new(sub_problem, params_sub);
            sub_ga.inherited = migrants;
            let goal = stopping.as_ref().map_or(0, |p| p.group_goal(progressive_cost, seed_sub_ind.cost));
            let seed_first = quality && extending && extra % 2 == 0;
            let (mut chosen_sub_routes, mut chosen_cost) =
                match sub_ga.run_until(&mut rng, None, Some(&seed_sub_routes), reserve, seed_first, goal) {
                    Some(candidate)
                        if candidate.load_excess == 0
                            && candidate.tw_violation == 0
                            && candidate.cost < seed_sub_ind.cost =>
                    {
                        (candidate.routes, candidate.cost)
                    }
                    _ => (seed_sub_routes, seed_sub_ind.cost),
                };
            let recombine = mix && sub_exploration_level >= 3 && !rescue && chosen_cost > goal
                && fuel_left() > reserve.max(RESCUE_FUEL_RESERVE);
            let pool = if export || recombine {
                sub_ga.export_feasible(if export { carry_k } else { 4 })
            } else {
                Vec::new()
            };
            if recombine {
                regroup::splice(
                    &sub_ga.root_data, params_sub, &mut chosen_sub_routes, &mut chosen_cost,
                    &seed_sub_ind.routes, &pool, reserve.max(RESCUE_FUEL_RESERVE),
                );
            }
            if export {
                let donors: Vec<Vec<Vec<usize>>> = pool.iter()
                    .map(|routes| map_sub_routes_to_global(routes, &local_to_global))
                    .collect();
                blocks.push(BlockDonors {
                    donors,
                    fallback: route_group
                        .iter()
                        .map(|&rid| phase_base_routes[rid].clone())
                        .collect(),
                });
            }
            residual_free_routes +=
                (seed_sub_route_count as i32) - (chosen_sub_routes.len() as i32);
            let sub_routes_global = map_sub_routes_to_global(&chosen_sub_routes, &local_to_global);

            rebuilt_routes.extend(sub_routes_global);

            progressive_cost += chosen_cost - seed_sub_ind.cost;
            if progressive_cost < incumbent.ind.cost {
                let progressive_master_routes = build_progressive_master_routes(
                    &phase_base_routes,
                    &clusters,
                    &rebuilt_routes,
                    cid + 1,
                );
                let progressive_master_ind = Individual::new_from_evaluated_routes(
                    data_arc.as_ref(),
                    &params,
                    progressive_master_routes.clone(),
                    progressive_cost as i32,
                    0,
                    0,
                );
                promote_if_improved(
                    save_solution,
                    &mut incumbent,
                    &progressive_master_routes,
                    &progressive_master_ind,
                );
                if data_arc.nb_nodes >= 600
                    && stopping.as_ref().is_some_and(|policy| policy.reached_target(progressive_cost))
                {
                    return Ok(Some(Solution { routes: incumbent.routes }));
                }
            }
        }

        if rescue || (quality && fuel_left() <= reserve) {
            break;
        }

        carried = if export {
            assemble_carried(&blocks, carry_k, data_arc.nb_nodes)
        } else {
            Vec::new()
        };

        let merged_ind =
            Individual::new_from_routes(data_arc.as_ref(), &params, rebuilt_routes.clone());
        debug_assert!(
            merged_ind.load_excess == 0 && merged_ind.tw_violation == 0,
            "Invariant violated: merged master solution should be feasible before global LS"
        );
        promote_if_improved(save_solution, &mut incumbent, &rebuilt_routes, &merged_ind);
        let mut candidate_routes = ls.run_from_routes(&rebuilt_routes, &[], params, &mut rng);
        let mut candidate_ind =
            Individual::new_from_routes(data_arc.as_ref(), &params, candidate_routes.clone());
        if candidate_ind.load_excess > 0 || candidate_ind.tw_violation > 0 {
            increase_penalties_for_infeasibility(&mut params, &candidate_ind);
            let mut repaired: Option<(Vec<Vec<usize>>, Individual)> = None;
            for factor in REPAIR_FACTORS {
                let routes = ls.continue_repair(&mut rng, params, factor);
                let ind = Individual::new_from_routes(data_arc.as_ref(), &params, routes.clone());
                if ind.load_excess == 0 && ind.tw_violation == 0 {
                    repaired = Some((routes, ind));
                    break;
                }
            }
            if let Some((routes, ind)) = repaired {
                if ind.cost <= merged_ind.cost {
                    candidate_routes = routes;
                    candidate_ind = ind;
                } else {
                    candidate_routes = rebuilt_routes;
                    candidate_ind = merged_ind;
                }
            } else {
                candidate_routes = rebuilt_routes;
                candidate_ind = merged_ind;
            }
        }

        promote_if_improved(
            save_solution,
            &mut incumbent,
            &candidate_routes,
            &candidate_ind,
        );
        if quality && extending && extra % 3 == 2 {
            exchange_segments(&ls, &params, &mut incumbent, save_solution, reserve);
        }
        last_gain = phase_cost - incumbent.ind.cost;
        if extending {
            stalls = if last_gain == 0 { stalls + 1 } else { 0 };
            extra += 1;
        }
        phase_idx += 1;

        if ot_rounds < params.ot_max
            && phase_idx >= exploration_schedule.len()
            && params.stop_distance > 0
            && params.ot_cap > 0.0
            && (incumbent.ind.cost as i64) > params.stop_distance
            && (incumbent.ind.cost as i64) <= params.stop_distance + params.ot_window
        {
            let spent = fuel_start.saturating_sub(fuel_left());
            if (spent as f64) < (fuel_start as f64) * params.ot_cap {
                ot_rounds += 1;
                let deepest = *exploration_schedule.last().unwrap_or(&1);
                let extra = params.decomp_nb_phases.max(1);
                for _ in 0..extra {
                    exploration_schedule.push(deepest);
                }
            }
        }
    }

    if quality && fuel_left() > RESCUE_FUEL_RESERVE {
        rebuild_routes(&ls, &params, &mut incumbent, &mut rng, save_solution, RESCUE_FUEL_RESERVE);
        exchange_segments(&ls, &params, &mut incumbent, save_solution, RESCUE_FUEL_RESERVE);
    } else if let Some(policy) = stopping.as_ref() {
        let available = fuel_left();
        let close = policy.can_rescue(incumbent.ind.cost);
        let budget = rebuild::allowance(
            data_arc.nb_nodes, fuel_start.saturating_sub(available), phase_idx == 0, close,
        );
        if budget > 0 && available > budget + RESCUE_FUEL_RESERVE
            && !policy.reached_target(incumbent.ind.cost)
        {
            rebuild_routes(&ls, &params, &mut incumbent, &mut rng, save_solution, available - budget);
        }
    }

    Ok(Some(Solution { routes: incumbent.routes }))
}

fn exchange_segments(
    search: &LocalSearch,
    params: &Params,
    incumbent: &mut MasterState,
    save_solution: Option<&dyn Fn(&Solution) -> Result<()>>,
    reserve: u64,
) {
    if fuel_left() <= reserve {
        return;
    }
    let mut routes = incumbent.routes.clone();
    if regroup::exchange(search, &mut routes, reserve) {
        let candidate = Individual::new_from_routes(&search.data, params, routes);
        if candidate.tw_violation == 0 && candidate.load_excess == 0
            && candidate.nb_routes <= search.data.nb_vehicles
        {
            promote_if_improved(save_solution, incumbent, &candidate.routes, &candidate);
        }
    }
}

fn rebuild_routes(
    search: &LocalSearch,
    params: &Params,
    incumbent: &mut MasterState,
    rng: &mut SmallRng,
    save_solution: Option<&dyn Fn(&Solution) -> Result<()>>,
    reserve: u64,
) {
    let data = search.data.as_ref();
    let groups = data.nb_nodes.div_ceil(160);
    for pass in 0..3 {
        let routes = &incumbent.routes;
        let clusters = if pass != 1 {
            regroup::groups(search, routes, groups, rng)
        } else {
            cluster_route_indices(data, routes, groups, rng, false, false)
        };
        let mut candidate = Vec::with_capacity(routes.len());
        for (index, group) in clusters.iter().enumerate() {
            let fuel = fuel_left();
            let remaining = (clusters.len() - index) as u64;
            let slice = fuel.saturating_sub(reserve) / remaining;
            if slice > 0 && group.len() >= 2 {
                let limit = fuel - slice;
                if let Some(better) = rebuild_group(data, routes, group, rng, limit, pass != 1) {
                    candidate.extend(better);
                    continue;
                }
            }
            candidate.extend(group.iter().map(|&id| routes[id].clone()));
        }
        let solution = Individual::new_from_routes(data, params, candidate);
        if solution.tw_violation == 0 && solution.load_excess == 0 && solution.nb_routes <= data.nb_vehicles {
            promote_if_improved(save_solution, incumbent, &solution.routes, &solution);
        }
        if fuel_left() <= reserve {
            break;
        }
    }
}

fn rebuild_group(
    data: &Problem,
    routes: &[Vec<usize>],
    group: &[usize],
    rng: &mut SmallRng,
    limit: u64,
    intensify: bool,
) -> Option<Vec<Vec<usize>>> {
    let clients: Vec<_> = group.iter()
        .flat_map(|&id| routes[id][1..routes[id].len() - 1].iter().copied())
        .collect();
    let (subproblem, mapping) = build_subproblem(data, &clients, group.len());
    let mut next = 1;
    let mut seed = Vec::with_capacity(group.len());
    for &id in group {
        let end = next + nb_clients_in_route(&routes[id]);
        let mut route = vec![0];
        route.extend(next..end);
        route.push(0);
        seed.push(route);
        next = end;
    }
    let improved = if intensify {
        regroup::intensify(subproblem, seed, rng, limit)?
    } else {
        rebuild::improve(subproblem, seed, rng, limit)?
    };
    Some(map_sub_routes_to_global(&improved, &mapping))
}
