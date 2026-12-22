use super::genetic::Genetic;
use super::individual::Individual;
use super::local_search::LocalSearch;
use super::params::Params;
use super::problem::Problem;
use super::reverse_mode::fuel_left;
use rand::{rngs::SmallRng, seq::SliceRandom, Rng};
use std::sync::Arc;

pub(super) fn allowance(nodes: usize, spent: u64, early: bool, close: bool) -> u64 {
    match nodes {
        800 | 1000 if early => 0,
        800 | 1000 if close => spent / 12,
        2000 | 3000 if close => spent / 14,
        _ => 0,
    }
    .min(50_000_000_000)
}

pub(super) fn partition(
    points: &[(f64, f64)],
    clients: &[usize],
    centers: &[usize],
) -> Vec<Vec<usize>> {
    if centers.len() <= 1 {
        return vec![(0..points.len()).collect()];
    }
    let mut groups: Vec<_> = centers.iter().map(|&route| vec![route]).collect();
    let mut sizes: Vec<_> = centers.iter().map(|&route| clients[route]).collect();
    let mut pending = Vec::with_capacity(points.len() - centers.len());
    for (route, &(x, y)) in points.iter().enumerate() {
        if centers.contains(&route) {
            continue;
        }
        let mut choices: Vec<_> = centers
            .iter()
            .enumerate()
            .map(|(group, &center)| {
                let (cx, cy) = points[center];
                ((cx - x).powi(2) + (cy - y).powi(2), group)
            })
            .collect();
        choices.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        let regret = choices[1].0 - choices[0].0;
        pending.push((regret, route, choices));
    }
    pending.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    let target = clients.iter().sum::<usize>().div_ceil(centers.len());
    for (_, route, choices) in pending {
        let group = choices
            .iter()
            .find(|&&(_, id)| sizes[id] < target)
            .expect("Unassigned clients require an underfilled group")
            .1;
        groups[group].push(route);
        sizes[group] += clients[route];
    }
    groups
}

fn remove_strings(
    data: &Problem,
    routes: &mut [Vec<usize>],
    rng: &mut SmallRng,
) -> Vec<usize> {
    let anchor = rng.gen_range(1..data.nb_nodes);
    let mut nearest: Vec<_> = routes
        .iter()
        .enumerate()
        .map(|(index, route)| {
            let (distance, pos) = (1..route.len() - 1)
                .map(|pos| (data.dm(anchor, route[pos]), pos))
                .min()
                .unwrap();
            (distance, index, pos)
        })
        .collect();
    nearest.sort_unstable();
    let count = rng.gen_range(2..=5);
    let mut removed = Vec::new();
    for (_, index, pos) in nearest.into_iter().take(count) {
        let route = &mut routes[index];
        let length = rng.gen_range(1..=5.min(route.len() - 2));
        let start = pos.saturating_sub(rng.gen_range(0..length)).clamp(1, route.len() - length - 1);
        removed.extend(route.drain(start..start + length));
    }
    removed.shuffle(rng);
    removed
}

pub(super) fn diversify(
    data: Problem,
    seed: Vec<Vec<usize>>,
    rng: &mut SmallRng,
    reserve: u64,
) -> Option<Vec<Vec<usize>>> {
    if fuel_left() <= reserve || seed.len() < 2 || seed.iter().any(|r| r.len() < 3) {
        return None;
    }
    let mut params = Params::preset(3, &data);
    params.allow_swap3 = true;
    params.granularity = 30;
    params.granularity2 = 40;
    params.mu_start = 8;
    params.max_it_noimprov = 320;
    params.max_it_total = 900;
    let (initial, _, _) = Individual::evaluate_routes(&data, &seed);
    let mut search = Genetic::new(data, params);
    for penalty in [2, 6, 18, 50] {
        if fuel_left() <= reserve {
            return None;
        }
        let mut routes = seed.clone();
        let removed = remove_strings(&search.data, &mut routes, rng);
        let repair = Params { penalty_capa: penalty, penalty_tw: penalty, ..params };
        search.inherited.push(Genetic::insert_clients(&search.data, &repair, routes, removed));
    }
    let best = search.run_until(rng, None, Some(&seed), reserve, true, 0)?;
    (best.load_excess == 0 && best.tw_violation == 0 && best.nb_routes <= seed.len()
        && best.distance < initial).then_some(best.routes)
}

fn descend(
    search: &mut LocalSearch,
    seed: &[Vec<usize>],
    params: Params,
    rng: &mut SmallRng,
) -> Option<(i32, Vec<Vec<usize>>)> {
    let mut trial = seed.to_vec();
    let removed = remove_strings(&search.data, &mut trial, rng);
    let start = Genetic::insert_clients(&search.data, &params, trial, removed);
    let mut routes = search.run_from_routes(&start, &[], params, rng);
    let (_, time, load) = search.evaluated_metrics();
    if time != 0 || load != 0 {
        routes = search.continue_repair(rng, params, 20);
    }
    let (distance, time, load) = search.evaluated_metrics();
    (time == 0 && load == 0).then_some((distance, routes))
}

pub(super) fn improve(
    data: Problem,
    routes: Vec<Vec<usize>>,
    rng: &mut SmallRng,
    reserve: u64,
) -> Option<Vec<Vec<usize>>> {
    let mut params = Params::preset(2, &data);
    let (initial, _, _) = Individual::evaluate_routes(&data, &routes);
    let mut search = LocalSearch::new(Arc::new(data), params);
    let mut best = routes;
    let mut best_cost = initial;
    let mut current = best.clone();
    for iteration in 0..96 {
        if fuel_left() <= reserve {
            break;
        }
        if iteration % 8 == 0 {
            current.clone_from(&best);
        }
        let penalty = [2, 5, 10, 20][iteration % 4];
        params.penalty_capa = penalty;
        params.penalty_tw = penalty;
        let Some((distance, next)) = descend(&mut search, &current, params, rng) else {
            continue;
        };
        if distance < best_cost {
            best_cost = distance;
            best.clone_from(&next);
        }
        if distance <= best_cost + best_cost / 200 {
            current = next;
        }
    }
    (best_cost < initial).then_some(best)
}
