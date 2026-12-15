use super::genetic::Genetic;
use super::individual::Individual;
use super::local_search::LocalSearch;
use super::params::Params;
use super::problem::Problem;
use rand::{rngs::SmallRng, seq::SliceRandom};

fn connections(search: &LocalSearch, routes: &[Vec<usize>]) -> Vec<Vec<usize>> {
    let mut owner = vec![0; search.data.nb_nodes];
    for (id, route) in routes.iter().enumerate() {
        for &client in &route[1..route.len() - 1] {
            owner[client] = id;
        }
    }
    let mut links = vec![vec![0; routes.len()]; routes.len()];
    for client in 1..owner.len() {
        let a = owner[client];
        for (rank, &other) in search.predecessors(client).iter().take(12).enumerate() {
            let b = owner[other];
            if a != b {
                links[a][b] += 12 - rank;
                links[b][a] += 12 - rank;
            }
        }
    }
    links
}

struct Segment {
    start: usize,
    end: usize,
    edges: i32,
    load: i32,
}

fn segments(data: &Problem, route: &[usize]) -> Vec<Segment> {
    let mut blocks = Vec::with_capacity(5 * route.len());
    for start in 1..route.len() - 1 {
        let mut load = 0;
        for end in start + 1..=(start + 5).min(route.len() - 1) {
            let edges = data.dm(route[start - 1], route[start]) + data.dm(route[end - 1], route[end]);
            load += data.nd(route[end - 1]).demand;
            blocks.push(Segment { start, end, edges, load });
        }
    }
    blocks
}

impl Segment {
    fn added_edges(&self, data: &Problem, route: &[usize], incoming: &[usize]) -> i32 {
        data.dm(route[self.start - 1], incoming[0])
            + data.dm(incoming[incoming.len() - 1], route[self.end])
    }

    fn replace(&self, route: &[usize], incoming: &[usize]) -> Vec<usize> {
        [&route[..self.start], incoming, &route[self.end..]].concat()
    }
}

fn best_exchange(data: &Problem, left: &[usize], right: &[usize]) -> Option<[Vec<usize>; 2]> {
    let mut best = None;
    let mut saving = 0;
    let slack = |route: &[usize]| {
        data.max_capacity - route.iter().map(|&id| data.nd(id).demand).sum::<i32>()
    };
    let left_slack = slack(left);
    let right_slack = slack(right);
    let blocks = segments(data, right);
    for first in segments(data, left) {
        let outgoing = &left[first.start..first.end];
        for second in &blocks {
            let transfer = first.load - second.load;
            if transfer > right_slack || -transfer > left_slack {
                continue;
            }
            let incoming = &right[second.start..second.end];
            let gain = first.edges + second.edges
                - first.added_edges(data, left, incoming)
                - second.added_edges(data, right, outgoing);
            if gain <= saving {
                continue;
            }
            let trial = [first.replace(left, incoming), second.replace(right, outgoing)];
            let (_, time, excess) = Individual::evaluate_routes(data, &trial);
            if time == 0 && excess == 0 {
                best = Some(trial);
                saving = gain;
            }
        }
    }
    best
}

pub(super) fn exchange(search: &LocalSearch, routes: &mut [Vec<usize>], reserve: u64) -> bool {
    let mut changed = false;
    for (index, weights) in connections(search, routes).into_iter().enumerate() {
        let mut neighbors: Vec<_> = (index + 1..routes.len())
            .filter(|&other| weights[other] > 0)
            .collect();
        neighbors.sort_unstable_by_key(|&other| (std::cmp::Reverse(weights[other]), other));
        for other in neighbors.into_iter().take(8) {
            if super::reverse_mode::fuel_left() <= reserve {
                return changed;
            }
            if let Some([first, second]) = best_exchange(&search.data, &routes[index], &routes[other]) {
                routes[index] = first;
                routes[other] = second;
                changed = true;
            }
        }
    }
    changed
}

pub(super) fn groups(
    search: &LocalSearch,
    routes: &[Vec<usize>],
    count: usize,
    rng: &mut SmallRng,
) -> Vec<Vec<usize>> {
    let count = count.min(routes.len()).max(1);
    if count == 1 {
        return vec![(0..routes.len()).collect()];
    }
    let links = connections(search, routes);
    let mut remaining: Vec<_> = (0..routes.len()).collect();
    remaining.shuffle(rng);
    let mut groups = Vec::with_capacity(count);
    let mut sizes = Vec::with_capacity(count);
    let mut weights = Vec::with_capacity(count);
    let mut nearest = vec![0; routes.len()];
    for _ in 0..count {
        let pos = (0..remaining.len()).min_by_key(|&i| nearest[remaining[i]]).unwrap();
        let seed = remaining.swap_remove(pos);
        for &id in &remaining {
            nearest[id] = nearest[id].max(links[seed][id]);
        }
        groups.push(vec![seed]);
        sizes.push(routes[seed].len() - 2);
        weights.push(links[seed].clone());
    }
    while !remaining.is_empty() {
        let group = (0..count).min_by_key(|&g| sizes[g]).unwrap();
        let pos = (0..remaining.len()).max_by_key(|&i| {
            let id = remaining[i];
            weights[group][id] * 256 / routes[id].len()
        }).unwrap();
        let next = remaining.swap_remove(pos);
        groups[group].push(next);
        sizes[group] += routes[next].len() - 2;
        for &id in &remaining {
            weights[group][id] += links[next][id];
        }
    }
    groups
}

pub(super) fn intensify(
    data: Problem,
    seed: Vec<Vec<usize>>,
    rng: &mut SmallRng,
    reserve: u64,
) -> Option<Vec<Vec<usize>>> {
    let mut params = Params::preset(3, &data);
    params.mu_start = 5;
    params.max_it_noimprov = 112;
    params.max_it_total = 280;
    let (cost, _, _) = Individual::evaluate_routes(&data, &seed);
    let mut search = Genetic::new(data, params);
    let found = search.run_until(rng, None, Some(&seed), reserve, true, 0)?;
    (found.load_excess == 0 && found.tw_violation == 0 && found.nb_routes <= seed.len()
        && found.distance < cost).then_some(found.routes)
}

pub(super) fn fit_fleet(
    data: &Problem,
    mut params: Params,
    mut routes: Vec<Vec<usize>>,
) -> Option<Vec<Vec<usize>>> {
    if routes.len() != data.nb_vehicles + 1 || data.nb_vehicles == 0 {
        return None;
    }
    let (pos, short) = routes.iter().enumerate().min_by_key(|(_, r)| r.len())?;
    if short.len() > 6 {
        return None;
    }
    let removed = routes.swap_remove(pos);
    params.penalty_capa = 10_000;
    params.penalty_tw = 10_000;
    let clients = removed[1..removed.len() - 1].to_vec();
    let trial = Genetic::insert_clients(data, &params, routes, clients);
    let (_, warp, excess) = Individual::evaluate_routes(data, &trial);
    (warp == 0 && excess == 0).then_some(trial)
}

pub(super) fn splice(
    data: &Problem,
    mut params: Params,
    best: &mut Vec<Vec<usize>>,
    cost: &mut i64,
    seed: &[Vec<usize>],
    donors: &[Vec<Vec<usize>>],
    reserve: u64,
) {
    params.penalty_capa = 10_000;
    params.penalty_tw = 10_000;
    let mut selected = vec![false; data.nb_nodes];
    let mut tried: Vec<&Vec<usize>> = Vec::new();
    for incoming in seed.iter().chain(donors.iter().take(4).flatten()) {
        if tried.len() >= 24 || super::reverse_mode::fuel_left() <= reserve {
            return;
        }
        if best.contains(incoming) || tried.contains(&incoming) {
            continue;
        }
        if incoming.len() < 3 || incoming[0] != 0 || incoming.last() != Some(&0) {
            continue;
        }
        tried.push(incoming);
        selected.fill(false);
        if incoming[1..incoming.len() - 1].iter().any(|&id| {
            if id == 0 || id >= selected.len() || selected[id] {
                return true;
            }
            selected[id] = true;
            false
        }) {
            continue;
        }
        let mut overlap = 0;
        let mut replace = 0;
        for (index, route) in best.iter().enumerate() {
            let shared = route.iter().filter(|&&id| selected[id]).count();
            if shared > overlap {
                overlap = shared;
                replace = index;
            }
        }
        if overlap == 0 || best[replace].len() > overlap + 6 {
            continue;
        }
        let missing = best[replace].iter().copied().filter(|&id| id != 0 && !selected[id]).collect();
        let mut trial = best.clone();
        for route in &mut trial {
            route.retain(|&id| !selected[id]);
        }
        trial[replace].clone_from(incoming);
        let trial = Genetic::insert_clients(data, &params, trial, missing);
        let (distance, warp, excess) = Individual::evaluate_routes(data, &trial);
        if warp == 0 && excess == 0 && trial.len() <= data.nb_vehicles && i64::from(distance) < *cost {
            *best = trial;
            *cost = i64::from(distance);
        }
    }
}
