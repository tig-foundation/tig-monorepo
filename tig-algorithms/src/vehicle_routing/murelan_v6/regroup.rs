use super::genetic::Genetic;
use super::individual::Individual;
use super::local_search::LocalSearch;
use super::params::Params;
use super::problem::Problem;
use super::sequence::Sequence;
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

fn bridge(search: &LocalSearch, routes: &[Vec<usize>], tried: &[bool]) -> Option<(usize, usize)> {
    let data = &search.data;
    let mut following = vec![(0, 0); data.nb_nodes];
    for (id, route) in routes.iter().enumerate() {
        for pair in route[1..].windows(2) {
            following[pair[0]] = (id, pair[1]);
        }
    }
    let mut best = None;
    for (source, route) in routes.iter().enumerate() {
        for arc in route.windows(3) {
            let (left, client, right) = (arc[0], arc[1], arc[2]);
            if tried[client] {
                continue;
            }
            let saving = data.dm(left, client) + data.dm(client, right) - data.dm(left, right);
            for &pred in search.predecessors(client).iter().take(12) {
                let (dest, next) = following[pred];
                if source == dest {
                    continue;
                }
                let added = data.dm(pred, client) + data.dm(client, next) - data.dm(pred, next);
                let candidate = (saving - added, source, dest);
                if best.is_none_or(|old| candidate > old) {
                    best = Some(candidate);
                }
            }
        }
    }
    best.map(|(_, source, dest)| (source, dest))
}

pub(super) fn linked_group(
    search: &LocalSearch,
    routes: &[Vec<usize>],
    tried: &mut [bool],
    target: usize,
) -> Option<Vec<usize>> {
    let (source, dest) = bridge(search, routes, tried)?;
    let links = connections(search, routes);
    let mut group = vec![source, dest];
    let mut size = routes[source].len() + routes[dest].len() - 4;
    for &client in &routes[source][1..routes[source].len() - 1] {
        tried[client] = true;
    }
    while size < target {
        let next = (0..routes.len())
            .filter(|id| !group.contains(id))
            .map(|id| {
                let weight: usize = group.iter().map(|&other| links[other][id]).sum();
                (weight * 256 / routes[id].len(), id)
            })
            .max();
        let Some((1.., id)) = next else {
            break;
        };
        size += routes[id].len() - 2;
        group.push(id);
    }
    Some(group)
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

struct Cut {
    route: usize,
    start: usize,
    end: usize,
    head: Sequence,
    tail: Sequence,
    block: Option<Sequence>,
    edges: i32,
}

impl Cut {
    fn enumerate(data: &Problem, id: usize, route: &[usize], cuts: &mut Vec<Self>) {
        let last = route.len() - 1;
        let mut tails = vec![Sequence::default(); route.len()];
        tails[last] = Sequence::singleton(data, 0);
        for i in (1..last).rev() {
            tails[i] = Sequence::join2(data, &Sequence::singleton(data, route[i]), &tails[i + 1]);
        }
        let mut head = Sequence::singleton(data, 0);
        for start in 1..=last {
            let first = data.dm(route[start - 1], route[start]);
            let mut block = None;
            for end in start..=(start + 3).min(last) {
                let mut edges = first;
                if end > start {
                    let node = Sequence::singleton(data, route[end - 1]);
                    block = Some(match block {
                        None => node,
                        Some(prev) => Sequence::join2(data, &prev, &node),
                    });
                    edges += data.dm(route[end - 1], route[end]);
                }
                cuts.push(Self { route: id, start, end, head, tail: tails[end], block, edges });
            }
            head = Sequence::join2_with_travel(&head, &Sequence::singleton(data, route[start]), first);
        }
    }

    fn edge_delta(&self, data: &Problem, incoming: Option<Sequence>) -> Option<i32> {
        let left = self.head.last_node as usize;
        let right = self.tail.first_node as usize;
        let load = self.head.load + self.tail.load;
        if let Some(block) = incoming {
            if load + block.load > data.max_capacity {
                return None;
            }
            let before = data.dm(left, block.first_node as usize);
            let after = data.dm(block.last_node as usize, right);
            (Sequence::tw3_with_travel(&self.head, &block, &self.tail, before, after) == 0)
                .then_some(before + after - self.edges)
        } else {
            let bridge = data.dm(left, right);
            (load <= data.max_capacity && Sequence::tw2_with_travel(&self.head, &self.tail, bridge) == 0)
                .then_some(bridge - self.edges)
        }
    }
}

fn outgoing_moves(
    data: &Problem,
    cuts: &[Cut],
    offsets: &[usize],
    neighbors: &[usize],
    a: usize,
    candidates: &mut Vec<(i32, usize)>,
    outgoing: &mut Vec<(i32, usize)>,
) {
    candidates.clear();
    for &other in neighbors {
        let mut insertion = None;
        for b in offsets[other]..offsets[other + 1] {
            if let Some(delta) = cuts[b].edge_delta(data, cuts[a].block) {
                if cuts[b].block.is_some() {
                    candidates.push((delta, b));
                } else if insertion.is_none_or(|old| (delta, b) < old) {
                    insertion = Some((delta, b));
                }
            }
        }
        outgoing.extend(insertion);
    }
    if candidates.len() > 12 {
        candidates.select_nth_unstable(12);
        candidates.truncate(12);
    }
    outgoing.extend_from_slice(candidates);
}

fn best_cycle(
    data: &Problem,
    cuts: &[Cut],
    moves: &[Vec<(i32, usize)>],
    range: impl Iterator<Item = usize>,
) -> Option<(i32, [usize; 3])> {
    let mut best = None;
    for a in range {
        for &(ab, b) in &moves[a] {
            for &(bc, c) in &moves[b] {
                if cuts[c].route == cuts[a].route {
                    continue;
                }
                if let Some(ca) = cuts[a].edge_delta(data, cuts[c].block) {
                    let proposal = (ab + bc + ca, [a, b, c]);
                    if proposal.0 < 0 && best.is_none_or(|old| proposal < old) {
                        best = Some(proposal);
                    }
                }
            }
        }
    }
    best
}

fn apply_cycles(
    routes: &[Vec<usize>],
    cuts: &[Cut],
    mut proposals: Vec<(i32, [usize; 3])>,
) -> Option<Vec<Vec<usize>>> {
    if proposals.is_empty() {
        return None;
    }
    proposals.sort_unstable();
    let mut used = vec![false; routes.len()];
    let mut next = routes.to_vec();
    for (_, cycle) in proposals {
        if cycle.iter().any(|&i| used[cuts[i].route]) {
            continue;
        }
        for i in 0..3 {
            let src = &cuts[cycle[i]];
            let dst = &cuts[cycle[(i + 1) % 3]];
            used[dst.route] = true;
            let incoming = &routes[src.route][src.start..src.end];
            next[dst.route].splice(dst.start..dst.end, incoming.iter().copied());
        }
    }
    next.retain(|route| route.len() > 2);
    Some(next)
}

pub(super) fn transfer(search: &LocalSearch, routes: &[Vec<usize>], reserve: u64) -> Option<Vec<Vec<usize>>> {
    if routes.len() < 3 || super::reverse_mode::fuel_left() <= reserve {
        return None;
    }
    let data = search.data.as_ref();
    let mut cuts = Vec::with_capacity(4 * data.nb_nodes);
    let mut offsets = vec![0];
    for (id, route) in routes.iter().enumerate() {
        Cut::enumerate(data, id, route, &mut cuts);
        offsets.push(cuts.len());
    }
    let mut moves = vec![Vec::new(); cuts.len()];
    let mut candidates = Vec::new();
    for (id, weights) in connections(search, routes).into_iter().enumerate() {
        let mut neighbors: Vec<_> = (0..routes.len()).filter(|&r| weights[r] > 0).collect();
        neighbors.sort_unstable_by_key(|&r| (std::cmp::Reverse(weights[r]), r));
        neighbors.truncate(8);
        for a in offsets[id]..offsets[id + 1] {
            if super::reverse_mode::fuel_left() <= reserve {
                return None;
            }
            if cuts[a].block.is_none() {
                continue;
            }
            outgoing_moves(data, &cuts, &offsets, &neighbors, a, &mut candidates, &mut moves[a]);
        }
    }

    let mut proposals = Vec::new();
    for pair in offsets.windows(2) {
        if super::reverse_mode::fuel_left() <= reserve {
            break;
        }
        proposals.extend(best_cycle(data, &cuts, &moves, pair[0]..pair[1]));
    }
    apply_cycles(routes, &cuts, proposals)
}

const WINDOW_CLIENTS: usize = 8;

struct Window {
    start: usize,
    end: usize,
    head: Sequence,
    tail: Sequence,
}

impl Window {
    fn around(data: &Problem, route: &[usize], pos: usize, width: usize) -> Self {
        let width = width.min(route.len() - 2);
        let start = pos.saturating_sub(width / 2).clamp(1, route.len() - 1 - width);
        let end = start + width;
        let mut head = Sequence::singleton(data, 0);
        for &client in &route[1..start] {
            head = Sequence::join2(data, &head, &Sequence::singleton(data, client));
        }
        let mut tail = Sequence::singleton(data, 0);
        for &client in route[end..route.len() - 1].iter().rev() {
            tail = Sequence::join2(data, &Sequence::singleton(data, client), &tail);
        }
        Self { start, end, head, tail }
    }

    fn replace(&self, route: &[usize], clients: &[usize], path: Path) -> Vec<usize> {
        let mut next = route[..self.start].to_vec();
        for &index in &path.order[..path.len] {
            next.push(clients[index as usize]);
        }
        next.extend_from_slice(&route[self.end..]);
        next
    }
}

#[derive(Clone, Copy, Default)]
struct Path {
    order: [u8; WINDOW_CLIENTS],
    len: usize,
    distance: i32,
}

struct Paths<'a> {
    data: &'a Problem,
    clients: &'a [usize],
    tail: Sequence,
    labels: &'a mut [Vec<(i32, i32)>],
    best: &'a mut [Option<Path>],
}

impl Paths<'_> {
    fn visit(&mut self, mask: usize, last: usize, time: i32, capacity: i32, path: Path) {
        let to_tail = self.data.dm(last, self.tail.first_node as usize);
        if time + to_tail <= self.tail.tau_plus {
            let distance = path.distance + to_tail + self.tail.distance;
            if self.best[mask].is_none_or(|old| distance < old.distance) {
                self.best[mask] = Some(Path { distance, ..path });
            }
        }
        let mut remaining = (self.best.len() - 1) ^ mask;
        while remaining != 0 {
            let i = remaining.trailing_zeros() as usize;
            remaining &= remaining - 1;
            let client = self.clients[i];
            let node = self.data.nd(client);
            let travel = self.data.dm(last, client);
            let start = node.start_tw.max(time + travel);
            if node.demand > capacity || start > node.end_tw {
                continue;
            }
            let next = mask | (1 << i);
            let distance = path.distance + travel;
            let labels = &mut self.labels[next * self.clients.len() + i];
            if labels.iter().any(|&(d, t)| d <= distance && t <= start) {
                continue;
            }
            labels.retain(|&(d, t)| d < distance || t < start);
            labels.push((distance, start));
            let mut child = Path { distance, len: path.len + 1, ..path };
            child.order[path.len] = i as u8;
            self.visit(next, client, start + node.service_time, capacity - node.demand, child);
        }
    }
}

#[derive(Default)]
struct PairSearch {
    labels: Vec<Vec<(i32, i32)>>,
    left: Vec<Option<Path>>,
    right: Vec<Option<Path>>,
}

impl PairSearch {
    fn enumerate(
        data: &Problem, window: &Window, clients: &[usize],
        labels: &mut Vec<Vec<(i32, i32)>>, best: &mut Vec<Option<Path>>,
    ) {
        let count = 1 << clients.len();
        labels.resize_with(count * clients.len(), Vec::new);
        for row in labels.iter_mut() {
            row.clear();
        }
        best.clear();
        best.resize(count, None);
        let head = window.head;
        let tail = window.tail;
        let capacity = data.max_capacity - head.load - tail.load;
        let path = Path { distance: head.distance, ..Path::default() };
        Paths { data, clients, tail, labels, best }
            .visit(0, head.last_node as usize, head.earliest_end, capacity, path);
    }

    fn improve(
        &mut self, data: &Problem, a: &[usize], b: &[usize], left: &Window, right: &Window,
    ) -> Option<[Vec<usize>; 2]> {
        let clients = [&a[left.start..left.end], &b[right.start..right.end]].concat();
        if clients.len() > WINDOW_CLIENTS {
            return None;
        }
        Self::enumerate(data, left, &clients, &mut self.labels, &mut self.left);
        Self::enumerate(data, right, &clients, &mut self.labels, &mut self.right);
        let initial: i32 = a.windows(2).chain(b.windows(2)).map(|w| data.dm(w[0], w[1])).sum();
        let (first, second) = self.left.iter().zip(self.right.iter().rev())
            .filter_map(|(&x, &y)| Some((x?, y?)))
            .min_by_key(|(x, y)| x.distance + y.distance)?;
        (first.distance + second.distance < initial).then(|| [
            left.replace(a, &clients, first), right.replace(b, &clients, second),
        ])
    }
}

fn window_positions(data: &Problem, a: &[usize], b: &[usize], pass: usize) -> (usize, usize) {
    let mut best = (i32::MAX, 1, 1);
    for i in 1..a.len() - 1 {
        for j in 1..b.len() - 1 {
            let cost = |r: &[usize], p: usize, v| data.dm(r[p - 1], v) + data.dm(v, r[p + 1]);
            let delta = cost(a, i, b[j]) + cost(b, j, a[i]) - cost(a, i, a[i]) - cost(b, j, b[j]);
            let proximity = data.dm(a[i], b[j]);
            let score = match pass % 3 {
                0 => delta + proximity,
                1 => proximity,
                _ => delta,
            };
            best = best.min((score, i, j));
        }
    }
    (best.1, best.2)
}

pub(super) fn optimize_pairs(
    search: &LocalSearch, routes: &mut Vec<Vec<usize>>, pass: usize, reserve: u64,
) -> bool {
    if routes.len() < 2 || super::reverse_mode::fuel_left() <= reserve {
        return false;
    }
    let mut pairs = Vec::new();
    for (i, links) in connections(search, routes).into_iter().enumerate() {
        let mut row: Vec<_> = links.into_iter().enumerate().filter(|&(_, w)| w > 0)
            .map(|(j, w)| (std::cmp::Reverse(w), i.min(j), i.max(j))).collect();
        row.sort_unstable();
        pairs.extend(row.into_iter().take(3));
    }
    pairs.sort_unstable();
    pairs.dedup();
    let mut solver = PairSearch::default();
    let data = search.data.as_ref();
    let mut changed = false;
    for (_, i, j) in pairs {
        if super::reverse_mode::fuel_left() <= reserve {
            break;
        }
        let (a, b) = (&routes[i], &routes[j]);
        if a.len() < 3 || b.len() < 3 {
            continue;
        }
        let (x, y) = window_positions(data, a, b, pass);
        let width = [4, 3, 5][pass % 3];
        let left = Window::around(data, a, x, width);
        let right = Window::around(data, b, y, WINDOW_CLIENTS - width);
        if let Some([first, second]) = solver.improve(data, a, b, &left, &right) {
            routes[i] = first;
            routes[j] = second;
            changed = true;
        }
    }
    routes.retain(|route| route.len() > 2);
    changed
}

pub(super) fn groups(
    search: &LocalSearch,
    routes: &[Vec<usize>],
    count: usize,
    rng: &mut SmallRng,
) -> Vec<Vec<usize>> {
    group_routes(search, routes, count, rng, None)
}

pub(super) fn group_routes(
    search: &LocalSearch,
    routes: &[Vec<usize>],
    count: usize,
    rng: &mut SmallRng,
    transfer_floor: Option<u64>,
) -> Vec<Vec<usize>> {
    let count = count.min(routes.len()).max(1);
    if count == 1 {
        return vec![(0..routes.len()).collect()];
    }
    let mut links = connections(search, routes);
    if let Some(reserve) = transfer_floor {
        strengthen_transfers(search, routes, &mut links, reserve);
    }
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

fn append_slots(
    data: &Problem,
    clients: impl DoubleEndedIterator<Item = usize> + Clone,
    slots: &mut Vec<(Sequence, Sequence)>,
) {
    let start = slots.len();
    let depot = Sequence::singleton(data, 0);
    let mut head = depot;
    slots.push((head, depot));
    for node in clients.clone() {
        head = Sequence::join2(data, &head, &Sequence::singleton(data, node));
        slots.push((head, depot));
    }
    let mut tail = depot;
    for (slot, node) in slots[start..].iter_mut().rev().skip(1).zip(clients.rev()) {
        tail = Sequence::join2(data, &Sequence::singleton(data, node), &tail);
        slot.1 = tail;
    }
}

fn strengthen_transfers(
    search: &LocalSearch,
    routes: &[Vec<usize>],
    links: &mut [Vec<usize>],
    reserve: u64,
) {
    if super::reverse_mode::fuel_left() <= reserve {
        return;
    }
    let data = search.data.as_ref();
    let mut after = vec![(0, 0); data.nb_nodes];
    let mut slots = Vec::with_capacity(data.nb_nodes + routes.len());
    for (id, route) in routes.iter().enumerate() {
        let clients = &route[1..route.len() - 1];
        for (pos, &client) in clients.iter().enumerate() {
            after[client] = (id, slots.len() + pos + 1);
        }
        append_slots(data, clients.iter().copied(), &mut slots);
    }
    for client in 1..data.nb_nodes {
        if super::reverse_mode::fuel_left() <= reserve {
            break;
        }
        let (source, pos) = after[client];
        let left = &slots[pos - 1].0;
        let right = &slots[pos].1;
        let pred = left.last_node as usize;
        let succ = right.first_node as usize;
        let bridge = data.dm(pred, succ);
        if Sequence::tw2_with_travel(left, right, bridge) != 0 {
            continue;
        }
        let saving = data.dm(pred, client) + data.dm(client, succ) - bridge;
        let block = Sequence::singleton(data, client);
        for &neighbor in search.predecessors(client).iter().take(12) {
            let (destination, index) = after[neighbor];
            let (head, tail) = &slots[index];
            if source == destination || head.load + block.load + tail.load > data.max_capacity {
                continue;
            }
            let next = tail.first_node as usize;
            let before = data.dm(neighbor, client);
            let last = data.dm(client, next);
            let extra = before + last - data.dm(neighbor, next);
            if extra > saving + saving.max(0) / 4
                || Sequence::tw3_with_travel(head, &block, tail, before, last) != 0
            {
                continue;
            }
            let weight = if extra < saving { 24 } else { 8 };
            links[source][destination] += weight;
            links[destination][source] += weight;
        }
    }
}

fn best_insertion(
    data: &Problem,
    slots: &[(Sequence, Sequence)],
    block: &Sequence,
    original: i32,
) -> Option<(i32, usize)> {
    if slots.first()?.1.load + block.load > data.max_capacity {
        return None;
    }
    let mut best = None;
    for (index, (left, right)) in slots.iter().enumerate() {
        let before = data.dm(left.last_node as usize, block.first_node as usize);
        let after = data.dm(block.last_node as usize, right.first_node as usize);
        let delta = left.distance + before + block.distance + after + right.distance - original;
        let proposal = (delta, index + 1);
        if best.is_none_or(|old| proposal < old)
            && Sequence::tw3_with_travel(left, block, right, before, after) == 0
        {
            best = Some(proposal);
        }
    }
    best
}

const MAX_DISPLACED: usize = 4;

fn insert_constrained(data: &Problem, routes: &mut [Vec<usize>], missing: &[usize]) -> Option<()> {
    if missing.len() > MAX_DISPLACED {
        return None;
    }
    let mut pending = missing.to_vec();
    let mut choices = vec![[None; MAX_DISPLACED]; routes.len()];
    let mut slots = Vec::new();
    let mut changed = None;
    while !pending.is_empty() {
        for (id, route) in routes.iter().enumerate() {
            if changed.is_some_and(|index| id != index) {
                continue;
            }
            slots.clear();
            append_slots(data, route[1..route.len() - 1].iter().copied(), &mut slots);
            let (head, tail) = &slots[0];
            let base = Sequence::join2(data, head, tail).distance;
            for (k, &client) in pending.iter().enumerate() {
                let block = Sequence::singleton(data, client);
                choices[id][k] =
                    best_insertion(data, &slots, &block, base).map(|(delta, pos)| (delta, id, pos));
            }
        }
        let mut chosen = None;
        for k in 0..pending.len() {
            let mut first = None;
            let mut second = None;
            for option in choices.iter().filter_map(|row| row[k]) {
                if first.is_none_or(|best| option < best) {
                    second = first;
                    first = Some(option);
                } else if second.is_none_or(|old| option < old) {
                    second = Some(option);
                }
            }
            let (delta, id, pos) = first?;
            let regret = second.map_or(i64::MAX, |other| i64::from(other.0) - i64::from(delta));
            let rank = (std::cmp::Reverse(regret), delta, k, id, pos);
            if chosen.is_none_or(|old| rank < old) {
                chosen = Some(rank);
            }
        }
        let (_, _, k, id, pos) = chosen?;
        routes[id].insert(pos, pending.swap_remove(k));
        for row in &mut choices {
            row[k] = row[pending.len()];
        }
        changed = Some(id);
    }
    Some(())
}

fn repair_fragment(
    data: &Problem,
    params: &Params,
    mut routes: Vec<Vec<usize>>,
    missing: Vec<usize>,
    limit: i64,
) -> Option<(Vec<Vec<usize>>, i64)> {
    if (2..=MAX_DISPLACED).contains(&missing.len()) {
        if insert_constrained(data, &mut routes, &missing).is_some() {
            let (distance, warp, excess) = Individual::evaluate_routes(data, &routes);
            if warp == 0 && excess == 0 && i64::from(distance) < limit {
                routes.retain(|route| route.len() > 2);
                return Some((routes, i64::from(distance)));
            }
        }
        for route in &mut routes {
            route.retain(|client| !missing.contains(client));
        }
    }
    let trial = Genetic::insert_clients(data, params, routes, missing);
    let (distance, warp, excess) = Individual::evaluate_routes(data, &trial);
    (warp == 0 && excess == 0 && i64::from(distance) < limit)
        .then_some((trial, i64::from(distance)))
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
    repair_fragment(data, &params, routes, clients, i64::MAX).map(|(routes, _)| routes)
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
        if let Some((routes, distance)) = repair_fragment(data, &params, trial, missing, *cost) {
            if routes.len() <= data.nb_vehicles {
                *best = routes;
                *cost = distance;
            }
        }
    }
}

struct Removal {
    cut: Cut,
    original: i32,
    slot_start: usize,
    slot_end: usize,
    move_start: usize,
    move_end: usize,
}

impl Removal {
    fn slot_count(route: &[usize]) -> usize {
        let singles = route.len() - 2;
        let pairs = singles.saturating_sub(1);
        singles + 1 + singles * singles + pairs * pairs
    }

    fn new(
        data: &Problem,
        route: &[usize],
        cut: Cut,
        slots: &mut Vec<(Sequence, Sequence)>,
    ) -> Self {
        let original = cut.head.distance
            + cut.tail.distance
            + cut.edges
            + cut.block.map_or(0, |block| block.distance);
        let remaining = route[1..cut.start]
            .iter()
            .chain(&route[cut.end..route.len() - 1]);
        let slot_start = slots.len();
        append_slots(data, remaining.copied(), slots);
        Self {
            cut,
            original,
            slot_start,
            slot_end: slots.len(),
            move_start: 0,
            move_end: 0,
        }
    }

    fn place(
        &self,
        data: &Problem,
        slots: &[(Sequence, Sequence)],
        incoming: Option<Sequence>,
    ) -> Option<(i32, usize)> {
        let Some(block) = incoming else {
            let removed = self.cut.block?;
            return self
                .cut
                .edge_delta(data, None)
                .map(|delta| (delta - removed.distance, 1));
        };
        let candidates = &slots[self.slot_start..self.slot_end];
        best_insertion(data, candidates, &block, self.original)
    }
}

#[derive(Clone, Copy, Eq, Ord, PartialEq, PartialOrd)]
struct Placement {
    delta: i32,
    source: usize,
    destination: usize,
    position: usize,
}

type RelocationCycle = (i32, [Placement; 2], Option<Placement>);

struct Relocations<'a> {
    data: &'a Problem,
    options: Vec<Removal>,
    offsets: Vec<usize>,
    slots: Vec<(Sequence, Sequence)>,
    moves: Vec<Placement>,
}

impl<'a> Relocations<'a> {
    const SHORTLIST: usize = 16;

    fn new(data: &'a Problem, routes: &[Vec<usize>]) -> Self {
        let mut offsets = vec![0];
        let mut options = Vec::new();
        let mut cuts = Vec::new();
        let capacity = routes.iter().map(|route| Removal::slot_count(route)).sum();
        let mut slots = Vec::with_capacity(capacity);
        for (id, route) in routes.iter().enumerate() {
            Cut::enumerate(data, id, route, &mut cuts);
            let selected = cuts.drain(..).filter(|cut| {
                (cut.start == 1 || cut.block.is_some()) && cut.end - cut.start <= 2
            });
            options.extend(selected.map(|cut| Removal::new(data, route, cut, &mut slots)));
            offsets.push(options.len());
        }
        let moves = Vec::with_capacity(options.len() * (Self::SHORTLIST + 1));
        Self {
            data,
            options,
            offsets,
            slots,
            moves,
        }
    }

    fn placement(&self, source: usize, destination: usize) -> Option<Placement> {
        let incoming = self.options[source].cut.block;
        let (delta, position) =
            self.options[destination].place(self.data, &self.slots, incoming)?;
        Some(Placement {
            delta,
            source,
            destination,
            position,
        })
    }

    fn shortlist(&mut self, source: usize, neighbors: &[usize]) {
        let start = self.moves.len();
        let destinations = neighbors
            .iter()
            .flat_map(|&other| self.offsets[other]..self.offsets[other + 1]);
        for destination in destinations {
            if let Some(step) = self.placement(source, destination) {
                self.moves.push(step);
            }
        }
        if self.moves.len() - start > Self::SHORTLIST {
            self.moves[start..].select_nth_unstable(Self::SHORTLIST);
            self.moves.truncate(start + Self::SHORTLIST);
        }
        self.options[source].move_start = start;
        self.options[source].move_end = self.moves.len();
    }

    fn outgoing(&self, source: usize) -> &[Placement] {
        let option = &self.options[source];
        &self.moves[option.move_start..option.move_end]
    }

    fn connect(&mut self, route: usize, weights: &[usize], reserve: u64) -> bool {
        let mut neighbors: Vec<_> = (0..weights.len()).filter(|&id| weights[id] > 0).collect();
        neighbors.sort_unstable_by_key(|&id| (std::cmp::Reverse(weights[id]), id));
        neighbors.truncate(10);
        for source in self.offsets[route]..self.offsets[route + 1] {
            if super::reverse_mode::fuel_left() <= reserve {
                return false;
            }
            self.shortlist(source, &neighbors);
        }
        true
    }

    fn close(
        &self,
        first: Placement,
        second: Option<Placement>,
        best: &mut Option<RelocationCycle>,
    ) {
        let last = second.unwrap_or(first).destination;
        if self.options[first.source].cut.route == self.options[last].cut.route {
            return;
        }
        let Some(end) = self.placement(last, first.source) else {
            return;
        };
        let delta = first.delta + second.map_or(0, |step| step.delta) + end.delta;
        if delta < best.as_ref().map_or(0, |pair| pair.0) {
            *best = Some((delta, [first, second.unwrap_or(end)], second.map(|_| end)));
        }
    }

    fn best_from(&self, source: usize) -> Option<RelocationCycle> {
        let mut best = None;
        for &first in self.outgoing(source) {
            self.close(first, None, &mut best);
            for &second in self.outgoing(first.destination) {
                self.close(first, Some(second), &mut best);
            }
        }
        best
    }

    fn apply(&self, routes: &[Vec<usize>], reserve: u64) -> Option<Vec<Vec<usize>>> {
        let mut cycles: Vec<_> = (0..self.options.len())
            .take_while(|_| super::reverse_mode::fuel_left() > reserve)
            .filter_map(|id| self.best_from(id))
            .collect();
        if cycles.is_empty() {
            return None;
        }
        cycles.sort_unstable();
        let mut next = routes.to_vec();
        let mut used = vec![false; routes.len()];
        for (_, pair, third) in cycles {
            let cycle = pair.into_iter().chain(third);
            if cycle
                .clone()
                .any(|step| used[self.options[step.destination].cut.route])
            {
                continue;
            }
            for step in cycle {
                let src = &self.options[step.source].cut;
                let dst = &self.options[step.destination].cut;
                used[dst.route] = true;
                let route = &mut next[dst.route];
                route.drain(dst.start..dst.end);
                let incoming = &routes[src.route][src.start..src.end];
                route.splice(step.position..step.position, incoming.iter().copied());
            }
        }
        next.retain(|route| route.len() > 2);
        Some(next)
    }
}

pub(super) fn reinsert_blocks(
    search: &LocalSearch,
    routes: &[Vec<usize>],
    reserve: u64,
) -> Option<Vec<Vec<usize>>> {
    if routes.len() < 2 || super::reverse_mode::fuel_left() <= reserve {
        return None;
    }
    let mut graph = Relocations::new(&search.data, routes);
    for (id, weights) in connections(search, routes).iter().enumerate() {
        if !graph.connect(id, weights, reserve) {
            return None;
        }
    }
    graph.apply(routes, reserve)
}

struct PoolRoute<'a> {
    nodes: &'a [usize],
    distance: i64,
    conflicts: u128,
}

struct RouteCover<'a> {
    routes: Vec<PoolRoute<'a>>,
    choices: Vec<u128>,
    best: u128,
    cost: i64,
    remaining: usize,
    reserve: u64,
}

impl<'a> RouteCover<'a> {
    fn add(&mut self, data: &Problem, nodes: &'a [usize]) {
        if nodes.len() < 3
            || nodes.len() > data.nb_nodes + 1
            || nodes[0] != 0
            || nodes.last() != Some(&0)
        {
            return;
        }
        let clients = &nodes[1..nodes.len() - 1];
        let mut seen = [0u64; 8];
        let mut matches = u128::MAX;
        let mut sequence = Sequence::singleton(data, 0);
        for &id in clients {
            if id == 0 || id >= data.nb_nodes {
                return;
            }
            let word = &mut seen[(id - 1) / 64];
            let bit = 1u64 << ((id - 1) % 64);
            if *word & bit != 0 {
                return;
            }
            *word |= bit;
            matches &= self.choices[id];
            sequence = Sequence::join2(data, &sequence, &Sequence::singleton(data, id));
        }
        sequence = Sequence::join2(data, &sequence, &Sequence::singleton(data, 0));
        if sequence.tw == 0 && sequence.load <= data.max_capacity {
            self.record(nodes, i64::from(sequence.distance), matches);
        }
    }

    fn record(&mut self, nodes: &'a [usize], distance: i64, mut matches: u128) {
        let route = PoolRoute {
            nodes,
            distance,
            conflicts: 0,
        };
        while matches != 0 {
            let other = &mut self.routes[matches.trailing_zeros() as usize];
            matches &= matches - 1;
            if other.nodes.len() != nodes.len() {
                continue;
            }
            if distance < other.distance {
                *other = route;
            }
            return;
        }
        if self.routes.len() == 128 {
            return;
        }
        let bit = 1u128 << self.routes.len();
        for &id in &nodes[1..nodes.len() - 1] {
            self.choices[id] |= bit;
        }
        self.routes.push(route);
    }

    fn prepare(&mut self) {
        self.choices.remove(0);
        self.choices.sort_unstable();
        self.choices.dedup();
        for &options in &self.choices {
            let mut bits = options;
            while bits != 0 {
                self.routes[bits.trailing_zeros() as usize].conflicts |= options;
                bits &= bits - 1;
            }
        }
    }

    fn next(&self, selected: u128, available: u128) -> Option<u128> {
        let mut fewest = 129;
        let mut next = None;
        for &options in &self.choices {
            if options & selected != 0 {
                continue;
            }
            let allowed = options & available;
            if allowed == 0 {
                return Some(0);
            }
            let count = allowed.count_ones();
            if count < fewest {
                fewest = count;
                next = Some(allowed);
            }
        }
        next
    }

    fn visit(&mut self, selected: u128, available: u128, fleet: usize, distance: i64) {
        if self.remaining == 0 || distance >= self.cost {
            return;
        }
        if super::reverse_mode::fuel_left() <= self.reserve {
            self.remaining = 0;
            return;
        }
        self.remaining -= 1;
        let Some(mut options) = self.next(selected, available) else {
            self.best = selected;
            self.cost = distance;
            return;
        };
        while fleet > 0 && options != 0 && self.remaining > 0 {
            let index = options.trailing_zeros() as usize;
            options &= options - 1;
            let route = &self.routes[index];
            self.visit(
                selected | (1u128 << index),
                available & !route.conflicts,
                fleet - 1,
                distance + route.distance,
            );
        }
    }
}

pub(super) fn combine_pool(
    data: &Problem,
    best: &mut Vec<Vec<usize>>,
    cost: &mut i64,
    seed: &[Vec<usize>],
    donors: &[Vec<Vec<usize>>],
    reserve: u64,
) {
    if !(3..=513).contains(&data.nb_nodes)
        || best.len() > 128
        || (donors.is_empty() && best.as_slice() == seed)
    {
        return;
    }
    let mut cover = RouteCover {
        routes: Vec::with_capacity((best.len() * 3).min(128)),
        choices: vec![0; data.nb_nodes],
        best: 0,
        cost: *cost,
        remaining: 384,
        reserve,
    };
    for route in best
        .iter()
        .chain(seed)
        .chain(donors.iter().take(4).flatten())
    {
        if super::reverse_mode::fuel_left() <= reserve {
            return;
        }
        cover.add(data, route);
    }
    if cover.routes.len() == best.len()
        && cover
            .routes
            .iter()
            .zip(best.iter())
            .all(|(a, b)| a.nodes == b.as_slice())
    {
        return;
    }
    cover.prepare();
    cover.visit(0, u128::MAX, data.nb_vehicles, 0);
    if cover.best == 0 {
        return;
    }
    let candidate: Vec<_> = cover
        .routes
        .iter()
        .enumerate()
        .filter(|(i, _)| cover.best & (1u128 << *i) != 0)
        .map(|(_, route)| route.nodes.to_vec())
        .collect();
    let (distance, warp, excess) = Individual::evaluate_routes(data, &candidate);
    if warp == 0 && excess == 0 && i64::from(distance) == cover.cost {
        *cost = cover.cost;
        *best = candidate;
    }
}
