use super::gain::{Block, Node, State};

const WIDTH: usize = 8;
const MAX_SEEDS: usize = 8192;
const MASKS: usize = 1 << WIDTH;

fn seeds(state: &State) -> Vec<(i32, Node, Block)> {
    let mut starts = Vec::new();
    for node in 0..state.n as Node {
        let source = state.part[node as usize];
        let mut targets = state.adj_mask(node) & !(1u64 << source);
        while targets != 0 {
            let target = targets.trailing_zeros() as Block;
            targets &= targets - 1;
            let gain = state.gain_cached(node, target);
            if gain >= -2 && state.fits_node(node, target) {
                starts.push((-gain, node, target));
            }
        }
    }
    starts.sort_unstable();
    starts.truncate(MAX_SEEDS);
    starts
}

fn incident(state: &State, node: Node) -> &[u32] {
    let index = node as usize;
    &state.nd_edges[state.nd_off[index] as usize..state.nd_off[index + 1] as usize]
}

fn expand(state: &State, edge: usize, target: Block, region: &mut Vec<Node>) {
    let pins = &state.he_nodes[state.he_off[edge] as usize..state.he_off[edge + 1] as usize];
    if pins.len() > 24 {
        return;
    }
    let source = state.part[region[0] as usize];
    for &node in pins {
        if state.part[node as usize] != source || region.contains(&node) {
            continue;
        }
        if state.gain_cached(node, target) >= -4 {
            region.push(node);
        }
        if region.len() == WIDTH {
            break;
        }
    }
}

fn grow(state: &State, seed: Node, target: Block, region: &mut Vec<Node>) {
    region.clear();
    region.push(seed);
    let mut next = 0;
    while next < region.len() {
        for &edge in incident(state, region[next]) {
            expand(state, edge as usize, target, region);
            if region.len() == WIDTH {
                return;
            }
        }
        next += 1;
    }
}

fn subset_sums(values: &mut [i32]) {
    let mut half = 1;
    while half < values.len() {
        for chunk in values.chunks_exact_mut(2 * half) {
            let (lower, upper) = chunk.split_at_mut(half);
            for (sum, value) in upper.iter_mut().zip(lower) {
                *sum += *value;
            }
        }
        half *= 2;
    }
}

struct Scratch {
    masks: Vec<usize>,
    touched: Vec<usize>,
}

impl Scratch {
    fn collect(&mut self, state: &State, region: &[Node]) {
        for (index, &node) in region.iter().enumerate() {
            for &edge in incident(state, node) {
                let mask = &mut self.masks[edge as usize];
                if *mask == 0 {
                    self.touched.push(edge as usize);
                }
                *mask |= 1 << index;
            }
        }
    }

    fn best(&mut self, state: &State, region: &[Node], target: Block) -> usize {
        let source = state.part[region[0] as usize];
        let room = state.max_block_size - state.block_size[target as usize];
        let limit = room.min(state.block_size[source as usize] - 1);
        let mut removed = [0; MASKS];
        let mut absent = [0; MASKS];
        self.collect(state, region);
        for edge in self.touched.drain(..) {
            let mask = self.masks[edge];
            self.masks[edge] = 0;
            removed[mask] += (state.pins_in(edge, source) == mask.count_ones()) as i32;
            absent[mask] += (state.pins_in(edge, target) == 0) as i32;
        }
        let count = 1 << region.len();
        subset_sums(&mut removed[..count]);
        subset_sums(&mut absent[..count]);
        let full = count - 1;
        let mut best = 0;
        let mut best_gain = 0;
        for (mask, &saved) in removed[..count].iter().enumerate() {
            let gain = saved + absent[full ^ mask] - absent[full];
            if gain > best_gain && mask.count_ones() <= limit {
                best_gain = gain;
                best = mask;
            }
        }
        best
    }
}

pub(super) fn refine(state: &mut State) {
    let mut scratch = Scratch {
        masks: vec![0; state.m],
        touched: Vec::new(),
    };
    let mut seen = vec![0u64; state.n];
    let mut region = Vec::with_capacity(WIDTH);
    for (_, node, target) in seeds(state) {
        let index = node as usize;
        let bit = 1u64 << target;
        if seen[index] & bit != 0 || state.part[index] == target || !state.fits_node(node, target) {
            continue;
        }
        grow(state, node, target, &mut region);
        if region.len() == 1 && state.gain_cached(node, target) <= 0 {
            continue;
        }
        let selected = scratch.best(state, &region, target);
        for (offset, &member) in region.iter().enumerate() {
            seen[member as usize] |= bit;
            if selected & (1 << offset) != 0 {
                state.apply(member, target);
            }
        }
    }
}

const SPLIT_WIDTH: usize = 6;
const SPLIT_MASKS: usize = 1 << SPLIT_WIDTH;
const TRANSITION_LIMIT: usize = 8_000_000;

#[derive(Clone, Copy)]
struct Plan {
    opened: i32,
    destinations: [Block; SPLIT_WIDTH],
}

impl Plan {
    fn extend(self, target: Block, mut subset: usize, opened: i32) -> Self {
        let mut destinations = self.destinations;
        while subset != 0 {
            destinations[subset.trailing_zeros() as usize] = target;
            subset &= subset - 1;
        }
        Self {
            opened,
            destinations,
        }
    }
}

fn add_target(plans: &mut [Option<Plan>], target: Block, room: u32, absent: &[i32]) {
    let full = plans.len() - 1;
    for used in (0..full).rev() {
        let Some(prefix) = plans[used] else { continue };
        let free = full ^ used;
        let mut subset = free;
        while subset != 0 {
            let opened = prefix.opened + absent[full] - absent[full ^ subset];
            let next = &mut plans[used | subset];
            if subset.count_ones() <= room && next.is_none_or(|prior| opened < prior.opened) {
                *next = Some(prefix.extend(target, subset, opened));
            }
            subset = (subset - 1) & free;
        }
    }
}

fn select_plan(plans: &[Option<Plan>], removed: &[i32], size: u32) -> Option<Plan> {
    let mut best = None;
    let mut rank = (0, 0);
    for (mask, entry) in plans.iter().enumerate().skip(1) {
        let Some(plan) = entry else { continue };
        let gain = removed[mask] - plan.opened;
        let moved = mask.count_ones();
        if moved >= size || (gain == 0 && moved == 1) {
            continue;
        }
        if (gain, removed[mask]) > rank {
            rank = (gain, removed[mask]);
            best = Some(*plan);
        }
    }
    best
}

impl Scratch {
    fn price_target(&self, state: &State, target: Block, plans: &mut [Option<Plan>]) {
        let room = state
            .max_block_size
            .saturating_sub(state.block_size[target as usize]);
        if room == 0 {
            return;
        }
        let mut absent = [0; SPLIT_MASKS];
        for &edge in &self.touched {
            absent[self.masks[edge]] += (state.pins_in(edge, target) == 0) as i32;
        }
        subset_sums(&mut absent[..plans.len()]);
        add_target(plans, target, room, &absent);
    }

    fn split(&mut self, state: &State, region: &[Node], mut targets: u64) -> Option<Plan> {
        let source = state.part[region[0] as usize];
        let count = 1 << region.len();
        let mut plans = [None; SPLIT_MASKS];
        plans[0] = Some(Plan {
            opened: 0,
            destinations: [source; SPLIT_WIDTH],
        });
        self.collect(state, region);
        while targets != 0 {
            let target = targets.trailing_zeros() as Block;
            targets &= targets - 1;
            self.price_target(state, target, &mut plans[..count]);
        }
        let mut removed = [0; SPLIT_MASKS];
        for edge in self.touched.drain(..) {
            let mask = self.masks[edge];
            self.masks[edge] = 0;
            removed[mask] += (state.pins_in(edge, source) == mask.count_ones()) as i32;
        }
        subset_sums(&mut removed[..count]);
        select_plan(&plans[..count], &removed, state.block_size[source as usize])
    }
}

fn small_neighbors(state: &State, node: Node) -> impl Iterator<Item = Node> + '_ {
    incident(state, node).iter().flat_map(|&edge| {
        let start = state.he_off[edge as usize] as usize;
        let end = state.he_off[edge as usize + 1] as usize;
        let stop = if end - start <= 24 { end } else { start };
        state.he_nodes[start..stop].iter().copied()
    })
}

fn split_region(state: &State, seed: Node, seen: &mut [bool], region: &mut Vec<Node>) {
    let source = state.part[seed as usize];
    region.clear();
    region.push(seed);
    seen[seed as usize] = true;
    let mut next = 0;
    while next < region.len() {
        for neighbor in small_neighbors(state, region[next]) {
            let index = neighbor as usize;
            if seen[index] || state.part[index] != source {
                continue;
            }
            seen[index] = true;
            region.push(neighbor);
            if region.len() == SPLIT_WIDTH {
                return;
            }
        }
        next += 1;
    }
}

fn apply_plan(state: &mut State, region: &[Node], plan: Plan, active: &mut [bool]) {
    for (&node, target) in region.iter().zip(plan.destinations) {
        if target == state.part[node as usize] {
            continue;
        }
        state.apply(node, target);
        active[node as usize] = true;
        for neighbor in small_neighbors(state, node) {
            active[neighbor as usize] = true;
        }
    }
}

pub(super) fn redistribute(state: &mut State) -> Vec<Node> {
    let mut scratch = Scratch {
        masks: vec![0; state.m],
        touched: Vec::new(),
    };
    let mut active = vec![false; state.n];
    let mut seen = vec![false; state.n];
    let mut region = Vec::with_capacity(SPLIT_WIDTH);
    let mut remaining = TRANSITION_LIMIT;
    for seed in 0..state.n as Node {
        if seen[seed as usize] || !matches!(state.best_move_of(seed), Some((gain, _)) if gain >= -2)
        {
            continue;
        }
        split_region(state, seed, &mut seen, &mut region);
        if region.len() < 2 {
            continue;
        }
        let source = state.part[seed as usize];
        let targets = region
            .iter()
            .fold(0, |all, &node| all | state.adj_mask(node))
            & !(1u64 << source);
        let cost = 3usize.pow(region.len() as u32) * targets.count_ones() as usize;
        if cost > remaining {
            break;
        }
        remaining -= cost;
        if let Some(plan) = scratch.split(state, &region, targets) {
            apply_plan(state, &region, plan, &mut active);
        }
    }
    (0..state.n as Node)
        .filter(|&node| active[node as usize])
        .collect()
}

const SIDE_WIDTH: usize = 5;
const PAIR_MASKS: usize = 1 << (2 * SIDE_WIDTH);

#[derive(Default, Clone)]
struct Boundary {
    seeds: [Option<(i32, Node)>; 2],
}

impl Boundary {
    fn consider(&mut self, node: Node, gain: i32) {
        if gain < -2 {
            return;
        }
        let entry = Some((gain, node));
        if entry > self.seeds[0] {
            self.seeds[1] = self.seeds[0];
            self.seeds[0] = entry;
        } else if entry > self.seeds[1] {
            self.seeds[1] = entry;
        }
    }

    fn grow(&self, state: &State, source: Block, target: Block, region: &mut Vec<Node>) {
        let mut next = region.len();
        let end = next + SIDE_WIDTH;
        for &(_, node) in self.seeds.iter().flatten() {
            if state.part[node as usize] == source {
                region.push(node);
            }
        }
        while next < region.len() && region.len() < end {
            let seed = region[next];
            let linked = small_neighbors(state, seed).filter(|&node| {
                state.part[node as usize] == source && state.gain_cached(node, target) >= -4
            });
            add_neighbors(linked, region, end);
            next += 1;
        }
    }
}

fn add_neighbors(linked: impl Iterator<Item = Node>, region: &mut Vec<Node>, end: usize) {
    for node in linked {
        if !region.contains(&node) {
            region.push(node);
        }
        if region.len() == end {
            break;
        }
    }
}

fn boundaries(state: &State) -> Vec<Boundary> {
    let mut pairs = vec![Boundary::default(); state.k * state.k];
    for node in 0..state.n as Node {
        let source = state.part[node as usize] as usize;
        let mut neighbors = state.adj_mask(node) & !(1u64 << source);
        while neighbors != 0 {
            let target = neighbors.trailing_zeros() as usize;
            neighbors &= neighbors - 1;
            pairs[source * state.k + target].consider(node, state.gain_off(node, target));
        }
    }
    pairs
}

struct Assignment {
    absent_left: [i32; PAIR_MASKS],
    absent_right: [i32; PAIR_MASKS],
}

impl Assignment {
    fn best(&self, start: usize, full: usize, min_right: u32, max_right: u32) -> usize {
        let score = |mask: usize| self.absent_left[mask] + self.absent_right[full ^ mask];
        let mut best = start;
        let mut rank = (score(start), false, u32::MAX);
        for mask in 0..=full {
            if !(min_right..=max_right).contains(&mask.count_ones()) {
                continue;
            }
            let reciprocal = start & !mask != 0 && mask & !start != 0;
            let candidate = (score(mask), reciprocal, !(mask ^ start).count_ones());
            if candidate > rank {
                rank = candidate;
                best = mask;
            }
        }
        best
    }
}

impl Scratch {
    fn assignment(&mut self, state: &State, region: &[Node], left: Block, right: Block) -> usize {
        let start = region.iter().enumerate().fold(0usize, |mask, (i, &node)| {
            mask | (usize::from(state.part[node as usize] == right) << i)
        });
        let count = 1 << region.len();
        let mut scores = Assignment {
            absent_left: [0; PAIR_MASKS],
            absent_right: [0; PAIR_MASKS],
        };
        self.collect(state, region);
        for edge in self.touched.drain(..) {
            let pins = self.masks[edge];
            self.masks[edge] = 0;
            scores.absent_left[pins] +=
                i32::from(state.pins_in(edge, left) == (pins & !start).count_ones());
            scores.absent_right[pins] +=
                i32::from(state.pins_in(edge, right) == (pins & start).count_ones());
        }
        subset_sums(&mut scores.absent_left[..count]);
        subset_sums(&mut scores.absent_right[..count]);
        let fixed_right = state.block_size[right as usize] - start.count_ones();
        let all_left = state.block_size[left as usize] + start.count_ones();
        let min_right = all_left
            .saturating_sub(state.max_block_size)
            .max(u32::from(fixed_right == 0));
        let max_right = (state.max_block_size - fixed_right).min(all_left - 1);
        scores.best(start, count - 1, min_right, max_right)
    }
}

fn reassign(
    state: &mut State,
    region: &[Node],
    mask: usize,
    left: Block,
    right: Block,
    active: &mut [bool],
) {
    for (i, &node) in region.iter().enumerate() {
        let target = if mask & (1 << i) == 0 { left } else { right };
        if state.part[node as usize] == target {
            continue;
        }
        state.apply(node, target);
        active[node as usize] = true;
        for neighbor in small_neighbors(state, node) {
            active[neighbor as usize] = true;
        }
    }
}

pub(super) fn exchange(state: &mut State) -> Vec<Node> {
    if state.imbalanced() || state.weight.iter().any(|&w| w != 1) {
        return Vec::new();
    }
    let boundaries = boundaries(state);
    let mut scratch = Scratch {
        masks: vec![0; state.m],
        touched: Vec::new(),
    };
    let mut active = vec![false; state.n];
    let mut region = Vec::with_capacity(2 * SIDE_WIDTH);
    let k = state.k;
    let pairs = (0..k).flat_map(|a| (a + 1..k).map(move |b| (a, b)));
    for (a, b) in pairs {
        let (left, right) = (a as Block, b as Block);
        region.clear();
        boundaries[a * state.k + b].grow(state, left, right, &mut region);
        boundaries[b * state.k + a].grow(state, right, left, &mut region);
        if region.len() < 2 {
            continue;
        }
        let mask = scratch.assignment(state, &region, left, right);
        reassign(state, &region, mask, left, right, &mut active);
    }
    (0..state.n as Node)
        .filter(|&node| active[node as usize])
        .collect()
}
