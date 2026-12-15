use super::gain::{Block, Node, State};

const MAX_GROUP: usize = 8;
const COUNT_BITS: usize = 7;
const MAX_TOUCHES: usize = (1 << COUNT_BITS) - 1;

fn pins(state: &State, edge: usize) -> &[Node] {
    &state.he_nodes[state.he_off[edge] as usize..state.he_off[edge + 1] as usize]
}

fn incident(state: &State, node: Node) -> &[u32] {
    let v = node as usize;
    &state.nd_edges[state.nd_off[v] as usize..state.nd_off[v + 1] as usize]
}

#[derive(Default)]
struct Overlap([u64; COUNT_BITS]);

impl Overlap {
    fn add(&mut self, mut blocks: u64) {
        for digit in &mut self.0 {
            let carry = *digit & blocks;
            *digit ^= blocks;
            if carry == 0 {
                return;
            }
            blocks = carry;
        }
    }

    fn maximum(&self, mut candidates: u64) -> (usize, u64) {
        let mut count = 0;
        for &digit in self.0.iter().rev() {
            count *= 2;
            if candidates & digit != 0 {
                candidates &= digit;
                count += 1;
            }
        }
        (count, candidates)
    }
}

struct Search {
    presence: Vec<u64>,
    room: [u64; MAX_GROUP + 1],
    counts: Vec<u8>,
    touched: Vec<usize>,
}

impl Search {
    fn new(state: &State) -> Self {
        let presence = (0..state.m)
            .map(|edge| {
                pins(state, edge)
                    .iter()
                    .fold(0, |mask, &node| mask | (1u64 << state.part[node as usize]))
            })
            .collect();
        let mut search = Self {
            presence,
            room: [0; MAX_GROUP + 1],
            counts: vec![0; state.m],
            touched: Vec::with_capacity(MAX_TOUCHES),
        };
        for block in 0..state.k {
            search.update_room(state, block as Block);
        }
        search
    }

    fn update_room(&mut self, state: &State, block: Block) {
        let free = state.max_block_size - state.block_size[block as usize];
        let bit = 1u64 << block;
        for (weight, mask) in self.room.iter_mut().enumerate() {
            *mask = (*mask & !bit) | (u64::from(weight <= free as usize) << block);
        }
    }

    fn collect(&mut self, state: &State, group: &[Node]) {
        self.touched.clear();
        for &edge in group.iter().flat_map(|&node| incident(state, node)) {
            let index = edge as usize;
            if self.counts[index] == 0 {
                self.touched.push(index);
            }
            self.counts[index] += 1;
        }
    }

    fn destination(&mut self, state: &State, group: &[Node], source: Block) -> Option<Block> {
        let weight: u32 = group.iter().map(|&v| state.weight[v as usize]).sum();
        let load = state.block_size[source as usize];
        if weight >= load || weight as usize > MAX_GROUP {
            return None;
        }
        let feasible = self.room[weight as usize] & !(1u64 << source);
        if feasible == 0
            || group
                .iter()
                .map(|&v| incident(state, v).len())
                .sum::<usize>()
                > MAX_TOUCHES
        {
            return None;
        }
        self.collect(state, group);
        let mut overlap = Overlap::default();
        let mut removed = 0;
        for &edge in &self.touched {
            removed += usize::from(state.pins_in(edge, source) == u32::from(self.counts[edge]));
            self.counts[edge] = 0;
            overlap.add(self.presence[edge] & feasible);
        }
        let (shared, choices) = overlap.maximum(feasible);
        let added = self.touched.len() - shared;
        if added > removed || shared == 0 {
            return None;
        }
        let target = least_loaded(state, choices);
        (added < removed || state.block_size[target as usize] + weight < load).then_some(target)
    }

    fn try_group(&mut self, state: &mut State, edge: usize, source: Block, group: &mut Vec<Node>) {
        if state.pins_in(edge, source) as usize > MAX_GROUP {
            return;
        }
        group.clear();
        group.extend(
            pins(state, edge)
                .iter()
                .copied()
                .filter(|&v| state.part[v as usize] == source),
        );
        if let Some(target) = self.destination(state, group, source) {
            self.move_group(state, group, source, target);
        }
    }

    fn move_group(&mut self, state: &mut State, group: &[Node], source: Block, target: Block) {
        for &node in group {
            state.apply(node, target);
        }
        for &edge in &self.touched {
            if state.pins_in(edge, source) == 0 {
                self.presence[edge] &= !(1u64 << source);
            }
            self.presence[edge] |= 1u64 << target;
        }
        self.update_room(state, source);
        self.update_room(state, target);
    }
}

fn least_loaded(state: &State, mut choices: u64) -> Block {
    let mut best = choices.trailing_zeros() as usize;
    choices &= choices - 1;
    while choices != 0 {
        let block = choices.trailing_zeros() as usize;
        choices &= choices - 1;
        if state.block_size[block] < state.block_size[best] {
            best = block;
        }
    }
    best as Block
}

fn repeated_blocks(state: &State, edge: usize) -> u64 {
    let mut seen = 0;
    let mut repeated = 0;
    for &node in pins(state, edge) {
        let bit = 1u64 << state.part[node as usize];
        repeated |= seen & bit;
        seen |= bit;
    }
    repeated
}

pub(super) fn sweep(state: &mut State) {
    let mut search = Search::new(state);
    let mut group = Vec::with_capacity(MAX_GROUP);
    for edge in 0..state.m {
        if !(2..=24).contains(&pins(state, edge).len()) {
            continue;
        }
        let mut blocks = repeated_blocks(state, edge);
        while blocks != 0 {
            let source = blocks.trailing_zeros() as Block;
            blocks &= blocks - 1;
            search.try_group(state, edge, source, &mut group);
        }
    }
}
