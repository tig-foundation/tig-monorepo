use std::cell::RefCell;
use tig_challenges::knapsack::Challenge;

#[inline]
pub(super) fn dp_update<T: Copy + Ord + std::ops::Add<Output = T>>(
    row: &mut [T],
    weight: usize,
    value: T,
    mut mark: impl FnMut(usize),
) {
    let data = row.as_mut_ptr();
    for w in (weight..row.len()).rev() {
        unsafe {
            let candidate = *data.add(w - weight) + value;
            let current = data.add(w);
            if candidate > *current {
                *current = candidate;
                mark(w);
            }
        }
    }
}

enum Row {
    Sparse(Vec<(u16, i32)>),
    Dense,
}

struct Rows {
    challenge: *const Challenge,
    entries: Vec<Option<Row>>,
}

thread_local! {
    static ROWS: RefCell<Option<Rows>> = const { RefCell::new(None) };
}

struct RestoreRows(Option<Rows>);

impl Drop for RestoreRows {
    fn drop(&mut self) {
        ROWS.with(|slot| *slot.borrow_mut() = self.0.take());
    }
}

pub(super) fn with_rows<T>(challenge: &Challenge, solve: impl FnOnce() -> T) -> T {
    let rows = Rows {
        challenge,
        entries: (0..challenge.num_items).map(|_| None).collect(),
    };
    let _restore = RestoreRows(ROWS.with(|slot| slot.replace(Some(rows))));
    solve()
}

fn classify(row: &[i32]) -> Row {
    let limit = row.len() / 12;
    let mut entries = Vec::new();
    for (index, &value) in row.iter().enumerate() {
        if value != 0 {
            if entries.len() == limit || index > usize::from(u16::MAX) {
                return Row::Dense;
            }
            entries.push((index as u16, value));
        }
    }
    Row::Sparse(entries)
}

#[inline]
pub(super) fn update_row(challenge: &Challenge, contributions: &mut [i32], item: usize, add: bool) {
    let row = &challenge.interaction_values[item][..contributions.len()];
    let used_sparse = ROWS.with(|slot| {
        let mut slot = slot.borrow_mut();
        let Some(rows) = slot
            .as_mut()
            .filter(|rows| std::ptr::eq(rows.challenge, challenge))
        else {
            return false;
        };
        let Row::Sparse(entries) = rows.entries[item].get_or_insert_with(|| classify(row)) else {
            return false;
        };
        for &(index, value) in entries.iter() {
            let contribution = &mut contributions[usize::from(index)];
            *contribution = if add {
                contribution.wrapping_add(value)
            } else {
                contribution.wrapping_sub(value)
            };
        }
        true
    });
    if used_sparse {
        return;
    }
    if add {
        for (contribution, &value) in contributions.iter_mut().zip(row) {
            *contribution = contribution.wrapping_add(value);
        }
    } else {
        for (contribution, &value) in contributions.iter_mut().zip(row) {
            *contribution = contribution.wrapping_sub(value);
        }
    }
}

#[derive(Debug)]
pub(super) struct EdgeRow {
    start: usize,
    end: usize,
    pub(super) total: f32,
}

pub(super) fn nonzero_edges(
    challenge: &Challenge,
    mut emit: impl FnMut(usize, usize, i32),
) -> Vec<EdgeRow> {
    let mut rows = Vec::with_capacity(challenge.num_items);
    let mut end = 0;
    let n = challenge.num_items;
    for (i, row) in challenge.interaction_values[..n].iter().enumerate() {
        let start = end;
        let mut total = challenge.values[i] as f32;
        let mut j = i + 1;
        let mut blocks = row[j..n].chunks_exact(16);
        for block in &mut blocks {
            let mut mask = 0u32;
            for (lane, &value) in block.iter().enumerate() {
                mask |= ((value != 0) as u32) << lane;
            }
            end += mask.count_ones() as usize;
            while mask != 0 {
                let lane = mask.trailing_zeros() as usize;
                total += block[lane] as f32;
                emit(i, j + lane, block[lane]);
                mask &= mask - 1;
            }
            j += 16;
        }
        for (offset, &value) in blocks.remainder().iter().enumerate() {
            if value != 0 {
                end += 1;
                total += value as f32;
                emit(i, j + offset, value);
            }
        }
        rows.push(EdgeRow { start, end, total });
    }
    rows
}

pub(super) fn matrix(challenge: &Challenge) -> Vec<i32> {
    let n = challenge.num_items;
    let mut matrix = Vec::with_capacity(n * n);
    for (i, row) in challenge.interaction_values[..n].iter().enumerate() {
        matrix.extend_from_slice(&row[..n]);
        matrix[i * n + i] = challenge.values[i] as i32;
    }
    matrix
}

pub(super) fn best_swap(
    challenge: &Challenge,
    values: &[i32],
    selected: &[usize],
    unused: &[usize],
    slack: u32,
) -> Option<(usize, usize)> {
    let weights = &challenge.weights;
    let mut maximum = [0; 11];
    for &add in unused {
        let slot = &mut maximum[weights[add] as usize];
        *slot = (*slot).max(values[add]);
    }
    for w in 2..=10 {
        maximum[w] = maximum[w].max(maximum[w - 1]);
    }
    let mut gain = 0;
    let mut choice = None;
    for &remove in selected {
        let limit = weights[remove] + slack;
        let cost = values[remove];
        if maximum[limit.min(10) as usize] <= cost + gain {
            continue;
        }
        let row = &challenge.interaction_values[remove];
        for &add in unused {
            if weights[add] <= limit && values[add] > cost + gain {
                let delta = values[add] - cost - row[add];
                if delta > gain {
                    gain = delta;
                    choice = Some((add, remove));
                }
            }
        }
    }
    choice
}

#[derive(Clone, Copy)]
struct TopTwo {
    best: i32,
    second: i32,
    id: Option<usize>,
}

impl TopTwo {
    fn bound(value: i32) -> Self {
        Self {
            best: value,
            second: value,
            id: None,
        }
    }

    #[inline]
    fn offer(&mut self, value: i32, id: usize) {
        if value > self.best {
            self.second = self.best;
            self.best = value;
            self.id = Some(id);
        } else {
            self.second = self.second.max(value);
        }
    }
}

#[derive(Default)]
pub(super) struct WindowProof {
    limits: Option<(i32, i32)>,
}

impl WindowProof {
    pub(super) fn observe(
        &mut self,
        challenge: &Challenge,
        values: &[i32],
        unused: &[usize],
        used: &[usize],
    ) {
        let density = |i: usize| values[i] / challenge.weights[i] as i32;
        self.limits = unused.last().zip(used.last()).map(|(&a, &r)| {
            let low = density(a);
            let high = density(r);
            let margin = (high - low).max(0) / 4;
            (low + margin, high - margin)
        });
    }

    pub(super) fn unique_swap(
        &self,
        challenge: &Challenge,
        values: &[i32],
        selected: &[bool],
        size: usize,
    ) -> Option<(usize, usize)> {
        let (low, high) = self.limits?;
        let mut adds = [TopTwo::bound(0); 11];
        let mut removes = adds;
        for weight in 1..=10 {
            adds[weight] = TopTwo::bound(low * weight as i32);
            removes[weight] = TopTwo::bound(-high * weight as i32 - 1);
        }
        let mut counts = [0usize; 2];
        let weights = &challenge.weights;
        let n = values.len();
        if n % 8 != 0 || weights.len() != n || selected.len() != n {
            return None;
        }
        let blocks = values
            .chunks_exact(8)
            .zip(weights.chunks_exact(8))
            .zip(selected.chunks_exact(8));
        for (block, ((scores, mass), flags)) in blocks.enumerate() {
            let mut mask = 0u32;
            let start = block * 8;
            for lane in 0..8 {
                let used = flags[lane];
                let cutoff = if used { high } else { low };
                let above = scores[lane] > cutoff * mass[lane] as i32;
                mask |= ((above ^ used) as u32) << lane;
            }
            while mask != 0 {
                let id = start + mask.trailing_zeros() as usize;
                let weight = weights[id] as usize;
                let used = selected[id];
                counts[used as usize] += 1;
                if used {
                    removes[weight].offer(-values[id], id);
                } else {
                    adds[weight].offer(values[id], id);
                }
                mask &= mask - 1;
            }
        }
        if counts.iter().any(|&count| count == 0 || count > size) {
            return None;
        }
        Self::certify(&challenge.interaction_values, adds, removes)
    }

    fn certify(
        matrix: &[Vec<i32>],
        mut adds: [TopTwo; 11],
        removes: [TopTwo; 11],
    ) -> Option<(usize, usize)> {
        let mut best = 0;
        let mut other = 0;
        let mut choice = None;
        for w in 1..=10 {
            if w > 1 {
                let prev = adds[w - 1];
                let next = &mut adds[w];
                if prev.best > next.best {
                    next.second = next.best.max(prev.second);
                    next.best = prev.best;
                    next.id = prev.id;
                } else {
                    next.second = next.second.max(prev.best);
                }
            }
            let a = adds[w];
            let r = removes[w];
            let ceiling = a.best + r.best;
            if ceiling < best {
                continue;
            }
            let (Some(add), Some(remove)) = (a.id, r.id) else {
                other = other.max(ceiling);
                continue;
            };
            other = other.max(a.second + r.best).max(a.best + r.second);
            let gain = ceiling - matrix[remove][add];
            if gain > best {
                other = other.max(best);
                best = gain;
                choice = Some((add, remove));
            } else {
                other = other.max(gain);
            }
        }
        choice.filter(|_| best > other)
    }
}

pub(super) struct DeferredArcs<'a, Edge, Arc> {
    pending: Vec<&'a [Edge]>,
    storage: Vec<Vec<Arc>>,
}

impl<'a, Edge, Arc> DeferredArcs<'a, Edge, Arc> {
    pub(super) fn new(edges: &'a [Edge], rows: &[EdgeRow]) -> Self {
        let mut pending = vec![&edges[..0]; 2];
        pending.extend(rows.iter().map(|row| &edges[row.start..row.end]));
        Self {
            pending,
            storage: (0..rows.len() + 2).map(|_| Vec::new()).collect(),
        }
    }

    #[inline]
    pub(super) fn expand(
        &mut self,
        node: usize,
        outgoing: &mut Vec<*mut Arc>,
        create: impl FnMut(&Edge) -> Arc,
    ) {
        let edges = self.pending[node];
        if edges.is_empty() {
            return;
        }
        self.pending[node] = &[];
        let arcs = &mut self.storage[node];
        arcs.extend(edges.iter().map(create));
        let attached = outgoing.len();
        outgoing.extend(arcs.iter_mut().map(|arc| arc as *mut Arc));
        if attached != 0 {
            outgoing.rotate_left(attached);
        }
    }
}

fn prefix_bound(
    core: &[usize],
    weights: &[u32],
    values: &[i32],
    capacity: usize,
) -> Option<(usize, i64)> {
    let mut remaining = capacity;
    let mut minimum = [i32::MAX; 11];
    minimum[0] = 0;
    for (position, &item) in core.iter().enumerate() {
        let weight = weights[item] as usize;
        if weight > remaining {
            let gain = core[position..]
                .iter()
                .map(|&add| {
                    let required = (weights[add] as usize).saturating_sub(remaining);
                    i64::from(values[add]) - i64::from(minimum[required])
                })
                .max()
                .unwrap_or(0)
                .max(0);
            let gap = remaining as i64 * i64::from(values[item]) - weight as i64 * gain;
            return Some((position, gap));
        }
        minimum[weight] = minimum[weight].min(values[item]);
        remaining -= weight;
    }
    None
}

struct ReducedCore {
    capacity: usize,
    positions: Vec<usize>,
    selected: Vec<bool>,
}

fn reduce_core(
    core: &[usize],
    weights: &[u32],
    values: &[i32],
    capacity: usize,
) -> Option<ReducedCore> {
    if core.len() < 24
        || core
            .iter()
            .any(|&id| !(1..=10).contains(&weights[id]) || values[id] < 0)
    {
        return None;
    }
    let (split, gap) = prefix_bound(core, weights, values, capacity)?;
    let pivot = core[split];
    let mut result = ReducedCore {
        capacity,
        positions: Vec::with_capacity(64),
        selected: vec![false; core.len()],
    };
    for (index, &item) in core.iter().enumerate() {
        let reduced = i64::from(values[item]) * i64::from(weights[pivot])
            - i64::from(weights[item]) * i64::from(values[pivot]);
        if (index < split && reduced < 0) || (index >= split && reduced > 0) {
            return None;
        }
        if reduced.abs() <= gap {
            result.positions.push(index);
        } else if index < split {
            result.selected[index] = true;
            result.capacity -= weights[item] as usize;
        }
    }
    (result.positions.len() <= 64 && result.positions.len() * 2 <= core.len()).then_some(result)
}

fn optimal_mask(core: &[usize], reduced: &ReducedCore, weights: &[u32], values: &[i32]) -> u64 {
    let mut scores = vec![i64::MIN; reduced.capacity + 1];
    let mut masks = vec![0u64; scores.len()];
    scores[0] = 0;
    let mut high = 0;
    for (bit, &position) in reduced.positions.iter().enumerate() {
        let item = core[position];
        let weight = weights[item] as usize;
        high = (high + weight).min(reduced.capacity);
        dp_update(
            &mut scores[..=high],
            weight,
            i64::from(values[item]),
            |total| {
                masks[total] = masks[total - weight] | (1 << bit);
            },
        );
    }
    let best = (0..scores.len()).max_by_key(|&w| scores[w]).unwrap();
    masks[best]
}

pub(super) fn bounded_picks(
    core: &[usize],
    weights: &[u32],
    values: &[i32],
    capacity: usize,
    mut take: impl FnMut(usize),
) -> bool {
    let Some(mut reduced) = reduce_core(core, weights, values, capacity) else {
        return false;
    };
    let mask = optimal_mask(core, &reduced, weights, values);
    for (bit, &position) in reduced.positions.iter().enumerate() {
        reduced.selected[position] = mask & (1 << bit) != 0;
    }
    for (&item, selected) in core.iter().zip(reduced.selected).rev() {
        if selected {
            take(item);
        }
    }
    true
}

#[inline]
pub(super) fn partition_prefix(
    items: &mut [usize],
    pivot: usize,
    index: usize,
    scratch: &mut [usize],
    before: impl Fn(usize, usize) -> bool,
) -> Option<usize> {
    if items.len() < 768 || index > items.len() / 5 {
        return None;
    }
    items.swap(0, pivot);
    let key = items[0];
    let mut count = 0;
    let mut blocks = items[2..].chunks_exact(8);
    for block in &mut blocks {
        let output = &mut scratch[count..count + 8];
        let mut filled = 0;
        for &item in block {
            output[filled] = item;
            filled += before(item, key) as usize;
        }
        count += filled;
    }
    for &item in blocks.remainder().iter().chain(&items[1..2]) {
        scratch[count] = item;
        count += before(item, key) as usize;
    }
    if count < index {
        items.swap(0, pivot);
        return None;
    }
    items[1..=count].copy_from_slice(&scratch[..count]);
    items.swap(0, count);
    Some(count)
}
