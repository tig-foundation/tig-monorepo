use std::cmp::Reverse;
use tig_challenges::knapsack::{Challenge, Solution};

const GROUP_LIMIT: usize = 24;
const EXACT_LIMIT: usize = 12;
type Link = (Reverse<i32>, usize, usize);

struct Links {
    primary: Vec<Link>,
    additional: Vec<Link>,
}

#[derive(Clone, Copy, Default)]
struct Choice {
    mask: u32,
    weight: usize,
    value: i64,
}

struct Group {
    items: Vec<usize>,
    current: Choice,
    options: Vec<Choice>,
}

fn strongest(row: &[i32], item: usize, incoming: &mut [(i32, usize)]) -> [(i32, usize); 2] {
    let mut best = [(0, 0); 2];
    for (chunk, block) in row.chunks(16).enumerate() {
        if block.iter().copied().max().unwrap_or(0) < 48 {
            continue;
        }
        for (lane, &strength) in block.iter().enumerate().filter(|(_, &value)| value >= 48) {
            let other = item + 1 + chunk * 16 + lane;
            incoming[other] = incoming[other].max((strength, item));
            best[1] = best[1].max((strength, other));
            if best[1] > best[0] {
                best.swap(0, 1);
            }
        }
    }
    best
}

fn links(challenge: &Challenge) -> Links {
    let n = challenge.num_items;
    let mut primary = Vec::with_capacity(n);
    let mut additional = Vec::with_capacity(n * 2);
    let mut incoming = vec![(0, 0); n];
    for (i, row) in challenge.interaction_values.iter().enumerate() {
        let [first, second] = strongest(&row[i + 1..], i, &mut incoming);
        if first.0 > 0 {
            primary.push((Reverse(first.0), i, first.1));
        }
        if second.0 > 0 {
            additional.push((Reverse(second.0), i, second.1));
        }
    }
    for (j, (strength, i)) in incoming.into_iter().enumerate() {
        if strength > 0 {
            additional.push((Reverse(strength), i, j));
        }
    }
    primary.sort_unstable();
    Links {
        primary,
        additional,
    }
}

fn components(n: usize, links: &[Link], limit: usize) -> Vec<Vec<usize>> {
    let mut labels: Vec<_> = (0..n).collect();
    let mut members: Vec<_> = (0..n).map(|i| vec![i]).collect();
    for &(_, i, j) in links {
        let (left, right) = (labels[i], labels[j]);
        if left == right || members[left].len() + members[right].len() > limit {
            continue;
        }
        for id in core::mem::take(&mut members[right]) {
            labels[id] = left;
            members[left].push(id);
        }
    }
    members.retain(|group| !group.is_empty());
    members
}

fn contributions(challenge: &Challenge, items: &[usize]) -> Vec<i32> {
    let mut values: Vec<_> = challenge.values.iter().map(|&v| v as i32).collect();
    for &item in items {
        for (value, &edge) in values.iter_mut().zip(&challenge.interaction_values[item]) {
            *value += edge;
        }
    }
    values
}

fn extend(
    mut choice: Choice,
    members: &[usize],
    position: usize,
    external: i64,
    weight: usize,
    row: &[i32],
) -> Choice {
    let mut mask = choice.mask;
    choice.value += external;
    while mask != 0 {
        choice.value += i64::from(row[members[mask.trailing_zeros() as usize]]);
        mask &= mask - 1;
    }
    choice.mask |= 1 << position;
    choice.weight += weight;
    choice
}

fn build_group(
    challenge: &Challenge,
    items: Vec<usize>,
    selected: &[bool],
    values: &[i32],
) -> Group {
    let mut table = vec![Some(Choice::default())];
    let mut current = Choice::default();
    for (position, &item) in items.iter().enumerate() {
        let row = &challenge.interaction_values[item];
        let internal: i32 = items
            .iter()
            .filter(|&&id| selected[id])
            .map(|&id| row[id])
            .sum();
        let weight = challenge.weights[item] as usize;
        let add = |choice| {
            extend(
                choice,
                &items,
                position,
                i64::from(values[item] - internal),
                weight,
                row,
            )
        };
        if selected[item] {
            current = add(current);
        }
        let width = table.len();
        table.resize(width + weight, None);
        for index in (0..width).rev() {
            let Some(prior) = table[index] else {
                continue;
            };
            keep_best(&mut table[index + weight], add(prior));
        }
    }
    keep_best(&mut table[current.weight], current);
    frontier(items, current, table)
}

fn exact_group(
    challenge: &Challenge,
    items: Vec<usize>,
    selected: &[bool],
    values: &[i32],
) -> Group {
    let mut table = vec![
        None;
        1 + items
            .iter()
            .map(|&i| challenge.weights[i] as usize)
            .sum::<usize>()
    ];
    let mut subsets = Vec::with_capacity(1 << items.len());
    subsets.push(Choice::default());
    table[0] = Some(Choice::default());
    let mut mask = 0;
    for (position, &item) in items.iter().enumerate() {
        let row = &challenge.interaction_values[item];
        let internal: i32 = items
            .iter()
            .filter(|&&id| selected[id])
            .map(|&id| row[id])
            .sum();
        let external = i64::from(values[item] - internal);
        let weight = challenge.weights[item] as usize;
        if selected[item] {
            mask |= 1 << position;
        }
        for index in 0..subsets.len() {
            let choice = extend(subsets[index], &items, position, external, weight, row);
            keep_best(&mut table[choice.weight], choice);
            subsets.push(choice);
        }
    }
    frontier(items, subsets[mask], table)
}

fn frontier(items: Vec<usize>, current: Choice, table: Vec<Option<Choice>>) -> Group {
    let mut best = -1;
    let options = table
        .into_iter()
        .flatten()
        .filter(|choice| {
            let better = choice.value > best;
            best = best.max(choice.value);
            better
        })
        .collect();
    Group {
        items,
        current,
        options,
    }
}

fn keep_best(slot: &mut Option<Choice>, choice: Choice) {
    if slot
        .as_ref()
        .map_or(true, |other| choice.value > other.value)
    {
        *slot = Some(choice);
    }
}

fn candidates(groups: &[Group], limit: usize) -> Vec<usize> {
    let mut increase = Vec::new();
    let mut decrease = Vec::new();
    for (index, group) in groups.iter().enumerate() {
        let mut gain = i64::MIN;
        let mut saving = i64::MIN;
        for option in &group.options {
            let change = option.weight as i64 - group.current.weight as i64;
            let delta = (option.value - group.current.value) * 1024;
            match change {
                0 if delta > 0 => gain = i64::MAX,
                0 => (),
                1.. => gain = gain.max(delta / change),
                _ => saving = saving.max(delta / -change),
            }
        }
        if gain > i64::MIN {
            increase.push((Reverse(gain), index));
        }
        if saving > i64::MIN {
            decrease.push((Reverse(saving), index));
        }
    }
    increase.sort_unstable();
    decrease.sort_unstable();
    let mut ids: Vec<_> = increase
        .iter()
        .take(limit)
        .chain(decrease.iter().take(limit))
        .map(|pair| pair.1)
        .collect();
    ids.sort_unstable();
    ids.dedup();
    ids
}

fn transition(current: &[i64], group: &Group, choices: &mut [u16]) -> Vec<i64> {
    let mut next = current.to_vec();
    for (index, option) in group.options.iter().enumerate() {
        let gain = option.value - group.current.value;
        let extra = option.weight.saturating_sub(group.current.weight);
        let freed = group.current.weight.saturating_sub(option.weight);
        let width = current.len().saturating_sub(extra + freed);
        if width == 0 || option.mask == group.current.mask {
            continue;
        }
        let source = &current[freed..freed + width];
        let destination = &mut next[extra..extra + width];
        let path = &mut choices[extra..extra + width];
        for ((out, step), &value) in destination.iter_mut().zip(path).zip(source) {
            let improved = value + gain > *out;
            *step = if improved { index as u16 + 1 } else { *step };
            *out = (*out).max(value + gain);
        }
    }
    next
}

fn propose(
    groups: &[Group],
    ids: &[usize],
    selected: &mut [bool],
    slack: usize,
    radius: usize,
) -> bool {
    let mut scores = vec![i64::MIN / 2; 2 * radius + 1];
    scores[radius] = 0;
    let mut path = Vec::with_capacity(ids.len());
    for &id in ids {
        let mut step = vec![0; scores.len()];
        scores = transition(&scores, &groups[id], &mut step);
        path.push(step);
    }
    let mut end = (0..=radius + slack.min(radius))
        .max_by_key(|&i| scores[i])
        .unwrap();
    if scores[end] <= 0 {
        return false;
    }
    for (&id, step) in ids.iter().zip(path).rev() {
        let group = &groups[id];
        let code = step[end];
        if code == 0 {
            continue;
        }
        let option = group.options[usize::from(code - 1)];
        end = end + group.current.weight - option.weight;
        group.items.iter().enumerate().for_each(|(bit, &item)| {
            selected[item] = option.mask & (1 << bit) != 0;
        });
    }
    true
}

struct Incumbent {
    selected: Vec<bool>,
    values: Vec<i32>,
    slack: usize,
}

impl Incumbent {
    fn new(challenge: &Challenge, solution: &Solution) -> Self {
        let mut selected = vec![false; challenge.num_items];
        let mut slack = challenge.max_weight;
        for &item in &solution.items {
            selected[item] = true;
            slack -= challenge.weights[item];
        }
        let values = contributions(challenge, &solution.items);
        Self {
            selected,
            values,
            slack: slack as usize,
        }
    }
}

fn checked_move(
    challenge: &Challenge,
    incumbent: &Solution,
    selected: &[bool],
) -> Option<Solution> {
    let items = selected
        .iter()
        .enumerate()
        .filter_map(|(i, &chosen)| chosen.then_some(i))
        .collect();
    let candidate = Solution { items };
    let value = challenge.evaluate_total_value(&candidate).ok()?;
    (value > challenge.evaluate_total_value(incumbent).ok()?).then_some(candidate)
}

fn first_pass(
    challenge: &Challenge,
    incumbent: &Solution,
    state: &Incumbent,
    links: &[Link],
) -> Option<Solution> {
    let groups: Vec<_> = components(challenge.num_items, links, GROUP_LIMIT)
        .into_iter()
        .map(|items| build_group(challenge, items, &state.selected, &state.values))
        .collect();
    let (limit, radius) = if challenge.num_items > 1000 {
        (48, 192)
    } else {
        (24, 96)
    };
    let ids = candidates(&groups, limit);
    let mut selected = state.selected.clone();
    if !propose(&groups, &ids, &mut selected, state.slack, radius) {
        return None;
    }
    checked_move(challenge, incumbent, &selected)
}

fn conflicting_groups(
    challenge: &Challenge,
    groups: &[Group],
    ids: &[usize],
    state: &Incumbent,
    selected: &[bool],
) -> Option<(usize, usize)> {
    let mut added = Vec::new();
    let mut removed = Vec::new();
    for &id in ids {
        for &item in groups[id]
            .items
            .iter()
            .filter(|&&i| selected[i] != state.selected[i])
        {
            let changes = if selected[item] {
                &mut added
            } else {
                &mut removed
            };
            changes.push((id, item));
        }
    }
    let mut worst = 0;
    let mut pair = None;
    for &(left, i) in &added {
        for &(right, j) in &removed {
            let penalty = challenge.interaction_values[i][j];
            if left != right && penalty > worst {
                worst = penalty;
                pair = Some((left, right));
            }
        }
    }
    pair
}

fn search_partition(
    challenge: &Challenge,
    incumbent: &Solution,
    state: &Incumbent,
    links: &[Link],
    size: usize,
) -> Option<Solution> {
    let groups: Vec<_> = components(challenge.num_items, links, size)
        .into_iter()
        .map(|items| {
            if items.len() <= EXACT_LIMIT {
                exact_group(challenge, items, &state.selected, &state.values)
            } else {
                build_group(challenge, items, &state.selected, &state.values)
            }
        })
        .collect();
    let (limit, radius) = if challenge.num_items > 1000 {
        (72, 256)
    } else {
        (36, 128)
    };
    let ids = candidates(&groups, limit);
    let mut selected = state.selected.clone();
    if !propose(&groups, &ids, &mut selected, state.slack, radius) {
        return None;
    }
    let mut best = checked_move(challenge, incumbent, &selected);
    let Some((left, right)) = conflicting_groups(challenge, &groups, &ids, state, &selected) else {
        return best;
    };
    for blocked in [left, right] {
        let remaining: Vec<_> = ids.iter().copied().filter(|&id| id != blocked).collect();
        selected.copy_from_slice(&state.selected);
        if !propose(&groups, &remaining, &mut selected, state.slack, radius) {
            continue;
        }
        if let Some(better) = checked_move(challenge, best.as_ref().unwrap_or(incumbent), &selected)
        {
            best = Some(better);
        }
    }
    best
}

pub(super) fn improve(challenge: &Challenge, incumbent: &Solution) -> Option<Solution> {
    let mut state = Incumbent::new(challenge, incumbent);
    let Links {
        mut primary,
        additional,
    } = links(challenge);
    let mut best = first_pass(challenge, incumbent, &state, &primary);
    primary.extend(additional);
    primary.sort_unstable();
    primary.dedup();
    let mut changed = best.is_some();
    for size in [EXACT_LIMIT, GROUP_LIMIT] {
        let current = best.as_ref().unwrap_or(incumbent);
        if changed {
            state = Incumbent::new(challenge, current);
        }
        let result = search_partition(challenge, current, &state, &primary, size);
        changed = result.is_some();
        if changed {
            best = result;
        } else if challenge.num_items <= 1000 {
            break;
        }
    }
    best
}
