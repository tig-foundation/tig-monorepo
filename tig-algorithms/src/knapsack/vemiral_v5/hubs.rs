use super::track4::exact_sort;
use tig_challenges::knapsack::Challenge;

fn records(c: &Challenge) -> Vec<usize> {
    let n = c.num_items;
    let mut pairs = Vec::with_capacity(n * (n - 1) / 2);
    for (i, row) in c.interaction_values.iter().enumerate() {
        let prefix = i << 16;
        pairs.extend(
            row[i + 1..].iter().enumerate().map(|(offset, &value)| {
                ((value as u32 as usize) << 32) | prefix | (i + 1 + offset)
            }),
        );
    }
    pairs
}

pub(super) fn leaders(c: &Challenge, count: usize) -> Option<Vec<(i32, usize, usize)>> {
    if c.num_items < 2
        || c.num_items > 5000
        || count == 0
        || count > 4
        || c.weights.iter().any(|&w| w > c.max_weight / 2)
        || !exact_sort::compatible()
    {
        return None;
    }
    let mut used = vec![false; c.num_items];
    let mut result = Vec::with_capacity(count);
    let score = |pair: usize| (pair >> 32) as i32;
    let mut pairs = records(c);
    exact_sort::visit::<true, _, _>(&mut pairs, &|x, y| score(x) > score(y), &mut |chunk, _| {
        for &pair in chunk {
            let i = (pair >> 16) & 65535;
            let j = pair & 65535;
            if used[i] || used[j] {
                continue;
            }
            result.push((score(pair), i, j));
            used[i] = true;
            used[j] = true;
            if result.len() == count {
                return false;
            }
        }
        true
    });
    Some(result)
}
