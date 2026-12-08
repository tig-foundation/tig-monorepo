pub(super) fn assign(
    preferred: &[i32],
    priority: &[i32],
    max_size: i32,
    partition: &mut [i32],
    counts: &mut [i32],
) {
    let mut order: Vec<usize> = (0..preferred.len()).collect();
    order.sort_unstable_by(|&a, &b| priority[b].cmp(&priority[a]).then_with(|| a.cmp(&b)));
    partition.fill(0);
    counts.fill(0);
    let parts = counts.len();
    let mut open = u64::MAX >> (64 - parts);
    if max_size <= 0 {
        open = 0;
    }
    for (rank, node) in order.into_iter().enumerate() {
        let preference = preferred[node] as usize;
        if preference >= parts {
            continue;
        }
        let start = if rank < parts { rank } else { preference };
        let after = open & (u64::MAX << start);
        let part = if after != 0 {
            after.trailing_zeros() as usize
        } else if open != 0 {
            open.trailing_zeros() as usize
        } else {
            node % parts
        };
        partition[node] = part as i32;
        counts[part] += 1;
        if counts[part] >= max_size {
            open &= !(1u64 << part);
        }
    }
}
