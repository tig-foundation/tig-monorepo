use super::gain::{Block, Node, State};

const OVER: u32 = 1;
const CHAIN_MAX: usize = 64;

fn round(st: &mut State, lock: &[bool], moved: &mut [bool]) {
    let n = st.n;
    let mut target: Vec<Block> = vec![u16::MAX; n];
    let mut gain0: Vec<i32> = vec![0; n];
    let mut cands: Vec<Node> = Vec::new();
    for v in 0..n as Node {
        let vi = v as usize;
        if unsafe { *lock.get_unchecked(vi) } {
            continue;
        }
        let (from, w) = unsafe {
            (
                *st.part.get_unchecked(vi) as usize,
                *st.weight.get_unchecked(vi),
            )
        };
        if unsafe { *st.block_size.get_unchecked(from) } <= w {
            continue;
        }
        let mut m = st.adj_mask(v) & !(1u64 << from);
        if m == 0 {
            continue;
        }
        let mut best = 0u64;
        while m != 0 {
            let b = m.trailing_zeros() as usize;
            m &= m - 1;
            let g = st.gain_off(v, b);
            best = best.max(((((g as u32) ^ 0x8000_0000) as u64) << 6) | (63 - b as u64));
        }
        let bg = (((best >> 6) as u32) ^ 0x8000_0000) as i32;
        if bg >= 0 {
            target[vi] = (63 - (best & 63)) as Block;
            gain0[vi] = bg;
            cands.push(v);
        }
    }
    if cands.is_empty() {
        return;
    }

    let mut prio: Vec<u32> = vec![u32::MAX; n];
    {
        let mut by_source: Vec<Vec<Node>> = vec![Vec::new(); st.k];
        for &v in cands.iter() {
            by_source[st.part[v as usize] as usize].push(v);
        }
        for l in by_source.iter_mut() {
            l.sort_unstable_by(|&a, &b| gain0[b as usize].cmp(&gain0[a as usize]).then(a.cmp(&b)));
        }
        let mut head: Vec<usize> = vec![0; st.k];
        let mut taken = vec![false; n];
        macro_rules! next_available {
            ($b:expr) => {{
                let bb = $b;
                while head[bb] < by_source[bb].len() && taken[by_source[bb][head[bb]] as usize] {
                    head[bb] += 1;
                }
                if head[bb] < by_source[bb].len() {
                    Some(by_source[bb][head[bb]])
                } else {
                    None
                }
            }};
        }
        let mut start_nodes: Vec<Node> = cands.clone();
        start_nodes
            .sort_unstable_by(|&a, &b| gain0[b as usize].cmp(&gain0[a as usize]).then(a.cmp(&b)));
        let mut chains: Vec<(i64, Vec<Node>)> = Vec::new();
        for &d in start_nodes.iter() {
            if taken[d as usize] {
                continue;
            }
            let mut c: Vec<Node> = Vec::new();
            let mut g = 0i64;
            let mut x = d;
            loop {
                taken[x as usize] = true;
                g += gain0[x as usize] as i64;
                c.push(x);
                let t = target[x as usize] as usize;
                match next_available!(t) {
                    Some(m) if !taken[m as usize] => x = m,
                    _ => break,
                }
                if c.len() >= CHAIN_MAX {
                    break;
                }
            }
            chains.push((g, c));
        }
        chains.sort_unstable_by(|a, b| b.0.cmp(&a.0).then(a.1[0].cmp(&b.1[0])));
        let mut rank = 0u32;
        for (_, c) in chains.iter() {
            for &v in c.iter() {
                prio[v as usize] = rank;
                rank += 1;
            }
        }
    }

    {
        let mut pre_order: Vec<Node> = cands.clone();
        pre_order.sort_unstable_by_key(|&v| prio[v as usize]);
        let mut sizes: Vec<i64> = st.block_size.iter().map(|&x| x as i64).collect();
        let cap = (st.max_block_size + OVER) as i64;
        let mut kept: Vec<Node> = Vec::with_capacity(pre_order.len());
        for &v in pre_order.iter() {
            let from = st.part[v as usize] as usize;
            let to = target[v as usize] as usize;
            let w = st.weight[v as usize] as i64;
            if sizes[to] + w > cap || sizes[from] <= w {
                target[v as usize] = u16::MAX;
                continue;
            }
            sizes[to] += w;
            sizes[from] -= w;
            kept.push(v);
        }
        cands = kept;
        if cands.is_empty() {
            return;
        }
    }

    let mut rg: Vec<i32> = vec![0; n];
    let mut moving: Vec<Node> = Vec::with_capacity(64);
    let mut phi: Vec<i32> = vec![0; st.k];
    for e in 0..st.m {
        let lo = st.he_off[e] as usize;
        let hi = st.he_off[e + 1] as usize;
        moving.clear();
        for i in lo..hi {
            let v = st.he_nodes[i];
            if target[v as usize] != u16::MAX {
                moving.push(v);
            }
        }
        if moving.is_empty() {
            continue;
        }
        if let &[node] = moving.as_slice() {
            let v = node as usize;
            rg[v] += i32::from(st.pins_in(e, st.part[v]) == 1)
                - i32::from(st.pins_in(e, target[v]) == 0);
            continue;
        }
        phi.fill(0);
        for i in lo..hi {
            phi[st.part[st.he_nodes[i] as usize] as usize] += 1;
        }
        moving.sort_unstable_by_key(|&v| prio[v as usize]);
        for &v in moving.iter() {
            let from = st.part[v as usize] as usize;
            let to = target[v as usize] as usize;
            phi[from] -= 1;
            if phi[from] == 0 {
                rg[v as usize] += 1;
            }
            phi[to] += 1;
            if phi[to] == 1 {
                rg[v as usize] -= 1;
            }
        }
    }

    let mut order: Vec<Node> = cands
        .iter()
        .copied()
        .filter(|&v| rg[v as usize] >= 0)
        .collect();
    order.sort_unstable_by_key(|&v| prio[v as usize]);

    for &v in order.iter() {
        let to = target[v as usize];
        if st.part[v as usize] == to {
            continue;
        }
        if st.block_size[to as usize] + st.weight[v as usize] > st.max_block_size + OVER {
            continue;
        }
        if st.block_size[st.part[v as usize] as usize] <= st.weight[v as usize] {
            continue;
        }
        st.apply(v, to);
        moved[v as usize] = true;
    }
}

pub fn refine(st: &mut State, rounds: usize, keep: bool) {
    let mut best_km1 = u64::MAX;
    let mut best_part = Vec::new();
    let mut final_km1 = u64::MAX;
    let mut lock = vec![false; st.n];
    for _ in 0..rounds {
        let mut moved = vec![false; st.n];
        let before = st.km1();
        round(st, &lock, &mut moved);
        lock.copy_from_slice(&moved);
        rebalance(st);
        final_km1 = st.km1();
        if keep
            && final_km1 < best_km1
            && st.block_size.iter().all(|&s| s >= 1 && s <= st.max_block_size)
        {
            best_km1 = final_km1;
            if keep {
                best_part.clone_from(&st.part);
            }
        }
        if final_km1 == before {
            break;
        }
    }
    if keep && best_km1 < final_km1 {
        *st = st.with_partition(best_part);
        debug_assert_eq!(st.km1(), best_km1, "29");
        debug_assert!(st.block_size.iter().all(|&s| s >= 1 && s <= st.max_block_size), "30");
    }
}

fn rebalance(st: &mut State) {
    let k = st.k;
    let l_max = st.max_block_size as i64;
    let dead_zone: i64 = 1;
    let z = l_max - dead_zone;
    debug_assert!(
        k as i64 * z >= st.n as i64,
        "23"
    );

    let mut adj: Vec<Block> = Vec::with_capacity(64);
    for _round in 0..(k + 1) {
        let surplus: Vec<i64> = (0..k)
            .map(|p| (st.block_size[p] as i64 - l_max).max(0))
            .collect();
        if surplus.iter().all(|&s| s == 0) {
            break;
        }

        let underfull: Vec<Block> = (0..k)
            .filter(|&p| (st.block_size[p] as i64) < z)
            .map(|p| p as Block)
            .collect();
        if underfull.is_empty() {
            break;
        }

        let mut cand: Vec<(i32, Node, Block)> = Vec::new();
        for v in 0..st.n as Node {
            let p = st.part[v as usize] as usize;
            if surplus[p] == 0 {
                continue;
            }
            st.adjacent_blocks(v, &mut adj);
            let mut best: Option<(i32, Block)> = None;
            for &b in adj.iter() {
                if b as usize == p {
                    continue;
                }
                if (st.block_size[b as usize] as i64) >= z {
                    continue;
                }
                let g = st.gain_cached(v, b);
                if best.map_or(true, |(bg, bb)| g > bg || (g == bg && b < bb)) {
                    best = Some((g, b));
                }
            }
            let (g, to) = match best {
                Some(x) => x,
                None => {
                    let to = underfull[(v as usize) % underfull.len()];
                    if to as usize == p {
                        continue;
                    }
                    (st.gain_cached(v, to), to)
                }
            };
            cand.push((g, v, to));
        }
        if cand.is_empty() {
            break;
        }

        cand.sort_unstable_by(|a, b| b.0.cmp(&a.0).then(b.1.cmp(&a.1)));

        let mut remaining = surplus.clone();
        for &(_, v, to0) in cand.iter() {
            let p = st.part[v as usize] as usize;
            if remaining[p] == 0 {
                continue;
            }
            let mut to = to0;
            if (st.block_size[to as usize] as i64) >= z {
                let mut best: Option<(i32, Block)> = None;
                st.adjacent_blocks(v, &mut adj);
                for &b in adj.iter() {
                    if b as usize == p {
                        continue;
                    }
                    if (st.block_size[b as usize] as i64) >= z {
                        continue;
                    }
                    let g = st.gain_cached(v, b);
                    if best.map_or(true, |(bg, bb)| g > bg || (g == bg && b < bb)) {
                        best = Some((g, b));
                    }
                }
                match best {
                    Some((_, b)) => to = b,
                    None => match underfull
                        .iter()
                        .find(|&&b| (st.block_size[b as usize] as i64) < z && b as usize != p)
                    {
                        Some(&b) => to = b,
                        None => continue,
                    },
                }
            }
            if st.block_size[p] <= st.weight[v as usize] {
                continue;
            }
            st.apply(v, to);
            remaining[p] -= 1;
        }
    }
}

fn positive_cycles(gains: &[i32], k: usize) -> Vec<(i32, usize, usize, usize)> {
    let mut cycles = Vec::new();
    for (index, &xy) in gains.iter().enumerate() {
        if xy <= 0 {
            continue;
        }
        let (x, y) = (index / k, index % k);
        for z in 0..k {
            let yz = gains[y * k + z];
            let zx = gains[z * k + x];
            if yz == i32::MIN || zx == i32::MIN || (yz > 0 && y < x) || (zx > 0 && z < x) {
                continue;
            }
            let total = xy + yz + zx;
            if total > 0 {
                cycles.push((total, x, y, z));
                cycles.push((total, y, z, x));
                cycles.push((total, z, x, y));
            }
        }
    }
    cycles
}

pub fn cycles(st: &mut State, rounds: usize) {
    let k = st.k;

    for _ in 0..rounds {
        let mut best_v: Vec<u32> = vec![u32::MAX; k * k];
        let mut best_g: Vec<i32> = vec![i32::MIN; k * k];
        for v in 0..st.n as Node {
            let vi = v as usize;
            let (x, w) = unsafe {
                (
                    *st.part.get_unchecked(vi) as usize,
                    *st.weight.get_unchecked(vi),
                )
            };
            if unsafe { *st.block_size.get_unchecked(x) } <= w {
                continue;
            }
            let mut m = st.adj_mask(v) & !(1u64 << x);
            while m != 0 {
                let y = m.trailing_zeros() as usize;
                m &= m - 1;
                let g = st.gain_off(v, y);
                let i = x * k + y;
                let (bv, bg) = unsafe { (*best_v.get_unchecked(i), *best_g.get_unchecked(i)) };
                let t = (((bv == u32::MAX) | (g > bg)) as u32).wrapping_neg();
                unsafe {
                    *best_v.get_unchecked_mut(i) = (v & t) | (bv & !t);
                    *best_g.get_unchecked_mut(i) = (g & t as i32) | (bg & !(t as i32));
                }
            }
        }

        let mut found = 0usize;
        let mut used = vec![false; st.n];
        let mut cands = positive_cycles(&best_g, k);
        cands.sort_unstable_by(|a, b| {
            b.0.cmp(&a.0)
                .then(a.1.cmp(&b.1))
                .then(a.2.cmp(&b.2))
                .then(a.3.cmp(&b.3))
        });

        for &(_, x, y, z) in cands.iter() {
            let (v1, v2, v3) = (best_v[x * k + y], best_v[y * k + z], best_v[z * k + x]);
            if used[v1 as usize] || used[v2 as usize] || used[v3 as usize] {
                continue;
            }
            if v1 == v2 || v2 == v3 || v1 == v3 {
                continue;
            }
            let mut total = 0i64;
            total += st.apply(v1, y as Block) as i64;
            total += st.apply(v2, z as Block) as i64;
            total += st.apply(v3, x as Block) as i64;
            if total <= 0 {
                st.apply(v1, x as Block);
                st.apply(v2, y as Block);
                st.apply(v3, z as Block);
            } else {
                used[v1 as usize] = true;
                used[v2 as usize] = true;
                used[v3 as usize] = true;
                found += 1;
            }
        }
        if found == 0 {
            break;
        }
    }
}
