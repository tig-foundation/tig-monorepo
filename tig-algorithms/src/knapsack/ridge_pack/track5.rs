use anyhow::Result;
use serde_json::{Map, Value};
use tig_challenges::knapsack::{Challenge, Solution};

pub fn solve(
    challenge: &Challenge,
    save: &dyn Fn(&Solution) -> Result<()>,
    _hp: &Option<Map<String, Value>>,
) -> Result<()> {
    save(&super::track4::communities::solve(challenge, true))
}

// Residual variables are *changes* to the incumbent, not membership in
// another proposed team. Two insertions, or two removals, recover +q.
// For an insertion and removal the exact correction is -q.
const UNIT: i32 = 16;
const UNREACHABLE: i64 = i64::MIN / 4;

#[derive(Clone, Copy)]
struct Flip {
    id: usize,
    weight: i32,
    gain: i32,
    credit: i32,
}

#[derive(Clone, Copy)]
struct Pair {
    earlier: usize,
    later: usize,
    value: i32,
    left: i32,
}

// Allocation of a positive edge between its two endpoints gives a
// linear upper bound. Negative edges need no credit. Price is charged
// on signed weight so every feasible exchange pays at most price*slack.
fn price_edges(
    ch: &Challenge,
    flips: &mut [Flip],
    price: i32,
    edges: &mut Vec<Pair>,
    include_penalties: bool,
) {
    edges.clear();
    for f in flips.iter_mut() {
        f.credit = f.gain - f.weight * price;
    }
    for i in 0..flips.len() {
        let row = &ch.interaction_values[flips[i].id];
        for j in 0..i {
            let q = row[flips[j].id] * UNIT;
            if q == 0 {
                continue;
            }
            let positive = (flips[j].weight < 0) == (flips[i].weight < 0);
            if positive {
                flips[i].credit += q / 2;
                flips[j].credit += q / 2;
            }
            if positive || include_penalties {
                edges.push(Pair {
                    earlier: j,
                    later: i,
                    value: if positive { q } else { -q },
                    left: if positive { q / 2 } else { 0 },
                });
            }
        }
    }
}

// Equalize reduced credits, preserving the total on each edge. A
// truncated sweep still bounds every subset within the current domain.
fn balance(flips: &mut [Flip], edges: &mut [Pair], passes: usize) {
    for _ in 0..passes {
        let mut changed = false;
        for e in edges.iter_mut() {
            if e.value < 0 {
                continue;
            }
            let a = e.earlier;
            let b = e.later;
            let spread = flips[a].credit - flips[b].credit;
            let delta = (spread / 2).clamp(e.left - e.value, e.left);
            if delta != 0 {
                flips[a].credit -= delta;
                flips[b].credit += delta;
                e.left -= delta;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
}

// For fixed edge shares, each positive-weight move leaves the relaxed
// solution once as the price rises. Each negative-weight move enters
// once. The weighted breakpoint is a minimizer up to integer rounding.
fn adjust_price(flips: &mut [Flip], slack: i32, price: i32) -> i32 {
    let mut breaks = Vec::with_capacity(flips.len());
    let mut excess = -slack;
    for f in flips.iter() {
        excess += f.weight.max(0);
        breaks.push((price + f.credit / f.weight, f.weight.abs()));
    }
    breaks.sort_unstable();
    let mut next = 0;
    for (p, amount) in breaks {
        if excess <= 0 {
            break;
        }
        next = p.max(0);
        excess -= amount;
    }
    for f in flips {
        f.credit += (price - next) * f.weight;
    }
    next
}

// The preliminary ranking is local. Once the domain is chosen, all
// interactions inside it are used independently of the original groups.
// Both domains start from the very same per-community allocation.
// The caller discards the pool as soon as an accepted exchange can
// change membership, prices or marginal profits.
#[derive(Default)]
pub(super) struct Pool(Option<Vec<Flip>>);

fn shortlist<'a>(
    pool: &mut Pool,
    ch: &Challenge,
    taken: &[bool],
    marginal: &[i32],
    groups: impl Iterator<Item = &'a [usize]>,
    price: i32,
    limit: usize,
) -> Vec<Flip> {
    let mut result = pool
        .0
        .get_or_insert_with(|| {
            let mut result = Vec::with_capacity(ch.num_items);
            let mut edges = Vec::with_capacity(256);
            for group in groups {
                let offset = result.len();
                for &id in group {
                    let sign = if taken[id] { -1 } else { 1 };
                    result.push(Flip {
                        id,
                        weight: sign * ch.weights[id] as i32,
                        gain: sign * marginal[id] * UNIT,
                        credit: 0,
                    });
                }
                let vars = &mut result[offset..];
                price_edges(ch, vars, price, &mut edges, false);
                balance(vars, &mut edges, 5);
            }
            result
        })
        .clone();
    if result.len() > limit {
        result.select_nth_unstable_by_key(limit, |f| (std::cmp::Reverse(f.credit), f.id));
        result.truncate(limit);
    }
    result
}

struct Link {
    bit: u128,
    signed: i32,
    skip: i32,
    enter: i32,
}

struct Branch {
    flips: Vec<Flip>,
    earlier: Vec<Vec<Link>>,
    // Row i bounds all choices of i..n at every remaining capacity.
    // Capacity can be negative between an insertion and a later removal.
    suffix: Vec<Vec<i64>>,
    offset: Vec<i32>,
    nodes: usize,
    best: i64,
    mask: u128,
}

impl Branch {
    fn new(flips: Vec<Flip>, edges: &[Pair], nodes: usize) -> Self {
        let n = flips.len();
        let mut earlier: Vec<Vec<Link>> = (0..n).map(|_| Vec::new()).collect();
        for e in edges {
            earlier[e.later].push(Link {
                bit: 1u128 << e.earlier,
                signed: e.value,
                skip: e.left,
                enter: e.value.max(0) - e.left,
            });
        }
        // A suffix needs only its own capacity interval. Below the
        // total of all removals it is infeasible. Beyond the total of
        // all additions it is constant. Align consecutive rows by the
        // change in their lower endpoint, preserving signed weights.
        let mut offset = vec![0; n + 1];
        let mut suffix = vec![Vec::new(); n + 1];
        suffix[n].push(0);
        for i in (0..n).rev() {
            let f = flips[i];
            let down = (-f.weight).max(0) as usize;
            let up = f.weight.max(0) as usize;
            offset[i] = offset[i + 1] + down as i32;
            let next = &suffix[i + 1];
            let last = next.len() - 1;
            let mut row = Vec::with_capacity(next.len() + down + up);
            for k in 0..next.len() + down + up {
                let keep = if k >= down {
                    next[(k - down).min(last)]
                } else {
                    UNREACHABLE
                };
                let take = if k >= up {
                    next[(k - up).min(last)] + i64::from(f.credit)
                } else {
                    UNREACHABLE
                };
                row.push(keep.max(take));
            }
            suffix[i] = row;
        }
        Self {
            flips,
            earlier,
            suffix,
            offset,
            nodes,
            best: 0,
            mask: 0,
        }
    }

    #[inline]
    fn upper(&self, i: usize, capacity: i32, paid: i64) -> i64 {
        let slot = self.offset[i] + capacity;
        if slot < 0 {
            return UNREACHABLE;
        }
        let row = &self.suffix[i];
        paid + row[(slot as usize).min(row.len() - 1)]
    }

    fn visit(&mut self, i: usize, capacity: i32, mask: u128, paid: i64, gain: i64) {
        if capacity >= 0 && gain > self.best {
            self.best = gain;
            self.mask = mask;
        }
        if self.nodes == 0 || i == self.flips.len() {
            return;
        }
        self.nodes -= 1;
        let f = self.flips[i];
        let mut leave = paid;
        let mut enter = paid + i64::from(f.credit);
        let mut actual = gain + i64::from(f.gain);
        for link in &self.earlier[i] {
            if mask & link.bit != 0 {
                // Leaving an endpoint out cancels the earlier share.
                // Taking both endpoints realizes the full signed edge.
                leave -= i64::from(link.skip);
                enter += i64::from(link.signed.min(0));
                actual += i64::from(link.signed);
            } else {
                enter -= i64::from(link.enter);
            }
        }
        let c = capacity - f.weight;
        let keep_bound = self.upper(i + 1, capacity, leave);
        let flip_bound = self.upper(i + 1, c, enter);
        if flip_bound > keep_bound && flip_bound >= self.best + i64::from(UNIT) {
            self.visit(i + 1, c, mask | (1u128 << i), enter, actual);
        }
        if keep_bound >= self.best + i64::from(UNIT) {
            self.visit(i + 1, capacity, mask, leave, gain);
        }
        if flip_bound <= keep_bound && flip_bound >= self.best + i64::from(UNIT) {
            self.visit(i + 1, c, mask | (1u128 << i), enter, actual);
        }
    }
}

// A flip loses its own negative credit, and must either give up
// each positive share on an incident edge or pay for flipping its
// neighbor. These charges are disjoint for a single forced decision.
// They cannot be summed across decisions. This estimates the cost of
// changing a whole correlated set better than a vertex score alone.
fn penalties(flips: &[Flip], edges: &[Pair]) -> Vec<i32> {
    let mut loss: Vec<_> = flips.iter().map(|f| (-f.credit).max(0)).collect();
    for e in edges {
        let (a, b) = (e.earlier, e.later);
        loss[a] += (-flips[b].credit).clamp(0, e.left);
        loss[b] += (-flips[a].credit).clamp(0, e.value - e.left);
    }
    loss
}

// Rebuild the candidate set with a wider initial domain. Propagate
// forced decisions before imposing the 128-bit branch width. Omitted
// candidates remain fixed at their original membership.
pub(super) fn coupled<'a>(
    pool: &mut Pool,
    ch: &Challenge,
    taken: &[bool],
    marginal: &[i32],
    groups: impl Iterator<Item = &'a [usize]>,
    slack: i32,
    price_hint: i32,
    distance: i64,
) -> Vec<usize> {
    let near = distance <= 1_850;
    let mut price = price_hint * UNIT;
    let limit = if near { 736 } else { 256 };
    let mut flips = shortlist(pool, ch, taken, marginal, groups, price, limit);
    let mut edges = Vec::with_capacity(4096);
    for iter in 0..6 {
        price_edges(ch, &mut flips, price, &mut edges, false);
        balance(&mut flips, &mut edges, if near { 10 } else { 5 });
        price = adjust_price(&mut flips, slack, price);
        balance(&mut flips, &mut edges, 5);
        let gap = i64::from(price) * i64::from(slack)
            + flips
                .iter()
                .map(|f| i64::from(f.credit.max(0)))
                .sum::<i64>()
            - i64::from(UNIT);
        if gap < 0 {
            return Vec::new();
        }
        let loss = penalties(&flips, &edges);
        let before = flips.len();
        let mut indexed = Vec::with_capacity(before);
        for (f, l) in flips.into_iter().zip(loss) {
            if i64::from(l) <= gap {
                indexed.push((l, f));
            }
        }
        if indexed.is_empty() {
            return Vec::new();
        }
        let ready = before == indexed.len() || iter == 5;
        if ready {
            indexed.sort_unstable_by_key(|(l, f)| (*l, std::cmp::Reverse(f.credit), f.id));
            indexed.truncate(128);
        }
        flips = indexed.into_iter().map(|(_, f)| f).collect();
        if ready {
            break;
        }
    }
    // Start with low-cost choices. The suffix bound includes every
    // remaining feasible signed weight. The answer is evaluated with
    // all interactions, including the costs of mixed-sign changes.
    price_edges(ch, &mut flips, price, &mut edges, true);
    balance(&mut flips, &mut edges, 12);
    for f in &mut flips {
        f.credit += f.weight * price;
    }
    let mut tree = Branch::new(flips, &edges, if near { 390_000 } else { 18_000 });
    if tree.upper(0, slack, 0) >= i64::from(UNIT) {
        tree.visit(0, slack, 0, 0, 0);
    }
    tree.flips
        .iter()
        .enumerate()
        .filter_map(|(i, f)| (tree.mask & (1u128 << i) != 0).then_some(f.id))
        .collect()
}

pub(super) fn residual<'a>(
    pool: &mut Pool,
    ch: &Challenge,
    taken: &[bool],
    marginal: &[i32],
    groups: impl Iterator<Item = &'a [usize]>,
    slack: i32,
    price_hint: i32,
    distance: i64,
) -> Vec<usize> {
    let near = distance <= 1_650;
    let critical = distance <= 700;
    let mut price = price_hint * UNIT;
    let limit = if critical {
        512
    } else if near {
        288
    } else {
        104
    };
    let mut flips = shortlist(pool, ch, taken, marginal, groups, price, limit);
    let mut edges = Vec::with_capacity(2048);
    let size = if near { 128 } else { 72 };

    // A variable whose reduced loss exceeds the full remaining bound
    // cannot be part of an improving move in this domain. Deleting such
    // variables also releases the shares assigned to their neighbors.
    for pass in 0..4 {
        price_edges(ch, &mut flips, price, &mut edges, false);
        balance(&mut flips, &mut edges, if near { 8 } else { 4 });
        price = adjust_price(&mut flips, slack, price);
        balance(&mut flips, &mut edges, 3);
        let gap = i64::from(price) * i64::from(slack)
            + flips
                .iter()
                .map(|f| i64::from(f.credit.max(0)))
                .sum::<i64>();
        if gap < i64::from(UNIT) {
            return Vec::new();
        }
        let before = flips.len();
        flips.retain(|f| gap + i64::from(f.credit.min(0)) >= i64::from(UNIT));
        if flips.is_empty() {
            return Vec::new();
        }
        if before == flips.len() || pass == 3 {
            break;
        }
    }

    // The width cap and node limit are heuristic. The suffix bound is
    // valid for the actual retained variables, with all others frozen.
    flips.sort_unstable_by_key(|f| (std::cmp::Reverse(f.credit), f.id));
    flips.truncate(size);
    // Resolve the highest-impact links early to tighten both subtrees.
    let mut impact = vec![0i32; flips.len()];
    for (i, a) in flips.iter().enumerate() {
        for (j, b) in flips[..i].iter().enumerate() {
            let q = ch.interaction_values[a.id][b.id];
            impact[i] += q;
            impact[j] += q;
        }
    }
    let mut order: Vec<usize> = (0..flips.len()).collect();
    order.sort_unstable_by_key(|&i| (std::cmp::Reverse(impact[i]), i));
    flips = order.into_iter().map(|i| flips[i]).collect();
    price_edges(ch, &mut flips, price, &mut edges, true);
    balance(&mut flips, &mut edges, 10);
    for f in &mut flips {
        f.credit += f.weight * price;
    }
    let work = if critical {
        280_000
    } else if near {
        64_000
    } else {
        4_096
    };
    let mut tree = Branch::new(flips, &edges, work);
    if tree.upper(0, slack, 0) >= i64::from(UNIT) {
        tree.visit(0, slack, 0, 0, 0);
    }
    tree.flips
        .iter()
        .enumerate()
        .filter_map(|(i, f)| (tree.mask & (1u128 << i) != 0).then_some(f.id))
        .collect()
}
