use super::checked_value;
use std::cmp::Reverse;
use tig_challenges::knapsack::{Challenge, Solution};

pub(super) struct Packing<'a> {
    pub c: &'a Challenge,
    pub inside: Vec<bool>,
    pub gain: Vec<i64>,
    pub slack: u32,
}
impl<'a> Packing<'a> {
    pub fn new(c: &'a Challenge, s: &Solution) -> Self {
        let mut inside = vec![false; c.num_items];
        let mut gain: Vec<_> = c.values.iter().map(|&v| v as i64).collect();
        let mut slack = c.max_weight;
        for &i in &s.items {
            inside[i] = true;
            slack -= c.weights[i];
            for (v, &q) in gain.iter_mut().zip(&c.interaction_values[i]) {
                *v += q as i64
            }
        }
        Self {
            c,
            inside,
            gain,
            slack,
        }
    }

    pub fn exchange(&mut self, removed: &[usize], added: &[usize]) {
        for &i in removed {
            self.inside[i] = false;
            self.slack += self.c.weights[i];
            for (gain, &edge) in self.gain.iter_mut().zip(&self.c.interaction_values[i]) {
                *gain -= i64::from(edge);
            }
        }
        for &i in added {
            self.inside[i] = true;
            self.slack -= self.c.weights[i];
            for (gain, &edge) in self.gain.iter_mut().zip(&self.c.interaction_values[i]) {
                *gain += i64::from(edge);
            }
        }
    }

    fn shortlist(&self, remove: bool, totals: &[i64], width: usize) -> Vec<usize> {
        let sign = if remove { -1 } else { 1 };
        let density = |i: usize, value: i64| value * 2520 / i64::from(self.c.weights[i]);
        let members = (0..self.c.num_items).filter(|&i| self.inside[i] == remove);
        let mut single = Vec::new();
        let mut pool = Vec::new();
        for i in members {
            let value = sign * self.gain[i];
            single.push((Reverse(density(i, value)), i));
            let support = if remove {
                self.gain[i]
            } else {
                totals[i] - self.gain[i]
            };
            pool.push((Reverse(density(i, 2 * value + support)), i));
        }
        let mut ids = Vec::new();
        let mut seen = vec![false; self.c.num_items];
        let mut counts = [0; 11];
        single.sort_unstable();
        for &(_, i) in &single {
            let bucket = &mut counts[self.c.weights[i] as usize];
            if *bucket == 2 || ids.len() == width / 2 {
                continue;
            }
            *bucket += 1;
            seen[i] = true;
            ids.push(i);
        }
        let limit = width * 3;
        if pool.len() > limit {
            pool.select_nth_unstable(limit);
            pool.truncate(limit);
        }
        for &(_, i) in single.iter().take(width) {
            pool.push((Reverse(0), i));
        }
        pool.sort_unstable_by_key(|x| x.1);
        pool.dedup_by_key(|x| x.1);
        while pool.len() > width {
            let mut ranked: Vec<_> = pool
                .iter()
                .map(|&(_, i)| {
                    let row = &self.c.interaction_values[i];
                    let bonus: i64 = pool.iter().map(|&(_, j)| i64::from(row[j])).sum();
                    (Reverse(density(i, 2 * sign * self.gain[i] + bonus)), i)
                })
                .collect();
            ranked.sort_unstable();
            ranked.truncate(width.max(ranked.len() / 2));
            pool = ranked;
        }
        for (_, i) in pool.into_iter().chain(single) {
            if ids.len() == width {
                break;
            }
            if !seen[i] {
                ids.push(i);
                seen[i] = true;
            }
        }
        ids
    }
}

#[derive(Clone, Copy)]
struct Plan {
    gain: i64,
    mask: u64,
}

const EMPTY: Plan = Plan {
    gain: i64::MIN,
    mask: 0,
};

fn offer(slot: &mut [Plan; 2], plan: Plan) {
    if plan.gain <= slot[1].gain || plan.mask == slot[0].mask {
        return;
    }
    if plan.gain > slot[0].gain {
        slot[1] = slot[0];
        slot[0] = plan;
    } else {
        slot[1] = plan;
    }
}

fn bits(mut mask: u64) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        if mask == 0 {
            return None;
        }
        let i = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        Some(i)
    })
}

struct Side {
    ids: Vec<usize>,
    weights: Vec<usize>,
    gains: Vec<i64>,
    edges: Vec<[i32; 64]>,
    plans: Vec<[Plan; 2]>,
}

impl Side {
    fn new(p: &Packing, ids: Vec<usize>, remove: bool, limit: usize) -> Self {
        assert!(ids.len() <= 64);
        let weights = ids.iter().map(|&i| p.c.weights[i] as usize).collect();
        let gains = ids
            .iter()
            .map(|&i| if remove { -p.gain[i] } else { p.gain[i] })
            .collect();
        let mut edges = vec![[0; 64]; ids.len()];
        for (k, &i) in ids.iter().enumerate() {
            for (j, &item) in ids.iter().enumerate() {
                edges[k][j] = p.c.interaction_values[i][item];
            }
        }
        let mut plans = vec![[EMPTY; 2]; limit + 1];
        plans[0][0] = Plan { gain: 0, mask: 0 };
        Self {
            ids,
            weights,
            gains,
            edges,
            plans,
        }
    }

    fn chain(&mut self, start: usize, depth: usize) {
        let mut gain = 0;
        let mut mask = 0;
        let mut weight = 0;
        let mut item = start;
        let mut marginal = [0i64; 64];
        marginal[..self.ids.len()].copy_from_slice(&self.gains);
        let mut remaining = u64::MAX >> (64 - self.ids.len());
        for _ in 0..depth {
            weight += self.weights[item];
            if weight >= self.plans.len() {
                break;
            }
            gain += marginal[item];
            mask |= 1u64 << item;
            remaining &= !(1u64 << item);
            offer(&mut self.plans[weight], Plan { gain, mask });
            if remaining == 0 {
                break;
            }
            let row = &self.edges[item];
            let mut high = i64::MIN;
            for j in bits(remaining) {
                marginal[j] += i64::from(row[j]);
                let density = marginal[j] * 2520 / self.weights[j] as i64;
                if density > high {
                    item = j;
                    high = density;
                }
            }
        }
    }

    fn extend(&mut self, i: usize) {
        let bit = 1u64 << i;
        let weight = self.weights[i];
        let row = &self.edges[i];
        for w in (weight..self.plans.len()).rev() {
            for prior in self.plans[w - weight] {
                if prior.gain == i64::MIN || prior.mask & bit != 0 {
                    continue;
                }
                let bonus: i64 = bits(prior.mask).map(|j| i64::from(row[j])).sum();
                let gain = prior.gain + self.gains[i] + bonus;
                offer(
                    &mut self.plans[w],
                    Plan {
                        gain,
                        mask: prior.mask | bit,
                    },
                );
            }
        }
    }

    fn build(&mut self, depth: usize) {
        for start in 0..self.ids.len() {
            self.chain(start, depth);
        }
        for i in (0..self.ids.len()).rev() {
            self.extend(i);
        }
    }

    fn items(&self, plan: Plan) -> Vec<usize> {
        bits(plan.mask).map(|k| self.ids[k]).collect()
    }
}

fn joint_gain(c: &Challenge, take: &Side, add: &Side, r: Plan, a: Plan) -> i64 {
    let penalty: i64 = bits(r.mask)
        .map(|i| {
            let row = &c.interaction_values[take.ids[i]];
            bits(a.mask)
                .map(|j| i64::from(row[add.ids[j]]))
                .sum::<i64>()
        })
        .sum();
    r.gain + a.gain - penalty
}

fn join(p: &Packing, take: &Side, add: &Side) -> Option<(Vec<usize>, Vec<usize>, i64)> {
    let mut best = 0;
    let mut choice = None;
    let removals = take.plans.iter().enumerate().flat_map(|(w, plans)| {
        plans
            .iter()
            .filter(|r| r.gain != i64::MIN)
            .map(move |&r| (w, r))
    });
    for (weight, r) in removals {
        let end = (weight + p.slack as usize + 1).min(add.plans.len());
        for &a in add.plans[..end].iter().rev().flatten() {
            if a.gain == i64::MIN || r.gain + a.gain <= best {
                continue;
            }
            let delta = joint_gain(p.c, take, add, r, a);
            if delta > best {
                best = delta;
                choice = Some((r, a));
            }
        }
    }
    choice.map(|(r, a)| (take.items(r), add.items(a), best))
}

fn step(
    p: &mut Packing,
    sol: &mut Solution,
    score: &mut i64,
    totals: &[i64],
    width: usize,
    limit: usize,
) -> bool {
    let mut take = Side::new(p, p.shortlist(true, totals, width), true, limit);
    let mut add = Side::new(
        p,
        p.shortlist(false, totals, width),
        false,
        limit + p.slack.min(10) as usize,
    );
    take.build(limit / 3);
    add.build(limit / 3);
    let Some((r, a, delta)) = join(p, &take, &add) else {
        return false;
    };
    let mut items = sol.items.clone();
    items.retain(|i| !r.contains(i));
    items.extend_from_slice(&a);
    let next = Solution { items };
    if checked_value(p.c, &next) != Some(*score + delta) {
        return false;
    }
    p.exchange(&r, &a);
    *sol = next;
    *score += delta;
    true
}

pub(super) fn improve<'a>(
    c: &'a Challenge,
    mut sol: Solution,
    mut score: i64,
    base: i64,
    track: u8,
    totals: &[i64],
    cached: Option<Packing<'a>>,
    enabled: bool,
) -> Solution {
    if !enabled || base <= 0 {
        return sol;
    }
    let (line, reach, margin) = match track {
        1 => (468160, 24000, 4200),
        2 => (236078, 15500, 2900),
        3 => (53469, 5200, 1400),
        4 => (166171, 14000, 2900),
        _ => (51205, 6200, 1500),
    };
    let gap = line - (score - base) * 1_000_000 / base;
    let near = (-margin..=reach).contains(&gap);
    let (width, limit, passes) = match (c.num_items, near) {
        (5000, true) => (64, 88, 4),
        (_, true) => (48, 64, 3),
        _ => (28, 32, 1),
    };
    let mut state = cached.unwrap_or_else(|| Packing::new(c, &sol));
    for _ in 0..passes {
        if !step(&mut state, &mut sol, &mut score, totals, width, limit) {
            break;
        }
    }
    sol
}

pub(super) fn needs_restart(value: i64, base: i64) -> bool {
    base > 0 && (165950..166771).contains(&((value - base) * 1_000_000 / base))
}
