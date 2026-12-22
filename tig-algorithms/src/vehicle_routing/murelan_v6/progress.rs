const G600: [i64; 32] = [1000000, 1000000, 1000000, 1000000, 1000000, 1000000, 10725, 1000000, 9932, 8354, 1000000, 7741, 6989, 5729, 1000000, 5266, 4350, 1000000, 3974, 3637, 2989, 1000000, 2453, 1670, 1000000, 1059, 812, 610, 1000000, 408, 199, 1000000];
const G700: [i64; 32] = [1000000, 1000000, 1000000, 1000000, 1000000, 1000000, 1000000, 9837, 1000000, 10025, 8826, 1000000, 7124, 6193, 1000000, 4629, 3477, 1000000, 3199, 2657, 1000000, 2284, 1870, 1000000, 1270, 932, 1000000, 661, 485, 1000000, 248, 1000000];

pub struct Progress {
    costs: [i64; 3],
    baseline: f64,
    gain: Option<&'static [i64; 32]>,
}

impl Progress {
    pub fn new(nodes: usize, baseline: f64, enabled: bool) -> Self {
        let gain = if enabled {
            match nodes {
                600 => Some(&G600),
                700 => Some(&G700),
                _ => None,
            }
        } else {
            None
        };
        Self { costs: [0; 3], baseline, gain }
    }

    pub fn bound(&mut self, cost: i64, done: usize, total: usize) -> Option<i64> {
        let gain = self.gain?;
        let old = self.costs[(done + 1) % 3];
        self.costs[done % 3] = cost;
        if done < 2 || total == 0 || old < cost || self.baseline <= 0.0
            || (old - cost) as f64 * 1000.0 > self.baseline {
            return None;
        }
        Some(gain[(done * gain.len() / total).min(gain.len() - 1)])
    }
}

pub(super) fn phases(level: usize, count: usize, deep: bool) -> usize {
    if !deep {
        return count;
    }
    match level {
        2 | 3 => count.saturating_mul(7).div_ceil(2).min(14),
        4 => count.saturating_mul(11).div_ceil(2).min(11),
        _ => count,
    }
}

pub(super) fn unlikely(nodes: usize, done: usize, gap: i64, gain: i64) -> bool {
    if !matches!(nodes, 2000 | 3000) || done == 0 {
        return false;
    }
    let mut potential = 46_000;
    for _ in 1..done.min(12) {
        potential = potential * 3 / 4;
    }
    if nodes == 3000 {
        let remaining = 40 - done.min(40) as i64;
        potential = potential.max(remaining * remaining * 9);
    }
    let momentum = (gain.max(0).saturating_mul(2) - potential).clamp(0, potential / 2);
    gap > 2_000 + potential + momentum
}

pub(super) fn extend(nodes: usize, gap: i64, extra: usize, stalls: usize) -> bool {
    let (reach, limit, patience) = match nodes {
        600 => (3_000, 3, 2),
        800 => (4_000, 4, 2),
        1000 => (2_000, 7, 3),
        2000 => (4_000, 7, 3),
        3000 => (1_500, 4, 2),
        _ => return false,
    };
    gap <= reach && extra < limit && stalls < patience
}

pub(super) fn budget(nodes: usize, spent: u64) -> u64 {
    match nodes {
        600 => (spent / 4).min(45_000_000_000),
        800 | 1000 => spent / 2,
        2000 => spent.min(330_000_000_000),
        3000 => (spent / 6).min(180_000_000_000),
        _ => 0,
    }
}

pub(super) fn refinement_rounds(nodes: usize, gap: i64) -> usize {
    let margin = match nodes {
        600 => 1_400,
        800 | 3000 => 900,
        1000 => 700,
        2000 => 2_200,
        _ => return 0,
    };
    if gap <= -margin || gap > 15_000 {
        0
    } else if gap > 5_000 {
        1
    } else {
        5
    }
}

pub(super) fn refinement_budget(rounds: usize, spent: u64) -> u64 {
    match rounds {
        0 => (spent / 16).clamp(80_000_000, 2_000_000_000),
        1 => (spent / 6).clamp(800_000_000, 28_000_000_000),
        _ => (spent / 3).clamp(6_000_000_000, 120_000_000_000),
    }
}
