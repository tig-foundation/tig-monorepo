use super::{screen::Sp, walk_5000::Walk, Challenge, Inst, Stats, P};

pub(super) struct Predictor {
    intercept: f64,
    floor: f64,
    retry: f64,
    probe: u64,
    early: u64,
    residual: usize,
}

fn opposed(literal: u32, bias: &[f64]) -> bool {
    let Some(&value) = bias.get((literal >> 1) as usize) else {
        return true;
    };
    if literal & 1 == 1 {
        value < 0.0
    } else {
        value > 0.0
    }
}

fn conflict_density(inst: &Inst, survey: &Sp) -> f64 {
    let bias: Vec<_> = (0..inst.nv).map(|v| survey.preference(v)).collect();
    let conflicts = inst
        .lits
        .chunks_exact(3)
        .filter(|clause| clause.iter().all(|&literal| opposed(literal, &bias)))
        .count();
    conflicts as f64 / inst.nv as f64
}

impl Predictor {
    pub(super) fn for_track(ch: &Challenge) -> Option<Self> {
        let (intercept, floor, retry, probe, early, residual) =
            match (ch.num_variables, ch.clauses.len()) {
                (5000, 21335) => (-1.14472044, -4.0, -1.5, 1 << 29, 1 << 25, 4),
                (7500, 32002) => (-2.83713002, -5.0, -2.1, 1 << 28, 1 << 23, 14),
                (10000, 42670) => (-2.97094269, -3.0, -1.0, 1 << 30, 1 << 23, 26),
                _ => return None,
            };
        Some(Self {
            intercept,
            floor,
            retry,
            probe,
            early,
            residual,
        })
    }

    fn logit(&self, complexity: f64, conflicts: f64) -> f64 {
        self.intercept + 2919.63965299 * complexity - 62.09252955 * conflicts
    }

    pub(super) fn predict(&self, inst: &Inst, survey: &Sp) -> Option<f64> {
        let complexity = survey.initial_score(inst.nv)?;
        if self.logit(complexity, 0.0) < self.floor {
            return None;
        }
        let score = self.logit(complexity, conflict_density(inst, survey));
        (score >= self.floor).then_some(score)
    }

    pub(super) fn early_repair(&self, nv: usize, score: Option<f64>) -> bool {
        nv == 10_000 && score.is_some_and(|s| (self.retry..0.0).contains(&s))
    }

    pub(super) fn budget(&self, nv: usize, score: Option<f64>, params: &mut P) {
        let Some(score) = score.filter(|x| x.is_finite() && *x >= self.floor) else {
            params.max_flips = 0;
            return;
        };
        if score < -0.5 {
            let limit = if nv == 7500 && score >= -1.5 {
                1 << 30
            } else {
                self.probe
            };
            params.max_flips = params.max_flips.min(limit);
        }
        if score >= self.floor + 0.75 {
            return;
        }
        if let Some(checkpoint) = params.giveup.iter_mut().find(|entry| entry.0 == self.early) {
            *checkpoint = (self.early, self.residual, 0, 0);
        }
    }

    pub(super) fn retry(&self, nv: usize, score: f64, stats: &Stats) -> bool {
        let supported = score >= self.retry;
        let probed = stats.flips >= self.probe;
        match nv {
            7500 => supported || (probed && stats.best <= 2),
            10000 => stats.flips >= 1 << 29 && (supported || (probed && stats.best <= 1)),
            _ => false,
        }
    }

    pub(super) fn walk(&self, score: f64, stats: &Stats) -> Option<Walk> {
        if stats.flips < self.probe {
            (score >= self.retry).then_some(Walk::Opening)
        } else if stats.best <= 1 && score >= self.retry {
            Some(Walk::Repair)
        } else {
            Some(Walk::Classic)
        }
    }
}
