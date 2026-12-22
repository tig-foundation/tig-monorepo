use super::{
    weight_table, Arm, Inst, Params, SmallRng, Sp, Sq, Start, WInst, Walk, A10000_0, A5000_0,
    A7500_0, SGU10, SGU5, SGU7, TH10, TH5, TH7,
};
use rand::Rng;

struct Policy {
    cut: f64,
    early_checks: &'static [(u8, u16)],
    arms: &'static [Arm],
    targets: &'static [u16; 8],
    checks: &'static [(u8, u16)],
}

fn policy(nv: usize) -> Policy {
    match nv {
        5000 => Policy {
            cut: 7.0,
            early_checks: &[(15, 6), (16, 5), (17, 4), (18, 3), (19, 2)],
            arms: &A5000_0,
            targets: &TH5,
            checks: &SGU5,
        },
        7500 => Policy {
            cut: 13.5,
            early_checks: &[(14, 8), (15, 6), (16, 4), (17, 3), (18, 2), (19, 1)],
            arms: &A7500_0,
            targets: &TH7,
            checks: &SGU7,
        },
        _ => Policy {
            cut: 16.0,
            early_checks: &[(14, 8), (15, 5), (16, 3), (17, 2), (18, 1)],
            arms: &A10000_0,
            targets: &TH10,
            checks: &SGU10,
        },
    }
}

struct Plan {
    score: f64,
    budget: Option<Budget>,
}

impl Plan {
    fn screen(screen: &mut Sq, cut: f64) -> Option<Self> {
        let converged = screen.converge(2, 0.01);
        let early = screen.estimate();
        if early < cut - 6.0 {
            return None;
        }
        let score = if converged {
            early
        } else {
            screen.converge(2, 0.01);
            screen.estimate()
        };
        if !score.is_finite() || score < cut {
            return None;
        }
        if Self::full(screen.nv, score - cut) {
            return Some(Self {
                score,
                budget: None,
            });
        }
        screen.converge(4, 0.01);
        Self::refine(screen.nv, score, cut, screen.estimate())
    }

    fn full(nv: usize, margin: f64) -> bool {
        match nv {
            5000 => margin >= 8.0,
            7500 => margin >= 10.0 || (4.5..6.0).contains(&margin),
            _ => margin >= 10.0,
        }
    }

    fn refine(nv: usize, score: f64, cut: f64, refined: f64) -> Option<Self> {
        if !refined.is_finite() {
            return Some(Self {
                score,
                budget: None,
            });
        }
        let first = score - cut;
        let margin = refined - cut;
        if (first < 1.0 && margin < 0.0) || (nv == 5000 && first + margin < 2.0) {
            return None;
        }
        let budget = if margin >= 2.0 && refined >= score {
            None
        } else {
            Budget::from_margin(margin)
        };
        Some(Self { score, budget })
    }
}

struct Budget {
    allowance: usize,
    tried: usize,
    best: usize,
}

impl Budget {
    fn from_margin(margin: f64) -> Option<Self> {
        if !margin.is_finite() || margin >= 8.0 {
            return None;
        }
        Some(Self {
            allowance: 1 + (margin.max(0.0) * 0.5) as usize,
            tried: 0,
            best: usize::MAX,
        })
    }

    fn next_arm(&self, mut arm: Arm) -> Arm {
        if self.tried > 0 && self.tried + 1 >= self.allowance && self.best > 2 {
            arm.v[4] = arm.v[4].min((arm.v[4] * 0.5).max(100.0));
        }
        arm
    }

    fn continue_after(&mut self, residual: usize) -> bool {
        self.tried += 1;
        let closer = residual < self.best;
        self.best = self.best.min(residual);
        self.tried < self.allowance || (closer && residual <= 2)
    }
}

struct Continuation {
    walk: Walk,
    exponent: f64,
}

impl Continuation {
    fn resume(mut self, formula: &WInst) -> Option<Vec<u8>> {
        let weights = weight_table(self.exponent, formula.max_break);
        self.walk.run(formula, &weights, 1 << 16);
        if self.walk.nu != 0 && self.walk.minlen == 1 {
            self.walk.run(formula, &weights, 1 << 18);
        }
        if self.walk.nu == 0 {
            return Some(self.walk.x);
        }
        self.repair(formula, &weights)
    }

    fn repair(mut self, formula: &WInst, weights: &[u32; 256]) -> Option<Vec<u8>> {
        let assignment = self.walk.near.take()?;
        let seed = self.walk.s ^ 0x9e3779b97f4a7c15;
        let mut repair = Walk::new(formula, &assignment, seed, Some(self.walk));
        let focused = weight_table(3.8, formula.max_break);
        repair.run(formula, &focused, 1 << 14);
        if repair.nu != 0 && repair.minlen == 1 && repair.nu <= 3 {
            repair.run(formula, weights, 1 << 16);
        }
        (repair.nu == 0).then_some(repair.x)
    }
}

fn advance(
    walk: &mut Walk,
    formula: &WInst,
    weights: &[u32; 256],
    limit: u64,
    checks: &[(u8, u16)],
) {
    for &(shift, residual) in checks {
        let stop = 1u64 << shift;
        if stop >= limit {
            break;
        }
        walk.run(formula, weights, stop - walk.flips);
        if walk.nu == 0 || walk.minlen > residual as usize {
            return;
        }
    }
    walk.run(formula, weights, limit - walk.flips);
}

struct Untried {
    residual: usize,
    assignment: Vec<u8>,
    exponent: f64,
}

struct Search<'a> {
    inst: &'a Inst,
    params: &'a Params,
    policy: Policy,
    formula: Option<WInst>,
    closest: Option<Continuation>,
    spare: Option<Walk>,
    untried: Option<Untried>,
    rng: &'a mut SmallRng,
}

impl Search<'_> {
    fn try_walk(
        &mut self,
        assignment: &[u8],
        exponent: f64,
        limit: u64,
        table: &mut Option<[u32; 256]>,
    ) -> Option<Vec<u8>> {
        if self.formula.is_none() {
            self.formula = WInst::build(self.inst);
        }
        let formula = self.formula.as_ref()?;
        let weights = table.get_or_insert_with(|| weight_table(exponent, formula.max_break));
        let mut walk = Walk::new(formula, assignment, self.rng.gen(), self.spare.take());
        advance(&mut walk, formula, weights, limit, self.policy.checks);
        if walk.nu == 0 {
            return Some(walk.x);
        }
        if walk.minlen <= 2
            && self
                .closest
                .as_ref()
                .is_none_or(|c| (walk.minlen, walk.nu) < (c.walk.minlen, c.walk.nu))
        {
            self.spare = self
                .closest
                .replace(Continuation { walk, exponent })
                .map(|old| old.walk);
        } else {
            self.spare = Some(walk);
        }
        None
    }

    fn remember(&mut self, survey: &mut Sp, last: usize, exponent: f64) {
        if survey.best_u >= last
            || survey.best_u > self.policy.targets[1] as usize
            || self
                .untried
                .as_ref()
                .is_some_and(|old| old.residual <= survey.best_u)
        {
            return;
        }
        self.untried = Some(Untried {
            residual: survey.best_u,
            assignment: core::mem::take(&mut survey.best),
            exponent,
        });
    }

    fn attempt(&mut self, arm: &Arm, screen: &mut Sq) -> Result<Vec<u8>, usize> {
        let [g0, grate, lam, oms, stall, limit, gmax] = arm.v;
        let p = Params {
            g0,
            grate,
            lam,
            oms,
            gmax,
            sp_stall: stall as usize,
            sp_maxit: limit as usize,
            ..self.params.clone()
        };
        let mut survey = Sp::new(self.inst, &p, self.rng, Start::Reuse(screen));
        let mut weights = None;
        let mut last = usize::MAX;
        for (bit, &target) in self.policy.targets.iter().enumerate() {
            if arm.shots & (1 << bit) == 0 {
                continue;
            }
            survey.run(self.inst, &p, target as usize);
            if survey.best_u > target as usize {
                self.remember(&mut survey, last, arm.cb as f64);
                break;
            }
            last = survey.best_u;
            if let Some(bits) =
                self.try_walk(&survey.best, arm.cb as f64, 1 << arm.lf, &mut weights)
            {
                return Ok(bits);
            }
        }
        screen.ls = survey.ls;
        screen.om = survey.om;
        screen.pr = survey.pr;
        Err(survey.best_u)
    }

    fn primary(&mut self, screen: &mut Sq, mut plan: Plan) -> Option<Vec<u8>> {
        let original = self.policy.checks;
        if plan.budget.is_some() {
            self.policy.checks = self.policy.early_checks;
        }
        for arm in self.policy.arms {
            if plan.score < arm.smin as f64 {
                continue;
            }
            let next = plan.budget.as_ref().map_or(*arm, |b| b.next_arm(*arm));
            let residual = match self.attempt(&next, screen) {
                Ok(bits) => {
                    self.policy.checks = original;
                    return Some(bits);
                }
                Err(left) => left,
            };
            let nearest = self
                .closest
                .as_ref()
                .map_or(residual, |c| c.walk.minlen.min(residual));
            if plan
                .budget
                .as_mut()
                .is_some_and(|b| !b.continue_after(nearest))
            {
                break;
            }
        }
        self.policy.checks = original;
        None
    }

    fn recover(&mut self, score: f64) -> Option<Vec<u8>> {
        let strong = score >= self.policy.cut + 3.0;
        if let Some(start) = self.untried.take_if(|_| strong) {
            if let Some(bits) = self.try_walk(&start.assignment, start.exponent, 1 << 17, &mut None)
            {
                return Some(bits);
            }
        }
        if !strong
            && self
                .closest
                .as_ref()
                .is_none_or(|saved| saved.walk.minlen > 1)
        {
            let limit = self.policy.targets[3] as usize;
            let start = self.untried.take_if(|start| start.residual <= limit)?;
            return self.try_walk(&start.assignment, start.exponent, 1 << 15, &mut None);
        }
        let saved = self.closest.take()?;
        saved.resume(self.formula.as_ref()?)
    }
}

pub(super) fn solve(inst: &Inst, params: &Params, rng: &mut SmallRng) -> Option<Vec<u8>> {
    let policy = policy(inst.nv);
    let mut screen = Sq::new(inst, 0.8);
    let plan = Plan::screen(&mut screen, policy.cut)?;
    let score = plan.score;
    let mut search = Search {
        inst,
        params,
        policy,
        formula: None,
        closest: None,
        spare: None,
        untried: None,
        rng,
    };
    search
        .primary(&mut screen, plan)
        .or_else(|| search.recover(score))
}
