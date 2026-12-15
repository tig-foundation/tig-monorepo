use super::super::{build, is_witness, screen, sls, Inst, Stats, P};
use super::Partial;
use rand::{rngs::SmallRng, Rng, SeedableRng};
use tig_challenges::satisfiability::Challenge;

struct Decision {
    literal: u32,
    checkpoint: usize,
    reversed: bool,
}

struct Branch {
    partial: Partial,
    choices: Vec<Decision>,
    conflicts_left: usize,
}

impl Branch {
    fn new(inst: &Inst) -> Option<Self> {
        Some(Self {
            partial: Partial::new(inst)?,
            choices: Vec::new(),
            conflicts_left: 64,
        })
    }

    fn push(&mut self, inst: &Inst, literal: u32, reversed: bool) -> bool {
        let checkpoint = self.partial.trail.len();
        if !self.partial.try_literal(inst, literal) {
            self.conflicts_left = self.conflicts_left.saturating_sub(1);
            return false;
        }
        self.choices.push(Decision {
            literal,
            checkpoint,
            reversed,
        });
        true
    }

    fn alternative(&mut self, inst: &Inst) -> bool {
        while let Some(last) = self.choices.pop() {
            self.partial.rewind(last.checkpoint);
            if self.conflicts_left == 0 {
                return false;
            }
            if !last.reversed && self.push(inst, last.literal ^ 1, true) {
                return true;
            }
        }
        false
    }

    fn release(
        &mut self,
        inst: &Inst,
        survey: &screen::Sp,
        limit: usize,
        cutoff: f64,
    ) -> Option<()> {
        let mut weak: Vec<_> = self
            .choices
            .iter()
            .enumerate()
            .map(|(i, choice)| (i, survey.opposition(choice.literal)))
            .filter(|&(_, risk)| risk > cutoff)
            .collect();
        weak.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        weak.truncate(limit);
        weak.sort_unstable_by_key(|&(i, _)| i);
        if let Some(&(first, _)) = weak.first() {
            self.partial.rewind(self.choices[first].checkpoint);
            let suffix = self.choices.split_off(first);
            let mut dropped = weak.iter().map(|&(i, _)| i).peekable();
            for (offset, choice) in suffix.into_iter().enumerate() {
                if dropped.next_if_eq(&(first + offset)).is_some() {
                    continue;
                }
                let var = (choice.literal >> 1) as usize;
                if self.partial.values[var].is_none() && !self.push(inst, choice.literal, false) {
                    return None;
                }
            }
        }
        Some(())
    }

    fn advance(&mut self, inst: &Inst, survey: &screen::Sp, batch: usize) -> bool {
        let mut ranked: Vec<_> = self
            .partial
            .values
            .iter()
            .enumerate()
            .filter(|(_, value)| value.is_none())
            .filter_map(|(v, _)| {
                let bias = survey.preference(v);
                let literal = 2 * v as u32 + u32::from(bias > 0.0);
                (bias.abs() > 0.005).then(|| (literal, survey.opposition(literal), bias.abs()))
            })
            .collect();
        if ranked.is_empty() {
            return false;
        }
        let order = |a: &(u32, f64, f64), b: &(u32, f64, f64)| {
            a.1.total_cmp(&b.1)
                .then(b.2.total_cmp(&a.2))
                .then(a.0.cmp(&b.0))
        };
        if ranked.len() > batch {
            ranked.select_nth_unstable_by(batch, order);
            ranked.truncate(batch);
        }
        ranked.sort_unstable_by(order);
        let cutoff = ranked[ranked.len() - 1].1.max(0.001);
        if self.choices.len() >= 2 * batch
            && self
                .release(inst, survey, ranked.len() * 3 / 4, cutoff)
                .is_none()
        {
            return false;
        }
        for (literal, _, _) in ranked {
            if self.partial.values[(literal >> 1) as usize].is_some() {
                continue;
            }
            if !self.push(inst, literal, false) {
                if self.conflicts_left == 0 {
                    return false;
                }
                if !self.push(inst, literal ^ 1, true) {
                    return self.alternative(inst);
                }
            }
        }
        true
    }

    fn residual(&self, inst: &Inst) -> Option<Inst> {
        let mut clauses = Vec::with_capacity(inst.nc);
        'clause: for triple in inst.lits.chunks_exact(3) {
            let mut open = [0; 3];
            let mut count = 0;
            for &lit in triple {
                let var = (lit >> 1) as usize;
                let sign = lit & 1 == 1;
                match self.partial.values.get(var) {
                    Some(Some(value)) if *value == sign => continue 'clause,
                    Some(None) => {
                        let id = var as i32 + 1;
                        open[count] = if sign { id } else { -id };
                        count += 1;
                    }
                    _ => (),
                }
            }
            if count == 0 {
                return None;
            }
            let first = open[0];
            open[count..].fill(first);
            clauses.push(open.to_vec());
        }
        Some(build(&Challenge {
            seed: [0; 32],
            num_variables: inst.nv,
            clauses,
        }))
    }
}

pub(in super::super) fn solve(ch: &Challenge, params: &P, seed: u64) -> Option<Vec<bool>> {
    let inst = build(ch);
    let mut branch = Branch::new(&inst)?;
    let mut rng = SmallRng::seed_from_u64(seed ^ 0xbac7_5eed);
    let mut survey = screen::survey(&inst, &mut rng);
    let mut remaining = 6_144;
    let batch = (inst.nv / 500).max(1);
    for _ in 0..384 {
        survey.revise(&branch.partial.values, &mut remaining);
        if remaining == 0 || branch.conflicts_left == 0 || !branch.advance(&inst, &survey, batch) {
            break;
        }
    }
    let reduced = branch.residual(&inst)?;
    let mut start = vec![0u8; reduced.nvx];
    for (v, value) in branch.partial.values.iter().enumerate() {
        start[v] = u8::from(value.unwrap_or_else(|| {
            let p = 0.5 + 0.5 * survey.preference(v);
            rng.gen::<f64>() < p
        }));
    }
    let mut bounded = params.clone();
    bounded.giveup.clear();
    bounded.max_flips = 1 << 24;
    if !sls::<u32>(
        &reduced,
        &bounded,
        &mut start,
        &mut rng,
        &mut Stats::default(),
    ) {
        start.resize(inst.nvx, 0);
        start[inst.nv..].fill(0);
        if !sls::<u32>(&inst, &bounded, &mut start, &mut rng, &mut Stats::default()) {
            return None;
        }
    }
    let variables = start[..inst.nv].iter().map(|&v| v == 1).collect::<Vec<_>>();
    is_witness(ch, &variables).then_some(variables)
}
