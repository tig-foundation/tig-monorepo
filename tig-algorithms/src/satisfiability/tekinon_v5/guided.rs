use super::{is_witness, screen::Sp, sls, Inst, Stats, P};
use rand::{rngs::SmallRng, Rng, SeedableRng};
use tig_challenges::satisfiability::Challenge;

#[path = "reversible.rs"]
pub(super) mod reversible;

struct Partial {
    values: Vec<Option<bool>>,
    trail: Vec<u32>,
}

impl Partial {
    fn new(inst: &Inst) -> Option<Self> {
        let mut partial = Self {
            values: vec![None; inst.nv],
            trail: Vec::new(),
        };
        for clause in inst.lits.chunks_exact(3) {
            partial.inspect(clause)?;
        }
        partial.propagate(inst, 0)?;
        Some(partial)
    }

    fn assign(&mut self, literal: u32) {
        self.values[(literal >> 1) as usize] = Some(literal & 1 == 1);
        self.trail.push(literal);
    }

    fn inspect(&mut self, clause: &[u32]) -> Option<()> {
        let mut remaining = None;
        for &literal in clause {
            let variable = (literal >> 1) as usize;
            if variable >= self.values.len() {
                continue;
            }
            match self.values[variable] {
                Some(value) if value == (literal & 1 == 1) => return Some(()),
                Some(_) => (),
                None if remaining.is_some() => return Some(()),
                None => remaining = Some(literal),
            }
        }
        self.assign(remaining?);
        Some(())
    }

    fn propagate(&mut self, inst: &Inst, mut index: usize) -> Option<()> {
        while index < self.trail.len() {
            let opposite = (self.trail[index] ^ 1) as usize;
            let start = inst.off[opposite] as usize;
            for &clause in &inst.occ[start..start + inst.deg[opposite] as usize] {
                let edge = clause as usize * 3;
                self.inspect(&inst.lits[edge..edge + 3])?;
            }
            index += 1;
        }
        Some(())
    }

    fn try_literal(&mut self, inst: &Inst, literal: u32) -> bool {
        let variable = (literal >> 1) as usize;
        if let Some(value) = self.values[variable] {
            return value == (literal & 1 == 1);
        }
        let checkpoint = self.trail.len();
        self.assign(literal);
        if self.propagate(inst, checkpoint).is_some() {
            return true;
        }
        self.rewind(checkpoint);
        false
    }

    fn rewind(&mut self, checkpoint: usize) {
        for assigned in self.trail.drain(checkpoint..) {
            self.values[(assigned >> 1) as usize] = None;
        }
    }

    fn batch(&mut self, inst: &Inst, survey: &Sp) -> bool {
        let mut ranked: Vec<_> = (0..inst.nv)
            .filter(|&variable| self.values[variable].is_none())
            .map(|variable| (variable, survey.preference(variable)))
            .filter(|(_, bias)| bias.abs() > 0.01)
            .collect();
        ranked.sort_unstable_by(|a, b| b.1.abs().total_cmp(&a.1.abs()).then(a.0.cmp(&b.0)));
        let before = self.trail.len();
        for (variable, bias) in ranked.into_iter().take(inst.nv / 100) {
            if self.values[variable].is_some() {
                continue;
            }
            let literal = (variable as u32) * 2 + u32::from(bias > 0.0);
            if !self.try_literal(inst, literal) && !self.try_literal(inst, literal ^ 1) {
                return false;
            }
        }
        self.trail.len() > before
    }
}

pub(super) fn solve(
    challenge: &Challenge, inst: &Inst, survey: &mut Sp, params: &P, seed: u64, stats: &mut Stats,
) -> Option<Vec<bool>> {
    let mut partial = Partial::new(inst)?;
    for _ in 0..40 {
        if !partial.batch(inst, survey) {
            break;
        }
        survey.condition(&partial.values);
    }
    let mut rng = SmallRng::seed_from_u64(seed ^ 0xdec1_a710);
    let mut start = vec![0; inst.nvx];
    for (variable, value) in partial.values.iter().enumerate() {
        let probability = (0.5 + 0.5 * survey.preference(variable)).clamp(0.0, 1.0);
        start[variable] = u8::from(value.unwrap_or_else(|| rng.gen::<f64>() < probability));
    }
    let mut bounded = params.clone();
    bounded.max_flips = 1 << 25;
    bounded.giveup.clear();
    sls::<u32>(inst, &bounded, &mut start, &mut rng, stats);
    let variables: Vec<bool> = start[..inst.nv].iter().map(|&bit| bit == 1).collect();
    is_witness(challenge, &variables).then_some(variables)
}
