pub(super) struct Pairs {
    last_best: usize,
}

pub(super) struct Move {
    pub first: usize,
    pub second: usize,
    pub expected_delta: i32,
    pub second_make: usize,
}

fn variable(literal: i32) -> usize {
    literal.unsigned_abs() as usize - 1
}

fn satisfied(literal: i32, vars: &[bool]) -> bool {
    vars[variable(literal)] == (literal > 0)
}

impl Pairs {
    pub(super) fn stalled(&self, best: usize) -> bool {
        best >= self.last_best
    }

    pub(super) fn new() -> Self {
        Self { last_best: usize::MAX }
    }

    pub(super) fn select(
        &mut self,
        literals: &[i32],
        clause_offsets: &[u32],
        variable_offsets: &[u32],
        occurrences: &[u32],
        vars: &[bool],
        unsatisfied: &[u32],
        best: usize,
        breaks: impl Fn(usize) -> usize,
    ) -> Option<Move> {
        let stalled = self.stalled(best);
        self.last_best = best;
        if !stalled || unsatisfied.is_empty() || unsatisfied.len() > 7 {
            return None;
        }
        let clause = |id: u32| {
            let index = id as usize;
            &literals[clause_offsets[index] as usize..clause_offsets[index + 1] as usize]
        };
        let affected = |v: usize| {
            &occurrences[variable_offsets[v] as usize..variable_offsets[v + 1] as usize]
        };
        let mut active: Vec<(usize, usize)> = Vec::with_capacity(21);
        for &cid in unsatisfied {
            for &literal in clause(cid) {
                let v = variable(literal);
                if let Some((_, make)) = active.iter_mut().find(|p| p.0 == v) {
                    *make += 1;
                } else {
                    active.push((v, 1));
                }
            }
        }
        // Prepared clauses have distinct variables. make is counted per clause.
        if active.iter().any(|&(v, make)| breaks(v) < make) {
            return None;
        }

        let mut seen = Vec::with_capacity(64);
        let mut literal_work = 0;
        let mut best_delta = 0;
        let mut selected = None;
        'search: for &(second, make) in &active {
            for &cid in affected(second) {
                let critical = clause(cid);
                literal_work += critical.len();
                if literal_work > 100_000 {
                    break 'search;
                }
                let mut true_literals = critical.iter().copied().filter(|&l| satisfied(l, vars));
                if true_literals.next().map(variable) != Some(second) || true_literals.next().is_some() {
                    continue;
                }
                for &literal in critical {
                    let first = variable(literal);
                    if active.iter().any(|p| p.0 == first)
                        || breaks(first) != 0
                        || seen.contains(&(first, second))
                    {
                        continue;
                    }
                    if seen.len() >= 64 {
                        break 'search;
                    }
                    seen.push((first, second));
                    let mut delta = 0;
                    for &id in affected(second) {
                        let changed = clause(id);
                        literal_work += 2 * changed.len();
                        if literal_work > 100_000 {
                            break 'search;
                        }
                        let before = changed.iter().any(|&lit| satisfied(lit, vars));
                        let after = changed.iter().any(|&lit| {
                            let v = variable(lit);
                            satisfied(lit, vars) ^ (v == first || v == second)
                        });
                        delta += i32::from(!after) - i32::from(!before);
                    }
                    // v has make=break=0, so clauses without w cannot change unsat status.
                    if delta < best_delta {
                        best_delta = delta;
                        selected = Some(Move {
                            first,
                            second,
                            expected_delta: delta,
                            second_make: make,
                        });
                    }
                }
            }
        }
        selected
    }
}
