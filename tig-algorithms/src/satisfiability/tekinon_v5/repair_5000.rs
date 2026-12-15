use super::donor_pairs::Pairs;

pub(super) struct Formula<'a> {
    pub literals: &'a [i32],
    pub offsets: &'a [u32],
    pub starts: &'a [u32],
    pub occurrences: &'a [u32],
}

fn variable(lit: i32) -> usize {
    lit.unsigned_abs() as usize - 1
}

impl Formula<'_> {
    fn clause(&self, id: u32) -> &[i32] {
        let c = id as usize;
        &self.literals[self.offsets[c] as usize..self.offsets[c + 1] as usize]
    }

    fn affected(&self, v: usize) -> &[u32] {
        &self.occurrences[self.starts[v] as usize..self.starts[v + 1] as usize]
    }

    pub(super) fn repair(
        &self, pairs: &mut Pairs, vars: &[bool], counts: &[u32], bad: &[u32],
        best: usize, remaining: usize,
    ) -> Option<([usize; 3], usize)> {
        if remaining < 2 || bad.is_empty() || bad.len() > 7 {
            return None;
        }
        let breaks = |v: usize| {
            self.affected(v).iter().filter(|&&c| {
                counts[c as usize] >> 16 == 1 && self.clause(c).iter().any(|&lit| {
                    variable(lit) == v && vars[v] == (lit > 0)
                })
            }).count()
        };
        let stalled = pairs.stalled(best);
        if let Some(m) = pairs.select(
            self.literals, self.offsets, self.starts, self.occurrences,
            vars, bad, best, breaks,
        ) {
            return Some(([m.first, m.second, 0], 2));
        }
        if !stalled || remaining < 3 {
            return None;
        }
        let active: Vec<usize> = bad.iter().flat_map(|&c| {
            self.clause(c).iter().copied().map(variable)
        }).collect();
        if active.iter().any(|&v| breaks(v) < active.iter().filter(|&&w| w == v).count()) {
            return None;
        }
        self.triple(vars, counts, &active, breaks).map(|moves| (moves, 3))
    }

    fn triple(
        &self, vars: &[bool], counts: &[u32], active: &[usize],
        breaks: impl Fn(usize) -> usize,
    ) -> Option<[usize; 3]> {
        let mut remaining = 64usize;
        let satisfied = |c: u32, moves: &[usize]| {
            self.clause(c).iter().any(|&lit| {
                let v = variable(lit);
                (vars[v] == (lit > 0)) ^ moves.contains(&v)
            })
        };
        for &w in active {
            if breaks(w) != 2 {
                continue;
            }
            let mut critical = self.affected(w).iter().copied().filter(|&c| {
                counts[c as usize] >> 16 == 1 && !satisfied(c, &[w])
            });
            let (a, b) = (critical.next()?, critical.next()?);
            let supports = |c| self.clause(c).iter().copied().map(variable)
                .filter(|v| !active.contains(v) && breaks(*v) == 0);
            for v in supports(a) {
                for u in supports(b) {
                    if u == v {
                        continue;
                    }
                    remaining = remaining.checked_sub(1)?;
                    if self.affected(u).iter().all(|&c| satisfied(c, &[v, u]))
                        && self.affected(w).iter().all(|&c| satisfied(c, &[v, u, w]))
                    {
                        return Some([v, u, w]);
                    }
                }
            }
        }
        None
    }
}
