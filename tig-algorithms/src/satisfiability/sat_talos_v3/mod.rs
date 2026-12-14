// TIG C001 submission: all solver sources are included in this folder.
use anyhow::Result;
use serde_json::{Map, Value};
use tig_challenges::satisfiability::{Challenge, Solution};

mod fuel;
mod repair {
    pub(super) const MAX_RESIDUAL: usize = 2;
    const MAX_FLIPS: usize = 8;

    /// Search for a satisfying assignment within eight flips of this seed.
    /// A failed search restores the seed and says nothing about global satisfiability.
    pub(super) fn solve(
        values: &mut [bool],
        literals: &[i32],
        clause_offsets: &[u32],
        var_offsets: &[u32],
        positive_ends: &[u32],
        occurrences: &[u32],
    ) -> bool {
        let mut search = Search {
            values,
            literals,
            clause_offsets,
            var_offsets,
            positive_ends,
            occurrences,
            flipped: [0; MAX_FLIPS],
            pending: Vec::new(),
        };
        for clause in 0..clause_offsets.len() - 1 {
            if !search.satisfied(clause) {
                if search.pending.len() == MAX_RESIDUAL {
                    return false;
                }
                search.pending.push(clause as u32);
            }
        }
        search.visit(0)
    }

    struct Search<'a> {
        values: &'a mut [bool],
        literals: &'a [i32],
        clause_offsets: &'a [u32],
        var_offsets: &'a [u32],
        positive_ends: &'a [u32],
        occurrences: &'a [u32],
        flipped: [usize; MAX_FLIPS],
        pending: Vec<u32>,
    }

    fn variable(lit: i32) -> usize {
        lit.unsigned_abs() as usize - 1
    }

    impl Search<'_> {
        fn clause(&self, id: usize) -> &[i32] {
            &self.literals[self.clause_offsets[id] as usize..self.clause_offsets[id + 1] as usize]
        }

        fn satisfied(&self, id: usize) -> bool {
            self.clause(id)
                .iter()
                .any(|&lit| self.values[variable(lit)] == (lit > 0))
        }

        fn visit(&mut self, depth: usize) -> bool {
            // Pick an unsatisfied clause. Any solution reachable by further flips
            // must change at least one of its variables that is still available.
            let Some(id) = self.pending.iter().rev().map(|&id| id as usize)
                .find(|&id| !self.satisfied(id))
            else {
                return true;
            };
            if depth == MAX_FLIPS {
                return false;
            }

            let start = self.clause_offsets[id] as usize;
            let end = self.clause_offsets[id + 1] as usize;
            let pending_len = self.pending.len();
            for index in start..end {
                let var = variable(self.literals[index]);
                if self.flipped[..depth].contains(&var) {
                    continue;
                }
                self.flipped[depth] = var;
                let was_true = self.values[var];
                let (losing_start, losing_end) = if was_true {
                    (self.var_offsets[var], self.positive_ends[var])
                } else {
                    (self.positive_ends[var], self.var_offsets[var + 1])
                };
                self.values[var] = !was_true;
                // Only clauses losing a true literal can become newly unsatisfied.
                for index in losing_start as usize..losing_end as usize {
                    let id = self.occurrences[index];
                    if !self.satisfied(id as usize) {
                        self.pending.push(id);
                    }
                }
                if self.visit(depth + 1) {
                    return true;
                }
                self.values[var] = was_true;
                self.pending.truncate(pending_len);
            }
            false
        }
    }

}
mod survey_rescue {
    // Survey propagation and unit-propagation decimation adapted from tekinon_v4
    // (c001_a150), copyright 2026 tilk, commit 67e89aa8c940a93a91098efb2f0f9d209144a0d5.
    // See README.md for the original sources and TIG licenses.
    use rand::{rngs::SmallRng, Rng, SeedableRng};

    const INITIAL_SWEEPS: usize = 64;
    const CONDITION_SWEEPS: usize = 8;
    const DECIMATION_BATCHES: usize = 20;
    const SEARCH_RESERVE: u64 = 20_000_000_000;

    pub(super) struct Formula<'a> {
        pub(super) nv: usize,
        pub(super) nvx: usize,
        pub(super) lits: &'a [u32],
        pub(super) deg: &'a [u32],
        pub(super) off: &'a [u32],
        pub(super) occ: &'a [u32],
    }

    const TINY: f64 = 1e-15;

    struct Sp<'a> {
        lits: &'a [u32],
        live: Vec<u8>,
        off: Vec<u32>,
        occ: Vec<u32>,
        eta: Vec<f64>,
        prod: Vec<f64>,
        zc: Vec<u32>,
    }

    impl<'a> Sp<'a> {
        fn recompute(&mut self) {
            for l in 0..self.prod.len() {
                let mut p = 1.0;
                let mut z = 0;
                for k in self.off[l]..self.off[l + 1] {
                    let f = 1.0 - self.eta[self.occ[k as usize] as usize];
                    if f < TINY { z += 1 } else { p *= f }
                }
                self.prod[l] = p;
                self.zc[l] = z;
            }
        }

        #[inline(always)]
        fn full(&self, l: usize) -> f64 { if self.zc[l] > 0 { 0.0 } else { self.prod[l] } }

        #[inline(always)]
        fn without(&self, l: usize, e: usize) -> f64 {
            let f = 1.0 - self.eta[e];
            if f < TINY {
                if self.zc[l] > 1 { 0.0 } else { self.prod[l] }
            } else if self.zc[l] > 0 {
                0.0
            } else {
                self.prod[l] / f
            }
        }

        #[inline(always)]
        fn ab(&self, e: usize) -> (f64, f64) {
            let l = self.lits[e] as usize;
            (self.without(l, e), self.full(l ^ 1))
        }

        #[inline(always)]
        fn set(&mut self, e: usize, nw: f64) -> f64 {
            let old = self.eta[e];
            if old == nw { return 0.0; }
            let l = self.lits[e] as usize;
            let fo = 1.0 - old;
            if fo < TINY { self.zc[l] -= 1 } else { self.prod[l] /= fo }
            let fnw = 1.0 - nw;
            if fnw < TINY { self.zc[l] += 1 } else { self.prod[l] *= fnw }
            self.eta[e] = nw;
            (nw - old).abs()
        }

        fn sweep(&mut self) -> f64 {
            let mut dmax = 0.0f64;
            for c in 0..self.lits.len() / 3 {
                let e0 = 3 * c;
                let mut r = [1.0f64; 3];
                for q in 0..3 {
                    if self.live[e0 + q] == 1 {
                        let (a, b) = self.ab(e0 + q);
                        let z = a + b - a * b;
                        r[q] = if z <= 0.0 { 0.0 } else { (1.0 - b) * a / z };
                    }
                }
                let nw = [r[1] * r[2], r[0] * r[2], r[0] * r[1]];
                for q in 0..3 {
                    if self.live[e0 + q] == 1 {
                        let d = self.set(e0 + q, nw[q]);
                        if d > dmax { dmax = d; }
                    }
                }
            }
            dmax
        }

        fn preference(&self, variable: usize) -> f64 {
            let negative = self.full(2 * variable);
            let positive = self.full(2 * variable + 1);
            let normalizer = negative + positive - negative * positive;
            if normalizer > 0.0 {
                (negative - positive) / normalizer
            } else {
                0.0
            }
        }

        fn condition(&mut self, values: &[Option<bool>]) {
            for (index, clause) in self.lits.chunks_exact(3).enumerate() {
                let satisfied = clause.iter().any(|&literal| {
                    values.get((literal >> 1) as usize) == Some(&Some(literal & 1 == 1))
                });
                for (slot, &literal) in clause.iter().enumerate() {
                    let edge = index * 3 + slot;
                    let active = !satisfied && values.get((literal >> 1) as usize) == Some(&None);
                    if !active {
                        self.eta[edge] = 0.0;
                    } else if self.live[edge] == 0 {
                        self.eta[edge] = 0.25;
                    }
                    self.live[edge] = u8::from(active);
                }
            }
            self.recompute();
            for _ in 0..CONDITION_SWEEPS {
                if self.sweep() < 0.01 {
                    break;
                }
            }
            self.recompute();
        }

    }

    fn survey<'a>(inst: &Formula<'a>, rng: &mut SmallRng) -> Sp<'a> {
        let lits = inst.lits;
        let nl = 2 * inst.nvx;
        let mut deg = vec![0u32; nl];
        for &l in lits { deg[l as usize] += 1; }
        let mut off = vec![0u32; nl + 1];
        for l in 0..nl { off[l + 1] = off[l] + deg[l]; }
        let mut pos = off.clone();
        let mut occ = vec![0u32; lits.len()];
        for (e, &l) in lits.iter().enumerate() {
            occ[pos[l as usize] as usize] = e as u32;
            pos[l as usize] += 1;
        }
        let live: Vec<u8> = lits.iter().map(|&l| ((l >> 1) < inst.nv as u32) as u8).collect();
        let eta: Vec<f64> = live.iter().map(|&b| if b == 1 { rng.gen::<f64>() } else { 0.0 }).collect();
        let mut sp = Sp { lits, live, off, occ, eta, prod: vec![1.0; nl], zc: vec![0; nl] };
        for i in 0..INITIAL_SWEEPS {
            if i % 16 == 0 {
                sp.recompute();
                if super::fuel::remaining() <= SEARCH_RESERVE { break; }
            }
            if sp.sweep() < 0.01 { break; }
        }
        sp.recompute();
        sp
    }

    struct Partial {
        values: Vec<Option<bool>>,
        trail: Vec<u32>,
    }

    impl Partial {
        fn new(inst: &Formula<'_>) -> Option<Self> {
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

        fn propagate(&mut self, inst: &Formula<'_>, mut index: usize) -> Option<()> {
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

        fn try_literal(&mut self, inst: &Formula<'_>, literal: u32) -> bool {
            let variable = (literal >> 1) as usize;
            if let Some(value) = self.values[variable] {
                return value == (literal & 1 == 1);
            }
            let checkpoint = self.trail.len();
            self.assign(literal);
            if self.propagate(inst, checkpoint).is_some() {
                return true;
            }
            for assigned in self.trail.drain(checkpoint..) {
                self.values[(assigned >> 1) as usize] = None;
            }
            false
        }

        fn batch(&mut self, inst: &Formula<'_>, survey: &Sp<'_>) -> bool {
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

    pub(super) fn assignment(inst: &Formula<'_>, seed: u64, search_rng: &mut SmallRng) -> Option<Vec<u8>> {
        let mut partial = Partial::new(inst)?;
        let mut survey_rng = SmallRng::seed_from_u64(seed ^ 0x5eed);
        let mut sp = survey(inst, &mut survey_rng);
        for _ in 0..DECIMATION_BATCHES {
            if super::fuel::remaining() <= SEARCH_RESERVE || !partial.batch(inst, &sp) { break; }
            sp.condition(&partial.values);
        }
        let mut start = vec![0; inst.nvx];
        for (variable, value) in partial.values.iter().enumerate() {
            let probability = (0.5 + 0.5 * sp.preference(variable)).clamp(0.0, 1.0);
            start[variable] = u8::from(value.unwrap_or_else(|| search_rng.gen::<f64>() < probability));
        }
        Some(start)
    }
}
mod t1_cold {
    #[inline(always)] pub(crate) fn budget_stop()->bool{unsafe{
     super::fuel::remaining()<=1_000_000_000
    }}

    pub(super) mod a140_cold_arm {
    // tekinon_v2 / c001_a140, copyright 2026 tilk. Adapted from TIG monorepo
    // f2868750acecfa2bcf01161ff7d586640d3dbd6e, satisfiability/tekinon_v2/mod.rs.
    // Retains the official T2 majority initializer, short-clause preprocessing,
    // exact unsatisfied list, polynomial break weights and progress gates.
    // This route caps the single arm and polls the existing outer Fuel guard.
    use rand::{rngs::SmallRng, Rng, SeedableRng};
    use tig_challenges::satisfiability::{Challenge, Solution};

    const MAX_FLIPS: u64 = 1 << 27;
    const FUEL_CHECK_INTERVAL: u64 = 1 << 16;
    const GIVEUP: [(u64, usize, u64, usize); 5] = [
        (1 << 21, usize::MAX, 0, 0),
        (1 << 23, 27, 1 << 21, 47),
        (1 << 24, 24, 1 << 23, 32),
        (1 << 25, 8, 0, 0),
        (1 << 26, 6, 0, 0),
    ];

    pub(super) struct Inst {
        nv: usize,
        nvx: usize,
        nc: usize,
        lits: Vec<u32>,
        deg: Vec<u32>,
        off: Vec<u32>,
        occ: Vec<u32>,
    }

    pub(super) fn prepare(ch: &Challenge) -> Option<Inst> {
        let nv = ch.num_variables;
        let m = ch.clauses.len();
        let mut lits = vec![0u32; 3 * m + 3];
        let mut special: Vec<usize> = Vec::new();
        let mut nc = 0usize;
        for (i, literals) in ch.clauses.iter().enumerate() {
            let &[a, b, d] = literals.as_slice() else { return None; };
            if [a, b, d].iter().any(|lit| !(1..=nv).contains(&(lit.unsigned_abs() as usize))) {
                return None;
            }
            let ea = (((a.abs() - 1) as u32) << 1) | (a > 0) as u32;
            let eb = (((b.abs() - 1) as u32) << 1) | (b > 0) as u32;
            let ed = (((d.abs() - 1) as u32) << 1) | (d > 0) as u32;
            lits[3 * nc..3 * nc + 3].copy_from_slice(&[ea, eb, ed]);
            let same = ((ea >> 1) == (eb >> 1)) | ((ea >> 1) == (ed >> 1)) | ((eb >> 1) == (ed >> 1));
            nc += (!same) as usize;
            if same { special.push(i); }
        }
        lits.truncate(3 * nc);
        let mut nvx = nv;
        for &i in &special {
            let mut l = [0u32; 3];
            let mut k = 0;
            let mut taut = false;
            for &x in &ch.clauses[i] {
                let e = (((x.abs() - 1) as u32) << 1) | (x > 0) as u32;
                if l[..k].contains(&e) { continue; }
                if l[..k].contains(&(e ^ 1)) { taut = true; break; }
                l[k] = e;
                k += 1;
            }
            if taut { continue; }
            while k < 3 { l[k] = ((nvx as u32) << 1) | 1; nvx += 1; k += 1; }
            lits.extend_from_slice(&l);
        }
        let nc = lits.len() / 3;
        let ne = 3 * nc;
        let mut deg = vec![0u32; 2 * nvx];
        let mut off = vec![0u32; 2 * nvx + 1];
        unsafe {
            let lp = lits.as_ptr();
            let dp = deg.as_mut_ptr();
            for e in 0..ne { *dp.add(*lp.add(e) as usize) += 1; }
            for l in 0..2 * nvx { off[l + 1] = off[l] + ((*dp.add(l) + 3) & !3); }
        }
        // The local-search arm uses a u8 counter for each variable. Count both
        // polarities in the normalized formula, including any padding variables.
        if deg.chunks_exact(2).any(|counts| counts[0] + counts[1] > u32::from(u8::MAX)) {
            return None;
        }
        let mut occ = vec![nc as u32; off[2 * nvx] as usize];
        unsafe {
            let lp = lits.as_ptr();
            let mut pos = off.clone();
            let pp = pos.as_mut_ptr();
            let oc = occ.as_mut_ptr();
            for c in 0..nc {
                for q in 0..3 {
                    let l = *lp.add(3 * c + q) as usize;
                    let k = *pp.add(l);
                    *oc.add(k as usize) = c as u32;
                    *pp.add(l) = k + 1;
                }
            }
        }
        Some(Inst { nv, nvx, nc, lits, deg, off, occ })
    }

    #[inline(always)]
    unsafe fn g<T: Copy>(v: &[T], i: usize) -> T { *v.get_unchecked(i) }
    #[inline(always)]
    unsafe fn gm<T>(v: &mut [T], i: usize) -> &mut T { v.get_unchecked_mut(i) }

    #[inline(always)]
    fn range(r: u32, n: usize) -> usize { ((r as u64 * n as u64) >> 32) as usize }

    const SENT: u32 = 0x40 << 24;

    trait Count: Copy {
        fn of(v: u32) -> Self;
        fn get(self) -> usize;
        fn inc(&mut self, v: u32);
        fn dec(&mut self, v: u32);
    }

    impl Count for u8 {
        #[inline(always)]
        fn of(v: u32) -> u8 { v as u8 }
        #[inline(always)]
        fn get(self) -> usize { self as usize }
        #[inline(always)]
        fn inc(&mut self, v: u32) { *self += v as u8; }
        #[inline(always)]
        fn dec(&mut self, v: u32) { *self -= v as u8; }
    }

    fn sls<B: Count>(inst: &Inst, x: &mut [u8], rng: &mut SmallRng, max_flips: u64,
                     gates: &[(u64, usize, u64, usize)]) -> bool {
        let (nvx, nc) = (inst.nvx, inst.nc);
        let mask = nvx.next_power_of_two() - 1;
        let poff = &inst.off[..];
        let mut cs = vec![0u32; nc + 1];
        cs[nc] = SENT;
        let mut brk = vec![B::of(0); mask + 1];
        let mut ul = vec![0u32; nc + 1];
        let mut pos = vec![0u32; nc + 1];
        let mut len = 0usize;
        let lits = &inst.lits[..];
        let mut wt = [0u32; 64];
        for b in 0..63 { wt[b] = ((1u64 << 22) as f64 * (1.0 + b as f64).powf(-2.2)).max(1.0) as u32; }
        let mut flips = 0u64;
        unsafe {
            for c in 0..nc {
                let mut s = 0u32;
                for q in 0..3 {
                    let l = g(lits, 3 * c + q);
                    let t = g(x, (l >> 1) as usize) as u32 ^ (l & 1) ^ 1;
                    s = (s + (t << 24)) ^ (t.wrapping_neg() & (l >> 1));
                }
                *gm(&mut cs, c) = s;
                gm(&mut brk, (s & 0xffffff) as usize).inc((s >> 24 == 1) as u32);
                *gm(&mut ul, len) = c as u32;
                *gm(&mut pos, c) = len as u32;
                len += (s == 0) as usize;
            }
            for dv in inst.nv..nvx { *gm(&mut brk, dv) = B::of(63); }
            let csp = cs.as_mut_ptr();
            let bp = brk.as_mut_ptr();
            let ulp = ul.as_mut_ptr();
            let psp = pos.as_mut_ptr();
            let op = inst.occ.as_ptr();
            let ncu = nc as u32;
            let mut minlen = usize::MAX;
            let mut best = [usize::MAX; 64];
            let mut gi = 0;
            loop {
                if super::budget_stop() { break; }
                let gate = gates.get(gi);
                let seg = max_flips.min(gate.map_or(u64::MAX, |g| g.0)).min(flips + FUEL_CHECK_INTERVAL);
                while (len > 0) & (flips < seg) {
                    *csp.add(nc) = SENT;
                    let r = rng.gen::<u64>();
                    let c = *ulp.add(range(r as u32, len)) as usize;
                    let l0 = g(lits, 3 * c);
                    let l1 = g(lits, 3 * c + 1);
                    let l2 = g(lits, 3 * c + 2);
                    let w0 = g(&wt, (*bp.add((l0 >> 1) as usize)).get().min(63));
                    let w1 = g(&wt, (*bp.add((l1 >> 1) as usize)).get().min(63));
                    let w2 = g(&wt, (*bp.add((l2 >> 1) as usize)).get().min(63));
                    let t = (((r >> 32) as u32 as u64 * (w0 + w1 + w2) as u64) >> 32) as u32;
                    let s1 = (t >= w0) as u32;
                    let s2 = (t >= w0 + w1) as u32;
                    let l = l0 ^ ((l0 ^ l1) & s1.wrapping_neg()) ^ ((l1 ^ l2) & s2.wrapping_neg());
                    let v = (l >> 1) as usize;
                    let xv = g(x, v) as u32;
                    *gm(x, v) = (xv ^ 1) as u8;
                    let tl = (v << 1) | (xv ^ 1) as usize;
                    let fl = tl ^ 1;
                    let vv = v as u32;
                    let mut bn = 0u32;
                    let mut k = g(poff, tl) as usize;
                    let ke = g(poff, tl + 1) as usize;
                    while k < ke {
                        for j in 0..4 {
                            let cc = *op.add(k + j);
                            let s = *csp.add(cc as usize);
                            let n = s >> 24;
                            bn += (n == 0) as u32;
                            (*bp.add((s & 0xffffff) as usize)).dec((n == 1) as u32);
                            *csp.add(cc as usize) = (s + (1 << 24)) ^ vv;
                            let m = (n.wrapping_sub(1) as i32 >> 31) as u32;
                            len -= (m & 1) as usize;
                            let last = *ulp.add(len);
                            let pi = *psp.add((ncu ^ ((cc ^ ncu) & m)) as usize);
                            *ulp.add(len ^ ((pi as usize ^ len) & m as usize)) = last;
                            *psp.add((ncu ^ ((last ^ ncu) & m)) as usize) = pi;
                        }
                        k += 4;
                    }
                    let mut k = g(poff, fl) as usize;
                    let ke = g(poff, fl + 1) as usize;
                    while k < ke {
                        for j in 0..4 {
                            let cc = *op.add(k + j);
                            let s = (*csp.add(cc as usize) - (1 << 24)) ^ vv;
                            *csp.add(cc as usize) = s;
                            (*bp.add((s & 0xffffff) as usize)).inc((s >> 24 == 1) as u32);
                            let add = (s == 0) as u32;
                            *ulp.add(len) = cc;
                            *psp.add((ncu ^ ((cc ^ ncu) & add.wrapping_neg())) as usize) = len as u32;
                            len += add as usize;
                        }
                        k += 4;
                    }
                    *bp.add(v) = B::of(bn);
                    flips += 1;
                    minlen = minlen.min(len);
                }
                if (len == 0) | (flips >= max_flips) { break; }
                if let Some(&(_, lim, f1, lim1)) = gate.filter(|g| g.0 == flips) {
                    best[flips.trailing_zeros() as usize] = minlen;
                    if minlen > lim && (f1 == 0 || best[f1.trailing_zeros() as usize] > lim1) { break; }
                    gi += 1;
                }
            }
        }
        len == 0
    }

    pub(super) fn solve(challenge: &Challenge, inst: &Inst) -> Option<Solution> {
        let seed = u64::from_le_bytes(challenge.seed[..8].try_into().unwrap());
        let mut rng = SmallRng::seed_from_u64(seed);
        let mut x = vec![0u8; inst.nvx];
        for (v, state) in x[..inst.nv].iter_mut().enumerate() {
            let negative = inst.deg[2 * v];
            let positive = inst.deg[2 * v + 1];
            *state = u8::from(if positive == negative { rng.gen() } else { positive > negative });
        }
        if !sls::<u8>(inst, &mut x, &mut rng, MAX_FLIPS, &GIVEUP) { return None; }
        verified_solution(challenge, &x[..inst.nv])
    }

    pub(in super::super) fn finish_lower(challenge: &Challenge) -> Option<Solution> {
        use super::super::survey_rescue::{assignment, Formula};
        const T1_GATES: &[(u64, usize, u64, usize)] = &[
            (1 << 25, 12, 0, 0), (1 << 26, 6, 0, 0),
        ];
        const T2_GATES: &[(u64, usize, u64, usize)] = &[
            (1 << 23, 32, 0, 0), (1 << 25, 12, 0, 0), (1 << 26, 8, 0, 0),
        ];
        let gates = match (challenge.num_variables, challenge.clauses.len()) {
            (5_000, 21_335) => T1_GATES,
            (7_500, 32_002) => T2_GATES,
            _ => return None,
        };
        let inst = prepare(challenge)?;
        let formula = Formula {
            nv: inst.nv, nvx: inst.nvx, lits: &inst.lits,
            deg: &inst.deg, off: &inst.off, occ: &inst.occ,
        };
        let seed = u64::from_le_bytes(challenge.seed[..8].try_into().ok()?);
        let mut rng = SmallRng::seed_from_u64(seed ^ 0xdec1_a710);
        let mut values = assignment(&formula, seed, &mut rng)?;
        // Keep the survey initialization and early progress gates. Limit the
        // T1 continuation to one further segment after its second checkpoint.
        let limit = if challenge.num_variables == 5_000 { 1 << 27 } else { 1 << 28 };
        if !sls::<u8>(&inst, &mut values, &mut rng, limit, gates) {
            return None;
        }
        verified_solution(challenge, &values[..inst.nv])
    }

    fn verified_solution(challenge: &Challenge, values: &[u8]) -> Option<Solution> {
        let variables: Vec<_> = values.iter().map(|&value| value == 1).collect();
        let verified = challenge.clauses.iter().all(|clause| clause.iter().any(|&lit| {
            variables[(lit.abs() - 1) as usize] == (lit > 0)
        }));
        verified.then_some(Solution { variables })
    }
    }
}
mod joint_move {
    fn joint_row<'a>(c: usize, cl: &'a [i32], co: &[u32]) -> &'a [i32] {
        &cl[co[c] as usize..co[c + 1] as usize]
    }

    fn joint_vars(row: &[i32]) -> Vec<usize> {
        let mut vs = Vec::with_capacity(3);
        for &lit in row {
            let v = (lit.abs() - 1) as usize;
            if !vs.contains(&v) { vs.push(v); }
        }
        vs
    }

    fn joint_ids(v: usize, off: &[u32], data: &[u32]) -> Option<Vec<u32>> {
        let row = &data[off[v] as usize..off[v + 1] as usize];
        if row.len() > 32 { return None; }
        let mut ids = row.to_vec();
        ids.sort_unstable();
        ids.dedup();
        Some(ids)
    }

    fn joint_sat(row: &[i32], vars: &[bool], flips: &[usize]) -> bool {
        row.iter().any(|&lit| {
            let v = (lit.abs() - 1) as usize;
            (vars[v] ^ flips.contains(&v)) == (lit > 0)
        })
    }

    // Both incidence lists are individually deduplicated by joint_ids.
    // SAT_before - SAT_after is the signed change in violated clauses.
    fn joint_delta(
        a: &[u32], b: &[u32], flips: &[usize], vars: &[bool], cl: &[i32], co: &[u32],
    ) -> i32 {
        let mut delta = 0;
        for &cid in a.iter().chain(b.iter().filter(|&&id| !a.contains(&id))) {
            let row = joint_row(cid as usize, cl, co);
            delta += joint_sat(row, vars, &[]) as i32 - joint_sat(row, vars, flips) as i32;
        }
        delta
    }

    fn joint_helpers(
        r: usize, roots: &[usize], ids: &[u32], vars: &[bool], cl: &[i32], co: &[u32],
    ) -> Vec<(usize, i32)> {
        let mut hits: Vec<(usize, i32)> = Vec::new();
        for &cid in ids {
            let row = joint_row(cid as usize, cl, co);
            if !joint_sat(row, vars, &[]) || joint_sat(row, vars, &[r]) { continue; }
            let vs = joint_vars(row);
            // Multiple-root clauses still contribute to the exact joint delta.
            if vs.iter().any(|&v| v != r && roots.contains(&v)) { continue; }
            // The remainder is entirely false after r. Each distinct non-root
            // variable witnesses a one-flip repair of this particular clause.
            for h in vs {
                if h == r { continue; }
                if let Some(i) = hits.iter().position(|&(v, _)| v == h) {
                    hits[i].1 += 1;
                } else {
                    hits.push((h, 1));
                }
            }
        }
        hits
    }

    #[cold]
    #[inline(never)]
    pub(super) fn joint_pick(
        cid: usize, r0: usize, word: usize, unsat: usize,
        vars: &[bool], cl: &[i32], co: &[u32], off: &[u32], data: &[u32],
    ) -> Option<(usize, Option<usize>)> {
        let row = joint_row(cid, cl, co);
        if row.is_empty() || row.len() > 3 || joint_sat(row, vars, &[]) { return None; }
        let mut roots = joint_vars(row);
        let first = roots.iter().position(|&v| v == r0)?;
        roots.rotate_left(first);
        let mut rank = (i32::MAX, 0i32);
        let mut choice = None;
        for &r in &roots {
            let a = match joint_ids(r, off, data) {
                Some(ids) => ids,
                None if r == r0 => return None,
                None => continue,
            };
            let single = joint_delta(&a, &[], &[r], vars, cl, co);
            if single == -(unsat as i32) { return Some((r, None)); }
            // The original random root comes first and sets the damage ceiling.
            // Positive damage is allowed. Coverage wins equal-damage ties.
            if r == r0 { rank = (single, 0); }
            let mut hs = joint_helpers(r, &roots, &a, vars, cl, co);
            let n = hs.len();
            if n == 0 { continue; }
            hs.rotate_left((word >> 8) % n);
            for (h, coverage) in hs {
                if let Some(b) = joint_ids(h, off, data) {
                    let delta = joint_delta(&a, &b, &[r, h], vars, cl, co);
                    if (delta, -coverage) < rank {
                        rank = (delta, -coverage);
                        choice = Some((r, Some(h)));
                    }
                }
            }
        }
        choice
    }

}
mod track1;
mod track2;
mod track3;
mod track4;
mod track5;

fn t1_repair_has_fuel() -> bool {
    // Leave headroom above the existing cold-search threshold.
    fuel::remaining() > 61_000_000_000
}

fn t1_clause_satisfied(challenge: &Challenge, index: usize, variables: &[bool]) -> bool {
    challenge.clauses[index].iter().any(|&lit| {
        variables[lit.unsigned_abs() as usize - 1] == (lit > 0)
    })
}

struct T1ConflictRepair {
    variables: Vec<bool>,
    occurrences: Vec<Vec<usize>>,
    path: Vec<usize>,
    evaluations_left: usize,
}

impl T1ConflictRepair {
    fn search(&mut self, challenge: &Challenge, conflict: usize, pending: Option<usize>) -> bool {
        if self.path.len() >= 12 {
            return false;
        }

        let clause = &challenge.clauses[conflict];
        let mut chain_moves = Vec::new();
        for (position, &lit) in clause.iter().enumerate() {
            if self.evaluations_left == 0 || !t1_repair_has_fuel() {
                return false;
            }
            let variable = lit.unsigned_abs() as usize - 1;
            if self.path.contains(&variable) || clause[..position].contains(&lit) {
                continue;
            }

            self.evaluations_left -= 1;
            self.variables[variable] = !self.variables[variable];
            // The current conflict and the optional pending clause were already unsatisfied.
            let (broken, multiple_breaks) = {
                let mut breaks = self.occurrences[variable].iter().copied().filter(|&index| {
                    index != conflict
                        && Some(index) != pending
                        && !t1_clause_satisfied(challenge, index, &self.variables)
                });
                let first = breaks.next();
                (first, breaks.next().is_some())
            };
            let remaining = pending
                .filter(|&index| !t1_clause_satisfied(challenge, index, &self.variables));
            self.variables[variable] = !self.variables[variable];

            if multiple_breaks {
                continue;
            }
            if let Some(next) = broken {
                chain_moves.push((variable, next, remaining));
            } else if self.try_flip(challenge, variable, remaining, None) {
                return true;
            }
        }

        for (variable, next, remaining) in chain_moves {
            if self.evaluations_left == 0 || !t1_repair_has_fuel() {
                return false;
            }
            if self.try_flip(challenge, variable, Some(next), remaining) {
                return true;
            }
        }
        false
    }

    fn try_flip(
        &mut self,
        challenge: &Challenge,
        variable: usize,
        conflict: Option<usize>,
        pending: Option<usize>,
    ) -> bool {
        if !t1_repair_has_fuel() {
            return false;
        }
        self.variables[variable] = !self.variables[variable];
        self.path.push(variable);
        if conflict.map_or(true, |index| self.search(challenge, index, pending)) {
            return true;
        }
        let _ = self.path.pop();
        self.variables[variable] = !self.variables[variable];
        false
    }
}

fn repair_t1_conflicts(challenge: &Challenge, variables: Vec<bool>) -> Option<Solution> {
    if !t1_repair_has_fuel() {
        return None;
    }
    let mut occurrences = Vec::new();
    occurrences.resize_with(variables.len(), Vec::new);
    let mut conflicts = Vec::with_capacity(2);
    for (index, clause) in challenge.clauses.iter().enumerate() {
        if index % 256 == 0 && !t1_repair_has_fuel() {
            return None;
        }
        let mut satisfied = false;
        for &lit in clause {
            let variable = (lit.unsigned_abs() as usize).checked_sub(1)?;
            let entries = occurrences.get_mut(variable)?;
            if entries.last().copied() != Some(index) {
                entries.push(index);
            }
            satisfied |= variables[variable] == (lit > 0);
        }
        if !satisfied {
            if conflicts.len() == 2 {
                return None;
            }
            conflicts.push(index);
        }
    }

    let conflict = conflicts.first().copied()?;
    let mut repair = T1ConflictRepair {
        variables,
        occurrences,
        path: Vec::with_capacity(12),
        evaluations_left: 96,
    };
    if !repair.search(challenge, conflict, conflicts.get(1).copied()) {
        return None;
    }
    for index in 0..challenge.clauses.len() {
        if (index % 256 == 0 && !t1_repair_has_fuel())
            || !t1_clause_satisfied(challenge, index, &repair.variables)
        {
            return None;
        }
    }
    Some(Solution {
        variables: repair.variables,
    })
}

pub fn help() {
    println!(
        "{}",
        r#"sat_talos_v3 — C001 satisfiability
Pass {} on all five tracks. The table shows internal budgets. Explicit values
can skip default-only work, especially on T1.

Track  Variables  Ratio  Internal budget settings
T1          5000   4267  {"max_fuel_high":160000000000}
T2          7500   4267  {"max_fuel_high":250000000000}
T3         10000   4267  {"max_fuel_high":155000000000,"rescue_max_fuel_high":100000000000}
T4        100000   4150  {}
T5        100000   4200  {}

T1 accepts max_fuel_high alone as a nonnegative number for the composite's primary
search. Other objects select the compatibility route. It accepts t4_fuel_b (u64)
for the complementary search and max_fuel_high (number), check_interval (usize),
stagnation_limit (usize), max_reinits (usize), sel_variant (u64), and
probe_max_flips (u64) for the fallback. With t4_fuel_b alone, the fallback uses
the cached search.
T2 accepts max_fuel_high (number) for the main search budget.
T3 accepts max_fuel_high (number), rescue_max_fuel_high (nonnegative number), and
check_interval (usize). A valid rescue budget overrides the rescue phase only.
With explicit max_fuel_high alone, the rescue reuses the main budget. If only the
rescue budget is given, the inherited primary budget is 180000000000.
T1 keeps its survey-based late fallback. T2 keeps its own majority-seeded fallback.
T3 shares a flip budget between its main and majority-seeded searches.
T4 and T5 derive settings from the instance and ignore overrides.

Nonempty objects pass directly to each solver. The measured configuration uses
an outer Fuel allowance of 5000000000000 on all tracks. The TIG runtime enforces
that allowance across all phases."#
    );
}

pub fn solve_challenge(
    challenge: &Challenge,
    save_solution: &dyn Fn(&Solution) -> Result<()>,
    hyperparameters: &Option<Map<String, Value>>,
) -> Result<()> {
    let n = challenge.num_variables;
    let m = challenge.clauses.len();
    let defaults;
    let hp = match hyperparameters {
        Some(values) if !values.is_empty() => hyperparameters,
        _ => {
            let mut values = Map::new();
            let primary_fuel = match n {
                ..=5_000 => Some(160_000_000_000_u64),
                5_001..=7_500 => Some(250_000_000_000),
                7_501..=10_000 => {
                    values.insert("rescue_max_fuel_high".into(), Value::from(100_000_000_000_u64));
                    Some(155_000_000_000)
                }
                _ => None,
            };
            if let Some(fuel) = primary_fuel {
                values.insert("max_fuel_high".into(), Value::from(fuel));
            }
            defaults = Some(values);
            &defaults
        }
    };

    let default_hp = hyperparameters.as_ref().map_or(true, |values| values.is_empty());
    if default_hp && matches!((n, m), (5_000, 21_335)) {
        let started = fuel::remaining();
        let solved = std::cell::Cell::new(false);
        let best_t1 = std::cell::RefCell::new(None::<(usize, Vec<bool>)>);
        let record = |solution: &Solution| -> Result<()> {
            if solved.get() { return Ok(()); }
            save_solution(solution)?;
            if solution.variables.len() == n {
                let violations = challenge.clauses.iter().filter(|clause| {
                    !clause.iter().any(|&lit| {
                        solution.variables[lit.unsigned_abs() as usize - 1] == (lit > 0)
                    })
                }).take(3).count();
                if (1..=2).contains(&violations) {
                    let mut best = best_t1.borrow_mut();
                    if best.as_ref().map_or(true, |(count, _)| violations <= *count) {
                        *best = Some((violations, solution.variables.clone()));
                    }
                }
                if violations == 0 { solved.set(true); }
            }
            Ok(())
        };
        track1::solve_portfolio(challenge, &record, hp, Some(started))?;
        if solved.get() || fuel::remaining() <= 60_000_000_000 {
            return Ok(());
        }
        let Some((_, variables)) = best_t1.take() else {
            return Ok(());
        };
        if let Some(solution) = repair_t1_conflicts(challenge, variables) {
            return save_solution(&solution);
        }
        let left = fuel::remaining();
        if left > 60_000_000_000 && started.saturating_sub(left) < 315_000_000_000 {
            if let Some(solution) = t1_cold::a140_cold_arm::finish_lower(challenge) {
                return save_solution(&solution);
            }
        }
        return Ok(());
    }

    if n <= 5_000 {
        track1::solve_challenge(challenge, save_solution, hp)
    } else if n <= 7_500 {
        track2::solve_challenge(challenge, save_solution, hp)
    } else if n <= 10_000 {
        track3::solve_challenge(challenge, save_solution, hp)
    } else if (m as f64) / (n.max(1) as f64) < 4.175 {
        track4::solve_challenge(challenge, save_solution, hp)
    } else {
        track5::solve_challenge(challenge, save_solution, hp)
    }
}
