use super::Inst;
use rand::{rngs::SmallRng, Rng};

const TINY: f64 = 1e-15;
const FREE: u8 = 1;
const SATISFIED: u8 = 2;
const FALSIFIED: u8 = 3;

pub(super) struct Sp<'a> {
    lits: &'a [u32],
    live: Vec<u8>,
    off: Vec<u32>,
    occ: Vec<u32>,
    eta: Vec<f64>,
    prod: Vec<f64>,
    zc: Vec<u32>,
    converged: bool,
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
                if self.live[e0 + q] == SATISFIED {
                    r[q] = 0.0;
                } else if self.live[e0 + q] == FREE {
                    let (a, b) = self.ab(e0 + q);
                    let z = a + b - a * b;
                    r[q] = if z <= 0.0 { 0.0 } else { (1.0 - b) * a / z };
                }
            }
            let nw = [r[1] * r[2], r[0] * r[2], r[0] * r[1]];
            for q in 0..3 {
                if self.live[e0 + q] != 0 {
                    let d = self.set(e0 + q, nw[q]);
                    if d > dmax { dmax = d; }
                }
            }
        }
        dmax
    }

    pub(super) fn initial_score(&self, nv: usize) -> Option<f64> {
        if !self.converged { return None; }
        let mut s = 0.0;
        for c in 0..self.lits.len() / 3 {
            let mut tot = 1.0;
            let mut pu = 1.0;
            for q in 0..3 {
                let e = 3 * c + q;
                if self.live[e] == 0 { continue; }
                let (a, b) = self.ab(e);
                tot *= a + b - a * b;
                pu *= (1.0 - b) * a;
            }
            s += (tot - pu).max(1e-300).ln();
        }
        for v in 0..nv {
            let n = (self.off[2 * v + 2] - self.off[2 * v]) as f64;
            let pp = self.full(2 * v + 1);
            let pm = self.full(2 * v);
            s -= (n - 1.0) * (pp + pm - pp * pm).max(1e-300).ln();
        }
        let score = s / nv as f64;
        score.is_finite().then_some(score)
    }

    pub(super) fn preference(&self, variable: usize) -> f64 {
        let negative = self.full(2 * variable);
        let positive = self.full(2 * variable + 1);
        let normalizer = negative + positive - negative * positive;
        if normalizer > 0.0 {
            (negative - positive) / normalizer
        } else {
            0.0
        }
    }

    pub(super) fn opposition(&self, literal: u32) -> f64 {
        let a = self.full(literal as usize);
        let b = self.full((literal ^ 1) as usize);
        let z = a + b - a * b;
        if z > 0.0 { a * (1.0 - b) / z } else { 1.0 }
    }

    pub(super) fn revise(&mut self, values: &[Option<bool>], remaining: &mut usize) {
        for (&literal, state) in self.lits.iter().zip(&mut self.live) {
            *state = match values.get((literal >> 1) as usize) {
                Some(None) => FREE,
                Some(Some(value)) if *value == (literal & 1 == 1) => SATISFIED,
                Some(Some(_)) => FALSIFIED,
                None => 0,
            };
        }
        self.recompute();
        for _ in 0..(*remaining).min(32) {
            *remaining -= 1;
            if self.sweep() < 0.003 {
                break;
            }
        }
        self.recompute();
    }

    pub(super) fn condition(&mut self, values: &[Option<bool>]) {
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
        for _ in 0..24 {
            if self.sweep() < 0.01 {
                break;
            }
        }
        self.recompute();
    }
}

pub(super) fn survey<'a>(inst: &'a Inst, rng: &mut SmallRng) -> Sp<'a> {
    let lits = &inst.lits[..];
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
    let mut sp = Sp { converged: false, lits, live, off, occ, eta, prod: vec![1.0; nl], zc: vec![0; nl] };
    for it in 0..300 {
        if it % 16 == 0 { sp.recompute(); }
        if sp.sweep() < 0.01 {
            sp.converged = true;
            break;
        }
    }
    sp
}
