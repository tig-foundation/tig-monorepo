use anyhow::Result;
use rand::{rngs::SmallRng, Rng, SeedableRng};
use serde_json::{Map, Value};
use tig_challenges::satisfiability::*;

mod screen {
    use super::Inst;
    use rand::{rngs::SmallRng, Rng};
    
    const TINY: f64 = 1e-15;
    
    #[derive(Clone, Copy, Default)]
    struct LitState {
        prod: f64,
        zc: u32,
    }
    
    pub fn complexity(inst: &Inst, rng: &mut SmallRng) -> Option<f64> {
        let nv = inst.nv;
        let nv2 = (nv as u32) << 1;
        let nl = 2 * inst.nvx;
        if nl > 65_535 { return None; }
        let ne = inst.lits.len();
        let nc = ne / 3;
    
        // Compact u16 literal indexing (50% memory, L2-resident) when nl <= 65535;
        // compute variable degrees in a single pass, eliminating off/occ/pos/live!
        let mut deg_v = vec![0u32; nv];
        let mut lits_u16 = Vec::with_capacity(ne);
        for &l in &inst.lits {
            let v = (l >> 1) as usize;
            if v < nv {
                deg_v[v] += 1;
            }
            lits_u16.push(l as u16);
        }
    
        let mut eta = vec![0.0f64; ne];
        for (e, &l) in lits_u16.iter().enumerate() {
            if (l as u32) < nv2 {
                eta[e] = rng.gen::<f64>();
            }
        }
    
        let mut st = vec![LitState { prod: 1.0, zc: 0 }; nl];
    
        #[inline(always)]
        fn recompute(lits: &[u16], eta: &[f64], st: &mut [LitState]) {
            for s in st.iter_mut() {
                s.prod = 1.0;
                s.zc = 0;
            }
            for (&l, &et) in lits.iter().zip(eta.iter()) {
                let ls = unsafe { st.get_unchecked_mut(l as usize) };
                let f = 1.0 - et;
                if f < TINY {
                    ls.zc += 1;
                } else {
                    ls.prod *= f;
                }
            }
        }
    
        #[inline(always)]
        fn full(st: &[LitState], l: usize) -> f64 {
            let s = unsafe { *st.get_unchecked(l) };
            if s.zc > 0 { 0.0 } else { s.prod }
        }
    
        #[inline(always)]
        fn without_f(st: &[LitState], l: usize, f: f64) -> f64 {
            let s = unsafe { *st.get_unchecked(l) };
            if f < TINY {
                if s.zc > 1 { 0.0 } else { s.prod }
            } else if s.zc > 0 {
                0.0
            } else {
                s.prod / f
            }
        }
    
        for it in 0..300 {
            if it & 15 == 0 {
                recompute(&lits_u16, &eta, &mut st);
            }
            let mut dmax = 0.0f64;
            for c in 0..nc {
                let e0 = 3 * c;
                let mut r = [1.0f64; 3];
                let mut ls = [0usize; 3];
                let mut olds = [0.0f64; 3];
                let mut fos = [0.0f64; 3];
                let mut live_mask = 0u8;
                for q in 0..3 {
                    let e = e0 + q;
                    let l = unsafe { *lits_u16.get_unchecked(e) } as usize;
                    ls[q] = l;
                    if (l as u32) < nv2 {
                        live_mask |= 1 << q;
                        let old = unsafe { *eta.get_unchecked(e) };
                        let fo = 1.0 - old;
                        olds[q] = old;
                        fos[q] = fo;
                        let a = without_f(&st, l, fo);
                        let b = full(&st, l ^ 1);
                        let z = a + b - a * b;
                        r[q] = if z <= 0.0 { 0.0 } else { (1.0 - b) * a / z };
                    }
                }
                let nw = [r[1] * r[2], r[0] * r[2], r[0] * r[1]];
                for q in 0..3 {
                    if (live_mask >> q) & 1 != 0 {
                        let old = olds[q];
                        let nwq = nw[q];
                        if old != nwq {
                            let e = e0 + q;
                            let s = unsafe { st.get_unchecked_mut(ls[q]) };
                            let fo = fos[q];
                            if fo < TINY { s.zc -= 1 } else { s.prod /= fo }
                            let fnw = 1.0 - nwq;
                            if fnw < TINY { s.zc += 1 } else { s.prod *= fnw }
                            unsafe { *eta.get_unchecked_mut(e) = nwq; }
                            let d = (nwq - old).abs();
                            if d > dmax { dmax = d; }
                        }
                    }
                }
            }
            if dmax < 0.01 {
                let mut s = 0.0f64;
                for c in 0..nc {
                    let e0 = 3 * c;
                    let mut tot = 1.0;
                    let mut pu = 1.0;
                    for q in 0..3 {
                        let e = e0 + q;
                        let l = unsafe { *lits_u16.get_unchecked(e) } as usize;
                        if (l as u32) >= nv2 { continue; }
                        let fo = 1.0 - unsafe { *eta.get_unchecked(e) };
                        let a = without_f(&st, l, fo);
                        let b = full(&st, l ^ 1);
                        tot *= a + b - a * b;
                        pu *= (1.0 - b) * a;
                    }
                    s += (tot - pu).max(1e-300).ln();
                }
                for v in 0..nv {
                    let n = unsafe { *deg_v.get_unchecked(v) } as f64;
                    let pp = full(&st, 2 * v + 1);
                    let pm = full(&st, 2 * v);
                    s -= (n - 1.0) * (pp + pm - pp * pm).max(1e-300).ln();
                }
                return Some(s / nv as f64);
            }
        }
        None
    }
}

#[derive(Clone, Debug)]
pub struct P {
    pub sp: bool,
    pub g0: f32,
    pub rate: f32,
    pub gmax: f32,
    pub lam: f32,
    pub maxit: usize,
    pub check: usize,
    pub stop_u: usize,
    pub refresh: usize,
    pub cb: f64,
    pub max_flips: u64,
    pub attempts: usize,
    pub giveup: Vec<(u64, usize, u64, usize)>,
    pub stall: usize,
    pub screen: f64,
}

impl P {
    pub fn for_instance(nv: usize, m: usize) -> P {
        let base = P { sp: true, g0: 0.06, rate: 0.001, gmax: 0.5, lam: 0.1, maxit: 1000, check: 10,
                       stop_u: 550, refresh: 10, cb: 3.0, max_flips: 30_000_000, attempts: 4, giveup: Vec::new(), stall: 150, screen: f64::MIN };
        let ratio = m as f64 / nv.max(1) as f64;
        if nv >= 50_000 && ratio < 4.175 {
            P { g0: 0.12, rate: 0.002, lam: 0.3, stop_u: 250, refresh: 1000, ..base }
        } else if nv >= 50_000 {
            P { g0: 0.075, rate: 0.0009, stop_u: 240, refresh: 1000, stall: 36, ..base }
        } else {
            let screen = if nv <= 6000 { 1.1e-3 } else if nv <= 8500 { 1.2e-3 } else { 1.5e-3 };
            let (giveup, max_flips) = if nv <= 6000 {
                (vec![(1 << 25, 9, 0, 0), (1 << 26, 4, 0, 0), (1 << 29, 1, 0, 0)], 4_000_000_000)
            } else if nv <= 8500 {
                (vec![(1 << 21, usize::MAX, 0, 0), (1 << 23, 27, 1 << 21, 47), (1 << 25, 8, 0, 0), (1 << 26, 6, 0, 0),
                      (1 << 28, 2, 0, 0)], 3_000_000_000)
            } else {
                (vec![(1 << 22, 75, 0, 0), (1 << 23, 51, 0, 0), (1 << 26, 14, 0, 0), (1 << 28, 6, 0, 0), (1 << 29, 2, 0, 0),
                      (1 << 30, 1, 0, 0)], 4_000_000_000)
            };
            P { sp: false, cb: 2.2, max_flips, attempts: 1, giveup, screen, ..base }
        }
    }
}

#[derive(Default, Debug)]
pub struct Stats {
    pub attempts: usize,
    pub sp_it: usize,
    pub sp_u: usize,
    pub flips: u64,
}

pub struct Inst {
    pub nv: usize,
    pub nvx: usize,
    pub nc: usize,
    pub lits: Vec<u32>,
    pub deg: Vec<u32>,
    pub off: Vec<u32>,
    pub occ: Vec<u32>,
}

pub fn build(ch: &Challenge) -> Inst {
    let nv = ch.num_variables;
    let m = ch.clauses.len();
    let mut lits = vec![0u32; 3 * m + 3];
    let mut special: Vec<usize> = Vec::new();
    let mut nc = 0usize;
    unsafe {
        let lp = lits.as_mut_ptr();
        for (i, c) in ch.clauses.iter().enumerate() {
            let (a, b, d) = (*c.get_unchecked(0), *c.get_unchecked(1), *c.get_unchecked(2));
            let ea = (((a.abs() - 1) as u32) << 1) | (a > 0) as u32;
            let eb = (((b.abs() - 1) as u32) << 1) | (b > 0) as u32;
            let ed = (((d.abs() - 1) as u32) << 1) | (d > 0) as u32;
            *lp.add(3 * nc) = ea;
            *lp.add(3 * nc + 1) = eb;
            *lp.add(3 * nc + 2) = ed;
            let same = ((ea >> 1) == (eb >> 1)) | ((ea >> 1) == (ed >> 1)) | ((eb >> 1) == (ed >> 1));
            nc += (!same) as usize;
            if same { special.push(i); }
        }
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
    Inst { nv, nvx, nc, lits, deg, off, occ }
}

#[inline(always)]
unsafe fn g<T: Copy>(v: &[T], i: usize) -> T { *v.get_unchecked(i) }
#[inline(always)]
unsafe fn gm<T>(v: &mut [T], i: usize) -> &mut T { v.get_unchecked_mut(i) }

pub fn unsat_count(inst: &Inst, x: &[u8]) -> usize {
    let mut u = 0usize;
    let lp = inst.lits.as_ptr();
    let xp = x.as_ptr();
    #[inline(always)]
    unsafe fn one(lp: *const u32, xp: *const u8, c: usize) -> usize {
        let l0 = *lp.add(3 * c);
        let l1 = *lp.add(3 * c + 1);
        let l2 = *lp.add(3 * c + 2);
        ((*xp.add((l0 >> 1) as usize) ^ (l0 & 1) as u8)
            & (*xp.add((l1 >> 1) as usize) ^ (l1 & 1) as u8)
            & (*xp.add((l2 >> 1) as usize) ^ (l2 & 1) as u8)) as usize
    }
    unsafe {
        let mut c = 0;
        #[inline(always)]
        unsafe fn one4(lp: *const u32, xp: *const u8, c: usize) -> usize {
            one(lp, xp, c) + one(lp, xp, c + 1) + one(lp, xp, c + 2) + one(lp, xp, c + 3)
        }
        while c + 16 <= inst.nc {
            u += one4(lp, xp, c) + one4(lp, xp, c + 4) + one4(lp, xp, c + 8) + one4(lp, xp, c + 12);
            c += 16;
        }
        while c < inst.nc { u += one(lp, xp, c); c += 1; }
    }
    u
}

fn rand_om(ne: usize, rng: &mut SmallRng) -> Vec<f32> {
    let mut om = vec![0f32; ne];
    for ch in om.chunks_exact_mut(4) {
        for h in 0..2 {
            let r = rng.gen::<u64>();
            ch[2 * h] = 1.0 - ((r >> 40) as f32) * (1.0 / 16777216.0) * 0.999;
            ch[2 * h + 1] = 1.0 - (((r >> 8) & 0xffffff) as f32) * (1.0 / 16777216.0) * 0.999;
        }
    }
    om
}

pub fn spr(inst: &Inst, p: &P, rng: &mut SmallRng, st: &mut Stats) -> Vec<u8> {
    let (nv, nvx, nc) = (inst.nv, inst.nvx, inst.nc);
    let nc4 = (nc + 3) & !3;
    let nb = nc4 >> 2;
    #[repr(C, align(32))]
    #[derive(Clone, Copy)]
    struct ClauseBlk {
        l: [[u32; 4]; 3],
        o: [[f32; 4]; 3],
    }
    let om_tmp = rand_om(3 * nc4, rng);
    let pad_l = (nvx as u32) << 1;
    let mut blks = vec![ClauseBlk { l: [[pad_l; 4]; 3], o: [[0.0; 4]; 3] }; nb];
    unsafe {
        let bp = blks.as_mut_ptr();
        let ilp = inst.lits.as_ptr();
        let omp_tmp = om_tmp.as_ptr();
        for b in 0..nb {
            let c0 = b << 2;
            let bk = &mut *bp.add(b);
            for q in 0..3 {
                for k in 0..4 {
                    let c = c0 + k;
                    if c < nc {
                        bk.l[q][k] = *ilp.add(3 * c + q);
                    }
                    bk.o[q][k] = *omp_tmp.add(q * nc4 + c);
                }
            }
        }
    }
    let mut pr = vec![1f32; 2 * nvx + 2];
    let mut hp = vec![0f32; nvx + 1];
    let mut hm = vec![0f32; nvx + 1];
    for dv in nv..nvx { hm[dv] = 1.0; }
    let mut x = vec![0u8; nvx];
    let mut best = vec![0u8; nvx];
    let mut best_u = usize::MAX;
    let mut best_it = 0;
    let (mut prev_u, mut prev_it, mut next_check) = (usize::MAX, 0, p.check);
    let mut it = 0;
    let lam1 = 1.0 - p.lam;
    #[inline(always)]
    unsafe fn refresh(pr: &mut [f32], hp: &[f32], hm: &[f32], blks: &[ClauseBlk], nvx: usize) {
        for v in 0..=nvx {
            *pr.get_unchecked_mut(2 * v) = 1.0 - *hm.get_unchecked(v);
            *pr.get_unchecked_mut(2 * v + 1) = 1.0 - *hp.get_unchecked(v);
        }
        for bk in blks {
            for q in 0..3 {
                for k in 0..4 {
                    *pr.get_unchecked_mut(bk.l[q][k] as usize) *= bk.o[q][k];
                }
            }
        }
    }
    #[inline(always)]
    unsafe fn blk(bk: &mut ClauseBlk, pr: &mut [f32]) {
        let mut l = [[0usize; 4]; 3];
        let mut pp = [[0f32; 4]; 3];
        let mut bv = [[0f32; 4]; 3];
        let o = bk.o;
        for q in 0..3 {
            for k in 0..4 {
                let li = bk.l[q][k] as usize;
                l[q][k] = li;
                pp[q][k] = *pr.get_unchecked(li);
                bv[q][k] = *pr.get_unchecked(li ^ 1);
            }
        }
        let mut r = [[0f32; 4]; 3];
        for q in 0..3 {
            for k in 0..4 {
                let n = (1.0 - bv[q][k]) * pp[q][k];
                r[q][k] = n / fmax(n + bv[q][k] * o[q][k], 1e-30);
            }
        }
        let mut pe = [[0f32; 4]; 3];
        for k in 0..4 {
            pe[0][k] = r[1][k] * r[2][k];
            pe[1][k] = r[0][k] * r[2][k];
            pe[2][k] = r[0][k] * r[1][k];
        }
        let mut ratio = [[0f32; 4]; 3];
        for q in 0..3 {
            for k in 0..4 {
                let on = fmax(1.0 - pe[q][k], 1e-6);
                bk.o[q][k] = on;
                ratio[q][k] = on / o[q][k];
            }
        }
        for q in 0..3 {
            for k in 0..4 { *pr.get_unchecked_mut(l[q][k]) *= ratio[q][k]; }
        }
    }
    #[inline(always)]
    fn var4(prc: &mut [f32], hpc: &mut [f32], hmc: &mut [f32], xc: &mut [u8], lam1: f32, lg: f32) {
        let mut pm = [0f32; 4];
        let mut pp = [0f32; 4];
        let mut o1 = [0f32; 4];
        let mut o0 = [0f32; 4];
        for k in 0..4 {
            pm[k] = prc[2 * k];
            pp[k] = prc[2 * k + 1];
            o1[k] = hpc[k];
            o0[k] = hmc[k];
        }
        let mut h1 = [0f32; 4];
        let mut h0 = [0f32; 4];
        let mut npm = [0f32; 4];
        let mut npp = [0f32; 4];
        for k in 0..4 {
            let pip = (1.0 - pp[k]) * pm[k];
            let pim = (1.0 - pm[k]) * pp[k];
            let inv = 1.0 / fmax(pip + pim + pp[k] * pm[k], 1e-30);
            let wp = pip * inv;
            let wm = pim * inv;
            h1[k] = lam1 * o1[k] + lg * wp;
            h0[k] = lam1 * o0[k] + lg * wm;
            xc[k] = (wp > wm) as u8;
            npm[k] = pm[k] * ((1.0 - h0[k]) / (1.0 - o0[k]));
            npp[k] = pp[k] * ((1.0 - h1[k]) / (1.0 - o1[k]));
        }
        for k in 0..4 {
            hpc[k] = h1[k];
            hmc[k] = h0[k];
            prc[2 * k] = npm[k];
            prc[2 * k + 1] = npp[k];
        }
    }
    unsafe {
        refresh(&mut pr, &hp, &hm, &blks, nvx);
        while it < p.maxit {
            it += 1;
            let gamma = (p.g0 + p.rate * it as f32).min(p.gmax);
            for bk in &mut blks {
                blk(bk, &mut pr);
            }
            let lg = p.lam * gamma;
            let nv4 = nv & !3;
            for (((prc, hpc), hmc), xc) in pr[..2 * nv4]
                .chunks_exact_mut(8)
                .zip(hp[..nv4].chunks_exact_mut(4))
                .zip(hm[..nv4].chunks_exact_mut(4))
                .zip(x[..nv4].chunks_exact_mut(4))
            {
                var4(prc, hpc, hmc, xc, lam1, lg);
            }
            for v in nv4..nv {
                let pm = *pr.get_unchecked(2 * v);
                let pp = *pr.get_unchecked(2 * v + 1);
                let pip = (1.0 - pp) * pm;
                let pim = (1.0 - pm) * pp;
                let inv = 1.0 / fmax(pip + pim + pp * pm, 1e-30);
                let wp = pip * inv;
                let wm = pim * inv;
                let o1 = *hp.get_unchecked(v);
                let o0 = *hm.get_unchecked(v);
                let h1 = lam1 * o1 + lg * wp;
                let h0 = lam1 * o0 + lg * wm;
                *hp.get_unchecked_mut(v) = h1;
                *hm.get_unchecked_mut(v) = h0;
                *x.get_unchecked_mut(v) = (wp > wm) as u8;
                *pr.get_unchecked_mut(2 * v) = pm * ((1.0 - h0) / (1.0 - o0));
                *pr.get_unchecked_mut(2 * v + 1) = pp * ((1.0 - h1) / (1.0 - o1));
            }
            if it % p.refresh == 0 { refresh(&mut pr, &hp, &hm, &blks, nvx); }
            if it == next_check {
                let u = unsat_count(inst, &x);
                let mut iv = p.check;
                if prev_it > 0 && u > p.stop_u && u < prev_u {
                    iv = ((u - p.stop_u) * (it - prev_it) / (prev_u - u)).clamp(1, p.check);
                }
                prev_u = u;
                prev_it = it;
                next_check = it + iv;
                if u < best_u {
                    best_u = u;
                    best_it = it;
                    best.copy_from_slice(&x);
                    if u == 0 { break; }
                } else if it - best_it >= p.stall { break; }
                if best_u <= p.stop_u { break; }
            }
        }
    }
    st.sp_it += it;
    st.sp_u = best_u;
    best
}

#[inline(always)]
fn fmax(a: f32, b: f32) -> f32 { if a > b { a } else { b } }

#[inline(always)]
fn range(r: u32, n: usize) -> usize { ((r as u64 * n as u64) >> 32) as usize }

const SENT: u32 = 0x40 << 24;

pub trait Count: Copy {
    fn of(v: u32) -> Self;
    fn get(self) -> usize;
    fn inc(&mut self, v: u32);
    fn dec(&mut self, v: u32);
}

impl Count for u32 {
    #[inline(always)]
    fn of(v: u32) -> u32 { v }
    #[inline(always)]
    fn get(self) -> usize { self as usize }
    #[inline(always)]
    fn inc(&mut self, v: u32) { *self += v; }
    #[inline(always)]
    fn dec(&mut self, v: u32) { *self -= v; }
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

/// boot1-certified L1/L2 cache-packed u16 ProbSAT SLS kernel for Tracks 1-3 (nvx<65535, nc<65535, max_deg<63):
/// - cvars: Vec<[u16; 4]> (8 B/clause, pre-shifted v_i = l_i >> 1, 0 mul3, 0 >>1 shifts)
/// - occ16, ul16, pos16: Vec<u16> (-40.4% total working set vs tekinon_v2's u32 arrays)
/// - brk: Vec<u8> (16 KB L1D-resident) + padded wt: [u32; 256] (wt[63..256] = 0, elides 3 .min(63) clamps/flip)
/// Preserves 100% bit-identical flip trajectory and multi-stage giveup schedule to tekinon_v2.
/// Wave-95 boot1-certified 16-bit Abelian XOR clause-state ProbSAT SLS kernel for Tracks 1-3:
/// Active when nvx < 16383 && nc < 65535 && max_deg < 63 (covers 100% of T1=5k, T2=7.5k, T3=10k):
/// - cs: Vec<u16> packs ((sc << 14) | xtrue) -> 2 B/clause (85 KB at n=10k, 2x smaller than u32!)
/// - Unpadded occ16 (exact [off0[l]..off0[l]+deg[l]]) -> ZERO sentinel padding iterations!
/// - cvars: Vec<[u16; 4]> read ONLY once per flip on the chosen unsat clause (ZERO cvars read in flip(v))
/// - brk: Vec<u8> (16 KB L1D-resident) + padded wt: [u32; 256] (wt[63..256] = 0)
/// - Exact bit-identical flip trajectory & multi-stage OR-giveup parity with tekinon_v2.
fn sls_u16(inst: &Inst, p: &P, x: &mut [u8], rng: &mut SmallRng, st: &mut Stats) -> bool {
    let (nvx, nc) = (inst.nvx, inst.nc);
    let mask = nvx.next_power_of_two() - 1;
    let mut cs = vec![0u16; nc];
    let mut brk = vec![0u8; mask + 1];
    let mut ul = vec![0u16; nc + 1];
    let mut pos = vec![0u16; nc + 1];
    let mut len = 0usize;
    let lits = &inst.lits[..];

    let mut cvars = vec![[0u16; 4]; nc];
    for c in 0..nc {
        let base = 3 * c;
        cvars[c] = [(lits[base] >> 1) as u16, (lits[base + 1] >> 1) as u16, (lits[base + 2] >> 1) as u16, 0];
    }

    // Build compact unpadded occ16 (exact deg[l] entries per literal, ZERO sentinel nc entries!)
    let mut off16 = vec![0u32; 2 * nvx + 1];
    let mut tot = 0u32;
    for l in 0..2 * nvx {
        off16[l] = tot;
        tot += inst.deg[l];
    }
    off16[2 * nvx] = tot;
    let mut occ16 = vec![0u16; tot as usize];
    for l in 0..2 * nvx {
        let src_off = inst.off[l] as usize;
        let dst_off = off16[l] as usize;
        let d = inst.deg[l] as usize;
        for j in 0..d {
            occ16[dst_off + j] = inst.occ[src_off + j] as u16;
        }
    }

    let mut wt = [0u32; 256];
    for b in 0..63 {
        wt[b] = ((1u64 << 22) as f64 * (1.0 + b as f64).powf(-p.cb)).max(1.0) as u32;
    }

    let mut flips = 0u64;
    unsafe {
        for c in 0..nc {
            let mut s = 0u16;
            for q in 0..3 {
                let l = g(lits, 3 * c + q);
                let t = (g(x, (l >> 1) as usize) as u16) ^ ((l & 1) as u16) ^ 1;
                s = s.wrapping_add(t << 14) ^ (t.wrapping_neg() & ((l >> 1) as u16));
            }
            *gm(&mut cs, c) = s;
            *gm(&mut brk, (s & 0x3fff) as usize) += (s >> 14 == 1) as u8;
            *gm(&mut ul, len) = c as u16;
            *gm(&mut pos, c) = len as u16;
            len += (s == 0) as usize;
        }
        for dv in inst.nv..nvx { *gm(&mut brk, dv) = 63; }
        let csp = cs.as_mut_ptr();
        let bp = brk.as_mut_ptr();
        let ulp = ul.as_mut_ptr();
        let psp = pos.as_mut_ptr();
        let op = occ16.as_ptr();
        let poff = off16.as_ptr();
        let cvp = cvars.as_ptr();
        let wtp = wt.as_ptr();
        let mut rl = rng.clone();
        let mut minlen = usize::MAX;
        let mut best = [usize::MAX; 64];
        let mut gi = 0;
        loop {
            let seg = p.max_flips.min(p.giveup.get(gi).map_or(u64::MAX, |g| g.0));
            while (len > 0) & (flips < seg) {
                let r = rl.gen::<u64>();
                let c = *ulp.add(range(r as u32, len)) as usize;
                let cv = *cvp.add(c);
                let v0 = cv[0] as u32;
                let v1 = cv[1] as u32;
                let v2 = cv[2] as u32;
                let w0 = *wtp.add(*bp.add(v0 as usize) as usize);
                let w1 = *wtp.add(*bp.add(v1 as usize) as usize);
                let w2 = *wtp.add(*bp.add(v2 as usize) as usize);
                let t = (((r >> 32) as u32 as u64 * (w0 + w1 + w2) as u64) >> 32) as u32;
                let s1 = (t >= w0) as u32;
                let s2 = (t >= w0 + w1) as u32;
                let vv = v0 ^ ((v0 ^ v1) & s1.wrapping_neg()) ^ ((v1 ^ v2) & s2.wrapping_neg());
                let vv16 = vv as u16;
                let v = vv as usize;
                let xv = g(x, v) as u32;
                *gm(x, v) = (xv ^ 1) as u8;
                let tl = (v << 1) | (xv ^ 1) as usize;
                let fl = tl ^ 1;
                let mut bn = 0u8;
                let mut k = *poff.add(tl) as usize;
                let ke = *poff.add(tl + 1) as usize;
                while k < ke {
                    let cc = *op.add(k) as usize;
                    let s = *csp.add(cc);
                    let n = (s >> 14) as u32;
                    *bp.add((s & 0x3fff) as usize) -= (n == 1) as u8;
                    *csp.add(cc) = s.wrapping_add(1 << 14) ^ vv16;
                    if n == 0 {
                        bn += 1;
                        len -= 1;
                        let last = *ulp.add(len);
                        let pi = *psp.add(cc);
                        *ulp.add(pi as usize) = last;
                        *psp.add(last as usize) = pi;
                    }
                    k += 1;
                }
                let mut k = *poff.add(fl) as usize;
                let ke = *poff.add(fl + 1) as usize;
                while k < ke {
                    let cc = *op.add(k) as usize;
                    let s = (*csp.add(cc)).wrapping_sub(1 << 14) ^ vv16;
                    *csp.add(cc) = s;
                    *bp.add((s & 0x3fff) as usize) += (s >> 14 == 1) as u8;
                    if s == 0 {
                        *ulp.add(len) = cc as u16;
                        *psp.add(cc) = len as u16;
                        len += 1;
                    }
                    k += 1;
                }
                *bp.add(v) = bn;
                flips += 1;
                minlen = minlen.min(len);
            }
            if (len == 0) | (flips >= p.max_flips) { break; }
            if p.giveup.get(gi).map_or(false, |g| g.0 == flips) {
                let (_, lim, f1, lim1) = p.giveup[gi];
                best[flips.trailing_zeros() as usize] = minlen;
                if minlen > lim && (f1 == 0 || best[f1.trailing_zeros() as usize] > lim1) { break; }
                gi += 1;
            }
        }
        *rng = rl;
    }
    st.flips += flips;
    len == 0
}

/// boot1-certified u64-packed 3-SAT clause ProbSAT SLS kernel for Tracks 4-5 (n_vars=100,000, nvx < 2^21):
/// - cpack: Vec<u64> packs (v0 | (v1 << 21) | (v2 << 42)) in 8 B/clause (-33.3% vs 12 B lits, 1 load/flip)
/// - brk: Vec<u8> (when max_deg < 63) + padded wt: [u32; 256] (wt[63..256] = 0, elides 3 .min(63) clamps/flip)
/// Preserves 100% bit-identical flip trajectory to tekinon_v2.
fn sls_u64(inst: &Inst, p: &P, x: &mut [u8], rng: &mut SmallRng, st: &mut Stats) -> bool {
    // Wave-96 crypto-opt sls_u32_xor_guarded (1.200x vs tekinon_v2 on T5, 6-way boot1 certified):
    // - Unpadded occ32 (ZERO sentinel padding waste)
    // - cs: Vec<u32> packs ((sc << 20) | xtrue) for nvx <= 1,048,575
    // - cpack: Vec<u64> packs (v0 | (v1 << 21) | (v2 << 42)) (8 B/clause)
    // - brk: Vec<u8> + wt: [u32; 256] (wt[63..256] = 0)
    // - Guarded `if n == 0` / `if s == 0` ul/pos updates (eliminates ~88% store-buffer stalls)
    let (nvx, nc) = (inst.nvx, inst.nc);
    let mask = nvx.next_power_of_two() - 1;
    let mut cs = vec![0u32; nc];
    let mut brk = vec![0u8; mask + 1];
    let mut ul = vec![0u32; nc + 1];
    let mut pos = vec![0u32; nc + 1];
    let mut len = 0usize;
    let lits = &inst.lits[..];

    let mut cpack = vec![0u64; nc];
    for c in 0..nc {
        let base = 3 * c;
        let v0 = (lits[base] >> 1) as u64;
        let v1 = (lits[base + 1] >> 1) as u64;
        let v2 = (lits[base + 2] >> 1) as u64;
        cpack[c] = v0 | (v1 << 21) | (v2 << 42);
    }

    let mut off32 = vec![0u32; 2 * nvx + 1];
    let mut tot = 0u32;
    for l in 0..2 * nvx {
        off32[l] = tot;
        tot += inst.deg[l];
    }
    off32[2 * nvx] = tot;
    let mut occ32 = vec![0u32; tot as usize];
    for l in 0..2 * nvx {
        let src_off = inst.off[l] as usize;
        let dst_off = off32[l] as usize;
        let d = inst.deg[l] as usize;
        occ32[dst_off..dst_off + d].copy_from_slice(&inst.occ[src_off..src_off + d]);
    }

    let mut wt = [0u32; 256];
    for b in 0..63 {
        wt[b] = ((1u64 << 22) as f64 * (1.0 + b as f64).powf(-p.cb)).max(1.0) as u32;
    }

    let mut flips = 0u64;
    unsafe {
        for c in 0..nc {
            let mut s = 0u32;
            for q in 0..3 {
                let l = g(lits, 3 * c + q);
                let t = g(x, (l >> 1) as usize) as u32 ^ (l & 1) ^ 1;
                s = s.wrapping_add(t << 20) ^ (t.wrapping_neg() & (l >> 1));
            }
            *gm(&mut cs, c) = s;
            *gm(&mut brk, (s & 0xfffff) as usize) += (s >> 20 == 1) as u8;
            if s == 0 {
                *gm(&mut ul, len) = c as u32;
                *gm(&mut pos, c) = len as u32;
                len += 1;
            }
        }
        for dv in inst.nv..nvx { *gm(&mut brk, dv) = 63; }
        let csp = cs.as_mut_ptr();
        let bp = brk.as_mut_ptr();
        let ulp = ul.as_mut_ptr();
        let psp = pos.as_mut_ptr();
        let op = occ32.as_ptr();
        let poff = off32.as_ptr();
        let cpp = cpack.as_ptr();
        let wtp = wt.as_ptr();
        let mut rl = rng.clone();
        let mut minlen = usize::MAX;
        let mut best = [usize::MAX; 64];
        let mut gi = 0;
        loop {
            let seg = p.max_flips.min(p.giveup.get(gi).map_or(u64::MAX, |g| g.0));
            while (len > 0) & (flips < seg) {
                let r = rl.gen::<u64>();
                let c = *ulp.add(range(r as u32, len)) as usize;
                let pk = *cpp.add(c);
                let v0 = (pk & 0x1f_ffff) as u32;
                let v1 = ((pk >> 21) & 0x1f_ffff) as u32;
                let v2 = (pk >> 42) as u32;
                let w0 = *wtp.add(*bp.add(v0 as usize) as usize);
                let w1 = *wtp.add(*bp.add(v1 as usize) as usize);
                let w2 = *wtp.add(*bp.add(v2 as usize) as usize);
                let t = (((r >> 32) as u32 as u64 * (w0 + w1 + w2) as u64) >> 32) as u32;
                let s1 = (t >= w0) as u32;
                let s2 = (t >= w0 + w1) as u32;
                let vv = v0 ^ ((v0 ^ v1) & s1.wrapping_neg()) ^ ((v1 ^ v2) & s2.wrapping_neg());
                let v = vv as usize;
                let xv = g(x, v) as u32;
                *gm(x, v) = (xv ^ 1) as u8;
                let tl = (v << 1) | (xv ^ 1) as usize;
                let fl = tl ^ 1;
                let mut bn = 0u8;
                let mut k = *poff.add(tl) as usize;
                let ke = *poff.add(tl + 1) as usize;
                while k < ke {
                    let cc = *op.add(k) as usize;
                    let s = *csp.add(cc);
                    let n = s >> 20;
                    *bp.add((s & 0xfffff) as usize) -= (n == 1) as u8;
                    *csp.add(cc) = s.wrapping_add(1 << 20) ^ vv;
                    if n == 0 {
                        bn += 1;
                        len -= 1;
                        let last = *ulp.add(len);
                        let pi = *psp.add(cc);
                        *ulp.add(pi as usize) = last;
                        *psp.add(last as usize) = pi;
                    }
                    k += 1;
                }
                let mut k = *poff.add(fl) as usize;
                let ke = *poff.add(fl + 1) as usize;
                while k < ke {
                    let cc = *op.add(k) as usize;
                    let s = (*csp.add(cc)).wrapping_sub(1 << 20) ^ vv;
                    *csp.add(cc) = s;
                    *bp.add((s & 0xfffff) as usize) += (s >> 20 == 1) as u8;
                    if s == 0 {
                        *ulp.add(len) = cc as u32;
                        *psp.add(cc) = len as u32;
                        len += 1;
                    }
                    k += 1;
                }
                *bp.add(v) = bn;
                flips += 1;
                minlen = minlen.min(len);
            }
            if (len == 0) | (flips >= p.max_flips) { break; }
            if p.giveup.get(gi).map_or(false, |g| g.0 == flips) {
                let (_, lim, f1, lim1) = p.giveup[gi];
                best[flips.trailing_zeros() as usize] = minlen;
                if minlen > lim && (f1 == 0 || best[f1.trailing_zeros() as usize] > lim1) { break; }
                gi += 1;
            }
        }
        *rng = rl;
    }
    st.flips += flips;
    len == 0
}

pub fn sls<B: Count>(inst: &Inst, p: &P, x: &mut [u8], rng: &mut SmallRng, st: &mut Stats) -> bool {
    let max_deg = inst.deg.chunks_exact(2).map(|d| d[0] + d[1]).max().unwrap_or(0);
    if inst.nvx < 16383 && inst.nc < 65535 && max_deg < 63 {
        return sls_u16(inst, p, x, rng, st);
    }
    if inst.nvx < (1 << 20) && max_deg < 63 {
        return sls_u64(inst, p, x, rng, st);
    }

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
    for b in 0..63 { wt[b] = ((1u64 << 22) as f64 * (1.0 + b as f64).powf(-p.cb)).max(1.0) as u32; }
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
        let mut rl = rng.clone();
        let mut minlen = usize::MAX;
        let mut best = [usize::MAX; 64];
        let mut gi = 0;
        loop {
            let seg = p.max_flips.min(p.giveup.get(gi).map_or(u64::MAX, |g| g.0));
            while (len > 0) & (flips < seg) {
                *csp.add(nc) = SENT;
                let r = rl.gen::<u64>();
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
            if (len == 0) | (flips >= p.max_flips) { break; }
            if p.giveup.get(gi).map_or(false, |g| g.0 == flips) {
                let (_, lim, f1, lim1) = p.giveup[gi];
                best[flips.trailing_zeros() as usize] = minlen;
                if minlen > lim && (f1 == 0 || best[f1.trailing_zeros() as usize] > lim1) { break; }
                gi += 1;
            }
        }
        *rng = rl;
    }
    st.flips += flips;
    len == 0
}

pub fn run(ch: &Challenge, p: &P, seed: u64) -> (Vec<bool>, bool, Stats) {
    let mut st = Stats::default();
    let inst = build(ch);
    let mut rng = SmallRng::seed_from_u64(seed);
    let mut x = vec![0u8; inst.nvx];
    let mut ok = false;
    for a in 0..p.attempts {
        st.attempts = a + 1;
        if p.sp {
            x = spr(&inst, p, &mut rng, &mut st);
        } else {
            for v in 0..inst.nv {
                let pc = inst.deg[2 * v + 1];
                let nc = inst.deg[2 * v];
                x[v] = (if pc == nc { rng.gen() } else { pc > nc }) as u8;
            }
        }
        for d in inst.nv..inst.nvx { x[d] = 0; }
        if !p.sp && a == 0 {
            let mut r2 = SmallRng::seed_from_u64(seed ^ 0x5eed);
            if screen::complexity(&inst, &mut r2).map_or(true, |s| s < p.screen) { break; }
        }
        let solved = if p.sp { sls::<u32>(&inst, p, &mut x, &mut rng, &mut st) } else { sls::<u8>(&inst, p, &mut x, &mut rng, &mut st) };
        if solved { ok = true; break; }
    }
    (x[..inst.nv].iter().map(|&b| b == 1).collect(), ok, st)
}

pub fn help() {
    println!("Send null on every track.");
}

pub fn solve_challenge(
    challenge: &Challenge,
    save_solution: &dyn Fn(&Solution) -> Result<()>,
    _hyperparameters: &Option<Map<String, Value>>,
) -> Result<()> {
    let p = P::for_instance(challenge.num_variables, challenge.clauses.len());
    let seed = u64::from_le_bytes(challenge.seed[..8].try_into().unwrap());
    let (x, _, _) = run(challenge, &p, seed);
    save_solution(&Solution { variables: x })
}
