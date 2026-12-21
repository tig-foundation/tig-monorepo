// sat_lumen_walk: c001 (random 3-SAT) solver.
//
// n_vars = 100000 tracks: reinforced survey propagation (SPr) brings the assignment close to a solution, then a
// break-only probSAT walk finishes it. The two are interleaved in stages: SP stops early (loose unsat target), the walk
// gets a flip budget, and if it fails SP resumes from where it stopped towards a tighter target. The walk's flip
// weights are damped on variables SP is confident about. During SP, variables whose bias has saturated are frozen and
// the clauses they satisfy are compacted out of the sweep (the walk still works on the whole formula).
// n_vars <= 10000 (ratio 4.267) tracks: a four-sweep SP screen (Bethe complexity) gives up the instances that are not
// worth their cost; the others go through a per-track, per-line preset of reinforced-SP arms that hand over to short
// probSAT walks whose flip weights are damped on the variables the SP state they start from is confident about. A
// long walk with a give-up table can be added through hyperparameters. See the block above `Stage`.
//
// Written for TIG's fuel instrumentation: every executed LLVM basic block pays a thread-local fuel add and a
// signature xor, so hot loops use raw pointers (no bounds-check blocks), are branch-free and unrolled.
use anyhow::Result;
use rand::{rngs::SmallRng, Rng, SeedableRng};
use serde_json::{Map, Value};
use tig_challenges::satisfiability::*;

pub const DIAG: bool = false;

// 12 straight-line copies of a block (j = 0..12)
macro_rules! unroll {
    ($j:ident, $body:block) => {
        unroll!(@ $j, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], $body)
    };
    (@ $j:ident, [$($k:expr),*], $body:block) => {
        $( { let $j: usize = $k; $body } )*
    };
}

// `for i in 0..n` run in straight-line groups of four: one basic block (one fuel/signature update) per group
macro_rules! for4 {
    ($i:ident, $n:expr, $body:block) => {{
        let n_: usize = $n;
        let mut $i: usize = 0;
        while $i + 4 <= n_ {
            $body
            $i += 1;
            $body
            $i += 1;
            $body
            $i += 1;
            $body
            $i += 1;
        }
        while $i < n_ {
            $body
            $i += 1;
        }
    }};
}

#[derive(Clone, Debug)]
pub struct Params {
    pub sp: bool,
    pub g0: f32,
    pub grate: f32,
    pub gmax: f32,
    pub lam: f32,
    pub sp_maxit: usize,
    pub sp_check: usize,
    pub sp_stall: usize,
    // stages: SP until best unsat <= u_k, then probSAT for f_k flips (k = 1..3); then probSAT for max_flips
    pub u1: usize,
    pub f1: u64,
    pub u2: usize,
    pub f2: u64,
    pub u3: usize,
    pub f3: u64,
    pub cb: f64,
    pub eps: f64,
    pub max_flips: u64,
    pub cbf: f64,
    pub beta: f64,
    pub beta_flips: u64,
    pub sortc: usize,
    pub oms: f32,
    // > 0: every survey starts at 1 - c0 instead of a random value in 1 - [0, oms)
    pub c0: f32,
    // 1: one-division survey update (sp_block3)
    pub div3: usize,
    // freezing (fz_th > 0): from sweep fz_start on, every fz_every sweeps, variables with |bias| >= fz_th are fixed
    // and the clauses they satisfy leave the sweep
    pub fz_th: f32,
    pub fz_start: usize,
    pub fz_every: usize,
}

impl Params {
    pub fn for_track(nv: usize, nc: usize) -> Params {
        let ratio = nc as f64 / nv.max(1) as f64;
        let base = Params {
            sp: false, g0: 0.1, grate: 0.002, gmax: 0.5, lam: 0.3, sp_maxit: 1000, sp_check: 10, sp_stall: 60,
            u1: 250, f1: 2_000_000_000, u2: 0, f2: 0, u3: 0, f3: 0,
            cb: 2.38, eps: 1.0, max_flips: 2_000_000_000, cbf: 3.0, beta: 2.0, beta_flips: 2_000_000, sortc: 1, oms: 0.999, c0: 0.0,
            div3: (nv >= 50_000) as usize,
            fz_th: 0.0, fz_start: 8, fz_every: 4,
        };
        if nv >= 50_000 {
            if ratio < 4.175 {
                Params { sp: true, g0: 0.15, lam: 0.6, oms: 0.6, fz_th: 0.995, u1: 200, beta: 1.5, ..base }
            } else {
                Params {
                    sp: true, g0: 0.07, grate: 0.0008, lam: 0.22, oms: 0.6, sp_stall: 40, u1: 250, f1: 1_000_000, u2: 200,
                    f2: 2_000_000, u3: 120, f3: 2_000_000_000, fz_th: 0.995, cbf: 3.8, beta: 1.5, ..base
                }
            }
        } else {
            // ratio 4.267 tracks: settings of the reinforced-SP arm (slow reinforcement)
            Params {
                sp: false, max_flips: 50_000_000, cb: 2.2, beta: 0.0, g0: 0.0, grate: 0.00005, lam: 0.2, oms: 0.6,
                sp_stall: 600, sp_maxit: 10000, ..base
            }
        }
    }

    pub fn apply(&mut self, hp: &Map<String, Value>) {
        macro_rules! f {
            ($k:ident, $t:ty) => {
                if let Some(v) = hp.get(stringify!($k)) {
                    if let Some(x) = v.as_f64() {
                        self.$k = x as $t;
                    }
                }
            };
        }
        if let Some(v) = hp.get("sp") {
            if let Some(b) = v.as_bool() {
                self.sp = b;
            }
        }
        f!(g0, f32); f!(grate, f32); f!(gmax, f32); f!(lam, f32);
        f!(sp_maxit, usize); f!(sp_check, usize); f!(sp_stall, usize);
        f!(u1, usize); f!(f1, u64); f!(u2, usize); f!(f2, u64); f!(u3, usize); f!(f3, u64);
        f!(cb, f64); f!(eps, f64); f!(max_flips, u64); f!(cbf, f64); f!(beta, f64); f!(beta_flips, u64); f!(sortc, usize); f!(oms, f32); f!(c0, f32);
        f!(div3, usize);
        f!(fz_th, f32); f!(fz_start, usize); f!(fz_every, usize);
    }
}

#[derive(Default, Debug, Clone)]
pub struct Stats {
    pub sp_it: usize,
    pub sp_u: usize,
    pub flips: u64,
    pub stage: usize,
    pub n_chk: usize,
    pub t_build: f64,
    pub t_sp: f64,
    pub t_sls: f64,
    pub t_cl: f64,
    pub s0: f64,
    pub conv: bool,
    pub sp_tot: usize,
    pub stage_nf: usize,
    pub minlen: usize,
    pub hist: String,
    pub sp_blk: u64,
    pub sp_nfz: usize,
}

#[inline(always)]
fn now() -> Option<std::time::Instant> {
    if DIAG { Some(std::time::Instant::now()) } else { None }
}
#[inline(always)]
fn since(t: Option<std::time::Instant>) -> f64 {
    t.map_or(0.0, |t| t.elapsed().as_secs_f64())
}

// ---------------------------------------------------------------------------------------------------------------
// ln / exp / pow from +, -, *, / only: bit-identical on every IEEE-754 host (no libm on any decision path)
pub fn ln_det(x: f64) -> f64 {
    if !(x > 0.0) {
        return -700.0;
    }
    let bits = x.to_bits();
    let mut e = ((bits >> 52) & 0x7ff) as i64 - 1023;
    let mut m = f64::from_bits((bits & 0x000f_ffff_ffff_ffff) | 0x3ff0_0000_0000_0000);
    if e == -1023 {
        return -700.0; // subnormal: treated as zero
    }
    if m > 1.4142135623730951 {
        m *= 0.5;
        e += 1;
    }
    let t = (m - 1.0) / (m + 1.0);
    let t2 = t * t;
    let mut s = 0.0;
    macro_rules! horner {
        ($($k:expr),*) => { $( s = s * t2 + 2.0 / $k; )* };
    }
    horner!(27.0, 25.0, 23.0, 21.0, 19.0, 17.0, 15.0, 13.0, 11.0, 9.0, 7.0, 5.0, 3.0, 1.0);
    e as f64 * 0.6931471805599453 + t * s
}

pub fn exp_det(t: f64) -> f64 {
    if t < -700.0 {
        return 0.0;
    }
    if t > 700.0 {
        return f64::MAX;
    }
    let kf = t * 1.4426950408889634;
    let k = if kf >= 0.0 { (kf + 0.5) as i64 } else { -((0.5 - kf) as i64) };
    let r = (t - k as f64 * 0.693147180369123816490) - k as f64 * 1.90821492927058770002e-10;
    let mut s = 1.0;
    macro_rules! horner {
        ($($i:expr),*) => { $( s = 1.0 + s * r / $i; )* };
    }
    horner!(17.0, 16.0, 15.0, 14.0, 13.0, 12.0, 11.0, 10.0, 9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0);
    s * f64::from_bits(((1023 + k) as u64) << 52)
}

pub fn pow_det(x: f64, y: f64) -> f64 {
    if y == 0.0 {
        return 1.0;
    }
    exp_det(y * ln_det(x))
}

// Instance: every clause has exactly 3 literals (lit = 2*var + positive). Clauses with a repeated variable are
// shortened and padded with fresh dummy variables that stay false (never satisfy, never flipped). Tautologies are
// dropped. occ[off[l]..off[l+1]] lists the clauses containing literal l, padded to a multiple of 4 with the
// sentinel clause id nc.
pub struct Inst {
    pub nv: usize,
    pub nvx: usize,
    pub nc: usize,
    pub lits: Vec<u32>,
    pub off: Vec<u32>,
    pub occ: Vec<u32>,
    pub deg: Vec<u32>,
}

#[inline(always)]
fn enc(x: i32) -> u32 {
    ((x.unsigned_abs().wrapping_sub(1)) << 1) | (x > 0) as u32
}

static PAD3: [i32; 3] = [1, 1, 1];

// one clause of the first pass (straight-line): a clause that is not 3 distinct in-range variables is recorded as
// special (written, but not counted) and rebuilt afterwards
#[inline(always)]
unsafe fn build1(cl: *const Vec<i32>, lp: *mut u32, sp: *mut u32, i: usize, nv: usize, nc: usize, ns: usize) -> (usize, usize) {
    let c = &*cl.add(i);
    let ok3 = c.len() == 3;
    // branch-free choice of the source (a clause of another length is read as PAD3 and rebuilt later)
    let m = (ok3 as usize).wrapping_neg();
    let cp = ((c.as_ptr() as usize & m) | (PAD3.as_ptr() as usize & !m)) as *const i32;
    let a = enc(*cp);
    let b = enc(*cp.add(1));
    let d = enc(*cp.add(2));
    *lp.add(3 * nc) = a;
    *lp.add(3 * nc + 1) = b;
    *lp.add(3 * nc + 2) = d;
    let (va, vb, vd) = ((a >> 1) as usize, (b >> 1) as usize, (d >> 1) as usize);
    let bad = !ok3 | (va == vb) | (va == vd) | (vb == vd) | (va >= nv) | (vb >= nv) | (vd >= nv);
    *sp.add(ns) = i as u32;
    (nc + (!bad) as usize, ns + bad as usize)
}

// want_occ: also build the occurrence lists (only the n_vars = 100000 walk reads them)
pub fn build(ch: &Challenge, want_occ: bool) -> Inst {
    let nv = ch.num_variables;
    let m = ch.clauses.len();
    let mut lits = vec![0u32; 3 * m + 12];
    let mut special = vec![0u32; m + 1];
    let mut ns = 0usize;
    let mut nc = 0usize;
    unsafe {
        let lp = lits.as_mut_ptr();
        let sp = special.as_mut_ptr();
        let cl = ch.clauses.as_ptr();
        for4!(i, m, {
            let (a, b) = build1(cl, lp, sp, i, nv, nc, ns);
            nc = a;
            ns = b;
        });
    }
    lits.truncate(3 * nc);
    let mut nvx = nv;
    for s in 0..ns {
        let i = special[s] as usize;
        let mut l = [0u32; 3];
        let mut k = 0usize;
        let mut taut = false;
        for &x in ch.clauses[i].iter() {
            if x == 0 || x.unsigned_abs() as usize > nv {
                continue;
            }
            let e = enc(x);
            if l[..k].contains(&e) {
                continue;
            }
            if l[..k].contains(&(e ^ 1)) {
                taut = true;
                break;
            }
            if k < 3 {
                l[k] = e;
                k += 1;
            }
        }
        if taut || k == 0 {
            continue;
        }
        while k < 3 {
            l[k] = ((nvx as u32) << 1) | 1;
            nvx += 1;
            k += 1;
        }
        lits.extend_from_slice(&l);
    }
    let nc = lits.len() / 3;
    if !want_occ {
        return Inst { nv, nvx, nc, lits, off: Vec::new(), occ: Vec::new(), deg: Vec::new() };
    }
    let nl = 2 * nvx;
    let mut deg = vec![0u32; nl];
    let mut off = vec![0u32; nl + 1];
    unsafe {
        let lp = lits.as_ptr();
        let dp = deg.as_mut_ptr();
        for4!(c, nc, {
            *dp.add(*lp.add(3 * c) as usize) += 1;
            *dp.add(*lp.add(3 * c + 1) as usize) += 1;
            *dp.add(*lp.add(3 * c + 2) as usize) += 1;
        });
        let op = off.as_mut_ptr();
        let mut acc = 0u32;
        for4!(h, nl / 2, {
            let l = 2 * h;
            acc += (*dp.add(l) + 3) & !3;
            *op.add(l + 1) = acc;
            acc += (*dp.add(l + 1) + 3) & !3;
            *op.add(l + 2) = acc;
        });
    }
    let mut occ = vec![nc as u32; off[nl] as usize];
    let mut pos: Vec<u32> = off[..nl].to_vec();
    unsafe {
        let lp = lits.as_ptr();
        let pp = pos.as_mut_ptr();
        let oc = occ.as_mut_ptr();
        for4!(c, nc, {
            let l0 = *lp.add(3 * c) as usize;
            let k0 = *pp.add(l0);
            *oc.add(k0 as usize) = c as u32;
            *pp.add(l0) = k0 + 1;
            let l1 = *lp.add(3 * c + 1) as usize;
            let k1 = *pp.add(l1);
            *oc.add(k1 as usize) = c as u32;
            *pp.add(l1) = k1 + 1;
            let l2 = *lp.add(3 * c + 2) as usize;
            let k2 = *pp.add(l2);
            *oc.add(k2 as usize) = c as u32;
            *pp.add(l2) = k2 + 1;
        });
    }
    Inst { nv, nvx, nc, lits, off, occ, deg }
}

#[inline(always)]
unsafe fn unsat1(lp: *const u32, xp: *const u8, c: usize) -> usize {
    let l0 = *lp.add(3 * c);
    let l1 = *lp.add(3 * c + 1);
    let l2 = *lp.add(3 * c + 2);
    ((*xp.add((l0 >> 1) as usize) ^ (l0 & 1) as u8)
        & (*xp.add((l1 >> 1) as usize) ^ (l1 & 1) as u8)
        & (*xp.add((l2 >> 1) as usize) ^ (l2 & 1) as u8)) as usize
}

pub fn unsat_count(inst: &Inst, x: &[u8]) -> usize {
    let lp = inst.lits.as_ptr();
    let xp = x.as_ptr();
    let mut u = 0usize;
    let mut c = 0usize;
    unsafe {
        while c + 8 <= inst.nc {
            u += unsat1(lp, xp, c) + unsat1(lp, xp, c + 1) + unsat1(lp, xp, c + 2) + unsat1(lp, xp, c + 3)
                + unsat1(lp, xp, c + 4) + unsat1(lp, xp, c + 5) + unsat1(lp, xp, c + 6) + unsat1(lp, xp, c + 7);
            c += 8;
        }
        while c < inst.nc {
            u += unsat1(lp, xp, c);
            c += 1;
        }
    }
    u
}

#[inline(always)]
fn fmx(a: f32, b: f32) -> f32 {
    if a > b { a } else { b }
}


// ---------------------------------------------------------------------------------------------------------------
// Reinforced survey propagation (Chavas, Furtlehner, Mezard, Zecchina 2005), sequential sweep over clause blocks.
// pr[l] = product over clauses containing literal l of (1 - eta_{c->var(l)}), times (1 - h[l]) (reinforcement).
// Clause data is stored in blocks of 4 clauses x 3 slots (12 lanes); two blocks are processed per loop iteration
// so each 8 clauses are one straight-line piece. The state persists so the sweep can be resumed.
static ROT: [u8; 5] = [0, 1, 2, 0, 1];

#[inline(always)]
unsafe fn minvar3(lp: *const u32, c: usize) -> usize {
    let a = *lp.add(3 * c) >> 1;
    let b = *lp.add(3 * c + 1) >> 1;
    let d = *lp.add(3 * c + 2) >> 1;
    a.min(b).min(d) as usize
}

// SP lane layout: literal q of the i-th clause sits at ls[12 * (i >> 2) + 4 * q + (i & 3)], unused lanes hold the
// padding literal. sorted: clauses in order of their smallest variable (memory locality of the sweep), with that
// literal in lane group 0.
fn layout(inst: &Inst, nb: usize, sorted: bool) -> Vec<u32> {
    let (nvx, nc) = (inst.nvx, inst.nc);
    let dl = (nvx as u32) << 1; // padding literal: pr[dl] = pr[dl ^ 1] = 1 -> survey ratio 1 on padding lanes
    let mut ls = vec![dl; 12 * nb];
    unsafe {
        let lsp = ls.as_mut_ptr();
        let lp = inst.lits.as_ptr();
        if sorted {
            let mut cnt = vec![0u32; nvx + 8];
            let cp = cnt.as_mut_ptr();
            for4!(c, nc, {
                *cp.add(minvar3(lp, c) + 1) += 1;
            });
            for4!(v, nvx, {
                *cp.add(v + 1) += *cp.add(v);
            });
            for4!(c, nc, {
                let l0 = *lp.add(3 * c);
                let l1 = *lp.add(3 * c + 1);
                let (a, b, d) = (l0 >> 1, l1 >> 1, *lp.add(3 * c + 2) >> 1);
                let k = a.min(b).min(d);
                let i = *cp.add(k as usize) as usize;
                *cp.add(k as usize) = i as u32 + 1;
                // rotate so the smallest variable's literal comes first
                let na = (a != k) as usize;
                let r = na + (na & (b != k) as usize);
                let rp = ROT.as_ptr().add(r);
                let base = 12 * (i >> 2) + (i & 3);
                *lsp.add(base) = *lp.add(3 * c + *rp as usize);
                *lsp.add(base + 4) = *lp.add(3 * c + *rp.add(1) as usize);
                *lsp.add(base + 8) = *lp.add(3 * c + *rp.add(2) as usize);
            });
        } else {
            for4!(c, nc, {
                let base = 12 * (c >> 2) + (c & 3);
                *lsp.add(base) = *lp.add(3 * c);
                *lsp.add(base + 4) = *lp.add(3 * c + 1);
                *lsp.add(base + 8) = *lp.add(3 * c + 2);
            });
        }
    }
    ls
}

pub struct Sp {
    nv: usize,
    nvx: usize,
    nb: usize,
    ls: Vec<u32>,
    om: Vec<f32>,
    pr: Vec<f32>,
    rt: Vec<f32>,
    hp: Vec<f32>,
    hm: Vec<f32>,
    bw: Vec<f32>,
    x: Vec<u8>,
    pub best: Vec<u8>,
    best_bw: Vec<f32>,
    pub best_u: usize,
    best_it: usize,
    pub it: usize,
    next_check: usize,
    prev_u: usize,
    prev_it: usize,
    pub stalled: bool,
    fz: Vec<u8>,
    fz_at: usize,
}

// Four lanes at a time; written lane by lane so that the same code is exact on every target.
type V4 = [f32; 4];
macro_rules! v4 {
    ($a:ident, $b:ident, $f:expr) => {
        [$f($a[0], $b[0]), $f($a[1], $b[1]), $f($a[2], $b[2]), $f($a[3], $b[3])]
    };
}
#[inline(always)]
fn vmul(a: V4, b: V4) -> V4 {
    v4!(a, b, |x: f32, y: f32| x * y)
}
#[inline(always)]
fn vadd(a: V4, b: V4) -> V4 {
    v4!(a, b, |x: f32, y: f32| x + y)
}
#[inline(always)]
fn vsub(a: V4, b: V4) -> V4 {
    v4!(a, b, |x: f32, y: f32| x - y)
}
#[inline(always)]
fn vdiv(a: V4, b: V4) -> V4 {
    v4!(a, b, |x: f32, y: f32| x / y)
}
#[inline(always)]
fn vmax(a: V4, b: V4) -> V4 {
    v4!(a, b, fmx)
}
#[inline(always)]
fn vabsd(a: V4, b: V4) -> V4 {
    v4!(a, b, |x: f32, y: f32| fabs(x - y))
}
#[inline(always)]
unsafe fn vload(p: *const f32) -> V4 {
    [*p, *p.add(1), *p.add(2), *p.add(3)]
}
#[inline(always)]
unsafe fn vstore(p: *mut f32, a: V4) {
    *p = a[0];
    *p.add(1) = a[1];
    *p.add(2) = a[2];
    *p.add(3) = a[3];
}

// gathered state of one group of four clauses (lane group g holds literal g of each clause)
struct Blk {
    l: [usize; 12],
    pp: [V4; 3],
    pn: [V4; 3],
    o: [V4; 3],
}

#[inline(always)]
unsafe fn sp_gather(lsp: *const u32, prp: *const f32, omp: *const f32, base: usize) -> Blk {
    let mut l = [0usize; 12];
    unroll!(e, {
        l[e] = *lsp.add(base + e) as usize;
    });
    let g = |k: usize| -> (V4, V4) {
        (
            [*prp.add(l[k]), *prp.add(l[k + 1]), *prp.add(l[k + 2]), *prp.add(l[k + 3])],
            [*prp.add(l[k] ^ 1), *prp.add(l[k + 1] ^ 1), *prp.add(l[k + 2] ^ 1), *prp.add(l[k + 3] ^ 1)],
        )
    };
    let (a, an) = g(0);
    let (b, bn) = g(4);
    let (c, cn) = g(8);
    Blk { l, pp: [a, b, c], pn: [an, bn, cn], o: [vload(omp.add(base)), vload(omp.add(base + 4)), vload(omp.add(base + 8))] }
}

// new surveys of the three lane groups: 1 - (product of the other two literals' "cannot satisfy" ratios)
#[inline(always)]
fn sp_new(k: &Blk) -> [V4; 3] {
    let one = [1f32; 4];
    let tiny = [1e-30f32; 4];
    let lo = [1e-6f32; 4];
    let n0 = vmul(vsub(one, k.pn[0]), k.pp[0]);
    let n1 = vmul(vsub(one, k.pn[1]), k.pp[1]);
    let n2 = vmul(vsub(one, k.pn[2]), k.pp[2]);
    let r0 = vdiv(n0, vmax(vadd(n0, vmul(k.pn[0], k.o[0])), tiny));
    let r1 = vdiv(n1, vmax(vadd(n1, vmul(k.pn[1], k.o[1])), tiny));
    let r2 = vdiv(n2, vmax(vadd(n2, vmul(k.pn[2], k.o[2])), tiny));
    [vmax(vsub(one, vmul(r1, r2)), lo), vmax(vsub(one, vmul(r0, r2)), lo), vmax(vsub(one, vmul(r0, r1)), lo)]
}

// store the new surveys and fold their ratios into the literal products. The ratios go through `rt` (12 floats of
// real memory): that keeps their division in four-lane form.
#[inline(always)]
unsafe fn sp_commit(k: &Blk, on: &[V4; 3], prp: *mut f32, omp: *mut f32, rt: *mut f32, base: usize) {
    vstore(omp.add(base), on[0]);
    vstore(omp.add(base + 4), on[1]);
    vstore(omp.add(base + 8), on[2]);
    let q0 = vdiv(on[0], k.o[0]);
    let q1 = vdiv(on[1], k.o[1]);
    let q2 = vdiv(on[2], k.o[2]);
    vstore(rt, q0);
    vstore(rt.add(4), q1);
    vstore(rt.add(8), q2);
    let q = [q0, q1, q2];
    unroll!(e, {
        *prp.add(k.l[e]) *= q[e >> 2][e & 3];
    });
}

#[inline(always)]
unsafe fn sp_block(lsp: *const u32, prp: *mut f32, omp: *mut f32, rt: *mut f32, base: usize) {
    let k = sp_gather(lsp, prp, omp, base);
    let on = sp_new(&k);
    sp_commit(&k, &on, prp, omp, rt, base);
}

// Same update with one division per survey instead of two (the survey ratio is formed directly). Its lower clamp on
// the lane denominators (1e-15, so that their product stays a normal f32) is coarser than sp_block's 1e-30: fine for
// the fast reinforcement of the n_vars = 100000 tracks, measurably worse for the slow, strongly polarised runs of the
// ratio 4.267 tracks, which therefore use sp_block.
#[inline(always)]
unsafe fn sp_block3(lsp: *const u32, prp: *mut f32, omp: *mut f32, base: usize) {
    let mut l = [0usize; 12];
    let mut pp = [0f32; 12];
    let mut pn = [0f32; 12];
    let mut o = [0f32; 12];
    for e in 0..12 {
        let li = *lsp.add(base + e) as usize;
        l[e] = li;
        pp[e] = *prp.add(li);
        pn[e] = *prp.add(li ^ 1);
        o[e] = *omp.add(base + e);
    }
    // r = n / d with n = (1 - pn) pp, q = pn o, d = n + q. New survey of lane a: 1 - r_b r_c
    // = (n_b q_c + q_b d_c) / (d_b d_c): one division per lane gives the survey ratio directly.
    let mut n = [0f32; 12];
    let mut q = [0f32; 12];
    let mut d = [0f32; 12];
    for e in 0..12 {
        n[e] = (1.0 - pn[e]) * pp[e];
        q[e] = pn[e] * o[e];
        d[e] = fmx(n[e] + q[e], 1e-15);
    }
    let mut num = [0f32; 12];
    let mut den = [0f32; 12];
    for k in 0..4 {
        let (a, b, c) = (k, 4 + k, 8 + k);
        den[a] = d[b] * d[c];
        den[b] = d[a] * d[c];
        den[c] = d[a] * d[b];
        num[a] = n[b] * q[c] + q[b] * d[c];
        num[b] = n[a] * q[c] + q[a] * d[c];
        num[c] = n[a] * q[b] + q[a] * d[b];
    }
    let mut ratio = [0f32; 12];
    for e in 0..12 {
        ratio[e] = fmx(num[e], 1e-6 * den[e]) / (den[e] * o[e]);
    }
    for e in 0..12 {
        let on = ratio[e] * o[e];
        *omp.add(base + e) = if on < 1.0 { on } else { 1.0 };
    }
    for e in 0..12 {
        *prp.add(l[e]) *= ratio[e];
    }
}

#[inline(always)]
unsafe fn sp_var(prp: *mut f32, hpp: *mut f32, hmp: *mut f32, xp: *mut u8, bwp: *mut f32, v: usize, lam1: f32, lg: f32) {
    let pm = *prp.add(2 * v);
    let ppv = *prp.add(2 * v + 1);
    let wp0 = (1.0 - ppv) * pm;
    let wm0 = (1.0 - pm) * ppv;
    let inv = 1.0 / fmx(wp0 + wm0 + ppv * pm, 1e-30);
    let wp = wp0 * inv;
    let wm = wm0 * inv;
    let o1 = *hpp.add(v);
    let o0 = *hmp.add(v);
    let h1 = lam1 * o1 + lg * wp;
    let h0 = lam1 * o0 + lg * wm;
    *hpp.add(v) = h1;
    *hmp.add(v) = h0;
    *xp.add(v) = (wp > wm) as u8;
    *bwp.add(v) = wp - wm;
    *prp.add(2 * v) = pm * ((1.0 - h0) / (1.0 - o0));
    *prp.add(2 * v + 1) = ppv * ((1.0 - h1) / (1.0 - o1));
}

// sp_var for the four variables v..v+4, lane by lane (same operations, same results)
#[inline(always)]
unsafe fn sp_var4(prp: *mut f32, hpp: *mut f32, hmp: *mut f32, xp: *mut u8, bwp: *mut f32, v: usize, lam1: f32, lg: f32) {
    let p = prp.add(2 * v);
    let pm: V4 = [*p, *p.add(2), *p.add(4), *p.add(6)];
    let ppv: V4 = [*p.add(1), *p.add(3), *p.add(5), *p.add(7)];
    let one = [1f32; 4];
    let wp0 = vmul(vsub(one, ppv), pm);
    let wm0 = vmul(vsub(one, pm), ppv);
    let inv = vdiv(one, vmax(vadd(vadd(wp0, wm0), vmul(ppv, pm)), [1e-30f32; 4]));
    let wp = vmul(wp0, inv);
    let wm = vmul(wm0, inv);
    let o1 = vload(hpp.add(v));
    let o0 = vload(hmp.add(v));
    let h1 = vadd(vmul([lam1; 4], o1), vmul([lg; 4], wp));
    let h0 = vadd(vmul([lam1; 4], o0), vmul([lg; 4], wm));
    vstore(hpp.add(v), h1);
    vstore(hmp.add(v), h0);
    *xp.add(v) = (wp[0] > wm[0]) as u8;
    *xp.add(v + 1) = (wp[1] > wm[1]) as u8;
    *xp.add(v + 2) = (wp[2] > wm[2]) as u8;
    *xp.add(v + 3) = (wp[3] > wm[3]) as u8;
    vstore(bwp.add(v), vsub(wp, wm));
    let a = vmul(pm, vdiv(vsub(one, h0), vsub(one, o0)));
    let b = vmul(ppv, vdiv(vsub(one, h1), vsub(one, o1)));
    *p = a[0];
    *p.add(1) = b[0];
    *p.add(2) = a[1];
    *p.add(3) = b[1];
    *p.add(4) = a[2];
    *p.add(5) = b[2];
    *p.add(6) = a[3];
    *p.add(7) = b[3];
}

// Freeze pass (n_vars = 100000 tracks): a variable whose bias has reached +-th is fixed for the rest of the SP run by
// setting the product of its true literal to 0. Every clause holding that literal then sends no warning any more (its
// surveys to the other two literals become exactly 1 in the next sweep) and the other clauses of the variable see it
// as certainly not satisfying them. fz[l] = 1 marks a frozen true literal. Returns the number of frozen variables.
unsafe fn sp_freeze(prp: *mut f32, bwp: *const f32, fzp: *mut u8, nv: usize, th: f32) -> usize {
    let mut n = 0usize;
    for4!(v, nv, {
        let b = *bwp.add(v);
        let f1 = (b >= th) as u8;
        let f0 = (b <= -th) as u8;
        *fzp.add(2 * v + 1) |= f1;
        *fzp.add(2 * v) |= f0;
        *prp.add(2 * v + 1) *= (1 - f1) as f32;
        *prp.add(2 * v) *= (1 - f0) as f32;
        n += (f1 | f0) as usize;
    });
    n
}

// Packs the clauses without a frozen true literal to the front of the block arrays (same order) and pads the tail;
// the dropped clauses have been through one full sweep since their literal froze, so they act on nothing any more.
// Returns the new (even) block count. In place: the write slot never passes the read slot.
unsafe fn sp_compact(lsp: *mut u32, omp: *mut f32, fzp: *const u8, nb: usize, dl: u32) -> usize {
    let mut w = 0usize;
    for4!(i, 4 * nb, {
        let base = 12 * (i >> 2) + (i & 3);
        let l0 = *lsp.add(base);
        let l1 = *lsp.add(base + 4);
        let l2 = *lsp.add(base + 8);
        let o0 = *omp.add(base);
        let o1 = *omp.add(base + 4);
        let o2 = *omp.add(base + 8);
        let dead = *fzp.add(l0 as usize) | *fzp.add(l1 as usize) | *fzp.add(l2 as usize);
        let wb = 12 * (w >> 2) + (w & 3);
        *lsp.add(wb) = l0;
        *lsp.add(wb + 4) = l1;
        *lsp.add(wb + 8) = l2;
        *omp.add(wb) = o0;
        *omp.add(wb + 4) = o1;
        *omp.add(wb + 8) = o2;
        w += (dead ^ 1) as usize;
    });
    let nb2 = ((w + 7) / 8) * 2;
    let mut i = w;
    while i < 4 * nb2 {
        let wb = 12 * (i >> 2) + (i & 3);
        *lsp.add(wb) = dl;
        *lsp.add(wb + 4) = dl;
        *lsp.add(wb + 8) = dl;
        *omp.add(wb) = 1.0;
        *omp.add(wb + 4) = 1.0;
        *omp.add(wb + 8) = 1.0;
        i += 1;
    }
    nb2
}

impl Sp {
    pub fn new(inst: &Inst, p: &Params, rng: &mut SmallRng) -> Sp {
        let (nv, nvx, nc) = (inst.nv, inst.nvx, inst.nc);
        let nb = ((nc + 7) / 8) * 2; // even number of 4-clause blocks
        let ne = 12 * nb;
        let ls = layout(inst, nb, p.sortc != 0);
        let mut om = vec![1f32; ne];
        let mut pr = vec![1f32; 2 * nvx + 2];
        let hp = vec![0f32; nvx];
        let mut hm = vec![0f32; nvx];
        for dv in nv..nvx {
            hm[dv] = 1.0;
            pr[2 * dv] = 0.0;
        }
        unsafe {
            let omp = om.as_mut_ptr();
            let prp = pr.as_mut_ptr();
            let lsp = ls.as_ptr();
            let sc = p.oms / 16777216.0;
            let mut e = 0;
            if p.c0 > 0.0 {
                // every survey of a real clause starts at the same value
                for4!(i, nc, {
                    let base = 12 * (i >> 2) + (i & 3);
                    *omp.add(base) = p.c0;
                    *omp.add(base + 4) = p.c0;
                    *omp.add(base + 8) = p.c0;
                });
                while e < ne {
                    unroll!(k, {
                        *prp.add(*lsp.add(e + k) as usize) *= *omp.add(e + k);
                    });
                    e += 12;
                }
            }
            while e < ne {
                // random initial surveys (six draws per 12 lanes), then their products per literal
                let r0 = rng.gen::<u64>();
                let r1 = rng.gen::<u64>();
                let r2 = rng.gen::<u64>();
                let r3 = rng.gen::<u64>();
                let r4 = rng.gen::<u64>();
                let r5 = rng.gen::<u64>();
                let rr = [r0, r1, r2, r3, r4, r5];
                unroll!(k, {
                    let r = rr[k >> 1];
                    let x = if k & 1 == 0 { r >> 40 } else { (r >> 8) & 0xffffff };
                    *omp.add(e + k) = 1.0 - (x as f32) * sc;
                });
                unroll!(k, {
                    *prp.add(*lsp.add(e + k) as usize) *= *omp.add(e + k);
                });
                e += 12;
            }
            *prp.add(2 * nvx) = 1.0;
            *prp.add(2 * nvx + 1) = 1.0;
        }
        Sp {
            nv, nvx, nb, ls, om, pr, rt: vec![0f32; 16], hp, hm, bw: vec![0f32; nvx], x: vec![0u8; nvx], best: vec![0u8; nvx],
            best_bw: vec![0f32; nvx], best_u: usize::MAX, best_it: 0, it: 0, next_check: p.sp_check,
            prev_u: usize::MAX, prev_it: 0, stalled: false,
            fz: if p.fz_th > 0.0 { let mut f = vec![0u8; 2 * nvx + 2]; f[2 * nvx] = 1; f } else { Vec::new() },
            fz_at: 0,
        }
    }

    // Sweep until the best checked assignment has <= stop_u unsatisfied clauses, or a stall / iteration cap.
    pub fn run(&mut self, inst: &Inst, p: &Params, stop_u: usize, st: &mut Stats) {
        if self.best_u <= stop_u || self.stalled {
            return;
        }
        let (nv, nvx) = (self.nv, self.nvx);
        let lam1 = 1.0 - p.lam;
        self.best_it = self.best_it.max(self.it); // stall counter restarts on resume
        while self.it < p.sp_maxit {
            self.it += 1;
            let it = self.it;
            let gamma = fmx(0.0, (p.g0 + p.grate * it as f32).min(p.gmax));
            let t0 = now();
            unsafe {
                let prp = self.pr.as_mut_ptr();
                let omp = self.om.as_mut_ptr();
                let lsp = self.ls.as_ptr();
                let rt = self.rt.as_mut_ptr();
                if self.fz_at != 0 && it >= self.fz_at + 2 {
                    self.nb = sp_compact(self.ls.as_mut_ptr(), omp, self.fz.as_ptr(), self.nb, (nvx as u32) << 1);
                    self.fz_at = 0;
                }
                let nb = self.nb;
                st.sp_blk += nb as u64;
                let mut b = 0usize;
                if p.div3 != 0 {
                    while b + 4 <= nb {
                        sp_block3(lsp, prp, omp, 12 * b);
                        sp_block3(lsp, prp, omp, 12 * b + 12);
                        sp_block3(lsp, prp, omp, 12 * b + 24);
                        sp_block3(lsp, prp, omp, 12 * b + 36);
                        b += 4;
                    }
                    while b < nb {
                        sp_block3(lsp, prp, omp, 12 * b);
                        b += 1;
                    }
                } else {
                    while b + 4 <= nb {
                        sp_block(lsp, prp, omp, rt, 12 * b);
                        sp_block(lsp, prp, omp, rt, 12 * b + 12);
                        sp_block(lsp, prp, omp, rt, 12 * b + 24);
                        sp_block(lsp, prp, omp, rt, 12 * b + 36);
                        b += 4;
                    }
                    while b < nb {
                        sp_block(lsp, prp, omp, rt, 12 * b);
                        b += 1;
                    }
                }
                *prp.add(2 * nvx) = 1.0;
                let lg = p.lam * gamma;
                let hpp = self.hp.as_mut_ptr();
                let hmp = self.hm.as_mut_ptr();
                let xp = self.x.as_mut_ptr();
                let bwp = self.bw.as_mut_ptr();
                let mut v = 0;
                while v + 8 <= nv {
                    sp_var4(prp, hpp, hmp, xp, bwp, v, lam1, lg);
                    sp_var4(prp, hpp, hmp, xp, bwp, v + 4, lam1, lg);
                    v += 8;
                }
                while v < nv {
                    sp_var(prp, hpp, hmp, xp, bwp, v, lam1, lg);
                    v += 1;
                }
                if p.fz_th > 0.0 && self.fz_at == 0 && it >= p.fz_start && (it - p.fz_start) % p.fz_every.max(2) == 0 {
                    st.sp_nfz = sp_freeze(prp, bwp, self.fz.as_mut_ptr(), nv, p.fz_th);
                    self.fz_at = it;
                }
            }
            st.t_cl += since(t0);
            if it >= self.next_check {
                st.n_chk += 1;
                let u = unsat_count(inst, &self.x);
                let mut iv = p.sp_check;
                if self.prev_it > 0 && u > stop_u && u < self.prev_u {
                    iv = ((u - stop_u) * (it - self.prev_it) / (self.prev_u - u)).clamp(1, p.sp_check);
                }
                self.prev_u = u;
                self.prev_it = it;
                self.next_check = it + iv;
                if u < self.best_u {
                    self.best_u = u;
                    self.best_it = it;
                    self.best.copy_from_slice(&self.x);
                    self.best_bw.copy_from_slice(&self.bw);
                    if u <= stop_u {
                        break;
                    }
                } else if it - self.best_it >= p.sp_stall {
                    self.stalled = true;
                    break;
                }
            }
        }
        st.sp_it = self.it;
        st.sp_u = self.best_u;
    }

    // weight-table row of every variable for a damped walk from `best`: 256 * min(7, 8 |bias|)
    pub fn damp_rows(&self, off: &mut [u16]) {
        unsafe {
            let op = off.as_mut_ptr();
            let bp = self.best_bw.as_ptr();
            for4!(v, self.nv, {
                let d = *bp.add(v);
                let ad = if d < 0.0 { -d } else { d };
                *op.add(v) = (((ad * 8.0) as u32).min(7) << 8) as u16;
            });
        }
    }

    pub fn conf(&self) -> Vec<u8> {
        let mut conf = vec![0u8; self.nvx];
        unsafe {
            let cp = conf.as_mut_ptr();
            let bp = self.best_bw.as_ptr();
            for4!(v, self.nv, {
                let d = *bp.add(v);
                let ad = if d < 0.0 { -d } else { d };
                *cp.add(v) = ((ad * 8.0) as u32).min(7) as u8;
            });
        }
        conf
    }
}

// ---------------------------------------------------------------------------------------------------------------
// probSAT (Balint & Schoening 2012), break-only, polynomial: P(flip v) ~ (eps + break(v))^-cb, optionally times
// (1 - conf(v)/8)^beta for the first beta_flips flips. cs[c] = (true literal count << 24) | xor of the true
// literals' variables, so the critical variable of a clause with one true literal is cs & 0xffffff.
// brk[v] = number of clauses v alone satisfies; dummy variables have brk = 255 and weight 0.
const SENT: u32 = 0x40 << 24;

#[inline(always)]
fn rng_range(r: u32, n: usize) -> usize {
    ((r as u64 * n as u64) >> 32) as usize
}

pub fn probsat(inst: &Inst, cb: f64, eps: f64, beta: f64, beta_flips: u64, conf: Option<&[u8]>, x: &mut [u8],
               rng: &mut SmallRng, max_flips: u64, st: &mut Stats) -> bool {
    let (nv, nvx, nc) = (inst.nv, inst.nvx, inst.nc);
    let mut cs = vec![0u32; nc + 1];
    // indexed by xor-of-variables values too (always < next power of two of nvx)
    let mut brk = vec![0u8; nvx.next_power_of_two()];
    let mut ul = vec![0u32; nc + 1];
    let mut pos = vec![0u32; nc + 1];
    let mut len = 0usize;
    let mut wt = vec![0u32; 8 * 256];
    for lv in 0..8 {
        let damp = pow_det(1.0 - lv as f64 / 8.0, beta);
        for b in 0..255 {
            wt[lv * 256 + b] = (((1u64 << 22) as f64) * damp * pow_det(eps + b as f64, -cb)).max(1.0) as u32;
        }
        wt[lv * 256 + 255] = 0;
    }
    let mut row = vec![0u16; nvx];
    let damped = beta != 0.0 && conf.is_some();
    if damped {
        let cf = conf.unwrap();
        unsafe {
            let (rp, cp) = (row.as_mut_ptr(), cf.as_ptr());
            for4!(v, nv, {
                *rp.add(v) = (*cp.add(v) as u16) << 8;
            });
        }
    }
    unsafe {
        let lp = inst.lits.as_ptr();
        let xp = x.as_ptr();
        let csp = cs.as_mut_ptr();
        let bp = brk.as_mut_ptr();
        let ulp = ul.as_mut_ptr();
        let psp = pos.as_mut_ptr();
        for4!(c, nc, {
            let l0 = *lp.add(3 * c);
            let l1 = *lp.add(3 * c + 1);
            let l2 = *lp.add(3 * c + 2);
            let t0 = (*xp.add((l0 >> 1) as usize) as u32) ^ (l0 & 1) ^ 1;
            let t1 = (*xp.add((l1 >> 1) as usize) as u32) ^ (l1 & 1) ^ 1;
            let t2 = (*xp.add((l2 >> 1) as usize) as u32) ^ (l2 & 1) ^ 1;
            let mut s = (t0 << 24) ^ (t0.wrapping_neg() & (l0 >> 1));
            s = (s + (t1 << 24)) ^ (t1.wrapping_neg() & (l1 >> 1));
            s = (s + (t2 << 24)) ^ (t2.wrapping_neg() & (l2 >> 1));
            *csp.add(c) = s;
            *bp.add((s & 0xffffff) as usize) += (s >> 24 == 1) as u8;
            *ulp.add(len) = c as u32;
            *psp.add(c) = len as u32;
            len += (s == 0) as usize;
        });
    }
    for dv in nv..nvx {
        brk[dv] = 255;
    }
    cs[nc] = SENT;
    let mut flips = 0u64;
    let mut seg_end = if damped { beta_flips.min(max_flips) } else { max_flips };
    let mut rl = rng.clone();
    loop {
        unsafe {
            let csp = cs.as_mut_ptr();
            let bp = brk.as_mut_ptr();
            let ulp = ul.as_mut_ptr();
            let psp = pos.as_mut_ptr();
            let op = inst.occ.as_ptr();
            let offp = inst.off.as_ptr();
            let lp = inst.lits.as_ptr();
            let xp = x.as_mut_ptr();
            let wp = wt.as_ptr();
            let rp = row.as_ptr();
            let ncu = nc as u32;
            while (len > 0) & (flips < seg_end) {
                *csp.add(nc) = SENT;
                let r = rl.gen::<u64>();
                let c = *ulp.add(rng_range(r as u32, len)) as usize;
                let l0 = *lp.add(3 * c);
                let l1 = *lp.add(3 * c + 1);
                let l2 = *lp.add(3 * c + 2);
                let (v0, v1, v2) = ((l0 >> 1) as usize, (l1 >> 1) as usize, (l2 >> 1) as usize);
                let w0 = *wp.add(*bp.add(v0) as usize | *rp.add(v0) as usize);
                let w1 = *wp.add(*bp.add(v1) as usize | *rp.add(v1) as usize);
                let w2 = *wp.add(*bp.add(v2) as usize | *rp.add(v2) as usize);
                let t = (((r >> 32) as u64 * (w0 + w1 + w2) as u64) >> 32) as u32;
                let s1 = (t >= w0) as u32;
                let s2 = (t >= w0 + w1) as u32;
                let l = l0 ^ ((l0 ^ l1) & s1.wrapping_neg()) ^ ((l1 ^ l2) & s2.wrapping_neg());
                let v = (l >> 1) as usize;
                let xv = *xp.add(v) as u32;
                *xp.add(v) = (xv ^ 1) as u8;
                let tl = (v << 1) | (xv ^ 1) as usize; // literal that becomes true
                let fl = tl ^ 1; // literal that becomes false
                let vv = v as u32;
                let mut bn = 0u32;
                let mut k = *offp.add(tl) as usize;
                let ke = *offp.add(tl + 1) as usize;
                while k < ke {
                    for j in 0..4 {
                        let cc = *op.add(k + j);
                        let s = *csp.add(cc as usize);
                        let n = s >> 24;
                        bn += (n == 0) as u32;
                        *bp.add((s & 0xffffff) as usize) -= (n == 1) as u8;
                        *csp.add(cc as usize) = (s + (1 << 24)) ^ vv;
                        let m = ((n as i32 - 1) >> 31) as u32; // all ones iff n == 0 (clause leaves the unsat list)
                        len -= (m & 1) as usize;
                        let last = *ulp.add(len);
                        let pi = *psp.add((ncu ^ ((cc ^ ncu) & m)) as usize);
                        *ulp.add(len ^ ((pi as usize ^ len) & m as usize)) = last;
                        *psp.add((ncu ^ ((last ^ ncu) & m)) as usize) = pi;
                    }
                    k += 4;
                }
                let mut k = *offp.add(fl) as usize;
                let ke = *offp.add(fl + 1) as usize;
                while k < ke {
                    for j in 0..4 {
                        let cc = *op.add(k + j);
                        let s = (*csp.add(cc as usize) - (1 << 24)) ^ vv;
                        *csp.add(cc as usize) = s;
                        *bp.add((s & 0xffffff) as usize) += (s >> 24 == 1) as u8;
                        let add = (s == 0) as u32;
                        *ulp.add(len) = cc;
                        *psp.add((ncu ^ ((cc ^ ncu) & add.wrapping_neg())) as usize) = len as u32;
                        len += add as usize;
                    }
                    k += 4;
                }
                *bp.add(v) = bn as u8;
                flips += 1;
            }
        }
        if len == 0 || flips >= max_flips {
            break;
        }
        // damping phase over: plain probSAT weights from here on
        for r in row.iter_mut() {
            *r = 0;
        }
        seg_end = max_flips;
    }
    *rng = rl;
    st.flips += flips;
    len == 0
}

// ---------------------------------------------------------------------------------------------------------------
// Ratio 4.267 tracks (n_vars 5000 / 7500 / 10000): the instances sit AT the SAT/UNSAT threshold; most of them cannot
// be solved at any sensible cost, and a 13-nonce bundle qualifies on its number of solved nonces. The code therefore
// maximises P(bundle reaches the line) per unit of compute instead of the solve rate:
//   1. screen: plain SP from a constant start for four sweeps, then the Bethe complexity S0 = N * Sigma (log-number
//      of solution clusters) of that state. S0 orders the instances by how solvable they are; an instance below the
//      preset's `cut` is given up at once (the assignment saved at the start stays as the unsolved output).
//   2. arms, each open to a band of S0: reinforced SP with a slow schedule; whenever its assignment leaves at most a
//      target number of clauses unsatisfied, a short probSAT walk tries to finish it, and if the walk fails SP resumes
//      towards the next, tighter target. Arms differ in their reinforcement schedule and reach different near-solutions.
//   3. long walk (optional: hyperparameters `stages` and `gu`; the built-in presets do not use it): probSAT from the
//      polarities of the converged surveys, with a give-up table on the fewest unsatisfied clauses seen so far.
// The presets (one per track and line) come from an offline search; `line` selects one, single keys override it.
// No libm call is on any decision path (own ln / exp), so results do not depend on the host libm.

#[derive(Clone, Copy, Debug)]
pub struct Stage {
    pub kind: u32, // 1: reinforced SP until its assignment leaves <= a clauses unsatisfied, then a walk from it
    //                0: walk from the polarities of the converged surveys
    pub a: f64,
    pub cb: f64, // walk exponent (0: default)
    pub flips: u64,
    pub smin: f64, // the stage runs only for instances with smin <= complexity < smax
    pub smax: f64,
    pub var: u32, // kind 1: reinforcement variant (0: track default, k: entry k-1 of the variant table)
}

// reinforcement settings of one SPr variant
#[derive(Clone, Copy, Debug)]
pub struct SprVar {
    pub g0: f32,
    pub grate: f32,
    pub lam: f32,
    pub oms: f32,
    pub stall: usize,
    pub maxit: usize,
    pub sortc: usize,
    pub gmax: f32,
}

#[derive(Clone, Debug)]
pub struct SParams {
    pub eps: f32,  // screen: converged when no survey moves by more than eps in a sweep
    pub it0: usize, // screen: sweep cap
    pub cut: f64,
    // early looks of the screen: after k sweeps an estimate below cut - margin ends the run
    pub scr: Vec<(usize, f64)>,
    pub stages: Vec<Stage>,
    pub vars: Vec<SprVar>,
    pub cb: f64,
    pub eps_w: f64,
    pub noexit: usize, // lab only: keep running the remaining stages after a solve (complete per-stage records)
    pub scr_c: f32, // screen: every survey starts at 1 - scr_c
    // long walks (kind 0): after 2^k flips the walk goes on only if it has seen <= m unsatisfied clauses
    pub gu: Vec<(u32, usize)>,
    // hand-over walks (kind 1): after 2^k flips the walk goes on only if it has seen <= m unsatisfied clauses
    pub sgu: Vec<(u32, usize)>,
    // hand-over walks: the weight of variable v is multiplied by (1 - k/8)^wbeta, k = min(7, 8 |bias of v|) in the SP
    // state the walk starts from (0 = plain walk)
    pub wbeta: f64,
}

// One arm of a preset: a reinforcement setting, the walk it hands over to, and when it hands over.
#[derive(Clone, Copy)]
pub struct Arm {
    pub v: [f32; 7], // g0, grate, lam, oms, stall, maxit, gmax
    pub cb: f32,     // walk exponent
    pub shots: u8,   // bit k: walk once the SP assignment leaves <= TH[k] clauses unsatisfied
    pub lf: u8,      // log2 of the flips per walk
    pub smin: f32,   // the arm runs for instances with S0 >= smin
}

// Preset of one (track, line): screen cut, arms in running order, the long walk (S0 >= wmin, 2^wlf flips; wlf 0 =
// none) and its give-up rows.
pub struct Preset {
    pub cut: f32,
    pub arms: &'static [Arm],
    pub wmin: f32,
    pub wlf: u8,
    pub gu: &'static [(u8, u16)],
}

// PRESETS-BEGIN (generated)
const TH5: [u16; 8] = [64, 48, 36, 27, 20, 15, 11, 8];
const TH7: [u16; 8] = [80, 60, 45, 34, 25, 19, 14, 10];
const TH10: [u16; 8] = [96, 72, 54, 40, 30, 22, 16, 12];
static A5000_0: [Arm; 8] = [
    Arm { v: [0.005, 0.0003528, 0.337, 0.999, 114.0, 1817.0, 0.5], cb: 2.8, shots: 0b11111000, lf: 17, smin: 10.0 },
    Arm { v: [0.03, 0.0011256, 0.341, 0.3, 62.0, 994.0, 0.07], cb: 2.5, shots: 0b10100000, lf: 19, smin: 8.0 },
    Arm { v: [0.05, 0.00011172, 0.387, 0.999, 179.0, 2863.0, 0.5], cb: 2.5, shots: 0b01001000, lf: 19, smin: 9.0 },
    Arm { v: [0.0, 0.000105, 0.744, 0.6, 429.0, 6857.0, 0.5], cb: 2.5, shots: 0b11111100, lf: 20, smin: 16.0 },
    Arm { v: [0.05, 0.0005404, 0.174, 0.3, 129.0, 2069.0, 0.07], cb: 2.8, shots: 0b01010000, lf: 20, smin: 11.0 },
    Arm { v: [0.02, 0.00014, 0.3, 0.6, 214.0, 3571.0, 0.5], cb: 3.0, shots: 0b01001000, lf: 20, smin: 11.0 },
    Arm { v: [0.0, 0.0011816, 0.293, 0.999, 40.0, 457.0, 0.07], cb: 3.0, shots: 0b01000000, lf: 20, smin: 7.0 },
    Arm { v: [0.005, 0.00022848, 0.157, 0.6, 306.0, 4903.0, 0.5], cb: 3.0, shots: 0b01001001, lf: 20, smin: 16.0 },
];
static A5000_1: [Arm; 8] = [
    Arm { v: [0.005, 0.000126, 0.337, 0.999, 318.0, 5088.0, 0.5], cb: 2.8, shots: 0b11111000, lf: 19, smin: 7.0 },
    Arm { v: [0.03, 0.000402, 0.341, 0.3, 174.0, 2784.0, 0.07], cb: 2.5, shots: 0b10101010, lf: 20, smin: 7.0 },
    Arm { v: [0.05, 0.0000399, 0.387, 0.999, 501.0, 8016.0, 0.5], cb: 2.5, shots: 0b11110000, lf: 19, smin: 7.0 },
    Arm { v: [0.0, 0.0000375, 0.744, 0.6, 1200.0, 19200.0, 0.5], cb: 2.5, shots: 0b11111000, lf: 20, smin: 7.0 },
    Arm { v: [0.05, 0.000193, 0.174, 0.3, 362.0, 5792.0, 0.07], cb: 2.8, shots: 0b01001001, lf: 20, smin: 7.0 },
    Arm { v: [0.01, 0.000258, 0.344, 0.3, 80.0, 1280.0, 0.5], cb: 3.0, shots: 0b01000000, lf: 19, smin: 7.0 },
    Arm { v: [0.005, 0.0000816, 0.157, 0.6, 858.0, 13728.0, 0.5], cb: 3.0, shots: 0b01001001, lf: 20, smin: 7.0 },
    Arm { v: [0.02, 0.00005, 0.3, 0.6, 600.0, 10000.0, 0.5], cb: 3.0, shots: 0b10101010, lf: 20, smin: 7.0 },
];
static P5000: [Preset; 4] = [
    Preset { cut: 7.0, arms: &A5000_0, wmin: 0.0, wlf: 0, gu: &[] }, // line 6 of 13
    Preset { cut: 7.0, arms: &A5000_0, wmin: 0.0, wlf: 0, gu: &[] }, // line 7 of 13
    Preset { cut: 7.0, arms: &A5000_1, wmin: 7.0, wlf: 30, gu: &[(18, 158), (20, 60), (22, 22), (24, 8), (26, 3), (28, 1)] }, // line 8 of 13
    Preset { cut: 7.0, arms: &A5000_1, wmin: 7.0, wlf: 30, gu: &[(18, 128), (20, 60), (22, 27), (24, 13), (26, 6), (28, 2)] }, // line 9 of 13
];
static A7500_0: [Arm; 7] = [
    Arm { v: [0.02, 0.0000748, 0.565, 0.3, 535.0, 8560.0, 0.07], cb: 2.8, shots: 0b11111100, lf: 19, smin: 19.5 },
    Arm { v: [0.02, 0.000178, 0.751, 0.999, 112.0, 1792.0, 0.5], cb: 2.3, shots: 0b11110000, lf: 16, smin: 18.0 },
    Arm { v: [0.03, 0.000247, 0.154, 0.9, 81.0, 1296.0, 0.07], cb: 3.4, shots: 0b11110000, lf: 17, smin: 15.0 },
    Arm { v: [0.05, 0.0000399, 0.387, 0.999, 501.0, 8016.0, 0.5], cb: 2.5, shots: 0b10100000, lf: 20, smin: 16.5 },
    Arm { v: [0.03, 0.0000653, 0.347, 0.6, 306.0, 4896.0, 0.5], cb: 3.4, shots: 0b11110000, lf: 16, smin: 15.0 },
    Arm { v: [0.05, 0.000193, 0.174, 0.3, 362.0, 5792.0, 0.07], cb: 2.8, shots: 0b10010000, lf: 16, smin: 16.5 },
    Arm { v: [0.01, 0.000209, 0.269, 0.9, 191.0, 3056.0, 0.5], cb: 3.0, shots: 0b11110000, lf: 19, smin: 13.5 },
];
static A7500_1: [Arm; 8] = [
    Arm { v: [0.02, 0.0000748, 0.565, 0.3, 535.0, 8560.0, 0.07], cb: 2.8, shots: 0b11111100, lf: 20, smin: 18.0 },
    Arm { v: [0.02, 0.000178, 0.751, 0.999, 112.0, 1792.0, 0.5], cb: 2.3, shots: 0b11110000, lf: 16, smin: 13.5 },
    Arm { v: [0.05, 0.0000399, 0.387, 0.999, 501.0, 8016.0, 0.5], cb: 2.5, shots: 0b10100000, lf: 20, smin: 13.5 },
    Arm { v: [0.03, 0.0000653, 0.347, 0.6, 306.0, 4896.0, 0.5], cb: 3.4, shots: 0b11110000, lf: 18, smin: 12.0 },
    Arm { v: [0.03, 0.000247, 0.154, 0.9, 81.0, 1296.0, 0.07], cb: 3.4, shots: 0b10010000, lf: 16, smin: 13.5 },
    Arm { v: [0.05, 0.000193, 0.174, 0.3, 362.0, 5792.0, 0.07], cb: 2.8, shots: 0b10010000, lf: 19, smin: 16.5 },
    Arm { v: [0.01, 0.000209, 0.269, 0.9, 191.0, 3056.0, 0.5], cb: 3.0, shots: 0b11110000, lf: 19, smin: 12.0 },
    Arm { v: [0.0, 0.000422, 0.293, 0.999, 80.0, 1280.0, 0.07], cb: 3.0, shots: 0b01001000, lf: 18, smin: 16.5 },
];
static A7500_2: [Arm; 9] = [
    Arm { v: [0.02, 0.0000748, 0.565, 0.3, 535.0, 8560.0, 0.07], cb: 2.8, shots: 0b11111100, lf: 20, smin: 18.0 },
    Arm { v: [0.02, 0.000178, 0.751, 0.999, 112.0, 1792.0, 0.5], cb: 2.3, shots: 0b11110000, lf: 16, smin: 12.0 },
    Arm { v: [0.05, 0.0000399, 0.387, 0.999, 501.0, 8016.0, 0.5], cb: 2.5, shots: 0b10100000, lf: 20, smin: 13.5 },
    Arm { v: [0.03, 0.0000653, 0.347, 0.6, 306.0, 4896.0, 0.5], cb: 3.4, shots: 0b11110000, lf: 18, smin: 12.0 },
    Arm { v: [0.03, 0.000247, 0.154, 0.9, 81.0, 1296.0, 0.07], cb: 3.4, shots: 0b10010000, lf: 16, smin: 13.5 },
    Arm { v: [0.05, 0.000193, 0.174, 0.3, 362.0, 5792.0, 0.07], cb: 2.8, shots: 0b10010000, lf: 19, smin: 16.5 },
    Arm { v: [0.01, 0.000209, 0.269, 0.9, 191.0, 3056.0, 0.5], cb: 3.0, shots: 0b11110000, lf: 19, smin: 13.5 },
    Arm { v: [0.0, 0.000422, 0.293, 0.999, 80.0, 1280.0, 0.07], cb: 3.0, shots: 0b01001000, lf: 18, smin: 16.5 },
    Arm { v: [0.005, 0.000325, 0.587, 0.9, 80.0, 1280.0, 0.045], cb: 2.8, shots: 0b00010100, lf: 20, smin: 18.0 },
];
static P7500: [Preset; 4] = [
    Preset { cut: 13.5, arms: &A7500_0, wmin: 0.0, wlf: 0, gu: &[] }, // line 5 of 13
    Preset { cut: 13.5, arms: &A7500_0, wmin: 0.0, wlf: 0, gu: &[] }, // line 6 of 13
    Preset { cut: 7.5, arms: &A7500_1, wmin: 0.0, wlf: 0, gu: &[] }, // line 7 of 13
    Preset { cut: 7.5, arms: &A7500_2, wmin: 21.0, wlf: 26, gu: &[(20, 34), (24, 1)] }, // line 8 of 13
];
static A10000_0: [Arm; 8] = [
    Arm { v: [0.02, 0.000188, 0.383, 0.3, 372.0, 5952.0, 0.5], cb: 3.4, shots: 0b11111000, lf: 17, smin: 18.0 },
    Arm { v: [0.005, 0.000325, 0.587, 0.9, 80.0, 1280.0, 0.045], cb: 2.8, shots: 0b11111000, lf: 18, smin: 16.0 },
    Arm { v: [0.03, 0.0001, 0.2, 0.6, 300.0, 10000.0, 0.5], cb: 3.0, shots: 0b11111000, lf: 17, smin: 18.0 },
    Arm { v: [0.03, 0.000402, 0.341, 0.3, 174.0, 2784.0, 0.07], cb: 2.5, shots: 0b11110000, lf: 18, smin: 24.0 },
    Arm { v: [0.0, 0.000422, 0.293, 0.999, 80.0, 1280.0, 0.07], cb: 3.0, shots: 0b01010000, lf: 18, smin: 22.0 },
    Arm { v: [0.05, 0.0000399, 0.387, 0.999, 501.0, 8016.0, 0.5], cb: 2.5, shots: 0b10010000, lf: 16, smin: 22.0 },
    Arm { v: [0.05, 0.000193, 0.174, 0.3, 362.0, 5792.0, 0.07], cb: 2.8, shots: 0b00100000, lf: 16, smin: 26.0 },
    Arm { v: [0.005, 0.000159, 0.32, 0.3, 126.0, 2016.0, 0.5], cb: 2.5, shots: 0b01001000, lf: 19, smin: 20.0 },
];
static A10000_1: [Arm; 11] = [
    Arm { v: [0.03, 0.0001, 0.2, 0.6, 300.0, 10000.0, 0.5], cb: 3.0, shots: 0b11111000, lf: 17, smin: 18.0 },
    Arm { v: [0.005, 0.000325, 0.587, 0.9, 80.0, 1280.0, 0.045], cb: 2.8, shots: 0b11110000, lf: 19, smin: 14.0 },
    Arm { v: [0.03, 0.000125, 0.51, 0.9, 320.0, 5120.0, 0.5], cb: 2.5, shots: 0b11111100, lf: 19, smin: 24.0 },
    Arm { v: [0.05, 0.0000399, 0.387, 0.999, 501.0, 8016.0, 0.5], cb: 2.5, shots: 0b11110000, lf: 19, smin: 20.0 },
    Arm { v: [0.02, 0.000188, 0.383, 0.3, 372.0, 5952.0, 0.5], cb: 3.4, shots: 0b11110000, lf: 17, smin: 18.0 },
    Arm { v: [0.05, 0.000193, 0.174, 0.3, 362.0, 5792.0, 0.07], cb: 2.8, shots: 0b01010000, lf: 19, smin: 18.0 },
    Arm { v: [0.0, 0.000485, 0.49, 0.6, 80.0, 1280.0, 0.07], cb: 2.5, shots: 0b11111000, lf: 19, smin: 20.0 },
    Arm { v: [0.005, 0.000159, 0.32, 0.3, 126.0, 2016.0, 0.5], cb: 2.5, shots: 0b11110000, lf: 16, smin: 15.0 },
    Arm { v: [0.0, 0.000422, 0.293, 0.999, 80.0, 1280.0, 0.07], cb: 3.0, shots: 0b11110000, lf: 20, smin: 22.0 },
    Arm { v: [0.01, 0.000258, 0.344, 0.3, 80.0, 1280.0, 0.5], cb: 3.0, shots: 0b00010000, lf: 20, smin: 20.0 },
    Arm { v: [0.03, 0.000402, 0.341, 0.3, 174.0, 2784.0, 0.07], cb: 2.5, shots: 0b10100000, lf: 16, smin: 22.0 },
];
static P10000: [Preset; 4] = [
    Preset { cut: 16.0, arms: &A10000_0, wmin: 0.0, wlf: 0, gu: &[] }, // line 3 of 13
    Preset { cut: 10.0, arms: &A10000_1, wmin: 0.0, wlf: 0, gu: &[] }, // line 4 of 13
    Preset { cut: 10.0, arms: &A10000_1, wmin: 0.0, wlf: 0, gu: &[] }, // line 5 of 13
    Preset { cut: 10.0, arms: &A10000_1, wmin: 0.0, wlf: 0, gu: &[] }, // line 6 of 13
];
// PRESETS-END

// Damping exponent of the hand-over walks (see SParams::wbeta), per track.
fn walk_damping(nv: usize) -> f64 {
    if nv <= 6250 { 1.0 } else { 1.5 }
}

// Give-up rows of the hand-over walks at the default line and the line above it (same arms), per track.
static SGU5: [(u8, u16); 2] = [(17, 4), (19, 2)];
static SGU7: [(u8, u16); 4] = [(15, 6), (16, 4), (17, 3), (18, 2)];
static SGU10: [(u8, u16); 2] = [(15, 5), (16, 3)];

// Live qualifying lines (solved nonces needed out of 13) the default presets were fitted for.
pub fn base_line(nv: usize) -> i64 {
    if nv <= 6250 { 6 } else if nv <= 8750 { 5 } else { 3 }
}

// Qualifying lines at the time of writing; `null` selects their presets.
pub fn current_line(nv: usize) -> i64 {
    if nv <= 6250 { 6 } else if nv <= 8750 { 5 } else { 4 }
}

impl SParams {
    // line: solved nonces a 13-nonce bundle needs to qualify (0 = the track's current line)
    pub fn for_track(nv: usize, _nc: usize, line: i64) -> SParams {
        let (tab, th, nref): (&[Preset; 4], &[u16; 8], f64) =
            if nv <= 6250 { (&P5000, &TH5, 5000.0) } else if nv <= 8750 { (&P7500, &TH7, 7500.0) } else { (&P10000, &TH10, 10000.0) };
        let l0 = base_line(nv);
        let k = (if line <= 0 { current_line(nv) - l0 } else { line - l0 }).clamp(0, 3) as usize;
        let pr = &tab[k];
        // sizes between the tracks: S0 scales with the size, the hand-over targets as fitted over the three tracks
        let s = nv as f64 / nref;
        let ts = (0.5 + nv as f64 / 10000.0) / (0.5 + nref / 10000.0);
        let mut vars = Vec::with_capacity(pr.arms.len());
        let mut stages = Vec::with_capacity(8 * pr.arms.len() + 1);
        for (i, a) in pr.arms.iter().enumerate() {
            vars.push(SprVar {
                g0: a.v[0], grate: a.v[1], lam: a.v[2], oms: a.v[3], stall: a.v[4] as usize, maxit: a.v[5] as usize, sortc: 0,
                gmax: a.v[6],
            });
            for j in 0..8 {
                if (a.shots >> j) & 1 == 1 {
                    let t = if s == 1.0 { th[j] as f64 } else { (th[j] as f64 * ts + 0.5) as u64 as f64 };
                    stages.push(Stage {
                        kind: 1, a: t, cb: a.cb as f64, flips: 1u64 << a.lf, smin: a.smin as f64 * s, smax: 1e18,
                        var: i as u32 + 1,
                    });
                }
            }
        }
        if pr.wlf > 0 {
            stages.push(Stage { kind: 0, a: 1e9, cb: 0.0, flips: 1u64 << pr.wlf, smin: pr.wmin as f64 * s, smax: 1e18, var: 0 });
        }
        SParams {
            eps: 0.01, it0: 4, cut: pr.cut as f64 * s, scr: Vec::new(), stages, vars, cb: 2.2, eps_w: 1.0, noexit: 0,
            wbeta: walk_damping(nv),
            scr_c: 0.8, gu: pr.gu.iter().map(|&(k, m)| (k as u32, m as usize)).collect(),
            sgu: if k <= 1 {
                let t: &[(u8, u16)] = if nv <= 6250 { &SGU5 } else if nv <= 8750 { &SGU7 } else { &SGU10 };
                t.iter().map(|&(k, m)| (k as u32, m as usize)).collect()
            } else {
                Vec::new()
            },
        }
    }

    pub fn apply(&mut self, hp: &Map<String, Value>) {
        macro_rules! f {
            ($k:ident, $t:ty) => {
                if let Some(x) = hp.get(stringify!($k)).and_then(|v| v.as_f64()) {
                    self.$k = x as $t;
                }
            };
        }
        f!(eps, f32); f!(it0, usize); f!(cut, f64); f!(cb, f64); f!(eps_w, f64);
        f!(noexit, usize); f!(scr_c, f32); f!(wbeta, f64);
        if let Some(a) = hp.get("scr").and_then(|v| v.as_array()) {
            self.scr = a.iter().filter_map(|e| e.as_array()).filter(|e| e.len() >= 2)
                .map(|e| (e[0].as_f64().unwrap_or(0.0) as usize, e[1].as_f64().unwrap_or(0.0))).collect();
        }
        if let Some(a) = hp.get("gu").and_then(|v| v.as_array()) {
            self.gu = a.iter().filter_map(|e| e.as_array()).filter(|e| e.len() >= 2)
                .map(|e| (e[0].as_f64().unwrap_or(0.0) as u32, e[1].as_f64().unwrap_or(0.0) as usize)).collect();
        }
        if let Some(a) = hp.get("sgu").and_then(|v| v.as_array()) {
            self.sgu = a.iter().filter_map(|e| e.as_array()).filter(|e| e.len() >= 2)
                .map(|e| (e[0].as_f64().unwrap_or(0.0) as u32, e[1].as_f64().unwrap_or(0.0) as usize)).collect();
        }
        if let Some(a) = hp.get("stages").and_then(|v| v.as_array()) {
            self.stages = a.iter().filter_map(|e| e.as_array()).filter(|e| e.len() >= 4)
                .map(|e| Stage {
                    kind: e[0].as_f64().unwrap_or(0.0) as u32, a: e[1].as_f64().unwrap_or(1e9),
                    cb: e[2].as_f64().unwrap_or(0.0), flips: e[3].as_f64().unwrap_or(0.0) as u64,
                    smin: e.get(4).and_then(|v| v.as_f64()).unwrap_or(0.0),
                    smax: e.get(5).and_then(|v| v.as_f64()).unwrap_or(1e18),
                    var: e.get(6).and_then(|v| v.as_f64()).unwrap_or(0.0) as u32,
                }).collect();
        }
        if let Some(a) = hp.get("vars").and_then(|v| v.as_array()) {
            self.vars = a.iter().filter_map(|e| e.as_array()).filter(|e| e.len() >= 7)
                .map(|e| {
                    let f = |i: usize| e[i].as_f64().unwrap_or(0.0);
                    SprVar { g0: f(0) as f32, grate: f(1) as f32, lam: f(2) as f32, oms: f(3) as f32, stall: f(4) as usize, maxit: f(5) as usize, sortc: f(6) as usize, gmax: if e.len() >= 8 { f(7) as f32 } else { 0.5 } }
                }).collect();
        }
    }
}

// Plain SP (f32) on the 12-lane layout: the screen.
pub struct Sq {
    nv: usize,
    nvx: usize,
    nc: usize,
    nb: usize,
    ls: Vec<u32>,
    om: Vec<f32>,
    pr: Vec<f32>,
    rt: Vec<f32>,
    since: usize, // sweeps since the literal products were rebuilt
    pub sweeps: usize,
    pub last_d: f32,
}

#[inline(always)]
fn fabs(a: f32) -> f32 {
    if a < 0.0 { -a } else { a }
}

// sp_block that also returns the largest |change| of the block's 12 surveys
// sp_block that also returns the largest change of a survey
#[inline(always)]
unsafe fn sp_block_d(lsp: *const u32, prp: *mut f32, omp: *mut f32, rt: *mut f32, base: usize) -> f32 {
    let k = sp_gather(lsp, prp, omp, base);
    let on = sp_new(&k);
    let d = vmax(vmax(vabsd(on[0], k.o[0]), vabsd(on[1], k.o[1])), vabsd(on[2], k.o[2]));
    sp_commit(&k, &on, prp, omp, rt, base);
    fmx(fmx(d[0], d[1]), fmx(d[2], d[3]))
}

#[inline(always)]
fn fmx64(a: f64, b: f64) -> f64 {
    if a > b { a } else { b }
}

// a where the mask is all ones, 1.0 where it is zero (a select that cannot turn into a branch)
#[inline(always)]
fn sel1(mask: u64, a: f64) -> f64 {
    f64::from_bits((a.to_bits() & mask) | (0x3ff0_0000_0000_0000 & !mask))
}

// mantissa in [1, 2) and binary exponent of a positive normal number
#[inline(always)]
fn split_exp(x: f64) -> (f64, i64) {
    let bits = x.to_bits();
    (f64::from_bits((bits & 0x000f_ffff_ffff_ffff) | 0x3ff0_0000_0000_0000), ((bits >> 52) & 0x7ff) as i64 - 1023)
}

impl Sq {
    // Every survey starts at 1 - c0 ("om" holds one minus the survey). A common start inside the range the fixed point
    // lives in makes the complexity estimate usable after a handful of sweeps (a random start in [0, 1) needs about
    // twenty); too small a start (below about 0.1) would fall into the trivial fixed point.
    pub fn new(inst: &Inst, c0: f32) -> Sq {
        let (nv, nvx, nc) = (inst.nv, inst.nvx, inst.nc);
        let nb = (nc + 3) / 4;
        let ls = layout(inst, nb, false);
        let mut om = vec![c0; 12 * nb];
        for i in nc..4 * nb {
            // lanes past the last clause
            let base = 12 * (i >> 2) + (i & 3);
            om[base] = 1.0;
            om[base + 4] = 1.0;
            om[base + 8] = 1.0;
        }
        // literal products: c0 ^ (occurrences of the literal), from a table built with the same running product
        let mut pw = [1f32; 256];
        for k in 1..256 {
            pw[k] = pw[k - 1] * c0;
        }
        let mut deg = vec![0u32; 2 * nvx + 2];
        let mut pr = vec![1f32; 2 * nvx + 2];
        unsafe {
            let (lp, dp, pp) = (inst.lits.as_ptr(), deg.as_mut_ptr(), pr.as_mut_ptr());
            for4!(c, nc, {
                *dp.add(*lp.add(3 * c) as usize) += 1;
                *dp.add(*lp.add(3 * c + 1) as usize) += 1;
                *dp.add(*lp.add(3 * c + 2) as usize) += 1;
            });
            let pwp = pw.as_ptr();
            for4!(v, nv, {
                let d0 = *dp.add(2 * v) as usize;
                let d1 = *dp.add(2 * v + 1) as usize;
                *pp.add(2 * v) = *pwp.add(if d0 < 255 { d0 } else { 255 });
                *pp.add(2 * v + 1) = *pwp.add(if d1 < 255 { d1 } else { 255 });
            });
            for dv in nv..nvx {
                *pp.add(2 * dv) = 0.0;
            }
        }
        Sq { nv, nvx, nc, nb, ls, om, pr, rt: vec![0f32; 16], since: 0, sweeps: 0, last_d: 1.0 }
    }

    // pr[l] = product of the surveys of literal l; padding variables (always false): false literal 0, true literal 1
    pub fn refresh(&mut self) {
        self.since = 0;
        for x in self.pr.iter_mut() {
            *x = 1.0;
        }
        unsafe {
            let (prp, lsp, omp) = (self.pr.as_mut_ptr(), self.ls.as_ptr(), self.om.as_ptr());
            let ne = 12 * self.nb;
            let mut e = 0;
            while e < ne {
                unroll!(k, {
                    *prp.add(*lsp.add(e + k) as usize) *= *omp.add(e + k);
                });
                e += 12;
            }
            for dv in self.nv..self.nvx {
                *prp.add(2 * dv) = 0.0;
                *prp.add(2 * dv + 1) = 1.0;
            }
            *prp.add(2 * self.nvx) = 1.0;
            *prp.add(2 * self.nvx + 1) = 1.0;
        }
    }

    // one sweep over all clauses (16 per basic block); returns the largest change of a survey
    pub fn sweep_d(&mut self) -> f32 {
        let mut d = 0f32;
        unsafe {
            let (lsp, prp, omp) = (self.ls.as_ptr(), self.pr.as_mut_ptr(), self.om.as_mut_ptr());
            let nb = self.nb;
            let mut b = 0usize;
            let rt = self.rt.as_mut_ptr();
            while b + 4 <= nb {
                let d0 = sp_block_d(lsp, prp, omp, rt, 12 * b);
                let d1 = sp_block_d(lsp, prp, omp, rt, 12 * b + 12);
                let d2 = sp_block_d(lsp, prp, omp, rt, 12 * b + 24);
                let d3 = sp_block_d(lsp, prp, omp, rt, 12 * b + 36);
                d = fmx(d, fmx(fmx(d0, d1), fmx(d2, d3)));
                b += 4;
            }
            while b < nb {
                d = fmx(d, sp_block_d(lsp, prp, omp, rt, 12 * b));
                b += 1;
            }
            *prp.add(2 * self.nvx) = 1.0;
            *prp.add(2 * self.nvx + 1) = 1.0;
            for dv in self.nv..self.nvx {
                *prp.add(2 * dv + 1) = 1.0;
            }
        }
        self.sweeps += 1;
        self.since += 1;
        if self.since >= 32 {
            self.refresh(); // the running products are rebuilt now and then (rounding)
        }
        self.last_d = d;
        d
    }

    pub fn converge(&mut self, maxit: usize, eps: f32) -> bool {
        for _ in 0..maxit {
            if self.sweep_d() < eps {
                return true;
            }
        }
        false
    }

    // polarity of every variable (1: the surveys lean towards true)
    pub fn polarity(&self) -> Vec<u8> {
        let mut pol = vec![0u8; self.nvx];
        unsafe {
            let (prp, pp_) = (self.pr.as_ptr(), pol.as_mut_ptr());
            for4!(v, self.nv, {
                let pm = *prp.add(2 * v);
                let pp = *prp.add(2 * v + 1);
                let wp = (1.0 - pp) * pm;
                let wm = (1.0 - pm) * pp;
                let inv = 1.0 / fmx(wp + wm + pp * pm, 1e-30);
                *pp_.add(v) = (wp * inv > wm * inv) as u8;
            });
        }
        pol
    }

    // N * Sigma (Bethe complexity) of the current surveys: sum over clauses of ln(clause term) minus sum over
    // variables of (degree - 1) ln(variable term) = ln of [prod clause terms / prod over literal occurrences of the
    // variable term * prod over variables of the variable term]. The three products are carried as mantissa and
    // binary exponent (peeled after every group of four), so the whole sum costs three logarithms and runs in
    // straight-line groups.
    pub fn complexity(&self) -> f64 {
        let (nv, nc) = (self.nv, self.nc);
        let (mut num, mut den, mut pv) = (1f64, 1f64, 1f64);
        let (mut en, mut ed, mut ev) = (0i64, 0i64, 0i64);
        unsafe {
            let (lsp, prp, omp) = (self.ls.as_ptr(), self.pr.as_ptr(), self.om.as_ptr());
            // one literal: its factors of the clause term (tot, pu) and of the variable terms (xv)
            macro_rules! lit {
                ($e:expr, $tot:ident, $pu:ident, $xv:ident) => {{
                    let e = $e;
                    let l = *lsp.add(e) as usize;
                    let live = (((l >> 1) < nv) as u64).wrapping_neg(); // padding literals (always false) drop out
                    let pl = *prp.add(l) as f64;
                    let pun = *prp.add(l ^ 1) as f64;
                    let ps = pl / *omp.add(e) as f64;
                    let u = (1.0 - pun) * ps;
                    $tot *= sel1(live, u + pun);
                    $pu *= sel1(live, u);
                    $xv *= sel1(live, fmx64(pl + pun - pl * pun, 1e-25));
                }};
            }
            macro_rules! clause {
                ($base:ident, $k:expr, $real:expr, $tn:ident, $td:ident) => {{
                    let mut tot = 1f64;
                    let mut pu = 1f64;
                    let mut xv = 1f64;
                    lit!($base + $k, tot, pu, xv);
                    lit!($base + 4 + $k, tot, pu, xv);
                    lit!($base + 8 + $k, tot, pu, xv);
                    $tn *= sel1((($real) as u64).wrapping_neg(), fmx64(tot - pu, 1e-75));
                    $td *= xv;
                }};
            }
            let mut b = 0usize;
            while b < self.nb {
                let base = 12 * b;
                let mut tn = 1f64;
                let mut td = 1f64;
                clause!(base, 0, 4 * b < nc, tn, td);
                clause!(base, 1, 4 * b + 1 < nc, tn, td);
                clause!(base, 2, 4 * b + 2 < nc, tn, td);
                clause!(base, 3, 4 * b + 3 < nc, tn, td);
                let (m1, e1) = split_exp(num * tn);
                let (m2, e2) = split_exp(den * td);
                num = m1;
                en += e1;
                den = m2;
                ed += e2;
                b += 1;
            }
            for4!(v, nv, {
                let pp = *prp.add(2 * v + 1) as f64;
                let pm = *prp.add(2 * v) as f64;
                let (m, e) = split_exp(pv * fmx64(pp + pm - pp * pm, 1e-25));
                pv = m;
                ev += e;
            });
        }
        (en - ed + ev) as f64 * 0.6931471805599453 + ln_det(num) - ln_det(den) + ln_det(pv)
    }

    // complexity of the current state (the literal products are rebuilt first unless they are only a few sweeps old)
    pub fn estimate(&mut self) -> f64 {
        if self.since > 8 {
            self.refresh();
        }
        self.complexity()
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Walk instance (16-bit ids). Padding literals of short clauses become the literal of the dummy variable nf (always
// false, weight 0). Every variable owns one row: RW clause ids of its negative literal, RW of its positive literal;
// unused slots hold their own sentinel clause (nc + slot). Longer lists continue in overflow rows (next[row]).
pub const RW: usize = 12;
const NO16: u16 = u16::MAX;
const SENTC: u32 = 0x80;
const ULPAD: usize = 8192;

pub struct WInst {
    pub nf: usize,
    pub nc: usize,
    pub lits: Vec<u16>, // 4 per clause
    pub rows: Vec<u16>, // 2*RW per row
    pub next: Vec<u16>,
}

impl WInst {
    pub fn fits(nv: usize, nc: usize) -> bool {
        nv + 2 * RW + 2 < 32768 && nc + 2 * RW + 2 < 65535 && nv + nv / 2 + 2 < 65535
    }

    pub fn build(inst: &Inst) -> WInst {
        let (nf, nc) = (inst.nv, inst.nc);
        let dlit = ((nf as u32) << 1) | 1;
        let mut lits = vec![0u16; 4 * nc + 4];
        let mut deg = vec![0u32; 2 * nf + 2];
        let mut over = vec![0u32; nf + 4];
        let mut no = 0usize;
        unsafe {
            let (ip, lp, dp, op) = (inst.lits.as_ptr(), lits.as_mut_ptr(), deg.as_mut_ptr(), over.as_mut_ptr());
            for4!(c, nc, {
                let l0 = *ip.add(3 * c);
                let l1 = *ip.add(3 * c + 1);
                let l2 = *ip.add(3 * c + 2);
                let r0 = (((l0 >> 1) as usize) < nf) as usize;
                let r1 = (((l1 >> 1) as usize) < nf) as usize;
                let r2 = (((l2 >> 1) as usize) < nf) as usize;
                // real literals first, in order; slot 3 swallows the padding ones
                let mut o = [dlit; 4];
                let q = o.as_mut_ptr();
                *q.add(3 - 3 * r0) = l0;
                *q.add(3 - (3 - r0) * r1) = l1;
                *q.add(3 - (3 - r0 - r1) * r2) = l2;
                let (o0, o1, o2) = (*q, *q.add(1), *q.add(2));
                *lp.add(4 * c) = o0 as u16;
                *lp.add(4 * c + 1) = o1 as u16;
                *lp.add(4 * c + 2) = o2 as u16;
                *dp.add(o0 as usize) += 1;
                *dp.add(o1 as usize) += 1;
                *dp.add(o2 as usize) += 1;
            });
            // variables whose longer literal list does not fit one row
            for4!(v, nf, {
                let (a, b) = (*dp.add(2 * v), *dp.add(2 * v + 1));
                let m = if a > b { a } else { b };
                *op.add(no) = v as u32;
                no += (m as usize > RW) as usize;
            });
        }
        lits.truncate(4 * nc);
        let mut nrow = nf + 1;
        let mut next = vec![NO16; nf + 1];
        for i in 0..no {
            let v = over[i] as usize;
            let need = (deg[2 * v].max(deg[2 * v + 1]) as usize + RW - 1) / RW;
            let mut r = v;
            for _ in 1..need {
                next[r] = nrow as u16;
                next.push(NO16);
                r = nrow;
                nrow += 1;
            }
        }
        // one extra row (index nrow) takes the writes that do not belong to a first row
        let mut rows = vec![0u16; 2 * RW * (nrow + 1)];
        let mut fill = vec![0u32; 2 * nf + 2];
        let mut late = vec![0u32; 6 * nc + 8]; // (clause, literal, position) of entries beyond the first row
        let mut nl = 0usize;
        unsafe {
            let rp = rows.as_mut_ptr();
            for r in 0..nrow + 1 {
                let b = rp.add(2 * RW * r);
                unroll!(j, {
                    *b.add(j) = (nc + j) as u16;
                    *b.add(RW + j) = (nc + RW + j) as u16;
                });
            }
            let (lp, fp, tp) = (lits.as_ptr(), fill.as_mut_ptr(), late.as_mut_ptr());
            macro_rules! put {
                ($c:ident, $q:expr) => {{
                    let l = *lp.add(4 * $c + $q) as usize;
                    let v = l >> 1;
                    let j = *fp.add(l) as usize;
                    *fp.add(l) = j as u32 + 1;
                    let real = v < nf;
                    let first = real & (j < RW);
                    let r = if first { v } else { nrow };
                    *rp.add(2 * RW * r + RW * (l & 1) + (j % RW)) = $c as u16;
                    *tp.add(2 * nl) = (($c as u32) << 2) | $q as u32;
                    *tp.add(2 * nl + 1) = j as u32;
                    nl += (real & (j >= RW)) as usize;
                }};
            }
            for4!(c, nc, {
                put!(c, 0usize);
                put!(c, 1usize);
                put!(c, 2usize);
            });
        }
        for i in 0..nl {
            let (c, q, j) = ((late[2 * i] >> 2) as usize, (late[2 * i] & 3) as usize, late[2 * i + 1] as usize);
            let l = lits[4 * c + q] as usize;
            let mut r = l >> 1;
            for _ in 0..j / RW {
                r = next[r] as usize;
            }
            rows[2 * RW * r + RW * (l & 1) + (j % RW)] = c as u16;
        }
        rows.truncate(2 * RW * nrow);
        WInst { nf, nc, lits, rows, next }
    }
}

// probSAT weights for break = 0..=254 (255: frozen/dummy, never picked)
pub fn weight_table(cb: f64, eps: f64) -> [u32; 256] {
    let mut wt = [0u32; 256];
    for k in 0..255 {
        wt[k] = (((1u64 << 22) as f64) * pow_det(eps + k as f64, -cb)).max(1.0) as u32;
    }
    wt
}

// eight probSAT weight tables, row k damped by (1 - k/8)^beta
pub fn damped_tables(cb: f64, eps: f64, beta: f64) -> Vec<u32> {
    let mut wt = vec![0u32; 8 * 256];
    for k in 0..8 {
        let dm = pow_det(1.0 - k as f64 / 8.0, beta);
        for b in 0..255 {
            wt[k * 256 + b] = (((1u64 << 22) as f64) * dm * pow_det(eps + b as f64, -cb)).max(1.0) as u32;
        }
    }
    wt
}

// State of one walker. cs[c] = (xor of the true variables' ids << 8) | number of true literals; brk[v] = number
// of clauses v alone satisfies. ul[0..len] is a superset of the unsatisfied clauses: a clause that gets satisfied
// by a flip that did not pick it stays listed until it is drawn (then it is dropped). nu is the exact count.
pub struct Walk {
    pub x: Vec<u8>,
    cs: Vec<u32>,
    brk: Vec<u8>,
    ul: Vec<u16>,
    pub len: usize,
    pub nu: usize,
    pub flips: u64,
    pub minlen: usize,
    s: u64,
}

#[derive(Clone, Copy)]
struct Wp {
    csp: *mut u32,
    bp: *mut u8,
    ulp: *mut u16,
    xp: *mut u8,
    lp: *const u16,
    rp: *const u16,
    np: *const u16,
    nc: usize,
    nd: u32,
}

// the 2*RW clause visits of one row for variable v that just flipped from xv to xv^1 (straight-line);
// $v8 = v << 8
macro_rules! visit_row {
    ($p:ident, $len:ident, $row:expr, $xv:expr, $v8:expr, $bn:ident) => {{
        let rt = $row.add(RW * ($xv ^ 1));
        let rf = $row.add(RW * $xv);
        unroll!(j, {
            let cc = *rt.add(j) as usize;
            let s = *$p.csp.add(cc);
            let n = s as u8;
            $bn += (n == 0) as u32;
            *$p.bp.add((s >> 8) as usize) -= (n == 1) as u8;
            *$p.csp.add(cc) = (s + 1) ^ $v8;
        });
        unroll!(j, {
            let cc = *rf.add(j) as usize;
            let s = (*$p.csp.add(cc) - 1) ^ $v8;
            *$p.csp.add(cc) = s;
            *$p.bp.add((s >> 8) as usize) += (s as u8 == 1) as u8;
            *$p.ulp.add($len) = cc as u16;
            $len += (s == 0) as usize;
        });
    }};
}

macro_rules! draw {
    ($s:ident) => {{
        $s ^= $s << 13;
        $s ^= $s >> 7;
        $s ^= $s << 17;
        $s.wrapping_mul(0x2545F4914F6CDD1D)
    }};
}

#[inline(always)]
unsafe fn recentre(p: Wp) {
    // every sentinel gets its own (dummy) break cell, so their updates never chain through memory
    unroll!(j, {
        *p.csp.add(p.nc + j) = SENTC | ((p.nd + j as u32) << 8);
        *p.csp.add(p.nc + RW + j) = SENTC | ((p.nd + (RW + j) as u32) << 8);
    });
}

// overflow rows of a flip: returns (len, nu)
#[inline(never)]
#[cold]
unsafe fn flip_rest(p: Wp, len0: usize, nu0: usize, v: usize, xv: usize, nx0: u16) -> (usize, usize) {
    let mut len = len0;
    let mut nu = nu0;
    let mut nx = nx0;
    while nx != NO16 {
        recentre(p);
        let row = p.rp.add(2 * RW * nx as usize);
        let mut bn = 0u32;
        let l0 = len;
        visit_row!(p, len, row, xv, (v as u32) << 8, bn);
        *p.bp.add(v) += bn as u8;
        nu = nu + (len - l0) - bn as usize;
        nx = *p.np.add(nx as usize);
    }
    recentre(p);
    (len, nu)
}

impl Walk {
    pub fn new(w: &WInst, x0: &[u8], seed: u64) -> Walk {
        let (nf, nc) = (w.nf, w.nc);
        let mut x = vec![0u8; nf + 1];
        x[..nf].copy_from_slice(&x0[..nf]);
        let mut cs = vec![SENTC; nc + 2 * RW + 1];
        let mut brk = vec![0u8; (nf + 2 * RW + 2).next_power_of_two()];
        let mut ul = vec![0u16; nc + ULPAD];
        let mut len = 0usize;
        unsafe {
            let (lp, xp) = (w.lits.as_ptr(), x.as_ptr());
            let (csp, bp, ulp) = (cs.as_mut_ptr(), brk.as_mut_ptr(), ul.as_mut_ptr());
            for4!(c, nc, {
                let l0 = *lp.add(4 * c) as u32;
                let l1 = *lp.add(4 * c + 1) as u32;
                let l2 = *lp.add(4 * c + 2) as u32;
                let t0 = (*xp.add((l0 >> 1) as usize) as u32) ^ (l0 & 1) ^ 1;
                let t1 = (*xp.add((l1 >> 1) as usize) as u32) ^ (l1 & 1) ^ 1;
                let t2 = (*xp.add((l2 >> 1) as usize) as u32) ^ (l2 & 1) ^ 1;
                let mut s = t0 ^ (t0.wrapping_neg() & ((l0 >> 1) << 8));
                s = (s + t1) ^ (t1.wrapping_neg() & ((l1 >> 1) << 8));
                s = (s + t2) ^ (t2.wrapping_neg() & ((l2 >> 1) << 8));
                *csp.add(c) = s;
                *bp.add((s >> 8) as usize) += (s as u8 == 1) as u8;
                *ulp.add(len) = c as u16;
                len += (s == 0) as usize;
            });
        }
        brk[nf] = 255;
        Walk { x, cs, brk, ul, len, nu: len, flips: 0, minlen: len, s: seed | 1 }
    }

    fn wp(&mut self, w: &WInst) -> Wp {
        Wp {
            csp: self.cs.as_mut_ptr(), bp: self.brk.as_mut_ptr(), ulp: self.ul.as_mut_ptr(), xp: self.x.as_mut_ptr(),
            lp: w.lits.as_ptr(), rp: w.rows.as_ptr(), np: w.next.as_ptr(), nc: w.nc, nd: w.nf as u32 + 1,
        }
    }

    // up to n flips; stops when solved (nu == 0)
    pub fn run(&mut self, w: &WInst, wt: &[u32; 256], n: u64) {
        if self.nu == 0 || n == 0 {
            return;
        }
        let p = self.wp(w);
        let wp = wt.as_ptr();
        let nc = w.nc;
        let mut len = self.len;
        let mut nu = self.nu;
        let mut left = n;
        let mut s = self.s;
        let mut mn = self.minlen;
        unsafe {
            'outer: loop {
                // service: sentinels back to the centre, list bounded, draw until an unsatisfied clause comes up
                recentre(p);
                mn = mn.min(nu);
                if len > nc {
                    len = 0;
                    for c in 0..nc {
                        *p.ulp.add(len) = c as u16;
                        len += (*p.csp.add(c) as u8 == 0) as usize;
                    }
                }
                let mut idx;
                let mut c;
                loop {
                    idx = rng_range((draw!(s) >> 32) as u32, len);
                    c = *p.ulp.add(idx) as usize;
                    if *p.csp.add(c) as u8 == 0 {
                        break;
                    }
                    len -= 1;
                    *p.ulp.add(idx) = *p.ulp.add(len);
                }
                // one flip per iteration, straight-line
                'hot: loop {
                    let r = draw!(s);
                    len -= 1;
                    *p.ulp.add(idx) = *p.ulp.add(len);
                    let l0 = *p.lp.add(4 * c) as u32;
                    let l1 = *p.lp.add(4 * c + 1) as u32;
                    let l2 = *p.lp.add(4 * c + 2) as u32;
                    let w0 = *wp.add(*p.bp.add((l0 >> 1) as usize) as usize);
                    let w1 = *wp.add(*p.bp.add((l1 >> 1) as usize) as usize);
                    let w2 = *wp.add(*p.bp.add((l2 >> 1) as usize) as usize);
                    let t = (((r >> 32) * (w0 + w1 + w2) as u64) >> 32) as u32;
                    let s1 = (t >= w0) as u32;
                    let s2 = (t >= w0 + w1) as u32;
                    let l = l0 ^ ((l0 ^ l1) & s1.wrapping_neg()) ^ ((l1 ^ l2) & s2.wrapping_neg());
                    let v = (l >> 1) as usize;
                    let xv = *p.xp.add(v) as usize;
                    *p.xp.add(v) = (xv ^ 1) as u8;
                    let mut bn = 0u32;
                    let row = p.rp.add(2 * RW * v);
                    let lb = len;
                    visit_row!(p, len, row, xv, (v as u32) << 8, bn);
                    *p.bp.add(v) = bn as u8;
                    nu = nu + (len - lb) - bn as usize;
                    left -= 1;
                    let nx = *p.np.add(v);
                    idx = rng_range(r as u32, len);
                    c = *p.ulp.add(idx) as usize;
                    let stale = (*p.csp.add(c) as u8 != 0) as usize;
                    let rare = (nx != NO16) as usize | (nu == 0) as usize | (left & 63 == 0) as usize;
                    if (stale | rare) != 0 {
                        if rare == 0 {
                            // only a listed clause that is satisfied by now: drop it and draw again
                            loop {
                                len -= 1;
                                *p.ulp.add(idx) = *p.ulp.add(len);
                                idx = rng_range((draw!(s) >> 32) as u32, len);
                                c = *p.ulp.add(idx) as usize;
                                if *p.csp.add(c) as u8 == 0 {
                                    continue 'hot;
                                }
                            }
                        }
                        if nx != NO16 {
                            let (a, b) = flip_rest(p, len, nu, v, xv, nx);
                            len = a;
                            nu = b;
                        }
                        if nu == 0 || left == 0 {
                            break 'outer;
                        }
                        continue 'outer;
                    }
                }
            }
        }
        self.flips += n - left;
        self.len = len;
        self.nu = nu;
        self.s = s;
        self.minlen = mn.min(nu);
    }

    // up to n flips with a weight-table row per variable: weight of v = wt[off[v] + break(v)]
    pub fn run_damped(&mut self, w: &WInst, wt: &[u32], off: &[u16], n: u64) {
        self.run_g::<true>(w, wt, off, n);
    }

    #[inline(always)]
    fn run_g<const D: bool>(&mut self, w: &WInst, wt: &[u32], off: &[u16], n: u64) {
        if self.nu == 0 || n == 0 {
            return;
        }
        let p = self.wp(w);
        let wp = wt.as_ptr();
        let op = off.as_ptr();
        let nc = w.nc;
        let mut len = self.len;
        let mut nu = self.nu;
        let mut left = n;
        let mut s = self.s;
        let mut mn = self.minlen;
        unsafe {
            'outer: loop {
                // service: sentinels back to the centre, list bounded, draw until an unsatisfied clause comes up
                recentre(p);
                mn = mn.min(nu);
                if len > nc {
                    len = 0;
                    for c in 0..nc {
                        *p.ulp.add(len) = c as u16;
                        len += (*p.csp.add(c) as u8 == 0) as usize;
                    }
                }
                let mut idx;
                let mut c;
                loop {
                    idx = rng_range((draw!(s) >> 32) as u32, len);
                    c = *p.ulp.add(idx) as usize;
                    if *p.csp.add(c) as u8 == 0 {
                        break;
                    }
                    len -= 1;
                    *p.ulp.add(idx) = *p.ulp.add(len);
                }
                // one flip per iteration, straight-line
                'hot: loop {
                    let r = draw!(s);
                    len -= 1;
                    *p.ulp.add(idx) = *p.ulp.add(len);
                    let l0 = *p.lp.add(4 * c) as u32;
                    let l1 = *p.lp.add(4 * c + 1) as u32;
                    let l2 = *p.lp.add(4 * c + 2) as u32;
                    let (v0, v1, v2) = ((l0 >> 1) as usize, (l1 >> 1) as usize, (l2 >> 1) as usize);
                    let (w0, w1, w2) = if D {
                        (
                            *wp.add(*op.add(v0) as usize + *p.bp.add(v0) as usize),
                            *wp.add(*op.add(v1) as usize + *p.bp.add(v1) as usize),
                            *wp.add(*op.add(v2) as usize + *p.bp.add(v2) as usize),
                        )
                    } else {
                        (*wp.add(*p.bp.add(v0) as usize), *wp.add(*p.bp.add(v1) as usize), *wp.add(*p.bp.add(v2) as usize))
                    };
                    let t = (((r >> 32) * (w0 + w1 + w2) as u64) >> 32) as u32;
                    let s1 = (t >= w0) as u32;
                    let s2 = (t >= w0 + w1) as u32;
                    let l = l0 ^ ((l0 ^ l1) & s1.wrapping_neg()) ^ ((l1 ^ l2) & s2.wrapping_neg());
                    let v = (l >> 1) as usize;
                    let xv = *p.xp.add(v) as usize;
                    *p.xp.add(v) = (xv ^ 1) as u8;
                    let mut bn = 0u32;
                    let row = p.rp.add(2 * RW * v);
                    let lb = len;
                    visit_row!(p, len, row, xv, (v as u32) << 8, bn);
                    *p.bp.add(v) = bn as u8;
                    nu = nu + (len - lb) - bn as usize;
                    left -= 1;
                    let nx = *p.np.add(v);
                    idx = rng_range(r as u32, len);
                    c = *p.ulp.add(idx) as usize;
                    let stale = (*p.csp.add(c) as u8 != 0) as usize;
                    let rare = (nx != NO16) as usize | (nu == 0) as usize | (left & 63 == 0) as usize;
                    if (stale | rare) != 0 {
                        if rare == 0 {
                            // only a listed clause that is satisfied by now: drop it and draw again
                            loop {
                                len -= 1;
                                *p.ulp.add(idx) = *p.ulp.add(len);
                                idx = rng_range((draw!(s) >> 32) as u32, len);
                                c = *p.ulp.add(idx) as usize;
                                if *p.csp.add(c) as u8 == 0 {
                                    continue 'hot;
                                }
                            }
                        }
                        if nx != NO16 {
                            let (a, b) = flip_rest(p, len, nu, v, xv, nx);
                            len = a;
                            nu = b;
                        }
                        if nu == 0 || left == 0 {
                            break 'outer;
                        }
                        continue 'outer;
                    }
                }
            }
        }
        self.flips += n - left;
        self.len = len;
        self.nu = nu;
        self.s = s;
        self.minlen = mn.min(nu);
    }
}

// Returns a satisfying assignment (one byte per variable) if a stage finds one.
pub fn run_small(inst: &Inst, lp: &Params, p: &SParams, rng: &mut SmallRng, st: &mut Stats) -> Option<Vec<u8>> {
    let nv = inst.nv;
    let t0 = now();
    // screen
    let mut sq = Sq::new(inst, p.scr_c);
    let mut conv = false;
    let mut s0 = 0f64;
    let mut at = usize::MAX; // sweep count of the estimate in s0
    for &(k, m) in p.scr.iter() {
        if conv || k <= sq.sweeps || k >= p.it0 {
            continue;
        }
        conv = sq.converge(k - sq.sweeps, p.eps);
        s0 = sq.estimate();
        at = sq.sweeps;
        if !conv && s0 < p.cut - m {
            st.sp_it = sq.sweeps;
            st.s0 = s0;
            st.t_sp += since(t0);
            return None;
        }
    }
    if !conv && sq.sweeps < p.it0 {
        conv = sq.converge(p.it0 - sq.sweeps, p.eps);
    }
    if at != sq.sweeps {
        s0 = sq.estimate();
    }
    st.sp_it = sq.sweeps;
    st.s0 = s0;
    st.conv = conv;
    st.t_sp += since(t0);
    if s0 < p.cut {
        return None;
    }
    let mut spr: Option<Sp> = None;
    let mut spr_var = u32::MAX;
    let mut lpv = lp.clone();
    let mut w: Option<WInst> = None;
    let mut wt = [0u32; 256];
    let mut wt_cb = -1.0f64;
    let mut wd: Vec<u32> = Vec::new();
    let mut wd_cb = -1.0f64;
    let mut off = vec![0u16; nv + 1];
    let mut pol0: Vec<u8> = Vec::new();
    let mut found: Option<Vec<u8>> = None;
    for (si, g) in p.stages.iter().enumerate() {
        if g.flips == 0 || s0 < g.smin || s0 >= g.smax {
            continue;
        }
        let t1 = now();
        let cb;
        let mut sp_it_now = 0usize;
        if g.kind == 1 {
            if spr.is_none() || spr_var != g.var {
                lpv = lp.clone();
                if g.var >= 1 && (g.var as usize) <= p.vars.len() {
                    let v = p.vars[g.var as usize - 1];
                    lpv.g0 = v.g0;
                    lpv.grate = v.grate;
                    lpv.lam = v.lam;
                    lpv.oms = v.oms;
                    lpv.sp_stall = v.stall;
                    lpv.sp_maxit = v.maxit;
                    lpv.sortc = v.sortc;
                    lpv.gmax = v.gmax;
                }
                spr = Some(Sp::new(inst, &lpv, rng));
                spr_var = g.var;
            }
            let e = spr.as_mut().unwrap();
            let it_before = e.it;
            e.run(inst, &lpv, g.a as usize, st);
            st.sp_tot += e.it - it_before;
            st.t_sp += since(t1);
            if e.best_u > g.a as usize {
                if DIAG {
                    st.hist.push_str(&format!("[1 {} it{} u{} skip]", g.a, e.it, e.best_u));
                }
                continue; // threshold not reached (stalled): nothing new to walk from
            }
            cb = if g.cb > 0.0 { g.cb } else { lp.cbf };
            sp_it_now = e.it;
        } else {
            cb = if g.cb > 0.0 { g.cb } else { p.cb };
            if pol0.is_empty() {
                // the walk starts from the polarities of the converged surveys
                if !conv && sq.sweeps < 400 {
                    sq.converge(400 - sq.sweeps, 0.01);
                }
                sq.refresh();
                pol0 = sq.polarity();
                if DIAG {
                    st.hist.push_str(&format!("sc{:.3} ", sq.complexity()));
                }
            }
            st.t_sp += since(t1);
        }
        if w.is_none() {
            w = Some(WInst::build(inst));
        }
        let wi = w.as_ref().unwrap();
        st.stage = si + 1;
        st.stage_nf = wi.nf;
        let t2 = now();
        let damped = g.kind == 1 && p.wbeta > 0.0;
        if damped {
            if cb != wd_cb {
                wd = damped_tables(cb, p.eps_w, p.wbeta);
                wd_cb = cb;
            }
            spr.as_ref().unwrap().damp_rows(&mut off);
        } else if cb != wt_cb {
            wt = weight_table(cb, p.eps_w);
            wt_cb = cb;
        }
        let x0: &[u8] = if g.kind == 1 { &spr.as_ref().unwrap().best } else { &pol0 };
        let mut wk = Walk::new(wi, x0, rng.gen::<u64>());
        let adv = |wk: &mut Walk, n: u64| {
            if damped {
                wk.run_damped(wi, &wd, &off, n);
            } else {
                wk.run(wi, &wt, n);
            }
        };
        let u_start = wk.nu;
        if g.kind == 1 {
            // check points at multiples of 64 flips fall on the walk's own service points, so a walk that is not
            // given up runs exactly as an unbroken one
            let mut done = 0u64;
            for &(k, m) in p.sgu.iter() {
                let t = 1u64 << k.clamp(6, 62);
                if t >= g.flips || t <= done {
                    continue;
                }
                adv(&mut wk, t - done);
                done = t;
                if wk.nu == 0 || wk.minlen > m {
                    done = g.flips;
                    break;
                }
            }
            if wk.nu != 0 && done < g.flips {
                adv(&mut wk, g.flips - done);
            }
        } else {
            // long walk with check points (2^k flips, most unsatisfied clauses allowed to go on)
            let mut done = 0u64;
            for &(k, m) in p.gu.iter() {
                let t = (1u64 << k.min(62)).min(g.flips);
                if t <= done {
                    continue;
                }
                wk.run(wi, &wt, t - done);
                done = t;
                if DIAG {
                    st.hist.push_str(&format!("m{}:{} ", k, wk.minlen));
                }
                if wk.nu == 0 || wk.minlen > m {
                    done = g.flips;
                    break;
                }
            }
            if wk.nu != 0 && done < g.flips {
                wk.run(wi, &wt, g.flips - done);
            }
        }
        st.flips += wk.flips;
        st.minlen = wk.minlen;
        st.t_sls += since(t2);
        if DIAG {
            st.hist.push_str(&format!("[{} {} nf{} u{} fl{} min{} ok{} it{}]", g.kind, g.a, wi.nf, u_start, wk.flips, wk.minlen, (wk.nu == 0) as u8, if g.kind == 1 { sp_it_now } else { sq.sweeps }));
        }
        if wk.nu == 0 {
            let xo = wk.x[..nv].to_vec();
            if DIAG && p.noexit != 0 {
                found = Some(xo);
                continue;
            }
            return Some(xo);
        }
    }
    found
}

const RS_FLIPS: u64 = 16_000_000;
const RS_MAX: usize = 40;

pub fn run(ch: &Challenge, p: &Params, sp_small: Option<&SParams>) -> (Vec<bool>, bool, Stats) {
    let mut st = Stats::default();
    let t0 = now();
    let inst = build(ch, sp_small.is_none());
    let mut rng = SmallRng::from_seed(ch.seed);
    st.t_build = since(t0);
    if let Some(sp) = sp_small {
        return match run_small(&inst, p, sp, &mut rng, &mut st) {
            Some(x) => (x.iter().map(|&b| b == 1).collect(), true, st),
            None => (vec![false; inst.nv], false, st),
        };
    }
    let mut x = vec![0u8; inst.nvx];
    let mut ok = false;
    if p.sp {
        let t1 = now();
        let mut sp = Sp::new(&inst, p, &mut rng);
        st.t_sp += since(t1);
        let stages = [(p.u1, p.f1), (p.u2, p.f2), (p.u3, p.f3), (0, p.max_flips)];
        // n_vars=100000 staged track (ratio 4200): the last staged walk is cut at RS_FLIPS flips and the whole
        // SP + walk is redone from fresh random surveys (up to RS_MAX times) instead of walking on
        let rs = inst.nv >= 50_000 && p.f2 > 0 && p.f3 > RS_FLIPS;
        let mut att = 0usize;
        let mut k = 0usize;
        while k < 4 {
            let (u, mut f) = stages[k];
            if f == 0 {
                k += 1;
                continue;
            }
            if rs && att < RS_MAX {
                if k == 2 {
                    f = RS_FLIPS;
                } else if k == 3 {
                    att += 1;
                    sp = Sp::new(&inst, p, &mut rng);
                    k = 0;
                    continue;
                }
            }
            st.stage = k + 1;
            let t1 = now();
            if k < 3 {
                sp.run(&inst, p, u, &mut st);
            }
            x.copy_from_slice(&sp.best);
            for d in inst.nv..inst.nvx {
                x[d] = 0;
            }
            let conf = sp.conf();
            st.t_sp += since(t1);
            let t2 = now();
            let solved = probsat(&inst, p.cbf, p.eps, p.beta, p.beta_flips, Some(&conf), &mut x, &mut rng, f, &mut st);
            st.t_sls += since(t2);
            if solved {
                ok = true;
                break;
            }
            k += 1;
        }
    } else {
        for v in 0..inst.nv {
            let (a, b) = (inst.deg[2 * v + 1], inst.deg[2 * v]);
            x[v] = (if a == b { rng.gen::<bool>() } else { a > b }) as u8;
        }
        let t2 = now();
        ok = probsat(&inst, p.cb, p.eps, 0.0, 0, None, &mut x, &mut rng, p.max_flips, &mut st);
        st.t_sls += since(t2);
    }
    (x[..inst.nv].iter().map(|&b| b == 1).collect(), ok, st)
}

pub fn stats_json(ok: bool, st: &Stats) -> String {
    format!(
        "{{\"ok\":{},\"sp_it\":{},\"sp_u\":{},\"flips\":{},\"stage\":{},\"n_chk\":{},\"t_build\":{:.4},\"t_sp\":{:.4},\"t_sls\":{:.4},\"t_cl\":{:.4},\"s0\":{:.3},\"conv\":{},\"sp_tot\":{},\"stage_nf\":{},\"minlen\":{},\"sp_blk\":{},\"sp_nfz\":{},\"hist\":\"{}\"}}",
        ok, st.sp_it, st.sp_u, st.flips, st.stage, st.n_chk, st.t_build, st.t_sp, st.t_sls, st.t_cl, st.s0, st.conv, st.sp_tot, st.stage_nf, st.minlen, st.sp_blk, st.sp_nfz, st.hist
    )
}

pub fn help() {
    println!("sat_lumen_walk: send null (or {{}}) on every track. On the ratio=4267 tracks {{\"line\": L}} selects the preset for a qualifying line of L solved nonces out of 13 (default: 6 / 5 / 4 at n_vars 5000 / 7500 / 10000). Other keys are for experiments, see README.");
}

pub fn is_small(nv: usize, nc: usize) -> bool {
    nv < 50_000 && nc as f64 / nv.max(1) as f64 > 4.0 && WInst::fits(nv, nc)
}

// Settings of a run: track defaults, the preset of the requested line, then single keys from the hyperparameters.
pub fn configure(nv: usize, nc: usize, hyperparameters: &Option<Map<String, Value>>) -> (Params, SParams, bool) {
    let mut p = Params::for_track(nv, nc);
    let line = hyperparameters.as_ref().and_then(|hp| hp.get("line")).and_then(|v| v.as_f64()).map_or(0, |x| x as i64);
    let mut sp = SParams::for_track(nv, nc, line);
    let mut small = is_small(nv, nc);
    if let Some(hp) = hyperparameters {
        p.apply(hp);
        sp.apply(hp);
        if hp.contains_key("sp") {
            small = false; // plain walk from the majority polarity instead of the screen + portfolio
        }
    }
    (p, sp, small)
}

pub fn solve_challenge(
    challenge: &Challenge,
    save_solution: &dyn Fn(&Solution) -> Result<()>,
    hyperparameters: &Option<Map<String, Value>>,
) -> Result<()> {
    let (nv, nc) = (challenge.num_variables, challenge.clauses.len());
    // a full-length assignment is on disk before any heavy work
    save_solution(&Solution { variables: vec![false; nv] })?;
    let (p, sp, small) = configure(nv, nc, hyperparameters);
    let (x, ok, st) = run(challenge, &p, if small { Some(&sp) } else { None });
    if DIAG {
        eprintln!("DIAG {}", stats_json(ok, &st));
    }
    if ok {
        save_solution(&Solution { variables: x })?;
    }
    Ok(())
}
