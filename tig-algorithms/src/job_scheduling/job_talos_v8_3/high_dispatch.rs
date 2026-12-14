// Adapted from testing, krakatoa_talos (C007 a067), ember_high and ember_fjsp_engine.
#![allow(dead_code)]
use anyhow::Result;
use rand::{rngs::SmallRng, Rng, SeedableRng};
use tig_challenges::job_scheduling::*;

use crate::{seeded_hasher, HashMap};

pub(super) mod hybrid_engine {
pub mod model {
use tig_challenges::job_scheduling::Challenge;

pub struct Model {
    pub n_jobs: usize,
    pub n_machines: usize,
    pub n_ops: usize,
    pub job_base: Vec<u32>,
    pub job_len: Vec<u32>,
    pub opt_lo: Vec<u32>,
    pub opt_hi: Vec<u32>,
    pub opts: Vec<(u32, u32)>,
}

impl Model {
    pub fn build(challenge: &Challenge) -> Model {
        let n_jobs = challenge.num_jobs;
        let n_machines = challenge.num_machines;

        let mut job_prod = Vec::with_capacity(n_jobs);
        for (product, count) in challenge.jobs_per_product.iter().enumerate() {
            for _ in 0..*count {
                job_prod.push(product);
            }
        }

        let prod_len: Vec<usize> = challenge
            .product_processing_times
            .iter()
            .map(|ops| ops.len())
            .collect();

        let mut prod_opts: Vec<Vec<Vec<(u32, u32)>>> = Vec::with_capacity(prod_len.len());
        for ops in challenge.product_processing_times.iter() {
            let mut per_pos = Vec::with_capacity(ops.len());
            for op in ops.iter() {
                let mut row = vec![u32::MAX; n_machines];
                for (&m, &t) in op.iter() {
                    if m < n_machines { row[m] = t; }
                }
                let mut e: Vec<(u32, u32)> = Vec::with_capacity(op.len());
                for (m, &t) in row.iter().enumerate() {
                    if t != u32::MAX { e.push((m as u32, t)); }
                }
                per_pos.push(e);
            }
            prod_opts.push(per_pos);
        }

        let mut job_base = Vec::with_capacity(n_jobs);
        let mut job_len = Vec::with_capacity(n_jobs);
        let mut n_ops = 0usize;
        let mut opt_lo = Vec::new();
        let mut opt_hi = Vec::new();
        let mut opts: Vec<(u32, u32)> = Vec::new();

        for j in 0..n_jobs {
            let p = job_prod[j];
            job_base.push(n_ops as u32);
            job_len.push(prod_len[p] as u32);
            for k in 0..prod_len[p] {
                n_ops += 1;
                opt_lo.push(opts.len() as u32);
                opts.extend_from_slice(&prod_opts[p][k]);
                opt_hi.push(opts.len() as u32);
            }
        }

        Model {
            n_jobs,
            n_machines,
            n_ops,
            job_base,
            job_len,
            opt_lo,
            opt_hi,
            opts,
        }
    }

    #[inline]
    pub fn dur_on(&self, o: usize, m: u32) -> Option<u32> {
        let lo = self.opt_lo[o] as usize;
        let hi = self.opt_hi[o] as usize;
        for i in lo..hi {
            if self.opts[i].0 == m {
                return Some(self.opts[i].1);
            }
        }
        None
    }

    #[inline]
    pub fn n_opts(&self, o: usize) -> usize {
        (self.opt_hi[o] - self.opt_lo[o]) as usize
    }
}
}

pub mod graph {
use super::model::Model;

pub const NONE: i32 = -1;

const R_HEAD: usize = 0;
const R_DUR: usize = 1;
const R_QEND: usize = 2;
const R_JN: usize = 3;
const R_JP: usize = 4;
const R_MN: usize = 5;
const R_MP: usize = 6;
const R_ORD: usize = 7;
const R_JN_ORD: usize = 8;
const R_MN_ORD: usize = 9;
const R_JP_ORD: usize = 10;
const R_MP_ORD: usize = 11;
const R_JN_S: usize = 12;
const R_JP_S: usize = 13;
const R_MN_S: usize = 14;
const R_MP_S: usize = 15;
const RNONE: u32 = u32::MAX;

#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct Rec([u32; 16]);

#[inline(always)]
#[allow(dead_code)]
fn wake_rank(w: &mut u64, dbits: *mut u64, wi: usize, rank: usize) {
    let bit = 1u64 << (rank & 63);
    let word = rank >> 6;
    let same = (word == wi) as u64;
    *w |= bit & same.wrapping_neg();
    unsafe {
        *dbits.add(word) |= bit & same.wrapping_sub(1);
    }
}

pub struct Graph {
    pub n_ops: usize,
    pub n_mach: usize,
    pub jnext: Vec<i32>,
    pub jprev: Vec<i32>,
    pub mach: Vec<u32>,
    pub dur: Vec<u32>,
    pub mseq: Vec<Vec<u32>>,
    pub mpos: Vec<u32>,

    indeg: Vec<u8>,
    indeg_full: Vec<u8>,
    topo: Vec<u32>,
    stack: Vec<u32>,
    pub head: Vec<u32>,
    pub qend: Vec<u32>,
    mnx: Vec<i32>,
    mpv: Vec<i32>,
    rec: Vec<Rec>,
    pub makespan: u32,

    ord: Vec<u32>,
    oat: Vec<u32>,
    markf: Vec<u32>,
    markb: Vec<u32>,
    pk_stamp: u32,
    pk_stk: Vec<u32>,
    pk_df: Vec<u32>,
    pk_db: Vec<u32>,
    pk_pool: Vec<u32>,
    seed: Vec<u32>,
    seed_n: usize,
    sdup: Vec<u32>,
    sstamp: u32,
    qseed: Vec<u32>,
    qseed_n: usize,
    qdup: Vec<u32>,
    qstamp: u32,
    dbits: Vec<u64>,
    mbase: Vec<u32>,
    critbits: Vec<u64>,
    cstamp: Vec<u32>,
    cstamp_cur: u32,
    cqueue: Vec<u32>,
    job_last: Vec<u32>,
    full: bool,
    full_q: bool,
    cyc: bool,
    pub chg: Vec<u32>,
    pub chg_n: usize,
    pub chg_full: bool,
    out_head: usize,
    out_hend: usize,
    out_qend: usize,
}

impl Graph {
    pub fn new(md: &Model) -> Graph {
        let n = md.n_ops;
        let mut jnext = vec![NONE; n];
        let mut jprev = vec![NONE; n];
        for j in 0..md.n_jobs {
            let base = md.job_base[j] as usize;
            let len = md.job_len[j] as usize;
            for k in 0..len {
                let o = base + k;
                if k + 1 < len {
                    jnext[o] = (o + 1) as i32;
                }
                if k > 0 {
                    jprev[o] = (o - 1) as i32;
                }
            }
        }
        let mut job_last: Vec<u32> = Vec::with_capacity(md.n_jobs);
        for o in 0..n {
            if jnext[o] == NONE {
                job_last.push(o as u32);
            }
        }
        let mut indeg_full = vec![1u8; n];
        for o in 0..n {
            if jprev[o] != NONE {
                indeg_full[o] = 2;
            }
        }
        let sent = n as u32;
        let srank = (((n + 63) / 64) * 64) as u32;
        let mut rec: Vec<Rec> = Vec::with_capacity(n + 1);
        for o in 0..n {
            rec.push(Rec([
                0,
                0,
                0,
                jnext[o] as u32,
                jprev[o] as u32,
                RNONE,
                RNONE,
                0,
                0,
                srank,
                0,
                srank,
                if jnext[o] == NONE {
                    sent
                } else {
                    jnext[o] as u32
                },
                if jprev[o] == NONE {
                    sent
                } else {
                    jprev[o] as u32
                },
                sent,
                sent,
            ]));
        }
        rec.push(Rec([
            0, 0, 0, RNONE, RNONE, RNONE, RNONE, srank, srank, srank, srank, srank, sent, sent,
            sent, sent,
        ]));
        Graph {
            n_ops: n,
            n_mach: md.n_machines,
            jnext,
            jprev,
            mach: vec![0; n],
            dur: vec![0; n],
            mseq: vec![Vec::new(); md.n_machines],
            mpos: vec![0; n],
            indeg: vec![0; n],
            indeg_full,
            topo: vec![0; n],
            stack: vec![0; n],
            head: vec![0; n],
            qend: vec![0; n],
            mnx: vec![NONE; n],
            mpv: vec![NONE; n],
            rec,
            makespan: u32::MAX,
            ord: vec![0; n],
            oat: vec![0; n],
            markf: vec![0; n],
            markb: vec![0; n],
            pk_stamp: 1,
            pk_stk: vec![0; n + 1],
            pk_df: vec![0; n + 1],
            pk_db: vec![0; n + 1],
            pk_pool: vec![0; 2 * n + 2],
            seed: vec![0; n + 1],
            seed_n: 0,
            sdup: vec![0; n],
            sstamp: 1,
            qseed: vec![0; n + 1],
            qseed_n: 0,
            qdup: vec![0; n],
            qstamp: 1,
            dbits: vec![0; (n + 63) / 64 + 1],
            mbase: vec![0; md.n_machines + 1],
            critbits: vec![0; (n + 63) / 64],
            cstamp: vec![0; n],
            cstamp_cur: 0,
            cqueue: vec![0; n],
            job_last,
            full: true,
            full_q: true,
            cyc: false,
            chg: vec![0; 4 * n + 4],
            chg_n: 0,
            chg_full: true,
            out_head: 0,
            out_hend: 0,
            out_qend: 0,
        }
    }

    pub fn bind_mirror(&mut self, head: *mut u32, hend: *mut u32, qend: *mut u32) {
        self.out_head = head as usize;
        self.out_hend = hend as usize;
        self.out_qend = qend as usize;
    }

    pub fn clear_mirror(&mut self) {
        self.out_head = 0;
        self.out_hend = 0;
        self.out_qend = 0;
    }

    #[inline(always)]
    fn sent_rank(&self) -> u32 {
        (((self.n_ops + 63) / 64) * 64) as u32
    }

    #[inline(always)]
    fn rec_rend(&self, o: usize) -> u32 {
        let r = unsafe { self.rec.get_unchecked(o) }.0;
        r[R_HEAD] + r[R_DUR]
    }
    #[inline(always)]
    fn rec_qend(&self, o: usize) -> u32 {
        unsafe { self.rec.get_unchecked(o) }.0[R_QEND]
    }
    #[inline(always)]
    fn rec_rp(&self, x: i32) -> u32 {
        if x == NONE {
            0
        } else {
            self.rec_rend(x as usize)
        }
    }
    #[inline(always)]
    fn rec_qp(&self, x: i32) -> u32 {
        if x == NONE {
            0
        } else {
            self.rec_qend(x as usize)
        }
    }
    #[inline(always)]
    pub fn ins_rend(&self, o: usize) -> u32 {
        self.rec_rend(o)
    }
    #[inline(always)]
    pub fn ins_qend(&self, o: usize) -> u32 {
        self.rec_qend(o)
    }
    #[inline(always)]
    pub fn ins_rp(&self, x: i32) -> u32 {
        self.rec_rp(x)
    }
    #[inline(always)]
    pub fn ins_qp(&self, x: i32) -> u32 {
        self.rec_qp(x)
    }

    #[inline]
    pub fn mnext(&self, o: usize) -> i32 {
        self.mnx[o]
    }

    #[inline]
    pub fn mprev(&self, o: usize) -> i32 {
        self.mpv[o]
    }

    pub fn load_schedule(&mut self, md: &Model, sched: &[Vec<(usize, u32)>]) -> bool {
        self.full = true;
        self.full_q = true;
        self.cyc = false;
        if sched.len() != md.n_jobs {
            return false;
        }
        for s in self.mseq.iter_mut() {
            s.clear();
        }
        let mut tmp: Vec<Vec<(u32, u32)>> = vec![Vec::new(); self.n_mach];
        for j in 0..md.n_jobs {
            let base = md.job_base[j] as usize;
            let len = md.job_len[j] as usize;
            if sched[j].len() != len {
                return false;
            }
            for k in 0..len {
                let o = base + k;
                let (m, st) = sched[j][k];
                if m >= self.n_mach {
                    return false;
                }
                let d = match md.dur_on(o, m as u32) {
                    Some(d) => d,
                    None => return false,
                };
                self.mach[o] = m as u32;
                self.dur[o] = d;
                self.rec[o].0[R_DUR] = d;
                tmp[m].push((st, o as u32));
            }
        }
        for m in 0..self.n_mach {
            tmp[m].sort_unstable();
            for (i, &(_, o)) in tmp[m].iter().enumerate() {
                self.mseq[m].push(o);
                self.mpos[o as usize] = i as u32;
            }
        }
        self.relink_all();
        true
    }

    #[inline]
    fn relink(&mut self, m: usize, lo: usize, hi: usize) {
        let len = self.mseq[m].len();
        if len == 0 {
            return;
        }
        let hi = if hi >= len { len - 1 } else { hi };
        let mut i = lo;
        while i <= hi {
            let o = self.mseq[m][i] as usize;
            let nx = if i + 1 < len {
                self.mseq[m][i + 1] as i32
            } else {
                NONE
            };
            let pv = if i > 0 {
                self.mseq[m][i - 1] as i32
            } else {
                NONE
            };
            self.mnx[o] = nx;
            self.mpv[o] = pv;
            self.rec[o].0[R_MN] = nx as u32;
            self.rec[o].0[R_MP] = pv as u32;
            let srank = self.sent_rank();
            let sent = self.n_ops as u32;
            self.rec[o].0[R_MN_ORD] = if nx == NONE {
                srank
            } else {
                self.ord[nx as usize]
            };
            self.rec[o].0[R_MP_ORD] = if pv == NONE {
                srank
            } else {
                self.ord[pv as usize]
            };
            self.rec[o].0[R_MN_S] = if nx == NONE { sent } else { nx as u32 };
            self.rec[o].0[R_MP_S] = if pv == NONE { sent } else { pv as u32 };
            self.touch(o);
            i += 1;
        }
    }

    fn relink_all(&mut self) {
        for m in 0..self.n_mach {
            let len = self.mseq[m].len();
            if len > 0 {
                self.relink(m, 0, len - 1);
            }
        }
    }

    #[cfg(debug_assertions)]
    fn links_consistent(&self) -> bool {
        let n = self.n_ops;
        let mut mnx = vec![NONE; n];
        let mut mpv = vec![NONE; n];
        let mut seen = vec![false; n];
        for m in 0..self.n_mach {
            let s = &self.mseq[m];
            for i in 0..s.len() {
                let o = s[i] as usize;
                if seen[o] || self.mpos[o] as usize != i || self.mach[o] as usize != m {
                    return false;
                }
                seen[o] = true;
                mnx[o] = if i + 1 < s.len() {
                    s[i + 1] as i32
                } else {
                    NONE
                };
                mpv[o] = if i > 0 { s[i - 1] as i32 } else { NONE };
            }
        }
        seen.iter().all(|&b| b) && mnx == self.mnx && mpv == self.mpv
    }

    #[cfg(not(debug_assertions))]
    #[inline(always)]
    fn links_consistent(&self) -> bool {
        true
    }

    #[cfg(debug_assertions)]
    fn debug_check_rec(&self) -> bool {
        let srank = self.sent_rank();
        let sent = self.n_ops as u32;
        for o in 0..self.n_ops {
            let r = &self.rec[o].0;
            if r[R_HEAD] != self.head[o]
                || r[R_DUR] != self.dur[o]
                || r[R_QEND] != self.qend[o]
                || r[R_JN] != self.jnext[o] as u32
                || r[R_JP] != self.jprev[o] as u32
                || r[R_MN] != self.mnx[o] as u32
                || r[R_MP] != self.mpv[o] as u32
                || r[R_ORD] != self.ord[o]
                || r[R_JN_ORD]
                    != (if self.jnext[o] == NONE {
                        srank
                    } else {
                        self.ord[self.jnext[o] as usize]
                    })
                || r[R_MN_ORD]
                    != (if self.mnx[o] == NONE {
                        srank
                    } else {
                        self.ord[self.mnx[o] as usize]
                    })
                || r[R_JP_ORD]
                    != (if self.jprev[o] == NONE {
                        srank
                    } else {
                        self.ord[self.jprev[o] as usize]
                    })
                || r[R_MP_ORD]
                    != (if self.mpv[o] == NONE {
                        srank
                    } else {
                        self.ord[self.mpv[o] as usize]
                    })
                || r[R_JN_S]
                    != (if self.jnext[o] == NONE {
                        sent
                    } else {
                        self.jnext[o] as u32
                    })
                || r[R_JP_S]
                    != (if self.jprev[o] == NONE {
                        sent
                    } else {
                        self.jprev[o] as u32
                    })
                || r[R_MN_S]
                    != (if self.mnx[o] == NONE {
                        sent
                    } else {
                        self.mnx[o] as u32
                    })
                || r[R_MP_S]
                    != (if self.mpv[o] == NONE {
                        sent
                    } else {
                        self.mpv[o] as u32
                    })
            {
                return false;
            }
        }
        true
    }

    #[cfg(not(debug_assertions))]
    #[inline(always)]
    fn debug_check_rec(&self) -> bool {
        true
    }

    pub fn evaluate(&mut self) -> Option<u32> {
        self.evaluate_impl::<false>()
    }

    pub fn evaluate_tracked(&mut self) -> Option<u32> {
        self.evaluate_impl::<true>()
    }

    #[allow(dead_code)]
    pub fn evaluate_js(&mut self) -> Option<u32> {
        if self.full {
            return self.evaluate_full();
        }
        if self.cyc {
            self.cyc = false;
            self.makespan = u32::MAX;
            return None;
        }
        self.eval_incr_js()
    }

    #[allow(dead_code)]
    pub fn compute_tails_js(&mut self) {
        if self.full_q {
            self.tails_full();
            return;
        }
        self.compute_tails_js_incr();
    }

    fn compute_tails_js_incr(&mut self) {
        if self.qseed_n == 0 {
            return;
        }
        let nw = (self.n_ops + 63) / 64;
        self.dbits[..nw].fill(0);
        let mut hi = 0usize;
        for k in 0..self.qseed_n {
            let o = self.qseed[k] as usize;
            let r = self.rec[o].0[R_ORD] as usize;
            self.dbits[r >> 6] |= 1u64 << (r & 63);
            if r > hi {
                hi = r;
            }
        }
        self.qseed_n = 0;
        Self::bump(&mut self.qstamp, &mut self.qdup);
        unsafe {
            let dbits = self.dbits.as_mut_ptr();
            let oat = self.oat.as_ptr();
            let rec = self.rec.as_mut_ptr();
            let qend = self.qend.as_mut_ptr();
            let mut wi = (hi >> 6) + 1;
            while wi > 0 {
                wi -= 1;
                let mut w = *dbits.add(wi);
                while w != 0 {
                    let b = 63 - w.leading_zeros() as usize;
                    w &= !(1u64 << b);
                    let o = *oat.add((wi << 6) | b) as usize;
                    let p = &(*rec.add(*oat.add((wi << 6) | (63 - (w | 1).leading_zeros() as usize)) as usize)).0;
                    let _ = core::ptr::read_volatile(&(*rec.add(p[R_JN_S] as usize)).0[R_QEND]);
                    let _ = core::ptr::read_volatile(&(*rec.add(p[R_MN_S] as usize)).0[R_QEND]);
                    let ro = (*rec.add(o)).0;
                    let t = (*rec.add(ro[R_JN_S] as usize)).0[R_QEND]
                        .max((*rec.add(ro[R_MN_S] as usize)).0[R_QEND]);
                    let v = t + ro[R_DUR];
                    let c = (v != ro[R_QEND]) as u64;
                    *qend.add(o) = v;
                    (*rec.add(o)).0[R_QEND] = v;
                    let r = ro[R_JP_ORD] as usize;
                    let a = c << (r & 63);
                    let same = ((r >> 6) == wi) as u64;
                    w |= a & same.wrapping_neg();
                    *dbits.add(r >> 6) |= a & same.wrapping_sub(1);
                    let r = ro[R_MP_ORD] as usize;
                    let a = c << (r & 63);
                    let same = ((r >> 6) == wi) as u64;
                    w |= a & same.wrapping_neg();
                    *dbits.add(r >> 6) |= a & same.wrapping_sub(1);
                }
                *dbits.add(wi) = 0;
            }
        }
    }

    fn eval_incr_js(&mut self) -> Option<u32> {
        let n = self.n_ops;
        if self.seed_n == 0 {
            return Some(self.makespan);
        }
        let nw = (n + 63) / 64;
        self.dbits[..nw].fill(0);
        let mut lo = usize::MAX;
        for k in 0..self.seed_n {
            let o = self.seed[k] as usize;
            let r = self.rec[o].0[R_ORD] as usize;
            self.dbits[r >> 6] |= 1u64 << (r & 63);
            if r < lo {
                lo = r;
            }
        }
        self.seed_n = 0;
        Self::bump(&mut self.sstamp, &mut self.sdup);
        let mut wi = lo >> 6;
        unsafe {
            let dbits = self.dbits.as_mut_ptr();
            let oat = self.oat.as_ptr();
            let rec = self.rec.as_mut_ptr();
            let head = self.head.as_mut_ptr();
            while wi < nw {
                let mut w = *dbits.add(wi);
                while w != 0 {
                    let b = w.trailing_zeros() as usize;
                    w &= w.wrapping_sub(1);
                    let o = *oat.add((wi << 6) | b) as usize;
                    let p = &(*rec.add(*oat.add((wi << 6) | ((w.trailing_zeros() as usize) & 63)) as usize)).0;
                    let _ = core::ptr::read_volatile(&(*rec.add(p[R_JP_S] as usize)).0[R_HEAD]);
                    let _ = core::ptr::read_volatile(&(*rec.add(p[R_MP_S] as usize)).0[R_HEAD]);
                    let ro = (*rec.add(o)).0;
                    let rp = &(*rec.add(ro[R_JP_S] as usize)).0;
                    let rq = &(*rec.add(ro[R_MP_S] as usize)).0;
                    let h = (rp[R_HEAD] + rp[R_DUR]).max(rq[R_HEAD] + rq[R_DUR]);
                    let c = (h != ro[R_HEAD]) as u64;
                    *head.add(o) = h;
                    (*rec.add(o)).0[R_HEAD] = h;
                    let r = ro[R_JN_ORD] as usize;
                    let a = c << (r & 63);
                    let same = ((r >> 6) == wi) as u64;
                    w |= a & same.wrapping_neg();
                    *dbits.add(r >> 6) |= a & same.wrapping_sub(1);
                    let r = ro[R_MN_ORD] as usize;
                    let a = c << (r & 63);
                    let same = ((r >> 6) == wi) as u64;
                    w |= a & same.wrapping_neg();
                    *dbits.add(r >> 6) |= a & same.wrapping_sub(1);
                }
                *dbits.add(wi) = 0;
                wi += 1;
            }
        }
        let mut ms = 0u32;
        for k in 0..self.job_last.len() {
            let o = unsafe { *self.job_last.get_unchecked(k) } as usize;
            let ro = unsafe { self.rec.get_unchecked(o) }.0;
            let keep = ((ro[R_MN] == RNONE) as u32).wrapping_neg();
            ms = ms.max((ro[R_HEAD] + ro[R_DUR]) & keep);
        }
        self.makespan = ms;
        Some(ms)
    }

    #[allow(dead_code)]
    pub fn evaluate_tracked_js(&mut self) -> Option<u32> {
        if self.full {
            self.chg_full = true;
            return self.evaluate_full();
        }
        if self.cyc {
            self.cyc = false;
            self.makespan = u32::MAX;
            return None;
        }
        self.eval_incr_fast()
    }

    #[allow(dead_code)]
    pub fn compute_tails_tracked_js(&mut self) {
        self.compute_tails_fast()
    }

    #[inline]
    fn evaluate_impl<const TRACK: bool>(&mut self) -> Option<u32> {
        if self.full {
            if TRACK {
                self.chg_full = true;
            }
            return self.evaluate_full();
        }
        if self.cyc {
            self.cyc = false;
            self.makespan = u32::MAX;
            return None;
        }
        self.eval_incr::<TRACK>()
    }

    fn evaluate_full(&mut self) -> Option<u32> {
        let n = self.n_ops;
        debug_assert!(self.links_consistent(), "mnx/mpv out of sync with mseq");
        self.head.fill(0);
        for r in self.rec.iter_mut() {
            r.0[R_HEAD] = 0;
        }
        self.indeg.copy_from_slice(&self.indeg_full);
        let mut sl = 0usize;
        for m in 0..self.n_mach {
            if self.mseq[m].is_empty() {
                continue;
            }
            let o = self.mseq[m][0] as usize;
            self.indeg[o] -= 1;
            if self.indeg[o] == 0 {
                self.stack[sl] = o as u32;
                sl += 1;
            }
        }
        let mut tl = 0usize;
        let mut ms = 0u32;
        while sl > 0 {
            sl -= 1;
            let o = self.stack[sl] as usize;
            self.topo[tl] = o as u32;
            tl += 1;
            let f = self.head[o] + self.dur[o];
            if f > ms {
                ms = f;
            }
            let jn = self.jnext[o];
            if jn != NONE {
                let jn = jn as usize;
                if f > self.head[jn] {
                    self.head[jn] = f;
                    self.rec[jn].0[R_HEAD] = f;
                }
                self.indeg[jn] -= 1;
                if self.indeg[jn] == 0 {
                    self.stack[sl] = jn as u32;
                    sl += 1;
                }
            }
            let mn = self.mnx[o];
            if mn != NONE {
                let mn = mn as usize;
                if f > self.head[mn] {
                    self.head[mn] = f;
                    self.rec[mn].0[R_HEAD] = f;
                }
                self.indeg[mn] -= 1;
                if self.indeg[mn] == 0 {
                    self.stack[sl] = mn as u32;
                    sl += 1;
                }
            }
        }
        if tl != n {
            self.makespan = u32::MAX;
            return None;
        }
        for i in 0..tl {
            let o = self.topo[i] as usize;
            self.ord[o] = i as u32;
            self.rec[o].0[R_ORD] = i as u32;
            self.oat[i] = o as u32;
        }
        let srank = self.sent_rank();
        for o in 0..n {
            let r = &mut self.rec[o].0;
            r[R_JN_ORD] = if r[R_JN] == RNONE {
                srank
            } else {
                self.ord[r[R_JN] as usize]
            };
            r[R_MN_ORD] = if r[R_MN] == RNONE {
                srank
            } else {
                self.ord[r[R_MN] as usize]
            };
            r[R_JP_ORD] = if r[R_JP] == RNONE {
                srank
            } else {
                self.ord[r[R_JP] as usize]
            };
            r[R_MP_ORD] = if r[R_MP] == RNONE {
                srank
            } else {
                self.ord[r[R_MP] as usize]
            };
        }
        debug_assert!(
            self.debug_check_rec(),
            "rec out of sync after evaluate_full"
        );
        self.full = false;
        self.full_q = true;
        self.cyc = false;
        self.seed_n = 0;
        self.sstamp = self.sstamp.wrapping_add(1);
        self.makespan = ms;
        Some(ms)
    }

    pub fn compute_tails(&mut self) {
        self.compute_tails_impl::<false>()
    }

    pub fn compute_tails_tracked(&mut self) {
        self.compute_tails_impl::<true>()
    }

    #[inline]
    fn compute_tails_impl<const TRACK: bool>(&mut self) {
        if self.full_q {
            if TRACK {
                self.chg_full = true;
            }
            self.tails_full();
            return;
        }
        if self.qseed_n == 0 {
            return;
        }
        let nw = (self.n_ops + 63) / 64;
        self.dbits[..nw].fill(0);
        let mut hi = 0usize;
        for k in 0..self.qseed_n {
            let o = self.qseed[k] as usize;
            let r = self.rec[o].0[R_ORD] as usize;
            self.dbits[r >> 6] |= 1u64 << (r & 63);
            if r > hi {
                hi = r;
            }
        }
        self.qseed_n = 0;
        Self::bump(&mut self.qstamp, &mut self.qdup);
        let mut wi = (hi >> 6) as isize;
        while wi >= 0 {
            let w = self.dbits[wi as usize];
            if w == 0 {
                wi -= 1;
                continue;
            }
            let b = 63 - w.leading_zeros() as usize;
            self.dbits[wi as usize] = w & !(1u64 << b);
            let o = unsafe { *self.oat.get_unchecked(((wi as usize) << 6) | b) } as usize;
            let ro = unsafe { self.rec.get_unchecked(o) }.0;
            let t = unsafe { self.rec.get_unchecked(ro[R_JN_S] as usize) }.0[R_QEND]
                .max(unsafe { self.rec.get_unchecked(ro[R_MN_S] as usize) }.0[R_QEND]);
            let v = t + ro[R_DUR];
            if v != ro[R_QEND] {
                self.qend[o] = v;
                unsafe { self.rec.get_unchecked_mut(o) }.0[R_QEND] = v;
                let out_q = self.out_qend as *mut u32;
                if !out_q.is_null() {
                    unsafe { *out_q.add(o) = v; }
                }
                if TRACK {
                    self.chg[self.chg_n] = o as u32;
                    self.chg_n += 1;
                }
                let r = ro[R_JP_ORD] as usize;
                unsafe {
                    *self.dbits.get_unchecked_mut(r >> 6) |= 1u64 << (r & 63);
                }
                let r = ro[R_MP_ORD] as usize;
                unsafe {
                    *self.dbits.get_unchecked_mut(r >> 6) |= 1u64 << (r & 63);
                }
            }
        }
        debug_assert!(
            self.debug_check_rec(),
            "rec out of sync after compute_tails"
        );
    }

    fn tails_full(&mut self) {
        let n = self.n_ops;
        let mut i = n;
        while i > 0 {
            i -= 1;
            let o = self.oat[i] as usize;
            let mut t = 0u32;
            let jn = self.jnext[o];
            if jn != NONE {
                let v = self.qend[jn as usize];
                if v > t {
                    t = v;
                }
            }
            let mn = self.mnx[o];
            if mn != NONE {
                let v = self.qend[mn as usize];
                if v > t {
                    t = v;
                }
            }
            let v = t + self.dur[o];
            self.qend[o] = v;
            self.rec[o].0[R_QEND] = v;
        }
        self.full_q = false;
        self.qseed_n = 0;
        Self::bump(&mut self.qstamp, &mut self.qdup);
    }

    #[inline]
    pub fn is_critical(&self, o: usize) -> bool {
        self.head[o] + self.qend[o] == self.makespan
    }

    pub fn critical_blocks_flex(
        &mut self,
        md: &Model,
        out: &mut Vec<(u32, u32, u32)>,
        flex: &mut Vec<u32>,
        want_flex: bool,
    ) {
        out.clear();
        flex.clear();
        if self.makespan == u32::MAX {
            self.blocks_by_scan(md, out, flex, want_flex);
            return;
        }
        if !self.mark_critical() {
            out.clear();
            flex.clear();
            self.blocks_by_scan(md, out, flex, want_flex);
            return;
        }
        self.blocks_from_bits(md, out, flex, want_flex);
    }

    #[inline]
    fn crit_cap(&self) -> usize {
        self.n_ops / 8
    }

    fn mark_critical(&mut self) -> bool {
        let mut acc = 0u32;
        for m in 0..self.n_mach {
            self.mbase[m] = acc;
            acc += self.mseq[m].len() as u32;
        }
        self.mbase[self.n_mach] = acc;
        let nw = (self.n_ops + 63) / 64;
        self.critbits[..nw].fill(0);

        self.cstamp_cur = self.cstamp_cur.wrapping_add(1);
        if self.cstamp_cur == 0 {
            self.cstamp.fill(0);
            self.cstamp_cur = 1;
        }
        let st = self.cstamp_cur;
        let ms = self.makespan;
        let cap = self.crit_cap();

        let mut ql = 0usize;
        for m in 0..self.n_mach {
            if self.mseq[m].is_empty() {
                continue;
            }
            let o = self.mseq[m][0] as usize;
            if self.jprev[o] == NONE && self.qend[o] == ms {
                self.cstamp[o] = st;
                self.cqueue[ql] = o as u32;
                ql += 1;
                let slot = self.mbase[m] as usize;
                self.critbits[slot >> 6] |= 1u64 << (slot & 63);
            }
        }

        let mut hd = 0usize;
        while hd < ql {
            let o = unsafe { *self.cqueue.get_unchecked(hd) } as usize;
            hd += 1;
            let ro = unsafe { self.rec.get_unchecked(o) }.0;
            let jn = ro[R_JN];
            if jn != RNONE {
                let s = jn as usize;
                let rs = unsafe { self.rec.get_unchecked(s) }.0;
                if unsafe { *self.cstamp.get_unchecked(s) } != st
                    && rs[R_HEAD] + rs[R_QEND] == ms
                {
                    if ql >= cap {
                        return false;
                    }
                    unsafe {
                        *self.cstamp.get_unchecked_mut(s) = st;
                    }
                    unsafe {
                        *self.cqueue.get_unchecked_mut(ql) = s as u32;
                    }
                    ql += 1;
                    let slot = unsafe {
                        *self
                            .mbase
                            .get_unchecked(*self.mach.get_unchecked(s) as usize)
                    } as usize
                        + unsafe { *self.mpos.get_unchecked(s) } as usize;
                    unsafe {
                        *self.critbits.get_unchecked_mut(slot >> 6) |= 1u64 << (slot & 63);
                    }
                }
            }
            let mn = ro[R_MN];
            if mn != RNONE {
                let s = mn as usize;
                let rs = unsafe { self.rec.get_unchecked(s) }.0;
                if unsafe { *self.cstamp.get_unchecked(s) } != st
                    && rs[R_HEAD] + rs[R_QEND] == ms
                {
                    if ql >= cap {
                        return false;
                    }
                    unsafe {
                        *self.cstamp.get_unchecked_mut(s) = st;
                    }
                    unsafe {
                        *self.cqueue.get_unchecked_mut(ql) = s as u32;
                    }
                    ql += 1;
                    let slot = unsafe {
                        *self
                            .mbase
                            .get_unchecked(*self.mach.get_unchecked(s) as usize)
                    } as usize
                        + unsafe { *self.mpos.get_unchecked(s) } as usize;
                    unsafe {
                        *self.critbits.get_unchecked_mut(slot >> 6) |= 1u64 << (slot & 63);
                    }
                }
            }
        }
        true
    }

    fn blocks_from_bits(
        &self,
        md: &Model,
        out: &mut Vec<(u32, u32, u32)>,
        flex: &mut Vec<u32>,
        want_flex: bool,
    ) {
        let nw = (self.n_ops + 63) / 64;
        let mut m = 0usize;
        let mut mend = self.mbase[1] as usize;
        let mut act = false;
        let (mut rm, mut ri, mut rj) = (0usize, 0usize, 0usize);
        let mut rend = 0usize;
        for wi in 0..nw {
            let mut w = self.critbits[wi];
            while w != 0 {
                let slot = (wi << 6) + w.trailing_zeros() as usize;
                w &= w - 1;
                while slot >= mend {
                    m += 1;
                    mend = self.mbase[m + 1] as usize;
                }
                let pos = slot - unsafe { *self.mbase.get_unchecked(m) } as usize;
                let o = unsafe { *self.mseq.get_unchecked(m).get_unchecked(pos) } as usize;
                let ro = unsafe { self.rec.get_unchecked(o) }.0;
                if act
                    && m == rm
                    && pos == rj + 1
                    && ro[R_HEAD]
                        == unsafe { self.rec.get_unchecked(rend) }.0[R_HEAD]
                            + unsafe { self.rec.get_unchecked(rend) }.0[R_DUR]
                {
                    if want_flex && md.n_opts(o) > 1 {
                        flex.push(o as u32);
                    }
                    rj = pos;
                    rend = o;
                } else {
                    if act && rj > ri {
                        out.push((rm as u32, ri as u32, rj as u32));
                    }
                    if want_flex && md.n_opts(o) > 1 {
                        flex.push(o as u32);
                    }
                    rm = m;
                    ri = pos;
                    rj = pos;
                    rend = o;
                    act = true;
                }
            }
        }
        if act && rj > ri {
            out.push((rm as u32, ri as u32, rj as u32));
        }
    }

    fn blocks_by_scan(
        &self,
        md: &Model,
        out: &mut Vec<(u32, u32, u32)>,
        flex: &mut Vec<u32>,
        want_flex: bool,
    ) {
        for m in 0..self.n_mach {
            let s = &self.mseq[m];
            let len = s.len();
            let mut i = 0usize;
            while i < len {
                let a = s[i] as usize;
                if !self.is_critical(a) {
                    i += 1;
                    continue;
                }
                if want_flex && md.n_opts(a) > 1 {
                    flex.push(a as u32);
                }
                let mut j = i;
                while j + 1 < len {
                    let u = s[j] as usize;
                    let v = s[j + 1] as usize;
                    if self.is_critical(v) && self.head[v] == self.head[u] + self.dur[u] {
                        if want_flex && md.n_opts(v) > 1 {
                            flex.push(v as u32);
                        }
                        j += 1;
                    } else {
                        break;
                    }
                }
                if j > i {
                    out.push((m as u32, i as u32, j as u32));
                }
                i = j + 1;
            }
        }
    }

    pub fn relocate_within(&mut self, o: usize, at: usize) -> usize {
        let m = self.mach[o] as usize;
        let p = self.mpos[o] as usize;
        if p == at {
            return p;
        }
        let v = self.mseq[m].remove(p);
        let at = at.min(self.mseq[m].len());
        self.mseq[m].insert(at, v);
        let lo = p.min(at);
        let hi = p.max(at);
        for i in lo..=hi {
            let x = self.mseq[m][i] as usize;
            self.mpos[x] = i as u32;
        }
        self.relink(m, lo.saturating_sub(1), hi + 1);
        self.pk_after_relocate(m, o, p);
        p
    }

    #[inline]
    pub fn swap_adjacent(&mut self, u: u32, v: u32) {
        let m = self.mach[u as usize] as usize;
        let pu = self.mpos[u as usize] as usize;
        let pv = self.mpos[v as usize] as usize;
        self.mseq[m].swap(pu, pv);
        self.mpos[u as usize] = pv as u32;
        self.mpos[v as usize] = pu as u32;
        let (lo, hi) = if pu < pv { (pu, pv) } else { (pv, pu) };
        self.relink(m, lo.saturating_sub(1), hi + 1);
        self.pk_after_span(m, lo, hi);
    }

    fn detach(&mut self, o: usize) {
        let m = self.mach[o] as usize;
        let p = self.mpos[o] as usize;
        self.mseq[m].remove(p);
        for i in p..self.mseq[m].len() {
            let x = self.mseq[m][i] as usize;
            self.mpos[x] = i as u32;
        }
        self.relink(m, p.saturating_sub(1), p);
        self.mnx[o] = NONE;
        self.mpv[o] = NONE;
        self.rec[o].0[R_MN] = RNONE;
        self.rec[o].0[R_MP] = RNONE;
        let srank = self.sent_rank();
        self.rec[o].0[R_MN_ORD] = srank;
        self.rec[o].0[R_MP_ORD] = srank;
        self.rec[o].0[R_MN_S] = self.n_ops as u32;
        self.rec[o].0[R_MP_S] = self.n_ops as u32;
        self.touch(o);
        let jn = self.jnext[o];
        if jn != NONE {
            self.touch(jn as usize);
        }
    }

    fn attach(&mut self, o: usize, m: u32, at: usize, dur: u32) {
        let mm = m as usize;
        let at = at.min(self.mseq[mm].len());
        self.mseq[mm].insert(at, o as u32);
        self.mach[o] = m;
        let dchg = self.dur[o] != dur;
        self.dur[o] = dur;
        self.rec[o].0[R_DUR] = dur;
        for i in at..self.mseq[mm].len() {
            let x = self.mseq[mm][i] as usize;
            self.mpos[x] = i as u32;
        }
        self.relink(mm, at.saturating_sub(1), at + 1);
        if dchg {
            let jn = self.jnext[o];
            if jn != NONE {
                self.touch(jn as usize);
            }
        }
        self.pk_after_attach(mm, o);
    }

    pub fn reassign_at(&mut self, o: usize, m: u32, at: usize, dur: u32) -> (u32, usize, u32) {
        let old = (self.mach[o], self.mpos[o] as usize, self.dur[o]);
        self.detach(o);
        self.attach(o, m, at, dur);
        old
    }

    pub fn undo_reassign(&mut self, o: usize, old: (u32, usize, u32)) {
        self.detach(o);
        self.attach(o, old.0, old.1, old.2);
    }

    pub fn to_schedule(&self, md: &Model) -> Vec<Vec<(usize, u32)>> {
        let mut out: Vec<Vec<(usize, u32)>> = Vec::with_capacity(md.n_jobs);
        for j in 0..md.n_jobs {
            let base = md.job_base[j] as usize;
            let len = md.job_len[j] as usize;
            let mut v = Vec::with_capacity(len);
            for k in 0..len {
                let o = base + k;
                v.push((self.mach[o] as usize, self.head[o]));
            }
            out.push(v);
        }
        out
    }

    pub fn restore_from(&mut self, src: &GraphState) {
        self.mach.copy_from_slice(&src.mach);
        self.dur.copy_from_slice(&src.dur);
        self.mpos.copy_from_slice(&src.mpos);
        self.mnx.copy_from_slice(&src.mnx);
        self.mpv.copy_from_slice(&src.mpv);
        let sent = self.n_ops as u32;
        for o in 0..self.n_ops {
            let r = &mut self.rec[o].0;
            r[R_DUR] = src.dur[o];
            r[R_MN] = src.mnx[o] as u32;
            r[R_MP] = src.mpv[o] as u32;
            r[R_MN_S] = if src.mnx[o] == NONE {
                sent
            } else {
                src.mnx[o] as u32
            };
            r[R_MP_S] = if src.mpv[o] == NONE {
                sent
            } else {
                src.mpv[o] as u32
            };
        }
        for m in 0..self.n_mach {
            self.mseq[m].clear();
            self.mseq[m].extend_from_slice(&src.mseq[m]);
        }
        self.full = true;
        self.full_q = true;
        self.cyc = false;
    }

    pub fn snapshot(&self, dst: &mut GraphState) {
        dst.mach.copy_from_slice(&self.mach);
        dst.dur.copy_from_slice(&self.dur);
        dst.mpos.copy_from_slice(&self.mpos);
        dst.mnx.copy_from_slice(&self.mnx);
        dst.mpv.copy_from_slice(&self.mpv);
        for m in 0..self.n_mach {
            dst.mseq[m].clear();
            dst.mseq[m].extend_from_slice(&self.mseq[m]);
        }
    }
}

pub struct GraphState {
    pub mach: Vec<u32>,
    pub dur: Vec<u32>,
    pub mpos: Vec<u32>,
    pub mnx: Vec<i32>,
    pub mpv: Vec<i32>,
    pub mseq: Vec<Vec<u32>>,
}

impl GraphState {
    pub fn new(md: &Model) -> GraphState {
        GraphState {
            mach: vec![0; md.n_ops],
            dur: vec![0; md.n_ops],
            mpos: vec![0; md.n_ops],
            mnx: vec![NONE; md.n_ops],
            mpv: vec![NONE; md.n_ops],
            mseq: vec![Vec::new(); md.n_machines],
        }
    }
}

impl Graph {
    #[inline]
    fn bump(stamp: &mut u32, marks: &mut [u32]) {
        let v = stamp.wrapping_add(1);
        if v == 0 {
            for m in marks.iter_mut() {
                *m = 0;
            }
            *stamp = 1;
        } else {
            *stamp = v;
        }
    }

    #[inline]
    fn touch(&mut self, o: usize) {
        if self.full {
            return;
        }
        if self.sdup[o] != self.sstamp {
            self.sdup[o] = self.sstamp;
            if self.seed_n < self.n_ops {
                self.seed[self.seed_n] = o as u32;
                self.seed_n += 1;
            } else {
                self.full = true;
                return;
            }
        }
        if self.qdup[o] != self.qstamp {
            self.qdup[o] = self.qstamp;
            if self.qseed_n < self.n_ops {
                self.qseed[self.qseed_n] = o as u32;
                self.qseed_n += 1;
            } else {
                self.full_q = true;
            }
        }
    }

    fn eval_incr<const TRACK: bool>(&mut self) -> Option<u32> {
        let n = self.n_ops;
        if self.seed_n == 0 {
            return Some(self.makespan);
        }
        let nw = (n + 63) / 64;
        self.dbits[..nw].fill(0);
        let mut lo = usize::MAX;
        for k in 0..self.seed_n {
            let o = self.seed[k] as usize;
            let r = self.rec[o].0[R_ORD] as usize;
            self.dbits[r >> 6] |= 1u64 << (r & 63);
            if r < lo {
                lo = r;
            }
        }
        self.seed_n = 0;
        Self::bump(&mut self.sstamp, &mut self.sdup);
        let out_h = self.out_head as *mut u32;
        let out_e = self.out_hend as *mut u32;
        let mut wi = lo >> 6;
        while wi < nw {
            let w = self.dbits[wi];
            if w == 0 {
                wi += 1;
                continue;
            }
            let b = w.trailing_zeros() as usize;
            self.dbits[wi] = w & !(1u64 << b);
            let o = unsafe { *self.oat.get_unchecked((wi << 6) | b) } as usize;
            let ro = unsafe { self.rec.get_unchecked(o) }.0;
            let rp = unsafe { self.rec.get_unchecked(ro[R_JP_S] as usize) }.0;
            let rq = unsafe { self.rec.get_unchecked(ro[R_MP_S] as usize) }.0;
            let h = (rp[R_HEAD] + rp[R_DUR]).max(rq[R_HEAD] + rq[R_DUR]);
            if !out_h.is_null() {
                let dur = unsafe { *self.dur.get_unchecked(o) };
                unsafe { *out_e.add(o) = h + dur; }
            }
            if h != ro[R_HEAD] {
                self.head[o] = h;
                unsafe { self.rec.get_unchecked_mut(o) }.0[R_HEAD] = h;
                if !out_h.is_null() {
                    unsafe { *out_h.add(o) = h; }
                }
                if TRACK {
                    self.chg[self.chg_n] = o as u32;
                    self.chg_n += 1;
                }
                let r = ro[R_JN_ORD] as usize;
                unsafe {
                    *self.dbits.get_unchecked_mut(r >> 6) |= 1u64 << (r & 63);
                }
                let r = ro[R_MN_ORD] as usize;
                unsafe {
                    *self.dbits.get_unchecked_mut(r >> 6) |= 1u64 << (r & 63);
                }
            }
        }
        let mut ms = 0u32;
        for k in 0..self.job_last.len() {
            let o = self.job_last[k] as usize;
            let ro = self.rec[o].0;
            if ro[R_MN] == RNONE {
                let f = ro[R_HEAD] + ro[R_DUR];
                if f > ms {
                    ms = f;
                }
            }
        }
        self.makespan = ms;
        debug_assert!(self.debug_check_rec(), "rec out of sync after eval_incr");
        Some(ms)
    }

    fn eval_incr_fast(&mut self) -> Option<u32> {
        let n = self.n_ops;
        if self.seed_n == 0 {
            return Some(self.makespan);
        }
        let nw = (n + 63) / 64;
        self.dbits[..nw].fill(0);
        let mut lo = usize::MAX;
        for k in 0..self.seed_n {
            let o = self.seed[k] as usize;
            let r = self.rec[o].0[R_ORD] as usize;
            self.dbits[r >> 6] |= 1u64 << (r & 63);
            if r < lo {
                lo = r;
            }
        }
        self.seed_n = 0;
        Self::bump(&mut self.sstamp, &mut self.sdup);
        let out_h = self.out_head as *mut u32;
        let out_e = self.out_hend as *mut u32;
        let mut wi = lo >> 6;
        unsafe {
            let dbits = self.dbits.as_mut_ptr();
            let oat = self.oat.as_ptr();
            let rec = self.rec.as_mut_ptr();
            let head = self.head.as_mut_ptr();
            let chg = self.chg.as_mut_ptr();
            let mut chg_n = self.chg_n;
            while wi < nw {
                let mut w = *dbits.add(wi);
                while w != 0 {
                    let b = w.trailing_zeros() as usize;
                    w &= w.wrapping_sub(1);
                    let o = *oat.add((wi << 6) | b) as usize;
                    let p = &(*rec.add(*oat.add((wi << 6) | ((w.trailing_zeros() as usize) & 63)) as usize)).0;
                    let _ = core::ptr::read_volatile(&(*rec.add(p[R_JP_S] as usize)).0[R_HEAD]);
                    let _ = core::ptr::read_volatile(&(*rec.add(p[R_MP_S] as usize)).0[R_HEAD]);
                    let ro = (*rec.add(o)).0;
                    let rp = &(*rec.add(ro[R_JP_S] as usize)).0;
                    let rq = &(*rec.add(ro[R_MP_S] as usize)).0;
                    let h = (rp[R_HEAD] + rp[R_DUR]).max(rq[R_HEAD] + rq[R_DUR]);
                    let c = (h != ro[R_HEAD]) as u64;
                    *head.add(o) = h;
                    (*rec.add(o)).0[R_HEAD] = h;
                    if !out_e.is_null() {
                        *out_e.add(o) = h + ro[R_DUR];
                    }
                    if c != 0 && !out_h.is_null() {
                        *out_h.add(o) = h;
                    }
                    *chg.add(chg_n) = o as u32;
                    chg_n += c as usize;
                    let r = ro[R_JN_ORD] as usize;
                    let a = c << (r & 63);
                    let same = ((r >> 6) == wi) as u64;
                    w |= a & same.wrapping_neg();
                    *dbits.add(r >> 6) |= a & same.wrapping_sub(1);
                    let r = ro[R_MN_ORD] as usize;
                    let a = c << (r & 63);
                    let same = ((r >> 6) == wi) as u64;
                    w |= a & same.wrapping_neg();
                    *dbits.add(r >> 6) |= a & same.wrapping_sub(1);
                }
                *dbits.add(wi) = 0;
                wi += 1;
            }
            self.chg_n = chg_n;
        }
        let mut ms = 0u32;
        for k in 0..self.job_last.len() {
            let o = unsafe { *self.job_last.get_unchecked(k) } as usize;
            let ro = unsafe { self.rec.get_unchecked(o) }.0;
            let keep = ((ro[R_MN] == RNONE) as u32).wrapping_neg();
            ms = ms.max((ro[R_HEAD] + ro[R_DUR]) & keep);
        }
        self.makespan = ms;
        debug_assert!(self.debug_check_rec(), "rec out of sync after eval_incr");
        Some(ms)
    }

    fn compute_tails_fast(&mut self) {
        if self.full_q {
            self.chg_full = true;
            self.tails_full();
            return;
        }
        if self.qseed_n == 0 {
            return;
        }
        let nw = (self.n_ops + 63) / 64;
        self.dbits[..nw].fill(0);
        let mut hi = 0usize;
        for k in 0..self.qseed_n {
            let o = self.qseed[k] as usize;
            let r = self.rec[o].0[R_ORD] as usize;
            self.dbits[r >> 6] |= 1u64 << (r & 63);
            if r > hi {
                hi = r;
            }
        }
        self.qseed_n = 0;
        Self::bump(&mut self.qstamp, &mut self.qdup);
        let out_q = self.out_qend as *mut u32;
        unsafe {
            let dbits = self.dbits.as_mut_ptr();
            let oat = self.oat.as_ptr();
            let rec = self.rec.as_mut_ptr();
            let qend = self.qend.as_mut_ptr();
            let chg = self.chg.as_mut_ptr();
            let mut chg_n = self.chg_n;
            let mut wi = (hi >> 6) + 1;
            while wi > 0 {
                wi -= 1;
                let mut w = *dbits.add(wi);
                while w != 0 {
                    let b = 63 - w.leading_zeros() as usize;
                    w &= !(1u64 << b);
                    let o = *oat.add((wi << 6) | b) as usize;
                    let p = &(*rec.add(*oat.add((wi << 6) | (63 - (w | 1).leading_zeros() as usize)) as usize)).0;
                    let _ = core::ptr::read_volatile(&(*rec.add(p[R_JN_S] as usize)).0[R_QEND]);
                    let _ = core::ptr::read_volatile(&(*rec.add(p[R_MN_S] as usize)).0[R_QEND]);
                    let ro = (*rec.add(o)).0;
                    let t = (*rec.add(ro[R_JN_S] as usize)).0[R_QEND]
                        .max((*rec.add(ro[R_MN_S] as usize)).0[R_QEND]);
                    let v = t + ro[R_DUR];
                    let c = (v != ro[R_QEND]) as u64;
                    *qend.add(o) = v;
                    (*rec.add(o)).0[R_QEND] = v;
                    if !out_q.is_null() {
                        *out_q.add(o) = v;
                    }
                    *chg.add(chg_n) = o as u32;
                    chg_n += c as usize;
                    let r = ro[R_JP_ORD] as usize;
                    let a = c << (r & 63);
                    let same = ((r >> 6) == wi) as u64;
                    w |= a & same.wrapping_neg();
                    *dbits.add(r >> 6) |= a & same.wrapping_sub(1);
                    let r = ro[R_MP_ORD] as usize;
                    let a = c << (r & 63);
                    let same = ((r >> 6) == wi) as u64;
                    w |= a & same.wrapping_neg();
                    *dbits.add(r >> 6) |= a & same.wrapping_sub(1);
                }
                *dbits.add(wi) = 0;
            }
            self.chg_n = chg_n;
        }
        debug_assert!(self.debug_check_rec(), "rec out of sync after compute_tails");
    }

    #[inline]
    fn pk_arc(&mut self, x: i32, y: i32) {
        if x == NONE || y == NONE {
            return;
        }
        let (x, y) = (x as usize, y as usize);
        if self.pk_stamp == u32::MAX {
            for m in self.markf.iter_mut() {
                *m = 0;
            }
            for m in self.markb.iter_mut() {
                *m = 0;
            }
            self.pk_stamp = 0;
        }
        self.pk_stamp += 1;
        let cycle = pk_insert_arc(
            &mut self.ord,
            &mut self.oat,
            &self.jnext,
            &self.mnx,
            &self.jprev,
            &self.mpv,
            &mut self.markf,
            &mut self.markb,
            self.pk_stamp,
            &mut self.pk_stk,
            &mut self.pk_df,
            &mut self.pk_db,
            &mut self.pk_pool,
            &mut self.rec,
            x,
            y,
        );
        if cycle {
            self.cyc = true;
        }
    }

    fn pk_after_span(&mut self, m: usize, lo: usize, hi: usize) {
        if self.full {
            return;
        }
        let len = self.mseq[m].len();
        let mut prev = if lo > 0 {
            self.mseq[m][lo - 1] as i32
        } else {
            NONE
        };
        let mut i = lo;
        while i <= hi && i < len {
            let cur = self.mseq[m][i] as i32;
            self.pk_arc(prev, cur);
            prev = cur;
            i += 1;
        }
        if hi + 1 < len {
            let nxt = self.mseq[m][hi + 1] as i32;
            self.pk_arc(prev, nxt);
        }
    }

    fn pk_after_relocate(&mut self, m: usize, o: usize, p: usize) {
        if self.full {
            return;
        }
        let ln = self.mseq[m].len();
        let ap = self.mpos[o] as usize;
        let q = if ap > p { p } else { p + 1 };
        if q >= 1 && q < ln {
            let a = self.mseq[m][q - 1] as i32;
            let b = self.mseq[m][q] as i32;
            self.pk_arc(a, b);
        }
        if ap >= 1 {
            let c = self.mseq[m][ap - 1] as i32;
            self.pk_arc(c, o as i32);
        }
        if ap + 1 < ln {
            let d = self.mseq[m][ap + 1] as i32;
            self.pk_arc(o as i32, d);
        }
    }

    fn pk_after_attach(&mut self, m: usize, o: usize) {
        if self.full {
            return;
        }
        let ln = self.mseq[m].len();
        let ap = self.mpos[o] as usize;
        if ap >= 1 {
            let c = self.mseq[m][ap - 1] as i32;
            self.pk_arc(c, o as i32);
        }
        if ap + 1 < ln {
            let d = self.mseq[m][ap + 1] as i32;
            self.pk_arc(o as i32, d);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn pk_insert_arc(
    ord: &mut [u32],
    oat: &mut [u32],
    jn: &[i32],
    mn: &[i32],
    jp: &[i32],
    mp: &[i32],
    markf: &mut [u32],
    markb: &mut [u32],
    stamp: u32,
    stk: &mut [u32],
    df: &mut [u32],
    db: &mut [u32],
    pool: &mut [u32],
    rec: &mut [Rec],
    x: usize,
    y: usize,
) -> bool {
    let (ox, oy) = unsafe { (*ord.get_unchecked(x), *ord.get_unchecked(y)) };
    if ox < oy {
        return false;
    }
    let lb = oy;
    let ub = ox;

    let mut dfn = 0usize;
    let mut sl = 0usize;
    unsafe {
        *markf.get_unchecked_mut(y) = stamp;
    }
    unsafe {
        *stk.get_unchecked_mut(sl) = y as u32;
    }
    sl += 1;
    while sl > 0 {
        sl -= 1;
        let v = unsafe { *stk.get_unchecked(sl) } as usize;
        unsafe {
            *df.get_unchecked_mut(dfn) = v as u32;
        }
        dfn += 1;
        let a = unsafe { *jn.get_unchecked(v) };
        if a != NONE {
            let w = a as usize;
            if (unsafe { *ord.get_unchecked(w) }) == ub {
                return true;
            }
            if unsafe { *markf.get_unchecked(w) } != stamp
                && (unsafe { *ord.get_unchecked(w) }) < ub
            {
                unsafe {
                    *markf.get_unchecked_mut(w) = stamp;
                }
                unsafe {
                    *stk.get_unchecked_mut(sl) = w as u32;
                }
                sl += 1;
            }
        }
        let b = unsafe { *mn.get_unchecked(v) };
        if b != NONE {
            let w = b as usize;
            if (unsafe { *ord.get_unchecked(w) }) == ub {
                return true;
            }
            if unsafe { *markf.get_unchecked(w) } != stamp
                && (unsafe { *ord.get_unchecked(w) }) < ub
            {
                unsafe {
                    *markf.get_unchecked_mut(w) = stamp;
                }
                unsafe {
                    *stk.get_unchecked_mut(sl) = w as u32;
                }
                sl += 1;
            }
        }
    }

    let mut dbn = 0usize;
    let mut sl = 0usize;
    unsafe {
        *markb.get_unchecked_mut(x) = stamp;
    }
    unsafe {
        *stk.get_unchecked_mut(sl) = x as u32;
    }
    sl += 1;
    while sl > 0 {
        sl -= 1;
        let v = unsafe { *stk.get_unchecked(sl) } as usize;
        unsafe {
            *db.get_unchecked_mut(dbn) = v as u32;
        }
        dbn += 1;
        let a = unsafe { *jp.get_unchecked(v) };
        if a != NONE {
            let w = a as usize;
            if unsafe { *markb.get_unchecked(w) } != stamp
                && (unsafe { *ord.get_unchecked(w) }) > lb
            {
                unsafe {
                    *markb.get_unchecked_mut(w) = stamp;
                }
                unsafe {
                    *stk.get_unchecked_mut(sl) = w as u32;
                }
                sl += 1;
            }
        }
        let b = unsafe { *mp.get_unchecked(v) };
        if b != NONE {
            let w = b as usize;
            if unsafe { *markb.get_unchecked(w) } != stamp
                && (unsafe { *ord.get_unchecked(w) }) > lb
            {
                unsafe {
                    *markb.get_unchecked_mut(w) = stamp;
                }
                unsafe {
                    *stk.get_unchecked_mut(sl) = w as u32;
                }
                sl += 1;
            }
        }
    }

    df[..dfn].sort_unstable_by_key(|&o| ord[o as usize]);
    db[..dbn].sort_unstable_by_key(|&o| ord[o as usize]);
    let mut pn = 0usize;
    let mut i = 0usize;
    let mut j = 0usize;
    while i < dbn || j < dfn {
        let take_b = if j >= dfn {
            true
        } else if i >= dbn {
            false
        } else {
            ord[db[i] as usize] < ord[df[j] as usize]
        };
        if take_b {
            pool[pn] = ord[db[i] as usize];
            i += 1;
        } else {
            pool[pn] = ord[df[j] as usize];
            j += 1;
        }
        pn += 1;
    }
    for k in 0..pn {
        let o = if k < dbn { db[k] } else { df[k - dbn] } as usize;
        let r = pool[k];
        unsafe {
            *ord.get_unchecked_mut(o) = r;
        }
        rec[o].0[R_ORD] = r;
        oat[r as usize] = o as u32;
    }
    for k in 0..pn {
        let o = if k < dbn { db[k] } else { df[k - dbn] } as usize;
        let r = pool[k];
        let a = jp[o];
        if a != NONE {
            rec[a as usize].0[R_JN_ORD] = r;
        }
        let a = mp[o];
        if a != NONE {
            rec[a as usize].0[R_MN_ORD] = r;
        }
        let a = jn[o];
        if a != NONE {
            rec[a as usize].0[R_JP_ORD] = r;
        }
        let a = mn[o];
        if a != NONE {
            rec[a as usize].0[R_MP_ORD] = r;
        }
    }
    false
}
}


}

const INF: u32 = u32::MAX / 4;
const FUEL_STOP: u64 = 100_000_000;

#[inline(always)]
fn choose_usize(take: bool, yes: usize, no: usize) -> usize {
    let mask = 0usize.wrapping_sub(take as usize);
    (yes & mask) | (no & !mask)
}

#[inline(always)]
fn choose_u32(take: bool, yes: u32, no: u32) -> u32 {
    let mask = 0u32.wrapping_sub(take as u32);
    (yes & mask) | (no & !mask)
}

extern "C" {
    #[allow(non_upper_case_globals)]
    static __fuel_remaining: u64;
}
#[inline]
fn fuel_left() -> u64 {
    unsafe { core::ptr::read_volatile(&__fuel_remaining) }
}

struct Pre {
    num_jobs: usize,
    num_machines: usize,
    job_ops: Vec<Vec<Vec<(usize, u32)>>>,
    job_nops: Vec<usize>,
    n_ops: usize,
    job_off: Vec<usize>,
    op_job: Vec<usize>,
    op_idx: Vec<usize>,
    n_products: usize,
    max_flex: usize,
    op_w: Vec<f64>,
    dur_pos: bool,
    dur_tab: Vec<u32>,
    elig_off: Vec<usize>,
    elig_flat: Vec<(usize, u32)>,
    common_route: bool,
}

impl Pre {
    fn build(challenge: &Challenge) -> Self {
        let num_jobs = challenge.num_jobs;
        let mut job_ops: Vec<Vec<Vec<(usize, u32)>>> = Vec::with_capacity(num_jobs);
        for (product, &count) in challenge.jobs_per_product.iter().enumerate() {
            let ops = &challenge.product_processing_times[product];
            for _ in 0..count {
                let mut this_job = Vec::with_capacity(ops.len());
                for op in ops.iter() {
                    let mut row = vec![u32::MAX; challenge.num_machines];
                    for (&m, &t) in op.iter() {
                        if m < challenge.num_machines {
                            row[m] = t;
                        }
                    }
                    let mut cands: Vec<(usize, u32)> = Vec::with_capacity(op.len());
                    for (m, &t) in row.iter().enumerate() {
                        if t != u32::MAX {
                            cands.push((m, t));
                        }
                    }
                    this_job.push(cands);
                }
                job_ops.push(this_job);
            }
        }
        let job_nops: Vec<usize> = job_ops.iter().map(|j| j.len()).collect();
        let mut job_off = Vec::with_capacity(num_jobs);
        let mut op_job = Vec::new();
        let mut op_idx = Vec::new();
        let mut off = 0;
        for (j, &k) in job_nops.iter().enumerate() {
            job_off.push(off);
            for o in 0..k {
                op_job.push(j);
                op_idx.push(o);
            }
            off += k;
        }
        let max_flex = job_ops
            .iter()
            .flat_map(|j| j.iter())
            .map(|o| o.len())
            .max()
            .unwrap_or(1);
        let dur_pos = job_ops
            .iter()
            .flat_map(|j| j.iter())
            .flat_map(|o| o.iter())
            .all(|&(_, t)| t >= 1);
        let mut op_w = Vec::with_capacity(off);
        for ops in job_ops.iter() {
            for op in ops.iter() {
                let s: u32 = op.iter().map(|&(_, t)| t).sum();
                let avg = s as f64 / op.len() as f64;
                let mn = op.iter().map(|&(_, t)| t).min().unwrap_or(0) as f64;
                op_w.push(avg * 0.7 + mn * 0.3);
            }
        }
        let nm = challenge.num_machines;
        let mut dur_tab = vec![u32::MAX; off * nm];
        for (j, ops) in job_ops.iter().enumerate() {
            for (oi, cands) in ops.iter().enumerate() {
                let oid = job_off[j] + oi;
                for &(m, t) in cands {
                    dur_tab[oid * nm + m] = t;
                }
            }
        }
        let mut elig_off = Vec::with_capacity(off + 1);
        let mut elig_flat = Vec::new();
        for ops in &job_ops {
            for op in ops {
                elig_off.push(elig_flat.len());
                elig_flat.extend_from_slice(op);
            }
        }
        elig_off.push(elig_flat.len());
        let common_route = job_ops.iter().all(|jo| {
            jo.len() == job_ops[0].len()
                && jo.iter().zip(job_ops[0].iter()).all(|(a, b)| {
                    a.len() == b.len() && a.iter().zip(b.iter()).all(|(x, y)| x.0 == y.0)
                })
        });
        Pre {
            num_jobs,
            num_machines: nm,
            job_ops,
            job_nops,
            elig_off,
            elig_flat,
            common_route,
            n_ops: off,
            job_off,
            op_job,
            op_idx,
            n_products: challenge.jobs_per_product.len(),
            max_flex,
            op_w,
            dur_pos,
            dur_tab,
        }
    }
    #[inline]
    fn op_id(&self, job: usize, oi: usize) -> usize {
        self.job_off[job] + oi
    }
    #[inline(always)]
    fn eligible(&self, o: usize) -> &[(usize, u32)] {
        unsafe {
            let a = *self.elig_off.get_unchecked(o);
            let b = *self.elig_off.get_unchecked(o + 1);
            self.elig_flat.get_unchecked(a..b)
        }
    }
    #[inline(always)]
    fn dur_on(&self, o: usize, m: usize) -> u32 {
        unsafe { *self.dur_tab.get_unchecked(o * self.num_machines + m) }
    }
}

struct Graph<'a> {
    pre: &'a Pre,
    op_machine: Vec<usize>,
    op_dur: Vec<u32>,
    machine_seq: Vec<Vec<usize>>,
    heads: Vec<u32>,
    hend: Vec<u32>,
    qend: Vec<u32>,
    topo: Vec<usize>,
    mp: Vec<usize>,
    ms: Vec<usize>,
    mpos: Vec<usize>,
    indeg0: Vec<u8>,
    dur_pos: bool,
    js: Vec<u32>,
    nd: Vec<[u32; 8]>,
}

impl<'a> Graph<'a> {
    fn new(pre: &'a Pre, op_machine: Vec<usize>, machine_seq: Vec<Vec<usize>>) -> Self {
        let n = pre.n_ops;
        let mut op_dur = vec![0u32; n];
        for oid in 0..n {
            let j = pre.op_job[oid];
            let o = pre.op_idx[oid];
            let m = op_machine[oid];
            op_dur[oid] = pre.job_ops[j][o]
                .iter()
                .find(|&&(mm, _)| mm == m)
                .map(|&(_, t)| t)
                .unwrap_or(0);
        }
        let dur_pos = pre.dur_pos && op_dur.iter().all(|&d| d >= 1);
        let mut g = Graph {
            pre,
            op_machine,
            op_dur,
            machine_seq,
            heads: vec![0; n],
            hend: vec![0; n],
            qend: vec![0; n],
            topo: vec![0; n],
            mp: vec![usize::MAX; n],
            ms: vec![usize::MAX; n],
            mpos: vec![0; n],
            indeg0: vec![0; n],
            dur_pos,
            js: (0..n)
                .map(|oid| {
                    let j = pre.op_job[oid];
                    if pre.op_idx[oid] + 1 < pre.job_nops[j] {
                        (oid + 1) as u32
                    } else {
                        u32::MAX
                    }
                })
                .collect(),
            nd: vec![[0u32; 8]; n],
        };
        g.sync_arcs();
        g
    }

    fn reset(&mut self, op_machine: &[usize], machine_seq: &[Vec<usize>]) {
        self.op_machine.copy_from_slice(op_machine);
        let mut dur_pos = self.pre.dur_pos;
        for oid in 0..self.op_machine.len() {
            let j = self.pre.op_job[oid];
            let o = self.pre.op_idx[oid];
            let m = self.op_machine[oid];
            let d = self.pre.job_ops[j][o]
                .iter()
                .find(|&&(mm, _)| mm == m)
                .map(|&(_, t)| t)
                .unwrap_or(0);
            if d == 0 {
                dur_pos = false;
            }
            self.op_dur[oid] = d;
        }
        self.dur_pos = dur_pos;
        for (dst, src) in self.machine_seq.iter_mut().zip(machine_seq.iter()) {
            dst.clear();
            dst.extend_from_slice(src);
        }
        self.sync_arcs();
    }

    fn sync_arcs(&mut self) {
        let n = self.pre.n_ops;
        self.mp.fill(usize::MAX);
        self.ms.fill(usize::MAX);
        let nm = self.machine_seq.len();
        for m in 0..nm {
            let len = self.machine_seq[m].len();
            for i in 0..len {
                let a = self.machine_seq[m][i];
                self.mpos[a] = i;
                if i + 1 < len {
                    let b = self.machine_seq[m][i + 1];
                    self.ms[a] = b;
                    self.mp[b] = a;
                }
            }
        }
        for oid in 0..n {
            let mut d = 0u8;
            if self.pre.op_idx[oid] > 0 {
                d += 1;
            }
            if self.mp[oid] != usize::MAX {
                d += 1;
            }
            self.indeg0[oid] = d;
        }
    }

    #[inline(always)]
    fn repair_span(&mut self, m: usize, from: usize, to: usize) {
        let len = self.machine_seq[m].len();
        for i in from..to {
            unsafe {
                let seq = self.machine_seq.get_unchecked(m);
                let o = *seq.get_unchecked(i);
                let pr = if i > 0 {
                    *seq.get_unchecked(i - 1)
                } else {
                    usize::MAX
                };
                let sc = if i + 1 < len {
                    *seq.get_unchecked(i + 1)
                } else {
                    usize::MAX
                };
                *self.mpos.get_unchecked_mut(o) = i;
                *self.mp.get_unchecked_mut(o) = pr;
                *self.ms.get_unchecked_mut(o) = sc;
                *self.indeg0.get_unchecked_mut(o) =
                    (*self.pre.op_idx.get_unchecked(o) > 0) as u8 + (i > 0) as u8;
            }
        }
    }

    #[inline(always)]
    fn repair_adjacent(&mut self, m: usize, p: usize) {
        let len = self.machine_seq[m].len();
        self.repair_span(m, p.saturating_sub(1), (p + 3).min(len));
    }

    fn repair_machine(&mut self, m: usize) {
        let len = self.machine_seq[m].len();
        self.repair_span(m, 0, len);
    }

    #[inline(always)]
    fn hd(&self, o: usize) -> u32 {
        unsafe { *self.heads.get_unchecked(o) }
    }
    #[inline(always)]
    fn he(&self, o: usize) -> u32 {
        unsafe { *self.hend.get_unchecked(o) }
    }
    #[inline(always)]
    fn qe(&self, o: usize) -> u32 {
        unsafe { *self.qend.get_unchecked(o) }
    }
    #[inline(always)]
    fn du(&self, o: usize) -> u32 {
        unsafe { *self.op_dur.get_unchecked(o) }
    }
    #[inline(always)]
    fn oidx(&self, o: usize) -> usize {
        unsafe { *self.pre.op_idx.get_unchecked(o) }
    }
    #[inline(always)]
    fn ojob(&self, o: usize) -> usize {
        unsafe { *self.pre.op_job.get_unchecked(o) }
    }
    #[inline(always)]
    fn jnops(&self, j: usize) -> usize {
        unsafe { *self.pre.job_nops.get_unchecked(j) }
    }

    fn eval(&mut self) -> Option<u32> {
        let n = self.pre.n_ops;
        const NONE: u32 = u32::MAX;
        {
            let nd = &mut self.nd;
            for o in 0..n {
                let ms = self.ms[o];
                nd[o] = [
                    0,
                    self.op_dur[o],
                    self.js[o],
                    if ms == usize::MAX { NONE } else { ms as u32 },
                    self.indeg0[o] as u32,
                    0,
                    0,
                    0,
                ];
            }
        }
        let mut tl = 0usize;
        for &oid in self.pre.job_off.iter() {
            if self.nd[oid][4] == 0 {
                self.topo[tl] = oid;
                tl += 1;
            }
        }
        let mut qi = 0;
        let mut makespan = 0u32;
        while qi < tl {
            let u = self.topo[qi];
            qi += 1;
            let ru = self.nd[u];
            let end_u = ru[0] + ru[1];
            self.nd[u][6] = end_u;
            if end_u > makespan {
                makespan = end_u;
            }
            let js = ru[2];
            if js != NONE {
                let js = js as usize;
                let r = &mut self.nd[js];
                if end_u > r[0] {
                    r[0] = end_u;
                }
                r[4] -= 1;
                if r[4] == 0 {
                    self.topo[tl] = js;
                    tl += 1;
                }
            }
            let mu = ru[3];
            if mu != NONE {
                let mu = mu as usize;
                let r = &mut self.nd[mu];
                if end_u > r[0] {
                    r[0] = end_u;
                }
                r[4] -= 1;
                if r[4] == 0 {
                    self.topo[tl] = mu;
                    tl += 1;
                }
            }
        }
        if tl != n {
            return None;
        }
        for idx in (0..tl).rev() {
            let u = self.topo[idx];
            let ru = self.nd[u];
            let mut t = 0u32;
            if ru[2] != NONE {
                t = t.max(self.nd[ru[2] as usize][5]);
            }
            if ru[3] != NONE {
                t = t.max(self.nd[ru[3] as usize][5]);
            }
            self.nd[u][5] = t + ru[1];
        }
        for o in 0..n {
            let r = self.nd[o];
            self.heads[o] = r[0];
            self.hend[o] = r[6];
            self.qend[o] = r[5];
        }
        Some(makespan)
    }

    fn to_solution(&self) -> Solution {
        let mut job_schedule: Vec<Vec<(usize, u32)>> = self
            .pre
            .job_nops
            .iter()
            .map(|&k| Vec::with_capacity(k))
            .collect();
        for oid in 0..self.pre.n_ops {
            let j = self.pre.op_job[oid];
            job_schedule[j].push((self.op_machine[oid], self.heads[oid]));
        }
        Solution { job_schedule }
    }
}

#[inline(always)]
fn swap_estimate(g: &Graph, m: usize, p: usize) -> u32 {
    let seq = &g.machine_seq[m];
    let a = seq[p];
    let b = seq[p + 1];
    // Direct predecessors and successors dominate more distant ones.
    let end_b = fast_slot_head(g, seq, p)
        .max(job_pred_end(g, b))
        .saturating_add(g.du(b));
    let tail_a = fast_slot_tail(g, seq, p + 2)
        .max(job_succ_tail(g, a))
        .saturating_add(g.du(a));
    end_b.max(job_pred_end(g, a))
        .saturating_add(tail_a)
        .max(end_b.saturating_add(job_succ_tail(g, b)))
}

fn insert_pos(g: &Graph, mt: usize, o: usize) -> usize {
    let ho = g.heads[o];
    let seq = &g.machine_seq[mt];
    for (i, &x) in seq.iter().enumerate() {
        if g.heads[x] > ho {
            return i;
        }
    }
    seq.len()
}

#[inline(always)]
fn job_pred_end(g: &Graph, o: usize) -> u32 {
    g.he(o.saturating_sub(1)) & 0u32.wrapping_sub((g.oidx(o) > 0) as u32)
}

#[inline(always)]
fn job_succ_tail(g: &Graph, o: usize) -> u32 {
    g.qe((o + 1).min(g.pre.n_ops - 1))
        & 0u32.wrapping_sub((g.oidx(o) + 1 < g.jnops(g.ojob(o))) as u32)
}

#[inline(always)]
fn is_tabu_op(tabu_hi: &[usize], re_exp: &[usize], o: usize, it: usize) -> bool {
    unsafe { (*tabu_hi.get_unchecked(o) > it) & (*re_exp.get_unchecked(o) > it) }
}

fn critical_path(g: &Graph, makespan: u32, path: &mut Vec<usize>) {
    let n = g.pre.n_ops;
    let crit = |o: usize| g.hd(o) + g.qe(o) == makespan;
    let mut start = usize::MAX;
    if g.dur_pos {
        for &o in g.pre.job_off.iter() {
            if crit(o) && g.hd(o) == 0 {
                start = o;
                break;
            }
        }
    } else {
        for o in 0..n {
            if crit(o) && g.heads[o] == 0 {
                start = o;
                break;
            }
        }
    }
    if start == usize::MAX {
        let mut best = u32::MAX;
        for o in 0..n {
            if crit(o) && g.heads[o] < best {
                best = g.heads[o];
                start = o;
            }
        }
    }
    path.clear();
    let mut cur = start;
    loop {
        path.push(cur);
        let end = g.he(cur);
        let mut next = usize::MAX;
        let msc = unsafe { *g.ms.get_unchecked(cur) };
        if msc != usize::MAX {
            let v = msc;
            if crit(v) && g.hd(v) == end {
                next = v;
            }
        }
        if next == usize::MAX {
            if g.oidx(cur) + 1 < g.jnops(g.ojob(cur)) {
                let v = cur + 1;
                if crit(v) && g.hd(v) == end {
                    next = v;
                }
            }
        }
        if next == usize::MAX {
            break;
        }
        cur = next;
    }
}

#[inline]
fn n5_flush(m: usize, start: usize, run: usize, moves: &mut Vec<(usize, usize)>) {
    if run < 2 {
        return;
    }
    let npairs = run - 1;
    if npairs <= 6 {
        for i in 0..npairs {
            moves.push((m, start + i));
        }
    } else {
        let run_end = start + run - 1;
        for i in 0..3 {
            moves.push((m, start + i));
        }
        for i in 0..3 {
            moves.push((m, run_end - 3 + i));
        }
    }
}

fn n5_moves(g: &Graph, path: &[usize], moves: &mut Vec<(usize, usize)>, blk: &mut Vec<(u32, u32)>) {
    blk.clear();
    moves.clear();
    let mut s0 = 0usize;
    for i in 1..path.len() {
        let o = unsafe { *path.get_unchecked(i) };
        let prev = unsafe { *path.get_unchecked(i - 1) };
        if !(unsafe { *g.op_machine.get_unchecked(o) == *g.op_machine.get_unchecked(prev) }
            && unsafe { *g.mpos.get_unchecked(o) == *g.mpos.get_unchecked(prev) + 1 })
        {
            blk.push((s0 as u32, i as u32));
            s0 = i;
        }
    }
    if !path.is_empty() {
        blk.push((s0 as u32, path.len() as u32));
    }

    let nb = blk.len();
    for bi in 0..nb {
        let bs = blk[bi].0 as usize;
        let be = blk[bi].1 as usize;
        if be - bs < 2 {
            continue;
        }
        let m = g.op_machine[path[bs]];
        if bi != 0 {
            moves.push((m, g.mpos[path[bs]]));
        }
        if bi != nb - 1 {
            let p = g.mpos[path[be - 2]];
            if !(bi != 0 && p == g.mpos[path[bs]]) {
                moves.push((m, p));
            }
        }
    }
}

#[inline]
fn sweep_cap(pre: &Pre) -> usize {
    debug_assert!(pre.max_flex > 1);
    if pre.n_products >= 27 {
        60
    } else {
        80
    }
}

#[inline]
fn patience(pre: &Pre) -> usize {
    debug_assert!(pre.max_flex > 1);
    8_000
}

type HGraph = hybrid_engine::graph::Graph;
type HModel = hybrid_engine::model::Model;

fn mirror_load(hg: &mut HGraph, hm: &HModel, g: &Graph) -> bool {
    let mut sched: Vec<Vec<(usize, u32)>> = g
        .pre
        .job_nops
        .iter()
        .map(|&k| vec![(0usize, 0u32); k])
        .collect();
    for m in 0..g.machine_seq.len() {
        for (i, &o) in g.machine_seq[m].iter().enumerate() {
            let j = g.pre.op_job[o];
            let k = g.pre.op_idx[o];
            sched[j][k] = (m, i as u32);
        }
    }
    hg.load_schedule(hm, &sched)
}

fn tabu_run(
    g: &mut Graph,
    max_iter: usize,
    tenure: usize,
    full: bool,
    max_kicks: usize,
    fuel_floor: u64,
    rng: &mut SmallRng,
    hm: &HModel,
    use_gap: bool,
    abandon_above: u32,
    seed: &[u8; 32],
    bottleneck_m: usize,
) -> Option<u32> {
    let mut cur_real = g.eval()?;
    let mut hg = HGraph::new(hm);
    hg.bind_mirror(
        g.heads.as_mut_ptr(),
        g.hend.as_mut_ptr(),
        g.qend.as_mut_ptr(),
    );
    let mut inc = mirror_load(&mut hg, hm, g);
    if inc {
        match fast_mirror_eval(g, &mut hg) {
            Some(mk) => {
                debug_assert_eq!(mk, cur_real);
                cur_real = mk;
            }
            None => {
                inc = false;
            }
        }
        if !inc {
            cur_real = g.eval()?;
        }
    }
    let mut best_om: Vec<usize> = g.op_machine.clone();
    let mut best_ms: Vec<Vec<usize>> = g.machine_seq.clone();
    let mut best_real = cur_real;
    let mut re_exp: Vec<usize> = vec![0; g.pre.n_ops];
    let mut swap_tabu: HashMap<(usize, usize), usize> = HashMap::with_hasher(seeded_hasher(seed));
    let mut tabu_hi: Vec<usize> = vec![0; g.pre.n_ops];
    let mut no_improve = 0usize;
    let mut kick_failed = false;
    let mut best_est_machine: Vec<u32> = vec![INF; g.pre.num_machines];
    let max_no_improve = if max_kicks > 0 {
        patience(g.pre)
    } else {
        8 * tenure + 400
    };
    let sweep_cap = sweep_cap(g.pre);
    let machine_loads = |s: &Graph| -> Vec<u32> {
        s.machine_seq.iter().map(|row| {
            row.iter().map(|&o| s.du(o)).sum()
        }).collect()
    };
    let mut loads = machine_loads(g);
    let mut windows = vec![(usize::MAX, 0usize, 0usize); sweep_cap * g.pre.max_flex];
    let mut kicks_left = max_kicks;
    let n_ops = g.pre.n_ops;
    let mut slot_min = vec![(usize::MAX, 0usize, 0u32); n_ops];
    let mut blocks = FastCriticalBlocks::new(g.pre.n_ops);
    let mut path: Vec<usize> = Vec::with_capacity(n_ops);
    let mut moves: Vec<(usize, usize)> = Vec::with_capacity(n_ops);
    let mut blk: Vec<(u32, u32)> = Vec::with_capacity(n_ops);

    for it in 0..max_iter {
        if use_gap && it > 0 && best_real > abandon_above {
            let over = best_real - abandon_above;
            let need = if over > abandon_above / 100 { 3_000 } else { 5_400 };
            if no_improve >= need {
                break;
            }
        }
        if fuel_left() <= fuel_floor {
            break;
        }

        if full {
            let rotation = if no_improve < 256 {
                0
            } else {
                1 + (no_improve - 256) / 32
            };
            blocks.collect(g, cur_real, it, rotation, &mut path, &mut moves);
        } else {
            critical_path(g, cur_real, &mut path);
            n5_moves(g, &path, &mut moves, &mut blk);
        }
        if path.len() < 2 || (!full && moves.is_empty()) {
            break;
        }
        // Sample one flexible operation per stratum along the entire path.
        if path.len() > sweep_cap {
            path.retain(|&v| g.pre.eligible(v).len() > 1);
            let n = path.len();
            if n > sweep_cap {
                let offset = ((it * 7) % 16) * n / 16;
                for s in 0..sweep_cap {
                    path[s] = path[(s * n + offset) / sweep_cap];
                }
                path.truncate(sweep_cap);
            }
        }
        let mut best_swap: Option<(usize, usize)> = None;
        let mut best_est = INF;
        let mut best_tie = 0u32;
        let mut best_pair = (0usize, 0usize);
        let mut fb_swap: Option<(usize, usize)> = None;
        let mut fb_est = INF;
        let mut fb_pair = (0usize, 0usize);
        for &(m, p) in &moves {
            let a = g.machine_seq[m][p];
            let b = g.machine_seq[m][p + 1];
            if g.js[a] as usize == b {
                continue;
            }
            let pair = if a < b { (a, b) } else { (b, a) };
            let est = swap_estimate(g, m, p);
            let is_tabu = if tabu_hi[a] <= it || tabu_hi[b] <= it {
                false
            } else {
                swap_tabu.get(&pair).map_or(false, |&exp| exp > it)
            };
            debug_assert_eq!(is_tabu, swap_tabu.get(&pair).map_or(false, |&exp| exp > it));
            let tie = g.qe(a).max(g.qe(b));
            if (!is_tabu || est < best_real || est < best_est_machine[m])
                && (est < best_est || (est == best_est && tie > best_tie))
            {
                best_est = est;
                best_tie = tie;
                best_swap = Some((m, p));
                best_pair = pair;
            }
            if est < fb_est {
                fb_est = est;
                fb_swap = Some((m, p));
                fb_pair = pair;
            }
        }
        let mm = fast_machine_move::<true>(
            g, &path, best_real, &re_exp, it, &tabu_hi, sweep_cap, &loads, &mut windows,
            best_est, &mut slot_min,
        );
        let mm_l = mm.map_or(INF, |(_, _, _, l)| l);
        let xs = if best_est >= cur_real && mm_l >= cur_real {
            fast_machine_swap::<true>(
                g, &path, best_real, &re_exp, it, &tabu_hi, sweep_cap, &loads, &windows,
                best_est.min(mm_l),
            )
        } else {
            None
        };
        let xs_l = xs.map_or(INF, |(_, _, l)| l);
        if best_swap.is_none() && mm.is_none() && xs.is_none() {
            if let Some((m, p)) = fb_swap {
                best_swap = Some((m, p));
                best_est = fb_est;
                best_pair = fb_pair;
            } else {
                break;
            }
        }
        if let Some((m, _)) = best_swap {
            if best_est < best_est_machine[m] {
                best_est_machine[m] = best_est;
            }
        }
        if let Some((_, k, _, l)) = mm {
            if l < best_est_machine[k] {
                best_est_machine[k] = l;
            }
        }
        if let Some((_, u, l)) = xs {
            let k = g.op_machine[u];
            if l < best_est_machine[k] {
                best_est_machine[k] = l;
            }
        }
        let t_eff = tenure * 3 / 4 + rng.gen_range(0..=tenure / 2);
        let mut mg_revert: Option<(usize, usize, usize, u32)> = None;
        let mut swap_revert: Option<(usize, usize)> = None;
        let mut xs_revert: Option<(usize, usize, usize, u32, usize, usize, usize, u32)> = None;
        let mut xs_hg: Option<((u32, usize, u32), (u32, usize, u32))> = None;
        let mut hg_old: (u32, usize, u32) = (0, 0, 0);
        if xs_l < cur_real || (xs.is_some() && xs_l < mm_l && xs_l < best_est) {
            let (v, u, _) = xs.unwrap();
            let mv = g.op_machine[v];
            let k = g.op_machine[u];
            debug_assert_ne!(mv, k);
            debug_assert_eq!(
                Some(g.mpos[v]),
                g.machine_seq[mv].iter().position(|&x| x == v)
            );
            debug_assert_eq!(
                Some(g.mpos[u]),
                g.machine_seq[k].iter().position(|&x| x == u)
            );
            let pv = g.mpos[v];
            let pu = g.mpos[u];
            let dv_old = g.op_dur[v];
            let du_old = g.op_dur[u];
            let dv_new = g.pre.dur_on(v, k);
            let du_new = g.pre.dur_on(u, mv);
            g.machine_seq[k][pu] = v;
            g.machine_seq[mv][pv] = u;
            g.op_machine[v] = k;
            g.op_dur[v] = dv_new;
            g.op_machine[u] = mv;
            g.op_dur[u] = du_new;
            g.repair_adjacent(mv, pv);
            g.repair_adjacent(k, pu);
            if inc {
                let t1 = hg.reassign_at(v, k as u32, pu, dv_new);
                let t2 = hg.reassign_at(u, mv as u32, pv, du_new);
                xs_hg = Some((t1, t2));
            }
            re_exp[v] = it + t_eff;
            re_exp[u] = it + t_eff;
            if it + t_eff > tabu_hi[v] {
                tabu_hi[v] = it + t_eff;
            }
            if it + t_eff > tabu_hi[u] {
                tabu_hi[u] = it + t_eff;
            }
            xs_revert = Some((v, mv, pv, dv_old, u, k, pu, du_old));
        } else if mm_l < best_est {
            let (v, k, pos, _) = mm.unwrap();
            let m_old = g.op_machine[v];
            debug_assert_eq!(
                Some(g.mpos[v]),
                g.machine_seq[m_old].iter().position(|&x| x == v)
            );
            let p_old = g.mpos[v];
            let old_dur = g.op_dur[v];
            let dt = g.pre.dur_on(v, k);
            g.machine_seq[m_old].remove(p_old);
            g.op_machine[v] = k;
            g.op_dur[v] = dt;
            g.machine_seq[k].insert(pos, v);
            g.repair_span(m_old, p_old.saturating_sub(1), g.machine_seq[m_old].len());
            g.repair_span(k, pos.saturating_sub(1), g.machine_seq[k].len());
            if inc {
                hg_old = hg.reassign_at(v, k as u32, pos, dt);
            }
            re_exp[v] = it + t_eff;
            if it + t_eff > tabu_hi[v] {
                tabu_hi[v] = it + t_eff;
            }
            mg_revert = Some((v, m_old, p_old, old_dur));
        } else if let Some((m, p)) = best_swap {
            g.machine_seq[m].swap(p, p + 1);
            g.repair_adjacent(m, p);
            if inc {
                hg.swap_adjacent(best_pair.0 as u32, best_pair.1 as u32);
            }
            swap_tabu.insert(best_pair, it + t_eff);
            if it + t_eff > tabu_hi[best_pair.0] {
                tabu_hi[best_pair.0] = it + t_eff;
            }
            if it + t_eff > tabu_hi[best_pair.1] {
                tabu_hi[best_pair.1] = it + t_eff;
            }
            swap_revert = Some((m, p));
        } else {
            break;
        }
        let ev = if inc {
            fast_mirror_eval(g, &mut hg)
        } else {
            g.eval()
        };
        if inc {
            if let Some((v, _, _, _)) = mg_revert {
                g.hend[v] = g.heads[v] + g.op_dur[v];
            }
            if let Some((v, _, _, _, u, _, _, _)) = xs_revert {
                g.hend[v] = g.heads[v] + g.op_dur[v];
                g.hend[u] = g.heads[u] + g.op_dur[u];
            }
        }
        cur_real = match ev {
            Some(r) => {
                if let Some((v, m, _, d)) = mg_revert {
                    loads[m] -= d;
                    loads[g.op_machine[v]] += g.du(v);
                }
                if let Some((v, mv, _, dv, u, k, _, du)) = xs_revert {
                    loads[mv] = loads[mv] - dv + g.du(u);
                    loads[k] = loads[k] - du + g.du(v);
                }
                r
            }
            None => {
                if let Some((v, mv, pv, dv_old, u, k, pu, du_old)) = xs_revert {
                    debug_assert_eq!(g.machine_seq[mv][pv], u);
                    debug_assert_eq!(g.machine_seq[k][pu], v);
                    g.machine_seq[k][pu] = u;
                    g.machine_seq[mv][pv] = v;
                    g.op_machine[v] = mv;
                    g.op_dur[v] = dv_old;
                    g.op_machine[u] = k;
                    g.op_dur[u] = du_old;
                    g.repair_adjacent(mv, pv);
                    g.repair_adjacent(k, pu);
                    if inc {
                        if let Some((t1, t2)) = xs_hg {
                            hg.undo_reassign(u, t2);
                            hg.undo_reassign(v, t1);
                        }
                    }
                } else if let Some((v, m_old, p_old, old_dur)) = mg_revert {
                    let k = g.op_machine[v];
                    debug_assert_eq!(
                        Some(g.mpos[v]),
                        g.machine_seq[k].iter().position(|&x| x == v)
                    );
                    let pn = g.mpos[v];
                    g.machine_seq[k].remove(pn);
                    g.op_machine[v] = m_old;
                    g.op_dur[v] = old_dur;
                    g.machine_seq[m_old].insert(p_old, v);
                    g.repair_machine(k);
                    g.repair_machine(m_old);
                    if inc {
                        hg.undo_reassign(v, hg_old);
                    }
                } else if let Some((m, p)) = swap_revert {
                    let a = g.machine_seq[m][p];
                    let b = g.machine_seq[m][p + 1];
                    g.machine_seq[m].swap(p, p + 1);
                    g.repair_adjacent(m, p);
                    if inc {
                        hg.swap_adjacent(a as u32, b as u32);
                    }
                }
                let ev2 = if inc {
                    fast_mirror_eval(g, &mut hg)
                } else {
                    g.eval()
                };
                if inc {
                    if let Some((v, _, _, _)) = mg_revert {
                        g.hend[v] = g.heads[v] + g.op_dur[v];
                    }
                    if let Some((v, _, _, _, u, _, _, _)) = xs_revert {
                        g.hend[v] = g.heads[v] + g.op_dur[v];
                        g.hend[u] = g.heads[u] + g.op_dur[u];
                    }
                }
                match ev2 {
                    Some(r) => r,
                    None => break,
                }
            }
        };
        if cur_real < best_real {
            best_real = cur_real;
            best_om.copy_from_slice(&g.op_machine);
            for (dst, src) in best_ms.iter_mut().zip(g.machine_seq.iter()) {
                dst.clear();
                dst.extend_from_slice(src);
            }
            for e in best_est_machine.iter_mut() {
                if *e != INF {
                    if *e < best_real {
                        *e += (best_real - *e) / 2;
                    } else {
                        *e -= (*e - best_real) / 2;
                    }
                }
            }
            no_improve = 0;
            kick_failed = false;
        } else {
            no_improve += 1;
            if no_improve >= max_no_improve {
                if kicks_left == 0 || kick_failed {
                    break;
                }
                g.reset(&best_om, &best_ms);
                kick_critical(g, 3 + (max_kicks - kicks_left), rng, bottleneck_m);
                if inc {
                    inc = mirror_load(&mut hg, hm, g);
                }
                cur_real = match if inc {
                    fast_mirror_eval(g, &mut hg)
                } else {
                    g.eval()
                } {
                    Some(r) => r,
                    None => break,
                };
                loads = machine_loads(g);
                re_exp.fill(0);
                swap_tabu.clear();
                for h in tabu_hi.iter_mut() {
                    *h = 0;
                }
                for e in best_est_machine.iter_mut() {
                    *e = INF;
                }
                no_improve = 0;
                kicks_left -= 1;
                kick_failed = true;
            }
        }
    }
    g.reset(&best_om, &best_ms);
    g.eval()
}

fn kick(g: &mut Graph, k: usize, rng: &mut SmallRng) {
    if g.eval().is_none() {
        return;
    }
    let nm = g.pre.num_machines;
    let mut applied = 0usize;
    let mut attempts = 0usize;
    while applied < k && attempts < k * 5 {
        attempts += 1;
        if rng.gen_bool(0.7) {
            let m = rng.gen_range(0..nm);
            let len = g.machine_seq[m].len();
            if len < 2 {
                continue;
            }
            let p = rng.gen_range(0..len - 1);
            g.machine_seq[m].swap(p, p + 1);
            g.repair_machine(m);
            if g.eval().is_none() {
                g.machine_seq[m].swap(p, p + 1);
                g.repair_machine(m);
            } else {
                applied += 1;
            }
        } else {
            let o = rng.gen_range(0..g.pre.n_ops);
            let j = g.pre.op_job[o];
            let oi = g.pre.op_idx[o];
            let flex = g.pre.job_ops[j][oi].len();
            if flex < 2 {
                continue;
            }
            let m_old = g.op_machine[o];
            let (k2, dt) = g.pre.job_ops[j][oi][rng.gen_range(0..flex)];
            if k2 == m_old {
                continue;
            }
            debug_assert_eq!(
                Some(g.mpos[o]),
                g.machine_seq[m_old].iter().position(|&x| x == o)
            );
            let p_old = g.mpos[o];
            let dur_old = g.op_dur[o];
            g.machine_seq[m_old].remove(p_old);
            g.op_machine[o] = k2;
            g.op_dur[o] = dt;
            let pins = insert_pos(g, k2, o);
            g.machine_seq[k2].insert(pins, o);
            g.repair_machine(m_old);
            g.repair_machine(k2);
            if g.eval().is_none() {
                debug_assert_eq!(
                    Some(g.mpos[o]),
                    g.machine_seq[k2].iter().position(|&x| x == o)
                );
                let pn = g.mpos[o];
                g.machine_seq[k2].remove(pn);
                g.op_machine[o] = m_old;
                g.op_dur[o] = dur_old;
                g.machine_seq[m_old].insert(p_old, o);
                g.repair_machine(k2);
                g.repair_machine(m_old);
            } else {
                applied += 1;
            }
        }
    }
    let _ = g.eval();
}

fn kick_critical(g: &mut Graph, strength: usize, rng: &mut SmallRng, bottleneck_m: usize) {
    let cur = match g.eval() {
        Some(r) => r,
        None => return,
    };
    let mut path: Vec<usize> = Vec::new();
    critical_path(g, cur, &mut path);
    if path.len() < 2 {
        kick(g, strength, rng);
        return;
    }
    let mut cands: Vec<(usize, usize)> = Vec::with_capacity(path.len() * 2);
    for &u in &path {
        let m = g.op_machine[u];
        debug_assert_eq!(
            Some(g.mpos[u]),
            g.machine_seq[m].iter().position(|&x| x == u)
        );
        {
            let pos = g.mpos[u];
            if pos > 0 {
                cands.push((m, pos - 1));
            }
            if pos + 1 < g.machine_seq[m].len() {
                cands.push((m, pos));
            }
        }
    }
    cands.sort_unstable();
    cands.dedup();
    if cands.is_empty() {
        kick(g, strength, rng);
        return;
    }
    let mut weighted: Vec<(usize, usize)> = Vec::with_capacity(cands.len() * 2);
    for &c in &cands {
        weighted.push(c);
        if c.0 == bottleneck_m {
            weighted.push(c);
        }
    }
    let mut applied = 0usize;
    let mut attempts = 0usize;
    while applied < strength && attempts < strength * 5 {
        attempts += 1;
        let (m, pos) = weighted[rng.gen_range(0..weighted.len())];
        if pos + 1 < g.machine_seq[m].len() {
            g.machine_seq[m].swap(pos, pos + 1);
            g.repair_machine(m);
            if g.eval().is_none() {
                g.machine_seq[m].swap(pos, pos + 1);
                g.repair_machine(m);
            } else {
                applied += 1;
            }
        }
    }
    let _ = g.eval();
}

fn most_loaded_machine(pre: &Pre) -> usize {
    let mut loads = vec![0.0; pre.num_machines];
    for op in 0..pre.n_ops {
        let options = pre.eligible(op);
        let affordable = options.iter().map(|choice| choice.1).min().unwrap();
        let share = f64::from(affordable) / options.len() as f64;
        for &(machine, _) in options {
            loads[machine] += share;
        }
    }
    let mut best = 0;
    for machine in 1..loads.len() {
        if loads[machine] > loads[best] {
            best = machine;
        }
    }
    best
}

pub fn solve(challenge: &Challenge, save: &dyn Fn(&Solution) -> Result<()>) -> Result<()> {
    let p = Pre::build(challenge);
    let entry = fuel_left();
    dispatch_search(challenge, &p, save, entry, 43_000_000_000)
}

fn reflect_schedule(pre: &Pre, solution: &Solution, span: u32) -> Solution {
    let mut result = solution.clone();
    // Use the existing table in the source orientation. Its access pattern
    // does not depend on the randomized hash tables in the challenge.
    for (j, row) in result.job_schedule.iter_mut().enumerate() {
        for (i, (machine, start)) in row.iter_mut().enumerate() {
            let op = pre.op_id(j, i);
            *start = span - *start - pre.dur_tab[op * pre.num_machines + *machine];
        }
        row.reverse();
    }
    result
}

fn schedule_order(pre: &Pre, solution: &Solution) -> (Vec<usize>, Vec<Vec<usize>>) {
    let mut assignment = vec![0; pre.n_ops];
    let mut orders = vec![Vec::new(); pre.num_machines];
    for (j, row) in solution.job_schedule.iter().enumerate() {
        for (i, &(m, t)) in row.iter().enumerate() {
            let id = pre.op_id(j, i);
            assignment[id] = m;
            orders[m].push((t, id));
        }
    }
    let orders = orders
        .into_iter()
        .map(|mut row| {
            row.sort_unstable();
            row.into_iter().map(|(_, op)| op).collect()
        })
        .collect();
    (assignment, orders)
}

fn fast_slot_head(graph: &Graph, row: &[usize], slot: usize) -> u32 {
    if slot == 0 {
        0
    } else {
        graph.he(unsafe { *row.get_unchecked(slot - 1) })
    }
}

#[inline(always)]
fn fast_slot_tail(graph: &Graph, row: &[usize], slot: usize) -> u32 {
    if slot == row.len() {
        0
    } else {
        graph.qe(unsafe { *row.get_unchecked(slot) })
    }
}

// The first slot is controlled by the job release, and the last by
// its delivery tail. At each interior slot both machine times dominate.
#[inline(always)]
fn fast_cheapest_insertion(
    graph: &Graph,
    sequence: &[usize],
    left: usize,
    right: usize,
    release: u32,
    tail: u32,
) -> (usize, u32) {
    if left == right {
        return (left, release + tail);
    }
    unsafe {
        let mut best = release + fast_slot_tail(graph, sequence, left);
        let mut at = left;
        for slot in left + 1..right {
            let estimate = graph.he(*sequence.get_unchecked(slot - 1))
                + graph.qe(*sequence.get_unchecked(slot));
            let better = estimate < best;
            best = choose_u32(better, estimate, best);
            at = choose_usize(better, slot, at);
        }
        let end = fast_slot_head(graph, sequence, right) + tail;
        if end < best {
            (right, end)
        } else {
            (at, best)
        }
    }
}

fn fast_machine_move<const SLACK_MOVES: bool>(
    g: &Graph,
    path: &[usize],
    best_real: u32,
    re_exp: &[usize],
    it: usize,
    tabu_hi: &[usize],
    sweep_cap: usize,
    loads: &[u32],
    windows: &mut [(usize, usize, usize)],
    cutoff: u32,
    slot_min: &mut [(usize, usize, u32)],
) -> Option<(usize, usize, usize, u32)> {
    let mut chosen = None;
    let mut bl = cutoff;
    let mut seen = 0usize;
    for &v in path {
        let elig = g.pre.eligible(v);
        if elig.len() < 2 {
            continue;
        }
        seen += 1;
        if seen > sweep_cap {
            break;
        }
        let m_cur = unsafe { *g.op_machine.get_unchecked(v) };
        let rpj = job_pred_end(g, v);
        let qsj = job_succ_tail(g, v);
        let tabu = is_tabu_op(tabu_hi, re_exp, v, it);
        let offset = (seen - 1) * g.pre.max_flex;
        let job_bound = rpj + qsj;
        for (i, &(k, pk)) in elig.iter().enumerate() {
            if k == m_cur {
                continue;
            }
            let ceiling = if tabu { bl.min(best_real) } else { bl };
            if job_bound.max(loads[k]).saturating_add(pk) >= ceiling {
                continue;
            }
            let sequence = unsafe { g.machine_seq.get_unchecked(k) };
            let left = sequence.partition_point(|&op| g.he(op) <= rpj);
            let mut right = left;
            let mut slot = left;
            // The load and job bounds above guarantee pk < ceiling.
            let mut estimate = ceiling - pk;
            if left > 0 && g.qe(sequence[left - 1]) <= qsj {
                right = sequence[..left - 1].partition_point(|&op| g.qe(op) > qsj);
                if !SLACK_MOVES {
                    continue;
                }
                slot = right + (it + v) % (left - right + 1);
                estimate = job_bound;
            } else {
                let mut h = rpj;
                loop {
                    let q = fast_slot_tail(g, sequence, right);
                    let value = h.saturating_add(q.max(qsj));
                    let better = value < estimate;
                    estimate = choose_u32(better, value, estimate);
                    slot = choose_usize(better, right, slot);
                    if q <= qsj {
                        break;
                    }
                    right += 1;
                    // All eight interior slots have machine-controlled
                    // heads and tails. The last operation uniquely keys
                    // this block until the next accepted or reverted move.
                    while right & 7 == 1 && right + 7 < sequence.len() {
                        let last = sequence[right + 7];
                        let tail = g.qe(last);
                        if tail <= qsj {
                            break;
                        }
                        let cached = &mut slot_min[last];
                        if cached.0 != it {
                            let (at, cost) = fast_cheapest_insertion(
                                g, sequence, right, right + 7,
                                g.he(sequence[right - 1]), tail,
                            );
                            *cached = (it, at, cost);
                        }
                        if cached.2 < estimate {
                            estimate = cached.2;
                            slot = cached.1;
                        }
                        right += 8;
                    }
                    h = g.he(sequence[right - 1]);
                    if h.saturating_add(qsj) >= estimate {
                        break;
                    }
                }
            }
            // A truncated scan leaves the exchange search to find its
            // own tail boundary. Never publish a partial window.
            if right < left || fast_slot_tail(g, sequence, right) <= qsj {
                windows[offset + i] = (it, left, right);
            }
            let bound = estimate.saturating_add(pk);
            if bound < ceiling {
                chosen = Some((v, k, slot, bound));
                bl = bound;
            }
        }
    }
    chosen
}

fn fast_machine_swap<const SLACK_MOVES: bool>(
    g: &Graph,
    path: &[usize],
    best_real: u32,
    re_exp: &[usize],
    it: usize,
    tabu_hi: &[usize],
    sweep_cap: usize,
    loads: &[u32],
    windows: &[(usize, usize, usize)],
    cutoff: u32,
) -> Option<(usize, usize, u32)> {
    let (mut bv, mut bu, mut bl) = (0usize, 0usize, cutoff);
    let mut seen = 0usize;
    for &v in path {
        let elig_v = g.pre.eligible(v);
        if elig_v.len() < 2 {
            continue;
        }
        seen += 1;
        if seen > sweep_cap {
            break;
        }
        let mv = unsafe { *g.op_machine.get_unchecked(v) };
        let pv = unsafe { *g.mpos.get_unchecked(v) };
        let rpv = job_pred_end(g, v);
        let qsv = job_succ_tail(g, v);
        let v_tabu = is_tabu_op(tabu_hi, re_exp, v, it);
        let assigned = unsafe { g.machine_seq.get_unchecked(mv) };
        let hu_base = fast_slot_head(g, assigned, pv);
        let tu_base = fast_slot_tail(g, assigned, pv + 1);
        let offset = (seen - 1) * g.pre.max_flex;
        let remaining = (loads[mv] - g.du(v)).max(hu_base + tu_base);
        for (i, &(k, pvk)) in elig_v.iter().enumerate() {
            if k == mv {
                continue;
            }
            let cap = if v_tabu { bl.min(best_real) } else { bl };
            if (rpv + qsv).saturating_add(pvk) >= cap || remaining >= cap {
                continue;
            }
            let seq = unsafe { g.machine_seq.get_unchecked(k) };
            let len = seq.len();
            if len == 0 {
                continue;
            }
            let (stamp, lo, hi) = windows[offset + i];
            let (left, right) = if stamp == it {
                (lo, hi)
            } else {
                (
                    seq.partition_point(|&op| g.he(op) <= rpv),
                    seq.partition_point(|&op| g.qe(op) > qsv),
                )
            };
            if !SLACK_MOVES && left > right {
                continue;
            }
            let hi = right.max(left).min(len - 1);
            for pos in left.min(right)..hi + 1 {
                let u = unsafe { *seq.get_unchecked(pos) };
                if (loads[k] - g.du(u)).saturating_add(pvk) >= bl.min(cap) {
                    continue;
                }
                let pumv = g.pre.dur_on(u, mv);
                if remaining.saturating_add(pumv) >= bl.min(cap) {
                    continue;
                }
                let hv = fast_slot_head(g, seq, pos).max(rpv);
                let tv = fast_slot_tail(g, seq, pos + 1).max(qsv);
                let l_v = hv.saturating_add(pvk).saturating_add(tv);
                if l_v >= bl.min(cap) {
                    continue;
                }
                let l_u = hu_base.max(job_pred_end(g, u))
                    .saturating_add(pumv).saturating_add(tu_base.max(job_succ_tail(g, u)));
                let l = l_v.max(l_u);
                if l >= bl {
                    continue;
                }
                let take = !(v_tabu | is_tabu_op(tabu_hi, re_exp, u, it)) | (l < best_real);
                bv = choose_usize(take, v, bv);
                bu = choose_usize(take, u, bu);
                bl = choose_u32(take, l, bl);
            }
        }
    }
    if bl == cutoff {
        None
    } else {
        Some((bv, bu, bl))
    }
}

struct FastCriticalBlocks {
    marks: Vec<usize>,
    pending: Vec<usize>,
    blocks: Vec<(usize, usize, usize)>,
}

impl FastCriticalBlocks {
    fn new(operations: usize) -> Self {
        Self {
            marks: vec![0; operations],
            pending: Vec::with_capacity(operations),
            blocks: Vec::new(),
        }
    }

    #[inline]
    fn tight(graph: &Graph, from: usize, to: usize, makespan: u32) -> bool {
        to != usize::MAX
            && graph.he(from) == graph.hd(to)
            && graph.hd(to) + graph.qe(to) == makespan
    }

    fn collect(
        &mut self,
        graph: &Graph,
        makespan: u32,
        iteration: usize,
        rotation: usize,
        path: &mut Vec<usize>,
        moves: &mut Vec<(usize, usize)>,
    ) {
        let visit = iteration + 1;
        self.pending.clear();
        self.blocks.clear();
        moves.clear();
        path.clear();
        for &first in &graph.pre.job_off {
            if graph.hd(first) == 0 && graph.qe(first) == makespan {
                self.marks[first] = visit;
                self.pending.push(first);
            }
        }
        let roots = self.pending.len();
        if roots == 0 {
            return;
        }
        self.pending.swap(rotation % roots, roots - 1);
        let mut turns = rotation / roots;
        let mut tracing = true;
        while let Some(op) = self.pending.pop() {
            let base = self.pending.len();
            let machine_next = graph.ms[op];
            let follows_machine = Self::tight(graph, op, machine_next, makespan);
            if follows_machine {
                let before = graph.mp[op];
                if before == usize::MAX || graph.he(before) != graph.hd(op) {
                    let mut last = machine_next;
                    while Self::tight(graph, last, graph.ms[last], makespan) {
                        last = graph.ms[last];
                    }
                    self.blocks
                        .push((graph.op_machine[op], graph.mpos[op], graph.mpos[last]));
                }
                if self.marks[machine_next] != visit {
                    self.marks[machine_next] = visit;
                    self.pending.push(machine_next);
                }
            }
            let next_job = graph.js[op] as usize;
            if next_job < graph.pre.n_ops
                && Self::tight(graph, op, next_job, makespan)
                && self.marks[next_job] != visit
            {
                self.marks[next_job] = visit;
                self.pending.push(next_job);
            }
            // The first descent of the DFS supplies the flexible path.
            // Preserve machine-first traversal until the search stalls.
            if tracing {
                path.push(op);
                let added = self.pending.len() - base;
                if added == 2 {
                    if turns & 1 == 0 {
                        self.pending.swap(base, base + 1);
                    }
                    turns = turns.rotate_right(1);
                }
                tracing = added != 0;
            }
        }
        self.blocks.sort_unstable();
        for &(machine, start, last) in &self.blocks {
            n5_flush(machine, start, last - start + 1, moves);
        }
    }
}

#[inline(always)]
fn fast_mirror_eval(g: &mut Graph, hg: &mut HGraph) -> Option<u32> {
    let mk = hg.evaluate_tracked_js()?;
    hg.compute_tails_tracked_js();
    if hg.chg_full {
        let n = g.pre.n_ops;
        for o in 0..n {
            unsafe {
                let h = *hg.head.get_unchecked(o);
                *g.heads.get_unchecked_mut(o) = h;
                *g.hend.get_unchecked_mut(o) = h + *hg.dur.get_unchecked(o);
                *g.qend.get_unchecked_mut(o) = *hg.qend.get_unchecked(o);
            }
        }
    }
    hg.chg_n = 0;
    hg.chg_full = false;
    Some(mk)
}

struct MachinePrices {
    price: Vec<i32>,
    cheapest: Vec<i32>,
    tail: Vec<u32>,
    average: u32,
    premiums: Vec<Vec<(usize, i32)>>,
}
impl MachinePrices {
    fn new(p: &Pre) -> Self {
        let mut price = vec![1024i32; p.num_machines];
        let total: u64 = (0..p.n_ops)
            .map(|op| p.eligible(op).iter().map(|x| x.1).min().unwrap() as u64)
            .sum();
        let target = (total / p.num_machines as u64).max(1) as i64;
        let mut smooth = vec![0i32; p.num_machines];
        for round in 0..56 {
            let mut load = vec![0i64; p.num_machines];
            for op in 0..p.n_ops {
                let &(m, d) = p
                    .eligible(op)
                    .iter()
                    .min_by_key(|&&(m, d)| i64::from(price[m]) * i64::from(d))
                    .unwrap();
                load[m] += i64::from(d);
            }
            let mean = load.iter().sum::<i64>() / p.num_machines as i64;
            for m in 0..p.num_machines {
                price[m] = (price[m]
                    + ((load[m] - mean) * 130 / (target * (1 + round / 5))) as i32)
                    .clamp(600, 1500);
                if round >= 40 {
                    smooth[m] += price[m];
                }
            }
        }
        for (v, s) in price.iter_mut().zip(smooth) {
            *v = s / 16;
        }
        let cheapest: Vec<i32> = (0..p.n_ops)
            .map(|op| {
                p.eligible(op)
                    .iter()
                    .map(|&(m, d)| price[m] * d as i32)
                    .min()
                    .unwrap()
            })
            .collect();
        let mut tail = vec![0; p.n_ops];
        for j in 0..p.num_jobs {
            let mut sum = 0;
            for i in (0..p.job_nops[j]).rev() {
                let op = p.op_id(j, i);
                sum += p.eligible(op).iter().map(|x| x.1).min().unwrap();
                tail[op] = sum;
            }
        }
        let premiums = (0..p.n_ops)
            .map(|op| {
                p.eligible(op)
                    .iter()
                    .map(|&(m, d)| (m, (price[m] * d as i32 - cheapest[op]) / 128))
                    .collect()
            })
            .collect();
        Self {
            price,
            cheapest,
            tail,
            premiums,
            average: (total / p.n_ops as u64).max(1) as u32,
        }
    }
}

// Keep the dense implementation when job indices exceed the sparse mask.
#[derive(Default)]
struct DenseWork {
    u: Vec<i32>,
    v: Vec<i32>,
    owner: Vec<usize>,
    pred: Vec<usize>,
    dist: Vec<i32>,
    visited: Vec<bool>,
    waiting: Vec<usize>,
}

fn dense_match(
    cost: &[i32], rows: usize, cols: usize, result: &mut [usize], work: &mut DenseWork,
) {
    let DenseWork { u, v, owner, pred, dist, visited, waiting } = work;
    u.resize(rows + 1, 0);
    v.clear();
    v.resize(cols + 1, 0);
    owner.clear();
    owner.resize(cols + 1, 0);
    pred.resize(cols + 1, 0);
    dist.resize(cols + 1, 0);
    visited.resize(cols + 1, false);
    waiting.clear();
    // Independent row minima can be matched immediately. Their zero reduced
    // costs remain valid when augmenting the rows that compete for a job.
    for row in 1..=rows {
        let values = &cost[(row - 1) * cols..row * cols];
        let best = result[row - 1];
        u[row] = values[best];
        if owner[best + 1] == 0 {
            owner[best + 1] = row;
        } else {
            waiting.push(row);
        }
    }
    for row in waiting.drain(..) {
        owner[0] = row;
        dist.fill(i32::MAX / 4);
        visited.fill(false);
        let mut j = 0;
        loop {
            visited[j] = true;
            let current = owner[j];
            let mut delta = i32::MAX / 4;
            let mut next = 0;
            for k in 1..=cols {
                if visited[k] {
                    continue;
                }
                let reduced = cost[(current - 1) * cols + k - 1] - u[current] - v[k];
                if reduced < dist[k] {
                    dist[k] = reduced;
                    pred[k] = j;
                }
                if dist[k] < delta {
                    delta = dist[k];
                    next = k;
                }
            }
            for k in 0..=cols {
                if visited[k] {
                    u[owner[k]] += delta;
                    v[k] -= delta;
                } else {
                    dist[k] -= delta;
                }
            }
            j = next;
            if owner[j] == 0 {
                break;
            }
        }
        while j != 0 {
            let prev = pred[j];
            owner[j] = owner[prev];
            j = prev;
        }
    }
    result.fill(usize::MAX);
    for k in 1..=cols {
        if owner[k] > 0 {
            result[owner[k] - 1] = k - 1;
        }
    }
}

#[derive(Default)]
struct MatchWork {
    u: Vec<i32>,
    v: Vec<i32>,
    owner: Vec<usize>,
    pred: Vec<usize>,
    dist: Vec<i32>,
    job_mask: Vec<u64>,
    tree: Vec<usize>,
    waiting: Vec<usize>,
}

fn match_jobs_to_machines(
    cost: &[i32], rows: usize, cols: usize, result: &mut [usize], work: &mut MatchWork,
) {
    let MatchWork { u, v, owner, pred, dist, job_mask, tree, waiting } = work;
    let jobs = cols - rows;
    u.resize(rows + 1, 0);
    owner.clear();
    owner.resize(cols + 1, 0);
    waiting.clear();
    // Independent row minima can be matched immediately. Their zero reduced
    // costs remain valid when augmenting the rows that compete for a job.
    for row in 1..=rows {
        let values = &cost[(row - 1) * cols..row * cols];
        let best = result[row - 1];
        u[row] = values[best];
        if owner[best + 1] == 0 {
            owner[best + 1] = row;
        } else {
            waiting.push(row);
        }
    }
    if waiting.is_empty() {
        return;
    }
    v.clear();
    v.resize(jobs + 1, 0);
    pred.resize(cols + 1, 0);
    dist.resize(jobs + 1, 0);
    dist[0] = 0;
    for row in waiting.drain(..) {
        owner[0] = row;
        tree.clear();
        let mut reached = 0u64;
        let mut settled = 0u64;
        let mut dummy = (i32::MAX, 0usize);
        let mut j = 0usize;
        let total = loop {
            tree.push(j);
            let current = owner[j];
            let values = &cost[(current - 1) * cols..current * cols];
            let base = dist[j] - u[current];

            // A row entered through a real job has its private dummy free.
            // Its dummy dominates every ineligible edge and has zero dual.
            let d = jobs + current;
            let offer = (base + values[d - 1], d);
            if offer < dummy {
                dummy = offer;
                pred[d] = j;
            }

            // Distances are absolute. The reached mask makes stale entries
            // from earlier augmentations irrelevant without clearing dist.
            let edges = job_mask[current - 1];
            let mut scan = (reached | edges) & !settled;
            let mut best = (i32::MAX, 0usize);
            while scan != 0 {
                let idx = scan.trailing_zeros() as usize;
                scan &= scan - 1;
                let bit = 1u64 << idx;
                let k = idx + 1;
                if edges & bit != 0 {
                    let alt = base + values[idx] - v[k];
                    if reached & bit == 0 || alt < dist[k] {
                        dist[k] = alt;
                        pred[k] = j;
                    }
                }
                // Ascending bit order preserves the original column ties.
                if dist[k] < best.0 {
                    best = (dist[k], k);
                }
            }
            reached |= edges;
            let (distance, next) = best.min(dummy);
            j = next;
            if owner[j] == 0 {
                break distance;
            }
            settled |= 1u64 << (j - 1);
        };
        // Apply all dual changes since each column entered the tree.
        for &k in tree.iter() {
            let delta = total - dist[k];
            u[owner[k]] += delta;
            v[k] -= delta;
        }
        while j != 0 {
            let prev = pred[j];
            owner[j] = owner[prev];
            j = prev;
        }
    }
    result.fill(usize::MAX);
    for k in 1..=cols {
        if owner[k] > 0 {
            result[owner[k] - 1] = k - 1;
        }
    }
}

#[derive(Clone)]
struct DispatchState {
    avail: Vec<u32>,
    ready: Vec<u32>,
    next: Vec<usize>,
    assign: Vec<usize>,
    orders: Vec<Vec<usize>>,
    now: u32,
    count: usize,
    extra: i64,
}
fn extend_dispatch(
    p: &Pre,
    market: &MachinePrices,
    rng: &mut SmallRng,
    variant: usize,
    stop: usize,
    state: &mut DispatchState,
    work: &mut MatchWork,
) -> Vec<(usize, usize)> {
    let nm = p.num_machines;
    let avail = &mut state.avail;
    let ready = &mut state.ready;
    let next = &mut state.next;
    let mut placed = Vec::with_capacity(stop - state.count);
    let mut slots = vec![usize::MAX; nm];
    let mut machines: Vec<_> = (0..nm).collect();
    let mut jobs: Vec<_> = (0..p.num_jobs)
        .filter(|&j| next[j] < p.job_nops[j])
        .collect();
    let mut costs = Vec::new();
    let mut matching = vec![usize::MAX; nm];
    let mut chosen = Vec::new();
    let a = [9, 15, 24, 40, 65, 95][variant % 6];
    let gap = [35, 75, 140, 230][(variant / 2) % 4];
    let noise = [1, 4, 12, 25][(variant / 3) % 4];
    let batch = [5, 9, 14, 7][variant % 4];
    let mut now = state.now;
    let mut count = state.count;
    while count < stop {
        machines.sort_unstable_by_key(|&m| (avail[m], m));
        let first = avail[machines[0]].max(now);
        let width = nm.min(batch + 5 + variant % 5);
        let cols = jobs.len() + width;
        if jobs.len() > 64 { costs.clear(); }
        costs.resize(width * cols, 500_000);
        work.job_mask.resize(width, 0);
        slots.fill(usize::MAX);
        for (i, &m) in machines[..width].iter().enumerate() {
            slots[m] = i;
            work.job_mask[i] = 0;
            matching[i] = jobs.len() + i;
            costs[i * cols + matching[i]] = 150_000;
        }
        let salt = rng.gen::<u32>() | 1;
        let reserve_weight = [11, 6, 16, 0, 9][variant % 5];
        for (k, &j) in jobs.iter().enumerate() {
            let op = p.op_id(j, next[j]);
            let release = ready[j];
            let min_start = release.max(first);
            let urgency = (market.tail[op] + release.saturating_sub(first)) as i32
                * (1 + (variant % 3) as i32);
            let mut opportunity = i32::MAX;
            for &(m, premium) in &market.premiums[op] {
                if slots[m] == usize::MAX {
                    let wait = avail[m].saturating_sub(min_start) as i32;
                    opportunity = opportunity.min(premium * a + wait * 20);
                }
            }
            let credit = opportunity.min(market.average as i32 * 28) * reserve_weight / 16;
            let job_bit = 1u64.wrapping_shl(k as u32);
            for &(m, premium) in &market.premiums[op] {
                let i = slots[m];
                if i == usize::MAX {
                    continue;
                }
                work.job_mask[i] |= job_bit;
                let start = avail[m].max(release);
                let wasted = start.saturating_sub(avail[m].max(first));
                let key = (op as u32)
                    .wrapping_add((m as u32).wrapping_mul(0x9e3779b9))
                    .wrapping_mul(salt);
                let jitter = ((key >> 24) as i32 * noise) >> 5;
                costs[i * cols + k] =
                    (start.saturating_sub(first) as i32) * 12 + (wasted as i32) * gap + premium * a
                        - urgency
                        - credit
                        + jitter;
                let old = matching[i];
                if (costs[i * cols + k], k) < (costs[i * cols + old], old) {
                    matching[i] = k;
                }
            }
        }
        if jobs.len() <= 64 {
            match_jobs_to_machines(&costs, width, cols, &mut matching[..width], work);
        } else {
            dense_match(&costs, width, cols, &mut matching[..width], &mut DenseWork::default());
        }
        chosen.clear();
        for (i, &m) in machines[..width].iter().enumerate() {
            let k = matching[i];
            if k >= jobs.len() || costs[i * cols + k] >= 150_000 {
                continue;
            }
            let j = jobs[k];
            chosen.push((avail[m].max(ready[j]), avail[m], m, j));
        }
        if chosen.is_empty() {
            // The first machines can all be ineligible late in a schedule.
            for &j in &jobs {
                let op = p.op_id(j, next[j]);
                for &(m, _) in p.eligible(op) {
                    chosen.push((avail[m].max(ready[j]), avail[m], m, j));
                }
            }
            chosen.sort_unstable();
            chosen.truncate(1);
        } else {
            chosen.sort_unstable();
            chosen.truncate(batch.min(stop - count));
        }
        for &(t, _, m, j) in &chosen {
            let op = p.op_id(j, next[j]);
            let finish = t + p.dur_on(op, m);
            state.extra += i64::from(finish - avail[m]) * i64::from(market.price[m])
                - i64::from(market.cheapest[op]);
            placed.push((op, m));
            avail[m] = finish;
            ready[j] = finish;
            next[j] += 1;
            count += 1;
        }
        now = chosen[0].0;
        jobs.retain(|&j| next[j] < p.job_nops[j]);
    }

    state.count = count;
    state.now = now;
    placed
}
// Price the remaining work and bound the finish of the longest remaining job.
// The pressure term separates partial schedules with the same lower bound.
fn dispatch_bound(
    p: &Pre,
    prices: &MachinePrices,
    x: &DispatchState,
    base: i64,
    weights: i64,
    level: usize,
) -> i64 {
    if x.count == p.n_ops {
        return i64::from(*x.avail.iter().max().unwrap()) * 100;
    }
    let earliest = x.avail.iter().copied().min().unwrap_or(0);
    let mut longest = 0i64;
    let mut pressure = 0i64;
    let load = (base + x.extra) / weights;
    let amplification = [129, 145, 157, 172][level % 4];
    for (j, &next) in x.next.iter().enumerate() {
        if next == p.job_nops[j] {
            continue;
        }
        let r = i64::from(x.ready[j].max(earliest));
        let tail = i64::from(prices.tail[p.op_id(j, next)]);
        longest = longest.max(r + tail);
        pressure += (r + tail * amplification / 100 - load).max(0);
    }
    load.max(longest)
        .max(i64::from(*x.avail.iter().max().unwrap()))
        * 100
        + pressure * 3
}
fn beam_seed(
    p: &Pre,
    m: &MachinePrices,
    rng: &mut SmallRng,
    level: usize,
    branch: usize,
    width: usize,
    floor: u64,
) -> (Vec<usize>, Vec<Vec<usize>>) {
    let empty = DispatchState {
        avail: vec![0; p.num_machines],
        ready: vec![0; p.num_jobs],
        next: vec![0; p.num_jobs],
        assign: vec![0; p.n_ops],
        orders: vec![Vec::new(); p.num_machines],
        now: 0,
        count: 0,
        extra: 0,
    };
    let base = m.cheapest.iter().map(|&v| i64::from(v)).sum();
    let weights = m.price.iter().map(|&v| i64::from(v)).sum();
    extend_beam(p, m, rng, level, branch, width, empty, base, weights, floor)
}
fn extend_beam(
    p: &Pre,
    m: &MachinePrices,
    rng: &mut SmallRng,
    level: usize,
    branch: usize,
    width: usize,
    mut initial: DispatchState,
    base: i64,
    weights: i64,
    floor: u64,
) -> (Vec<usize>, Vec<Vec<usize>>) {
    let mut at = initial.count;
    let mut assign = initial.assign;
    let mut orders = initial.orders;
    initial.assign = Vec::new();
    initial.orders = Vec::new();
    let mut beam = vec![(initial, 0usize)];
    let mut history = vec![(0usize, Vec::<(usize, usize)>::new())];
    let mut work = MatchWork::default();
    let mut expanded = Vec::new();
    while at < p.n_ops {
        let thin = fuel_left() <= floor;
        let stop = if thin { p.n_ops } else {
            (at + if at * 4 >= p.n_ops * 3 { 34 } else { 64 }).min(p.n_ops)
        };
        let parents = if thin { 1 } else { width };
        for (parent, (x, link)) in beam.iter().take(parents).enumerate() {
            for k in 0..if thin { 1 } else { branch } {
                let mut child = x.clone();
                let policy = if k == 0 {
                    level * 3 + parent
                } else {
                    rng.gen_range(0..144)
                };
                let placed = extend_dispatch(p, m, rng, policy, stop, &mut child, &mut work);
                let score = dispatch_bound(p, m, &child, base, weights, level);
                expanded.push((score, *link, child, placed));
            }
        }
        expanded.sort_by_key(|r| r.0);
        beam.clear();
        for (_, link, child, placed) in expanded.drain(..) {
            if beam.iter().all(|(other, _)| other.avail != child.avail) {
                beam.push((child, history.len()));
                history.push((link, placed));
                if beam.len() == width {
                    break;
                }
            }
        }
        at = stop;
    }
    let mut link = beam[0].1;
    let mut chain = Vec::new();
    while link != 0 {
        chain.push(link);
        link = history[link].0;
    }
    for id in chain.into_iter().rev() {
        for &(op, machine) in &history[id].1 {
            assign[op] = machine;
            orders[machine].push(op);
        }
    }
    (assign, orders)
}

// Preserve precedence on both jobs and machines at the cut. The remaining
// operations can change machines and order when the search rebuilds the suffix.
fn freeze_prefix(p: &Pre, m: &MachinePrices, sol: &Solution, cut: u32) -> DispatchState {
    let mut x = DispatchState {
        avail: vec![0; p.num_machines],
        ready: vec![0; p.num_jobs],
        next: vec![0; p.num_jobs],
        assign: vec![0; p.n_ops],
        orders: vec![Vec::new(); p.num_machines],
        now: 0,
        count: 0,
        extra: 0,
    };
    let mut min_cost = 0i64;
    for (j, route) in sol.job_schedule.iter().enumerate() {
        for (k, &(machine, t)) in route.iter().enumerate() {
            if t >= cut {
                break;
            }
            let op = p.op_id(j, k);
            let end = t + p.dur_on(op, machine);
            x.next[j] += 1;
            x.count += 1;
            x.assign[op] = machine;
            x.orders[machine].push(op);
            x.ready[j] = end;
            x.avail[machine] = x.avail[machine].max(end);
            min_cost += i64::from(m.cheapest[op]);
        }
    }
    for line in &mut x.orders {
        line.sort_unstable_by_key(|&op| sol.job_schedule[p.op_job[op]][p.op_idx[op]].1);
    }
    x.extra = x
        .avail
        .iter()
        .zip(&m.price)
        .map(|(&a, &b)| i64::from(a) * i64::from(b))
        .sum::<i64>()
        - min_cost;
    x.now = x.avail.iter().copied().min().unwrap_or(0);
    x
}
fn dispatch_search(
    c: &Challenge,
    fp: &Pre,
    save: &dyn Fn(&Solution) -> Result<()>,
    entry: u64,
    limit: u64,
) -> Result<()> {
    let mut rev = c.clone();
    for row in &mut rev.product_processing_times {
        row.reverse();
    }
    let rp = Pre::build(&rev);
    let prices = [MachinePrices::new(fp), MachinePrices::new(&rp)];
    let bottleneck = [most_loaded_machine(fp), most_loaded_machine(&rp)];
    let models = [HModel::build(c), HModel::build(&rev)];
    let mut rng = SmallRng::from_seed(c.seed);
    let end = entry.saturating_sub(limit).max(FUEL_STOP);
    let construction_end = entry.saturating_sub(7_000_000_000).max(end);
    let mut roots = Vec::new();
    for i in 0..4 {
        let side = i % 2;
        let p = if side == 0 { fp } else { &rp };
        let (a, b) = beam_seed(p, &prices[side], &mut rng, i / 2, 3, 3, construction_end);
        let mut g = Graph::new(p, a, b);
        if let Some(v) = g.eval() {
            let s = g.to_solution();
            roots.push((
                v,
                if side == 0 {
                    s
                } else {
                    reflect_schedule(&rp, &s, v)
                },
            ));
        }
    }
    roots.sort_by_key(|r| r.0);
    roots.dedup_by(|a, b| a.1.job_schedule == b.1.job_schedule);
    let Some(mut best) = roots.first().cloned() else {
        return Ok(());
    };
    save(&best.1)?;
    let mut elites: Vec<(usize, (u32, Solution))> = Vec::with_capacity(3);
    let mut stale = 0;
    let mut rebuilds = 0usize;
    let mut next_side = 0usize;
    let probes = roots.len();
    for i in 0..24 {
        let fuel = fuel_left();
        if fuel <= end {
            break;
        }
        let probe = i < probes;
        if i == probes {
            stale = 0;
        }
        let rebuild = i >= probes + elites.len() && stale >= 2;
        let slice = if probe { 1_500_000_000 } else { 3_000_000_000 };
        let floor = fuel.saturating_sub(slice).max(end);
        // Keep the probe ranking fixed while deepening both finalists.
        let (side, src) = if probe {
            (i % 2, &roots[i])
        } else if let Some((previous, root)) = elites.get(i - probes) {
            (1 - *previous, root)
        } else {
            (next_side, &best)
        };
        next_side = 1 - side;
        let p = if side == 0 { fp } else { &rp };
        let parent = if side == 0 {
            src.1.clone()
        } else {
            reflect_schedule(fp, &src.1, src.0)
        };
        let (a, b) = if rebuild {
            let m = &prices[side];
            let frac = [72, 56, 81, 32, 65][rebuilds % 5];
            rebuilds += 1;
            stale = 0;
            let x = freeze_prefix(p, m, &parent, (u64::from(src.0) * frac / 100) as u32);
            let base = m.cheapest.iter().map(|&v| i64::from(v)).sum();
            let weight = m.price.iter().map(|&v| i64::from(v)).sum();
            extend_beam(p, m, &mut rng, i, 3, 3, x, base, weight, floor.saturating_add(2_000_000_000))
        } else {
            schedule_order(p, &parent)
        };
        let mut g = Graph::new(p, a, b);
        if let Some(v) = tabu_run(
            &mut g,
            28_000,
            13 + (3 * i) % 15,
            true,
            1,
            floor,
            &mut rng,
            &models[side],
            true,
            best.0,
            &c.seed,
            bottleneck[side],
        ) {
            let s = g.to_solution();
            let front = if side == 0 {
                s
            } else {
                reflect_schedule(&rp, &s, v)
            };
            if v < best.0 {
                best = (v, front.clone());
                save(&best.1)?;
                stale = 0;
            } else {
                stale += 1;
            }
            if probe && !elites.iter().any(|(_, r)| r.1.job_schedule == front.job_schedule) {
                elites.push((side, (v, front)));
                elites.sort_by_key(|(_, r)| r.0);
                elites.truncate(2);
            }
        }
    }
    Ok(())
}
