use anyhow::Result;
use serde_json::{Map, Value};
use tig_challenges::job_scheduling::*;

#[path = "medium_fjsp_pool.rs"]
mod fjsp_pool;
mod gate_floor {
use anyhow::Result;
use rand::seq::SliceRandom;
use rand::{rngs::SmallRng, Rng, SeedableRng};
use tig_challenges::job_scheduling::*;
use super::Pre;

fn gate_dispatch(
    pre: &Pre,
    rule: u8,
    random_top_k: usize,
    rng: Option<&mut SmallRng>,
) -> Option<Solution> {
    let nj = pre.num_jobs;
    let nm = pre.num_machines;
    let mut job_next = vec![0usize; nj];
    let mut job_ready = vec![0u32; nj];
    let mut mach_avail = vec![0u32; nm];
    let mut job_schedule: Vec<Vec<(usize, u32)>> = pre
        .job_nops
        .iter()
        .map(|&k| Vec::with_capacity(k))
        .collect();

    let op_w = |j: usize, oi: usize| -> f64 { pre.op_w[pre.job_off[j] + oi] };
    let mut rem_work: Vec<f64> = (0..nj)
        .map(|j| (0..pre.job_nops[j]).map(|oi| op_w(j, oi)).sum())
        .collect();

    let mut remaining: usize = pre.job_nops.iter().sum();
    let mut time = 0u32;
    let eps = 1e-9f64;
    let use_random = random_top_k > 1 && rng.is_some();
    let mut rng = rng;
    let mut cands: Vec<(f64, u32, u32, usize, usize)> = Vec::new();
    let flat = pre.max_flex == 1 && pre.dur_pos;
    let mut bucket: Vec<Vec<usize>> = if flat {
        vec![Vec::new(); nm]
    } else {
        Vec::new()
    };

    while remaining > 0 {
        let mut machines: Vec<usize> = (0..nm).filter(|&m| mach_avail[m] <= time).collect();
        if use_random {
            machines.shuffle(rng.as_mut().unwrap());
        }
        if flat {
            for b in bucket.iter_mut() {
                b.clear();
            }
            for job in 0..nj {
                let oi = job_next[job];
                if oi < pre.job_nops[job] && job_ready[job] <= time {
                    let m = pre.job_ops[job][oi][0].0;
                    if m < nm {
                        bucket[m].push(job);
                    }
                }
            }
        }
        for &machine in machines.iter() {
            cands.clear();
            if flat {
                for &job in bucket[machine].iter() {
                    let oi = job_next[job];
                    let pt = pre.job_ops[job][oi][0].1;
                    let machine_end = time.max(mach_avail[machine]) + pt;
                    let pr = match rule {
                        0 => rem_work[job],
                        1 => (pre.job_nops[job] - oi) as f64,
                        2 => -1.0,
                        3 => -(pt as f64),
                        _ => pt as f64,
                    };
                    cands.push((pr, machine_end, pt, 1, job));
                }
            }
            for job in 0..(if flat { 0 } else { nj }) {
                let oi = job_next[job];
                if oi >= pre.job_nops[job] || job_ready[job] > time {
                    continue;
                }
                let op = &pre.job_ops[job][oi];
                let Some(&(_, pt)) = op.iter().find(|&&(m, _)| m == machine) else {
                    continue;
                };
                let mut earliest_end = u32::MAX;
                for &(m2, p2) in op.iter() {
                    let e = time.max(mach_avail[m2]) + p2;
                    if e < earliest_end {
                        earliest_end = e;
                    }
                }
                let machine_end = time.max(mach_avail[machine]) + pt;
                if machine_end != earliest_end {
                    continue;
                }
                let flex = op.len();
                let pr = match rule {
                    0 => rem_work[job],
                    1 => (pre.job_nops[job] - oi) as f64,
                    2 => -(flex as f64),
                    3 => -(pt as f64),
                    _ => pt as f64,
                };
                cands.push((pr, machine_end, pt, flex, job));
            }
            if cands.is_empty() {
                continue;
            }
            let chosen = if use_random {
                cands.sort_by(|a, b| {
                    b.0.partial_cmp(&a.0)
                        .unwrap()
                        .then(a.1.cmp(&b.1))
                        .then(a.2.cmp(&b.2))
                        .then(a.3.cmp(&b.3))
                        .then(a.4.cmp(&b.4))
                });
                let k = random_top_k.min(cands.len());
                cands[rng.as_mut().unwrap().gen_range(0..k)]
            } else {
                let mut best = cands[0];
                for &c in cands.iter().skip(1) {
                    let better = if c.0 > best.0 + eps {
                        true
                    } else if (c.0 - best.0).abs() <= eps {
                        (c.1, c.2, c.3, c.4) < (best.1, best.2, best.3, best.4)
                    } else {
                        false
                    };
                    if better {
                        best = c;
                    }
                }
                best
            };
            let (_, _, pt, _, job) = chosen;
            let oi = job_next[job];
            let start = time.max(mach_avail[machine]);
            let end = start + pt;
            job_schedule[job].push((machine, start));
            job_next[job] += 1;
            job_ready[job] = end;
            mach_avail[machine] = end;
            rem_work[job] -= op_w(job, oi);
            if rem_work[job] < 0.0 {
                rem_work[job] = 0.0;
            }
            remaining -= 1;
        }
        if remaining == 0 {
            break;
        }
        let mut next: Option<u32> = None;
        for &t in mach_avail.iter() {
            if t > time {
                next = Some(next.map_or(t, |b: u32| b.min(t)));
            }
        }
        for job in 0..nj {
            if job_next[job] < pre.job_nops[job] && job_ready[job] > time {
                let t = job_ready[job];
                next = Some(next.map_or(t, |b: u32| b.min(t)));
            }
        }
        time = next?;
    }
    Some(Solution { job_schedule })
}

pub fn gate_floor(
    pre: &Pre,
    seed: &[u8; 32],
    guarded: &dyn Fn(&Solution) -> Result<()>,
) -> Result<()> {
    for rule in 0..5u8 {
        if let Some(s) = gate_dispatch(pre, rule, 0, None) {
            guarded(&s)?;
        }
    }
    let mut rng = SmallRng::from_seed(*seed);
    for _ in 0..10 {
        let local_seed = rng.gen::<u64>();
        let rule = rng.gen_range(0..5usize) as u8;
        let top_k = rng.gen_range(2..=5usize);
        let mut local = SmallRng::seed_from_u64(local_seed);
        if let Some(s) = gate_dispatch(pre, rule, top_k, Some(&mut local)) {
            guarded(&s)?;
        }
    }
    Ok(())
}
}
mod hybrid_engine {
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
                    let e = super::super::processing_row(op, n_machines)
                        .expect("machine id out of range")
                        .into_iter()
                        .enumerate()
                        .filter_map(|(m, t)| t.map(|t| (m as u32, t)))
                        .collect();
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
            }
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
            self.rec_rend((x as usize).min(self.n_ops))
        }
        #[inline(always)]
        fn rec_qp(&self, x: i32) -> u32 {
            self.rec_qend((x as usize).min(self.n_ops))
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
            self.evaluate_impl()
        }

        #[inline]
        fn evaluate_impl(&mut self) -> Option<u32> {
            if self.full {
                return self.evaluate_full();
            }
            if self.cyc {
                self.cyc = false;
                self.makespan = u32::MAX;
                return None;
            }
            self.eval_incr()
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

            if ms == 0 || self.n_ops == 0 || ql > cap { return false; }
            let last = self.n_ops - 1;
            let mut hd = 0usize;
            while hd < ql {
                let o = unsafe { *self.cqueue.get_unchecked(hd) } as usize;
                hd += 1;
                let ro = unsafe { self.rec.get_unchecked(o) }.0;
                for s in [ro[R_JN_S] as usize, ro[R_MN_S] as usize] {
                    let rs = unsafe { self.rec.get_unchecked(s) }.0;
                    let sc = s.min(last);
                    let old = unsafe { *self.cstamp.get_unchecked(sc) };
                    let take = (old != st) & (rs[R_HEAD] + rs[R_QEND] == ms);
                    if !take { continue; }
                    self.cstamp[sc] = st;
                    self.cqueue[ql] = s as u32;
                    ql += 1;
                    let slot = unsafe {
                        *self
                            .mbase
                            .get_unchecked(*self.mach.get_unchecked(sc) as usize)
                    } as usize
                        + unsafe { *self.mpos.get_unchecked(sc) } as usize;
                    unsafe {
                        *self.critbits.get_unchecked_mut(slot >> 6) |= 1u64 << (slot & 63);
                    }
                }
                if ql > cap {
                    return false;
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
            out.reserve(self.n_ops / 2 + 1);
            flex.reserve(self.n_ops);
            let mut out_n = out.len();
            let mut flex_n = flex.len();
            let out_ptr = out.as_mut_ptr();
            let flex_ptr = flex.as_mut_ptr();
            let mut m = 0usize;
            let mut mend = self.mbase[1] as usize;
            let mut act = false;
            let (mut rm, mut ri, mut rj) = (0usize, 0usize, 0usize);
            let mut rend = 0u32;
            for (wi, &bits) in self.critbits.iter().enumerate() {
                let mut w = bits;
                while w != 0 {
                    let slot = (wi << 6) + w.trailing_zeros() as usize;
                    w &= w - 1;
                    while slot >= mend {
                        m += 1;
                        mend = unsafe { *self.mbase.get_unchecked(m + 1) } as usize;
                    }
                    let pos = slot - unsafe { *self.mbase.get_unchecked(m) } as usize;
                    let o = unsafe { *self.mseq.get_unchecked(m).get_unchecked(pos) } as usize;
                    let ro = unsafe { self.rec.get_unchecked(o) }.0;
                    let joins = act & (m == rm) & (pos == rj + 1) & (ro[R_HEAD] == rend);
                    let n_opts =
                        unsafe { *md.opt_hi.get_unchecked(o) - *md.opt_lo.get_unchecked(o) };
                    unsafe {
                        out_ptr.add(out_n).write((rm as u32, ri as u32, rj as u32));
                        flex_ptr.add(flex_n).write(o as u32);
                    }
                    out_n += (act & !joins & (rj > ri)) as usize;
                    flex_n += (want_flex & (n_opts > 1)) as usize;
                    let mask = 0usize.wrapping_sub(joins as usize);
                    ri = (ri & mask) | (pos & !mask);
                    rm = m;
                    rj = pos;
                    rend = ro[R_HEAD] + ro[R_DUR];
                    act = true;
                }
            }
            unsafe {
                out_ptr.add(out_n).write((rm as u32, ri as u32, rj as u32));
                out.set_len(out_n + (act & (rj > ri)) as usize);
                flex.set_len(flex_n);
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

        fn eval_incr(&mut self) -> Option<u32> {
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
                if h != ro[R_HEAD] {
                    self.head[o] = h;
                    unsafe { self.rec.get_unchecked_mut(o) }.0[R_HEAD] = h;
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
                        let p = &(*rec.add(
                            *oat.add((wi << 6) | (63 - (w | 1).leading_zeros() as usize)) as usize,
                        ))
                        .0;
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
            debug_assert!(
                self.debug_check_rec(),
                "rec out of sync after compute_tails"
            );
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
                        let p =
                            &(*rec
                                .add(*oat.add((wi << 6) | ((w.trailing_zeros() as usize) & 63))
                                    as usize))
                            .0;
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
            debug_assert!(self.debug_check_rec(), "rec out of sync after eval_incr");
            Some(ms)
        }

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

        pub fn compute_tails_tracked_js(&mut self) {
            self.compute_tails_fast()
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
                        let p = &(*rec.add(
                            *oat.add((wi << 6) | (63 - (w | 1).leading_zeros() as usize)) as usize,
                        ))
                        .0;
                        let _ = core::ptr::read_volatile(&(*rec.add(p[R_JN_S] as usize)).0[R_QEND]);
                        let _ = core::ptr::read_volatile(&(*rec.add(p[R_MN_S] as usize)).0[R_QEND]);
                        let ro = (*rec.add(o)).0;
                        let t = (*rec.add(ro[R_JN_S] as usize)).0[R_QEND]
                            .max((*rec.add(ro[R_MN_S] as usize)).0[R_QEND]);
                        let v = t + ro[R_DUR];
                        let c = (v != ro[R_QEND]) as u64;
                        *qend.add(o) = v;
                        (*rec.add(o)).0[R_QEND] = v;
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
            debug_assert!(
                self.debug_check_rec(),
                "rec out of sync after compute_tails"
            );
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
                        let p =
                            &(*rec
                                .add(*oat.add((wi << 6) | ((w.trailing_zeros() as usize) & 63))
                                    as usize))
                            .0;
                        let _ = core::ptr::read_volatile(&(*rec.add(p[R_JP_S] as usize)).0[R_HEAD]);
                        let _ = core::ptr::read_volatile(&(*rec.add(p[R_MP_S] as usize)).0[R_HEAD]);
                        let ro = (*rec.add(o)).0;
                        let rp = &(*rec.add(ro[R_JP_S] as usize)).0;
                        let rq = &(*rec.add(ro[R_MP_S] as usize)).0;
                        let h = (rp[R_HEAD] + rp[R_DUR]).max(rq[R_HEAD] + rq[R_DUR]);
                        let c = (h != ro[R_HEAD]) as u64;
                        *head.add(o) = h;
                        (*rec.add(o)).0[R_HEAD] = h;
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
fn processing_row(
    op: &std::collections::HashMap<usize, u32>,
    num_machines: usize,
) -> Result<Vec<Option<u32>>> {
    let mut row = vec![None; num_machines];
    for (&m, &pt) in op {
        let slot = row
            .get_mut(m)
            .ok_or_else(|| anyhow::anyhow!("machine id out of range"))?;
        *slot = Some(pt);
    }
    Ok(row)
}

fn checked_makespan(challenge: &Challenge, solution: &Solution) -> Result<u32> {
    if solution.job_schedule.len() != challenge.num_jobs {
        return Err(anyhow::anyhow!("invalid job count"));
    }
    let mut rows = Vec::with_capacity(challenge.product_processing_times.len());
    for ops in &challenge.product_processing_times {
        let mut product = Vec::with_capacity(ops.len());
        for op in ops {
            product.push(processing_row(op, challenge.num_machines)?);
        }
        rows.push(product);
    }
    let mut usage = vec![Vec::new(); challenge.num_machines];
    let mut makespan = 0;
    let mut job = 0;
    for (product, &count) in challenge.jobs_per_product.iter().enumerate() {
        let processing = rows
            .get(product)
            .ok_or_else(|| anyhow::anyhow!("invalid product"))?;
        for _ in 0..count {
            let schedule = solution
                .job_schedule
                .get(job)
                .ok_or_else(|| anyhow::anyhow!("invalid product expansion"))?;
            if schedule.len() != processing.len() {
                return Err(anyhow::anyhow!("invalid operation count"));
            }
            let mut ready = 0;
            for (oi, &(machine, start)) in schedule.iter().enumerate() {
                if start < ready {
                    return Err(anyhow::anyhow!("job precedence violation"));
                }
                let pt = processing[oi]
                    .get(machine)
                    .copied()
                    .flatten()
                    .ok_or_else(|| anyhow::anyhow!("ineligible machine"))?;
                let end = start
                    .checked_add(pt)
                    .ok_or_else(|| anyhow::anyhow!("time overflow"))?;
                usage[machine].push((start, end));
                ready = end;
            }
            makespan = makespan.max(ready);
            job += 1;
        }
    }
    if job != challenge.num_jobs {
        return Err(anyhow::anyhow!("invalid product expansion"));
    }
    for machine in &mut usage {
        machine.sort_by_key(|&(start, _)| start);
        if machine.windows(2).any(|w| w[1].0 < w[0].1) {
            return Err(anyhow::anyhow!("machine overlap"));
        }
    }
    Ok(makespan)
}

fn common_route(job_ops: &[Vec<Vec<(usize, u32)>>]) -> bool {
    let Some(first) = job_ops.first() else {
        return true;
    };
    job_ops.iter().skip(1).all(|route| {
        route.len() == first.len()
            && route.iter().zip(first).all(|(op, reference)| {
                op.len() == reference.len() && op.iter().zip(reference).all(|(a, b)| a.0 == b.0)
            })
    })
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
    common_route: bool,
    max_flex: usize,
    op_w: Vec<f64>,
    dur_pos: bool,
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
                    let cands = processing_row(op, challenge.num_machines)
                        .expect("machine id out of range")
                        .into_iter()
                        .enumerate()
                        .filter_map(|(m, t)| t.map(|t| (m, t)))
                        .collect();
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
        let common_route = common_route(&job_ops);
        Pre {
            num_jobs,
            num_machines: challenge.num_machines,
            job_ops,
            job_nops,
            n_ops: off,
            job_off,
            op_job,
            op_idx,
            common_route,
            max_flex,
            op_w,
            dur_pos,
        }
    }
    #[inline]
    fn op_id(&self, job: usize, oi: usize) -> usize {
        self.job_off[job] + oi
    }
}

struct Der {
    op_min: Vec<u32>,
    suf_min: Vec<Vec<u32>>,
    machine_load0: Vec<f64>,
    machine_scarcity: Vec<f64>,
    machine_best_pop: Vec<f64>,
    avg_machine_load: f64,
    avg_machine_scarcity: f64,
    avg_op_min: f64,
    horizon: f64,
    time_scale: f64,
    flex_avg: f64,
    flex_factor: f64,
    high_flex: f64,
    jobshopness: f64,
    chaotic_like: bool,
    use_rich: bool,
}

impl Der {
    fn build(pre: &Pre) -> Der {
        let nm = pre.num_machines;
        let mut op_min = vec![0u32; pre.n_ops];
        let mut machine_load0 = vec![0.0f64; nm];
        let mut machine_scarcity = vec![0.0f64; nm];
        let mut machine_best_cnt = vec![0.0f64; nm];
        let mut total_min_work = 0.0f64;
        let mut total_flex = 0.0f64;
        for j in 0..pre.num_jobs {
            for oi in 0..pre.job_nops[j] {
                let oid = pre.op_id(j, oi);
                let elig = &pre.job_ops[j][oi];
                let flex = elig.len();
                let mut mn = u32::MAX;
                let mut best_m = elig[0].0;
                for &(m, pt) in elig {
                    if pt < mn {
                        mn = pt;
                        best_m = m;
                    }
                }
                op_min[oid] = mn;
                total_min_work += mn as f64;
                total_flex += flex as f64;
                machine_best_cnt[best_m] += 1.0;
                let ff = flex as f64;
                let delta = mn as f64 / ff;
                let delta_s = mn as f64 / (ff * ff);
                for &(m, _) in elig {
                    machine_load0[m] += delta;
                    machine_scarcity[m] += delta_s;
                }
            }
        }
        let mut suf_min = Vec::with_capacity(pre.num_jobs);
        for j in 0..pre.num_jobs {
            let n = pre.job_nops[j];
            let mut s = vec![0u32; n + 1];
            for oi in (0..n).rev() {
                s[oi] = s[oi + 1].saturating_add(op_min[pre.op_id(j, oi)]);
            }
            suf_min.push(s);
        }
        let n_ops = (pre.n_ops as f64).max(1.0);
        let avg_machine_load = (total_min_work / (nm as f64).max(1.0)).max(1.0);
        let horizon = avg_machine_load;
        let avg_op_min = (total_min_work / n_ops).max(1.0);
        let flex_avg = (total_flex / n_ops).max(1.0);
        let flex_factor = (3.0 / flex_avg).clamp(0.6, 2.2);
        let high_flex = ((flex_avg - 3.0) / 7.0).clamp(0.0, 1.0);
        let avg_machine_scarcity =
            (machine_scarcity.iter().sum::<f64>() / (nm as f64).max(1.0)).max(1e-9);
        let tot: f64 = machine_best_cnt.iter().sum();
        let mean = (tot / (nm as f64).max(1.0)).max(1e-9);
        let machine_best_pop = machine_best_cnt
            .iter()
            .map(|&c| {
                let r = (c / mean).clamp(0.0, 10.0);
                (r / (1.0 + r)).clamp(0.0, 1.0)
            })
            .collect();
        let chaotic_like = high_flex > 0.85;
        let use_rich = chaotic_like || (flex_avg >= 2.5 && flex_avg <= 6.0);
        let jobshopness = if chaotic_like { 0.85 } else { 0.55 };
        let time_scale = (horizon * (2.65 + 0.10 * jobshopness + 0.10 * high_flex)).max(1.0);
        Der {
            op_min,
            suf_min,
            machine_load0,
            machine_scarcity,
            machine_best_pop,
            avg_machine_load,
            avg_machine_scarcity,
            avg_op_min,
            horizon,
            time_scale,
            flex_avg,
            flex_factor,
            high_flex,
            jobshopness,
            chaotic_like,
            use_rich,
        }
    }
}


pub(super) fn solve_challenge(
    challenge: &Challenge,
    save_solution: &dyn Fn(&Solution) -> Result<()>,
    hyperparameters: &Option<Map<String, Value>>,
) -> Result<()> {
    let pre = Pre::build(challenge);
    let der = Der::build(&pre);
    let span = std::cell::Cell::new(u32::MAX);
    let incumbent = std::cell::RefCell::new(None);
    let guarded = |candidate: &Solution| -> Result<()> {
        if let Ok(makespan) = checked_makespan(challenge, candidate) {
            if makespan <= span.get() {
                save_solution(candidate)?;
                span.set(makespan);
                incumbent.replace(Some(candidate.clone()));
            }
        }
        Ok(())
    };
    gate_floor::gate_floor(&pre, &challenge.seed, &guarded)?;
    let stage = hyperparameters
        .as_ref()
        .and_then(|m| m.get("stage"))
        .and_then(Value::as_str);
    fjsp_pool::solve::<true>(
        challenge, &guarded, &der, pre.common_route, fjsp_pool::FS_MED, fjsp_pool::FM_CLAMP != 0,
        fjsp_pool::FM_RESERVE, 0, 0, 0, 300, 0, false,
        !matches!(stage, Some("donor" | "full")) && challenge.num_jobs == 50,
    )?;
    if let Some(best) = incumbent.into_inner() {
        super::high::polish(challenge, best, span.get(), None, hyperparameters, save_solution)?;
    }
    Ok(())
}
