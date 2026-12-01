use anyhow::Result;
use rand::{rngs::SmallRng, Rng};
use serde_json::{Map, Value};
use tig_challenges::job_scheduling::*;

#[path = "high_fjsp_pool.rs"]
mod fjsp_pool;
#[path = "high_flow_shop_engine.rs"]
mod flow_shop_engine;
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
    let mut job_schedule: Vec<Vec<(usize, u32)>> =
        pre.job_nops.iter().map(|&k| Vec::with_capacity(k)).collect();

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
    let mut bucket: Vec<Vec<usize>> = if flat { vec![Vec::new(); nm] } else { Vec::new() };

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

pub fn gate_floor(pre: &Pre, seed: &[u8; 32], guarded: &dyn Fn(&Solution) -> Result<()>) -> Result<()> {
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
#[path = "high_hfs_construct.rs"]
mod hfs_construct;
mod hybrid_engine {
use anyhow::Result;
use tig_challenges::job_scheduling::*;

use rand::{rngs::SmallRng, SeedableRng};

extern "C" {
    #[allow(non_upper_case_globals)]
    static __fuel_remaining: u64;
}

#[inline(always)]
fn fuel_remaining() -> u64 {
    unsafe { core::ptr::read_volatile(core::ptr::addr_of!(__fuel_remaining)) }
        .saturating_add(super::SOTA_SPENT.load(std::sync::atomic::Ordering::Relaxed))
}

const FUEL_STOP: u64 = 100_000_000;
const RESTART_AFTER: u32 = 75_000;
const TABU_FUEL: u64 = 181_800_000_000;
const STALL_FUEL: u64 = 50_000_000_000;

pub fn solve_challenge(
    challenge: &Challenge,
    save_solution: &dyn Fn(&Solution) -> Result<()>,
    hy_x: u64,
    triage: Option<&super::Triage<'_>>,
    hyperparameters: &Option<serde_json::Map<String, serde_json::Value>>,
) -> Result<()> {
    let pre = super::hfs_construct::preprocess::build_pre(challenge)?;
    let Some((best, best_mk, other)) = super::hfs_construct::stage::solve(challenge, save_solution, &pre)? else {
        return Ok(());
    };
    let left = fuel_remaining();
    let spend = (TABU_FUEL * hy_x / 100).min(left.saturating_sub(FUEL_STOP));
    let fuel_floor = left.saturating_sub(spend);
    let (sol2, mk2) = run_incremental_tabu(challenge, save_solution, &best, best_mk, &other, fuel_floor, hy_x, triage)?;
    save_solution(if mk2 < best_mk { &sol2 } else { &best })?;
    let hy_win = hyperparameters.as_ref().and_then(|m| m.get("hy_win")).and_then(|v| v.as_u64()).unwrap_or(1);
    let hy_win = if (0..=1).contains(&hy_win) { hy_win } else { 1 };
    let hy_win = if triage.is_some() { hy_win } else { 0 };
    let hy_wlo = hyperparameters.as_ref().and_then(|m| m.get("hy_wlo")).and_then(|v| v.as_u64()).unwrap_or(5000);
    let hy_wlo = if (1..=10_000_000).contains(&hy_wlo) { hy_wlo } else { 5000 };
    let hy_whi = hyperparameters.as_ref().and_then(|m| m.get("hy_whi")).and_then(|v| v.as_u64()).unwrap_or(2500);
    let hy_whi = if (1..=10_000_000).contains(&hy_whi) { hy_whi } else { 2500 };
    let hy_tw = hyperparameters.as_ref().and_then(|m| m.get("hy_tw")).and_then(|v| v.as_u64()).unwrap_or(400);
    let hy_tw = if (1..=1000).contains(&hy_tw) { hy_tw } else { 400 };
    let (champion, champion_mk) = if mk2 < best_mk { (sol2, mk2) } else { (best, best_mk) };
    let in_window = triage.map_or(false, |t| {
        hy_win == 1 && hy_tw > hy_x && t.in_window(champion_mk, hy_wlo, hy_whi)
    });
    if in_window {
        let left = fuel_remaining();
        let spend = (TABU_FUEL * (hy_tw - hy_x) / 100).min(left.saturating_sub(FUEL_STOP));
        let floor = left.saturating_sub(spend);
        let (sol3, mk3) = run_incremental_tabu(challenge, save_solution, &champion, champion_mk, &champion, floor, hy_tw - hy_x, triage)?;
        if mk3 < champion_mk {
            save_solution(&sol3)?;
        }
    }
    Ok(())
}

fn run_incremental_tabu(
    challenge: &Challenge,
    save_solution: &dyn Fn(&Solution) -> Result<()>,
    seed_sol: &Solution,
    seed_mk: u32,
    other_sol: &Solution,
    fuel_floor: u64,
    hy_x: u64,
    triage: Option<&super::Triage<'_>>,
) -> Result<(Solution, u32)> {
    if triage.map_or(false, |t| t.stop()) { return Ok((seed_sol.clone(), seed_mk)); }
    let md = model::Model::build(challenge);
    let mut g = graph::Graph::new(&md);
    if !g.load_schedule(&md, &seed_sol.job_schedule) {
        return Ok((seed_sol.clone(), seed_mk));
    }
    if g.evaluate().is_none() {
        return Ok((seed_sol.clone(), seed_mk));
    }
    let mut state0 = graph::GraphState::new(&md);
    g.snapshot(&mut state0);

    let mut two = false;
    let mut state1 = graph::GraphState::new(&md);
    let mut best1 = 0u32;
    if super::hfs_construct::stage::exact_solution_sig64(other_sol) != super::hfs_construct::stage::exact_solution_sig64(seed_sol)
        && g.load_schedule(&md, &other_sol.job_schedule)
    {
        if let Some(ms1) = g.evaluate() {
            g.snapshot(&mut state1);
            best1 = ms1;
            two = true;
        }
    }
    g.restore_from(&state0);
    let Some(best0) = g.evaluate() else {
        return Ok((seed_sol.clone(), seed_mk));
    };

    let mut champ_mk = seed_mk;
    let mut champ = seed_sol.clone();
    {
        let sol = Solution {
            job_schedule: g.to_schedule(&md),
        };
        if let Ok(mk) = super::checked_makespan(challenge, &sol) {
            if mk < champ_mk {
                champ_mk = mk;
                champ = sol.clone();
                save_solution(&sol)?;
            }
        }
    }
    if two {
        g.restore_from(&state1);
        if g.evaluate().is_some() {
            let sol = Solution {
                job_schedule: g.to_schedule(&md),
            };
            if let Ok(mk) = super::checked_makespan(challenge, &sol) {
                if mk < champ_mk {
                    champ_mk = mk;
                    champ = sol.clone();
                    save_solution(&sol)?;
                }
            }
        }
        g.restore_from(&state0);
        let _ = g.evaluate();
    }

    let before_cal = fuel_remaining();
    let _ = g.evaluate();
    let per_eval = before_cal.saturating_sub(fuel_remaining()).max(1);

    let mut flex_ops = 0usize;
    let mut flex_opts = 0usize;
    for o in 0..md.n_ops {
        let k = md.n_opts(o);
        if k > 1 {
            flex_ops += 1;
            flex_opts += k;
        }
    }
    let avg_flex = (flex_opts / flex_ops.max(1)).max(1);
    let assign_moves = (32 * 2 / avg_flex).max(4);

    let mut rng = SmallRng::from_seed(challenge.seed);
    let budget = tabu::Budget { floor: fuel_floor, stall: STALL_FUEL * hy_x / 100, last: std::cell::Cell::new(fuel_remaining()), triage };
    let mut on_improve = |gr: &graph::Graph, _: u32| -> bool {
        let sol = Solution {
            job_schedule: gr.to_schedule(&md),
        };
        match super::checked_makespan(challenge, &sol) {
            Ok(mk) if mk < champ_mk => {
                champ_mk = mk;
                champ = sol;
                budget.last.set(fuel_remaining());
                save_solution(&champ).is_ok()
            }
            _ => true,
        }
    };

    let mut states = [state0, state1];
    let mut bests = [best0, best1];
    if two {
        let cfg = tabu::TabuCfg {
            max_assign_moves: assign_moves,
            sterile_limit: 1,
            any_restart: true,
        };
        let mut cur = 0usize;
        loop {
            if budget.left() == 0 {
                break;
            }
            let (stopped, ms) = tabu::tabu_search(
                &md,
                &mut g,
                &mut states[cur],
                bests[cur],
                &cfg,
                &mut rng,
                &budget,
                per_eval,
                &mut on_improve,
            );
            bests[cur] = ms;
            if !stopped {
                break;
            }
            cur ^= 1;
            g.restore_from(&states[cur]);
            tabu::kick(&mut g, &states[cur], &mut rng);
        }
    } else {
        let cfg = tabu::TabuCfg {
            max_assign_moves: assign_moves,
            sterile_limit: 0,
            any_restart: false,
        };
        let (_, _) = tabu::tabu_search(
            &md,
            &mut g,
            &mut states[0],
            bests[0],
            &cfg,
            &mut rng,
            &budget,
            per_eval,
            &mut on_improve,
        );
    }

    Ok((champ, champ_mk))
}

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
                    .expect("machine id out of range").into_iter().enumerate()
                    .filter_map(|(m, t)| t.map(|t| (m as u32, t))).collect();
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
                unsafe {
                    *self.cstamp.get_unchecked_mut(sc) = if take { st } else { old };
                    *self.cqueue.get_unchecked_mut(ql) = s as u32;
                }
                ql += take as usize;
                let slot = unsafe {
                    *self
                        .mbase
                        .get_unchecked(*self.mach.get_unchecked(sc) as usize)
                } as usize
                    + unsafe { *self.mpos.get_unchecked(sc) } as usize;
                unsafe {
                    *self.critbits.get_unchecked_mut(slot >> 6) |= (take as u64) << (slot & 63);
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
                let n_opts = unsafe { *md.opt_hi.get_unchecked(o) - *md.opt_lo.get_unchecked(o) };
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

pub mod tabu {
use super::graph::{Graph, GraphState, NONE};
use super::model::Model;
use rand::{rngs::SmallRng, Rng};

#[inline(always)]
fn select_usize(take: bool, yes: usize, no: usize) -> usize {
    let mask = 0usize.wrapping_sub(take as usize);
    (yes & mask) | (no & !mask)
}

pub struct Budget<'a> {
    pub floor: u64,
    pub stall: u64,
    pub last: std::cell::Cell<u64>,
    pub triage: Option<&'a super::super::Triage<'a>>,
}

impl Budget<'_> {
    #[inline(always)]
    pub fn left(&self) -> u64 {
        if self.triage.map_or(false, |t| t.stop()) { return 0; }
        let stalled = self.last.get().saturating_sub(self.stall) & 0u64.wrapping_sub((self.stall != 0) as u64);
        super::fuel_remaining().saturating_sub(self.floor.max(stalled))
    }
    #[inline(always)]
    pub fn ok(&self, margin: u64) -> bool {
        self.left() > margin
    }
}

const TENURE_MIN: usize = 8;
const TENURE_SPAN: usize = 8;
const PERTURB_KICKS: usize = 8;
const VERIFY_TRIES: usize = 4;

#[derive(Clone, Copy, PartialEq)]
enum Mv {
    Swap(u32, u32),
    Relocate(u32, u32),
    Assign(u32, u32, u32, u32),
}

#[derive(Clone, Copy)]
pub struct TabuCfg {
    pub max_assign_moves: usize,
    pub sterile_limit: u32,
    pub any_restart: bool,
}

#[inline(always)]
fn estimate_swap(g: &Graph, u: u32, v: u32) -> u32 {
    let (ui, vi) = (u as usize, v as usize);
    let mp_u = g.mprev(ui);
    let ms_v = g.mnext(vi);
    unsafe {
        let du = *g.dur.get_unchecked(ui);
        let dv = *g.dur.get_unchecked(vi);
        let rv = rp0(g, *g.jprev.get_unchecked(vi)).max(rp0(g, mp_u));
        let ru = (rv + dv).max(rp0(g, *g.jprev.get_unchecked(ui)));
        let qu = qp0(g, *g.jnext.get_unchecked(ui)).max(qp0(g, ms_v));
        let qv = (qu + du).max(qp0(g, *g.jnext.get_unchecked(vi)));
        (rv + dv + qv).max(ru + du + qu)
    }
}

#[inline(always)]
fn rp0(g: &Graph, x: i32) -> u32 {
    g.ins_rend(if x == NONE { g.n_ops } else { x as usize })
}
#[inline(always)]
fn qp0(g: &Graph, x: i32) -> u32 {
    g.ins_qend(if x == NONE { g.n_ops } else { x as usize })
}

#[inline(always)]
fn best_insertion(g: &Graph, m: u32, d: u32, rj: u32, qj: u32) -> (u32, u32) {
    let seq = unsafe { g.mseq.get_unchecked(m as usize) };
    let n = seq.len();
    let mut start = 0usize;
    if (n >= 8) & (n < 64) {
        let last = n - 1;
        let mut piv = 0usize;
        macro_rules! sp {
            ($s:expr) => {
                let i = piv + $s - 1;
                let ok = (i < n) & (g.ins_rend(unsafe { *seq.get_unchecked(i.min(last)) } as usize) < rj);
                piv += $s & 0usize.wrapping_sub(ok as usize);
            };
        }
        sp!(32); sp!(16); sp!(8); sp!(4); sp!(2); sp!(1);
        let qp = g.ins_qend(unsafe { *seq.get_unchecked(piv.min(last)) } as usize) & 0u32.wrapping_sub((piv < n) as u32);
        let est_piv = rj + d + qp.max(qj);
        macro_rules! ss {
            ($s:expr) => {
                let i = start + $s - 1;
                let ok = (i < piv) & (rj + d + g.ins_qend(unsafe { *seq.get_unchecked(i.min(last)) } as usize) > est_piv);
                start += $s & 0usize.wrapping_sub(ok as usize);
            };
        }
        ss!(32); ss!(16); ss!(8); ss!(4); ss!(2); ss!(1);
    } else if n >= 64 {
        let (mut lo, mut hi) = (0usize, n);
        while lo < hi {
            let mid = (lo + hi) / 2;
            let left = g.ins_rend(unsafe { *seq.get_unchecked(mid) } as usize) >= rj;
            hi = select_usize(left, mid, hi);
            lo = select_usize(left, lo, mid + 1);
        }
        let piv = lo;
        let q = if piv < n {
            g.ins_qend(unsafe { *seq.get_unchecked(piv) } as usize)
                .max(qj)
        } else {
            qj
        };
        let est_piv = rj + d + q;
        let (mut lo, mut hi) = (0usize, piv);
        while lo < hi {
            let mid = (lo + hi) / 2;
            let right = rj + d + g.ins_qend(unsafe { *seq.get_unchecked(mid) } as usize) > est_piv;
            lo = select_usize(right, mid + 1, lo);
            hi = select_usize(right, hi, mid);
        }
        start = lo;
    }
    let mut best_est = u32::MAX;
    let mut best_at = 0u32;
    let mut r = rj;
    if start > 0 {
        let v = g.ins_rend(unsafe { *seq.get_unchecked(start - 1) } as usize);
        r = r.max(v);
    }
    if n == 0 {
        return (r + d + qj, 0);
    }
    let mut at = start;
    let mut stop = r + d + qj >= best_est;
    while !stop {
        let sx = unsafe { *seq.get_unchecked(at.min(n - 1)) } as usize;
        let q = (g.ins_qend(sx) & 0u32.wrapping_sub((at < n) as u32)).max(qj);
        let est = r + d + q;
        let better = est < best_est;
        let mask = 0u32.wrapping_sub(better as u32);
        best_at = (at as u32 & mask) | (best_at & !mask);
        best_est = best_est.min(est);
        r = r.max(g.ins_rend(sx));
        at += 1;
        let stop1 = (at > n) | (r + d + qj >= best_est);
        let act = !stop1;
        let sx2 = unsafe { *seq.get_unchecked(at.min(n - 1)) } as usize;
        let q2 = (g.ins_qend(sx2) & 0u32.wrapping_sub((at < n) as u32)).max(qj);
        let est2 = r + d + q2;
        let better2 = act & (est2 < best_est);
        let mask2 = 0u32.wrapping_sub(better2 as u32);
        best_at = (at as u32 & mask2) | (best_at & !mask2);
        best_est = (est2 & mask2) | (best_est & !mask2);
        let am = 0u32.wrapping_sub(act as u32);
        r = (r.max(g.ins_rend(sx2)) & am) | (r & !am);
        at += act as usize;
        stop = stop1 | (at > n) | (r + d + qj >= best_est);
    }
    (best_est, best_at)
}

#[inline(always)]
fn push_if(moves: &mut Vec<(u32, Mv)>, cond: bool, value: (u32, Mv)) {
    let len = moves.len();
    unsafe {
        moves.as_mut_ptr().add(len).write(value);
        moves.set_len(len + cond as usize);
    }
}

#[inline(always)]
fn push_move(moves: &mut Vec<(u32, Mv)>, value: (u32, Mv)) {
    let len = moves.len();
    unsafe {
        moves.as_mut_ptr().add(len).write(value);
        moves.set_len(len + 1);
    }
}

pub fn tabu_search(
    md: &Model,
    g: &mut Graph,
    best_state: &mut GraphState,
    start_ms: u32,
    cfg: &TabuCfg,
    rng: &mut SmallRng,
    budget: &Budget,
    per_eval_hint: u64,
    on_improve: &mut dyn FnMut(&Graph, u32) -> bool,
) -> (bool, u32) {
    let mut best_ms = start_ms;
    let mut sterile: u32 = 0;
    let mut improved_since_restart = false;
    let mut stopped = false;

    let mut blocks: Vec<(u32, u32, u32)> = Vec::with_capacity(g.n_ops);
    let mut moves: Vec<(u32, Mv)> = Vec::with_capacity(3 * g.n_ops + md.opts.len() + 2);
    let mut crit_flex: Vec<u32> = Vec::with_capacity(g.n_ops);
    let tenure_cap = TENURE_MIN + TENURE_SPAN + 2;
    let mut ring: Vec<(u8, u32, u32)> = Vec::with_capacity(tenure_cap);
    let mut ring_pos = 0usize;
    let mut tb_stamp: Vec<u32> = vec![0; g.n_ops];
    let mut tb_kind: Vec<u8> = vec![0; g.n_ops];
    let mut stamp: u32 = 0;

    let mut since_improve = 0u32;
    let mut iter_cost = per_eval_hint.saturating_mul(8).max(1);

    if g.evaluate_js().is_none() {
        return (false, best_ms);
    }

    loop {
        if !budget.ok(iter_cost.saturating_mul(2)) {
            break;
        }
        let before = super::fuel_remaining();

        g.compute_tails_js();

        g.critical_blocks_flex(md, &mut blocks, &mut crit_flex, cfg.max_assign_moves > 0);
        moves.clear();
        for &(m, i, j) in blocks.iter() {
            let m = m as usize;
            let (i, j) = (i as usize, j as usize);
            let seq = unsafe { g.mseq.get_unchecked(m) };
            let (u, v) = unsafe { (*seq.get_unchecked(i), *seq.get_unchecked(i + 1)) };
            push_if(&mut moves, unsafe { *g.jnext.get_unchecked(u as usize) } != v as i32, (estimate_swap(g, u, v), Mv::Swap(u, v)));
            if j - i >= 2 {
                let (u, v) = unsafe { (*seq.get_unchecked(j - 1), *seq.get_unchecked(j)) };
                push_if(&mut moves, unsafe { *g.jnext.get_unchecked(u as usize) } != v as i32, (estimate_swap(g, u, v), Mv::Swap(u, v)));
                let len = seq.len();
                let ri = g.ins_rp(if i > 0 { seq[i - 1] as i32 } else { NONE });
                let qi = g.ins_qp(seq[i] as i32);
                let rj = g.ins_rp(seq[j] as i32);
                let qjb = g.ins_qp(if j + 1 < len { seq[j + 1] as i32 } else { NONE });
                for t in i..=j {
                    let o = unsafe { *seq.get_unchecked(t) };
                    let oi = o as usize;
                    let ro = g.ins_rp(unsafe { *g.jprev.get_unchecked(oi) });
                    let qo = g.ins_qp(unsafe { *g.jnext.get_unchecked(oi) });
                    let d = unsafe { *g.dur.get_unchecked(oi) };
                    push_if(&mut moves, t != i, (ro.max(ri) + d + qo.max(qi), Mv::Relocate(o, i as u32)));
                    push_if(&mut moves, t != j, (ro.max(rj) + d + qo.max(qjb), Mv::Relocate(o, j as u32)));
                }
            }
        }

        if cfg.max_assign_moves > 0 && !crit_flex.is_empty() {
            let take = cfg.max_assign_moves.min(crit_flex.len());
            for i in 0..take {
                let j = i + rng.gen_range(0..(crit_flex.len() - i));
                crit_flex.swap(i, j);
                let o = unsafe { *crit_flex.get_unchecked(i) } as usize;
                let lo = unsafe { *md.opt_lo.get_unchecked(o) } as usize;
                let hi = unsafe { *md.opt_hi.get_unchecked(o) } as usize;
                let current = unsafe { *g.mach.get_unchecked(o) };
                let rj = g.ins_rp(unsafe { *g.jprev.get_unchecked(o) });
                let qj = g.ins_qp(unsafe { *g.jnext.get_unchecked(o) });
                for t in lo..hi {
                    let (m, d) = unsafe { *md.opts.get_unchecked(t) };
                    if m != current {
                        let (est, at) = best_insertion(g, m, d, rj, qj);
                        let mv = Mv::Assign(o as u32, m, d, at);
                        push_move(&mut moves, (est, mv));
                    }
                }
            }
        }

        if moves.is_empty() {
            perturb(g, best_state, rng, PERTURB_KICKS);
            since_improve = since_improve.saturating_add(1);
            continue;
        }

        stamp = stamp.wrapping_add(1);
        if stamp == 0 {
            for s in tb_stamp.iter_mut() {
                *s = 0;
            }
            stamp = 1;
        }
        for &(k, a, _) in ring.iter() {
            let a = a as usize;
            unsafe {
                let s = tb_stamp.get_unchecked_mut(a);
                let kind = tb_kind.get_unchecked_mut(a);
                *kind &= 0u8.wrapping_sub((*s == stamp) as u8);
                *s = stamp;
                *kind |= 1u8 << k;
            }
        }

        let tries = VERIFY_TRIES.min(moves.len());
        let mut applied: Option<u32> = None;
        for t in 0..tries {
            let bi = select_move(&moves[t..], &ring, &tb_stamp, &tb_kind, stamp, best_ms);
            if bi == usize::MAX {
                break;
            }
            moves.swap(t, t + bi);
            let mv = moves[t].1;
            let (ms, undo) = apply_and_eval(g, mv);
            if ms != u32::MAX {
                push_tabu(
                    &mut ring,
                    &mut ring_pos,
                    mv,
                    TENURE_MIN + rng.gen_range(0..=TENURE_SPAN),
                );
                applied = Some(ms);
                break;
            }
            undo_move(g, mv, undo);
        }

        match applied {
            Some(ms) => {
                if ms < best_ms {
                    best_ms = ms;
                    g.snapshot(best_state);
                    if !on_improve(g, best_ms) {
                        break;
                    }
                    since_improve = 0;
                    improved_since_restart = true;
                    sterile = 0;
                } else {
                    since_improve += 1;
                }
            }
            None => {
                let pms = perturb(g, best_state, rng, PERTURB_KICKS);
                if let Some(ms) = pms {
                    if ms < best_ms {
                        best_ms = ms;
                        g.snapshot(best_state);
                        if !on_improve(g, best_ms) {
                            break;
                        }
                    }
                }
                since_improve = since_improve.saturating_add(1);
            }
        }

        if since_improve >= super::RESTART_AFTER {
            if !improved_since_restart || cfg.any_restart {
                sterile += 1;
                if cfg.sterile_limit > 0 && sterile >= cfg.sterile_limit {
                    stopped = true;
                    break;
                }
            }
            improved_since_restart = false;
            g.restore_from(best_state);
            let pms = perturb(g, best_state, rng, PERTURB_KICKS);
            if let Some(ms) = pms {
                if ms < best_ms {
                    best_ms = ms;
                    g.snapshot(best_state);
                    if !on_improve(g, best_ms) {
                        break;
                    }
                }
            }
            ring.clear();
            ring_pos = 0;
            since_improve = 0;
        }

        let spent = before.saturating_sub(super::fuel_remaining());
        if spent > iter_cost {
            iter_cost = spent;
        }
    }

    g.restore_from(best_state);
    let _ = g.evaluate_js();
    (stopped, best_ms)
}

#[inline(always)]
fn select_move(
    moves: &[(u32, Mv)],
    ring: &[(u8, u32, u32)],
    tb_stamp: &[u32],
    tb_kind: &[u8],
    stamp: u32,
    best_ms: u32,
) -> usize {
    let mut bi = usize::MAX;
    let mut bk = u32::MAX;
    let mut i = 0usize;
    macro_rules! scan {
        ($at:expr) => {{
            let at = $at;
            let est = unsafe { moves.get_unchecked(at) }.0;
            bi = select_usize(est < bk, at, bi);
            bk = bk.min(est);
        }};
    }
    while i + 4 <= moves.len() {
        scan!(i);
        scan!(i + 1);
        scan!(i + 2);
        scan!(i + 3);
        i += 4;
    }
    while i < moves.len() {
        scan!(i);
        i += 1;
    }
    if bi == usize::MAX || bk < best_ms || !is_tabu(ring, tb_stamp, tb_kind, stamp, moves[bi].1) {
        return bi;
    }
    bi = usize::MAX;
    bk = u32::MAX;
    for (dx, &(est, mv)) in moves.iter().enumerate() {
        if est >= bk { continue; }
        let take = est < best_ms || !is_tabu(ring, tb_stamp, tb_kind, stamp, mv);
        bi = select_usize(take, dx, bi);
        let mask = 0u32.wrapping_sub(take as u32);
        bk = (est & mask) | (bk & !mask);
    }
    bi
}

#[inline(always)]
fn apply_and_eval(g: &mut Graph, mv: Mv) -> (u32, (u32, usize, u32)) {
    match mv {
        Mv::Swap(u, v) => {
            g.swap_adjacent(u, v);
            let ms = g.evaluate_js().unwrap_or(u32::MAX);
            (ms, (0, 0, 0))
        }
        Mv::Relocate(o, at) => {
            let old = g.relocate_within(o as usize, at as usize);
            let ms = g.evaluate_js().unwrap_or(u32::MAX);
            (ms, (0, old, 0))
        }
        Mv::Assign(o, m, d, at) => {
            let old = g.reassign_at(o as usize, m, at as usize, d);
            let ms = g.evaluate_js().unwrap_or(u32::MAX);
            (ms, old)
        }
    }
}

#[inline(always)]
fn undo_move(g: &mut Graph, mv: Mv, undo: (u32, usize, u32)) {
    match mv {
        Mv::Swap(u, v) => g.swap_adjacent(v, u),
        Mv::Relocate(o, _) => {
            g.relocate_within(o as usize, undo.1);
        }
        Mv::Assign(o, _, _, _) => g.undo_reassign(o as usize, undo),
    }
}

#[inline(always)]
fn tabu_key(mv: Mv) -> (u8, u32, u32) {
    match mv {
        Mv::Swap(u, v) => (0u8, u, v),
        Mv::Relocate(o, _) => (1u8, o, u32::MAX),
        Mv::Assign(o, _, _, _) => (2u8, o, u32::MAX),
    }
}

#[inline(always)]
fn is_tabu(
    ring: &[(u8, u32, u32)],
    tb_stamp: &[u32],
    tb_kind: &[u8],
    stamp: u32,
    mv: Mv,
) -> bool {
    let key = tabu_key(mv);
    let a = key.1 as usize;
    if unsafe { (*tb_stamp.get_unchecked(a) != stamp) | (*tb_kind.get_unchecked(a) & (1u8 << key.0) == 0) } {
        return false;
    }
    if key.0 != 0 {
        return true;
    }
    ring.iter().any(|&e| e == key)
}

#[inline(always)]
fn push_tabu(ring: &mut Vec<(u8, u32, u32)>, pos: &mut usize, mv: Mv, tenure: usize) {
    let key = match mv {
        Mv::Swap(u, v) => (0u8, v, u),
        other => tabu_key(other),
    };
    let cap = tenure.max(1);
    if ring.len() < cap {
        ring.push(key);
    } else {
        if *pos >= ring.len() {
            *pos = 0;
        }
        ring[*pos] = key;
        *pos += 1;
    }
}

pub fn kick(g: &mut Graph, state: &GraphState, rng: &mut SmallRng) {
    let _ = perturb(g, state, rng, PERTURB_KICKS);
}

fn perturb(
    g: &mut Graph,
    best_state: &GraphState,
    rng: &mut SmallRng,
    kicks: usize,
) -> Option<u32> {
    for _ in 0..kicks {
        let m = rng.gen_range(0..g.n_mach);
        let len = g.mseq[m].len();
        if len < 2 {
            continue;
        }
        let i = rng.gen_range(0..len - 1);
        let u = g.mseq[m][i];
        let v = g.mseq[m][i + 1];
        if g.jnext[u as usize] == v as i32 {
            continue;
        }
        g.swap_adjacent(u, v);
        if g.evaluate_js().is_none() {
            g.swap_adjacent(v, u);
        }
    }
    match g.evaluate_js() {
        None => {
            g.restore_from(best_state);
            g.evaluate_js()
        }
        some => some,
    }
}
}
}
#[path = "high_job_shop_engine.rs"]
mod job_shop_engine;
mod sota {
use tig_challenges::job_scheduling::{Challenge, Solution};
use anyhow::{anyhow, Result};
use rand::seq::SliceRandom;
use rand::{rngs::SmallRng, Rng, SeedableRng};
use std::cmp::Ordering;

pub fn sota_makespan(challenge: &Challenge) -> Option<u32> {
    let best = solve_challenge_with_params::<false>(challenge, 200, 2, 4).ok()?;
    super::checked_makespan(challenge, &Solution {
        job_schedule: best.job_schedule,
    }).ok()
}

pub fn sota_makespan_q(challenge: &Challenge) -> Option<u32> {
    let best = solve_challenge_with_params::<true>(challenge, 200, 2, 4).ok()?;
    let sota = super::checked_makespan(challenge, &Solution {
        job_schedule: best.job_schedule,
    }).ok()?;
    Some(sota)
}

pub fn sota_upper(challenge: &Challenge) -> Option<u32> {
    let best = solve_challenge_with_params::<false>(challenge, 0, 0, 0).ok()?;
    super::checked_makespan(challenge, &Solution {
        job_schedule: best.job_schedule,
    }).ok()
}

pub fn sota_partial(challenge: &Challenge, restarts: usize) -> Option<u32> {
    let best = solve_challenge_with_params::<false>(challenge, restarts, 0, 0).ok()?;
    super::checked_makespan(challenge, &Solution {
        job_schedule: best.job_schedule,
    }).ok()
}

const WORK_MIN_WEIGHT: f64 = 0.3;

struct OperationTimes {
    times: Vec<Option<u32>>,
    machines: Vec<usize>,
    min_remaining: u64,
}

fn earliest_end_time(
    time: u32,
    machine_available_time: &[u32],
    operation: &OperationTimes,
) -> u32 {
    let mut earliest_end = u32::MAX;
    for &machine_id in &operation.machines {
        let start = time.max(machine_available_time[machine_id]);
        let proc_time = operation.times[machine_id].unwrap();
        let end = start + proc_time;
        if end < earliest_end {
            earliest_end = end;
        }
    }
    earliest_end
}

#[derive(Clone, Copy)]
enum DispatchRule {
    MostWorkRemaining,
    MostOpsRemaining,
    LeastFlexibility,
    ShortestProcTime,
    LongestProcTime,
}

#[derive(Clone, Copy)]
struct Candidate {
    job: usize,
    priority: f64,
    machine_end: u32,
    proc_time: u32,
    flexibility: usize,
}

struct DispatchBuffers {
    job_next_op_idx: Vec<usize>,
    job_ready_time: Vec<u32>,
    machine_available_time: Vec<u32>,
    machine_remaining_work: Vec<u64>,
    job_remaining_work: Vec<f64>,
    available_machines: Vec<usize>,
    machine_jobs: Vec<Vec<usize>>,
    candidates: Vec<Candidate>,
}

struct ScheduleResult {
    job_schedule: Vec<Vec<(usize, u32)>>,
}

struct RestartResult {
    makespan: u32,
    rule: DispatchRule,
    random_top_k: usize,
    seed: u64,
}

fn better_candidate(candidate: &Candidate, best: &Candidate, eps: f64) -> bool {
    if candidate.priority > best.priority + eps {
        return true;
    }
    if (candidate.priority - best.priority).abs() <= eps {
        if candidate.machine_end < best.machine_end {
            return true;
        }
        if candidate.machine_end == best.machine_end {
            if candidate.proc_time < best.proc_time {
                return true;
            }
            if candidate.proc_time == best.proc_time {
                if candidate.flexibility < best.flexibility {
                    return true;
                }
                if candidate.flexibility == best.flexibility && candidate.job < best.job {
                    return true;
                }
            }
        }
    }
    false
}

fn run_dispatch_rule<const SQ: bool>(
    challenge: &Challenge,
    product_times: &[Vec<OperationTimes>],
    job_products: &[usize],
    product_work_times: &[Vec<f64>],
    job_ops_len: &[usize],
    job_total_work: &[f64],
    machine_total_work: &[u64],
    rule: DispatchRule,
    random_top_k: Option<usize>,
    rng: Option<&mut SmallRng>,
    buffers: &mut DispatchBuffers,
    job_schedule: &mut [Vec<(usize, u32)>],
    cutoff: Option<u32>,
) -> Result<Option<u32>> {
    let num_jobs = challenge.num_jobs;
    let num_machines = challenge.num_machines;

    if let Some(cutoff) = cutoff {
        for &product in job_products {
            let remaining = match product_times[product].first() {
                Some(op) => op.min_remaining,
                None => 0,
            };
            if remaining >= cutoff as u64 {
                return Ok(None);
            }
        }
        for &remaining in machine_total_work {
            if remaining >= cutoff as u64 {
                return Ok(None);
            }
        }
    }

    let DispatchBuffers {
        job_next_op_idx, job_ready_time, machine_available_time,
        machine_remaining_work, job_remaining_work, available_machines, machine_jobs, candidates,
    } = buffers;
    job_next_op_idx.fill(0);
    job_ready_time.fill(0);
    machine_available_time.fill(0);
    machine_remaining_work.copy_from_slice(machine_total_work);
    for schedule in job_schedule.iter_mut() {
        schedule.clear();
    }
    for jobs in machine_jobs.iter_mut() {
        jobs.clear();
    }
    for job in 0..num_jobs {
        if let Some(op) = product_times[job_products[job]].first() {
            for &machine in &op.machines {
                machine_jobs[machine].push(job);
            }
        }
    }
    job_remaining_work.copy_from_slice(job_total_work);

    let mut remaining_ops = job_ops_len.iter().sum::<usize>();
    let mut time = 0u32;
    let eps = 1e-9_f64;
    let random_top_k = random_top_k.unwrap_or(0);
    let mut rng = rng;
    let use_random = random_top_k > 1 && rng.is_some();

    while remaining_ops > 0 {
        #[cfg(debug_assertions)]
        for (machine, jobs) in machine_jobs.iter().enumerate() {
            debug_assert!(jobs.windows(2).all(|pair| pair[0] < pair[1]));
            for job in 0..num_jobs {
                let expected = match product_times[job_products[job]].get(job_next_op_idx[job]) {
                    Some(op) => op.times[machine].is_some(),
                    None => false,
                };
                debug_assert_eq!(jobs.binary_search(&job).is_ok(), expected);
            }
        }
        let mut available_count = 0;
        for machine in 0..num_machines {
            available_machines[available_count] = machine;
            available_count += (machine_available_time[machine] <= time) as usize;
        }
        if use_random {
            available_machines[..available_count].shuffle(rng.as_mut().unwrap());
        }

        let mut scheduled_any = false;
        for &machine in &available_machines[..available_count] {
            let mut best_candidate: Option<Candidate> = None;

            if use_random {
                candidates.clear();

                for &job in &machine_jobs[machine] {
                    if job_ready_time[job] > time {
                        continue;
                    }

                    let product = job_products[job];
                    let op_idx = job_next_op_idx[job];
                    let op_times = &product_times[product][op_idx];
                    let proc_time = op_times.times[machine].unwrap();

                    let machine_end = time.max(machine_available_time[machine]) + proc_time;
                    if op_times.machines.len() > 1
                        && machine_end != earliest_end_time(time, machine_available_time, op_times)
                    {
                        continue;
                    }

                    let flexibility = op_times.machines.len();
                    let priority = match rule {
                        DispatchRule::MostWorkRemaining => job_remaining_work[job],
                        DispatchRule::MostOpsRemaining => {
                            (job_ops_len[job] - job_next_op_idx[job]) as f64
                        }
                        DispatchRule::LeastFlexibility => -(flexibility as f64),
                        DispatchRule::ShortestProcTime => -(proc_time as f64),
                        DispatchRule::LongestProcTime => proc_time as f64,
                    };

                    candidates.push(Candidate {
                        job,
                        priority,
                        machine_end,
                        proc_time,
                        flexibility,
                    });
                }

                if !candidates.is_empty() {
                    let compare = |a: &Candidate, b: &Candidate| {
                        let ord = b
                            .priority
                            .partial_cmp(&a.priority)
                            .unwrap_or(Ordering::Equal);
                        if ord != Ordering::Equal {
                            return ord;
                        }
                        let ord = a.machine_end.cmp(&b.machine_end);
                        if ord != Ordering::Equal {
                            return ord;
                        }
                        let ord = a.proc_time.cmp(&b.proc_time);
                        if ord != Ordering::Equal {
                            return ord;
                        }
                        let ord = a.flexibility.cmp(&b.flexibility);
                        if ord != Ordering::Equal {
                            return ord;
                        }
                        a.job.cmp(&b.job)
                    };
                    let k = random_top_k.min(candidates.len());
                    if k < candidates.len() {
                        candidates.select_nth_unstable_by(k, compare);
                    }
                    candidates[..k].sort_unstable_by(compare);
                    let pick = rng.as_mut().unwrap().gen_range(0..k);
                    best_candidate = Some(candidates[pick]);
                }
            } else {
                for &job in &machine_jobs[machine] {
                    if job_ready_time[job] > time {
                        continue;
                    }

                    let product = job_products[job];
                    let op_idx = job_next_op_idx[job];
                    let op_times = &product_times[product][op_idx];
                    let proc_time = op_times.times[machine].unwrap();

                    let machine_end = time.max(machine_available_time[machine]) + proc_time;
                    if op_times.machines.len() > 1
                        && machine_end != earliest_end_time(time, machine_available_time, op_times)
                    {
                        continue;
                    }

                    let flexibility = op_times.machines.len();
                    let priority = match rule {
                        DispatchRule::MostWorkRemaining => job_remaining_work[job],
                        DispatchRule::MostOpsRemaining => {
                            (job_ops_len[job] - job_next_op_idx[job]) as f64
                        }
                        DispatchRule::LeastFlexibility => -(flexibility as f64),
                        DispatchRule::ShortestProcTime => -(proc_time as f64),
                        DispatchRule::LongestProcTime => proc_time as f64,
                    };

                    let candidate = Candidate {
                        job,
                        priority,
                        machine_end,
                        proc_time,
                        flexibility,
                    };

                    if best_candidate
                        .as_ref()
                        .map_or(true, |best| better_candidate(&candidate, best, eps))
                    {
                        best_candidate = Some(candidate);
                    }
                }
            }

            if let Some(candidate) = best_candidate {
                let job = candidate.job;
                let product = job_products[job];
                let op_idx = job_next_op_idx[job];
                let proc_time = candidate.proc_time;

                let start_time = time.max(machine_available_time[machine]);
                let end_time = start_time + proc_time;
                #[cfg(debug_assertions)]
                let old_bound = cutoff.map(|_| job_ready_time[job] as u64 + product_times[product][op_idx].min_remaining);
                #[cfg(debug_assertions)]
                let old_machine_bound = cutoff.map(|_| machine_available_time[machine] as u64 + machine_remaining_work[machine]);

                job_schedule[job].push((machine, start_time));
                job_next_op_idx[job] += 1;
                job_ready_time[job] = end_time;
                machine_available_time[machine] = end_time;
                job_remaining_work[job] -= product_work_times[product][op_idx];
                if job_remaining_work[job] < 0.0 {
                    job_remaining_work[job] = 0.0;
                }

                remaining_ops -= 1;
                scheduled_any = true;
                if let Some(cutoff) = cutoff {
                    if product_times[product][op_idx].machines.len() == 1 {
                        machine_remaining_work[machine] -= proc_time as u64;
                    }
                    let machine_bound = end_time as u64 + machine_remaining_work[machine];
                    let remaining = match product_times[product].get(op_idx + 1) {
                        Some(op) => op.min_remaining,
                        None => 0,
                    };
                    let bound = end_time as u64 + remaining;
                    #[cfg(debug_assertions)]
                    {
                        debug_assert!(bound >= old_bound.unwrap());
                        debug_assert!(machine_bound >= old_machine_bound.unwrap());
                    }
                    if bound.max(machine_bound) >= cutoff as u64 { return Ok(None); }
                }
                for &eligible in &product_times[product][op_idx].machines {
                    if SQ && product_times[product].get(op_idx + 1)
                        .map_or(false, |op| op.times[eligible].is_some()) { continue; }
                    let jobs = &mut machine_jobs[eligible];
                    let position = jobs.binary_search(&job).unwrap();
                    jobs.remove(position);
                }
                if let Some(op) = product_times[product].get(op_idx + 1) {
                    for &eligible in &op.machines {
                        if SQ && product_times[product][op_idx].times[eligible].is_some() { continue; }
                        let jobs = &mut machine_jobs[eligible];
                        let position = jobs.binary_search(&job).unwrap_err();
                        jobs.insert(position, job);
                    }
                }
            }
        }

        if remaining_ops == 0 {
            break;
        }

        let mut next_time = u64::MAX;
        for &t in machine_available_time.iter() {
            let masked = t as u64 | (((t <= time) as u64) << 32);
            next_time = next_time.min(masked);
        }
        for job in 0..num_jobs {
            let t = job_ready_time[job];
            let excluded = (job_next_op_idx[job] >= job_ops_len[job]) | (t <= time);
            let masked = t as u64 | ((excluded as u64) << 32);
            next_time = next_time.min(masked);
        }

        if next_time > u32::MAX as u64 {
            return Err(if scheduled_any {
                anyhow!("No next event time found while operations remain unscheduled")
            } else {
                anyhow!("No schedulable operations remain; dispatching rules stalled")
            });
        }
        time = next_time as u32;
    }

    let makespan = job_ready_time.iter().copied().max().unwrap_or(0);
    Ok(Some(makespan))
}


fn solve_challenge_with_params<const SQ: bool>(
    challenge: &Challenge,
    random_restarts: usize,
    top_k: usize,
    local_search_tries: usize,
) -> Result<ScheduleResult> {
    let num_jobs = challenge.num_jobs;

    let mut job_products = Vec::with_capacity(num_jobs);
    for (product, count) in challenge.jobs_per_product.iter().enumerate() {
        for _ in 0..*count {
            job_products.push(product);
        }
    }
    if job_products.len() != num_jobs {
        return Err(anyhow!(
            "Job count mismatch. Expected {}, got {}",
            num_jobs,
            job_products.len()
        ));
    }

    let mut product_work_times = Vec::with_capacity(challenge.product_processing_times.len());
    let mut product_times = Vec::with_capacity(challenge.product_processing_times.len());
    let mut product_max_work = Vec::with_capacity(challenge.product_processing_times.len());
    let mut prune_safe = true;
    for product_ops in challenge.product_processing_times.iter() {
        let mut work_ops = Vec::with_capacity(product_ops.len());
        let mut operation_times = Vec::with_capacity(product_ops.len());
        let mut max_work = 0u64;
        for op in product_ops.iter() {
            let row = super::processing_row(op, challenge.num_machines)?;
            let machines: Vec<_> = row.iter().enumerate().filter_map(|(m, t)| t.map(|_| m)).collect();
            let sum: u32 = row.iter().flatten().sum();
            let avg = if machines.is_empty() { 0.0 } else { sum as f64 / machines.len() as f64 };
            let min = row.iter().flatten().copied().min().unwrap_or(0);
            prune_safe &= min > 0;
            max_work = max_work.saturating_add(row.iter().flatten().copied().max().unwrap_or(0) as u64);
            let work = avg * (1.0 - WORK_MIN_WEIGHT) + min as f64 * WORK_MIN_WEIGHT;
            work_ops.push(work);
            operation_times.push(OperationTimes {
                times: row,
                machines,
                min_remaining: min as u64,
            });
        }
        let mut remaining = 0u64;
        for op in operation_times.iter_mut().rev() {
            remaining = remaining.saturating_add(op.min_remaining);
            op.min_remaining = remaining;
        }
        product_work_times.push(work_ops);
        product_times.push(operation_times);
        product_max_work.push(max_work);
    }

    let mut job_ops_len = Vec::with_capacity(num_jobs);
    let mut job_total_work: Vec<f64> = Vec::with_capacity(num_jobs);
    let mut machine_total_work = vec![0u64; challenge.num_machines];
    let mut max_work = 0u64;
    for &product in job_products.iter() {
        let work_ops = &product_work_times[product];
        job_ops_len.push(work_ops.len());
        job_total_work.push(work_ops.iter().sum());
        max_work = max_work.saturating_add(product_max_work[product]);
        for op in &product_times[product] {
            if op.machines.len() == 1 {
                let machine = op.machines[0];
                machine_total_work[machine] = machine_total_work[machine]
                    .saturating_add(op.times[machine].unwrap() as u64);
            }
        }
    }
    prune_safe &= max_work <= u32::MAX as u64;

    let mut buffers = DispatchBuffers {
        job_next_op_idx: vec![0; num_jobs],
        job_ready_time: vec![0; num_jobs],
        machine_available_time: vec![0; challenge.num_machines],
        machine_remaining_work: vec![0; challenge.num_machines],
        job_remaining_work: vec![0.0; num_jobs],
        available_machines: vec![0; challenge.num_machines],
        machine_jobs: (0..challenge.num_machines).map(|_| Vec::with_capacity(num_jobs)).collect(),
        candidates: Vec::with_capacity(num_jobs),
    };
    let mut schedules = [Vec::with_capacity(num_jobs), Vec::with_capacity(num_jobs)];
    for schedule in &mut schedules {
        for &ops_len in &job_ops_len {
            schedule.push(Vec::with_capacity(ops_len));
        }
    }
    let mut schedule_index = 0;

    let rules = [
        DispatchRule::MostWorkRemaining,
        DispatchRule::MostOpsRemaining,
        DispatchRule::LeastFlexibility,
        DispatchRule::ShortestProcTime,
        DispatchRule::LongestProcTime,
    ];

    let mut best_result: Option<u32> = None;
    for rule in rules.iter().copied() {
        let Some(result) = run_dispatch_rule::<SQ>(
            challenge,
            &product_times,
            &job_products,
            &product_work_times,
            &job_ops_len,
            &job_total_work,
            &machine_total_work,
            rule,
            None,
            None,
            &mut buffers,
            &mut schedules[schedule_index],
            best_result.filter(|_| prune_safe),
        )? else { continue; };
        let is_better = best_result.map_or(true, |best| result < best);
        if is_better {
            best_result = Some(result);
            schedule_index ^= 1;
        }
    }

    let mut best_makespan = best_result.ok_or_else(|| anyhow!("No valid schedule produced"))?;

    let mut top_restarts: Vec<RestartResult> = Vec::new();

    if random_restarts > 0 {
        let mut rng = SmallRng::from_seed(challenge.seed);
        for _ in 1..=random_restarts {
            let seed = rng.r#gen::<u64>();
            let rule = rules[rng.gen_range(0..rules.len())];
            let random_top_k = rng.gen_range(2..=5);
            let mut local_rng = SmallRng::seed_from_u64(seed);
            let cutoff = if top_k == 0 || top_restarts.len() == top_k {
                Some(best_makespan.max(top_restarts.last().map_or(0, |r| r.makespan)))
            } else { None };
            let Some(result) = run_dispatch_rule::<SQ>(
                challenge,
                &product_times,
                &job_products,
                &product_work_times,
                &job_ops_len,
                &job_total_work,
                &machine_total_work,
                rule,
                Some(random_top_k),
                Some(&mut local_rng),
                &mut buffers,
                &mut schedules[schedule_index],
                cutoff.filter(|_| prune_safe),
            )? else { continue; };
            let makespan = result;
            let is_better = makespan < best_makespan;
            if is_better {
                best_makespan = makespan;
                schedule_index ^= 1;
            }

            if top_k > 0 {
                top_restarts.push(RestartResult {
                    makespan,
                    rule,
                    random_top_k,
                    seed,
                });
                top_restarts.sort_by(|a, b| a.makespan.cmp(&b.makespan));
                if top_restarts.len() > top_k {
                    top_restarts.pop();
                }
            }
        }
    }

    if !top_restarts.is_empty() {
        for entry in top_restarts.iter() {
            for attempt in 0..local_search_tries {
                let local_seed = entry.seed.wrapping_add(attempt as u64 + 1);
                let mut local_rng = SmallRng::seed_from_u64(local_seed);
                let local_k = match attempt % 3 {
                    0 => entry.random_top_k,
                    1 => entry.random_top_k.saturating_sub(1),
                    _ => entry.random_top_k.saturating_add(1),
                }
                .max(2);
                let Some(result) = run_dispatch_rule::<SQ>(
                    challenge,
                    &product_times,
                    &job_products,
                    &product_work_times,
                    &job_ops_len,
                    &job_total_work,
                    &machine_total_work,
                    entry.rule,
                    Some(local_k),
                    Some(&mut local_rng),
                    &mut buffers,
                    &mut schedules[schedule_index],
                    Some(best_makespan).filter(|_| prune_safe),
                )? else { continue; };
                if result < best_makespan {
                    best_makespan = result;
                    schedule_index ^= 1;
                }
            }
        }
    }

    let [first, second] = schedules;
    Ok(ScheduleResult {
        job_schedule: if schedule_index == 1 { first } else { second },
    })
}
}

const FUEL_STOP: u64 = 100_000_000;
static SOTA_SPENT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

extern "C" {
    static __fuel_remaining: u64;
}
#[inline]
fn fuel_left() -> u64 {
    unsafe { core::ptr::read_volatile(&__fuel_remaining) }
}

fn processing_row(op: &std::collections::HashMap<usize, u32>, num_machines: usize) -> Result<Vec<Option<u32>>> {
    let mut row = vec![None; num_machines];
    for (&m, &pt) in op {
        let slot = row.get_mut(m).ok_or_else(|| anyhow::anyhow!("machine id out of range"))?;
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
        for op in ops { product.push(processing_row(op, challenge.num_machines)?); }
        rows.push(product);
    }
    let mut usage = vec![Vec::new(); challenge.num_machines];
    let mut makespan = 0;
    let mut job = 0;
    for (product, &count) in challenge.jobs_per_product.iter().enumerate() {
        let processing = rows.get(product).ok_or_else(|| anyhow::anyhow!("invalid product"))?;
        for _ in 0..count {
            let schedule = solution.job_schedule.get(job).ok_or_else(|| anyhow::anyhow!("invalid product expansion"))?;
            if schedule.len() != processing.len() {
                return Err(anyhow::anyhow!("invalid operation count"));
            }
            let mut ready = 0;
            for (oi, &(machine, start)) in schedule.iter().enumerate() {
                if start < ready { return Err(anyhow::anyhow!("job precedence violation")); }
                let pt = processing[oi].get(machine).copied().flatten()
                    .ok_or_else(|| anyhow::anyhow!("ineligible machine"))?;
                let end = start.checked_add(pt).ok_or_else(|| anyhow::anyhow!("time overflow"))?;
                usage[machine].push((start, end));
                ready = end;
            }
            makespan = makespan.max(ready);
            job += 1;
        }
    }
    if job != challenge.num_jobs { return Err(anyhow::anyhow!("invalid product expansion")); }
    for machine in &mut usage {
        machine.sort_by_key(|&(start, _)| start);
        if machine.windows(2).any(|w| w[1].0 < w[0].1) {
            return Err(anyhow::anyhow!("machine overlap"));
        }
    }
    Ok(makespan)
}

fn common_route(job_ops: &[Vec<Vec<(usize, u32)>>]) -> bool {
    let Some(first) = job_ops.first() else { return true; };
    job_ops.iter().skip(1).all(|route| {
        route.len() == first.len() && route.iter().zip(first).all(|(op, reference)| {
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
    fn build(challenge: &Challenge) -> Result<Self> {
        let num_jobs = challenge.num_jobs;
        let mut job_ops: Vec<Vec<Vec<(usize, u32)>>> = Vec::with_capacity(num_jobs);
        for (product, &count) in challenge.jobs_per_product.iter().enumerate() {
            let ops = &challenge.product_processing_times[product];
            for _ in 0..count {
                let mut this_job = Vec::with_capacity(ops.len());
                for op in ops.iter() {
                    if op.is_empty() {
                        return Err(anyhow::anyhow!("operation has no eligible machine"));
                    }
                    let cands = processing_row(op, challenge.num_machines)?
                        .into_iter().enumerate()
                        .filter_map(|(m, t)| t.map(|t| (m, t))).collect();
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
        let max_flex = job_ops.iter().flat_map(|j| j.iter()).map(|o| o.len()).max().unwrap_or(1);
        let dur_pos = job_ops.iter().flat_map(|j| j.iter()).flat_map(|o| o.iter()).all(|&(_, t)| t >= 1);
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
        Ok(Pre {
            num_jobs, num_machines: challenge.num_machines, job_ops, job_nops,
            n_ops: off, job_off, op_job, op_idx, common_route, max_flex,
            op_w, dur_pos,
        })
    }
    #[inline]
    fn op_id(&self, job: usize, oi: usize) -> usize { self.job_off[job] + oi }

}

#[inline]
fn earliest_end(time: u32, mach_avail: &[u32], op_times: &[(usize, u32)]) -> u32 {
    let mut e = u32::MAX;
    for &(m, pt) in op_times {
        let end = time.max(mach_avail[m]) + pt;
        if end < e { e = end; }
    }
    e
}

fn dispatch_construct(pre: &Pre, rule: u8, rng: Option<&mut SmallRng>, top_k: usize)
    -> (Vec<usize>, Vec<Vec<usize>>) {
    use rand::seq::SliceRandom;
    let n = pre.num_jobs;
    let nm = pre.num_machines;
    let mut job_next = vec![0usize; n];
    let mut job_ready = vec![0u32; n];
    let mut mach_avail = vec![0u32; nm];
    let mut op_machine = vec![0usize; pre.n_ops];
    let mut machine_seq: Vec<Vec<usize>> = vec![Vec::new(); nm];
    let mut rem_work = vec![0f64; n];
    for j in 0..n {
        for oi in 0..pre.job_nops[j] {
            rem_work[j] += pre.op_w[pre.op_id(j, oi)];
        }
    }
    let mut remaining: usize = pre.job_nops.iter().sum();
    let mut time = 0u32;
    let use_random = top_k > 1 && rng.is_some();
    let mut rng = rng;
    let flat = pre.max_flex == 1 && pre.dur_pos;
    let mut bucket: Vec<Vec<usize>> = if flat { vec![Vec::new(); nm] } else { Vec::new() };

    while remaining > 0 {
        let mut avail: Vec<usize> = (0..nm).filter(|&m| mach_avail[m] <= time).collect();
        if use_random { avail.shuffle(rng.as_mut().unwrap()); }
        if flat {
            for b in bucket.iter_mut() { b.clear(); }
            for j in 0..n {
                let oi = job_next[j];
                if oi < pre.job_nops[j] && job_ready[j] <= time {
                    let m = pre.job_ops[j][oi][0].0;
                    if m < nm { bucket[m].push(j); }
                }
            }
        }
        for &machine in &avail {
            let mut cands: Vec<(f64, usize, u32)> = Vec::new();
            if flat {
                for &j in bucket[machine].iter() {
                    let oi = job_next[j];
                    let pt = pre.job_ops[j][oi][0].1;
                    let rem_ops = pre.job_nops[j] - oi;
                    let pr = match rule {
                        0 => rem_work[j],
                        1 => rem_ops as f64,
                        2 => -1.0,
                        3 => -(pt as f64),
                        _ => pt as f64,
                    };
                    cands.push((pr, j, pt));
                }
            }
            for j in 0..(if flat { 0 } else { n }) {
                let oi = job_next[j];
                if oi >= pre.job_nops[j] { continue; }
                if job_ready[j] > time { continue; }
                let op = &pre.job_ops[j][oi];
                let Some(&(_, pt)) = op.iter().find(|&&(m, _)| m == machine) else { continue };
                let machine_end = time.max(mach_avail[machine]) + pt;
                if machine_end != earliest_end(time, &mach_avail, op) { continue; }
                let flex = op.len();
                let rem_ops = pre.job_nops[j] - oi;
                let pr = match rule {
                    0 => rem_work[j],
                    1 => rem_ops as f64,
                    2 => -(flex as f64),
                    3 => -(pt as f64),
                    _ => pt as f64,
                };
                cands.push((pr, j, pt));
            }
            if cands.is_empty() { continue; }
            let spt = pre.max_flex == 1;
            let (_, j, pt) = if use_random {
                if spt {
                    cands.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap()
                        .then(a.2.cmp(&b.2)).then(a.1.cmp(&b.1)));
                } else {
                    cands.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap().then(a.1.cmp(&b.1)));
                }
                let k = top_k.min(cands.len());
                cands[rng.as_mut().unwrap().gen_range(0..k)]
            } else if spt {
                *cands.iter().max_by(|a, b| a.0.partial_cmp(&b.0).unwrap()
                    .then(b.2.cmp(&a.2)).then(b.1.cmp(&a.1))).unwrap()
            } else {
                *cands.iter().max_by(|a, b| a.0.partial_cmp(&b.0).unwrap()
                    .then(b.1.cmp(&a.1))).unwrap()
            };
            let oi = job_next[j];
            let start = time.max(mach_avail[machine]);
            let end = start + pt;
            let oid = pre.op_id(j, oi);
            op_machine[oid] = machine;
            machine_seq[machine].push(oid);
            job_next[j] += 1;
            job_ready[j] = end;
            mach_avail[machine] = end;
            rem_work[j] -= pre.op_w[oid];
            if rem_work[j] < 0.0 { rem_work[j] = 0.0; }
            remaining -= 1;
        }
        if remaining == 0 { break; }
        let mut next: Option<u32> = None;
        for &t in mach_avail.iter() { if t > time { next = Some(next.map_or(t, |b| b.min(t))); } }
        for j in 0..n {
            if job_next[j] < pre.job_nops[j] && job_ready[j] > time {
                let t = job_ready[j]; next = Some(next.map_or(t, |b| b.min(t)));
            }
        }
        match next { Some(t) => time = t, None => break }
    }
    (op_machine, machine_seq)
}

struct Graph<'a> {
    pre: &'a Pre,
    op_machine: Vec<usize>,
    op_dur: Vec<u32>,
    machine_seq: Vec<Vec<usize>>,
    heads: Vec<u32>,
    topo: Vec<usize>,
    mp: Vec<usize>,
    ms: Vec<usize>,
    indeg0: Vec<u8>,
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
            op_dur[oid] = pre.job_ops[j][o].iter().find(|&&(mm, _)| mm == m).map(|&(_, t)| t).unwrap_or(0);
        }
        let mut g = Graph {
            pre, op_machine, op_dur, machine_seq,
            heads: vec![0; n],
            topo: vec![0; n],
            mp: vec![usize::MAX; n], ms: vec![usize::MAX; n],
            indeg0: vec![0; n],
            js: (0..n).map(|oid| {
                let j = pre.op_job[oid];
                if pre.op_idx[oid] + 1 < pre.job_nops[j] { (oid + 1) as u32 } else { u32::MAX }
            }).collect(),
            nd: vec![[0u32; 8]; n],
        };
        g.sync_arcs();
        g
    }

    fn reset(&mut self, op_machine: &[usize], machine_seq: &[Vec<usize>]) {
        self.op_machine.copy_from_slice(op_machine);
        for oid in 0..self.op_machine.len() {
            let j = self.pre.op_job[oid];
            let o = self.pre.op_idx[oid];
            let m = self.op_machine[oid];
            let d = self.pre.job_ops[j][o].iter().find(|&&(mm, _)| mm == m)
                .map(|&(_, t)| t).unwrap_or(0);
            self.op_dur[oid] = d;
        }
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
                if i + 1 < len {
                    let b = self.machine_seq[m][i + 1];
                    self.ms[a] = b;
                    self.mp[b] = a;
                }
            }
        }
        for oid in 0..n {
            let mut d = 0u8;
            if self.pre.op_idx[oid] > 0 { d += 1; }
            if self.mp[oid] != usize::MAX { d += 1; }
            self.indeg0[oid] = d;
        }
    }

    fn eval(&mut self) -> Option<u32> {
        let n = self.pre.n_ops;
        const NONE: u32 = u32::MAX;
        {
            let nd = &mut self.nd;
            for o in 0..n {
                let ms = self.ms[o];
                nd[o] = [0, self.op_dur[o], self.js[o], if ms == usize::MAX { NONE } else { ms as u32 }, self.indeg0[o] as u32, 0, 0, 0];
            }
        }
        let mut tl = 0usize;
        for &oid in self.pre.job_off.iter() {
            if self.nd[oid][4] == 0 { self.topo[tl] = oid; tl += 1; }
        }
        let mut qi = 0;
        let mut makespan = 0u32;
        while qi < tl {
            let u = self.topo[qi]; qi += 1;
            let ru = self.nd[u];
            let end_u = ru[0] + ru[1];
            if end_u > makespan { makespan = end_u; }
            let js = ru[2];
            if js != NONE {
                let js = js as usize;
                let r = &mut self.nd[js];
                if end_u > r[0] { r[0] = end_u; }
                r[4] -= 1;
                if r[4] == 0 { self.topo[tl] = js; tl += 1; }
            }
            let mu = ru[3];
            if mu != NONE {
                let mu = mu as usize;
                let r = &mut self.nd[mu];
                if end_u > r[0] { r[0] = end_u; }
                r[4] -= 1;
                if r[4] == 0 { self.topo[tl] = mu; tl += 1; }
            }
        }
        if tl != n { return None; }
        for o in 0..n {
            let r = self.nd[o];
            self.heads[o] = r[0];
        }
        Some(makespan)
    }

    fn to_solution(&self) -> Solution {
        let mut job_schedule: Vec<Vec<(usize, u32)>> =
            self.pre.job_nops.iter().map(|&k| Vec::with_capacity(k)).collect();
        for oid in 0..self.pre.n_ops {
            let j = self.pre.op_job[oid];
            job_schedule[j].push((self.op_machine[oid], self.heads[oid]));
        }
        Solution { job_schedule }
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
                for &(m, pt) in elig { if pt < mn { mn = pt; best_m = m; } }
                op_min[oid] = mn;
                total_min_work += mn as f64;
                total_flex += flex as f64;
                machine_best_cnt[best_m] += 1.0;
                let ff = flex as f64;
                let delta = mn as f64 / ff;
                let delta_s = mn as f64 / (ff * ff);
                for &(m, _) in elig { machine_load0[m] += delta; machine_scarcity[m] += delta_s; }
            }
        }
        let mut suf_min = Vec::with_capacity(pre.num_jobs);
        for j in 0..pre.num_jobs {
            let n = pre.job_nops[j];
            let mut s = vec![0u32; n + 1];
            for oi in (0..n).rev() { s[oi] = s[oi + 1].saturating_add(op_min[pre.op_id(j, oi)]); }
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
        let machine_best_pop = machine_best_cnt.iter()
            .map(|&c| { let r = (c / mean).clamp(0.0, 10.0); (r / (1.0 + r)).clamp(0.0, 1.0) })
            .collect();
        let chaotic_like = high_flex > 0.85;
        let use_rich = chaotic_like || (flex_avg >= 2.5 && flex_avg <= 6.0);
        let jobshopness = if chaotic_like { 0.85 } else { 0.55 };
        let time_scale = (horizon * (2.65 + 0.10 * jobshopness + 0.10 * high_flex)).max(1.0);
        Der {
            op_min, suf_min, machine_load0, machine_scarcity, machine_best_pop,
            avg_machine_load, avg_machine_scarcity, avg_op_min, horizon, time_scale,
            flex_avg, flex_factor, high_flex, jobshopness, chaotic_like, use_rich,
        }
    }
}

fn greedy_floor(pre: &Pre, guarded: &dyn Fn(&Solution) -> Result<()>) -> Result<()> {
    let (om0, ms0) = dispatch_construct(pre, 0, None, 0);
    let mut g = Graph::new(pre, om0, ms0);
    for rule in 0..5u8 {
        let (om, ms) = dispatch_construct(pre, rule, None, 0);
        g.reset(&om, &ms);
        if g.eval().is_some() {
            guarded(&g.to_solution())?;
        }
    }
    Ok(())
}

struct Triage<'a> {
    fuel0: std::cell::Cell<u64>,
    checkpoint: u64,
    lo: u64,
    hi: u64,
    bar: u64,
    boost: u64,
    sota: std::cell::Cell<Option<u32>>,
    early: std::cell::Cell<Option<u32>>,
    early_point: std::cell::Cell<Option<(u64, u64)>>,
    early_done: std::cell::Cell<bool>,
    high: Option<(u64, u64, u64)>,
    rearmed: std::cell::Cell<bool>,
    window: Option<(u64, u64, u64)>,
    level: Option<i128>,
    xq: Option<u64>,
    challenge: &'a Challenge,
    best_mk: &'a std::cell::Cell<u32>,
    class: std::cell::Cell<Option<u8>>,
}

impl<'a> Triage<'a> {
    fn new(challenge: &'a Challenge, best_mk: &'a std::cell::Cell<u32>,
        tc: u64, lo: u64, hi: u64, bar: u64, boost: u64,
        early_point: Option<(u64, u64)>) -> Result<Option<Self>> {
        if tc == 0 { return Ok(None); }
        let fuel0 = fuel_left();
        let sota = None;
        Ok(Some(Self {
            fuel0: std::cell::Cell::new(fuel0), checkpoint: tc.saturating_mul(1_000_000_000), lo, hi, bar, boost,
            sota: std::cell::Cell::new(sota), window: None, level: None, xq: None,
            early: std::cell::Cell::new(None), early_point: std::cell::Cell::new(early_point), early_done: std::cell::Cell::new(false),
            high: None, rearmed: std::cell::Cell::new(false),
            challenge, best_mk, class: std::cell::Cell::new(None),
        }))
    }

    fn check_at(&self, mut fuel: u64) -> bool {
        if let Some((checkpoint, threshold)) = self.early_point.get() {
            if !self.early_done.get() && self.class.get().is_none()
                && self.fuel0.get().saturating_sub(fuel) >= checkpoint
            {
                self.early_done.set(true);
                if self.rearmed.get() {
                    if let (Some((step, _, high_threshold)), Some(sota)) = (self.high, self.early.get()) {
                        let quality = (sota as f64 - self.best_mk.get() as f64) / sota as f64;
                        let q = (quality.clamp(-10.0, 10.0) * 1_000_000.0).round() as i32;
                        let high = (q as i128) > high_threshold as i128;
                        let rearm = !high && checkpoint + step < self.checkpoint;
                        if high { self.class.set(Some(2)); }
                        else if rearm {
                            self.early_point.set(Some((checkpoint + step, threshold)));
                            self.early_done.set(false);
                        }
                    }
                } else {
                    let elapsed = self.fuel0.get().saturating_sub(fuel);
                    let sota_before = fuel_left();
                    let sota = self.sota.get().or_else(|| sota::sota_makespan(self.challenge));
                    let spent = sota_before.saturating_sub(fuel_left());
                    SOTA_SPENT.fetch_add(spent, std::sync::atomic::Ordering::Relaxed);
                    self.fuel0.set(self.fuel0.get().saturating_sub(spent));
                    fuel = fuel.saturating_sub(spent);
                    debug_assert_eq!(self.fuel0.get().saturating_sub(fuel), elapsed);
                    self.early.set(sota);
                    let q = sota.map(|sota| {
                        let quality = (sota as f64 - self.best_mk.get() as f64) / sota as f64;
                        (quality.clamp(-10.0, 10.0) * 1_000_000.0).round() as i32
                    });
                    let cut = q.map_or(false, |q| (q as i128) < threshold as i128);
                    if cut { self.class.set(Some(0)); }
                    if !cut {
                        if let (Some((step, floor, high_threshold)), Some(q)) = (self.high, q) {
                            let high = (q as i128) > high_threshold as i128;
                            let rearm = !high && (q as i128) >= floor as i128
                                && checkpoint + step < self.checkpoint;
                            if high { self.class.set(Some(2)); }
                            else if rearm {
                                self.rearmed.set(true);
                                self.early_point.set(Some((checkpoint + step, threshold)));
                                self.early_done.set(false);
                            }
                        }
                    }
                }
            }
        }
        if self.class.get().is_none() && self.fuel0.get().saturating_sub(fuel) >= self.checkpoint {
            let best_mk = self.best_mk.get();
            let quality = |sota: u32| {
                let quality = (sota as f64 - best_mk as f64) / sota as f64;
                (quality.clamp(-10.0, 10.0) * 1_000_000.0).round() as i32
            };
            let sota_before = fuel_left();
            let upper = sota::sota_upper(self.challenge);
            let q = upper.and_then(|upper| {
                let q = quality(upper);
                if (q as i128) < self.bar as i128 - self.lo as i128 { Some(q) }
                else {
                    self.early.get().or_else(|| self.sota.get()).or_else(|| sota::sota_makespan(self.challenge)).map(|sota| {
                        self.sota.set(Some(sota));
                        quality(sota)
                    })
                }
            });
            SOTA_SPENT.fetch_add(sota_before.saturating_sub(fuel_left()), std::sync::atomic::Ordering::Relaxed);
            let class = match q {
                Some(q) if (q as i128) < self.bar as i128 - self.lo as i128 => 0,
                Some(q) if (q as i128) > self.bar as i128 + self.hi as i128 => 2,
                _ => 1,
            };
            self.class.set(Some(class));
        }
        matches!(self.class.get(), Some(0) | Some(2))
    }

    fn stop(&self) -> bool {
        if self.class.get().is_none() { return self.check_at(fuel_left()); }
        matches!(self.class.get(), Some(0) | Some(2))
    }

    fn uncertain(&self) -> bool {
        self.class.get() == Some(1)
    }

    fn quality(&self, mk: u32) -> Option<i32> {
        self.sota.get().map(|sota| {
            let quality = (sota as f64 - mk as f64) / sota as f64;
            (quality.clamp(-10.0, 10.0) * 1_000_000.0).round() as i32
        })
    }

    fn in_window(&self, mk: u32, wlo: u64, whi: u64) -> bool {
        self.uncertain() && self.quality(mk).map_or(false, |q| {
            self.bar as i128 - wlo as i128 <= q as i128
                && (q as i128) < self.bar as i128 + whi as i128
        })
    }

    fn scale(&self, iterations: usize) -> usize {
        if self.class.get() != Some(1) { return iterations; }
        ((iterations as u128 * self.boost as u128 / 100).min(usize::MAX as u128)) as usize
    }

}



pub fn help() {
    println!("Send {{}} for all tracks at 5T fuel. High polishes the best forward schedule on reversed job routes.");
    println!("Pinatubo's per-track hyperparameter overrides still apply.");
}

fn run_bounded(
    work_cap: u64,
    guarded: &dyn Fn(&Solution) -> Result<()>,
    engine: impl FnOnce(&dyn Fn(&Solution) -> Result<()>) -> Result<()>,
) {
    let fuel_start = fuel_left();
    let floor_fuel = fuel_start.saturating_sub(work_cap.min(fuel_start.saturating_sub(FUEL_STOP)));
    let bound = |s: &Solution| -> Result<()> {
        guarded(s)?;
        if fuel_left() <= floor_fuel {
            return Err(anyhow::anyhow!("stop"));
        }
        Ok(())
    };
    let _ = engine(&bound);
}

fn routes_to_hybrid(pre: &Pre, der: Option<&Der>) -> bool {
    match der {
        Some(d) => !d.chaotic_like && pre.max_flex > 1 && pre.common_route,
        None => false,
    }
}

pub fn solve_challenge(
    challenge: &Challenge,
    save_solution: &dyn Fn(&Solution) -> Result<()>,
    hyperparameters: &Option<Map<String, Value>>,
) -> Result<()> {
    SOTA_SPENT.store(0, std::sync::atomic::Ordering::Relaxed);
    let pre = Pre::build(challenge)?;
    let der = if pre.max_flex > 1 { Some(Der::build(&pre)) } else { None };
    let high = der.as_ref().filter(|d| d.chaotic_like && pre.dur_pos);
    let incumbent = std::cell::RefCell::new(None);
    let save_error = std::cell::RefCell::new(None);
    let best_mk = std::cell::Cell::new(u32::MAX);
    let guarded = |s: &Solution| -> Result<()> {
        if let Ok(mk) = checked_makespan(challenge, s) {
            if mk <= best_mk.get() {
                if high.is_some() && mk < best_mk.get() {
                    incumbent.replace(Some(s.clone()));
                }
                best_mk.set(mk);
                return save_solution(s).map_err(|error| {
                    let mut first_error = save_error.borrow_mut();
                    if first_error.is_none() { *first_error = Some(error); }
                    anyhow::anyhow!("save_solution failed")
                });
            }
        }
        Ok(())
    };
    let result = solve_inner(challenge, &guarded, hyperparameters, &best_mk, &pre, der.as_ref());
    if let Some(error) = save_error.into_inner() {
        return Err(error);
    }
    result?;
    if let (Some(high), Some(forward)) = (high, incumbent.into_inner()) {
        fjsp_pool::high::polish_reverse(challenge, &forward, best_mk.get(), high, pre.common_route, save_solution)?;
    }
    Ok(())
}

fn solve_inner(
    challenge: &Challenge,
    guarded: &dyn Fn(&Solution) -> Result<()>,
    hyperparameters: &Option<Map<String, Value>>,
    best_mk: &std::cell::Cell<u32>,
    pre: &Pre,
    der: Option<&Der>,
) -> Result<()> {
    if !routes_to_hybrid(pre, der) {
        let lean = pre.max_flex == 1 && !pre.common_route && fuel_left() < 20_000_000_000u64;
        let flow = pre.max_flex == 1 && pre.common_route;
        if !lean && !flow {
            gate_floor::gate_floor(pre, &challenge.seed, &guarded)?;
        }
    }

    if pre.max_flex == 1 && pre.common_route {
        const FLOW_CAP: u64 = 10_000_000_000u64;
        let fl_x = hyperparameters.as_ref().and_then(|m| m.get("fl_x")).and_then(|v| v.as_u64()).unwrap_or(100);
        let fl_x = if (1..=1000).contains(&fl_x) { fl_x } else { 100 };
        let fl_lb = hyperparameters.as_ref().and_then(|m| m.get("fl_lb")).and_then(|v| v.as_u64()).unwrap_or(1) != 0;
        let work_hp = |key: &str, default: u64, max: u64| {
            hyperparameters.as_ref().and_then(|m| m.get(key)).and_then(|v| v.as_u64())
                .filter(|v| (1..=max).contains(v)).unwrap_or(default) as usize
        };
        let mut work = flow_shop_engine::Work {
            random_orders: work_hp("fl_rand", 100, 100),
            insertion_passes: work_hp("fl_ins", 2, 2),
            segment_passes: work_hp("fl_seg", 6, 6),
            swap_permille: work_hp("fl_swp", 1000, 1000),
            descent_starts: work_hp("fl_nd", 2, 3),
            descent_permille: work_hp("fl_dp", 250, 1000),
            grasp_permille: work_hp("fl_gr", 1000, 1000),
            triage_tc: 0,
            triage_lo: 0,
            triage_sota: 0,
            post_skip: false,
            triage_cut: std::cell::Cell::new(false),
        };
        let fl_triage = hyperparameters.as_ref().and_then(|m| m.get("fl_triage")).and_then(|v| v.as_u64())
            .filter(|v| (0..=1).contains(v)).unwrap_or(1);
        let fl_tc = work_hp("fl_tc", 4250, 17000);
        let fl_tlo = hyperparameters.as_ref().and_then(|m| m.get("fl_tlo")).and_then(|v| v.as_u64())
            .filter(|v| (0..=10_000_000).contains(v)).unwrap_or(36000);
        let fl_sr = hyperparameters.as_ref().and_then(|m| m.get("fl_sr")).and_then(|v| v.as_u64())
            .filter(|v| (0..=200).contains(v)).unwrap_or(10) as usize;
        let fl_ps = hyperparameters.as_ref().and_then(|m| m.get("fl_ps")).and_then(|v| v.as_u64())
            .filter(|v| (0..=1).contains(v)).unwrap_or(1);
        let fl_sota = if fl_triage == 1 { sota::sota_partial(challenge, fl_sr) } else { None };
        let armed = fl_triage == 1 && fl_sota.is_some();
        work.triage_tc = if armed { fl_tc } else { 0 };
        work.triage_lo = fl_tlo;
        work.triage_sota = fl_sota.unwrap_or(0);
        work.post_skip = fl_ps == 1;
        run_bounded(FLOW_CAP * fl_x / 100, &guarded, |bound| flow_shop_engine::solve_challenge(challenge, bound, fl_lb, &work));
        gate_floor::gate_floor(pre, &challenge.seed, &guarded)?;
        return greedy_floor(pre, &guarded);
    }

    if pre.max_flex == 1 && !pre.common_route {
        let js_x = hyperparameters.as_ref().and_then(|m| m.get("js_x")).and_then(|v| v.as_u64()).unwrap_or(100);
        let js_x = if (1..=1000).contains(&js_x) { js_x as usize } else { 100 };
        let js_nr = hyperparameters.as_ref().and_then(|m| m.get("js_nr")).and_then(|v| v.as_u64()).unwrap_or(0);
        let js_nr = if (1..=2000).contains(&js_nr) { js_nr as usize } else { 0 };
        let js_nb = hyperparameters.as_ref().and_then(|m| m.get("js_nb")).and_then(|v| v.as_u64()).unwrap_or(0);
        let js_nb = if (1..=10000).contains(&js_nb) { js_nb as usize } else { 0 };
        let js_triage = hyperparameters.as_ref().and_then(|m| m.get("js_triage")).and_then(|v| v.as_u64()).unwrap_or(1) != 0;
        let js_tc = hyperparameters.as_ref().and_then(|m| m.get("js_tc")).and_then(|v| v.as_u64()).unwrap_or(62);
        let js_tc = if (1..=1000).contains(&js_tc) { js_tc } else { 62 };
        let js_e0tc = hyperparameters.as_ref().and_then(|m| m.get("js_e0tc")).and_then(|v| v.as_u64()).unwrap_or(10);
        let js_e0tc = if (1..=1000).contains(&js_e0tc) { js_e0tc } else { 10 };
        let js_e0 = hyperparameters.as_ref().and_then(|m| m.get("js_e0")).and_then(|v| v.as_u64()).unwrap_or(62000);
        let js_e0 = if (1..=10_000_000).contains(&js_e0) { js_e0 } else { 62000 };
        let js_no_e0 = hyperparameters.as_ref().and_then(|m| m.get("js_no_e0")).and_then(|v| v.as_u64()).unwrap_or(0);
        let js_no_e0 = if (0..=1).contains(&js_no_e0) { js_no_e0 } else { 0 };
        let js_h0 = hyperparameters.as_ref().and_then(|m| m.get("js_h0")).and_then(|v| v.as_u64()).unwrap_or(1);
        let js_h0 = if (0..=1).contains(&js_h0) { js_h0 } else { 1 };
        let js_hs = hyperparameters.as_ref().and_then(|m| m.get("js_hs")).and_then(|v| v.as_u64()).unwrap_or(2);
        let js_hs = if (1..=1000).contains(&js_hs) { js_hs } else { 2 };
        let js_hl = hyperparameters.as_ref().and_then(|m| m.get("js_hl")).and_then(|v| v.as_u64()).unwrap_or(90_000);
        let js_hl = if (0..=10_000_000).contains(&js_hl) { js_hl } else { 90_000 };
        let js_hq = hyperparameters.as_ref().and_then(|m| m.get("js_hq")).and_then(|v| v.as_u64()).unwrap_or(107_000);
        let js_hq = if (1..=10_000_000).contains(&js_hq) { js_hq } else { 107_000 };
        let js_hk = hyperparameters.as_ref().and_then(|m| m.get("js_hk")).and_then(|v| v.as_u64()).unwrap_or(1);
        let js_hk = if (0..=1).contains(&js_hk) { js_hk } else { 1 };
        let js_xq = hyperparameters.as_ref().and_then(|m| m.get("js_xq")).and_then(|v| v.as_u64()).unwrap_or(107000);
        let js_xq = if (1..=10_000_000).contains(&js_xq) { js_xq } else { 107000 };
        let js_e0_armed = js_triage && js_no_e0 == 0 && js_e0tc < js_tc;
        let js_tlo = hyperparameters.as_ref().and_then(|m| m.get("js_tlo")).and_then(|v| v.as_u64()).unwrap_or(16000);
        let js_tlo = if (1..=10_000_000).contains(&js_tlo) { js_tlo } else { 16000 };
        let js_thi = hyperparameters.as_ref().and_then(|m| m.get("js_thi")).and_then(|v| v.as_u64()).unwrap_or(5059);
        let js_thi = if (1..=10_000_000).contains(&js_thi) { js_thi } else { 5059 };
        let js_bar = hyperparameters.as_ref().and_then(|m| m.get("js_bar")).and_then(|v| v.as_u64()).unwrap_or(101941);
        let js_bar = if (1..=10_000_000).contains(&js_bar) { js_bar } else { 101941 };
        let js_tb = hyperparameters.as_ref().and_then(|m| m.get("js_tb")).and_then(|v| v.as_u64()).unwrap_or(100);
        let js_tb = if (1..=10_000).contains(&js_tb) { js_tb } else { 100 };
        let js_tx = hyperparameters.as_ref().and_then(|m| m.get("js_tx")).and_then(|v| v.as_u64()).unwrap_or(200);
        let js_tx = if (1..=100_000).contains(&js_tx) { js_tx } else { 200 };
        let js_tx = if js_triage { js_tx } else { 0 };
        let js_xs = hyperparameters.as_ref().and_then(|m| m.get("js_xs")).and_then(|v| v.as_u64()).unwrap_or(1);
        let js_xs = if (0..=1).contains(&js_xs) { js_xs } else { 1 };
        let js_xs = if js_triage { js_xs } else { 0 };
        let js_win = hyperparameters.as_ref().and_then(|m| m.get("js_win")).and_then(|v| v.as_u64()).unwrap_or(1);
        let js_win = if (0..=1).contains(&js_win) { js_win } else { 1 };
        let js_win = if js_triage { js_win } else { 0 };
        let js_wlo = hyperparameters.as_ref().and_then(|m| m.get("js_wlo")).and_then(|v| v.as_u64()).unwrap_or(2000);
        let js_wlo = if (1..=10_000_000).contains(&js_wlo) { js_wlo } else { 2000 };
        let js_whi = hyperparameters.as_ref().and_then(|m| m.get("js_whi")).and_then(|v| v.as_u64()).unwrap_or(1000);
        let js_whi = if (1..=10_000_000).contains(&js_whi) { js_whi } else { 1000 };
        let js_tw = hyperparameters.as_ref().and_then(|m| m.get("js_tw")).and_then(|v| v.as_u64()).unwrap_or(300);
        let js_tw = if (1..=100_000).contains(&js_tw) { js_tw } else { 300 };
        let mut triage = if js_triage {
            Triage::new(challenge, &best_mk, js_tc, js_tlo, js_thi, js_bar, js_tb,
                if js_e0_armed { Some((js_e0tc * 1_000_000_000, js_e0)) } else { None })?
        } else { None };
        if js_win != 0 {
            if let Some(triage) = triage.as_mut() {
                triage.window = Some((js_wlo, js_whi, js_tw));
            }
        }
        if js_h0 == 1 && js_e0_armed {
            if let Some(triage) = triage.as_mut() {
                triage.high = Some((js_hs * 1_000_000_000, js_hl, js_hq));
                if js_hk == 1 { triage.level = Some(js_hq as i128 + 1); }
            }
        }
        if js_xq > 0 {
            if let Some(triage) = triage.as_mut() {
                triage.xq = Some(js_xq);
            }
        }
        let done = std::cell::Cell::new(false);
        run_bounded(u64::MAX, &guarded, |bound| {
            done.set(job_shop_engine::solver::solve_challenge(challenge, bound, js_x, js_tx, js_xs, js_nr, js_nb, triage.as_ref())?);
            Ok(())
        });
        if done.get() { return Ok(()); }
        return greedy_floor(pre, &guarded);
    }

    let der = der.expect("der");

    if routes_to_hybrid(pre, Some(der)) {
        let hy_x = hyperparameters.as_ref().and_then(|m| m.get("hy_x")).and_then(|v| v.as_u64()).unwrap_or(100);
        let hy_x = if (1..=1000).contains(&hy_x) { hy_x } else { 100 };
        let hy_triage = hyperparameters.as_ref().and_then(|m| m.get("hy_triage")).and_then(|v| v.as_u64()).unwrap_or(1) != 0;
        let hy_tc = hyperparameters.as_ref().and_then(|m| m.get("hy_tc")).and_then(|v| v.as_u64()).unwrap_or(72);
        let hy_tc = if (1..=1000).contains(&hy_tc) { hy_tc } else { 72 };
        let hy_tlo = hyperparameters.as_ref().and_then(|m| m.get("hy_tlo")).and_then(|v| v.as_u64()).unwrap_or(8000);
        let hy_tlo = if (1..=10_000_000).contains(&hy_tlo) { hy_tlo } else { 8000 };
        let hy_thi = hyperparameters.as_ref().and_then(|m| m.get("hy_thi")).and_then(|v| v.as_u64()).unwrap_or(8000);
        let hy_thi = if (1..=10_000_000).contains(&hy_thi) { hy_thi } else { 8000 };
        let hy_bar = hyperparameters.as_ref().and_then(|m| m.get("hy_bar")).and_then(|v| v.as_u64()).unwrap_or(99193);
        let hy_bar = if (1..=10_000_000).contains(&hy_bar) { hy_bar } else { 99193 };
        let hy_ea = hyperparameters.as_ref().and_then(|m| m.get("hy_ea")).and_then(|v| v.as_u64()).unwrap_or(1);
        let hy_ea = if (0..=1).contains(&hy_ea) { hy_ea } else { 1 };
        let hy_e0 = hyperparameters.as_ref().and_then(|m| m.get("hy_e0")).and_then(|v| v.as_u64()).unwrap_or(20);
        let hy_e0 = if (1..=1000).contains(&hy_e0) { hy_e0 } else { 20 };
        let hy_et = hyperparameters.as_ref().and_then(|m| m.get("hy_et")).and_then(|v| v.as_u64()).unwrap_or(75000);
        let hy_et = if (1..=10_000_000).contains(&hy_et) { hy_et } else { 75000 };
        let hy_h0 = hyperparameters.as_ref().and_then(|m| m.get("hy_h0")).and_then(|v| v.as_u64()).unwrap_or(1);
        let hy_h0 = if (0..=1).contains(&hy_h0) { hy_h0 } else { 1 };
        let hy_hs = hyperparameters.as_ref().and_then(|m| m.get("hy_hs")).and_then(|v| v.as_u64()).unwrap_or(10);
        let hy_hs = if (1..=1000).contains(&hy_hs) { hy_hs } else { 10 };
        let hy_hl = hyperparameters.as_ref().and_then(|m| m.get("hy_hl")).and_then(|v| v.as_u64()).unwrap_or(90000);
        let hy_hl = if (0..=10_000_000).contains(&hy_hl) { hy_hl } else { 90000 };
        let hy_hq = hyperparameters.as_ref().and_then(|m| m.get("hy_hq")).and_then(|v| v.as_u64()).unwrap_or(110000);
        let hy_hq = if (1..=10_000_000).contains(&hy_hq) { hy_hq } else { 110000 };
        let mut triage = if hy_triage {
            Triage::new(challenge, &best_mk, hy_tc, hy_tlo, hy_thi, hy_bar, 100,
                if hy_ea == 1 && hy_e0 < hy_tc { Some((hy_e0 * 1_000_000_000, hy_et)) } else { None })?
        } else { None };
        if hy_h0 == 1 && hy_triage && hy_ea == 1 && hy_e0 < hy_tc {
            if let Some(triage) = triage.as_mut() {
                triage.high = Some((hy_hs * 1_000_000_000, hy_hl, hy_hq));
            }
        }
        run_bounded(u64::MAX, &guarded, |bound| hybrid_engine::solve_challenge(challenge, bound, hy_x, triage.as_ref(), hyperparameters));
        return Ok(());
    }

    let knob = |k: &str, d: u64| hyperparameters.as_ref().and_then(|m| m.get(k)).and_then(|v| v.as_u64()).unwrap_or(d);
    let fh_alt = knob("fh_alt", 1);
    let fh_alt = if fh_alt <= 1 { fh_alt } else { 1 };
    if der.chaotic_like {
        let bounded = |key: &str, default: u64, min: u64, max: u64| {
            let value = knob(key, default);
            if (min..=max).contains(&value) { value } else { default }
        };
        let fh_fs = knob("fh_fs", 690);
        let fh_fs = if (1..=4000).contains(&fh_fs) { fh_fs } else { 690 };
        let fh_hs = bounded("fh_hs", 85_000, 0, 10_000_000);
        let fh_hx = bounded("fh_hx", 250, 0, 1000);
        let fh_hu = if fh_hs > 0 && fh_hx > 0 { bounded("fh_hu", 87_300, 1, 10_000_000) } else { 87_300 };
        let fh_hq = if fh_hs > 0 && fh_hx > 0 { bounded("fh_hq", 85_000, 0, 1_000_000) } else { 0 };
        let fh_ht = if fh_hs > 0 && fh_hx > 0 { bounded("fh_ht", 1, 0, 1) } else { 0 };
        let hx = fjsp_pool::high::Hx::new(fh_hx, fh_hu, fh_hq);
        let fh_xf = bounded("fh_xf", 250, 0, 1000);
        let fh_xl = bounded("fh_xl", 82_000, 0, 10_000_000);
        let fh_xh = bounded("fh_xh", 84_500, 0, 10_000_000);
        let (fh_xl, fh_xh) = if fh_xl < fh_xh { (fh_xl, fh_xh) } else { (82_000, 84_500) };
        let fh_zl = bounded("fh_zl", 85_500, 0, 10_000_000);
        let fh_zh = bounded("fh_zh", 87_263, 0, 10_000_000);
        let (fh_zl, fh_zh) = if fh_zl < fh_zh { (fh_zl, fh_zh) } else { (85_500, 87_263) };
        let fh_zf = bounded("fh_zf", 60, 0, 1000);
        let fh_wf = bounded("fh_wf", 250, 0, 1000);
        let fh_wl = bounded("fh_wl", 82_000, 0, 10_000_000);
        let fh_wh = bounded("fh_wh", 83_000, 0, 10_000_000);
        let (fh_wl, fh_wh) = if fh_wl < fh_wh { (fh_wl, fh_wh) } else { (82_000, 83_000) };
        let fh_vf = bounded("fh_vf", 250, 0, 1000);
        let fh_vl = bounded("fh_vl", 85_000, 0, 10_000_000);
        let fh_vh = bounded("fh_vh", 85_500, 0, 10_000_000);
        let (fh_vl, fh_vh) = if fh_vl < fh_vh { (fh_vl, fh_vh) } else { (85_000, 85_500) };
        let fh_sr = knob("fh_sr", 1);
        let fh_sr = if (0..=1).contains(&fh_sr) { fh_sr } else { 1 };
        let fh_sq = knob("fh_sq", 1);
        let fh_sq = if (0..=1).contains(&fh_sq) { fh_sq == 1 } else { true };
        let fh_rd = knob("fh_rd", 3);
        let fh_rd = if (2..=24).contains(&fh_rd) { fh_rd } else { 3 };
        let fh_ne = knob("fh_ne", 1);
        let fh_ne = if fh_ne <= 6 { fh_ne as usize } else { 1 };
        let fh_tri = knob("fh_tri", 1);
        let fh_tri = if (0..=1).contains(&fh_tri) { fh_tri } else { 1 };
        let triage = if fh_tri == 1 {
            let w0 = bounded("fh_w0", 2301, 0, 100_000);
            Some((bounded("fh_tc", 400, 1, 1000), bounded("fh_bd", 80503, 1, 10_000_000),
                w0))
        } else { None };
        let triage_b = triage;
        macro_rules! high {
            (@mode, $method:ident, $alt:literal, $ht:literal, $($arg:expr),+ $(,)?) => {{
                if fh_hq > 0 {
                    fjsp_pool::high::$method::<$alt, true, true, true, $ht>($($arg),+, fh_hs, &hx)
                } else {
                    fjsp_pool::high::$method::<$alt, true, true, false, $ht>($($arg),+, fh_hs, &hx)
                }
            }};
            (@hx, $method:ident, $alt:literal, $($arg:expr),+ $(,)?) => {{
                if fh_ht == 1 {
                    high!(@mode, $method, $alt, true, $($arg),+)
                } else {
                    high!(@mode, $method, $alt, false, $($arg),+)
                }
            }};
            ($method:ident, $alt:literal, $($arg:expr),+ $(,)?) => {{
                if fh_hs == 0 {
                    fjsp_pool::high::$method::<$alt, false, false, false, false>($($arg),+, fh_hs, &hx)?
                } else {
                    let result = if fh_hx == 0 {
                        fjsp_pool::high::$method::<$alt, true, false, false, false>($($arg),+, fh_hs, &hx)
                    } else {
                        high!(@hx, $method, $alt, $($arg),+)
                    };
                    match result {
                        Ok(value) => value,
                        Err(error) => {
                            if error.downcast_ref::<fjsp_pool::high::Hs>().is_some() {
                                return Ok(());
                            }
                            return Err(error);
                        }
                    }
                }
            }};
        }
        let sota_a = if fh_alt == 1 {
            high!(solve, true, challenge, &guarded, der, pre.common_route,
                knob("fs_hi", fjsp_pool::high::FS_HI),
                knob("fh_clamp", fjsp_pool::high::FH_CLAMP) != 0,
                knob("fh_reserve", fjsp_pool::high::FH_RESERVE), fh_fs, fh_rd, fh_ne, fh_sq, triage, &best_mk,
                (fh_xf, fh_xl, fh_xh, fh_zl, fh_zh, fh_zf, fh_wf, fh_wl, fh_wh, fh_vf, fh_vl, fh_vh))
        } else {
            high!(solve, false, challenge, &guarded, der, pre.common_route,
                knob("fs_hi", fjsp_pool::high::FS_HI),
                knob("fh_clamp", fjsp_pool::high::FH_CLAMP) != 0,
                knob("fh_reserve", fjsp_pool::high::FH_RESERVE), fh_fs, fh_rd, fh_ne, fh_sq, triage, &best_mk,
                (fh_xf, fh_xl, fh_xh, fh_zl, fh_zh, fh_zf, fh_wf, fh_wl, fh_wh, fh_vf, fh_vl, fh_vh))
        };
        let fh_rs = bounded("fh_rs", 1, 0, 1);
        let fh_rb = bounded("fh_rb", 81_500, 1, 10_000_000);
        let fh_rw = bounded("fh_rw", 625, 1, 100_000);
        let fh_rf = bounded("fh_rf", 1000, 1, 4000);
        if fh_rs == 0 { return Ok(()); }

        let a_mk = best_mk.get();
        let sota = sota_a.or_else(|| if fh_sq {
            sota::sota_makespan_q(challenge)
        } else {
            sota::sota_makespan(challenge)
        })
            .ok_or_else(|| anyhow::anyhow!("SOTA baseline failed"))?;
        let quality = |mk: u32| {
            let q = (sota as f64 - mk as f64) / sota as f64;
            (q.clamp(-10.0, 10.0) * 1_000_000.0).round() as i64
        };
        let q_a = quality(a_mk);
        let gate = fh_rs == 1 && fh_rb as i64 - fh_rw as i64 <= q_a && q_a < fh_rb as i64;
        if gate {
            if fh_alt == 1 {
                high!(run_b, true, challenge, &guarded, der, pre.common_route,
                    knob("fs_hi", fjsp_pool::high::FS_HI),
                    knob("fh_clamp", fjsp_pool::high::FH_CLAMP) != 0,
                    knob("fh_reserve", fjsp_pool::high::FH_RESERVE), fh_rf, fh_rd, fh_ne, fh_sq, triage_b,
                    if fh_sr == 1 { sota_a } else { None }, &best_mk)
            } else {
                high!(run_b, false, challenge, &guarded, der, pre.common_route,
                    knob("fs_hi", fjsp_pool::high::FS_HI),
                    knob("fh_clamp", fjsp_pool::high::FH_CLAMP) != 0,
                    knob("fh_reserve", fjsp_pool::high::FH_RESERVE), fh_rf, fh_rd, fh_ne, fh_sq, triage_b,
                    if fh_sr == 1 { sota_a } else { None }, &best_mk)
            };
        }
        debug_assert!(best_mk.get() <= a_mk);
        return Ok(());
    }
    let fm_take = knob("fm_take", 300);
    let fm_take = if (1..=900).contains(&fm_take) { fm_take } else { 300 };
    macro_rules! solve_medium {
        ($alt:literal) => {{
            if knob("no_take", 0) != 1 {
                fjsp_pool::solve::<true, $alt>(challenge, &guarded, der, pre.common_route,
                    knob("fs_med", fjsp_pool::FS_MED),
                    knob("fm_clamp", fjsp_pool::FM_CLAMP) != 0,
                    knob("fm_reserve", fjsp_pool::FM_RESERVE),
                    knob("fm_pat", 0).min(usize::MAX as u64) as usize,
                    knob("fm_deep", 0).min(usize::MAX as u64) as usize,
                    knob("fm_slice", 0), fm_take, knob("fm_tdiv", 0))
            } else {
                fjsp_pool::solve::<false, $alt>(challenge, &guarded, der, pre.common_route,
                    knob("fs_med", fjsp_pool::FS_MED),
                    knob("fm_clamp", fjsp_pool::FM_CLAMP) != 0,
                    knob("fm_reserve", fjsp_pool::FM_RESERVE),
                    knob("fm_pat", 0).min(usize::MAX as u64) as usize,
                    knob("fm_deep", 0).min(usize::MAX as u64) as usize,
                    knob("fm_slice", 0), 0, 0)
            }
        }};
    }
    solve_medium!(false)
}

