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
mod job_shop_engine {
fn lower_bound(pre: &types::Pre, machines: usize) -> u64 {
    let mut load = vec![0u64; machines];
    let mut longest = 0u64;
    for &product in &pre.job_products {
        let mut total = 0u64;
        for op in &pre.product_ops[product] {
            load[op.machine] += op.pt as u64;
            total += op.pt as u64;
        }
        longest = longest.max(total);
    }
    let mut critical = 0usize;
    for m in 1..machines { if load[m] > load[critical] { critical = m; } }
    if machines == 0 { return longest; }
    let mut lb = longest.max(load[critical]);
    let mut tasks: Vec<(u64, u64, u64, usize)> = Vec::new();
    for &product in &pre.job_products {
        let ops = &pre.product_ops[product];
        let total: u64 = ops.iter().map(|o| o.pt as u64).sum();
        let mut head = 0u64;
        for op in ops {
            let p = op.pt as u64;
            if op.machine == critical { tasks.push((head, p, total - head - p, tasks.len())); }
            head += p;
        }
    }
    tasks.sort_unstable_by_key(|&(r, _, _, id)| (r, id));
    let mut ready = std::collections::BinaryHeap::new();
    let mut i = 0usize;
    let mut t = 0u64;
    while i < tasks.len() || !ready.is_empty() {
        if ready.is_empty() && i < tasks.len() { t = t.max(tasks[i].0); }
        while i < tasks.len() && tasks[i].0 <= t {
            let (_, p, q, id) = tasks[i];
            ready.push((q, std::cmp::Reverse(id), p));
            i += 1;
        }
        let Some((q, id, p)) = ready.pop() else { break };
        if i < tasks.len() && tasks[i].0 < t + p {
            let next = tasks[i].0;
            ready.push((q, id, p - (next - t)));
            t = next;
        } else {
            t += p;
            lb = lb.max(t + q);
        }
    }
    lb
}

struct BoundState<'a> {
    lb: u64,
    triage: Option<&'a super::Triage<'a>>,
}

impl<'a> BoundState<'a> {
    fn new(pre: &types::Pre, machines: usize, triage: Option<&'a super::Triage<'a>>) -> Self {
        Self { lb: lower_bound(pre, machines), triage }
    }

    fn check_triage(&self) -> anyhow::Result<()> {
        if self.triage.map_or(false, |t| t.stop()) { return Err(anyhow::Error::new(BoundReached)); }
        Ok(())
    }

    fn offer(&self, pre: &types::Pre, sol: &tig_challenges::job_scheduling::Solution) -> bool {
        let mut mk = 0u64;
        for (j, ops) in sol.job_schedule.iter().enumerate() {
            let product = pre.job_products[j];
            for (o, &(_, start)) in ops.iter().enumerate() {
                mk = mk.max(start as u64 + pre.product_ops[product][o].pt as u64);
            }
        }
        mk == self.lb
    }
}

#[derive(Debug)]
struct BoundReached;
impl std::fmt::Display for BoundReached {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { f.write_str("bound reached") }
}
impl std::error::Error for BoundReached {}
const START_ITERS: usize = 70_000;
const SEED_ITERS: usize = 140_000;
const FINAL_ITERS: usize = 70_000;
const SBP_INC_ITERS: usize = 23_333;
const DEEP_ITERS: usize = 560_000;
const DIVERSE_STARTS: usize = 3;
const SBP_NODE_BUDGET: usize = 1_200;
const NUM_RESTARTS: usize = 150;
const BASELINE_TRIES: usize = 20;
const REFINE_TRIES: usize = 20;
const SBP_SEED_CYCLES: [usize; 2] = [4, 10];
const SBP_INC_ROUNDS: usize = 4;

mod types {
pub const NONE_USIZE: usize = usize::MAX;
pub const NONE_U32: u32 = u32::MAX;

pub const FLEX_FACTOR: f64 = 2.2;

#[derive(Clone, Copy)]
pub struct OpInfo {
    pub machine: usize,
    pub pt: u32,
    pub bn_avg: f64,
}

pub struct Pre {
    pub job_products: Vec<usize>,
    pub job_ops_len: Vec<usize>,
    pub product_ops: Vec<Vec<OpInfo>>,
    pub product_suf_min: Vec<Vec<u32>>,
    pub product_suf_bn: Vec<Vec<f64>>,
    pub product_next_min: Vec<Vec<u32>>,
    pub product_next_flag: Vec<Vec<f64>>,
    pub machine_load: Vec<f64>,
    pub avg_machine_load: f64,
    pub avg_op_min: f64,
    pub time_scale: f64,
    pub max_ops: usize,
    pub max_job_work: f64,
    pub max_job_bn: f64,
    pub reg_n: f64,
    pub flow_w: f64,
    pub job_flow_pref: Vec<f64>,
    pub jobshopness: f64,
    pub bn_focus: f64,
    pub load_cv: f64,
    pub slack_base: f64,
    pub total_ops: usize,
}

#[derive(Clone, Copy)]
pub struct Cand {
    pub job: usize,
    pub machine: usize,
    pub pt: u32,
    pub score: f64,
}

#[derive(Clone, Copy)]
pub enum GreedyRule {
    MostWork,
    MostOps,
    EarliestEnd,
    ShortestProc,
    LongestProc,
}

#[derive(Clone)]
pub struct DisjSchedule {
    pub n: usize,
    pub num_jobs: usize,
    pub num_machines: usize,
    pub job_offsets: Vec<usize>,
    pub job_succ: Vec<usize>,
    pub indeg_job: Vec<u16>,
    pub indeg_job_plus1: Vec<u16>,
    pub node_machine: Vec<usize>,
    pub node_pt: Vec<u32>,
    pub node_job: Vec<usize>,
    pub node_op: Vec<usize>,
    pub machine_seq: Vec<Vec<usize>>,
}

#[derive(Clone, Copy)]
pub struct NodeRec {
    pub pt: u32,
    pub job_succ: u32,
    pub machine_succ: u32,
    pub indeg: u32,
    pub best_pred: u32,
    pub machine_pred: u32,
}

pub struct EvalBuf {
    pub indeg: Vec<u16>,
    pub start: Vec<u32>,
    pub best_pred: Vec<usize>,
    pub machine_succ: Vec<usize>,
    pub stack: Vec<usize>,
    pub nd: Vec<NodeRec>,
}

impl EvalBuf {
    pub fn new(n: usize) -> Self {
        let empty = NodeRec { pt: 0, job_succ: NONE_U32, machine_succ: NONE_U32, indeg: 0, best_pred: NONE_U32, machine_pred: NONE_U32 };
        Self {
            indeg: vec![0u16; n + 1],
            start: vec![0u32; n + 1],
            best_pred: vec![NONE_USIZE; n + 1],
            machine_succ: vec![NONE_USIZE; n],
            stack: vec![0usize; n],
            nd: vec![empty; n + 1],
        }
    }
}

}
mod infra_shared {
use anyhow::{anyhow, Result};
use rand::{rngs::SmallRng, Rng, SeedableRng};
use tig_challenges::job_scheduling::*;
use super::types::*;

pub fn run_simple_greedy_baseline(challenge: &Challenge, pre: &Pre) -> Result<(Solution, u32)> {
    let job_total_work: Vec<f64> = pre.job_products.iter()
        .map(|&p| pre.product_ops[p].iter().map(|op| op.pt as f64).sum())
        .collect();
    let rules = [GreedyRule::MostWork, GreedyRule::MostOps, GreedyRule::EarliestEnd, GreedyRule::ShortestProc, GreedyRule::LongestProc];
    let mut best_mk = u32::MAX;
    let mut best_sol: Option<Solution> = None;
    for rule in rules {
        let (sol, mk) = run_greedy_rule(challenge, pre, &job_total_work, rule, None)?;
        if mk < best_mk { best_mk = mk; best_sol = Some(sol); }
    }
    let mut rng = SmallRng::from_seed(challenge.seed);
    for _ in 0..super::BASELINE_TRIES {
        let seed = rng.gen::<u64>();
        let rule = rules[rng.gen_range(0..rules.len())];
        let random_top_k = rng.gen_range(2..=5);
        let mut local_rng = SmallRng::seed_from_u64(seed);
        let (sol, mk) = run_greedy_rule(challenge, pre, &job_total_work, rule, Some((random_top_k, &mut local_rng)))?;
        if mk < best_mk { best_mk = mk; best_sol = Some(sol); }
    }
    Ok((best_sol.ok_or_else(|| anyhow!("No greedy solution"))?, best_mk))
}

#[derive(Clone, Copy)]
struct GCandidate { job: usize, priority: f64, end: u32, pt: u32 }

#[inline(always)]
fn greedy_priority(rule: GreedyRule, work_left: f64, ops_left: usize, pt: u32) -> f64 {
    match rule {
        GreedyRule::MostWork => work_left,
        GreedyRule::MostOps => ops_left as f64,
        GreedyRule::EarliestEnd => 0.0,
        GreedyRule::ShortestProc => -(pt as f64),
        GreedyRule::LongestProc => pt as f64,
    }
}

pub fn run_greedy_rule(
    challenge: &Challenge, pre: &Pre, job_total_work: &[f64],
    rule: GreedyRule, mut random_top_k: Option<(usize, &mut SmallRng)>,
) -> Result<(Solution, u32)> {
    let num_jobs = challenge.num_jobs;
    let num_machines = challenge.num_machines;
    let mut job_next_op = vec![0usize; num_jobs];
    let mut job_ready = vec![0u32; num_jobs];
    let mut machine_avail = vec![0u32; num_machines];
    let mut job_schedule: Vec<Vec<(usize, u32)>> = pre.job_ops_len.iter().map(|&len| Vec::with_capacity(len)).collect();
    let mut job_work_left = job_total_work.to_vec();
    let mut remaining = pre.total_ops;
    let mut time = 0u32;
    let eps = 1e-9;
    let mut available_machines: Vec<usize> = Vec::with_capacity(num_machines);
    let mut candidates: Vec<GCandidate> = Vec::with_capacity(num_jobs);

    while remaining > 0 {
        available_machines.clear();
        for m in 0..num_machines {
            if machine_avail[m] <= time { available_machines.push(m); }
        }
        if let Some((_, ref mut rng)) = random_top_k { use rand::seq::SliceRandom; available_machines.shuffle(*rng); }

        for &m in &available_machines {
            candidates.clear();
            let mut best: Option<GCandidate> = None;
            for j in 0..num_jobs {
                if job_next_op[j] >= pre.job_ops_len[j] || job_ready[j] > time { continue; }
                let op = pre.product_ops[pre.job_products[j]][job_next_op[j]];
                if op.machine != m { continue; }
                let end = time.max(machine_avail[m]) + op.pt;
                let priority = greedy_priority(rule, job_work_left[j], pre.job_ops_len[j] - job_next_op[j], op.pt);
                let cand = GCandidate { job: j, priority, end, pt: op.pt };
                if random_top_k.is_some() {
                    candidates.push(cand);
                } else {
                    let better = match best {
                        Some(b) => {
                            if (cand.priority - b.priority).abs() > eps { cand.priority > b.priority }
                            else if cand.end != b.end { cand.end < b.end }
                            else if cand.pt != b.pt { cand.pt < b.pt }
                            else { cand.job < b.job }
                        }
                        None => true,
                    };
                    if better { best = Some(cand); }
                }
            }
            let chosen = if let Some((top_k, ref mut rng)) = random_top_k {
                if candidates.is_empty() { continue; }
                candidates.sort_by(|a, b| {
                    if (b.priority - a.priority).abs() > eps { b.priority.partial_cmp(&a.priority).unwrap() }
                    else if a.end != b.end { a.end.cmp(&b.end) }
                    else if a.pt != b.pt { a.pt.cmp(&b.pt) }
                    else { a.job.cmp(&b.job) }
                });
                let top = candidates.len().min(top_k);
                candidates[rng.gen_range(0..top)]
            } else {
                let Some(best) = best else { continue };
                best
            };
            let j = chosen.job;
            let st = time.max(machine_avail[m]);
            let end = st + chosen.pt;
            job_schedule[j].push((m, st));
            job_next_op[j] += 1;
            job_ready[j] = end;
            machine_avail[m] = end;
            job_work_left[j] -= chosen.pt as f64;
            if job_work_left[j] < 0.0 { job_work_left[j] = 0.0; }
            remaining -= 1;
        }

        if remaining == 0 { break; }
        let mut next = u32::MAX;
        for &t in &machine_avail { if t > time && t < next { next = t; } }
        for j in 0..num_jobs { if job_next_op[j] < pre.job_ops_len[j] && job_ready[j] > time && job_ready[j] < next { next = job_ready[j]; } }
        if next == u32::MAX { return Err(anyhow!("Greedy baseline stuck")); }
        time = next;
    }
    let mk = job_ready.iter().copied().max().unwrap_or(0);
    Ok((Solution { job_schedule }, mk))
}

pub fn build_disj_from_solution(pre: &Pre, challenge: &Challenge, sol: &Solution) -> Result<DisjSchedule> {
    let num_jobs = challenge.num_jobs;
    let num_machines = challenge.num_machines;
    let mut job_offsets = vec![0usize; num_jobs + 1];
    for j in 0..num_jobs { job_offsets[j + 1] = job_offsets[j] + pre.job_ops_len[j]; }
    let n = job_offsets[num_jobs];
    if n == 0 { return Err(anyhow!("No operations")); }
    let mut node_machine = vec![0usize; n];
    let mut node_pt = vec![0u32; n];
    let mut node_job = vec![0usize; n];
    let mut node_op = vec![0usize; n];
    let mut per_machine: Vec<Vec<(u32, usize)>> = vec![Vec::new(); num_machines];
    for job in 0..num_jobs {
        let expected = pre.job_ops_len[job];
        if sol.job_schedule[job].len() != expected { return Err(anyhow!("Invalid solution: job {} ops len mismatch", job)); }
        let product = pre.job_products[job];
        for op_idx in 0..expected {
            let id = job_offsets[job] + op_idx;
            let (m, st) = sol.job_schedule[job][op_idx];
            let op = pre.product_ops[product][op_idx];
            if m != op.machine || m >= num_machines { return Err(anyhow!("Invalid solution: machine mismatch")); }
            node_machine[id] = m;
            node_pt[id] = op.pt;
            node_job[id] = job;
            node_op[id] = op_idx;
            per_machine[m].push((st, id));
        }
    }
    let mut machine_seq: Vec<Vec<usize>> = Vec::with_capacity(num_machines);
    for m in 0..num_machines {
        per_machine[m].sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        machine_seq.push(per_machine[m].iter().map(|&(_, id)| id).collect());
    }
    let mut job_succ = vec![NONE_USIZE; n];
    let mut indeg_job = vec![0u16; n];
    for job in 0..num_jobs {
        let len = pre.job_ops_len[job];
        let base = job_offsets[job];
        for k in 0..len { let id = base + k; if k + 1 < len { job_succ[id] = id + 1; indeg_job[id + 1] = indeg_job[id + 1].saturating_add(1); } }
    }
    let mut indeg_job_plus1 = indeg_job.clone();
    for d in indeg_job_plus1.iter_mut() { *d += 1; }
    Ok(DisjSchedule { n, num_jobs, num_machines, job_offsets, job_succ, indeg_job, indeg_job_plus1, node_machine, node_pt, node_job, node_op, machine_seq })
}

fn prepare_eval(ds: &DisjSchedule, buf: &mut EvalBuf) {
    buf.indeg[..ds.n].copy_from_slice(&ds.indeg_job_plus1);
    buf.start.fill(0);
    for seq in &ds.machine_seq {
        if seq.is_empty() { continue; }
        buf.indeg[seq[0]] -= 1;
        let mut prev = seq[0];
        for &v in &seq[1..] {
            buf.machine_succ[prev] = v;
            prev = v;
        }
        buf.machine_succ[prev] = NONE_USIZE;
    }
}


pub fn eval_disj(ds: &DisjSchedule, buf: &mut EvalBuf) -> Option<(u32, usize)> {
    let n = ds.n;
    prepare_eval(ds, buf);
    let mut sl = 0usize;
    for j in 0..ds.num_jobs {
        let h = ds.job_offsets[j];
        if h < ds.job_offsets[j + 1] && buf.indeg[h] == 0 {
            buf.best_pred[h] = NONE_USIZE;
            buf.stack[sl] = h;
            sl += 1;
        }
    }
    let mut processed = 0usize;
    let mut mk = 0u32;
    let mut mk_node = 0usize;
    unsafe {
        let start = buf.start.as_mut_ptr();
        let indeg = buf.indeg.as_mut_ptr();
        let stack = buf.stack.as_mut_ptr();
        let bp = buf.best_pred.as_mut_ptr();
        let msucc = buf.machine_succ.as_ptr();
        let jsucc = ds.job_succ.as_ptr();
        let pt = ds.node_pt.as_ptr();
        while sl > 0 {
            sl -= 1;
            let u = *stack.add(sl);
            processed += 1;
            let end_u = (*start.add(u)).saturating_add(*pt.add(u));
            let up = end_u > mk;
            mk_node = if up { u } else { mk_node };
            mk = mk.max(end_u);
            for s in [(*jsucc.add(u)).min(n), (*msucc.add(u)).min(n)] {
                let t = *start.add(s) < end_u;
                *start.add(s) = (*start.add(s)).max(end_u);
                *bp.add(s) = if t { u } else { *bp.add(s) };
                let d = (*indeg.add(s)).wrapping_sub(1);
                *indeg.add(s) = d;
                *stack.add(sl) = s;
                sl += (d == 0) as usize;
                *indeg.add(n) = u16::MAX;
            }
        }
    }
    if processed != n { return None; }
    Some((mk, mk_node))
}

pub fn disj_to_solution(pre: &Pre, ds: &DisjSchedule, start: &[u32]) -> Solution {
    let num_jobs = ds.num_jobs;
    let mut job_schedule: Vec<Vec<(usize, u32)>> = Vec::with_capacity(num_jobs);
    for j in 0..num_jobs {
        let len = pre.job_ops_len[j];
        let base = ds.job_offsets[j];
        let mut v = Vec::with_capacity(len);
        for k in 0..len { let id = base + k; v.push((ds.node_machine[id], start[id])); }
        job_schedule.push(v);
    }
    Solution { job_schedule }
}





pub fn job_bias_from_solution(pre: &Pre, sol: &Solution) -> Vec<f64> {
    let num_jobs = pre.job_ops_len.len();
    let mut completion = vec![0u32; num_jobs];
    let mut makespan = 0u32;
    for job in 0..num_jobs {
        let product = pre.job_products[job];
        let mut end_j = 0u32;
        for (op_idx, &(_, st)) in sol.job_schedule[job].iter().enumerate() {
            end_j = end_j.max(st.saturating_add(pre.product_ops[product][op_idx].pt));
        }
        completion[job] = end_j;
        makespan = makespan.max(end_j);
    }
    let denom = (makespan as f64).max(1.0);
    let exp = 3.0 + 0.6 * pre.jobshopness;
    completion.into_iter().map(|c| ((c as f64) / denom).powf(exp).clamp(0.0, 1.0)).collect()
}

pub fn machine_penalty_from_solution(pre: &Pre, sol: &Solution, num_machines: usize) -> Vec<f64> {
    let num_jobs = pre.job_ops_len.len();
    let mut m_end = vec![0u32; num_machines];
    let mut m_sum = vec![0u64; num_machines];
    let mut makespan = 0u32;
    for job in 0..num_jobs {
        let product = pre.job_products[job];
        for (op_idx, &(m, st)) in sol.job_schedule[job].iter().enumerate() {
            let pt = pre.product_ops[product][op_idx].pt;
            let end = st.saturating_add(pt);
            if end > m_end[m] { m_end[m] = end; }
            m_sum[m] = m_sum[m].saturating_add(pt as u64);
            makespan = makespan.max(end);
        }
    }
    let mk = (makespan as f64).max(1.0);
    let total: u64 = m_sum.iter().copied().sum();
    let avg = ((total as f64) / (num_machines as f64).max(1.0)).max(1.0);
    let w_load = if pre.jobshopness > 0.45 { (0.20 + 0.12 * pre.jobshopness).clamp(0.18, 0.58) } else { 0.0 };
    let w_end = 1.0 - w_load;
    let exp = 2.0 + 0.55 * pre.jobshopness;
    let mut mp = vec![0.0f64; num_machines];
    for m in 0..num_machines {
        let endn = (m_end[m] as f64 / mk).clamp(0.0, 1.0);
        let loadr = ((m_sum[m] as f64) / avg).max(0.0);
        let loadn = (loadr / (loadr + 1.0)).clamp(0.0, 1.0);
        let mix = (w_end * endn + w_load * loadn).clamp(0.0, 1.0);
        mp[m] = mix.powf(exp).clamp(0.0, 1.0);
    }
    mp
}

pub fn push_top_solutions(top: &mut Vec<(Solution, u32)>, sol: &Solution, mk: u32, cap: usize) {
    let pos = top.binary_search_by_key(&mk, |(_, m)| *m).unwrap_or_else(|e| e);
    top.insert(pos, (sol.clone(), mk));
    if top.len() > cap { top.truncate(cap); }
}

#[inline]
pub fn push_top_k(top: &mut Vec<Cand>, c: Cand, k: usize) {
    if k == 0 { return; }
    let mut pos = top.len();
    while pos > 0 && top[pos - 1].score < c.score { pos -= 1; }
    if pos >= k { return; }
    top.insert(pos, c);
    if top.len() > k { top.pop(); }
}
}
mod preprocess {
use anyhow::{anyhow, Result};
use tig_challenges::job_scheduling::*;
use super::types::*;

fn flow_makespan(seq: &[usize], pt: &[Vec<u32>], comp: &mut [u32]) -> u32 {
    comp.fill(0);
    for &j in seq {
        let row = &pt[j];
        if row.is_empty() { continue; }
        comp[0] = comp[0].saturating_add(row[0]);
        for k in 1..row.len() {
            comp[k] = comp[k].max(comp[k - 1]).saturating_add(row[k]);
        }
    }
    *comp.last().unwrap_or(&0)
}

pub fn build_pre(challenge: &Challenge) -> Result<Pre> {
    let num_jobs = challenge.num_jobs;
    let num_machines = challenge.num_machines;

    let mut job_products = Vec::with_capacity(num_jobs);
    for (p, &cnt) in challenge.jobs_per_product.iter().enumerate() {
        for _ in 0..cnt { job_products.push(p); }
    }
    if job_products.len() != num_jobs {
        return Err(anyhow!("jobs_per_product sum mismatch"));
    }
    let num_products = challenge.product_processing_times.len();

    let mut product_ops: Vec<Vec<OpInfo>> = Vec::with_capacity(num_products);
    let mut machine_load = vec![0.0f64; num_machines];
    let mut total_ops: usize = 0;
    let mut total_work: f64 = 0.0;
    let mut max_ops: usize = 1;
    let mut max_job_work: f64 = 1.0;

    for (p, ops) in challenge.product_processing_times.iter().enumerate() {
        max_ops = max_ops.max(ops.len());
        let mut ops_info: Vec<OpInfo> = Vec::with_capacity(ops.len());
        let mut sum_pt: u64 = 0;
        let mut sum_pt_f: f64 = 0.0;
        for op in ops {
            if op.len() != 1 {
                return Err(anyhow!("expected exactly one eligible machine per operation"));
            }
            let (&m, &pt) = op.iter().next().unwrap();
            if m >= num_machines {
                return Err(anyhow!("machine id out of range"));
            }
            sum_pt += pt as u64;
            sum_pt_f += pt as f64;
            ops_info.push(OpInfo { machine: m, pt, bn_avg: 0.0 });
        }
        max_job_work = max_job_work.max(sum_pt_f);
        let cnt_f = challenge.jobs_per_product[p] as f64;
        total_ops += ops_info.len() * challenge.jobs_per_product[p];
        total_work += (sum_pt as f64) * cnt_f;
        for oi in &ops_info {
            machine_load[oi.machine] += (oi.pt as f64) * cnt_f;
        }
        product_ops.push(ops_info);
    }

    let job_ops_len: Vec<usize> = job_products.iter().map(|&p| product_ops[p].len()).collect();
    let avg_machine_load = (total_work / (num_machines as f64).max(1.0)).max(1.0);
    let avg_op_min = (total_work / (total_ops as f64).max(1.0)).max(1.0);
    let reg_n = (avg_op_min * 2.6 / avg_op_min.max(1.0)).clamp(0.0, 6.0);

    let load_cv = {
        let mean = avg_machine_load.max(1e-9);
        let mut var = 0.0f64;
        for &x in &machine_load {
            let d = (x / mean) - 1.0;
            var += d * d;
        }
        (var / (num_machines as f64)).sqrt().clamp(0.0, 2.5)
    };

    let mut flow_sum = 0.0f64;
    let mut flow_cnt = 0usize;
    let mut counts = vec![0u32; num_machines];
    for op_idx in 0..max_ops {
        counts.fill(0);
        let mut tot = 0u32;
        for p in 0..num_products {
            if op_idx >= product_ops[p].len() { continue; }
            let w = challenge.jobs_per_product[p] as u32;
            if w == 0 { continue; }
            let bm = product_ops[p][op_idx].machine;
            counts[bm] = counts[bm].saturating_add(w);
            tot = tot.saturating_add(w);
        }
        if tot > 0 {
            let mx = counts.iter().copied().max().unwrap_or(0);
            flow_sum += (mx as f64) / (tot as f64);
            flow_cnt += 1;
        }
    }
    let flow_like = if flow_cnt > 0 { (flow_sum / (flow_cnt as f64)).clamp(0.0, 1.0) } else { 0.5 };
    let jobshopness = (1.0 - flow_like).clamp(0.0, 1.0);

    let mut machine_weight = vec![1.0f64; num_machines];
    {
        let mean = avg_machine_load.max(1e-9);
        let exp = (1.10 + 0.35 * load_cv + 0.20 * jobshopness).clamp(1.05, 1.70);
        for m in 0..num_machines {
            let r = (machine_load[m] / mean).max(0.05);
            machine_weight[m] = r.powf(exp).clamp(0.55, 3.75);
        }
    }

    let bn_focus = (2.6 * (1.0 + 0.55 * load_cv) * (0.85 + 0.55 * jobshopness)).clamp(0.6, 3.4);

    let mut product_suf_min: Vec<Vec<u32>> = Vec::with_capacity(product_ops.len());
    let mut product_suf_bn: Vec<Vec<f64>> = Vec::with_capacity(product_ops.len());
    let mut product_next_min: Vec<Vec<u32>> = Vec::with_capacity(product_ops.len());
    let mut product_next_flag: Vec<Vec<f64>> = Vec::with_capacity(product_ops.len());
    let mut max_job_bn: f64 = 1e-9;
    for ops in product_ops.iter_mut() {
        let n = ops.len();
        let mut suf_m = vec![0u32; n + 1];
        let mut suf_bn = vec![0.0f64; n + 1];
        let mut nxt_m = vec![0u32; n + 1];
        let mut nxt_flag = vec![0.0f64; n + 1];
        for i in (0..n).rev() {
            let oi = &mut ops[i];
            oi.bn_avg = (oi.pt as f64) * machine_weight[oi.machine];
            suf_m[i] = suf_m[i + 1].saturating_add(oi.pt);
            suf_bn[i] = suf_bn[i + 1] + oi.bn_avg;
            if i + 1 < n {
                nxt_m[i] = ops[i + 1].pt;
                nxt_flag[i] = 1.0;
            }
        }
        max_job_bn = max_job_bn.max(suf_bn[0]);
        product_suf_min.push(suf_m);
        product_suf_bn.push(suf_bn);
        product_next_min.push(nxt_m);
        product_next_flag.push(nxt_flag);
    }

    let time_scale = (avg_machine_load * (2.65 + 0.15 * load_cv + 0.10 * jobshopness)).max(1.0);

    let mut job_flow_pref = vec![0.0f64; num_jobs];
    let use_flow_pref = flow_like > 0.82 && jobshopness < 0.38 && max_ops >= 2;
    if use_flow_pref {
        let m = max_ops.max(1);
        let mut job_pt: Vec<Vec<u32>> = Vec::with_capacity(num_jobs);
        for j in 0..num_jobs {
            let ops = &product_ops[job_products[j]];
            let mut v = vec![0u32; m];
            for s in 0..m.min(ops.len()) { v[s] = ops[s].pt; }
            job_pt.push(v);
        }
        let mut jobs2: Vec<usize> = (0..num_jobs).collect();
        jobs2.sort_unstable_by(|&a, &b| {
            let sa: u32 = job_pt[a].iter().copied().sum();
            let sb: u32 = job_pt[b].iter().copied().sum();
            sb.cmp(&sa).then_with(|| a.cmp(&b))
        });
        let mut perm: Vec<usize> = Vec::with_capacity(num_jobs);
        let mut comp = vec![0u32; m];
        let mut tmp: Vec<usize> = Vec::with_capacity(num_jobs);
        for &j in &jobs2 {
            if perm.is_empty() { perm.push(j); continue; }
            let mut best_mk = u32::MAX;
            let mut best_pos = 0usize;
            for pos in 0..=perm.len() {
                tmp.clear();
                tmp.extend_from_slice(&perm[..pos]);
                tmp.push(j);
                tmp.extend_from_slice(&perm[pos..]);
                let mk = flow_makespan(&tmp, &job_pt, &mut comp);
                if mk < best_mk { best_mk = mk; best_pos = pos; }
            }
            perm.insert(best_pos, j);
        }
        let n1 = (num_jobs.saturating_sub(1)) as f64;
        for (pos, &j) in perm.iter().enumerate() {
            job_flow_pref[j] = if n1 > 0.0 { 1.0 - (pos as f64) / n1 } else { 1.0 };
        }
    }
    let flow_w = if use_flow_pref {
        let t = ((flow_like - 0.82) / 0.18).clamp(0.0, 1.0);
        (0.10 + 0.26 * t).clamp(0.10, 0.36)
    } else {
        0.0
    };
    let slack_base = (0.04 + 0.14 * jobshopness).clamp(0.03, 0.22);

    Ok(Pre {
        job_products,
        job_ops_len,
        product_ops,
        product_suf_min,
        product_suf_bn,
        product_next_min,
        product_next_flag,
        machine_load,
        avg_machine_load,
        avg_op_min,
        time_scale,
        max_ops: max_ops.max(1),
        max_job_work: max_job_work.max(1.0),
        max_job_bn: max_job_bn.max(1e-9),
        reg_n,
        flow_w,
        job_flow_pref,
        jobshopness,
        bn_focus,
        load_cv,
        slack_base,
        total_ops,
    })
}
}
mod job_shop {
use anyhow::{anyhow, Result};
use rand::{rngs::SmallRng, Rng, SeedableRng};
use tig_challenges::job_scheduling::*;
use super::types::*;
use super::infra_shared::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Rule {
    Adaptive, BnHeavy, EndTight, CriticalPath, MostWork, EarlyEnd, Regret, ShortestProc,
}

const RULES: [Rule; 8] = [Rule::Adaptive, Rule::BnHeavy, Rule::EndTight, Rule::CriticalPath, Rule::MostWork, Rule::EarlyEnd, Rule::Regret, Rule::ShortestProc];

#[inline]
fn rule_idx(r: Rule) -> usize {
    match r { Rule::Adaptive => 0, Rule::BnHeavy => 1, Rule::EndTight => 2, Rule::CriticalPath => 3, Rule::MostWork => 4, Rule::EarlyEnd => 5, Rule::Regret => 6, Rule::ShortestProc => 7 }
}

struct CandCtx {
    job: usize,
    product: usize,
    op_idx: usize,
    ops_rem: usize,
    pt: u32,
    time: u32,
    target_mk: Option<u32>,
    end: u32,
    progress: f64,
    job_bias: f64,
    machine_penalty: f64,
    dynamic_load: f64,
    jitter: f64,
}

#[inline]
fn slack_urgency(pre: &Pre, target_mk: Option<u32>, time: u32, product: usize, op_idx: usize) -> f64 {
    let Some(tgt) = target_mk else { return 0.0 };
    let lb = (time as u64).saturating_add(pre.product_suf_min[product][op_idx] as u64);
    let slack = (tgt as i64) - (lb as i64);
    let scale = (0.70 * pre.avg_op_min).max(1.0);
    let pos = (slack.max(0) as f64) / scale;
    let neg = ((-slack).max(0) as f64) / scale;
    (1.0 / (1.0 + pos)).clamp(0.0, 1.0) + (0.35 * neg).min(3.0)
}

#[inline(always)]
fn progress_phase(progress: f64) -> u8 {
    if progress < 0.34 { 0 } else if progress < 0.72 { 1 } else { 2 }
}

#[inline(always)]
fn rem_min_n(pre: &Pre, c: &CandCtx) -> f64 {
    (pre.product_suf_min[c.product][c.op_idx] as f64) / pre.avg_machine_load.max(1.0)
}

#[inline(always)]
fn rem_avg_n(pre: &Pre, c: &CandCtx) -> f64 {
    (pre.product_suf_min[c.product][c.op_idx] as f64) / pre.max_job_work.max(1e-9)
}

#[inline(always)]
fn ops_n(pre: &Pre, c: &CandCtx) -> f64 {
    (c.ops_rem as f64) / (pre.max_ops as f64).max(1.0)
}

#[inline(always)]
fn end_n(pre: &Pre, c: &CandCtx) -> f64 {
    (c.end as f64) / pre.time_scale.max(1.0)
}

#[inline(always)]
fn proc_n(pre: &Pre, c: &CandCtx) -> f64 {
    (c.pt as f64) / pre.avg_op_min.max(1.0)
}

#[inline(always)]
fn density_n(pre: &Pre, c: &CandCtx) -> f64 {
    let rem_min = pre.product_suf_min[c.product][c.op_idx] as f64;
    ((rem_min / (c.ops_rem as f64).max(1.0)) / pre.avg_op_min.max(1.0)).clamp(0.0, 4.0)
}

#[inline(always)]
fn next_term_raw(pre: &Pre, c: &CandCtx) -> f64 {
    let next_min_n = (pre.product_next_min[c.product][c.op_idx] as f64) / pre.avg_machine_load.max(1.0);
    0.55 * next_min_n + 0.45 * pre.product_next_flag[c.product][c.op_idx]
}

#[inline(always)]
fn flow_term(pre: &Pre, c: &CandCtx, gain: f64) -> f64 {
    pre.flow_w * pre.job_flow_pref[c.job] * gain
}

#[inline(always)]
fn early_gain(progress: f64) -> f64 {
    0.65 + 0.70 * (1.0 - progress)
}

#[inline(always)]
fn next_w_base(progress: f64) -> f64 {
    0.12 + progress * progress * 0.28
}

#[inline]
fn score_critical_path(pre: &Pre, c: &CandCtx) -> f64 {
    let slack_u = slack_urgency(pre, c.target_mk, c.time, c.product, c.op_idx);
    let slack_w = pre.slack_base * (0.25 + 0.75 * c.progress);
    let slack_reg_boost = 1.0 + 0.40 * pre.reg_n * c.progress;
    let next_term = next_w_base(c.progress) * 0.30 * next_term_raw(pre, c);
    let slack_term = slack_w * slack_u * slack_reg_boost;
    1.03 * rem_min_n(pre, c) + 0.10 * ops_n(pre, c) + 0.24 + 0.20 * FLEX_FACTOR + next_term + 0.10 * slack_term
        - 0.70 * end_n(pre, c) + 0.45 * c.job_bias + flow_term(pre, c, early_gain(c.progress)) + c.jitter
}

#[inline]
fn score_most_work(pre: &Pre, c: &CandCtx) -> f64 {
    let next_term = next_w_base(c.progress) * 0.25 * next_term_raw(pre, c);
    1.00 * rem_avg_n(pre, c) + 0.12 * ops_n(pre, c) + 0.18 + 0.15 * FLEX_FACTOR + next_term
        - 0.62 * end_n(pre, c) + 0.45 * c.job_bias + flow_term(pre, c, early_gain(c.progress)) + c.jitter
}

#[inline]
fn score_early_end(pre: &Pre, c: &CandCtx) -> f64 {
    let next_term = next_w_base(c.progress) * 0.20 * next_term_raw(pre, c);
    1.00 + 0.28 * rem_min_n(pre, c) + 0.22 + next_term
        - 0.55 * end_n(pre, c) + 0.35 * c.job_bias + flow_term(pre, c, early_gain(c.progress)) + c.jitter
}

#[inline]
fn score_shortest_proc(pre: &Pre, c: &CandCtx) -> f64 {
    let next_term = next_w_base(c.progress) * 0.20 * next_term_raw(pre, c);
    -1.00 * proc_n(pre, c) + 0.25 * rem_min_n(pre, c) + 0.12 + next_term
        - 0.20 * end_n(pre, c) + 0.25 * c.job_bias + flow_term(pre, c, early_gain(c.progress)) + c.jitter
}

#[inline]
fn score_regret(pre: &Pre, c: &CandCtx) -> f64 {
    let next_term = next_w_base(c.progress) * 0.25 * next_term_raw(pre, c);
    1.05 * pre.reg_n + 0.55 * rem_min_n(pre, c) + 0.22 + next_term
        - 0.68 * end_n(pre, c) + 0.35 * c.job_bias + flow_term(pre, c, early_gain(c.progress)) + c.jitter
}

#[inline]
fn score_end_tight(pre: &Pre, c: &CandCtx) -> f64 {
    let js = pre.jobshopness;
    let mpen = c.machine_penalty.clamp(0.0, 1.0);
    let phase = progress_phase(c.progress);
    let (cp_w, phase_reg_w, next_w, end_w, flow_gain, slack_w, proc_w, flex_w, scarcity_w, mpen_w) = match phase {
        0 => (1.00 + 0.18 * js, 0.32 + 0.28 * js, 0.17 * (0.80 + 0.40 * js), 0.92, 1.24, 0.0, 0.18, 0.24 * FLEX_FACTOR, 0.14, 0.08 * FLEX_FACTOR),
        1 => (1.15 + 0.30 * js, 0.50 + 0.40 * js, 0.24 * (0.90 + 0.50 * js), 1.18, 0.96, pre.slack_base * (0.40 + 0.30 * js), 0.20, 0.30 * FLEX_FACTOR, 0.18, 0.10 * FLEX_FACTOR),
        _ => (1.30 + 0.32 * js, 0.72 + 0.42 * js, 0.18 * (0.70 + 0.45 * js), 1.58, 0.72, pre.slack_base * (0.92 + 0.34 * js), 0.24, 0.34 * FLEX_FACTOR, 0.20, 0.12 * FLEX_FACTOR),
    };
    let slack_term = if slack_w > 0.0 {
        let slack_u = slack_urgency(pre, c.target_mk, c.time, c.product, c.op_idx);
        let reg_boost = if phase == 2 { 0.50 } else { 0.30 };
        slack_w * slack_u * (1.0 + reg_boost * pre.reg_n)
    } else { 0.0 };
    let next_term = next_w * next_term_raw(pre, c);
    cp_w * rem_min_n(pre, c) + 0.12 * rem_avg_n(pre, c) + 0.08 * ops_n(pre, c) + scarcity_w + flex_w
        + (phase_reg_w * FLEX_FACTOR) * pre.reg_n + next_term + slack_term
        - end_w * end_n(pre, c) - proc_w * proc_n(pre, c) - mpen_w * mpen
        + 0.55 * c.job_bias + flow_term(pre, c, flow_gain) + c.jitter
}

#[inline]
fn score_bn_heavy(pre: &Pre, c: &CandCtx) -> f64 {
    let js = pre.jobshopness;
    let bn_n = pre.product_suf_bn[c.product][c.op_idx] / pre.max_job_bn.max(1e-9);
    let load_n = c.dynamic_load / pre.avg_machine_load.max(1e-9);
    let mpen = c.machine_penalty.clamp(0.0, 1.0);
    let phase = progress_phase(c.progress);
    let (bn_w, end_w, phase_reg_w, load_w, density_w, next_w, flow_gain, slack_w, proc_w, mpen_w, scarcity_w) = match phase {
        0 => ((0.44 + 0.26 * js) * pre.bn_focus, 0.58, 0.28 + 0.18 * js, (0.65 + 0.18 * js) * FLEX_FACTOR, 0.12, 0.16 * (0.70 + 0.50 * js), 1.26, 0.0, 0.16, (0.08 + 0.16 * js) * FLEX_FACTOR * 0.95, 0.16),
        1 => ((0.88 + 0.55 * js) * pre.bn_focus, 0.82, 0.60 + 0.25 * js, (0.55 + 0.24 * js) * FLEX_FACTOR, 0.22, 0.23 * (0.70 + 0.65 * js), 0.98, 0.0, 0.18, (0.12 + 0.30 * js) * FLEX_FACTOR * 0.95, 0.18),
        _ => ((0.60 + 0.30 * js) * pre.bn_focus, 1.10, 0.70 + 0.30 * js, (0.18 + 0.08 * js) * FLEX_FACTOR, 0.16, 0.18 * (0.55 + 0.55 * js), 0.70, pre.slack_base * (0.55 + 0.50 * js), 0.20, (0.14 + 0.34 * js) * FLEX_FACTOR, 0.20),
    };
    let slack_term = if slack_w > 0.0 {
        let slack_u = slack_urgency(pre, c.target_mk, c.time, c.product, c.op_idx);
        slack_w * slack_u * (1.0 + 0.45 * pre.reg_n)
    } else { 0.0 };
    let next_term = next_w * next_term_raw(pre, c);
    0.94 * rem_min_n(pre, c) + 0.30 * rem_avg_n(pre, c) + bn_w * bn_n + density_w * density_n(pre, c) + 0.10 * ops_n(pre, c)
        + 0.64 * FLEX_FACTOR + load_w * load_n + (phase_reg_w * FLEX_FACTOR) * pre.reg_n + scarcity_w + next_term + slack_term
        - end_w * end_n(pre, c) - proc_w * proc_n(pre, c) - mpen_w * mpen
        + 0.60 * c.job_bias + flow_term(pre, c, flow_gain) + c.jitter
}

#[inline]
fn score_adaptive(pre: &Pre, c: &CandCtx) -> f64 {
    let js = pre.jobshopness;
    let fl = 1.0 - js;
    let bn_n = pre.product_suf_bn[c.product][c.op_idx] / pre.max_job_bn.max(1e-9);
    let load_n = c.dynamic_load / pre.avg_machine_load.max(1e-9);
    let mpen = c.machine_penalty.clamp(0.0, 1.0);
    let phase = progress_phase(c.progress);
    let (bn_w, end_w, phase_reg_w, load_w, density_w, next_w, flow_gain, slack_w, proc_w, mpen_w, scarcity_w) = match phase {
        0 => ((0.20 + 0.18 * js) * pre.bn_focus, 0.86 * fl + 0.72 * js, 0.24 * fl + 0.46 * js, (0.60 * fl + 0.92 * js) * FLEX_FACTOR, 0.05 * fl + 0.12 * js, 0.16 * (0.65 * fl + 1.20 * js), 1.28, 0.0, 0.18 * fl + 0.14 * js, (0.05 * fl + 0.16 * js) * FLEX_FACTOR, 0.12 * FLEX_FACTOR),
        1 => ((0.48 + 0.42 * js) * pre.bn_focus, 1.00 * fl + 0.92 * js, 0.48 * fl + 0.78 * js, (0.42 * fl + 0.72 * js) * FLEX_FACTOR, 0.08 * fl + 0.20 * js, 0.23 * (0.55 * fl + 1.50 * js), 0.98, 0.0, 0.16 * fl + 0.12 * js, (0.08 * fl + 0.28 * js) * FLEX_FACTOR, 0.18 * FLEX_FACTOR),
        _ => ((0.34 + 0.30 * js) * pre.bn_focus, 1.22 + 0.28 * js, 0.72 * fl + 0.96 * js, (0.18 * fl + 0.32 * js) * FLEX_FACTOR, 0.04 * fl + 0.16 * js, 0.18 * (0.40 * fl + 1.25 * js), 0.72, pre.slack_base * (0.95 + 0.30 * js), 0.12 * fl + 0.10 * js, (0.10 * fl + 0.34 * js) * FLEX_FACTOR, 0.24 * FLEX_FACTOR),
    };
    let slack_term = if slack_w > 0.0 {
        let slack_u = slack_urgency(pre, c.target_mk, c.time, c.product, c.op_idx);
        slack_w * slack_u * (1.0 + 0.55 * pre.reg_n)
    } else { 0.0 };
    let next_term = next_w * next_term_raw(pre, c);
    1.03 * rem_min_n(pre, c) + 0.48 * rem_avg_n(pre, c) + bn_w * bn_n + density_w * density_n(pre, c) + 0.08 * ops_n(pre, c)
        + 0.60 * FLEX_FACTOR + load_w * load_n + (phase_reg_w * FLEX_FACTOR) * pre.reg_n + scarcity_w + next_term + slack_term
        - end_w * end_n(pre, c) - proc_w * proc_n(pre, c) - mpen_w * mpen
        + (0.60 + 0.06 * js) * c.job_bias + flow_term(pre, c, flow_gain) + c.jitter
}

#[inline]
fn score_candidate<const RULE: u8>(pre: &Pre, c: &CandCtx) -> f64 {
    match RULE {
        0 => score_adaptive(pre, c),
        1 => score_bn_heavy(pre, c),
        2 => score_end_tight(pre, c),
        3 => score_critical_path(pre, c),
        4 => score_most_work(pre, c),
        5 => score_early_end(pre, c),
        6 => score_regret(pre, c),
        _ => score_shortest_proc(pre, c),
    }
}

fn choose_rule_bandit(rng: &mut SmallRng, rule_best: &[u32], rule_tries: &[u32], global_best: u32, margin: u32, stuck: usize, late_phase: bool) -> Rule {
    let mut best_seen = global_best;
    for &mk in rule_best { if mk < best_seen { best_seen = mk; } }
    let scale = (margin as f64).max(1.0);
    let s = ((stuck as f64) / 140.0).clamp(0.0, 1.0);
    let explore_mix = (0.10 + 0.55 * s).clamp(0.10, 0.65);
    let mut w = [0.0f64; 8];
    for (i, &r) in RULES.iter().enumerate() {
        let idx = rule_idx(r);
        let mk = rule_best[idx];
        let t = rule_tries[idx].max(1) as f64;
        let delta = mk.saturating_sub(best_seen) as f64;
        let exploit = (-delta / scale).exp();
        let explore = (1.0 / t).sqrt();
        let mut ww = (1.0 - explore_mix) * exploit + explore_mix * explore;
        ww = ww.max(1e-6);
        if late_phase { ww = ww.powf(1.18); }
        w[i] = ww;
    }
    let mut sum = 0.0;
    for i in 0..RULES.len() { sum += w[i].max(0.0); }
    if !(sum > 0.0) { return RULES[rng.gen_range(0..RULES.len())]; }
    let mut r = rng.gen::<f64>() * sum;
    for i in 0..RULES.len() { r -= w[i].max(0.0); if r <= 0.0 { return RULES[i]; } }
    RULES[RULES.len() - 1]
}

#[inline]
fn choose_from_top_weighted_temp(rng: &mut SmallRng, top: &[Cand], temperature: f64) -> Cand {
    if top.len() <= 1 { return top[0]; }
    let flat = temperature.clamp(0.0, 1.0);
    let sharp = 1.0 - flat;
    let n = top.len();
    let mut sum = 0.0;
    for i in 0..n {
        sum += flat + sharp * ((n - i) as f64);
    }
    let mut r = rng.gen::<f64>() * sum;
    for i in 0..n {
        r -= flat + sharp * ((n - i) as f64);
        if r <= 0.0 { return top[i]; }
    }
    top[n - 1]
}

type Guidance<'a> = Option<(&'a [f64], &'a [f64])>;

fn construct_solution_conflict(
    challenge: &Challenge, pre: &Pre, rule: Rule, k: usize, target_mk: Option<u32>,
    rng: &mut SmallRng, guidance: Guidance,
) -> Result<(Solution, u32)> {
    macro_rules! dispatch {
        ($g:expr) => {
            match rule {
                Rule::Adaptive => construct_impl::<0, $g>(challenge, pre, k, target_mk, rng, guidance),
                Rule::BnHeavy => construct_impl::<1, $g>(challenge, pre, k, target_mk, rng, guidance),
                Rule::EndTight => construct_impl::<2, $g>(challenge, pre, k, target_mk, rng, guidance),
                Rule::CriticalPath => construct_impl::<3, $g>(challenge, pre, k, target_mk, rng, guidance),
                Rule::MostWork => construct_impl::<4, $g>(challenge, pre, k, target_mk, rng, guidance),
                Rule::EarlyEnd => construct_impl::<5, $g>(challenge, pre, k, target_mk, rng, guidance),
                Rule::Regret => construct_impl::<6, $g>(challenge, pre, k, target_mk, rng, guidance),
                Rule::ShortestProc => construct_impl::<7, $g>(challenge, pre, k, target_mk, rng, guidance),
            }
        };
    }
    if guidance.is_some() { dispatch!(true) } else { dispatch!(false) }
}

#[inline]
fn construct_impl<const RULE: u8, const GUIDED: bool>(
    challenge: &Challenge, pre: &Pre, k: usize, target_mk: Option<u32>,
    rng: &mut SmallRng, guidance: Guidance,
) -> Result<(Solution, u32)> {
    let num_jobs = challenge.num_jobs;
    let num_machines = challenge.num_machines;
    let (job_bias, machine_penalty): (&[f64], &[f64]) = guidance.unwrap_or((&[], &[]));
    let mut job_next_op = vec![0usize; num_jobs];
    let mut job_ready_time = vec![0u32; num_jobs];
    let mut machine_avail = vec![0u32; num_machines];
    let mut machine_load = pre.machine_load.clone();
    let mut job_schedule: Vec<Vec<(usize, u32)>> = pre.job_ops_len.iter().map(|&len| Vec::with_capacity(len)).collect();
    let mut remaining_ops = pre.total_ops;
    let mut time = 0u32;
    let mut demand: Vec<u16> = vec![0u16; num_machines];
    let mut raw_by_machine: Vec<Vec<Cand>> = (0..num_machines).map(|_| Vec::with_capacity(13)).collect();
    let mut idle_machines: Vec<usize> = (0..num_machines).collect();
    let mut idle_pos: Vec<usize> = (0..num_machines).collect();
    let mut busy_machine_heap: std::collections::BinaryHeap<std::cmp::Reverse<(u32, usize)>> = std::collections::BinaryHeap::with_capacity(num_machines);
    let mut blocked_job_heap: std::collections::BinaryHeap<std::cmp::Reverse<(u32, usize)>> = std::collections::BinaryHeap::with_capacity(num_jobs);
    let mut touched_machines: Vec<usize> = Vec::with_capacity(num_machines);
    let mut top: Vec<Cand> = if k > 0 { Vec::with_capacity(k + 1) } else { Vec::new() };
    let mut ready_by_machine: Vec<Vec<(usize, u32, u32)>> = (0..num_machines).map(|_| Vec::with_capacity(32)).collect();
    let mut job_gen: Vec<u32> = vec![0u32; num_jobs];
    let rigidity = (0.60 + 0.40_f64).clamp(0.0, 2.5);
    let regc = pre.reg_n.clamp(0.0, 4.5);
    let conflict_scale = (0.90 + 0.40 * FLEX_FACTOR).clamp(0.85, 1.75);
    let cap_per_machine = if k == 0 { 12usize } else { (k + 6).min(12) };
    for job in 0..num_jobs {
        if pre.job_ops_len[job] == 0 { continue; }
        let op = pre.product_ops[pre.job_products[job]][0];
        ready_by_machine[op.machine].push((job, job_gen[job], op.pt));
    }
    while remaining_ops > 0 {
        loop {
            while let Some(entry) = busy_machine_heap.peek() {
                let std::cmp::Reverse((t, m)) = *entry;
                if t > time { break; }
                busy_machine_heap.pop();
                if machine_avail[m] == t && idle_pos[m] == NONE_USIZE {
                    idle_pos[m] = idle_machines.len();
                    idle_machines.push(m);
                }
            }
            while let Some(entry) = blocked_job_heap.peek() {
                let std::cmp::Reverse((t, j)) = *entry;
                if t > time { break; }
                blocked_job_heap.pop();
                if job_next_op[j] >= pre.job_ops_len[j] || job_ready_time[j] != t { continue; }
                let op = pre.product_ops[pre.job_products[j]][job_next_op[j]];
                ready_by_machine[op.machine].push((j, job_gen[j], op.pt));
            }
            if idle_machines.is_empty() { break; }
            touched_machines.clear();
            let progress = 1.0 - (remaining_ops as f64) / (pre.total_ops as f64).max(1.0);
            for &m in &idle_machines {
                demand[m] = 0;
                raw_by_machine[m].clear();
                let list = &mut ready_by_machine[m];
                let mut write = 0usize;
                for read in 0..list.len() {
                    let (job, gen, pt) = list[read];
                    if job_gen[job] != gen { continue; }
                    let op_idx = job_next_op[job];
                    if op_idx >= pre.job_ops_len[job] || job_ready_time[job] > time { continue; }
                    list[write] = (job, gen, pt);
                    write += 1;
                    if demand[m] == 0 { touched_machines.push(m); }
                    demand[m] = demand[m].saturating_add(1);
                    let product = pre.job_products[job];
                    let ctx = CandCtx {
                        job,
                        product,
                        op_idx,
                        ops_rem: pre.job_ops_len[job] - op_idx,
                        pt,
                        time,
                        target_mk,
                        end: time.saturating_add(pt),
                        progress,
                        job_bias: if GUIDED { job_bias[job] } else { 0.0 },
                        machine_penalty: if GUIDED { machine_penalty[m] } else { 0.0 },
                        dynamic_load: machine_load[m],
                        jitter: if k > 0 { rng.gen::<f64>() * 1e-9 } else { 0.0 },
                    };
                    let base = score_candidate::<RULE>(pre, &ctx);
                    if raw_by_machine[m].len() < cap_per_machine || base >= raw_by_machine[m][cap_per_machine - 1].score {
                        push_top_k(&mut raw_by_machine[m], Cand { job, machine: m, pt, score: base }, cap_per_machine);
                    }
                }
                list.truncate(write);
            }
            touched_machines.sort_unstable();
            let denom = (idle_machines.len() as f64).max(1.0);
            let conflict_w = (0.09 + 0.26 * pre.jobshopness + 0.16 * (1.0 - progress)).clamp(0.05, 0.45);
            let mut best: Option<Cand> = None;
            top.clear();
            let mut demand_excess_sum = 0u32;
            let mut max_demand = 1u16;
            for &m in &touched_machines {
                let dem_u = demand[m];
                if dem_u > max_demand { max_demand = dem_u; }
                demand_excess_sum = demand_excess_sum.saturating_add(dem_u.saturating_sub(1) as u32);
                let dem = dem_u as f64;
                if dem <= 0.0 || raw_by_machine[m].is_empty() { continue; }
                let dem_n = ((dem - 1.0) / denom).clamp(0.0, 2.5);
                let boost = conflict_w * conflict_scale * dem_n * (1.15 * rigidity + 0.85 * regc);
                for rc in &raw_by_machine[m] {
                    let c = Cand { job: rc.job, machine: rc.machine, pt: rc.pt, score: rc.score + boost };
                    if k == 0 {
                        if best.map_or(true, |bb| c.score > bb.score) { best = Some(c); }
                    } else if top.len() < k || c.score >= top[k - 1].score {
                        push_top_k(&mut top, c, k);
                    }
                }
            }
            let select_temp = if k == 0 || top.len() <= 1 { 0.0 } else {
                let conflict_avg = ((demand_excess_sum as f64) / denom).clamp(0.0, 3.0) / 3.0;
                let conflict_peak = ((max_demand.saturating_sub(1)) as f64).clamp(0.0, 4.0) / 4.0;
                ((1.0 - progress) * (0.22 + 0.58 * conflict_avg + 0.20 * conflict_peak)).clamp(0.0, 0.92)
            };
            let chosen = if k == 0 {
                match best { Some(c) => c, None => break }
            } else {
                if top.is_empty() { break; }
                choose_from_top_weighted_temp(rng, &top, select_temp)
            };
            let job = chosen.job;
            let machine = chosen.machine;
            let pt = chosen.pt;
            let op = pre.product_ops[pre.job_products[job]][job_next_op[job]];
            debug_assert!(machine_avail[machine] <= time && op.machine == machine);
            let end_time = time.saturating_add(pt);
            job_schedule[job].push((machine, time));
            job_next_op[job] += 1;
            job_ready_time[job] = end_time;
            machine_avail[machine] = end_time;
            remaining_ops -= 1;
            job_gen[job] = job_gen[job].wrapping_add(1);
            let pos = idle_pos[machine];
            if pos != NONE_USIZE {
                let last = idle_machines.pop().unwrap();
                if pos < idle_machines.len() {
                    idle_machines[pos] = last;
                    idle_pos[last] = pos;
                }
                idle_pos[machine] = NONE_USIZE;
            }
            busy_machine_heap.push(std::cmp::Reverse((end_time, machine)));
            if job_next_op[job] < pre.job_ops_len[job] {
                blocked_job_heap.push(std::cmp::Reverse((end_time, job)));
            }
            let v = machine_load[op.machine] - op.pt as f64;
            machine_load[op.machine] = if v > 0.0 { v } else { 0.0 };
            if remaining_ops == 0 { break; }
        }
        if remaining_ops == 0 { break; }
        let next_machine_time = loop {
            match busy_machine_heap.peek() {
                Some(entry) => {
                    let std::cmp::Reverse((t, m)) = *entry;
                    if machine_avail[m] != t || t <= time {
                        busy_machine_heap.pop();
                        continue;
                    }
                    break Some(t);
                }
                None => break None,
            }
        };
        let next_job_time = loop {
            match blocked_job_heap.peek() {
                Some(entry) => {
                    let std::cmp::Reverse((t, j)) = *entry;
                    if job_next_op[j] >= pre.job_ops_len[j] || job_ready_time[j] != t || t <= time {
                        blocked_job_heap.pop();
                        continue;
                    }
                    break Some(t);
                }
                None => break None,
            }
        };
        time = match (next_machine_time, next_job_time) {
            (Some(a), Some(b)) => a.min(b),
            (Some(a), None) => a,
            (None, Some(b)) => b,
            (None, None) => return Err(anyhow!("Stalled")),
        };
    }
    let mk = machine_avail.into_iter().max().unwrap_or(0);
    Ok((Solution { job_schedule }, mk))
}

#[inline]
fn rebuild_machine_pred_nodes(ds: &DisjSchedule, machine_pred_node: &mut [usize]) {
    machine_pred_node.fill(NONE_USIZE);
    for seq in &ds.machine_seq {
        for i in 1..seq.len() {
            machine_pred_node[seq[i]] = seq[i - 1];
        }
    }
}

fn rebuild_machine_succ_indeg(ds: &DisjSchedule, machine_succ: &mut [usize], indeg_full: &mut [u16]) {
    indeg_full.copy_from_slice(&ds.indeg_job_plus1);
    for seq in &ds.machine_seq {
        if seq.is_empty() { continue; }
        indeg_full[seq[0]] -= 1;
        let mut prev = seq[0];
        for &v in &seq[1..] {
            machine_succ[prev] = v;
            prev = v;
        }
        machine_succ[prev] = NONE_USIZE;
    }
}

#[inline]
fn u2n(x: usize) -> u32 { if x == NONE_USIZE { NONE_U32 } else { x as u32 } }

#[inline]
fn n2u(x: u32) -> usize { if x == NONE_U32 { NONE_USIZE } else { x as usize } }

type HGraph = super::super::hybrid_engine::graph::Graph;
type HModel = super::super::hybrid_engine::model::Model;

fn hg_load(hg: &mut HGraph, hm: &HModel, ds: &DisjSchedule) -> bool {
    let mut sched: Vec<Vec<(usize, u32)>> = (0..ds.num_jobs)
        .map(|j| vec![(0usize, 0u32); ds.job_offsets[j + 1] - ds.job_offsets[j]])
        .collect();
    for m in 0..ds.num_machines {
        for (i, &o) in ds.machine_seq[m].iter().enumerate() {
            sched[ds.node_job[o]][ds.node_op[o]] = (m, i as u32);
        }
    }
    hg.load_schedule(hm, &sched)
}

#[inline]
fn hg_eval_nd(hg: &mut HGraph, node_pt: &[u32], sinks: &[usize]) -> Option<(u32, usize, bool)> {
    let mk = hg.evaluate_js()?;
    hg.compute_tails_js();
    let mut mk_node = NONE_USIZE;
    let mut hits = 0usize;
    for &u in sinks {
        let hit = unsafe { *hg.head.get_unchecked(u) }.saturating_add(unsafe { *node_pt.get_unchecked(u) }) == mk;
        mk_node = if hit & (mk_node == NONE_USIZE) { u } else { mk_node };
        hits += hit as usize;
    }
    Some((mk, mk_node, hits <= 1))
}

#[inline]
fn hg_sinks(ds: &DisjSchedule) -> Vec<usize> {
    (0..ds.n).filter(|&u| ds.job_succ[u] == NONE_USIZE).collect()
}

fn nd_sync(ds: &DisjSchedule, buf: &mut EvalBuf, machine_pred_node: &[usize]) {
    for u in 0..ds.n {
        let r = &mut buf.nd[u];
        r.pt = ds.node_pt[u];
        r.job_succ = u2n(ds.job_succ[u]);
        r.machine_succ = u2n(buf.machine_succ[u]);
        r.best_pred = u2n(buf.best_pred[u]);
        r.machine_pred = u2n(machine_pred_node[u]);
    }
}

#[inline(always)]
fn bp_of(nd: &[NodeRec], job_pred: &[usize], u: usize, head: &[u32]) -> usize {
    let (jt, mt, jp, mp) = tight_preds(nd, job_pred, u, head);
    if jt { jp } else if mt { mp } else { NONE_USIZE }
}

#[inline(always)]
fn tight_preds(nd: &[NodeRec], job_pred: &[usize], u: usize, head: &[u32]) -> (bool, bool, usize, usize) {
    let last = head.len() - 1;
    let h = unsafe { *head.get_unchecked(u) };
    let jp = unsafe { *job_pred.get_unchecked(u) };
    let jpc = jp.min(last);
    let jt = (jp != NONE_USIZE) & (unsafe { *head.get_unchecked(jpc) }.saturating_add(unsafe { nd.get_unchecked(jpc) }.pt) == h);
    let mp32 = unsafe { nd.get_unchecked(u) }.machine_pred;
    let mp = n2u(mp32);
    let mpc = mp.min(last);
    let mt = (mp32 != NONE_U32) & (unsafe { *head.get_unchecked(mpc) }.saturating_add(unsafe { nd.get_unchecked(mpc) }.pt) == h);
    (jt, mt, jp, mp)
}

#[inline(always)]
fn settle_path(ds: &DisjSchedule, buf: &mut EvalBuf, indeg_full: &[u16], job_pred: &[usize], mk_node: usize, single: bool, head: &[u32], mk: u32) -> Option<(usize, bool)> {
    let mut clear = single;
    if clear && mk_node != NONE_USIZE {
        let nd = &buf.nd;
        let mut u = mk_node;
        loop {
            let (jt, mt, jp, mp) = tight_preds(nd, job_pred, u, head);
            if jt == mt { clear = !jt; break; }
            u = if jt { jp } else { mp };
        }
    }
    if clear { return Some((mk_node, false)); }
    let node = settle_topo_nd(ds, buf, indeg_full, head, mk)?;
    Some((node, true))
}

fn settle_topo_nd(ds: &DisjSchedule, buf: &mut EvalBuf, indeg_full: &[u16], head: &[u32], mk: u32) -> Option<usize> {
    let n = ds.n;
    let nd = &mut buf.nd;
    for u in 0..n {
        let r = unsafe { nd.get_unchecked_mut(u) };
        r.indeg = unsafe { *indeg_full.get_unchecked(u) } as u32;
        r.best_pred = NONE_U32;
    }
    nd[n].indeg = u32::MAX;
    let mut sl = 0usize;
    for j in 0..ds.num_jobs {
        let h = ds.job_offsets[j];
        if h < ds.job_offsets[j + 1] && unsafe { nd.get_unchecked(h) }.indeg == 0 {
            unsafe { *buf.stack.get_unchecked_mut(sl) = h; }
            sl += 1;
        }
    }
    let mut popped = 0usize;
    let mut mk_node = NONE_USIZE;
    while sl > 0 {
        sl -= 1;
        let u = unsafe { *buf.stack.get_unchecked(sl) };
        popped += 1;
        let ru = unsafe { *nd.get_unchecked(u) };
        let end_u = unsafe { *head.get_unchecked(u) }.saturating_add(ru.pt);
        mk_node = if (end_u == mk) & (mk_node == NONE_USIZE) { u } else { mk_node };
        settle_relax(nd, head, &mut buf.stack, &mut sl, u, end_u, (ru.job_succ as usize).min(n), n);
        settle_relax(nd, head, &mut buf.stack, &mut sl, u, end_u, (ru.machine_succ as usize).min(n), n);
    }
    if popped != n { return None; }
    Some(mk_node)
}

#[inline(always)]
fn settle_relax(nd: &mut [NodeRec], head: &[u32], stack: &mut [usize], sl: &mut usize, u: usize, end_u: u32, s: usize, n: usize) {
    let r = unsafe { nd.get_unchecked_mut(s) };
    let tight = (end_u == unsafe { *head.get_unchecked(s.min(n - 1)) }) & (r.best_pred == NONE_U32);
    r.best_pred = if tight { u as u32 } else { r.best_pred };
    r.indeg = r.indeg.wrapping_sub(1);
    unsafe { *stack.get_unchecked_mut(*sl) = s; }
    *sl += (r.indeg == 0) as usize;
}

#[inline(always)]
fn estimate_swap_nd(u: usize, v: usize, nd: &[NodeRec], job_pred: &[usize], head: &[u32], qend: &[u32]) -> u32 {
    let rend = |i: usize| -> u32 { unsafe { *head.get_unchecked(i) }.saturating_add(unsafe { nd.get_unchecked(i) }.pt) };
    let q_at = |i: usize| -> u32 { unsafe { *qend.get_unchecked(i) } };
    let last = head.len() - 1;
    let ru = unsafe { *nd.get_unchecked(u) };
    let rv = unsafe { *nd.get_unchecked(v) };
    let jp_u = unsafe { *job_pred.get_unchecked(u) };
    let jp_v = unsafe { *job_pred.get_unchecked(v) };
    let r_jp_v = rend(jp_v.min(last)) & 0u32.wrapping_sub((jp_v != NONE_USIZE) as u32);
    let r_mp_u = rend((ru.machine_pred as usize).min(last)) & 0u32.wrapping_sub((ru.machine_pred != NONE_U32) as u32);
    let new_r_v = r_jp_v.max(r_mp_u);
    let r_jp_u = rend(jp_u.min(last)) & 0u32.wrapping_sub((jp_u != NONE_USIZE) as u32);
    let new_r_u = r_jp_u.max(new_r_v.saturating_add(rv.pt));
    let q_js_u = q_at((ru.job_succ as usize).min(last)) & 0u32.wrapping_sub((ru.job_succ != NONE_U32) as u32);
    let q_ms_v = q_at((rv.machine_succ as usize).min(last)) & 0u32.wrapping_sub((rv.machine_succ != NONE_U32) as u32);
    let new_q_u = q_js_u.max(q_ms_v);
    let q_js_v = q_at((rv.job_succ as usize).min(last)) & 0u32.wrapping_sub((rv.job_succ != NONE_U32) as u32);
    let new_q_v = q_js_v.max(ru.pt.saturating_add(new_q_u));
    let path_v = new_r_v.saturating_add(rv.pt).saturating_add(new_q_v);
    let path_u = new_r_u.saturating_add(ru.pt).saturating_add(new_q_u);
    path_v.max(path_u)
}


#[inline]
fn rebuild_machine_pos_map(machine_seq: &[Vec<usize>], node_pos: &mut [usize]) {
    for seq in machine_seq {
        for (pos, &node) in seq.iter().enumerate() {
            node_pos[node] = pos;
        }
    }
}

#[inline]
fn collect_guided_kick_moves(
    ds: &DisjSchedule,
    best_pred: &[usize],
    mk_node: usize,
    current_pos: &[usize],
    node_machine: &[usize],
    ref_pos: &[usize],
    used_machine: &mut [u8],
    out: &mut Vec<(u32, usize, usize)>,
) {
    out.clear();
    used_machine.fill(0);
    let mut u = mk_node;
    while u != NONE_USIZE {
        let m = node_machine[u];
        if used_machine[m] == 0 {
            let pos = current_pos[u];
            let target = ref_pos[u];
            let seq = &ds.machine_seq[m];
            if pos > target && pos > 0 {
                let left = seq[pos - 1];
                if ref_pos[u] < ref_pos[left] {
                    out.push(((pos - target) as u32, m, pos - 1));
                    used_machine[m] = 1;
                }
            } else if pos < target && pos + 1 < seq.len() {
                let right = seq[pos + 1];
                if ref_pos[u] > ref_pos[right] {
                    out.push(((target - pos) as u32, m, pos));
                    used_machine[m] = 1;
                }
            }
        }
        u = best_pred[u];
    }
}

fn ts_seed_key(pre: &Pre, num_machines: usize, sol: &Solution) -> Vec<u32> {
    let num_jobs = sol.job_schedule.len();
    if num_jobs != pre.job_ops_len.len() { return Vec::new(); }
    let mut job_offsets = vec![0usize; num_jobs + 1];
    for j in 0..num_jobs { job_offsets[j + 1] = job_offsets[j] + pre.job_ops_len[j]; }
    let mut per_machine: Vec<Vec<(u32, usize)>> = vec![Vec::new(); num_machines];
    for j in 0..num_jobs {
        if sol.job_schedule[j].len() != pre.job_ops_len[j] { return Vec::new(); }
        for (k, &(m, st)) in sol.job_schedule[j].iter().enumerate() {
            if m >= num_machines { return Vec::new(); }
            per_machine[m].push((st, job_offsets[j] + k));
        }
    }
    let mut key: Vec<u32> = Vec::with_capacity(job_offsets[num_jobs] + num_machines);
    for m in 0..num_machines {
        per_machine[m].sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        for &(_, id) in &per_machine[m] { key.push(id as u32); }
        key.push(u32::MAX);
    }
    key
}

#[inline]
fn ts_seed_key_distance(a: &[u32], b: &[u32]) -> u32 {
    if a.is_empty() || b.is_empty() || a.len() != b.len() { return 0; }
    let mut d = 0u32;
    for (&ai, &bi) in a.iter().zip(b.iter()) {
        d += (ai != bi) as u32;
    }
    d
}

#[inline(always)]
fn tie_break(tie_n: &mut u64, tseed: &mut u64) -> bool {
    *tie_n = tie_n.saturating_add(1);
    *tseed ^= tseed.wrapping_shl(13);
    *tseed ^= tseed.wrapping_shr(7);
    *tseed ^= tseed.wrapping_shl(17);
    (*tseed % (*tie_n).max(1)) == 0
}

struct MoveSel {
    best: Option<(usize, usize, u32)>,
    best_key: u32,
    best_tie_n: u64,
    relaxed: Option<(usize, usize, u32)>,
    relaxed_key: u32,
    relaxed_tie_n: u64,
}

impl MoveSel {
    fn new() -> Self {
        Self { best: None, best_key: u32::MAX, best_tie_n: 0, relaxed: None, relaxed_key: u32::MAX, relaxed_tie_n: 0 }
    }

    #[inline(always)]
    fn offer(&mut self, m: usize, pos: usize, est_mk: u32, adj_mk: u32, admissible: bool, tseed: &mut u64) {
        if admissible {
            if adj_mk < self.best_key { self.best_key = adj_mk; self.best = Some((m, pos, est_mk)); self.best_tie_n = 1; }
            else if adj_mk == self.best_key && tie_break(&mut self.best_tie_n, tseed) { self.best = Some((m, pos, est_mk)); }
        }
        if adj_mk < self.relaxed_key { self.relaxed_key = adj_mk; self.relaxed = Some((m, pos, est_mk)); self.relaxed_tie_n = 1; }
        else if adj_mk == self.relaxed_key && tie_break(&mut self.relaxed_tie_n, tseed) { self.relaxed = Some((m, pos, est_mk)); }
    }
}

#[inline(always)]
fn for_each_block(positions: &[usize], seq: &[usize], head: &[u32], node_pt: &[u32], mut f: impl FnMut(usize, usize)) {
    let rend = |node: usize| -> u32 { unsafe { (*head.get_unchecked(node)).saturating_add(*node_pt.get_unchecked(node)) } };
    let mut run_start = positions[0];
    let mut prev_pos = run_start;
    let mut prev_end = rend(unsafe { *seq.get_unchecked(prev_pos) });
    for &pos in &positions[1..] {
        let node = unsafe { *seq.get_unchecked(pos) };
        let extend = (pos == prev_pos + 1) & (unsafe { *head.get_unchecked(node) } == prev_end);
        if !extend {
            if prev_pos > run_start { f(run_start, prev_pos); }
            run_start = pos;
        }
        prev_pos = pos;
        prev_end = rend(node);
    }
    if prev_pos > run_start { f(run_start, prev_pos); }
}

struct TabuMirror {
    current_pos: Vec<usize>,
    node_machine: Vec<usize>,
    machine_pred_node: Vec<usize>,
    indeg_full: Vec<u16>,
}

fn reload_mirror(ds: &DisjSchedule, buf: &mut EvalBuf, tm: &mut TabuMirror, hg: &mut HGraph, hm: &HModel, sinks: &[usize]) -> Option<(u32, usize, bool)> {
    rebuild_machine_pred_nodes(ds, &mut tm.machine_pred_node);
    for m in 0..ds.num_machines {
        for (i, &node) in ds.machine_seq[m].iter().enumerate() {
            tm.current_pos[node] = i;
            tm.node_machine[node] = m;
        }
    }
    rebuild_machine_succ_indeg(ds, &mut buf.machine_succ, &mut tm.indeg_full);
    nd_sync(ds, buf, &tm.machine_pred_node);
    if !hg_load(hg, hm, ds) { return None; }
    hg_eval_nd(hg, &ds.node_pt, sinks)
}

#[inline(always)]
fn tabu_search_phase(
    bound: &super::BoundState,
    pre: &Pre, challenge: &Challenge, base_sol: &Solution, max_iterations: usize, tenure: usize,
    stall_stop: usize,
    publish: &dyn Fn(&Solution) -> Result<()>, published_mk: u32, traj_salt: u64,
) -> Result<Option<(Solution, u32)>> {
    tabu_search_phase_impl::<true, false>(bound, pre, challenge, base_sol, max_iterations, tenure, stall_stop, publish, published_mk, 0, traj_salt, None)
}

fn tabu_search_phase_impl<const RESTORE: bool, const KICK: bool>(
    bound: &super::BoundState,
    pre: &Pre, challenge: &Challenge, base_sol: &Solution, max_iterations: usize, tenure: usize,
    stall_stop: usize,
    publish: &dyn Fn(&Solution) -> Result<()>, published_mk: u32, pass_id: usize, traj_salt: u64,
    quality_target: Option<i128>,
) -> Result<Option<(Solution, u32)>> {
    bound.check_triage()?;
    let (max_iterations, stall_stop) = match bound.triage {
        Some(t) => (t.scale(max_iterations), t.scale(stall_stop)),
        None => (max_iterations, stall_stop),
    };
    let mut ds = build_disj_from_solution(pre, challenge, base_sol)?;
    if ds.node_pt.iter().any(|&p| p == 0) { return Ok(None); }
    let n = ds.n;
    let mut buf = EvalBuf::new(n);
    let Some((initial_mk, initial_node)) = eval_disj(&ds, &mut buf) else { return Ok(None) };
    let mut best_global_mk = initial_mk;
    let mut best_global_machine_seq = ds.machine_seq.clone();
    let tenure_delta = (tenure / 3).max(2);
    let max_no_improve = (max_iterations / 2).max(60);
    let mut pair_offsets = vec![0usize; ds.num_machines + 1];
    for m in 0..ds.num_machines {
        let len = ds.machine_seq[m].len();
        pair_offsets[m + 1] = pair_offsets[m] + len.saturating_mul(len.saturating_sub(1)) / 2;
    }
    let mut tabu_expiry = vec![0usize; pair_offsets[ds.num_machines]];
    let mut no_improve = 0usize;
    let mut pseed: u64 = (challenge.seed[0] as u64).wrapping_mul(0x9E3779B97F4A7C15) ^ (initial_mk as u64).wrapping_shl(16) ^ (n as u64).wrapping_mul(0x517CC1B727220A95);
    if traj_salt != 0 { pseed ^= traj_salt.wrapping_mul(0x2545F4914F6CDD1D); }
    let mut tseed: u64 = ((challenge.seed[0] as u64).wrapping_mul(0xD1B54A32D192ED03)
        ^ (initial_mk as u64).wrapping_mul(0xA24BAED4963EE407)
        ^ (n as u64).wrapping_shl(32)) | 1;
    let mut job_pred_node = vec![NONE_USIZE; n];
    for j in 0..ds.num_jobs { let base = ds.job_offsets[j]; let end = ds.job_offsets[j + 1]; for k in (base + 1)..end { job_pred_node[k] = k - 1; } }
    let crit_ml = ds.machine_seq.iter().map(|s| s.len()).max().unwrap_or(0).max(1);
    let mut crit_pos_flat = vec![0usize; ds.num_machines * crit_ml];
    let mut crit_cnt = vec![0usize; ds.num_machines];
    let mut machine_last_pick = vec![0usize; ds.num_machines];
    let mut guided_kicks: Vec<(u32, usize, usize)> = Vec::with_capacity(ds.num_machines);
    let mut guided_used_machine = vec![0u8; ds.num_machines];
    let mut tm = TabuMirror {
        current_pos: vec![0usize; n],
        node_machine: vec![0usize; n],
        machine_pred_node: vec![NONE_USIZE; n],
        indeg_full: vec![0u16; n],
    };
    let hm = HModel::build(challenge);
    let mut hg = HGraph::new(&hm);
    let sinks = hg_sinks(&ds);
    let Some((mut cur_mk, mut mk_node, mut mk_single)) = reload_mirror(&ds, &mut buf, &mut tm, &mut hg, &hm, &sinks) else { return Ok(None) };
    let node_local = tm.current_pos.clone();
    let mut best_global_pos = node_local.clone();
    let diversify_threshold = (max_no_improve / 3).max(20);
    let diversify_unit = (pre.avg_op_min * (0.10 + 0.16 * pre.jobshopness)).max(1.0) as u32;
    let kick_step = (max_no_improve / 4).max(1);
    let mut kicks_left = 4usize;
    let mut stall_best = initial_mk;
    let mut stall_last_gain = 0usize;
    if KICK {
        debug_assert!(pass_id > 0);
        pseed ^= (pass_id as u64).wrapping_mul(0x9E3779B97F4A7C15);
        tseed = (tseed ^ (pass_id as u64).wrapping_mul(0xD1B54A32D192ED03)) | 1;
    }
    for iter in 0..max_iterations {
        if quality_target.map_or(false, |target| bound.triage.map_or(false, |t| {
            t.quality(cur_mk.min(best_global_mk).min(published_mk)).map_or(false, |q| q as i128 >= target)
        })) { break; }
        if cur_mk as u64 == bound.lb {
            let sol = disj_to_solution(pre, &ds, &hg.head);
            publish(&sol)?;
            return Ok(Some((sol, cur_mk)));
        }
        bound.check_triage()?;
        if KICK && iter == 0 {
            let mut node = initial_node;
            while node != NONE_USIZE {
                let pred = buf.best_pred[node];
                let m = tm.node_machine[node];
                let pos = tm.current_pos[node];
                if pred != NONE_USIZE && pos > 0 && ds.machine_seq[m][pos - 1] == pred
                    && ds.node_job[pred] != ds.node_job[node] {
                    guided_kicks.push((0, m, pos - 1));
                }
                node = pred;
            }
            if !guided_kicks.is_empty() {
                let (_, m, pos) = guided_kicks[(pass_id - 1) % guided_kicks.len()];
                ds.machine_seq[m].swap(pos, pos + 1);
                let ev = reload_mirror(&ds, &mut buf, &mut tm, &mut hg, &hm, &sinks);
                let value = match ev {
                    Some(value) => {
                        let (a, b) = (pos, pos + 1);
                        tabu_expiry[pair_offsets[m] + b * (b - 1) / 2 + a] = tenure;
                        value
                    }
                    None => {
                        ds.machine_seq[m].swap(pos, pos + 1);
                        let Some(value) = reload_mirror(&ds, &mut buf, &mut tm, &mut hg, &hm, &sinks) else { break };
                        value
                    }
                };
                cur_mk = value.0; mk_node = value.1; mk_single = value.2;
            }
            continue;
        }
        if stall_stop > 0 {
            if cur_mk < stall_best {
                stall_best = cur_mk;
                stall_last_gain = iter;
            }
            if iter - stall_last_gain >= stall_stop { break; }
        }
        if no_improve >= max_no_improve {
            if kicks_left == 0 { break; }
            ds.machine_seq.clone_from(&best_global_machine_seq);
            no_improve = 0;
            kicks_left -= 1;
            tabu_expiry.fill(0);
            let Some((mk, node, single)) = reload_mirror(&ds, &mut buf, &mut tm, &mut hg, &hm, &sinks) else { break };
            cur_mk = mk; mk_node = node; mk_single = single;
            continue;
        }
        if no_improve > 0 && no_improve % kick_step == 0 && kicks_left > 0 && no_improve / kick_step <= 4 {
            let Some((node, exact)) = settle_path(&ds, &mut buf, &tm.indeg_full, &job_pred_node, mk_node, mk_single, &hg.head, cur_mk) else { break };
            mk_node = node;
            if exact { for u in 0..n { buf.best_pred[u] = n2u(buf.nd[u].best_pred); } }
            else { for u in 0..n { buf.best_pred[u] = bp_of(&buf.nd, &job_pred_node, u, &hg.head); } }
            let ref_first = &node_local[..];
            let ref_second = &best_global_pos[..];
            collect_guided_kick_moves(&ds, &buf.best_pred, mk_node, &tm.current_pos, &tm.node_machine, ref_first, &mut guided_used_machine, &mut guided_kicks);
            let ref_pos = if guided_kicks.is_empty() {
                collect_guided_kick_moves(&ds, &buf.best_pred, mk_node, &tm.current_pos, &tm.node_machine, ref_second, &mut guided_used_machine, &mut guided_kicks);
                ref_second
            } else {
                ref_first
            };
            if !guided_kicks.is_empty() {
                guided_kicks.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)).then_with(|| a.2.cmp(&b.2)));
                let mut applied = 0usize;
                for &(_, m, pos) in &guided_kicks {
                    if applied >= 3 { break; }
                    if pos + 1 >= ds.machine_seq[m].len() { continue; }
                    let node_a = ds.machine_seq[m][pos];
                    let node_b = ds.machine_seq[m][pos + 1];
                    if ref_pos[node_a] <= ref_pos[node_b] { continue; }
                    ds.machine_seq[m].swap(pos, pos + 1);
                    tm.current_pos[node_a] = pos + 1;
                    tm.current_pos[node_b] = pos;
                    machine_last_pick[m] = iter;
                    applied += 1;
                }
            }
            kicks_left -= 1;
            no_improve += 1;
            let ev = reload_mirror(&ds, &mut buf, &mut tm, &mut hg, &hm, &sinks);
            let Some((mk, node, single)) = ev else {
                if !RESTORE { break; }
                ds.machine_seq.clone_from(&best_global_machine_seq);
                let Some((mk, node, single)) = reload_mirror(&ds, &mut buf, &mut tm, &mut hg, &hm, &sinks) else { break };
                cur_mk = mk; mk_node = node; mk_single = single;
                continue;
            };
            cur_mk = mk; mk_node = node; mk_single = single;
            continue;
        }
        if iter > 0 {
            if cur_mk < best_global_mk {
                if cur_mk < published_mk {
                    publish(&disj_to_solution(pre, &ds, &hg.head))?;
                }
                best_global_mk = cur_mk;
                best_global_machine_seq.clone_from(&ds.machine_seq);
                rebuild_machine_pos_map(&best_global_machine_seq, &mut best_global_pos);
                no_improve = 0;
            } else {
                no_improve += 1;
            }
        }

        crit_cnt.fill(0);
        let Some((node, exact)) = settle_path(&ds, &mut buf, &tm.indeg_full, &job_pred_node, mk_node, mk_single, &hg.head, cur_mk) else { break };
        mk_node = node;
        let mut u = mk_node;
        if exact {
            while u != NONE_USIZE {
                let m = unsafe { *tm.node_machine.get_unchecked(u) };
                let c = unsafe { *crit_cnt.get_unchecked(m) };
                unsafe { *crit_pos_flat.get_unchecked_mut((m + 1) * crit_ml - 1 - c) = *tm.current_pos.get_unchecked(u); }
                unsafe { *crit_cnt.get_unchecked_mut(m) = c + 1; }
                u = n2u(unsafe { buf.nd.get_unchecked(u) }.best_pred);
            }
        } else {
            while u != NONE_USIZE {
                let m = unsafe { *tm.node_machine.get_unchecked(u) };
                let c = unsafe { *crit_cnt.get_unchecked(m) };
                unsafe { *crit_pos_flat.get_unchecked_mut((m + 1) * crit_ml - 1 - c) = *tm.current_pos.get_unchecked(u); }
                unsafe { *crit_cnt.get_unchecked_mut(m) = c + 1; }
                u = bp_of(&buf.nd, &job_pred_node, u, &hg.head);
            }
        }
        let diversify = ((no_improve.saturating_sub(diversify_threshold) as f64) / (max_no_improve.saturating_sub(diversify_threshold).max(1) as f64)).clamp(0.0, 1.0);
        let mut sel = MoveSel::new();
        for m in 0..ds.num_machines {
            let cnt = unsafe { *crit_cnt.get_unchecked(m) };
            if cnt < 2 { continue; }
            let end = (m + 1) * crit_ml;
            let positions = unsafe { crit_pos_flat.get_unchecked(end - cnt..end) };
            let seq = unsafe { ds.machine_seq.get_unchecked(m) };
            let age = iter.saturating_sub(unsafe { *machine_last_pick.get_unchecked(m) }).min(9) as u32;
            let pair_base = unsafe { *pair_offsets.get_unchecked(m) };
            for_each_block(positions, seq, &hg.head, &ds.node_pt, |run_start, run_end| {
                let block_len = run_end - run_start + 1;
                let num_swaps = 1 + (block_len >= 3) as usize;
                let block_bonus = block_len.saturating_sub(2).min(3) as u32;
                let div_bonus = if diversify > 0.0 {
                    ((diversify_unit as f64) * diversify * (0.35 * (age as f64) + 0.75 * (block_bonus as f64)) / 3.0) as u32
                } else { 0 };
                for k in 0..num_swaps {
                    let pos = if k == 0 { run_start } else { run_end - 1 };
                    let node_u = unsafe { *seq.get_unchecked(pos) };
                    let node_v = unsafe { *seq.get_unchecked(pos + 1) };
                    let est_mk = estimate_swap_nd(node_u, node_v, &buf.nd, &job_pred_node, &hg.head, &hg.qend);
                    let lu = unsafe { *node_local.get_unchecked(node_u) };
                    let lv = unsafe { *node_local.get_unchecked(node_v) };
                    let a = lu.min(lv);
                    let b = lu.max(lv);
                    let tabu_idx = pair_base + b * (b - 1) / 2 + a;
                    let is_tabu = unsafe { *tabu_expiry.get_unchecked(tabu_idx) } > iter;
                    let aspiration = est_mk < best_global_mk;
                    let adj_mk = est_mk.saturating_sub(div_bonus);
                    sel.offer(m, pos, est_mk, adj_mk, !is_tabu | aspiration, &mut tseed);
                }
            });
        }
        let Some((m, pos, _)) = sel.best.or(sel.relaxed) else { break };
        let (node_a, node_b) = unsafe {
            let seq = ds.machine_seq.get_unchecked_mut(m);
            let node_a = *seq.get_unchecked(pos);
            let node_b = *seq.get_unchecked(pos + 1);
            *seq.get_unchecked_mut(pos) = node_b;
            *seq.get_unchecked_mut(pos + 1) = node_a;
            *tm.current_pos.get_unchecked_mut(node_a) = pos + 1;
            *tm.current_pos.get_unchecked_mut(node_b) = pos;
            *machine_last_pick.get_unchecked_mut(m) = iter;
            let prev = if pos > 0 { *seq.get_unchecked(pos - 1) } else { NONE_USIZE };
            let next = if pos + 2 < seq.len() { *seq.get_unchecked(pos + 2) } else { NONE_USIZE };
            *tm.machine_pred_node.get_unchecked_mut(node_b) = prev;
            *tm.machine_pred_node.get_unchecked_mut(node_a) = node_b;
            buf.nd.get_unchecked_mut(node_b).machine_pred = u2n(prev);
            buf.nd.get_unchecked_mut(node_a).machine_pred = node_b as u32;
            if next != NONE_USIZE {
                *tm.machine_pred_node.get_unchecked_mut(next) = node_a;
                buf.nd.get_unchecked_mut(next).machine_pred = node_a as u32;
            }
            if prev != NONE_USIZE {
                *buf.machine_succ.get_unchecked_mut(prev) = node_b;
                buf.nd.get_unchecked_mut(prev).machine_succ = node_b as u32;
            }
            *buf.machine_succ.get_unchecked_mut(node_b) = node_a;
            buf.nd.get_unchecked_mut(node_b).machine_succ = node_a as u32;
            *buf.machine_succ.get_unchecked_mut(node_a) = next;
            buf.nd.get_unchecked_mut(node_a).machine_succ = u2n(next);
            let first = (pos == 0) as u16;
            let a = tm.indeg_full.get_unchecked_mut(node_a);
            *a = a.saturating_add(first);
            let b = tm.indeg_full.get_unchecked_mut(node_b);
            *b = b.saturating_sub(first);
            (node_a, node_b)
        };
        pseed ^= pseed.wrapping_shl(13); pseed ^= pseed.wrapping_shr(7); pseed ^= pseed.wrapping_shl(17);
        let offset = (pseed % ((2 * tenure_delta + 1) as u64)) as usize;
        let progress = (iter as f64) / (max_iterations as f64);
        let late_bonus = if progress > 0.6 { ((progress - 0.6) * 10.0) as usize } else { 0 };
        let this_tenure = (tenure + offset + late_bonus).saturating_sub(tenure_delta);
        unsafe {
            let la = *node_local.get_unchecked(node_a);
            let lb = *node_local.get_unchecked(node_b);
            let (a, b) = (la.min(lb), la.max(lb));
            let idx = *pair_offsets.get_unchecked(m) + b * (b - 1) / 2 + a;
            *tabu_expiry.get_unchecked_mut(idx) = iter + this_tenure;
        }
        hg.swap_adjacent(node_a as u32, node_b as u32);
        let ev = hg_eval_nd(&mut hg, &ds.node_pt, &sinks);
        let (mk, node, single) = match ev {
            Some(value) => value,
            None => {
                ds.machine_seq.clone_from(&best_global_machine_seq);
                let Some(value) = reload_mirror(&ds, &mut buf, &mut tm, &mut hg, &hm, &sinks) else { break };
                value
            }
        };
        cur_mk = mk; mk_node = node; mk_single = single;
    }
    if cur_mk < best_global_mk { best_global_mk = cur_mk; best_global_machine_seq.clone_from(&ds.machine_seq); }
    if best_global_mk >= initial_mk { return Ok(None); }
    ds.machine_seq = best_global_machine_seq;
    let Some((mk_final, _)) = eval_disj(&ds, &mut buf) else { return Ok(None) };
    Ok(Some((disj_to_solution(pre, &ds, &buf.start), mk_final)))
}

#[inline]
fn invert_job_bias_guidance(jb: &[f64]) -> Vec<f64> {
    if jb.is_empty() { return Vec::new(); }
    let mean = jb.iter().copied().sum::<f64>() / (jb.len() as f64);
    jb.iter().map(|&v| (mean - v) * 0.75).collect()
}

#[inline]
fn invert_machine_penalty_guidance(mp: &[f64]) -> Vec<f64> {
    if mp.is_empty() { return Vec::new(); }
    let mean = mp.iter().copied().sum::<f64>() / (mp.len() as f64);
    mp.iter().map(|&v| (0.55 * mean + 0.45 * (1.0 - v.clamp(0.0, 1.0))).clamp(0.0, 1.0)).collect()
}




use super::{SBP_NODE_BUDGET, NUM_RESTARTS};

struct SbpBuf {
    msucc: Vec<usize>,
    mpred: Vec<usize>,
    jpred: Vec<usize>,
    deg: Vec<u16>,
    stack: Vec<usize>,
    head: Vec<u32>,
    tail: Vec<u32>,
    nodes: Vec<usize>,
    r: Vec<u32>,
    p: Vec<u32>,
    q: Vec<u32>,
}

impl SbpBuf {
    fn new(n: usize) -> Self {
        Self {
            msucc: vec![NONE_USIZE; n], mpred: vec![NONE_USIZE; n], jpred: vec![NONE_USIZE; n],
            deg: vec![0u16; n + 1], stack: vec![0usize; n + 1],
            head: vec![0u32; n + 1], tail: vec![0u32; n + 1],
            nodes: Vec::new(), r: Vec::new(), p: Vec::new(), q: Vec::new(),
        }
    }

    fn load_machine(&mut self, ds: &DisjSchedule, members: &[usize]) {
        self.nodes.clear();
        self.nodes.extend_from_slice(members);
        self.r.clear();
        self.p.clear();
        self.q.clear();
        for &nd in &self.nodes {
            self.r.push(self.head[nd]);
            self.p.push(ds.node_pt[nd]);
            self.q.push(self.tail[nd]);
        }
    }
}

struct CarlierBuf {
    done: Vec<bool>,
    order: Vec<usize>,
    best_order: Vec<usize>,
    starts: Vec<u32>,
}

impl CarlierBuf {
    fn new() -> Self {
        Self { done: Vec::new(), order: Vec::new(), best_order: Vec::new(), starts: Vec::new() }
    }
}

#[inline(always)]
fn sbp_relax(values: &mut [u32], deg: &mut [u16], stack: &mut [usize], sl: &mut usize, next: usize, value: u32, n: usize) {
    let s = next.min(n);
    unsafe {
        let v = values.get_unchecked_mut(s);
        *v = (*v).max(value);
        let d = deg.get_unchecked_mut(s);
        *d = d.saturating_sub(1);
        *stack.get_unchecked_mut(*sl) = s;
        *sl += (*d == 0) as usize;
        *deg.get_unchecked_mut(n) = u16::MAX;
    }
}

fn sbp_heads_tails_excl(ds: &DisjSchedule, m_excl: usize, b: &mut SbpBuf) -> bool {
    let n = ds.n;
    for u in 0..n { b.msucc[u] = NONE_USIZE; b.mpred[u] = NONE_USIZE; b.jpred[u] = NONE_USIZE; }
    for (m, seq) in ds.machine_seq.iter().enumerate() {
        if m == m_excl || seq.len() < 2 { continue; }
        for w in seq.windows(2) { b.msucc[w[0]] = w[1]; b.mpred[w[1]] = w[0]; }
    }
    for u in 0..n {
        let js = ds.job_succ[u];
        if js != NONE_USIZE { b.jpred[js] = u; }
    }
    let mut sl = 0usize;
    b.deg[n] = u16::MAX;
    for u in 0..n {
        let d = ds.indeg_job[u].saturating_add((b.mpred[u] != NONE_USIZE) as u16);
        b.deg[u] = d;
        b.head[u] = 0;
        unsafe { *b.stack.get_unchecked_mut(sl) = u; }
        sl += (d == 0) as usize;
    }
    let mut processed = 0usize;
    while sl > 0 {
        sl -= 1;
        let u = unsafe { *b.stack.get_unchecked(sl) };
        processed += 1;
        let end_u = b.head[u].saturating_add(ds.node_pt[u]);
        for s in [ds.job_succ[u], b.msucc[u]] {
            sbp_relax(&mut b.head, &mut b.deg, &mut b.stack, &mut sl, s, end_u, n);
        }
    }
    if processed != n { return false; }
    sl = 0;
    b.deg[n] = u16::MAX;
    for u in 0..n {
        let d = (ds.job_succ[u] != NONE_USIZE) as u16 + (b.msucc[u] != NONE_USIZE) as u16;
        b.deg[u] = d;
        b.tail[u] = 0;
        unsafe { *b.stack.get_unchecked_mut(sl) = u; }
        sl += (d == 0) as usize;
    }
    processed = 0;
    while sl > 0 {
        sl -= 1;
        let u = unsafe { *b.stack.get_unchecked(sl) };
        processed += 1;
        let need = b.tail[u].saturating_add(ds.node_pt[u]);
        for p in [b.jpred[u], b.mpred[u]] {
            sbp_relax(&mut b.tail, &mut b.deg, &mut b.stack, &mut sl, p, need, n);
        }
    }
    processed == n
}

#[inline(always)]
fn sbp_eval_order(order: impl Iterator<Item = usize>, r: &[u32], p: &[u32], q: &[u32]) -> u32 {
    let mut t = 0u32;
    let mut value = 0u32;
    for i in order {
        let (ri, pi, qi) = unsafe { (*r.get_unchecked(i), *p.get_unchecked(i), *q.get_unchecked(i)) };
        let s = t.max(ri);
        let e = s.saturating_add(pi);
        let c = e.saturating_add(qi);
        value = value.max(c);
        t = e;
    }
    value
}

#[inline(always)]
fn schrage_pick(r: &[u32], q: &[u32], done: &[bool], t: u32) -> usize {
    let mut pick = usize::MAX;
    let mut best_q = 0u32;
    for i in 0..r.len() {
        let (ri, qi, used) = unsafe { (*r.get_unchecked(i), *q.get_unchecked(i), *done.get_unchecked(i)) };
        let take = (!used) & (ri <= t) & ((pick == usize::MAX) | (qi > best_q));
        let mask = 0usize.wrapping_sub(take as usize);
        pick = (pick & !mask) | (i & mask);
        let mask = 0u32.wrapping_sub(take as u32);
        best_q = (best_q & !mask) | (qi & mask);
    }
    pick
}

fn sbp_schrage(r: &[u32], p: &[u32], q: &[u32], done: &mut Vec<bool>, order: &mut Vec<usize>) -> u32 {
    let k = r.len();
    debug_assert_eq!(q.len(), k);
    debug_assert_eq!(p.len(), k);
    done.clear();
    done.resize(k, false);
    order.clear();
    let mut t = u32::MAX;
    for &ri in r { t = t.min(ri); }
    let mut value = 0u32;
    for _ in 0..k {
        let mut pick = schrage_pick(r, q, done, t);
        if pick == usize::MAX {
            let mut nt = u32::MAX;
            for (&ri, &used) in r.iter().zip(done.iter()) {
                let mask = 0u32.wrapping_sub(used as u32);
                nt = nt.min(ri | mask);
            }
            if nt == u32::MAX { break; }
            t = nt;
            pick = schrage_pick(r, q, done, t);
            if pick == usize::MAX { break; }
        }
        done[pick] = true;
        order.push(pick);
        let e = t.saturating_add(p[pick]);
        let c = e.saturating_add(q[pick]);
        if c > value { value = c; }
        t = e;
    }
    value
}

fn sbp_carlier_with_budget(r0: &[u32], p: &[u32], q0: &[u32], cb: &mut CarlierBuf, node_budget: usize) -> Option<u32> {
    let k = r0.len();
    if k < 2 { return None; }
    cb.best_order.clear();
    let mut ub = u32::MAX;
    let mut nodes = 0usize;
    let starts = &mut cb.starts;
    starts.clear();
    let mut stack: Vec<(Vec<u32>, Vec<u32>)> = Vec::with_capacity(16);
    stack.push((r0.to_vec(), q0.to_vec()));

    while let Some((r, q)) = stack.pop() {
        if nodes >= node_budget { break; }
        nodes += 1;
        let f = sbp_schrage(&r, p, &q, &mut cb.done, &mut cb.order);
        let true_val = sbp_eval_order(cb.order.iter().copied(), r0, p, q0);
        if true_val < ub {
            ub = true_val;
            cb.best_order.clear();
            cb.best_order.extend_from_slice(&cb.order);
        }
        if cb.order.len() != k { continue; }

        starts.clear();
        let mut t = 0u32;
        let mut pos_star = usize::MAX;
        for (pos, &i) in cb.order.iter().enumerate() {
            let (ri, pi, qi) = unsafe { (*r.get_unchecked(i), *p.get_unchecked(i), *q.get_unchecked(i)) };
            let s = t.max(ri);
            starts.push(s);
            t = s.saturating_add(pi);
            let mask = 0usize.wrapping_sub((t.saturating_add(qi) == f) as usize);
            pos_star = (pos_star & !mask) | (pos & mask);
        }
        if pos_star == usize::MAX { continue; }

        let mut a = pos_star;
        while a > 0 {
            let prev = cb.order[a - 1];
            if starts[a] != starts[a - 1].saturating_add(p[prev]) { break; }
            a -= 1;
        }
        let q_star = q[cb.order[pos_star]];
        let mut pos_c = usize::MAX;
        let mut pos = pos_star;
        while pos > a {
            pos -= 1;
            if q[cb.order[pos]] < q_star { pos_c = pos; break; }
        }
        if pos_c == usize::MAX { continue; }

        let c = cb.order[pos_c];
        let mut r_min = u32::MAX;
        let mut q_min = u32::MAX;
        let mut p_sum = 0u32;
        for &i in &cb.order[(pos_c + 1)..=pos_star] {
            let (ri, pi, qi) = unsafe { (*r.get_unchecked(i), *p.get_unchecked(i), *q.get_unchecked(i)) };
            r_min = r_min.min(ri);
            q_min = q_min.min(qi);
            p_sum = p_sum.saturating_add(pi);
        }
        if r_min == u32::MAX || q_min == u32::MAX { continue; }

        let h_j = r_min.saturating_add(p_sum).saturating_add(q_min);
        let r_min2 = if r[c] < r_min { r[c] } else { r_min };
        let q_min2 = if q[c] < q_min { q[c] } else { q_min };
        let h_jc = r_min2.saturating_add(p_sum).saturating_add(p[c]).saturating_add(q_min2);
        let lb = if h_j > h_jc { h_j } else { h_jc };
        if lb >= ub { continue; }
        if stack.len() + 2 > 2 * node_budget { continue; }

        let forced_q = q_min.saturating_add(p_sum);
        if forced_q > q[c] {
            let mut q2 = q.clone();
            q2[c] = forced_q;
            stack.push((r.clone(), q2));
        }
        let forced_r = r_min.saturating_add(p_sum);
        if forced_r > r[c] {
            let mut r2 = r.clone();
            r2[c] = forced_r;
            stack.push((r2, q.clone()));
        }
    }
    if cb.best_order.len() == k { Some(ub) } else { None }
}

fn sbp_reoptimize_mode<const OLD: bool>(pre: &Pre, challenge: &Challenge, sol: &Solution, rounds: usize, node_budget: usize) -> Option<(Solution, u32)> {
    if rounds == 0 { return None; }
    let mut ds = build_disj_from_solution(pre, challenge, sol).ok()?;
    let mut buf = EvalBuf::new(ds.n);
    let (start_mk, mk_node) = eval_disj(&ds, &mut buf)?;
    let mut cur_mk = start_mk;
    let mut b = SbpBuf::new(ds.n);
    let mut cb = CarlierBuf::new();
    let mut saved_seq: Vec<usize> = Vec::new();
    let num_machines = challenge.num_machines.min(ds.machine_seq.len());
    let mut m_order: Vec<usize> = (0..num_machines).filter(|&m| ds.machine_seq[m].len() >= 3).collect();
    let mut load: Vec<u64> = vec![0u64; num_machines];
    for m in 0..num_machines {
        for &nd in &ds.machine_seq[m] { load[m] = load[m].saturating_add(ds.node_pt[nd] as u64); }
    }
    if OLD {
        m_order.sort_by(|&x, &y| load[y].cmp(&load[x]).then(x.cmp(&y)));
    } else {
        let mut critical_load = vec![0u64; num_machines];
        let mut node = if ds.n == 0 { NONE_USIZE } else { mk_node };
        while node != NONE_USIZE {
            let m = ds.node_machine[node];
            if m < num_machines {
                critical_load[m] = critical_load[m].saturating_add(ds.node_pt[node] as u64);
            }
            node = buf.best_pred[node];
        }
        m_order.sort_by(|&x, &y| critical_load[y].cmp(&critical_load[x])
            .then_with(|| load[y].cmp(&load[x])).then(x.cmp(&y)));
    }
    if !OLD {
        m_order.truncate(if ds.n <= 3000 { 8 } else if ds.n <= 8000 { 6 } else { 4 });
    }
    if m_order.is_empty() { return None; }

    for _ in 0..rounds {
        let mut improved = false;
        for &m in &m_order {
            let k = ds.machine_seq[m].len();
            if k < 3 { continue; }
            if !sbp_heads_tails_excl(&ds, m, &mut b) { continue; }
            b.load_machine(&ds, &ds.machine_seq[m]);
            let cur_val = sbp_eval_order(0..k, &b.r, &b.p, &b.q);
            let Some(val) = sbp_carlier_with_budget(&b.r, &b.p, &b.q, &mut cb, if OLD { 600 } else { node_budget }) else { continue };
            if val >= cur_val { continue; }
            saved_seq.clear();
            saved_seq.extend_from_slice(&ds.machine_seq[m]);
            for pos in 0..k { ds.machine_seq[m][pos] = b.nodes[cb.best_order[pos]]; }
            match eval_disj(&ds, &mut buf) {
                Some((new_mk, _)) if new_mk < cur_mk => { cur_mk = new_mk; improved = true; }
                _ => {
                    ds.machine_seq[m].clear();
                    ds.machine_seq[m].extend_from_slice(&saved_seq);
                }
            }
        }
        if !improved { break; }
    }
    if cur_mk >= start_mk { return None; }
    let (final_mk, _) = eval_disj(&ds, &mut buf)?;
    if final_mk >= start_mk { return None; }
    Some((disj_to_solution(pre, &ds, &buf.start), final_mk))
}

fn sbp_construct_seed(pre: &Pre, challenge: &Challenge, template: &Solution, reopt_cycles: usize, node_budget: usize) -> Option<(Solution, u32)> {
    let mut ds = build_disj_from_solution(pre, challenge, template).ok()?;
    let n = ds.n;
    let num_machines = challenge.num_machines.min(ds.machine_seq.len());
    if num_machines == 0 { return None; }

    let mut members: Vec<Vec<usize>> = vec![Vec::new(); num_machines];
    let mut member_pos = vec![NONE_USIZE; n];
    for u in 0..n {
        let m = ds.node_machine[u];
        if m < num_machines { member_pos[u] = members[m].len(); members[m].push(u); }
    }
    for m in 0..num_machines {
        ds.machine_seq[m].clear();
        if members[m].len() < 2 { ds.machine_seq[m].extend_from_slice(&members[m]); }
    }

    let mut b = SbpBuf::new(n);
    let mut cb = CarlierBuf::new();
    let mut buf = EvalBuf::new(n);
    let mut sequenced: Vec<bool> = (0..num_machines).map(|m| members[m].len() < 2).collect();
    let mut fixed_order: Vec<usize> = Vec::with_capacity(num_machines);
    let mut pending = sequenced.iter().filter(|&&s| !s).count();
    let mut best_seq: Vec<usize> = Vec::new();
    let mut cur_seq: Vec<usize> = Vec::new();
    let mut saved_seq: Vec<usize> = Vec::new();

    while pending > 0 {
        let mut best_m = NONE_USIZE;
        let mut best_val = 0u32;
        for m in 0..num_machines {
            if sequenced[m] { continue; }
            if !sbp_heads_tails_excl(&ds, m, &mut b) { continue; }
            b.load_machine(&ds, &members[m]);
            let Some(val) = sbp_carlier_with_budget(&b.r, &b.p, &b.q, &mut cb, node_budget) else { continue };
            if cb.best_order.len() != b.nodes.len() { continue; }
            if best_m == NONE_USIZE || val > best_val {
                best_val = val;
                best_m = m;
                best_seq.clear();
                for &pos in cb.best_order.iter() { best_seq.push(b.nodes[pos]); }
            }
        }
        if best_m == NONE_USIZE { return None; }

        ds.machine_seq[best_m].clear();
        ds.machine_seq[best_m].extend_from_slice(&best_seq);
        if !sbp_heads_tails_excl(&ds, usize::MAX, &mut b) {
            ds.machine_seq[best_m].clear();
            if !sbp_heads_tails_excl(&ds, best_m, &mut b) { return None; }
            let mut order: Vec<usize> = members[best_m].clone();
            order.sort_by(|&x, &y| b.head[x].cmp(&b.head[y]).then(x.cmp(&y)));
            ds.machine_seq[best_m].clear();
            ds.machine_seq[best_m].extend_from_slice(&order);
            if !sbp_heads_tails_excl(&ds, usize::MAX, &mut b) { return None; }
        }
        sequenced[best_m] = true;
        fixed_order.push(best_m);
        pending -= 1;

        let cap = if reopt_cycles == 0 { num_machines } else { reopt_cycles.min(num_machines) };
        for _ in 0..cap {
            let mut changed = false;
            for i in 0..fixed_order.len() {
                let m2 = fixed_order[i];
                if ds.machine_seq[m2].len() < 3 { continue; }
                if !sbp_heads_tails_excl(&ds, m2, &mut b) { continue; }
                b.load_machine(&ds, &members[m2]);
                cur_seq.clear();
                for &nd in &ds.machine_seq[m2] {
                    let pos = member_pos[nd];
                    if b.nodes.get(pos).copied() != Some(nd) { return None; }
                    cur_seq.push(pos);
                }
                let cur_val = sbp_eval_order(cur_seq.iter().copied(), &b.r, &b.p, &b.q);
                let Some(val) = sbp_carlier_with_budget(&b.r, &b.p, &b.q, &mut cb, node_budget) else { continue };
                if val >= cur_val { continue; }
                if cb.best_order.len() != b.nodes.len() { continue; }
                saved_seq.clear();
                saved_seq.extend_from_slice(&ds.machine_seq[m2]);
                ds.machine_seq[m2].clear();
                for &pos in cb.best_order.iter() { ds.machine_seq[m2].push(b.nodes[pos]); }
                if !sbp_heads_tails_excl(&ds, usize::MAX, &mut b) {
                    ds.machine_seq[m2].clear();
                    ds.machine_seq[m2].extend_from_slice(&saved_seq);
                } else {
                    changed = true;
                }
            }
            if !changed { break; }
        }
    }

    let (mk, _) = eval_disj(&ds, &mut buf)?;
    Some((disj_to_solution(pre, &ds, &buf.start), mk))
}

const CONSTRUCT_POOL_CAP: usize = 15;
const K_HI: usize = 6;

fn record(best_mk: &mut u32, best: &mut Solution, sol: &Solution, mk: u32, save: &dyn Fn(&Solution) -> Result<()>) -> Result<bool> {
    if mk < *best_mk {
        *best_mk = mk;
        *best = sol.clone();
        save(sol)?;
        return Ok(true);
    }
    Ok(false)
}

fn pick_competitive_alternative_seed(
    pre: &Pre,
    num_machines: usize,
    top: &[(Solution, u32)],
) -> Option<usize> {
    if top.len() < 2 { return None; }
    let best_mk = top[0].1;
    let quality_band = ((best_mk as f64) * (0.008 + 0.008 * pre.jobshopness))
        .max(pre.avg_op_min * 2.0) as u32;
    let keys: Vec<Vec<u32>> = top.iter().map(|(sol, _)| ts_seed_key(pre, num_machines, sol)).collect();
    let min_distance = ((keys[0].len() / 50).max(4)) as u32;
    let mut chosen: Option<usize> = None;
    let mut chosen_distance = 0u32;
    for i in 1..top.len() {
        if top[i].1 > best_mk.saturating_add(quality_band) { continue; }
        let distance = ts_seed_key_distance(&keys[0], &keys[i]);
        if distance < min_distance { continue; }
        let better = match chosen {
            None => true,
            Some(previous) => {
                distance > chosen_distance
                    || (distance == chosen_distance && top[i].1 < top[previous].1)
            }
        };
        if better {
            chosen = Some(i);
            chosen_distance = distance;
        }
    }
    chosen
}

fn pick_diverse_ts_seeds(
    pre: &Pre,
    num_machines: usize,
    top: &[(Solution, u32)],
    n_best: usize,
    n_diverse: usize,
) -> Vec<usize> {
    let pool_len = top.len();
    if pool_len == 0 { return Vec::new(); }
    let n_best = n_best.min(pool_len);
    let mut picked: Vec<usize> = (0..n_best).collect();
    let want = (n_best + n_diverse).min(pool_len);
    if picked.len() >= want { return picked; }
    let keys: Vec<Vec<u32>> = top.iter().map(|(s, _)| ts_seed_key(pre, num_machines, s)).collect();
    let mut taken = vec![false; pool_len];
    for &i in &picked { taken[i] = true; }
    let mut min_d = vec![u32::MAX; pool_len];
    for i in 0..pool_len {
        if taken[i] { continue; }
        for &p in &picked {
            let d = ts_seed_key_distance(&keys[p], &keys[i]);
            if d < min_d[i] { min_d[i] = d; }
        }
    }
    while picked.len() < want {
        let mut best: Option<usize> = None;
        let mut best_d = 0u32;
        for i in 0..pool_len {
            if taken[i] { continue; }
            if best.is_none() || min_d[i] > best_d {
                best = Some(i);
                best_d = min_d[i];
            }
        }
        let Some(b) = best else { break };
        picked.push(b);
        taken[b] = true;
        for i in 0..pool_len {
            if taken[i] { continue; }
            let d = ts_seed_key_distance(&keys[b], &keys[i]);
            if d < min_d[i] { min_d[i] = d; }
        }
    }
    picked
}

fn apply_sbp_incumbent(
    pre: &Pre,
    challenge: &Challenge,
    best_solution: &mut Solution,
    best_makespan: &mut u32,
    save_solution: &dyn Fn(&Solution) -> Result<()>,
    node_budget: usize, last_input: &mut Option<u32>,
) -> Result<bool> {
    if *last_input == Some(*best_makespan) { return Ok(false); }
    debug_assert!(last_input.map_or(true, |mk| *best_makespan < mk));
    *last_input = Some(*best_makespan);
    let Some((sol, mk)) = sbp_reoptimize_mode::<false>(pre, challenge, best_solution, super::SBP_INC_ROUNDS, node_budget) else {
        return Ok(false);
    };
    if !record(best_makespan, best_solution, &sol, mk, save_solution)? { return Ok(false); }
    Ok(true)
}

fn run_old_final(
    bound: &super::BoundState, pre: &Pre, challenge: &Challenge,
    best_solution: &mut Solution, best_makespan: &mut u32,
    tenure: usize,
    save: &dyn Fn(&Solution) -> Result<()>,
    js_x: usize,
) -> Result<()> {
    let iters = 550_000 * js_x / 100;
    if let Some((sol, mk)) = tabu_search_phase_impl::<false, false>(bound, pre, challenge, best_solution, iters, tenure, 0, save, *best_makespan, 0, 0, None)? {
        record(best_makespan, best_solution, &sol, mk, save)?;
    }
    bound.check_triage()?;
    if let Some((sol, mk)) = sbp_reoptimize_mode::<true>(pre, challenge, best_solution, 2, 600) {
        record(best_makespan, best_solution, &sol, mk, save)?;
    }
    Ok(())
}



fn solve_opt_tail<const EXTRA: bool>(
    bound: &super::BoundState,
    pre: &Pre,
    challenge: &Challenge,
    save_solution: &dyn Fn(&Solution) -> Result<()>,
    greedy_sol: &Solution,
    mut best_solution: Solution,
    mut best_makespan: u32,
    top_solutions: Vec<(Solution, u32)>,
    js_x: usize,
    js_tx: u64,
    js_xs: u64,
    js_nb: usize,
) -> Result<()> {
    bound.check_triage()?;
    let node_budget = if js_nb == 0 { SBP_NODE_BUDGET } else { js_nb };
    let mut last_sbp_input = None;
    let ts_tenure = ((pre.total_ops as f64).sqrt() as usize * (100 + (pre.load_cv * 60.0) as usize) / 100).clamp(8, 24);
    let mut picked = pick_diverse_ts_seeds(pre, challenge.num_machines, &top_solutions, 2, super::DIVERSE_STARTS);
    if pre.total_ops <= 5000 {
        if let Some(idx) = pick_competitive_alternative_seed(pre, challenge.num_machines, &top_solutions) {
            if !picked.contains(&idx) { picked.push(idx); }
        }
    }
    for &idx in &picked {
        if let Some((sol, mk)) = tabu_search_phase(bound, pre, challenge, &top_solutions[idx].0, super::START_ITERS * js_x / 100, ts_tenure, 0, save_solution, best_makespan, 0)? {
            record(&mut best_makespan, &mut best_solution, &sol, mk, save_solution)?;
        }
    }
    let mut sbp_seeds: Vec<(Solution, u32)> = Vec::new();
    for cycles in super::SBP_SEED_CYCLES {
        bound.check_triage()?;
        if let Some((sol, mk)) = sbp_construct_seed(pre, challenge, greedy_sol, cycles, node_budget) {
            record(&mut best_makespan, &mut best_solution, &sol, mk, save_solution)?;
            if let Some((_, previous_mk)) = sbp_seeds.last() {
                if mk == *previous_mk {
                    let k0 = ts_seed_key(pre, challenge.num_machines, &sbp_seeds[0].0);
                    let k1 = ts_seed_key(pre, challenge.num_machines, &sol);
                    if ts_seed_key_distance(&k0, &k1) == 0 { continue; }
                }
            }
            sbp_seeds.push((sol, mk));
        }
    }
    for (seed, _) in &sbp_seeds {
        if let Some((sol, mk)) = tabu_search_phase(bound, pre, challenge, seed, super::SEED_ITERS * js_x / 100, ts_tenure, 0, save_solution, best_makespan, 0)? {
            record(&mut best_makespan, &mut best_solution, &sol, mk, save_solution)?;
        }
    }
    bound.check_triage()?;
    apply_sbp_incumbent(pre, challenge, &mut best_solution, &mut best_makespan, save_solution, node_budget, &mut last_sbp_input)?;
    if let Some((sol, mk)) = tabu_search_phase(bound, pre, challenge, &best_solution, super::FINAL_ITERS * js_x / 100, ts_tenure, 0, save_solution, best_makespan, 0)? {
        record(&mut best_makespan, &mut best_solution, &sol, mk, save_solution)?;
    }
    bound.check_triage()?;
    if apply_sbp_incumbent(pre, challenge, &mut best_solution, &mut best_makespan, save_solution, node_budget, &mut last_sbp_input)? {
        if let Some((sol, mk)) = tabu_search_phase(bound, pre, challenge, &best_solution, super::SBP_INC_ITERS * js_x / 100, ts_tenure, 0, save_solution, best_makespan, 0)? {
            record(&mut best_makespan, &mut best_solution, &sol, mk, save_solution)?;
        }
        bound.check_triage()?;
        apply_sbp_incumbent(pre, challenge, &mut best_solution, &mut best_makespan, save_solution, node_budget, &mut last_sbp_input)?;
    }
    bound.check_triage()?;
    if pre.total_ops <= 3000 && challenge.num_machines <= 80 {
        let total_iters = super::DEEP_ITERS * js_x / 100;
        let deep_iters = total_iters;
        debug_assert!(deep_iters > 0);
        let seed = best_solution.clone();
        if let Some((sol, mk)) = tabu_search_phase(bound, pre, challenge, &seed, deep_iters, ts_tenure, 300_000 * js_x / 100, save_solution, best_makespan, 0)? {
            record(&mut best_makespan, &mut best_solution, &sol, mk, save_solution)?;
        }
        bound.check_triage()?;
        apply_sbp_incumbent(pre, challenge, &mut best_solution, &mut best_makespan, save_solution, node_budget, &mut last_sbp_input)?;
    }
    bound.check_triage()?;
    if (best_makespan as u64) > bound.lb {
        run_old_final(bound, pre, challenge, &mut best_solution, &mut best_makespan, ts_tenure, save_solution, js_x)?;
    }
    let mut pass_id = 0usize;
    if let Some(triage) = bound.triage.filter(|t| js_tx > 0 && t.uncertain() && (best_makespan as u64) > bound.lb
        && !(EXTRA && js_xs == 1 && t.window.map_or(false, |(_, whi, _)| {
            let threshold = t.xq.map_or(t.bar as i128 + whi as i128, |xq| xq as i128);
            t.quality(best_makespan).map_or(false, |q| (q as i128) >= threshold)
        }))) {
        let deep = (super::DEEP_ITERS * js_x / 100) as u128;
        let slice = super::FINAL_ITERS * js_x / 100;
        let mut total = (deep * js_tx as u128 / 100).min(usize::MAX as u128) as usize;
        let mut done = 0usize;
        let mut checked = false;
        while (best_makespan as u64) > bound.lb {
            if triage.level.map_or(false, |target| {
                triage.quality(best_makespan).map_or(false, |q| q as i128 >= target)
            }) { break; }
            if !checked && total - done < slice {
                let extend = triage.window.map_or(false, |(wlo, whi, tw)| {
                    tw > js_tx && triage.in_window(best_makespan, wlo, whi)
                });
                if extend {
                    let (_, _, tw) = triage.window.unwrap();
                    total = (deep * tw as u128 / 100).min(usize::MAX as u128) as usize;
                }
                checked = true;
            }
            if done == total { break; }
            debug_assert!(done < total && done % slice == 0);
            let iters = (total - done).min(slice);
            done += iters;
            pass_id += 1;
            if let Some((sol, mk)) = tabu_search_phase_impl::<true, true>(bound, pre, challenge, &best_solution, iters, ts_tenure, 0, save_solution, best_makespan, pass_id, 0, triage.level)? {
                record(&mut best_makespan, &mut best_solution, &sol, mk, save_solution)?;
            }
        }
    }
    bound.check_triage()?;
    bound.check_triage()?;
    bound.check_triage()?;
    save_solution(&best_solution)?;
    Ok(())
}


pub fn solve<const EXTRA: bool>(
    challenge: &Challenge,
    save_solution: &dyn Fn(&Solution) -> Result<()>,
    pre: &Pre,
    js_x: usize,
    js_tx: u64,
    js_xs: u64,
    js_nr: usize, js_nb: usize,
    triage: Option<&super::super::Triage<'_>>,
) -> Result<bool> {
    let bound = super::BoundState::new(pre, challenge.num_machines, triage);
    let guarded = |sol: &Solution| -> Result<()> {
        save_solution(sol)?;
        if bound.offer(pre, sol) { return Err(anyhow::Error::new(super::BoundReached)); }
        Ok(())
    };
    let result = solve_inner::<EXTRA>(&bound, challenge, &guarded, pre, js_x, js_tx, js_xs, js_nr, js_nb);
    match result {
        Err(e) if e.downcast_ref::<super::BoundReached>().is_some() => Ok(true),
        other => other.map(|()| false),
    }
}

fn solve_inner<const EXTRA: bool>(
    bound: &super::BoundState, challenge: &Challenge,
    save_solution: &dyn Fn(&Solution) -> Result<()>, pre: &Pre,
    js_x: usize,
    js_tx: u64,
    js_xs: u64,
    js_nr: usize, js_nb: usize,
) -> Result<()> {
    let (greedy_sol, greedy_mk) = run_simple_greedy_baseline(challenge, pre)?;
    save_solution(&greedy_sol)?;

    let mut rng = SmallRng::from_seed(challenge.seed);
    let mut best_makespan = greedy_mk;
    let mut best_solution: Solution = greedy_sol.clone();
    let mut top_solutions: Vec<(Solution, u32)> = Vec::new();
    push_top_solutions(&mut top_solutions, &greedy_sol, greedy_mk, CONSTRUCT_POOL_CAP);
    let target_margin: u32 = ((pre.avg_op_min * (0.9 + 0.6 * pre.jobshopness)).max(1.0)) as u32;

    let mut ranked: Vec<(Rule, u32, Solution)> = Vec::with_capacity(RULES.len());
    for &rule in &RULES {
        let (sol, mk) = construct_solution_conflict(challenge, pre, rule, 0, None, &mut rng, None)?;
        record(&mut best_makespan, &mut best_solution, &sol, mk, save_solution)?;
        push_top_solutions(&mut top_solutions, &sol, mk, CONSTRUCT_POOL_CAP);
        ranked.push((rule, mk, sol));
    }
    ranked.sort_by_key(|x| x.1);
    let r0 = ranked[0].0;
    let r1 = ranked.get(1).map(|x| x.0).unwrap_or(r0);
    let r2 = ranked.get(2).map(|x| x.0).unwrap_or(r1);
    let mut rule_best: Vec<u32> = vec![u32::MAX; RULES.len()];
    let mut rule_tries: Vec<u32> = vec![0u32; RULES.len()];
    for (rr, mk, _) in &ranked {
        let idx = rule_idx(*rr);
        rule_best[idx] = rule_best[idx].min(*mk);
        rule_tries[idx] = rule_tries[idx].saturating_add(1);
    }

    let base = &ranked[0].2;
    let mut learned_jb = job_bias_from_solution(pre, base);
    let mut learned_mp = machine_penalty_from_solution(pre, base, challenge.num_machines);
    let mut learn_updates_left = 4usize;
    let mut stuck: usize = 0;
    let num_restarts = if js_nr == 0 { NUM_RESTARTS } else { js_nr };
    for r in 0..num_restarts {
        let late = r >= (num_restarts * 2) / 3;
        let (k_min, k_max) = if stuck > 170 { (4usize, K_HI) } else if stuck > 90 { (3usize, K_HI) } else if stuck > 35 { (2usize, K_HI) } else { (2usize, K_HI.min(4)) };
        let rule = if r < 35 {
            let u: f64 = rng.gen();
            if u < 0.52 { r0 } else if u < 0.80 { r1 } else if u < 0.92 { r2 } else { RULES[rng.gen_range(0..RULES.len())] }
        } else {
            choose_rule_bandit(&mut rng, &rule_best, &rule_tries, best_makespan, target_margin, stuck, late)
        };
        let k = rng.gen_range(k_min..=k_max);
        let learn_base = (0.08 + 0.22 * pre.jobshopness).clamp(0.05, 0.42);
        let learn_boost = (1.0 + 0.35 * ((stuck as f64) / 120.0).clamp(0.0, 1.0)).clamp(1.0, 1.35);
        let learn_p = (learn_base * learn_boost).clamp(0.0, 0.60);
        let use_learn = rng.gen::<f64>() < learn_p;
        let target = if best_makespan >= u32::MAX / 2 {
            None
        } else { Some(best_makespan.saturating_add(target_margin)) };
        let guidance: Guidance = if use_learn { Some((&learned_jb, &learned_mp)) } else { None };
        let (sol, mk) = construct_solution_conflict(challenge, pre, rule, k, target, &mut rng, guidance)?;
        let ridx = rule_idx(rule);
        rule_tries[ridx] = rule_tries[ridx].saturating_add(1);
        rule_best[ridx] = rule_best[ridx].min(mk);
        if record(&mut best_makespan, &mut best_solution, &sol, mk, save_solution)? {
            stuck = 0;
            if learn_updates_left > 0 {
                learned_jb = job_bias_from_solution(pre, &sol);
                learned_mp = machine_penalty_from_solution(pre, &sol, challenge.num_machines);
                learn_updates_left -= 1;
            }
        } else {
            stuck = stuck.saturating_add(1);
        }
        push_top_solutions(&mut top_solutions, &sol, mk, CONSTRUCT_POOL_CAP);
    }

    let mut refine_results: Vec<(Solution, u32)> = Vec::new();
    for (base_sol, _) in top_solutions.iter() {
        let jb = job_bias_from_solution(pre, base_sol);
        let mp = machine_penalty_from_solution(pre, base_sol, challenge.num_machines);
        let anti_jb = invert_job_bias_guidance(&jb);
        let anti_mp = invert_machine_penalty_guidance(&mp);
        let target_ls = if best_makespan >= u32::MAX / 2 {
            None
        } else { Some(best_makespan.saturating_add(target_margin / 2)) };
        for attempt in 0..super::REFINE_TRIES {
            let use_anti = attempt % 2 == 1;
            let rule = match attempt { 0 => r0, 1 => Rule::Adaptive, 2 => Rule::BnHeavy, 3 => Rule::EndTight, 4 => Rule::Regret, 5 => Rule::CriticalPath, 6 => Rule::EarlyEnd, 7 => Rule::MostWork, _ => r1 };
            let k = match attempt % 4 { 0 => 2, 1 => 3, 2 => 4, _ => 2 }.min(K_HI);
            let guidance: Guidance = if use_anti { Some((&anti_jb, &anti_mp)) } else { Some((&jb, &mp)) };
            let (sol, mk) = construct_solution_conflict(challenge, pre, rule, k, target_ls, &mut rng, guidance)?;
            record(&mut best_makespan, &mut best_solution, &sol, mk, save_solution)?;
            refine_results.push((sol, mk));
        }
    }
    for (sol, mk) in refine_results { push_top_solutions(&mut top_solutions, &sol, mk, CONSTRUCT_POOL_CAP); }

    solve_opt_tail::<EXTRA>(bound, pre, challenge, save_solution, &greedy_sol, best_solution, best_makespan, top_solutions, js_x, js_tx, js_xs, js_nb)
}
}

pub mod solver {
use anyhow::Result;
use tig_challenges::job_scheduling::*;

use super::preprocess::build_pre;
use super::job_shop;

pub fn solve_challenge(challenge: &Challenge, save_solution: &dyn Fn(&Solution) -> Result<()>, js_x: usize, js_tx: u64, js_xs: u64, js_nr: usize, js_nb: usize, triage: Option<&super::super::Triage<'_>>) -> Result<bool> {
    let pre = build_pre(challenge)?;
    if js_xs == 0 {
        job_shop::solve::<false>(challenge, save_solution, &pre, js_x, js_tx, js_xs, js_nr, js_nb, triage)
    } else {
        job_shop::solve::<true>(challenge, save_solution, &pre, js_x, js_tx, js_xs, js_nr, js_nb, triage)
    }
}
}
}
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

