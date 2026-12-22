// grid_lumen - energy arbitrage: water-value tables per battery plus an exact network LP per step.
//
// 1. Price model. The real-time price at node i, step t is
//      p = da[t][i] * (1 + sigma * xi) + 20 * zeta * C + da[t][i] * X * J,   clamped to [-200, 5000]
//    with xi ~ N(0,1), zeta = max(z',0), C ~ Bernoulli(q[t][i]), J ~ Bernoulli(rho), X ~ Pareto(alpha).
//    q[t][i] is the probability that a line next to node i fires its congestion indicator, computed from the
//    exogenous flows of step t-1. The model is discretised per (t, node) into conditional-mean atoms.
// 2. Value tables. For every battery a backward stochastic DP on a state-of-charge grid gives V_t(x). For an
//    observed price the step decision is a pair of thresholds on the slope of V_{t+1}, so the expectation over
//    prices is accumulated exactly for the piecewise-linear V.
// 3. Deliverability. The tables use the power each battery can move alone past the exogenous flows, and congestion
//    charges estimated from Monte Carlo rollouts of the policy itself (prices from the model above, fleet stepped
//    through the network LP), split by the common price factor. A few rounds of rollouts -> charges -> tables.
// 4. Step decision. Each battery's optimum comes from the thresholds. If the fleet violates a line, an LP over
//    the piecewise-linear value segments (bounded dual simplex, constraint generation on violated lines)
//    maximises step revenue + continuation value under all line limits.
// 5. Refresh. Several times during the day the congestion charges of the remaining steps are re-estimated by
//    rollouts from the actual fleet state and the tables of the remaining steps are rebuilt.
// 6. Endgame. Over the last few steps one LP over all remaining steps (observed price now, expected prices
//    later, all line and state-of-charge limits) sets the action.
// 7. Large fleets. Fewer rollouts and value segments per step LP, a per-step discount on stored energy, a
//    capped number of dual simplex iterations inside the rollouts, and antithetic rollout pairs.
// 8. Banks. In very large fleets, batteries at electrically similar nodes are run as one aggregate battery in
//    the rollouts; each member reads its congestion charge from the bank LP's line prices at its own node.
//
// The hot loops (tables, rollouts, step LP) are written once over a four-lane vector type and run on AVX2 registers
// when the CPU has them. Work arrays are padded so that every loop runs over whole blocks.
// Deterministic; randomness comes from the instance seed. No threads or clocks.
use anyhow::Result;
use serde_json::{Map, Value};
use rand::{rngs::SmallRng, Rng, SeedableRng};
use core::cell::RefCell;
use tig_challenges::energy_arbitrage::*;

const DT: f64 = 0.25;
const TX: f64 = 0.25;
const PRICE_MIN: f64 = -200.0;
const PRICE_MAX: f64 = 5000.0;
const CONG_PREMIUM: f64 = 20.0;
const CONG_TAU: f64 = 0.9;
const HALF_NORMAL: f64 = 0.398_942_280_401_432_7;
// copies of the first / last table value stored in front of and behind every table row
const PAD: usize = 8;
const RMAX: usize = 48;

#[derive(Clone, Debug)]
pub struct Params {
    pub grid: usize,
    pub grid_ro: usize,
    pub zbins: usize,
    pub ebins: usize,
    pub ebins_cong: usize,
    pub nz: usize,
    pub jbins: usize,
    pub rounds: usize,
    pub rollouts: usize,
    pub anti: bool,
    pub endgame: usize,
    pub sprior: f64,
    pub sdamp: f64,
    pub sscale: f64,
    pub cfloor: f64,
    pub nend: usize,
    pub fend: f64,
    pub disc: f64,
    pub refresh: usize,
    pub rf_rollouts: usize,
    pub rf_blend: f64,
    pub rf_far: f64,
    pub rf_tau: f64,
    pub rf_pow: f64,
    pub rkeep: usize,
    pub lp_iter_cap: usize,
    pub it_short: usize,
    pub ro_cap: usize,
    pub live_stride: usize,
    pub bjam: f64,
    pub bfrac: f64,
}

fn hp_usize(hp: &Option<Map<String, Value>>, k: &str, d: usize) -> usize {
    hp.as_ref().and_then(|m| m.get(k)).and_then(|v| v.as_u64()).map(|v| v as usize).unwrap_or(d)
}
fn hp_f64(hp: &Option<Map<String, Value>>, k: &str, d: f64) -> f64 {
    hp.as_ref().and_then(|m| m.get(k)).and_then(|v| v.as_f64()).unwrap_or(d)
}
fn hp_bool(hp: &Option<Map<String, Value>>, k: &str, d: bool) -> bool {
    hp.as_ref().and_then(|m| m.get(k)).and_then(|v| v.as_bool()).unwrap_or(d)
}

impl Params {
    pub fn new(ch: &Challenge, hp: &Option<Map<String, Value>>) -> Self {
        let m = ch.num_batteries;
        Params {
            grid: hp_usize(hp, "grid", 51).clamp(11, 81),
            grid_ro: hp_usize(hp, "grid_ro", 11).clamp(11, 81),
            zbins: hp_usize(hp, "zbins", if m > 30 { 1 } else { 2 }).clamp(1, 8),
            ebins: hp_usize(hp, "ebins", 4).clamp(1, 16),
            ebins_cong: hp_usize(hp, "ebins_cong", if m > 30 { 2 } else { 1 }).clamp(1, 8),
            nz: hp_usize(hp, "nz", if m > 30 { 1 } else { 2 }).clamp(1, 8),
            jbins: hp_usize(hp, "jbins", 2),
            rounds: hp_usize(hp, "rounds", if m > 50 && m <= 80 { 3 } else { 4 }),
            rollouts: hp_usize(hp, "rollouts", if m > 80 { 1 } else if m > 30 { 2 } else if m > 10 { 3 } else { 4 }).max(1),
            anti: hp_bool(hp, "anti", m > 30),
            endgame: hp_usize(hp, "endgame", if m > 50 { 0 } else if m > 30 { 3 } else if m > 10 { 6 } else { 5 }),
            sprior: hp_f64(hp, "sprior", if m > 30 { 0.1 } else { 0.5 }),
            sdamp: hp_f64(hp, "sdamp", if m > 30 { 0.9 } else if m > 10 { 0.7 } else { 0.6 }),
            sscale: hp_f64(hp, "sscale", if m > 80 { 0.95 } else if m > 50 { 0.93 } else if m > 30 { 0.91 } else if m > 10 { 0.92 } else { 0.93 }),
            cfloor: hp_f64(hp, "cfloor", if m > 80 { 0.35 } else { 0.5 }),
            nend: hp_usize(hp, "nend", 12),
            fend: hp_f64(hp, "fend", 0.8),
            disc: hp_f64(hp, "disc", if m > 80 { 0.996 } else if m > 50 { 0.998 } else if m > 30 { 0.999 } else { 1.0 }).clamp(0.9, 1.0),
            refresh: hp_usize(hp, "refresh", if m > 30 { 10 } else if m > 10 { 8 } else { 5 }),
            rf_rollouts: hp_usize(hp, "rf_rollouts", if m > 80 { 2 } else { 0 }),
            rf_blend: hp_f64(hp, "rf_blend", if m > 80 { 0.7 } else if m > 30 { 0.6 } else if m > 10 { 0.65 } else { 0.5 }),
            rf_far: hp_f64(hp, "rf_far", if m > 80 { 0.8 } else { -1.0 }),
            rf_tau: hp_f64(hp, "rf_tau", 24.0).max(1.0),
            rf_pow: hp_f64(hp, "rf_pow", if m > 50 && m <= 80 { 1.5 } else if m > 30 && m <= 50 { 1.6 } else { 1.0 }).clamp(0.3, 3.0),
            rkeep: hp_usize(hp, "rkeep", 4),
            lp_iter_cap: hp_usize(hp, "lp_iter_cap", 20000),
            it_short: hp_usize(hp, "it_short", 400),
            ro_cap: hp_usize(hp, "ro_cap", if m > 30 { (m / 2).saturating_sub(20).max(10) } else { 0 }),
            live_stride: hp_usize(hp, "live_stride", if m > 30 { 2 } else { 1 }).max(1),
            bjam: hp_f64(hp, "bjam", 0.5),
            bfrac: hp_f64(hp, "bfrac", if m > 80 { 1.0 } else { 0.0 }),
        }
    }
}

pub fn help() {
    println!("grid_lumen: water-value tables per battery from a stochastic DP over the published price model, re-priced for");
    println!("line congestion by policy rollouts through the network LP; each step solves an exact LP over all line limits,");
    println!("with a multi-step LP over the last steps. All hyperparameters are optional; the defaults are recommended.");
}

pub fn solve_challenge(
    challenge: &Challenge,
    save_solution: &dyn Fn(&Solution) -> Result<()>,
    hyperparameters: &Option<Map<String, Value>>,
) -> Result<()> {
    let planner = RefCell::new(Planner::new(challenge, Params::new(challenge, hyperparameters)));
    let solution = challenge.grid_optimize(&|ch, st| Ok(planner.borrow_mut().act(ch, st)))?;
    save_solution(&solution)?;
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// Standard normal helpers
fn norm_pdf(x: f64) -> f64 {
    (-0.5 * x * x).exp() * 0.398_942_280_401_432_7
}
// Acklam's inverse normal CDF.
fn norm_ppf(p: f64) -> f64 {
    let a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02, 1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00];
    let b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02, 6.680131188771972e+01, -1.328068155288572e+01];
    let c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00, -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00];
    let d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00];
    let pl = 0.02425;
    if p <= 0.0 {
        return -40.0;
    }
    if p >= 1.0 {
        return 40.0;
    }
    if p < pl {
        let q = (-2.0 * p.ln()).sqrt();
        (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
    } else if p <= 1.0 - pl {
        let q = p - 0.5;
        let r = q * q;
        (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
    }
}
/// n equal-probability bins of N(0,1): conditional means (they preserve the mean; sum of weights = 1).
fn normal_bins(n: usize) -> Vec<f64> {
    let mut out = Vec::with_capacity(n);
    for k in 0..n {
        let pa = k as f64 / n as f64;
        let pb = (k + 1) as f64 / n as f64;
        let a = if k == 0 { f64::NEG_INFINITY } else { norm_ppf(pa) };
        let b = if k + 1 == n { f64::INFINITY } else { norm_ppf(pb) };
        let fa = if a.is_finite() { norm_pdf(a) } else { 0.0 };
        let fb = if b.is_finite() { norm_pdf(b) } else { 0.0 };
        out.push((fa - fb) * n as f64);
    }
    // rescale to unit variance (conditional means shrink the spread)
    let var: f64 = out.iter().map(|x| x * x).sum::<f64>() / n as f64;
    if var > 1e-12 {
        let s = 1.0 / var.sqrt();
        for x in out.iter_mut() {
            *x *= s;
        }
    }
    out
}
/// Half-normal |z| in n equal-probability bins: conditional means.
fn halfnormal_bins(n: usize) -> Vec<f64> {
    let mut out = Vec::with_capacity(n);
    for k in 0..n {
        // |z| quantile u -> z quantile 0.5 + u/2
        let pa = 0.5 + 0.5 * k as f64 / n as f64;
        let pb = 0.5 + 0.5 * (k + 1) as f64 / n as f64;
        let a = norm_ppf(pa);
        let b = if k + 1 == n { f64::INFINITY } else { norm_ppf(pb) };
        let fa = norm_pdf(a);
        let fb = if b.is_finite() { norm_pdf(b) } else { 0.0 };
        out.push((fa - fb) / (0.5 / n as f64));
    }
    out
}
/// Pareto(alpha) (support [1, inf)) in bins of the uniform: (conditional mean, probability). A jump more than doubles the
/// price, so nearly every jump asks for full discharge and two bins do; n > 2 selects a finer split.
fn pareto_bins(alpha: f64, n: usize) -> Vec<(f64, f64)> {
    let edges: &[f64] = if n <= 2 { &[0.0, 0.85, 1.0] } else { &[0.0, 0.3, 0.55, 0.75, 0.88, 0.95, 0.985, 0.996, 0.999, 1.0] };
    let e = 1.0 - 1.0 / alpha;
    let mut out = Vec::new();
    for w in edges.windows(2) {
        let (a, b) = (w[0], w[1]);
        let mean = if e.abs() < 1e-9 {
            // alpha == 1: E[X | U in [a,b]] = (ln(1-a) - ln(1-b)) / (b-a)
            ((1.0 - a).ln() - (1.0 - b).max(1e-300).ln()) / (b - a)
        } else {
            ((1.0 - a).powf(e) - (1.0 - b).powf(e)) / (e * (b - a))
        };
        out.push((mean, b - a));
    }
    out
}

// ---------------------------------------------------------------------------------------------
// Value tables, fleet rollouts and step decisions
/// Standard normal quantiles at i / 1024; the ends are set so that the outer cells keep their conditional mean.
fn normal_table() -> Vec<f64> {
    (0..=1024).map(|i| if i == 0 { -3.64 } else if i == 1024 { 3.64 } else { norm_ppf(i as f64 / 1024.0) }).collect()
}

// ---------------------------------------------------------------------------------------------
/// What one battery can do in one step, in table grid units: whole part and fraction of the full charge and
/// discharge moves, where their full-power regions start, and the moves as a share of the grid.
#[derive(Clone, Copy, Default)]
struct Move {
    sc: u32,
    sd: u32,
    oc: i32,
    od: i32,
    fc: f64,
    fd: f64,
    dc: f64,
    dd: f64,
}

/// Per-battery constants, one value per lane slot (padded to a multiple of 16 with idle batteries).
#[derive(Default)]
struct Fleet {
    // state of charge -> table coordinate: x = soc * xa - xb
    xa: Vec<f64>,
    xb: Vec<f64>,
    // power per unit of x
    kc: Vec<f64>,
    kd: Vec<f64>,
    // price -> slope of V: tau = (p + TX) * tc, (p - TX) * td
    tc: Vec<f64>,
    td: Vec<f64>,
    smin: Vec<f64>,
    smax: Vec<f64>,
    pc: Vec<f64>,
    pd: Vec<f64>,
    // MWh -> MW of a full step, and back
    ca: Vec<f64>,
    da: Vec<f64>,
    ec: Vec<f64>,
    ed: Vec<f64>,
    cap: Vec<f64>,
    // degradation per MW^2
    dg: Vec<f64>,
}

/// State and results of one policy step, per battery.
#[derive(Default)]
struct StepWork {
    soc: Vec<f64>,
    price: Vec<f64>,
    x0: Vec<f64>,
    lo: Vec<f64>,
    hi: Vec<f64>,
    xc: Vec<f64>,
    xd: Vec<f64>,
    v0: Vec<f64>,
    vdn: Vec<f64>,
    vup: Vec<f64>,
    f: Vec<f64>,
    // congestion charge on the battery's injection
    pi: Vec<f64>,
    node_p: Vec<f64>,
    eps: Vec<f64>,
}

pub struct Planner {
    params: Params,
    h: usize,
    m: usize,
    mp: usize, // m rounded up to a multiple of 16
    nl: usize,
    nlp: usize, // number of lines rounded up to a multiple of 8
    n: usize, // grid points in use
    w: usize, // table row length: n points and the copies on both sides
    fleet: Fleet,
    base: Vec<f64>, // exogenous line flows, nlp per step
    lim: Vec<f64>,
    ptb: Vec<f64>, // line coefficients per battery, rows of nlp
    ptl: Vec<f64>, // line coefficients per line, rows of mp
    // tab[(t * m + b) * w + PAD + k] = V_t(x_k) for battery b scaled to unit capacity, t = 1..=h
    tab: Vec<f64>,
    // shift[(t * nz + z) * mp + b]: expected congestion charge ($/MWh) on battery b's injection at step t, price bin z
    shift: Vec<f64>,
    est: Vec<f64>,
    // price atoms per step, battery and price bin: blocks of four prices, four weights
    atoms: Vec<f64>,
    alen: usize,
    acnt: Vec<u32>,
    // deliverable share of full power (charge, discharge) per step and battery; the same as grid moves
    share: Vec<(f64, f64)>,
    moves: Vec<Move>,
    // distinct battery nodes: price data per step for the rollouts
    nn: usize,
    node_of: Vec<u32>,
    nda: Vec<f64>,
    npc: Vec<f64>,
    qtab: Vec<f64>,
    sigma: f64,
    rho: f64,
    alpha: f64,
    exp_price: Vec<f64>, // expected price per battery over the last steps
    // battery with the same node (tables are equal)
    twin: Vec<u32>,
    // bank fleet: bank of each battery, its planner; charges at the members' nodes
    bank_of: Vec<usize>,
    bank: Option<Box<(Challenge, Planner)>>,
    kn: usize,
    knp: usize,
    ptm: Vec<f64>,
    mshift: Vec<f64>,
    mest: Vec<f64>,
    mnode_of: Vec<usize>,
    work: StepWork,
    lp: LpWork,
}

/// Grid of the table searches: power of two at or above the number of grid points.
fn span(n: usize) -> usize {
    if n <= 16 { 16 } else if n <= 64 { 64 } else { 128 }
}

impl Planner {
    pub fn new(ch: &Challenge, params: Params) -> Self {
        let mut pl = Self::setup(ch, params, &[]);
        if pl.params.bfrac > 0.0 {
            pl.use_banks(ch);
        } else {
            pl.set_grid(pl.params.grid_ro);
            pl.learn(ch);
            if pl.n != pl.params.grid {
                pl.set_grid(pl.params.grid);
                pl.build(1);
            }
        }
        pl
    }

    /// Instance data in padded arrays, price atoms, deliverable power. mnodes: extra nodes whose congestion charge is
    /// recorded in the rollouts (members of banks).
    fn setup(ch: &Challenge, params: Params, mnodes: &[usize]) -> Self {
        let (h, m) = (ch.num_steps, ch.num_batteries);
        let nl = ch.network.flow_limits.len();
        let nall = ch.network.num_nodes;
        let (mp, nlp) = ((m + 15) & !15, (nl + 7) & !7);
        let mut lim = vec![f64::INFINITY; (nl + 15) & !15];
        lim[..nl].copy_from_slice(&ch.network.flow_limits);
        let mut ptb = vec![0.0; m * nlp];
        let mut ptl = vec![0.0; nl * mp];
        let knp = (mnodes.len() + 15) & !15;
        let mut ptm = vec![0.0; nl * knp];
        let mut ptn = vec![0.0; nall * nlp];
        for (l, row) in ch.network.ptdf.iter().enumerate() {
            for (b, bat) in ch.batteries.iter().enumerate() {
                ptb[b * nlp + l] = row[bat.node];
                ptl[l * mp + b] = row[bat.node];
            }
            for (j, &nd) in mnodes.iter().enumerate() {
                ptm[l * knp + j] = row[nd];
            }
            for k in 0..nall {
                ptn[k * nlp + l] = row[k];
            }
        }
        let mut base = vec![0.0; h * nlp + 16];
        for t in 0..h {
            mix(&mut base[t * nlp..(t + 1) * nlp], &ptn, nlp, &ch.exogenous_injections[t]);
        }
        // probability that a line next to a node fires its congestion indicator (flows of the previous step)
        let mut cong = vec![0.0; h * nall];
        for t in 1..h {
            let none = &mut cong[t * nall..(t + 1) * nall];
            none.fill(1.0);
            for l in 0..nl {
                let x = (base[(t - 1) * nlp + l] / (CONG_TAU * lim[l])).powi(2);
                let x4 = x * x;
                let p = 1.0 - (x4 * x4 * x).min(1.0);
                let (a, b) = ch.network.lines[l];
                none[a] *= p;
                none[b] *= p;
            }
            for x in none.iter_mut() {
                *x = 1.0 - *x;
            }
        }
        let mut nodes: Vec<usize> = ch.batteries.iter().map(|b| b.node).collect();
        nodes.sort();
        nodes.dedup();
        let nn = (nodes.len() + 3) & !3;
        let node_of: Vec<u32> = ch.batteries.iter().map(|b| nodes.iter().position(|&x| x == b.node).unwrap() as u32).collect();
        let mut nda = vec![0.0; h * nn];
        let mut npc = vec![0.0; h * nn];
        for t in 0..h {
            for (j, &nd) in nodes.iter().enumerate() {
                nda[t * nn + j] = ch.market.day_ahead_prices[t][nd];
                npc[t * nn + j] = cong[t * nall + nd];
            }
        }
        let alpha = ch.market.params.tail_index;
        let rho = ch.market.params.jump_probability;
        let jmean = if alpha > 1.0 { alpha / (alpha - 1.0) } else { 10.0 };
        let ne = params.endgame.min(h);
        let mut exp_price = vec![0.0; ne * m];
        for s in 0..ne {
            for (b, bat) in ch.batteries.iter().enumerate() {
                let t = h - ne + s;
                exp_price[s * m + b] = ch.market.day_ahead_prices[t][bat.node] * (1.0 + rho * jmean) + CONG_PREMIUM * cong[t * nall + bat.node] * HALF_NORMAL;
            }
        }
        let mut fl = Fleet::default();
        for b in 0..mp {
            // padding slots: a battery that cannot move
            let (c, on) = (&ch.batteries[b.min(m - 1)], b < m);
            let cap = c.capacity_mwh;
            let r = (c.soc_max_mwh - c.soc_min_mwh) / cap;
            let one = |x: f64| if on { x } else { 0.0 };
            fl.xa.push(1.0 / (cap * r));
            fl.xb.push(c.soc_min_mwh / cap / r);
            fl.kc.push(r * cap / (c.efficiency_charge * DT));
            fl.kd.push(r * cap * c.efficiency_discharge / DT);
            fl.tc.push(r / c.efficiency_charge);
            fl.td.push(r * c.efficiency_discharge);
            fl.smin.push(c.soc_min_mwh);
            fl.smax.push(c.soc_max_mwh);
            fl.pc.push(one(c.power_charge_mw));
            fl.pd.push(one(c.power_discharge_mw));
            fl.ca.push(1.0 / (c.efficiency_charge * DT));
            fl.da.push(c.efficiency_discharge / DT);
            fl.ec.push(c.efficiency_charge * DT);
            fl.ed.push(DT / c.efficiency_discharge);
            fl.cap.push(cap);
            fl.dg.push(DT * DT / (cap * cap));
        }
        let twin: Vec<u32> = (0..m).map(|b| ch.batteries.iter().position(|c| c.node == ch.batteries[b].node).unwrap() as u32).collect();
        let nzb = params.zbins;
        let mut pl = Planner {
            h, m, mp, nl, nlp, n: 0, w: 0, fleet: fl, base, lim, ptb, ptl, tab: Vec::new(),
            shift: vec![0.0; h * nzb * mp], est: vec![0.0; h * nzb * mp], atoms: Vec::new(), alen: 0, acnt: Vec::new(),
            share: Vec::new(), moves: Vec::new(), nn, node_of, nda, npc, qtab: normal_table(), sigma: ch.market.params.volatility, rho, alpha,
            exp_price, twin, bank_of: Vec::new(), bank: None, kn: mnodes.len(), knp, ptm,
            mshift: vec![0.0; h * nzb * knp], mest: vec![0.0; h * nzb * knp], mnode_of: Vec::new(),
            work: StepWork::default(), lp: LpWork::default(), params,
        };
        let w = &mut pl.work;
        for v in [&mut w.soc, &mut w.price, &mut w.x0, &mut w.lo, &mut w.hi, &mut w.xc, &mut w.xd, &mut w.v0, &mut w.vdn, &mut w.vup] {
            v.resize(mp, 0.0);
        }
        w.pi.resize(mp, 0.0);
        w.f.resize((nl + 15) & !15, 0.0);
        w.node_p.resize(nn, 0.0);
        pl.price_atoms();
        let caps = solo_caps(ch, &pl.base, nlp, &pl.lim);
        pl.set_share(ch, &caps);
        pl
    }

    /// Discretised price per step, battery and bin of the common factor: noise, jump and congestion-premium atoms.
    fn price_atoms(&mut self) {
        let p = &self.params;
        let (nzb, h, m) = (p.zbins, self.h, self.m);
        let zq = normal_bins(nzb);
        let eq = normal_bins(p.ebins);
        let eqc = normal_bins(p.ebins_cong);
        let zb = halfnormal_bins(p.nz);
        let pb = pareto_bins(self.alpha, p.jbins);
        let (sa, sb) = (0.7f64.sqrt(), 0.3f64.sqrt());
        let quiet = eq.len() + if self.rho > 0.0 { pb.len() } else { 0 };
        let full = (quiet + eqc.len() * zb.len() + 3) / 4;
        let quiet = (quiet + 3) / 4;
        self.alen = full * 8;
        self.atoms = vec![0.0; h * m * nzb * self.alen];
        self.acnt = vec![0; h * m];
        let wz = 1.0 / nzb as f64;
        // relative price factors, the same for every step and node
        let noise: Vec<f64> = zq.iter().flat_map(|&z| eq.iter().map(move |&e| (z, e))).map(|(z, e)| 1.0 + self.sigma * (sa * z + sb * e)).collect();
        let prem: Vec<f64> = zq.iter().flat_map(|&z| eqc.iter().map(move |&e| (z, e))).map(|(z, e)| 1.0 + self.sigma * (sa * z + sb * e)).collect();
        for t in 1..h {
            for b in 0..m {
                let j = t * self.nn + self.node_of[b] as usize;
                let (da, q) = (self.nda[j], self.npc[j]);
                let wn = (1.0 - self.rho) * (1.0 - 0.5 * q) * wz / eq.len() as f64;
                let wc = (1.0 - self.rho) * 0.5 * q * wz / (eqc.len() * zb.len()) as f64;
                let pj = CONG_PREMIUM * q * HALF_NORMAL;
                let on = q > 1e-6;
                self.acnt[t * m + b] = if on { full } else { quiet } as u32;
                for z in 0..nzb {
                    let out = &mut self.atoms[((t * m + b) * nzb + z) * self.alen..][..self.alen];
                    let mut i = 0;
                    let mut put = |p: f64, w: f64| {
                        out[i / 4 * 8 + i % 4] = p.max(PRICE_MIN).min(PRICE_MAX);
                        out[i / 4 * 8 + 4 + i % 4] = w;
                        i += 1;
                    };
                    for k in 0..eq.len() {
                        put(da * noise[z * eq.len() + k], wn);
                    }
                    if self.rho > 0.0 {
                        let f = 1.0 + self.sigma * sa * zq[z];
                        for &(x, pr) in pb.iter() {
                            put(da * (f + x) + pj, self.rho * pr * wz);
                        }
                    }
                    if on {
                        for k in 0..eqc.len() {
                            for &zz in zb.iter() {
                                put(da * prem[z * eqc.len() + k] + CONG_PREMIUM * zz, wc);
                            }
                        }
                    }
                }
            }
        }
    }

    /// Deliverable share of full power per step and battery from the power it can move alone (floored at cfloor); near
    /// the end the whole fleet moves together, so its share of a joint move counts too.
    fn set_share(&mut self, ch: &Challenge, caps: &[(f64, f64)]) {
        let (h, m, f) = (self.h, self.m, self.params.cfloor);
        self.share = vec![(1.0, 1.0); h * m];
        for t in 0..h {
            for (b, bat) in ch.batteries.iter().enumerate() {
                let (c, d) = caps[t * m + b];
                self.share[t * m + b] = (f + (1.0 - f) * (c / bat.power_charge_mw).clamp(0.0, 1.0), f + (1.0 - f) * (d / bat.power_discharge_mw).clamp(0.0, 1.0));
            }
        }
        let t0 = h.saturating_sub(self.params.nend);
        let fe = self.params.fend;
        for (s, (c, d)) in self.share[t0 * m..].iter_mut().zip(fleet_share(ch, &self.base, self.nlp, t0)) {
            s.0 = s.0.min(fe + (1.0 - fe) * c);
            s.1 = s.1.min(fe + (1.0 - fe) * d);
        }
    }

    /// Switch the tables to n grid points.
    fn set_grid(&mut self, n: usize) {
        self.n = n;
        self.w = (n + 2 * PAD + 7) & !7;
        // one allocation for the largest grid; only the row past the last step has to be zero
        let end = self.h * self.m * self.w;
        if self.tab.is_empty() {
            let top = (self.params.grid.max(self.params.grid_ro) + 2 * PAD + 7) & !7;
            self.tab = vec![0.0; (self.h + 1) * self.m * top + 256];
        }
        self.tab[end..end + self.m * self.w + 2 * span(n)].fill(0.0);
        let fl = (n - 1) as f64;
        let fl_ = &self.fleet;
        let m = self.m;
        self.moves.clear();
        self.moves.extend(self.share.iter().enumerate().map(|(i, &(sc, sd))| {
            let b = i % m;
            // full charge / discharge from a grid point, in grid units
            let top = PAD as f64 - 1.0;
            let dc = (sc * fl_.pc[b] / fl_.kc[b] * fl).min(top);
            let dd = (sd * fl_.pd[b] / fl_.kd[b] * fl).min(top);
            let ceil = |x: f64| { let i = x as i32; i + ((i as f64) < x) as i32 };
            let (lo, up) = (dc as i32, ceil(dd));
            Move { sc: lo as u32, sd: up as u32, oc: 1 - ceil(dc - 1e-9), od: ceil(dd - 1e-9), fc: dc - lo as f64, fd: up as f64 - dd, dc: dc / fl, dd: dd / fl }
        }));
    }

    /// Rounds of rollouts from the initial state: congestion charges, then tables.
    fn learn(&mut self, ch: &Challenge) {
        let s0: Vec<f64> = ch.batteries.iter().map(|b| b.soc_initial_mwh).collect();
        self.build(1);
        for round in 0..self.params.rounds {
            let a = self.params.sdamp;
            self.simulate(ch, round as u8, 0, &s0, self.params.rollouts);
            blend(&mut self.shift, &self.est, a);
            blend(&mut self.mshift, &self.mest, a);
            self.build(1);
        }
    }

    /// Banks. Batteries at the same node (or, for bfrac < 1, at electrically similar nodes: nearly the same line
    /// coefficients on the lines that come close to their limits) behave as one. Each bank is one aggregate battery at
    /// its capacity-weighted medoid node. The rollouts run on the bank fleet, whose step LPs are far smaller; every
    /// member takes the congestion charge of its own node from the bank LP's line duals.
    fn use_banks(&mut self, ch: &Challenge) {
        let (h, m, nl, nlp) = (self.h, self.m, self.nl, self.nlp);
        let lim = &ch.network.flow_limits;
        let mut nodes: Vec<usize> = ch.batteries.iter().map(|b| b.node).collect();
        nodes.sort();
        nodes.dedup();
        let k = ((self.params.bfrac * nodes.len() as f64).round() as usize).max(1);
        // clusters: (members' nodes, capacity weight, weighted feature sum)
        let mut cl: Vec<(Vec<usize>, f64, Vec<f64>)> = nodes.iter().map(|&nd| (vec![nd], ch.batteries.iter().filter(|b| b.node == nd).map(|b| b.capacity_mwh).sum(), Vec::new())).collect();
        if cl.len() > k {
            // jam lines: peak exogenous loading above bjam of the limit, weighted by that loading
            let jam: Vec<(usize, f64)> = (0..nl).filter_map(|l| {
                let r = (0..h).map(|t| self.base[t * nlp + l].abs()).fold(0.0, f64::max) / lim[l];
                if r > self.params.bjam { Some((l, r)) } else { None }
            }).collect();
            // feature of a node: MW of line flow per MW of nominal injection, relative to the line limit
            let feat = |nd: usize| -> Vec<f64> { jam.iter().map(|&(l, w)| w * ch.network.ptdf[l][nd] * 25.0 / lim[l]).collect() };
            for c in cl.iter_mut() {
                c.2 = feat(c.0[0]).iter().map(|x| x * c.1).collect();
            }
            while cl.len() > k {
                // merge the pair with the smallest Ward cost w1 w2 / (w1 + w2) |c1 - c2|^2
                let (mut bi, mut bj, mut bd) = (0, 1, f64::INFINITY);
                for i in 0..cl.len() {
                    for j in i + 1..cl.len() {
                        let (wi, wj) = (cl[i].1, cl[j].1);
                        let d: f64 = cl[i].2.iter().zip(cl[j].2.iter()).map(|(a, b)| (a / wi - b / wj).powi(2)).sum::<f64>() * wi * wj / (wi + wj);
                        if d < bd { bd = d; bi = i; bj = j; }
                    }
                }
                let c = cl.swap_remove(bj);
                let t = &mut cl[bi];
                t.0.extend(c.0);
                t.1 += c.1;
                for (a, b) in t.2.iter_mut().zip(c.2.iter()) { *a += b; }
            }
            // medoid first in the member list
            for c in cl.iter_mut() {
                let dist = |nd: usize| -> f64 { feat(nd).iter().zip(c.2.iter()).map(|(x, s)| (x - s / c.1).powi(2)).sum() };
                let i = (0..c.0.len()).min_by(|&a, &b| dist(c.0[a]).partial_cmp(&dist(c.0[b])).unwrap()).unwrap();
                c.0.swap(0, i);
            }
        }
        let mut red = ch.clone();
        red.batteries.clear();
        self.bank_of = vec![0; m];
        for (ci, c) in cl.iter().enumerate() {
            let mut nb = ch.batteries[0].clone();
            nb.node = c.0[0];
            (nb.capacity_mwh, nb.power_charge_mw, nb.power_discharge_mw, nb.soc_min_mwh, nb.soc_max_mwh, nb.soc_initial_mwh) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
            for (b, bat) in ch.batteries.iter().enumerate() {
                if c.0.contains(&bat.node) {
                    self.bank_of[b] = ci;
                    nb.capacity_mwh += bat.capacity_mwh;
                    nb.power_charge_mw += bat.power_charge_mw;
                    nb.power_discharge_mw += bat.power_discharge_mw;
                    nb.soc_min_mwh += bat.soc_min_mwh;
                    nb.soc_max_mwh += bat.soc_max_mwh;
                    nb.soc_initial_mwh += bat.soc_initial_mwh;
                }
            }
            red.batteries.push(nb);
        }
        red.num_batteries = red.batteries.len();
        let mut bp = self.params.clone();
        bp.bfrac = 0.0;
        bp.endgame = 0;
        if bp.ro_cap > 0 { bp.ro_cap = (red.num_batteries / 2).saturating_sub(20).max(10); }
        self.mnode_of = ch.batteries.iter().map(|b| nodes.iter().position(|&x| x == b.node).unwrap()).collect();
        let mut rp = Self::setup(&red, bp, &nodes);
        rp.set_grid(rp.params.grid_ro);
        rp.learn(&red);
        rp.set_grid(rp.params.grid);
        rp.build(1);
        // a member can move what its bank can move, by its share of the bank's power
        let caps = solo_caps(&red, &self.base, nlp, &self.lim);
        let mc: Vec<(f64, f64)> = (0..h * m).map(|i| {
            let (bat, k) = (&ch.batteries[i % m], self.bank_of[i % m]);
            let c = caps[i / m * red.num_batteries + k];
            (c.0 * bat.power_charge_mw / red.batteries[k].power_charge_mw, c.1 * bat.power_discharge_mw / red.batteries[k].power_discharge_mw)
        }).collect();
        self.set_share(ch, &mc);
        self.set_grid(self.params.grid);
        self.take_bank(&rp, 0);
        self.build(1);
        self.bank = Some(Box::new((red, rp)));
    }

    /// Members' congestion charges from the bank fleet's, from step t0 on.
    fn take_bank(&mut self, rp: &Planner, t0: usize) {
        for i in t0 * self.params.zbins..self.h * self.params.zbins {
            for b in 0..self.m {
                self.shift[i * self.mp + b] = rp.mshift[i * rp.knp + self.mnode_of[b]];
            }
        }
    }

    /// Receding-horizon refresh: congestion charges of the remaining steps re-estimated by rollouts from the
    /// realised fleet state, blended with the previous ones, tables rebuilt for the remaining steps.
    fn refresh(&mut self, ch: &Challenge, t0: usize, socs: &[f64]) {
        if let Some(mut bx) = self.bank.take() {
            let mut bs = vec![0.0; bx.0.num_batteries];
            for b in 0..self.m { bs[self.bank_of[b]] += socs[b]; }
            let (red, rp) = &mut *bx;
            rp.refresh(red, t0, &bs);
            // the bank fleet's charges already carry its blend, so take them as they are
            self.take_bank(rp, t0);
            self.build(t0);
            self.bank = Some(bx);
            return;
        }
        let p = &self.params;
        let (a, far, tau, nzb) = (p.rf_blend, p.rf_far, p.rf_tau, p.zbins);
        let k = if p.rf_rollouts > 0 { p.rf_rollouts } else { p.rollouts };
        self.simulate(ch, (100 + t0 * 7) as u8, t0, socs, k);
        for t in t0..self.h {
            // weight of the new estimate: rf_blend at the refresh step, easing to rf_far for the distant steps
            let w = if far < 0.0 { a } else { far + (a - far) * (-((t - t0) as f64) / tau).exp() };
            let r = t * nzb * self.mp..(t + 1) * nzb * self.mp;
            blend(&mut self.shift[r.clone()], &self.est[r], w);
        }
        let r = t0 * nzb * self.knp..self.h * nzb * self.knp;
        blend(&mut self.mshift[r.clone()], &self.mest[r], a);
        self.build(t0);
    }

    /// Step of the k-th of nr refreshes: evenly spaced (rf_pow 1) or bunched toward the end (rf_pow > 1).
    fn refresh_step(&self, k: usize, nr: usize) -> usize {
        let p = self.params.rf_pow;
        if p == 1.0 { return k * self.h / (nr + 1); }
        let x = k as f64 / (nr + 1) as f64;
        (self.h as f64 * (1.0 - (1.0 - x).powf(p))).floor() as usize
    }

    fn act(&mut self, ch: &Challenge, st: &State) -> Vec<f64> {
        let (t, nr) = (st.time_step, self.params.refresh);
        if t > 0 && (1..=nr).any(|k| self.refresh_step(k, nr) == t) {
            self.refresh(ch, t, &st.socs);
        }
        let clip = |u: &[f64]| -> Vec<f64> { u.iter().zip(st.action_bounds.iter()).map(|(&x, &(lo, hi))| x.clamp(lo, hi)).collect() };
        if t + self.params.endgame >= self.h {
            if let Some(u) = self.endgame(ch, st) {
                let u = clip(&u);
                if self.fits(t, &u) || feasible(ch, st, &u) {
                    return u;
                }
            }
        }
        for (b, bat) in ch.batteries.iter().enumerate() {
            self.work.soc[b] = st.socs[b];
            self.work.price[b] = st.rt_prices[bat.node];
        }
        let mut w = core::mem::take(&mut self.work);
        let mut lp = core::mem::take(&mut self.lp);
        policy_step(self, &mut w, &mut lp, t, self.params.live_stride);
        let u = clip(&lp.u[..self.m]);
        self.work = w;
        self.lp = lp;
        if self.fits(t, &u) || feasible(ch, st, &u) {
            return u;
        }
        shrink_to_feasible(ch, st, u)
    }

    /// Quick line check from our own flows, on the safe side of the official tolerance (actions are inside their bounds).
    fn fits(&self, t: usize, u: &[f64]) -> bool {
        let mut f = self.base[t * self.nlp..(t + 1) * self.nlp].to_vec();
        mix(&mut f, &self.ptb, self.nlp, u);
        f.iter().zip(self.lim.iter()).fold(true, |ok, (x, l)| ok & (x.abs() <= l * (1.0 + 5e-7)))
    }

    fn build(&mut self, t0: usize) {
        let mut tab = core::mem::take(&mut self.tab);
        match span(self.n) {
            16 => build_tables::<16>(self, t0, &mut tab),
            64 => build_tables::<64>(self, t0, &mut tab),
            _ => build_tables::<128>(self, t0, &mut tab),
        }
        self.tab = tab;
    }

    /// Monte Carlo rollouts of the current policy from step t0 on prices sampled from the published RT model. For every
    /// battery and step the mean congestion charge (line duals times line coefficients) goes to est, split by the bin of
    /// the common price factor and shrunk toward the step mean with weight sprior; for bank members' nodes to mest.
    fn simulate(&mut self, ch: &Challenge, round: u8, t0: usize, socs: &[f64], count: usize) {
        let mut seed = ch.seed;
        seed[0] ^= 0x5a;
        seed[1] ^= round;
        let mut rng = SmallRng::from_seed(seed);
        let mut w = core::mem::take(&mut self.work);
        let mut lp = core::mem::take(&mut self.lp);
        let mut est = core::mem::take(&mut self.est);
        let mut mest = core::mem::take(&mut self.mest);
        rollouts(self, &mut w, &mut lp, &mut est, &mut mest, &mut rng, t0, socs, count);
        self.work = w;
        self.lp = lp;
        self.est = est;
        self.mest = mest;
    }
}

// ---------------------------------------------------------------------------------------------
// Four-lane arithmetic for the hot kernels. One generic kernel, two back ends: AVX2 registers when the CPU has
// them, plain arrays otherwise. No fused multiply-add, so both give the same numbers.
trait Lanes: Copy {
    unsafe fn set(a: f64) -> Self;
    unsafe fn four(a: f64, b: f64, c: f64, d: f64) -> Self;
    unsafe fn load(p: *const f64) -> Self;
    unsafe fn store(self, p: *mut f64);
    unsafe fn add(self, o: Self) -> Self;
    unsafe fn sub(self, o: Self) -> Self;
    unsafe fn mul(self, o: Self) -> Self;
    unsafe fn div(self, o: Self) -> Self;
    /// self > o ? self : o
    unsafe fn max(self, o: Self) -> Self;
    /// self < o ? self : o
    unsafe fn min(self, o: Self) -> Self;
    /// lane mask self < o
    unsafe fn lt(self, o: Self) -> Self;
    /// mask ? a : b
    unsafe fn pick(self, a: Self, b: Self) -> Self;
    unsafe fn bits(self) -> u32;
    /// lane sums of four vectors
    unsafe fn sums(a: Self, b: Self, c: Self, d: Self) -> Self;
    /// 4 x 4 transpose
    unsafe fn turn(a: Self, b: Self, c: Self, d: Self) -> [Self; 4];
}

#[derive(Clone, Copy)]
struct Plain([f64; 4]);

macro_rules! lanewise {
    ($a:expr, $b:expr, $f:expr) => {{
        let (a, b) = ($a.0, $b.0);
        Plain([$f(a[0], b[0]), $f(a[1], b[1]), $f(a[2], b[2]), $f(a[3], b[3])])
    }};
}

impl Lanes for Plain {
    #[inline(always)]
    unsafe fn set(a: f64) -> Self { Plain([a; 4]) }
    #[inline(always)]
    unsafe fn four(a: f64, b: f64, c: f64, d: f64) -> Self { Plain([a, b, c, d]) }
    #[inline(always)]
    unsafe fn load(p: *const f64) -> Self { Plain([*p, *p.add(1), *p.add(2), *p.add(3)]) }
    #[inline(always)]
    unsafe fn store(self, p: *mut f64) {
        *p = self.0[0];
        *p.add(1) = self.0[1];
        *p.add(2) = self.0[2];
        *p.add(3) = self.0[3];
    }
    #[inline(always)]
    unsafe fn add(self, o: Self) -> Self { lanewise!(self, o, |x: f64, y: f64| x + y) }
    #[inline(always)]
    unsafe fn sub(self, o: Self) -> Self { lanewise!(self, o, |x: f64, y: f64| x - y) }
    #[inline(always)]
    unsafe fn mul(self, o: Self) -> Self { lanewise!(self, o, |x: f64, y: f64| x * y) }
    #[inline(always)]
    unsafe fn div(self, o: Self) -> Self { lanewise!(self, o, |x: f64, y: f64| x / y) }
    #[inline(always)]
    unsafe fn max(self, o: Self) -> Self { lanewise!(self, o, |x: f64, y: f64| if x > y { x } else { y }) }
    #[inline(always)]
    unsafe fn min(self, o: Self) -> Self { lanewise!(self, o, |x: f64, y: f64| if x < y { x } else { y }) }
    #[inline(always)]
    unsafe fn lt(self, o: Self) -> Self { lanewise!(self, o, |x: f64, y: f64| f64::from_bits(((x < y) as u64).wrapping_neg())) }
    #[inline(always)]
    unsafe fn pick(self, a: Self, b: Self) -> Self {
        let g = |k: usize| { let m = self.0[k].to_bits(); f64::from_bits((a.0[k].to_bits() & m) | (b.0[k].to_bits() & !m)) };
        Plain([g(0), g(1), g(2), g(3)])
    }
    #[inline(always)]
    unsafe fn bits(self) -> u32 {
        let g = |k: usize| ((self.0[k].to_bits() >> 63) as u32) << k;
        g(0) | g(1) | g(2) | g(3)
    }
    #[inline(always)]
    unsafe fn sums(a: Self, b: Self, c: Self, d: Self) -> Self {
        let g = |x: Self| (x.0[0] + x.0[1]) + (x.0[2] + x.0[3]);
        Plain([g(a), g(b), g(c), g(d)])
    }
    #[inline(always)]
    unsafe fn turn(a: Self, b: Self, c: Self, d: Self) -> [Self; 4] {
        let g = |i: usize| Plain([a.0[i], b.0[i], c.0[i], d.0[i]]);
        [g(0), g(1), g(2), g(3)]
    }
}

#[cfg(target_arch = "x86_64")]
mod wide {
    use core::arch::x86_64::*;
    #[derive(Clone, Copy)]
    pub struct Avx(__m256d);
    impl super::Lanes for Avx {
        #[inline(always)]
        unsafe fn set(a: f64) -> Self { Avx(_mm256_set1_pd(a)) }
        #[inline(always)]
        unsafe fn four(a: f64, b: f64, c: f64, d: f64) -> Self { Avx(_mm256_setr_pd(a, b, c, d)) }
        #[inline(always)]
        unsafe fn load(p: *const f64) -> Self { Avx(_mm256_loadu_pd(p)) }
        #[inline(always)]
        unsafe fn store(self, p: *mut f64) { _mm256_storeu_pd(p, self.0) }
        #[inline(always)]
        unsafe fn add(self, o: Self) -> Self { Avx(_mm256_add_pd(self.0, o.0)) }
        #[inline(always)]
        unsafe fn sub(self, o: Self) -> Self { Avx(_mm256_sub_pd(self.0, o.0)) }
        #[inline(always)]
        unsafe fn mul(self, o: Self) -> Self { Avx(_mm256_mul_pd(self.0, o.0)) }
        #[inline(always)]
        unsafe fn div(self, o: Self) -> Self { Avx(_mm256_div_pd(self.0, o.0)) }
        #[inline(always)]
        unsafe fn max(self, o: Self) -> Self { Avx(_mm256_max_pd(self.0, o.0)) }
        #[inline(always)]
        unsafe fn min(self, o: Self) -> Self { Avx(_mm256_min_pd(self.0, o.0)) }
        #[inline(always)]
        unsafe fn lt(self, o: Self) -> Self { Avx(_mm256_cmp_pd::<_CMP_LT_OQ>(self.0, o.0)) }
        #[inline(always)]
        unsafe fn pick(self, a: Self, b: Self) -> Self { Avx(_mm256_blendv_pd(b.0, a.0, self.0)) }
        #[inline(always)]
        unsafe fn bits(self) -> u32 { _mm256_movemask_pd(self.0) as u32 }
        #[inline(always)]
        unsafe fn sums(a: Self, b: Self, c: Self, d: Self) -> Self {
            let (ab, cd) = (_mm256_hadd_pd(a.0, b.0), _mm256_hadd_pd(c.0, d.0));
            Avx(_mm256_add_pd(_mm256_permute2f128_pd::<0x20>(ab, cd), _mm256_permute2f128_pd::<0x31>(ab, cd)))
        }
        #[inline(always)]
        unsafe fn turn(a: Self, b: Self, c: Self, d: Self) -> [Self; 4] {
            let (p, q) = (_mm256_unpacklo_pd(a.0, b.0), _mm256_unpackhi_pd(a.0, b.0));
            let (r, s) = (_mm256_unpacklo_pd(c.0, d.0), _mm256_unpackhi_pd(c.0, d.0));
            [Avx(_mm256_permute2f128_pd::<0x20>(p, r)), Avx(_mm256_permute2f128_pd::<0x20>(q, s)), Avx(_mm256_permute2f128_pd::<0x31>(p, r)), Avx(_mm256_permute2f128_pd::<0x31>(q, s))]
        }
    }
}

/// AVX2 usable (CPU and operating system), asked once. Read from cpuid directly, so every CPU with AVX2 takes the same
/// path through this check.
#[cfg(target_arch = "x86_64")]
fn wide_ok() -> bool {
    use core::arch::x86_64::{__cpuid, __cpuid_count};
    use core::sync::atomic::{AtomicU8, Ordering};
    static KNOWN: AtomicU8 = AtomicU8::new(0);
    let k = KNOWN.load(Ordering::Relaxed);
    if k != 0 {
        return k == 2;
    }
    let ok = unsafe {
        // bit 27: xgetbv available, bit 28: AVX; leaf 7 bit 5: AVX2; XCR0 bits 1-2: the system saves the wide registers
        (__cpuid(0).eax >= 7) && (__cpuid(1).ecx >> 27 & 3 == 3) && (__cpuid_count(7, 0).ebx >> 5 & 1 == 1) && {
            let lo: u32;
            core::arch::asm!("xgetbv", in("ecx") 0u32, out("eax") lo, out("edx") _, options(nomem, nostack));
            lo & 6 == 6
        }
    };
    KNOWN.store(1 + ok as u8, Ordering::Relaxed);
    ok
}

/// Defines fn name(args): the AVX2 build of a kernel when the CPU has it, the plain one otherwise.
macro_rules! run_wide {
    ($name:ident, $kernel:ident $(, $P:ident)?; $($a:ident: $t:ty),* $(; $r:ty)?) => {
        #[allow(clippy::too_many_arguments)]
        fn $name$(<const $P: usize>)?($($a: $t),*) $(-> $r)? {
            #[cfg(target_arch = "x86_64")]
            #[target_feature(enable = "avx2")]
            #[allow(clippy::too_many_arguments)]
            unsafe fn wide_run$(<const $P: usize>)?($($a: $t),*) $(-> $r)? {
                $kernel::<wide::Avx $(, $P)?>($($a),*)
            }
            #[cfg(target_arch = "x86_64")]
            if wide_ok() {
                return unsafe { wide_run$(::<$P>)?($($a),*) };
            }
            unsafe { $kernel::<Plain $(, $P)?>($($a),*) }
        }
    };
}

/// f += sum_b u[b] * cols[b * nl ..], eight columns per pass.
#[inline(always)]
unsafe fn mix_cols<V: Lanes>(f: *mut f64, cols: *const f64, nl: usize, nlp: usize, u: *const f64, m: usize) {
    let mut b = 0;
    while b + 8 <= m {
        let w = [V::set(*u.add(b)), V::set(*u.add(b + 1)), V::set(*u.add(b + 2)), V::set(*u.add(b + 3)), V::set(*u.add(b + 4)), V::set(*u.add(b + 5)), V::set(*u.add(b + 6)), V::set(*u.add(b + 7))];
        let c = cols.add(b * nlp);
        let mut l = 0;
        while l < nl {
            for o in [0usize, 4] {
                let q = c.add(l + o);
                let s = V::load(f.add(l + o)).add(w[0].mul(V::load(q)).add(w[1].mul(V::load(q.add(nlp)))));
                let s = s.add(w[2].mul(V::load(q.add(2 * nlp))).add(w[3].mul(V::load(q.add(3 * nlp)))));
                let s = s.add(w[4].mul(V::load(q.add(4 * nlp))).add(w[5].mul(V::load(q.add(5 * nlp)))));
                let s = s.add(w[6].mul(V::load(q.add(6 * nlp))).add(w[7].mul(V::load(q.add(7 * nlp)))));
                s.store(f.add(l + o));
            }
            l += 8;
        }
        b += 8;
    }
    while b < m {
        axpy_v::<V>(f, cols.add(b * nlp), *u.add(b), nl);
        b += 1;
    }
}

/// Lane products of 16 entries, added up to four partial sums.
#[inline(always)]
unsafe fn dot16<V: Lanes>(a: *const f64, b: *const f64) -> V {
    let p = V::load(a).mul(V::load(b)).add(V::load(a.add(4)).mul(V::load(b.add(4))));
    let q = V::load(a.add(8)).mul(V::load(b.add(8))).add(V::load(a.add(12)).mul(V::load(b.add(12))));
    p.add(q)
}

/// y += a * x over n padded to a multiple of 8.
#[inline(always)]
unsafe fn axpy_v<V: Lanes>(y: *mut f64, x: *const f64, a: f64, n: usize) {
    let w = V::set(a);
    let mut l = 0;
    while l + 32 <= n {
        for o in [0usize, 4, 8, 12, 16, 20, 24, 28] {
            V::load(y.add(l + o)).add(w.mul(V::load(x.add(l + o)))).store(y.add(l + o));
        }
        l += 32;
    }
    while l < n {
        for o in [0usize, 4] {
            V::load(y.add(l + o)).add(w.mul(V::load(x.add(l + o)))).store(y.add(l + o));
        }
        l += 8;
    }
}

/// Segments of one step LP, padded to a multiple of 16 (padding: zero size): battery, sign (+1 discharge, -1 charge),
/// size (MW), value per MW. flat: battery slots when there is one segment per battery and direction, else 0.
#[derive(Default)]
struct Segs {
    flat: usize,
    bat: Vec<u32>,
    sgn: Vec<f64>,
    ub: Vec<f64>,
    c: Vec<f64>,
}

impl Segs {
    fn reserve(&mut self, n: usize) {
        if self.bat.len() < n {
            self.bat.resize(n, 0);
            self.flat = 0;
        }
        grow(&mut self.sgn, n);
        grow(&mut self.ub, n);
        grow(&mut self.c, n);
    }
}

/// Work arrays of the step LP, kept between calls. Every part is written before it is read.
#[derive(Default)]
struct LpWork {
    segs: Segs,
    binv: Vec<f64>,
    arow: Vec<f64>,
    // per segment, then per row slack: value, reduced-cost ratio
    x: Vec<f64>,
    rat: Vec<f64>,
    // per segment: +1 at its lower bound, -1 at its upper bound, 0 basic; reduced cost; pivot-row entry
    dir: Vec<f64>,
    d: Vec<f64>,
    al: Vec<f64>,
    // per basis position: value, upper bound, variable
    xb: Vec<f64>,
    ubb: Vec<f64>,
    basis: Vec<usize>,
    // per row: slack nonbasic flag, dual, entering column, bound-flip sum
    sfree: Vec<f64>,
    y: Vec<f64>,
    aq: Vec<f64>,
    acl: Vec<f64>,
    dbv: Vec<f64>,
    ga: Vec<f64>,
    f: Vec<f64>,
    uf: Vec<f64>,
    u: Vec<f64>,
    rows: Vec<(usize, i8)>,
    pend: Vec<(f64, usize, i8)>,
}

fn grow(v: &mut Vec<f64>, n: usize) {
    if v.len() < n {
        v.resize(n, 0.0);
    }
}

/// Bounded dual simplex for one step:  max c.x  s.t. line limits, 0 <= x <= ub. Starts from the unconstrained optimum
/// (every segment at the bound its value asks for), adds the most violated lines (at most `keep` at a time) and
/// pivots with dual steepest edge and the long-step ratio test. Duals and reduced costs are updated, not
/// recomputed. The explicit inverse of the row basis is small, so all row operations are dense passes.
/// On success: w.u action per battery, w.f line flows, w.rows and w.y the active rows with their duals.
#[inline(always)]
unsafe fn dual_kernel<V: Lanes, const FLAT: bool>(w: &mut LpWork, ns: usize, base: &[f64], lim: &[f64], ptb: &[f64], ptl: &[f64], m: usize, nl: usize, rmx: usize, keep: usize, iter_cap: usize, soft_cap: usize) -> bool {
    let nlp = (nl + 7) & !7;
    let mp = (m + 15) & !15;
    let nsp = (ns + 15) & !15;
    let rs = (rmx + 15) & !15;
    grow(&mut w.binv, rs * rs);
    grow(&mut w.arow, rs * mp);
    grow(&mut w.x, nsp + rs);
    grow(&mut w.rat, nsp + rs);
    grow(&mut w.dir, nsp);
    grow(&mut w.d, nsp);
    grow(&mut w.al, nsp);
    for v in [&mut w.xb, &mut w.ubb, &mut w.sfree, &mut w.y, &mut w.aq, &mut w.acl, &mut w.dbv] {
        grow(v, rs);
    }
    if w.basis.len() < rs {
        w.basis.resize(rs, 0);
    }
    grow(&mut w.ga, mp);
    grow(&mut w.u, mp);
    grow(&mut w.uf, mp);
    let nl16 = (nl + 15) & !15;
    grow(&mut w.f, nl16);
    let (binv, arow, x, rat, dir, d, al) = (w.binv.as_mut_ptr(), w.arow.as_mut_ptr(), w.x.as_mut_ptr(), w.rat.as_mut_ptr(), w.dir.as_mut_ptr(), w.d.as_mut_ptr(), w.al.as_mut_ptr());
    let (xb, ubb, sfree, y, aq, acl, dbv) = (w.xb.as_mut_ptr(), w.ubb.as_mut_ptr(), w.sfree.as_mut_ptr(), w.y.as_mut_ptr(), w.aq.as_mut_ptr(), w.acl.as_mut_ptr(), w.dbv.as_mut_ptr());
    let (basis, ga, u, uf, f) = (w.basis.as_mut_ptr(), w.ga.as_mut_ptr(), w.u.as_mut_ptr(), w.uf.as_mut_ptr(), w.f.as_mut_ptr());
    let (sbat, ssgn, sub, sc) = (w.segs.bat.as_ptr(), w.segs.sgn.as_ptr(), w.segs.ub.as_ptr(), w.segs.c.as_ptr());
    w.rows.clear();
    let zero = V::set(0.0);
    let one = V::set(1.0);
    let inf = V::set(f64::INFINITY);
    let mut j = 0;
    while j < nsp {
        for o in [0usize, 4, 8, 12] {
            let (c, ub) = (V::load(sc.add(j + o)), V::load(sub.add(j + o)));
            let up = zero.lt(c);
            c.store(d.add(j + o));
            up.pick(ub, zero).store(x.add(j + o));
            zero.lt(ub).pick(up.pick(V::set(-1.0), one), zero).store(dir.add(j + o));
            zero.store(al.add(j + o));
        }
        j += 16;
    }
    core::ptr::copy_nonoverlapping(base.as_ptr(), f, nl);
    core::ptr::write_bytes(f.add(nl), 0, nl16 - nl);
    core::ptr::write_bytes(uf, 0, mp);
    let mut r = 0usize;
    let mut rw = 0usize; // r rounded up to a multiple of 16
    let mut iters = 0usize;
    let mut step = 0.0; // dual step of the last pivot, applied to the reduced costs in the next pricing pass
    let mut fresh = true;
    loop {
        // leaving row: largest violation^2 / ||row of the inverse||^2
        let mut p = usize::MAX;
        let mut worst = 0.0;
        let mut need_up = true;
        let mut best = 0.0;
        let mut k0 = 0;
        while k0 < rw {
            let mut mk = 0u32;
            for o in [0usize, 4, 8, 12] {
                let (v, ub) = (V::load(xb.add(k0 + o)), V::load(ubb.add(k0 + o)));
                let vi = zero.sub(v).max(v.sub(ub));
                vi.store(rat.add(nsp + k0 + o));
                mk |= V::set(1e-9).lt(vi).bits() << o;
            }
            while mk != 0 {
                let k = k0 + mk.trailing_zeros() as usize;
                mk &= mk - 1;
                let row = binv.add(k * rs);
                let mut s = 0.0;
                let mut c = 0;
                while c < rw {
                    let mut t = [0.0f64; 4];
                    dot16::<V>(row.add(c), row.add(c)).store(t.as_mut_ptr());
                    s += (t[0] + t[1]) + (t[2] + t[3]);
                    c += 16;
                }
                let vi = *rat.add(nsp + k);
                let sc = vi * vi / s.max(1e-12);
                let bt = sc > best;
                best = if bt { sc } else { best };
                p = if bt { k } else { p };
                worst = if bt { vi } else { worst };
                need_up = if bt { *xb.add(k) < 0.0 } else { need_up };
            }
            k0 += 16;
        }
        let stop = p != usize::MAX && soft_cap > 0 && iters >= soft_cap;
        if p == usize::MAX || stop {
            // action of the current point (basic values clamped) and its line flows
            let mut k = 0;
            while k < r {
                for i in k..k + 4 {
                    let v = (*xb.add(i)).max(0.0);
                    let v = if v < *ubb.add(i) { v } else { *ubb.add(i) };
                    let at = if i < r { *basis.add(i) } else { nsp + i };
                    *x.add(at) = v;
                }
                k += 4;
            }
            if FLAT {
                let mut b = 0;
                while b < mp {
                    for i in [b, b + 4, b + 8, b + 12] {
                        V::load(x.add(i)).sub(V::load(x.add(mp + i))).store(u.add(i));
                    }
                    b += 16;
                }
            } else {
                core::ptr::write_bytes(u, 0, mp);
                let mut j = 0;
                while j < nsp {
                    for i in j..j + 16 {
                        *u.add(*sbat.add(i) as usize) += *ssgn.add(i) * *x.add(i);
                    }
                    j += 16;
                }
            }
            if fresh {
                mix_cols::<V>(f, ptb.as_ptr(), nl, nlp, u, m);
                core::ptr::copy_nonoverlapping(u, uf, mp);
                fresh = false;
            } else {
                let mut b0 = 0;
                while b0 < mp {
                    let mut mk = 0u32;
                    for o in [0usize, 4, 8, 12] {
                        let (a, b) = (V::load(u.add(b0 + o)), V::load(uf.add(b0 + o)));
                        mk |= (a.lt(b).bits() | b.lt(a).bits()) << o;
                    }
                    while mk != 0 {
                        let b = b0 + mk.trailing_zeros() as usize;
                        mk &= mk - 1;
                        axpy_v::<V>(f, ptb.as_ptr().add(b * nlp), *u.add(b) - *uf.add(b), nl);
                        *uf.add(b) = *u.add(b);
                    }
                    b0 += 16;
                }
            }
            if stop {
                return true;
            }
            w.pend.clear();
            let mut l0 = 0;
            while l0 < nl {
                let mut mk = 0u32;
                for o in [0usize, 4, 8, 12] {
                    let (fl, lm) = (V::load(f.add(l0 + o)), V::load(lim.as_ptr().add(l0 + o)).mul(V::set(1.0 + 1e-9)));
                    mk |= (lm.lt(fl).bits() | fl.lt(zero.sub(lm)).bits()) << o;
                }
                while mk != 0 {
                    let l = l0 + mk.trailing_zeros() as usize;
                    mk &= mk - 1;
                    let fl = *f.add(l);
                    let s: i8 = if fl > 0.0 { 1 } else { -1 };
                    if !w.rows.contains(&(l, s)) {
                        w.pend.push((fl.abs() / lim[l], l, s));
                    }
                }
                l0 += 16;
            }
            if w.pend.is_empty() {
                return true;
            }
            if keep > 0 && w.pend.len() > keep {
                // the most violated ones first
                for a in 0..keep {
                    let mut top = a;
                    for b in a + 1..w.pend.len() {
                        top = if w.pend.get_unchecked(b).0 > w.pend.get_unchecked(top).0 { b } else { top };
                    }
                    w.pend.swap(a, top);
                }
                w.pend.truncate(keep);
            }
            for pi in 0..w.pend.len() {
                let (_, l, s) = w.pend[pi];
                if r >= rmx {
                    return false;
                }
                let i = r;
                let df = s as f64;
                if i % 16 == 0 {
                    // open a new block of 16 rows and columns
                    for k in 0..i {
                        core::ptr::write_bytes(binv.add(k * rs + i), 0, 16);
                    }
                    core::ptr::write_bytes(xb.add(i), 0, 16);
                    core::ptr::write_bytes(sfree.add(i), 0, 16);
                    core::ptr::write_bytes(y.add(i), 0, 16);
                    core::ptr::write_bytes(aq.add(i), 0, 16);
                    core::ptr::write_bytes(dbv.add(i), 0, 16);
                    core::ptr::write_bytes(acl.add(i), 0, 16);
                    for o in [0usize, 4, 8, 12] {
                        inf.store(ubb.add(i + o));
                    }
                    rw = i + 16;
                }
                if i % 4 == 0 {
                    core::ptr::write_bytes(binv.add(i * rs), 0, 4 * rs);
                }
                if i % 8 == 0 {
                    core::ptr::write_bytes(arow.add(i * mp), 0, 8 * mp);
                }
                let row = arow.add(i * mp);
                for b in (0..m).step_by(4) {
                    // ptl is padded like arow, so the last group of four stays inside its row
                    V::load(ptl.as_ptr().add(l * mp + b)).mul(V::set(df)).store(row.add(b));
                }
                // new row of the inverse: -a_B' B^-1, then 1 on the diagonal
                let nr = binv.add(i * rs);
                let mut k = 0;
                while k < i {
                    let mut e = [0.0f64; 4];
                    for o in 0..4 {
                        let jb = if k + o < i { *basis.add(k + o) } else { nsp };
                        let on = jb < nsp;
                        let j = if on { jb } else { 0 };
                        let a = *ssgn.add(j) * *row.add(*sbat.add(j) as usize);
                        e[o] = if on { a } else { 0.0 };
                    }
                    let (e0, e1, e2, e3) = (V::set(e[0]), V::set(e[1]), V::set(e[2]), V::set(e[3]));
                    let b0 = binv.add(k * rs);
                    let mut c = 0;
                    while c < rw {
                        for o in [0usize, 4, 8, 12] {
                            let q = b0.add(c + o);
                            // the fourth source row may be the new row itself: its factor is zero then
                            let s = e0.mul(V::load(q)).add(e1.mul(V::load(q.add(rs)))).add(e2.mul(V::load(q.add(2 * rs))).add(e3.mul(V::load(q.add(3 * rs)))));
                            V::load(nr.add(c + o)).sub(s).store(nr.add(c + o));
                        }
                        c += 16;
                    }
                    k += 4;
                }
                *nr.add(i) = 1.0;
                *basis.add(i) = nsp + i;
                *xb.add(i) = lim[l] - df * *f.add(l);
                *ubb.add(i) = f64::INFINITY;
                *sfree.add(i) = 0.0;
                *y.add(i) = 0.0;
                w.rows.push((l, s));
                r += 1;
            }
            continue;
        }
        iters += 1;
        if iters > iter_cap {
            return false;
        }
        // pivot row over the batteries: rho' A
        let rho = binv.add(p * rs);
        let mut k = 0;
        while k < r {
            let h = [V::set(*rho.add(k)), V::set(*rho.add(k + 1)), V::set(*rho.add(k + 2)), V::set(*rho.add(k + 3)), V::set(*rho.add(k + 4)), V::set(*rho.add(k + 5)), V::set(*rho.add(k + 6)), V::set(*rho.add(k + 7))];
            let a0 = arow.add(k * mp);
            let first = if k == 0 { zero } else { one };
            let mut b = 0;
            while b < mp {
                for o in [0usize, 4, 8, 12] {
                    let q = a0.add(b + o);
                    let s = h[0].mul(V::load(q)).add(h[1].mul(V::load(q.add(mp)))).add(h[2].mul(V::load(q.add(2 * mp))).add(h[3].mul(V::load(q.add(3 * mp)))));
                    let t = h[4].mul(V::load(q.add(4 * mp))).add(h[5].mul(V::load(q.add(5 * mp)))).add(h[6].mul(V::load(q.add(6 * mp))).add(h[7].mul(V::load(q.add(7 * mp)))));
                    // the first group overwrites what the last iteration left
                    first.mul(V::load(ga.add(b + o))).add(s.add(t)).store(ga.add(b + o));
                }
                b += 16;
            }
            k += 8;
        }
        // reduced costs brought up to date, pivot-row entries, breakpoint ratios (+inf when not a candidate)
        let sdir = if need_up { 1.0 } else { -1.0 };
        let (vs, vt, eps, tiny) = (V::set(sdir), V::set(step), V::set(-1e-12), V::set(1e-300));
        let mut vm = inf;
        let mut vi = V::set(-1.0);
        let mut ix = V::four(0.0, 1.0, 2.0, 3.0);
        let four = V::set(4.0);
        let mut j = 0;
        while j < nsp {
            for o in [0usize, 4, 8, 12] {
                let i = j + o;
                let dn = V::load(d.add(i)).sub(vt.mul(V::load(al.add(i))));
                dn.store(d.add(i));
                let g = if FLAT { V::load(ga.add(if i < mp { i } else { i - mp })) } else { V::four(*ga.add(*sbat.add(i) as usize), *ga.add(*sbat.add(i + 1) as usize), *ga.add(*sbat.add(i + 2) as usize), *ga.add(*sbat.add(i + 3) as usize)) };
                let a = V::load(ssgn.add(i)).mul(g);
                a.store(al.add(i));
                let e = V::load(dir.add(i));
                let s = a.mul(vs).mul(e);
                let q = zero.sub(dn.mul(e)).max(zero).div(zero.sub(s).max(tiny));
                let q = s.lt(eps).pick(q, inf);
                q.store(rat.add(i));
                let better = q.lt(vm);
                vm = better.pick(q, vm);
                vi = better.pick(ix, vi);
                ix = ix.add(four);
            }
            j += 16;
        }
        // nonbasic row slacks
        let mut k = 0;
        while k < rw {
            for o in [0usize, 4, 8, 12] {
                let i = k + o;
                let s = V::load(rho.add(i)).mul(vs).mul(V::load(sfree.add(i)));
                let q = V::load(y.add(i)).max(zero).div(zero.sub(s).max(tiny));
                let q = s.lt(eps).pick(q, inf);
                q.store(rat.add(nsp + i));
                let better = q.lt(vm);
                vm = better.pick(q, vm);
                vi = better.pick(ix, vi);
                ix = ix.add(four);
            }
            k += 16;
        }
        let tot = nsp + rw;
        let mut slope = worst;
        let mut nflip = 0;
        let mut k = 0;
        while k < rw {
            for o in [0usize, 4, 8, 12] {
                zero.store(dbv.add(k + o));
            }
            k += 16;
        }
        let q = loop {
            let (mut tv, mut ti) = ([0.0f64; 4], [0.0f64; 4]);
            vm.store(tv.as_mut_ptr());
            vi.store(ti.as_mut_ptr());
            let (a, b) = if tv[1] < tv[0] { (tv[1], ti[1]) } else { (tv[0], ti[0]) };
            let (c, e) = if tv[3] < tv[2] { (tv[3], ti[3]) } else { (tv[2], ti[2]) };
            let (v, jf) = if c < a { (c, e) } else { (a, b) };
            if v == f64::INFINITY {
                return false;
            }
            let jx = jf as usize;
            if jx >= nsp {
                break jx;
            }
            let cap = (*al.add(jx)).abs() * *sub.add(jx);
            if slope - cap <= 1e-12 {
                break jx;
            }
            // the whole segment is worth less than the violation: move it to its other bound and go on
            let e = *dir.add(jx);
            let dx = e * *sub.add(jx);
            *x.add(jx) = if e > 0.0 { *sub.add(jx) } else { 0.0 };
            *dir.add(jx) = -e;
            let wt = V::set(*ssgn.add(jx) * dx);
            let col = arow.add(*sbat.add(jx) as usize);
            let mut k = 0;
            while k < r {
                for i in [k, k + 4] {
                    let a = V::four(*col.add(i * mp), *col.add((i + 1) * mp), *col.add((i + 2) * mp), *col.add((i + 3) * mp));
                    V::load(dbv.add(i)).add(wt.mul(a)).store(dbv.add(i));
                }
                k += 8;
            }
            slope -= cap;
            nflip += 1;
            *rat.add(jx) = f64::INFINITY;
            vm = inf;
            vi = V::set(-1.0);
            ix = V::four(0.0, 1.0, 2.0, 3.0);
            let mut j = 0;
            while j < tot {
                for o in [0usize, 4, 8, 12] {
                    let q = V::load(rat.add(j + o));
                    let better = q.lt(vm);
                    vm = better.pick(q, vm);
                    vi = better.pick(ix, vi);
                    ix = ix.add(four);
                }
                j += 16;
            }
        };
        // entering column a_q, then B^-1 a_q and the change of the basic values from the flips
        let mut k = 0;
        if q < nsp {
            let sg = V::set(*ssgn.add(q));
            let col = arow.add(*sbat.add(q) as usize);
            while k < r {
                for i in [k, k + 4] {
                    sg.mul(V::four(*col.add(i * mp), *col.add((i + 1) * mp), *col.add((i + 2) * mp), *col.add((i + 3) * mp))).store(aq.add(i));
                }
                k += 8;
            }
        } else {
            while k < rw {
                for o in [0usize, 4, 8, 12] {
                    zero.store(aq.add(k + o));
                }
                k += 16;
            }
            *aq.add(q - nsp) = 1.0;
        }
        let mut k = 0;
        while k < r {
            let b0 = binv.add(k * rs);
            let mut s = zero;
            let mut t = zero;
            let mut c = 0;
            while c < rw {
                let (h, v) = (b0.add(c) as *const f64, aq.add(c) as *const f64);
                s = s.add(V::sums(dot16::<V>(h, v), dot16::<V>(h.add(rs), v), dot16::<V>(h.add(2 * rs), v), dot16::<V>(h.add(3 * rs), v)));
                if nflip > 0 {
                    let v = dbv.add(c) as *const f64;
                    t = t.add(V::sums(dot16::<V>(h, v), dot16::<V>(h.add(rs), v), dot16::<V>(h.add(2 * rs), v), dot16::<V>(h.add(3 * rs), v)));
                }
                c += 16;
            }
            s.store(acl.add(k));
            V::load(xb.add(k)).sub(t).store(xb.add(k));
            k += 4;
        }
        let piv = *acl.add(p);
        if piv.abs() < 1e-13 {
            return false;
        }
        let jl = *basis.add(p);
        let bl = if need_up { 0.0 } else { *ubb.add(p) };
        let dq = (*xb.add(p) - bl) / piv;
        let xq = if q < nsp { *x.add(q) } else { 0.0 };
        let ip = 1.0 / piv;
        step = if q < nsp { *d.add(q) } else { -*y.add(q - nsp) } * ip;
        let (vdq, vst, vip) = (V::set(dq), V::set(step), V::set(ip));
        let mut k = 0;
        while k < rw {
            for o in [0usize, 4, 8, 12] {
                let i = k + o;
                V::load(xb.add(i)).sub(vdq.mul(V::load(acl.add(i)))).store(xb.add(i));
                let rh = V::load(rho.add(i));
                V::load(y.add(i)).add(vst.mul(rh)).store(y.add(i));
                // scaled pivot row, kept aside in aq
                rh.mul(vip).store(aq.add(i));
            }
            k += 16;
        }
        let mut k = 0;
        while k < r {
            let b0 = binv.add(k * rs);
            let (e0, e1, e2, e3) = (V::set(*acl.add(k)), V::set(*acl.add(k + 1)), V::set(*acl.add(k + 2)), V::set(*acl.add(k + 3)));
            let mut c = 0;
            while c < rw {
                for o in [0usize, 4, 8, 12] {
                    let h = V::load(aq.add(c + o));
                    for (i, e) in [e0, e1, e2, e3].into_iter().enumerate() {
                        let q = b0.add(i * rs + c + o);
                        V::load(q).sub(e.mul(h)).store(q);
                    }
                }
                c += 16;
            }
            k += 4;
        }
        core::ptr::copy_nonoverlapping(aq, rho, rw);
        // aq holds the scaled row up to rw; only 0..r (rounded up to 8) is rewritten for the next column
        let mut k = 0;
        while k < rw {
            for o in [0usize, 4, 8, 12] {
                zero.store(aq.add(k + o));
            }
            k += 16;
        }
        if jl < nsp {
            *x.add(jl) = bl;
            *dir.add(jl) = if need_up { 1.0 } else { -1.0 };
        } else {
            *sfree.add(jl - nsp) = 1.0;
        }
        *basis.add(p) = q;
        *xb.add(p) = xq + dq;
        if q < nsp {
            *dir.add(q) = 0.0;
            *ubb.add(p) = *sub.add(q);
        } else {
            *sfree.add(q - nsp) = 0.0;
            *ubb.add(p) = f64::INFINITY;
        }
    }
}


run_wide!(build_tables, tables_kernel, P; pl: &Planner, t0: usize, tab: &mut [f64]);
run_wide!(policy_step, policy_kernel; pl: &Planner, w: &mut StepWork, lp: &mut LpWork, t: usize, stride: usize; bool);
run_wide!(rollouts, rollout_kernel; pl: &Planner, w: &mut StepWork, lp: &mut LpWork, est: &mut [f64], mest: &mut [f64], rng: &mut SmallRng, t0: usize, socs: &[f64], count: usize);
run_wide!(mix, mix_kernel; f: &mut [f64], cols: &[f64], nlp: usize, u: &[f64]);
run_wide!(blend, blend_kernel; x: &mut [f64], y: &[f64], a: f64);

/// x = (1 - a) x + a y
#[inline(always)]
unsafe fn blend_kernel<V: Lanes>(x: &mut [f64], y: &[f64], a: f64) {
    let (p, q) = (V::set(1.0 - a), V::set(a));
    let n = x.len();
    let mut i = 0;
    while i + 16 <= n {
        for o in [0usize, 4, 8, 12] {
            let at = x.as_mut_ptr().add(i + o);
            p.mul(V::load(at)).add(q.mul(V::load(y.as_ptr().add(i + o)))).store(at);
        }
        i += 16;
    }
}

#[inline(always)]
unsafe fn mix_kernel<V: Lanes>(f: &mut [f64], cols: &[f64], nlp: usize, u: &[f64]) {
    mix_cols::<V>(f.as_mut_ptr(), cols.as_ptr(), nlp, nlp, u.as_ptr(), u.len());
}

/// Number of leading entries of a non-increasing, -inf padded array (length P) that exceed tau.
#[inline(always)]
unsafe fn count_gt<const P: usize>(sl: *const f64, tau: f64) -> usize {
    let mut b = 0usize;
    let mut s = P / 2;
    for _ in 0..P.trailing_zeros() {
        b += (*sl.add(b + s - 1) > tau) as usize * s;
        s >>= 1;
    }
    b
}

/// Backward steps h-1 .. t0 of the value tables: V_t = E_p[ max_x' { revenue(x -> x', p) + V_{t+1}(x') } ].
/// The price is observed before acting, so for each price atom the decision is a pair of targets (charge up to grid
/// point ic, discharge down to grid point id); the grid splits into full charge, charge to ic, idle, discharge to
/// id, full discharge. Each region is linear in V_{t+1} and x: its coefficients go into difference rows, and one
/// prefix sum over the grid gives the expectation. P: search span, a power of two.
#[inline(always)]
unsafe fn tables_kernel<V: Lanes, const P: usize>(pl: &Planner, t0: usize, tab: &mut [f64]) {
    let (n, m, w, mp, nzb) = (pl.n, pl.m, pl.w, pl.mp, pl.params.zbins);
    let fl = (n - 1) as f64;
    let hx = 1.0 / fl;
    let g = pl.params.disc;
    let ss = pl.params.sscale;
    let tab = tab.as_mut_ptr();
    let mut slope = [0.0f64; 136];
    // per grid point: constant, coefficient of x, weight of V(x), weight of V after a full charge
    let mut dr = [0.0f64; 4 * 136];
    // weight of V after a full discharge
    let mut dw = [0.0f64; 136];
    let (sl, dr, dw) = (slope.as_mut_ptr(), dr.as_mut_ptr(), dw.as_mut_ptr());
    let zero = V::set(0.0);
    let ninf = V::set(f64::NEG_INFINITY);
    let (vg, vf) = (V::set(g), V::set(fl * g));
    let vh = V::set(hx);
    for t in (t0.max(1)..pl.h).rev() {
        for b in 0..m {
            let cu = tab.add((t * m + b) * w + PAD);
            let tw = pl.twin[b] as usize;
            if tw != b {
                core::ptr::copy_nonoverlapping(tab.add((t * m + tw) * w), cu.sub(PAD), w);
                continue;
            }
            let nx = tab.add(((t + 1) * m + b) * w + PAD) as *const f64;
            let mut k = 0;
            while k < P {
                for o in [0usize, 4, 8, 12] {
                    V::load(nx.add(k + o + 1)).sub(V::load(nx.add(k + o))).mul(vf).store(sl.add(k + o));
                }
                k += 16;
            }
            let mut k = n - 1;
            while k + 16 < P {
                ninf.store(sl.add(k));
                k += 4;
            }
            for o in [0usize, 4, 8, 12] {
                ninf.store(sl.add((k + o).min(P - 4)));
            }
            let mv = *pl.moves.get_unchecked(t * m + b);
            let (tc, td) = (*pl.fleet.tc.get_unchecked(b), *pl.fleet.td.get_unchecked(b));
            let (ni, na) = (n as i32, *pl.acnt.get_unchecked(t * m + b) as usize);
            for z in 0..nzb {
                let shz = ss * *pl.shift.get_unchecked((t * nzb + z) * mp + b);
                let at = pl.atoms.as_ptr().add(((t * m + b) * nzb + z) * pl.alen);
                let (mut wsum, mut k00) = (0.0, 0.0);
                for q in 0..na {
                    let at = at.add(q * 8);
                    for i in 0..4 {
                        let p = *at.add(i) - shz;
                        let wt = *at.add(4 + i);
                        let (tau_c, tau_d) = ((p + TX) * tc, (p - TX) * td);
                        let ic = count_gt::<P>(sl, tau_c);
                        let id = count_gt::<P>(sl, tau_d).max(ic);
                        let i1 = (ic as i32 + mv.oc).max(0).min(ni) as usize;
                        let i2 = ic.max(i1);
                        let i3 = (id + 1).min(n).max(i2);
                        let i4 = (id + mv.od as usize).min(n).max(i3);
                        let (wc, wd) = (wt * tau_c, wt * tau_d);
                        let a1 = wt * g * *nx.add(ic) - wc * (ic as f64 * hx);
                        let a3 = wt * g * *nx.add(id) - wd * (id as f64 * hx);
                        wsum += wt;
                        k00 -= wc * mv.dc;
                        let r1 = dr.add(4 * i1);
                        V::load(r1).add(V::four(wc * mv.dc + a1, wc, 0.0, -wt)).store(r1);
                        let r2 = dr.add(4 * i2);
                        V::load(r2).add(V::four(-a1, -wc, wt, 0.0)).store(r2);
                        let r3 = dr.add(4 * i3);
                        V::load(r3).add(V::four(a3, wd, -wt, 0.0)).store(r3);
                        let r4 = dr.add(4 * i4);
                        V::load(r4).add(V::four(wd * mv.dd - a3, -wd, 0.0, 0.0)).store(r4);
                        *dw.add(i4) += wt;
                    }
                }
                let mut s = V::four(k00, 0.0, 0.0, wsum);
                let mut wd = 0.0;
                let (fc, fd) = (V::set(mv.fc), V::set(mv.fd));
                let (qc, qd) = (nx.add(mv.sc as usize), nx.sub(mv.sd as usize));
                let mut ix = V::four(0.0, 1.0, 2.0, 3.0);
                let first = if z == 0 { zero } else { V::set(1.0) };
                let mut k = 0;
                while k < n {
                    for o in [0usize, 4, 8, 12] {
                        let i = k + o;
                        let r = dr.add(4 * i);
                        let s0 = s.add(V::load(r));
                        let s1 = s0.add(V::load(r.add(4)));
                        let s2 = s1.add(V::load(r.add(8)));
                        let s3 = s2.add(V::load(r.add(12)));
                        s = s3;
                        zero.store(r);
                        zero.store(r.add(4));
                        zero.store(r.add(8));
                        zero.store(r.add(12));
                        let w0 = wd + *dw.add(i);
                        let w1 = w0 + *dw.add(i + 1);
                        let w2 = w1 + *dw.add(i + 2);
                        wd = w2 + *dw.add(i + 3);
                        let vd = V::four(w0, w1, w2, wd);
                        zero.store(dw.add(i));
                        let [k0, k1, wi, wc] = V::turn(s0, s1, s2, s3);
                        let (c0, c1) = (V::load(qc.add(i)), V::load(qc.add(i + 1)));
                        let (d0, d1) = (V::load(qd.add(i)), V::load(qd.add(i + 1)));
                        let e = wi.mul(V::load(nx.add(i))).add(wc.mul(c0.add(fc.mul(c1.sub(c0))))).add(vd.mul(d0.add(fd.mul(d1.sub(d0)))));
                        let v = k0.add(k1.mul(ix.mul(vh))).add(vg.mul(e));
                        v.add(first.mul(V::load(cu.add(i)))).store(cu.add(i));
                        ix = ix.add(V::set(4.0));
                    }
                    k += 16;
                }
                // rows past the grid collected the ends of the last regions
                for o in [0usize, 4] {
                    zero.store(dr.add(4 * n + o));
                    zero.store(dw.add(n + o));
                }
            }
            let (a, e) = (V::set(*cu), V::set(*cu.add(n - 1)));
            a.store(cu.sub(8));
            a.store(cu.sub(4));
            let end = cu.add(n);
            let left = w - PAD - n;
            for o in [0usize, 4, 8, 12] {
                e.store(end.add(o.min(left - 4)));
            }
        }
    }
}

/// Table value at coordinate x in [0, 1] (the copy behind the row covers x = 1).
#[inline(always)]
unsafe fn table_at(v: *const f64, fl: f64, x: f64) -> f64 {
    let g = x * fl;
    let j = g as usize;
    let (a, b) = (*v.add(j), *v.add(j + 1));
    a + (g - j as f64) * (b - a)
}

/// Step decision for the state w.soc and battery prices w.price: every battery's own optimum if the lines allow it,
/// else the step LP over the value segments. Action in lp.u, congestion charges in w.pi; true if a line binds.
#[inline(always)]
unsafe fn policy_kernel<V: Lanes>(pl: &Planner, w: &mut StepWork, lp: &mut LpWork, t: usize, stride: usize) -> bool {
    let (n, m, mp, nl, nlp) = (pl.n, pl.m, pl.mp, pl.nl, pl.nlp);
    let fl = (n - 1) as f64;
    let hx = 1.0 / fl;
    let row0 = pl.tab.as_ptr().add((t + 1) * m * pl.w + PAD);
    grow(&mut lp.u, mp);
    let u = lp.u.as_mut_ptr();
    let q = &pl.fleet;
    let (zero, one) = (V::set(0.0), V::set(1.0));
    let (tx, vh, vdt) = (V::set(TX), V::set(hx), V::set(DT));
    macro_rules! at { ($v:expr, $i:expr) => { V::load($v.as_ptr().add($i)) }; }
    let mut b = 0;
    while b < mp {
        for i in [b, b + 4] {
            let s = at!(w.soc, i);
            s.mul(at!(q.xa, i)).sub(at!(q.xb, i)).max(zero).min(one).store(w.x0.as_mut_ptr().add(i));
            zero.sub(at!(q.smax, i).sub(s).max(zero).mul(at!(q.ca, i)).min(at!(q.pc, i))).store(w.lo.as_mut_ptr().add(i));
            s.sub(at!(q.smin, i)).max(zero).mul(at!(q.da, i)).min(at!(q.pd, i)).store(w.hi.as_mut_ptr().add(i));
            let p = at!(w.price, i);
            p.add(tx).mul(at!(q.tc, i)).mul(vh).store(w.xc.as_mut_ptr().add(i));
            p.sub(tx).mul(at!(q.td, i)).mul(vh).store(w.xd.as_mut_ptr().add(i));
        }
        b += 8;
    }
    // thresholds: first grid point whose following slope is at or below tau
    macro_rules! search { ($steps:expr, $half:expr) => {{
        let m1 = n - 1;
        let mut b = 0;
        while b < m {
            for i in [b, b + 1] {
                if i >= m { break; }
                let v = row0.add(i * pl.w);
                let (tc, td) = (*w.xc.get_unchecked(i), *w.xd.get_unchecked(i));
                let (mut c, mut d, mut s) = (0usize, 0usize, $half);
                for _ in 0..$steps {
                    let (kc, kd) = (c + s - 1, d + s - 1);
                    let (jc, jd) = (kc.min(m1 - 1), kd.min(m1 - 1));
                    c += ((kc < m1) & (*v.add(jc + 1) - *v.add(jc) > tc)) as usize * s;
                    d += ((kd < m1) & (*v.add(jd + 1) - *v.add(jd) > td)) as usize * s;
                    s >>= 1;
                }
                *w.xc.get_unchecked_mut(i) = c.min(m1) as f64 * hx;
                *w.xd.get_unchecked_mut(i) = d.min(m1) as f64 * hx;
            }
            b += 2;
        }
    }}; }
    if n <= 16 { search!(4, 8usize) } else if n <= 64 { search!(6, 32usize) } else { search!(7, 64usize) }
    let eps = V::set(1e-12);
    let mut b = 0;
    while b < mp {
        for i in [b, b + 4] {
            let (x0, xc, xd) = (at!(w.x0, i), at!(w.xc, i), at!(w.xd, i));
            let (up, dn) = (xc.sub(x0), x0.sub(xd));
            let a = eps.lt(dn).pick(dn.mul(at!(q.kd, i)), zero);
            let a = eps.lt(up).pick(zero.sub(up.mul(at!(q.kc, i))), a);
            a.max(at!(w.lo, i)).min(at!(w.hi, i)).store(u.add(i));
        }
        b += 8;
    }
    let f = w.f.as_mut_ptr();
    let base = pl.base.as_ptr().add(t * nlp);
    let mut l = 0;
    while l < nl {
        V::load(base.add(l)).store(f.add(l));
        V::load(base.add(l + 4)).store(f.add(l + 4));
        l += 8;
    }
    mix_cols::<V>(f, pl.ptb.as_ptr(), nl, nlp, u, m);
    let mut over = 0u32;
    let mut l = 0;
    while l < nl {
        let mut top = zero;
        for o in [l, l + 4, l + 8, l + 12] {
            let x = V::load(f.add(o));
            top = top.max(x.max(zero.sub(x)).sub(at!(pl.lim, o)));
        }
        over |= zero.lt(top).bits();
        l += 16;
    }
    if over == 0 {
        return false;
    }
    let ns;
    let flat = stride + 1 >= n;
    if flat {
        // one segment per battery and direction: slots 0..mp discharge, mp..2 mp charge
        ns = 2 * mp;
        lp.segs.reserve(ns);
        let mut b = 0;
        while b < mp {
            for i in [b, b + 4] {
                let x0 = at!(w.x0, i);
                x0.sub(at!(w.hi, i).div(at!(q.kd, i))).max(zero).store(w.xd.as_mut_ptr().add(i));
                x0.sub(at!(w.lo, i).div(at!(q.kc, i))).min(one).store(w.xc.as_mut_ptr().add(i));
            }
            b += 8;
        }
        let mut b = 0;
        while b < m {
            for i in [b, b + 1] {
                if i >= m { break; }
                let v = row0.add(i * pl.w);
                *w.v0.get_unchecked_mut(i) = table_at(v, fl, *w.x0.get_unchecked(i));
                *w.vdn.get_unchecked_mut(i) = table_at(v, fl, *w.xd.get_unchecked(i));
                *w.vup.get_unchecked_mut(i) = table_at(v, fl, *w.xc.get_unchecked(i));
            }
            b += 2;
        }
        let g = &mut lp.segs;
        let small = V::set(1e-9);
        let mut b = 0;
        while b < mp {
            for i in [b, b + 4] {
                let (x0, p, cap, dg, v0) = (at!(w.x0, i), at!(w.price, i), at!(q.cap, i), at!(q.dg, i), at!(w.v0, i));
                let ub = x0.sub(at!(w.xd, i)).mul(at!(q.kd, i)).min(at!(w.hi, i));
                let c = vdt.mul(p.sub(tx)).sub(dg.mul(ub)).sub(cap.mul(v0.sub(at!(w.vdn, i))).div(ub.max(eps)));
                c.store(g.c.as_mut_ptr().add(i));
                small.lt(ub).pick(ub, zero).store(g.ub.as_mut_ptr().add(i));
                let ub = at!(w.xc, i).sub(x0).mul(at!(q.kc, i)).min(zero.sub(at!(w.lo, i)));
                let c = cap.mul(at!(w.vup, i).sub(v0)).div(ub.max(eps)).sub(vdt.mul(p.add(tx))).sub(dg.mul(ub));
                c.store(g.c.as_mut_ptr().add(mp + i));
                small.lt(ub).pick(ub, zero).store(g.ub.as_mut_ptr().add(mp + i));
            }
            b += 8;
        }
        if g.flat != mp {
            for i in 0..mp {
                (g.bat[i], g.bat[mp + i], g.sgn[i], g.sgn[mp + i]) = (i as u32, i as u32, 1.0, -1.0);
            }
            g.flat = mp;
        }
    } else {
        ns = value_segments(pl, w, &mut lp.segs, row0, stride);
        lp.segs.flat = 0;
    }
    // first try: a few most violated lines at a time and a short iteration cap; then more rows, then all lines and the full cap
    let p = &pl.params;
    let soft = if flat { p.ro_cap } else { 0 };
    let bs = core::slice::from_raw_parts(base, nlp);
    let mut rmx = RMAX.min(nl);
    let mut keep = p.rkeep;
    let mut cap = if keep > 0 { p.lp_iter_cap.min(p.it_short) } else { p.lp_iter_cap };
    loop {
        let ok = if flat { dual_kernel::<V, true>(lp, ns, bs, &pl.lim, &pl.ptb, &pl.ptl, m, nl, rmx, keep, cap, soft) } else { dual_kernel::<V, false>(lp, ns, bs, &pl.lim, &pl.ptb, &pl.ptl, m, nl, rmx, keep, cap, soft) };
        if ok {
            break;
        }
        if lp.rows.len() >= rmx && rmx < nl {
            rmx = (2 * rmx).min(nl);
        } else if keep > 0 {
            keep = 0;
            cap = p.lp_iter_cap;
        } else {
            // no solution: keep still, the caller's feasibility check has the last word
            core::ptr::write_bytes(lp.u.as_mut_ptr(), 0, mp);
            return false;
        }
    }
    let u = lp.u.as_mut_ptr();
    let mut b = 0;
    while b < mp {
        for i in [b, b + 4] {
            V::load(u.add(i)).max(at!(w.lo, i)).min(at!(w.hi, i)).store(u.add(i));
            zero.store(w.pi.as_mut_ptr().add(i));
        }
        b += 8;
    }
    let nr = lp.rows.len();
    for k in 0..nr {
        let (l, d) = *lp.rows.get_unchecked(k);
        let y = lp.y.get_unchecked_mut(k);
        // from here on: signed charge per unit of line coefficient
        *y *= d as f64 / DT;
        if *y != 0.0 {
            axpy_v::<V>(w.pi.as_mut_ptr(), pl.ptl.as_ptr().add(l * mp), *y, mp);
        }
    }
    true
}

/// Value segments of every battery's possible moves (away from its present charge in both directions, cut at every
/// stride-th grid point), padded to a multiple of 16. Returns their number.
#[inline(always)]
unsafe fn value_segments(pl: &Planner, w: &StepWork, g: &mut Segs, row0: *const f64, stride: usize) -> usize {
    let (n, m) = (pl.n, pl.m);
    let fl = (n - 1) as f64;
    let h1 = stride as f64 / fl;
    let q = &pl.fleet;
    g.reserve(m * 2 * (n / stride + 3) + 16);
    let mut ns = 0usize;
    for b in 0..m {
        let v = row0.add(b * pl.w);
        let (x0, lo, hi, p, cap, dg) = (w.x0[b], w.lo[b], w.hi[b], w.price[b], q.cap[b], q.dg[b]);
        let v0 = table_at(v, fl, x0);
        for (sg, room, k) in [(1.0, hi, q.kd[b]), (-1.0, -lo, q.kc[b])] {
            if room <= 1e-9 {
                continue;
            }
            // distance from x0 in the direction of the move
            let end = if sg > 0.0 { (room / k).min(x0) } else { (room / k).min(1.0 - x0) };
            let ve = table_at(v, fl, (x0 - sg * end).max(0.0).min(1.0));
            let (mut za, mut ua, mut va) = (0.0, 0.0, v0);
            let mut cut = if sg > 0.0 { (x0 / h1 - 1e-9).floor() } else { (x0 / h1 + 1e-9).floor() + 1.0 };
            while za < end - 1e-12 {
                let xk = cut * h1;
                let zk = sg * (x0 - xk);
                let (zb, vb) = if zk < end { (zk, table_at(v, fl, xk)) } else { (end, ve) };
                let ub = (zb * k).min(room);
                let len = ub - ua;
                *g.bat.get_unchecked_mut(ns) = b as u32;
                *g.sgn.get_unchecked_mut(ns) = sg;
                *g.ub.get_unchecked_mut(ns) = len;
                *g.c.get_unchecked_mut(ns) = sg * DT * p - DT * TX - dg * (ua + ub) + cap * (vb - va) / len;
                ns += (len > 1e-12) as usize;
                (za, ua, va) = (zb, ub, vb);
                cut -= sg;
            }
        }
    }
    for i in ns..(ns + 15) & !15 {
        (g.bat[i], g.sgn[i], g.ub[i], g.c[i]) = (0, 0.0, 0.0, 0.0);
    }
    ns
}

/// Quantile of the standard normal at u in [0, 1) from the table.
#[inline(always)]
unsafe fn normal_at(q: *const f64, u: f64) -> f64 {
    let x = u * 1024.0;
    let i = x as usize;
    let (a, b) = (*q.add(i), *q.add(i + 1));
    a + (x - i as f64) * (b - a)
}

#[inline(always)]
unsafe fn rollout_kernel<V: Lanes>(pl: &Planner, w: &mut StepWork, lp: &mut LpWork, est: &mut [f64], mest: &mut [f64], rng: &mut SmallRng, t0: usize, socs: &[f64], count: usize) {
    let (h, m, mp, nn, nzb, knp) = (pl.h, pl.m, pl.mp, pl.nn, pl.params.zbins, pl.knp);
    let zero = V::set(0.0);
    est[t0 * nzb * mp..].fill(0.0);
    mest[t0 * nzb * knp..].fill(0.0);
    let mut cnt = vec![0.0f64; h * nzb];
    let anti = pl.params.anti && count > 1;
    w.eps.resize(h * nn, 0.0);
    let qt = pl.qtab.as_ptr();
    let (s7, s3) = (pl.sigma * 0.7f64.sqrt(), pl.sigma * 0.3f64.sqrt());
    const U53: f64 = 1.0 / (1u64 << 53) as f64;
    const U32: f64 = 1.0 / (1u64 << 32) as f64;
    let q = &pl.fleet;
    for r in 0..count {
        w.soc[..m].copy_from_slice(&socs[..m]);
        for t in t0..h {
            // prices of step t: common factor stratified over the rollouts, node noise mirrored in odd rollouts
            let uz = (((r + t * 5) % count) as f64 + (rng.gen::<u64>() >> 11) as f64 * U53) / count as f64;
            let z = ((uz * nzb as f64) as usize).min(nzb - 1);
            let com = 1.0 + s7 * normal_at(qt, uz);
            let prem = CONG_PREMIUM * normal_at(qt, (rng.gen::<u64>() >> 11) as f64 * U53).max(0.0);
            let (da, pc) = (pl.nda.as_ptr().add(t * nn), pl.npc.as_ptr().add(t * nn));
            let mirror = anti && r % 2 == 1;
            let ep = w.eps.as_mut_ptr().add(t * nn);
            let np = w.node_p.as_mut_ptr();
            let mut j = 0;
            while j < nn {
                let mut jump = 0u32;
                for i in j..j + 4 {
                    let e = normal_at(qt, (rng.gen::<u64>() >> 11) as f64 * U53);
                    let e = if mirror { -*ep.add(i) } else { e };
                    *ep.add(i) = e;
                    let g = rng.gen::<u64>();
                    let c = ((g as u32) as f64 * U32) < *pc.add(i);
                    *np.add(i) = *da.add(i) * (com + s3 * e) + if c { prem } else { 0.0 };
                    jump |= (((g >> 32) as f64 * U32 < pl.rho) as u32) << (i - j);
                }
                while jump != 0 {
                    let i = j + jump.trailing_zeros() as usize;
                    jump &= jump - 1;
                    let v = 1.0 - (rng.gen::<u64>() >> 11) as f64 * U53;
                    *np.add(i) += *da.add(i) * v.powf(-1.0 / pl.alpha);
                }
                j += 4;
            }
            let mut b = 0;
            while b < m {
                for i in [b, b + 1, b + 2, b + 3] {
                    if i >= m { break; }
                    *w.price.get_unchecked_mut(i) = (*np.add(*pl.node_of.get_unchecked(i) as usize)).max(PRICE_MIN).min(PRICE_MAX);
                }
                b += 4;
            }
            let binds = policy_kernel::<V>(pl, w, lp, t, usize::MAX / 2);
            let i = t * nzb + z;
            *cnt.get_unchecked_mut(i) += 1.0;
            if binds {
                axpy_v::<V>(est.as_mut_ptr().add(i * mp), w.pi.as_ptr(), 1.0, mp);
                if knp > 0 {
                    for k in 0..lp.rows.len() {
                        let y = *lp.y.get_unchecked(k);
                        if y != 0.0 {
                            axpy_v::<V>(mest.as_mut_ptr().add(i * knp), pl.ptm.as_ptr().add(lp.rows.get_unchecked(k).0 * knp), y, knp);
                        }
                    }
                }
            }
            let u = lp.u.as_ptr();
            let mut b = 0;
            while b < mp {
                for i in [b, b + 4] {
                    let x = V::load(u.add(i));
                    let at = w.soc.as_mut_ptr().add(i);
                    let up = zero.sub(x).max(zero).mul(V::load(q.ec.as_ptr().add(i)));
                    let dn = x.max(zero).mul(V::load(q.ed.as_ptr().add(i)));
                    V::load(at).add(up).sub(dn).max(V::load(q.smin.as_ptr().add(i))).min(V::load(q.smax.as_ptr().add(i))).store(at);
                }
                b += 8;
            }
        }
    }
    // means per price bin, shrunk toward the step mean
    let ks = pl.params.sprior;
    for t in t0..h {
        for (v, d) in [(est.as_mut_ptr(), mp), (mest.as_mut_ptr(), knp)] {
            let ct: f64 = (0..nzb).map(|z| cnt[t * nzb + z]).sum();
            let mut j = 0;
            while j < d {
                let mut s = [zero; 2];
                for z in 0..nzb {
                    let q = v.add((t * nzb + z) * d + j);
                    s[0] = s[0].add(V::load(q));
                    s[1] = s[1].add(V::load(q.add(4)));
                }
                for z in 0..nzb {
                    let q = v.add((t * nzb + z) * d + j);
                    let (a, c) = (V::set(ks / ct), V::set(1.0 / (cnt[t * nzb + z] + ks)));
                    V::load(q).add(a.mul(s[0])).mul(c).store(q);
                    V::load(q.add(4)).add(a.mul(s[1])).mul(c).store(q.add(4));
                }
                j += 8;
            }
        }
    }
}

/// Solo deliverable power per step and battery: (max charge MW, max discharge MW) when every other battery idles,
/// from the exogenous flows of that step (known in advance) and the line limits.
fn solo_caps(ch: &Challenge, base: &[f64], nlp: usize, lim: &[f64]) -> Vec<(f64, f64)> {
    let m = ch.num_batteries;
    let nl = ch.network.flow_limits.len();
    // reciprocal line coefficients (huge when negligible: such a line never binds)
    let mut inv = vec![1e200; m * nlp];
    for (b, bat) in ch.batteries.iter().enumerate() {
        for l in 0..nl {
            let a = ch.network.ptdf[l][bat.node];
            if a.abs() >= 1e-12 { inv[b * nlp + l] = 1.0 / a; }
        }
    }
    let mut out = Vec::with_capacity(ch.num_steps * m);
    for t in 0..ch.num_steps {
        for (b, bat) in ch.batteries.iter().enumerate() {
            let (c, d) = headroom(&base[t * nlp..(t + 1) * nlp], lim, &inv[b * nlp..(b + 1) * nlp]);
            out.push((bat.power_charge_mw.min(c), bat.power_discharge_mw.min(d)));
        }
    }
    out
}
run_wide!(headroom, headroom_kernel; f: &[f64], lim: &[f64], inv: &[f64]; (f64, f64));

/// Largest charge and discharge at one node before the first line (flows f, reciprocal coefficients inv) is full.
#[inline(always)]
unsafe fn headroom_kernel<V: Lanes>(f: &[f64], lim: &[f64], inv: &[f64]) -> (f64, f64) {
    let zero = V::set(0.0);
    let tiny = V::set(1e-100);
    let (mut c, mut d) = (V::set(f64::INFINITY), V::set(f64::INFINITY));
    let mut l = 0;
    while l < f.len() {
        for o in [l, l + 4] {
            let (x, lm, r) = (V::load(f.as_ptr().add(o)), V::load(lim.as_ptr().add(o)), V::load(inv.as_ptr().add(o)));
            let (up, dn) = (lm.sub(x).max(zero).add(tiny).mul(r), lm.add(x).max(zero).add(tiny).mul(r));
            d = d.min(up.max(zero.sub(dn)));
            c = c.min(dn.max(zero.sub(up)));
        }
        l += 8;
    }
    let (mut a, mut b) = ([0.0f64; 4], [0.0f64; 4]);
    c.store(a.as_mut_ptr());
    d.store(b.as_mut_ptr());
    (a[0].min(a[1]).min(a[2].min(a[3])), b[0].min(b[1]).min(b[2].min(b[3])))
}

/// Per step from t0 on and battery: the share of a simultaneous full-power move of the whole fleet (charge, discharge)
/// that the lines close to the battery carry.
fn fleet_share(ch: &Challenge, base: &[f64], nlp: usize, t0: usize) -> Vec<(f64, f64)> {
    let ptdf = &ch.network.ptdf;
    let lim = &ch.network.flow_limits;
    let nl = lim.len();
    let mv: Vec<f64> = (0..nl).map(|l| ch.batteries.iter().map(|b| ptdf[l][b.node] * b.power_discharge_mw).sum()).collect();
    let share = |f: f64, d: f64, l: f64| -> f64 {
        if d.abs() < 1e-9 { 1.0 } else if d > 0.0 { ((l - f) / d).clamp(0.0, 1.0) } else { ((l + f) / -d).clamp(0.0, 1.0) }
    };
    let near: Vec<Vec<usize>> = ch.batteries.iter().map(|bat| {
        let reach = (0..nl).map(|l| ptdf[l][bat.node].abs()).fold(0.0, f64::max);
        (0..nl).filter(|&l| ptdf[l][bat.node].abs() >= 0.1 * reach).collect()
    }).collect();
    let mut out = Vec::with_capacity((ch.num_steps - t0) * ch.num_batteries);
    for t in t0..ch.num_steps {
        let s: Vec<(f64, f64)> = (0..nl).map(|l| (share(base[t * nlp + l], -mv[l], lim[l]), share(base[t * nlp + l], mv[l], lim[l]))).collect();
        for nb in near.iter() {
            out.push(nb.iter().fold((1.0f64, 1.0f64), |a, &l| (a.0.min(s[l].0), a.1.min(s[l].1))));
        }
    }
    out
}

fn feasible(ch: &Challenge, st: &State, u: &[f64]) -> bool {
    for (b, &a) in u.iter().enumerate() {
        let (lo, hi) = st.action_bounds[b];
        if a < lo || a > hi || !a.is_finite() {
            return false;
        }
    }
    let inj = ch.compute_total_injections(st, u);
    let f = ch.network.compute_flows(&inj);
    ch.network.verify_flows(&f).is_ok()
}

fn shrink_to_feasible(ch: &Challenge, st: &State, u: Vec<f64>) -> Vec<f64> {
    let m = u.len();
    let clamp = |v: &mut Vec<f64>| {
        for b in 0..m {
            let (lo, hi) = st.action_bounds[b];
            v[b] = v[b].clamp(lo, hi);
        }
    };
    let mut lo = 0.0;
    let mut hi = 1.0;
    for _ in 0..40 {
        let mid = 0.5 * (lo + hi);
        let mut v: Vec<f64> = u.iter().map(|x| x * mid).collect();
        clamp(&mut v);
        if feasible(ch, st, &v) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let mut v: Vec<f64> = u.iter().map(|x| x * lo).collect();
    clamp(&mut v);
    if feasible(ch, st, &v) {
        v
    } else {
        vec![0.0; m]
    }
}

// ---------------------------------------------------------------------------------------------
// Sparse bounded dual simplex:  max c.x  s.t.  A x + s = b, 0 <= x <= ub, s >= 0, rows added on demand.
// Starts from the unconstrained optimum (dual feasible, every slack basic); each added row enters with its slack
// basic, so the basis stays dual feasible and only violated rows cost pivots. Long-step ratio test with bound flips.
struct SpLp {
    nv: usize,
    c: Vec<f64>,
    ub: Vec<f64>,
    x: Vec<f64>,
    ridx: Vec<Vec<usize>>,
    rval: Vec<Vec<f64>>,
    cols: Vec<Vec<(usize, f64)>>,
    xs: Vec<f64>,
    basis: Vec<usize>,
    isb: Vec<bool>,
    sb: Vec<bool>,
    binv: Vec<f64>,
    rs: usize,
    tmp: Vec<f64>,
    tmp2: Vec<f64>,
    y: Vec<f64>,
}

impl SpLp {
    fn new(c: Vec<f64>, ub: Vec<f64>) -> Self {
        let nv = c.len();
        let x: Vec<f64> = (0..nv).map(|j| if c[j] > 0.0 { ub[j] } else { 0.0 }).collect();
        let rs = 32;
        SpLp { nv, c, ub, x, ridx: Vec::new(), rval: Vec::new(), cols: vec![Vec::new(); nv], xs: Vec::new(), basis: Vec::new(), isb: vec![false; nv], sb: Vec::new(), binv: vec![0.0; rs * rs], rs, tmp: vec![0.0; nv], tmp2: vec![0.0; nv], y: Vec::new() }
    }
    fn rows(&self) -> usize {
        self.ridx.len()
    }
    fn add_row(&mut self, idx: Vec<usize>, val: Vec<f64>, rhs: f64) {
        let i = self.rows();
        if i + 1 > self.rs {
            let ns = self.rs * 2;
            let mut nb = vec![0.0; ns * ns];
            for k in 0..i {
                nb[k * ns..k * ns + i].copy_from_slice(&self.binv[k * self.rs..k * self.rs + i]);
            }
            self.binv = nb;
            self.rs = ns;
        }
        let rs = self.rs;
        let mut lhs = 0.0;
        for (&j, &a) in idx.iter().zip(val.iter()) {
            lhs += a * self.x[j];
            self.tmp[j] = a;
            self.cols[j].push((i, a));
        }
        for c in 0..=i {
            self.binv[i * rs + c] = 0.0;
        }
        for k in 0..i {
            let jb = self.basis[k];
            if jb < self.nv {
                let a = self.tmp[jb];
                if a != 0.0 {
                    for c in 0..i {
                        self.binv[i * rs + c] -= a * self.binv[k * rs + c];
                    }
                }
            }
            self.binv[k * rs + i] = 0.0;
        }
        self.binv[i * rs + i] = 1.0;
        for &j in idx.iter() {
            self.tmp[j] = 0.0;
        }
        self.xs.push(rhs - lhs);
        self.y.push(0.0);
        self.basis.push(self.nv + i);
        self.sb.push(true);
        self.ridx.push(idx);
        self.rval.push(val);
    }
    fn val(&self, j: usize) -> f64 {
        if j < self.nv { self.x[j] } else { self.xs[j - self.nv] }
    }
    fn sub_basic(&mut self, k: usize, d: f64) {
        let jb = self.basis[k];
        if jb < self.nv { self.x[jb] -= d; } else { self.xs[jb - self.nv] -= d; }
    }
    /// Dual simplex until the basic variables respect their bounds. false: iteration cap / numerical trouble.
    fn solve(&mut self, iter_cap: usize) -> bool {
        let nv = self.nv;
        let rs = self.rs;
        let r = self.rows();
        let mut rho = vec![0.0; r];
        let mut touched: Vec<usize> = Vec::new();
        let mut yv = vec![0.0; r];
        let mut tflag = vec![false; r];
        let mut dbv = vec![0.0; r];
        let mut acl = vec![0.0; r];
        let mut cand: Vec<(f64, usize, f64)> = Vec::new();
        for _it in 0..iter_cap {
            let mut p = usize::MAX;
            let mut worst = 1e-9;
            let mut need_up = true;
            for k in 0..r {
                let jb = self.basis[k];
                let v = self.val(jb);
                let u = if jb < nv { self.ub[jb] } else { f64::INFINITY };
                if -v > worst {
                    worst = -v;
                    p = k;
                    need_up = true;
                } else if v - u > worst {
                    worst = v - u;
                    p = k;
                    need_up = false;
                }
            }
            if p == usize::MAX {
                return true;
            }
            yv.copy_from_slice(&self.y[..r]);
            let y = &yv;
            rho.copy_from_slice(&self.binv[p * rs..p * rs + r]);
            // alpha_p = rho^T A (tmp), y^T A (tmp2), via the sparse rows
            for i in 0..r {
                let (ri, yi) = (rho[i], y[i]);
                if ri != 0.0 || yi != 0.0 {
                    for (&j, &a) in self.ridx[i].iter().zip(self.rval[i].iter()) {
                        self.tmp[j] += ri * a;
                        self.tmp2[j] += yi * a;
                    }
                }
            }
            let sdir = if need_up { 1.0 } else { -1.0 };
            cand.clear();
            for i in 0..r {
                for &j in self.ridx[i].iter() {
                    let a = self.tmp[j] * sdir;
                    if a == 0.0 {
                        continue;
                    }
                    if !self.isb[j] && a.abs() > 1e-12 && self.ub[j] > 0.0 {
                        let d = self.c[j] - self.tmp2[j];
                        if a < 0.0 && self.x[j] <= 0.0 {
                            cand.push(((-d).max(0.0) / (-a), j, -a * self.ub[j]));
                        } else if a > 0.0 && self.x[j] >= self.ub[j] {
                            cand.push((d.max(0.0) / a, j, a * self.ub[j]));
                        }
                    }
                    self.tmp[j] = 0.0; // each column is visited once
                }
            }
            for i in 0..r {
                for &j in self.ridx[i].iter() {
                    self.tmp2[j] = 0.0;
                }
            }
            for k in 0..r {
                if !self.sb[k] {
                    let a = rho[k] * sdir;
                    if a < -1e-12 {
                        cand.push((y[k].max(0.0) / (-a), nv + k, f64::INFINITY));
                    }
                }
            }
            if cand.is_empty() {
                return false;
            }
            cand.sort_unstable_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(core::cmp::Ordering::Equal));
            let mut slope = worst;
            let mut q = usize::MAX;
            let mut nflip = 0;
            let mut dqv;
            for &(_, j, cap) in cand.iter() {
                if j < nv && slope - cap > 1e-12 {
                    let dx = if self.x[j] <= 0.0 { self.ub[j] } else { -self.ub[j] };
                    self.x[j] += dx;
                    for &(i, a) in self.cols[j].iter() {
                        dbv[i] += a * dx;
                        if !tflag[i] {
                            tflag[i] = true;
                            touched.push(i);
                        }
                    }
                    slope -= cap;
                    nflip += 1;
                } else {
                    q = j;
                    break;
                }
            }
            if nflip > 0 {
                for k in 0..r {
                    let mut s = 0.0;
                    for &c in touched.iter() {
                        s += self.binv[k * rs + c] * dbv[c];
                    }
                    self.sub_basic(k, s);
                }
                for &c in touched.iter() {
                    tflag[c] = false;
                    dbv[c] = 0.0;
                }
                touched.clear();
            }
            if q == usize::MAX {
                return false;
            }
            if q < nv {
                let mut dqa = self.c[q];
                for &(i, a) in self.cols[q].iter() {
                    dqa -= self.y[i] * a;
                }
                dqv = dqa;
                for k in 0..r {
                    let mut s = 0.0;
                    for &(i, a) in self.cols[q].iter() {
                        s += self.binv[k * rs + i] * a;
                    }
                    acl[k] = s;
                }
            } else {
                dqv = -self.y[q - nv];
                let kq = q - nv;
                for k in 0..r {
                    acl[k] = self.binv[k * rs + kq];
                }
            }
            let piv = acl[p];
            if piv.abs() < 1e-13 {
                return false;
            }
            let jl = self.basis[p];
            let bl = if need_up { 0.0 } else { self.ub[jl.min(nv - 1)] };
            let dq = (self.val(jl) - bl) / piv;
            for k in 0..r {
                self.sub_basic(k, acl[k] * dq);
            }
            if q < nv { self.x[q] += dq; self.isb[q] = true; } else { self.xs[q - nv] += dq; self.sb[q - nv] = true; }
            if jl < nv { self.x[jl] = bl; self.isb[jl] = false; } else { self.xs[jl - nv] = 0.0; self.sb[jl - nv] = false; }
            self.basis[p] = q;
            let ip = 1.0 / piv;
            let ty = dqv * ip;
            for c in 0..r {
                self.y[c] += ty * rho[c];
                self.binv[p * rs + c] *= ip;
            }
            for k in 0..r {
                if k != p {
                    let f = acl[k];
                    if f != 0.0 {
                        for c in 0..r {
                            self.binv[k * rs + c] -= f * self.binv[p * rs + c];
                        }
                    }
                }
            }
        }
        false
    }
}

impl Planner {
    /// Endgame LP solved by the sparse dual simplex (same model as endgame_lp).
    fn endgame(&self, ch: &Challenge, st: &State) -> Option<Vec<f64>> {
        let (t, socs, prices, bounds) = (st.time_step, &st.socs, &st.rt_prices, &st.action_bounds);
        let (m, nlp) = (self.m, self.nlp);
        let k = self.h - t;
        let e0 = self.h - self.params.endgame.min(self.h);
        let nv = 2 * m * k;
        let lim = &ch.network.flow_limits;
        let nl = lim.len();
        let mut cvec = vec![0.0; nv];
        let mut ub = vec![0.0; nv];
        for s in 0..k {
            for (b, bat) in ch.batteries.iter().enumerate() {
                let p = if s == 0 { prices[bat.node] } else { self.exp_price[(t + s - e0) * m + b] };
                let ic = (s * m + b) * 2;
                cvec[ic] = -DT * (p + TX);
                cvec[ic + 1] = DT * (p - TX);
                if s == 0 {
                    ub[ic] = -bounds[b].0;
                    ub[ic + 1] = bounds[b].1;
                } else {
                    ub[ic] = bat.power_charge_mw;
                    ub[ic + 1] = bat.power_discharge_mw;
                }
            }
        }
        let mut lp = SpLp::new(cvec, ub);
        let mut have: Vec<(u8, usize, usize, i8)> = Vec::new();
        let mut f = vec![0.0; nl];
        for _round in 0..60 {
            let mut added = 0;
            for (b, bat) in ch.batteries.iter().enumerate() {
                let mut soc = socs[b];
                let (mut wu, mut su, mut wl, mut sl) = (1e-9 * bat.capacity_mwh, usize::MAX, 1e-9 * bat.capacity_mwh, usize::MAX);
                for s in 0..k {
                    let ic = (s * m + b) * 2;
                    soc += bat.efficiency_charge * DT * lp.x[ic].clamp(0.0, lp.ub[ic]) - DT / bat.efficiency_discharge * lp.x[ic + 1].clamp(0.0, lp.ub[ic + 1]);
                    if soc - bat.soc_max_mwh > wu && !have.contains(&(1, s, b, 1)) {
                        wu = soc - bat.soc_max_mwh;
                        su = s;
                    }
                    if bat.soc_min_mwh - soc > wl && !have.contains(&(1, s, b, -1)) {
                        wl = bat.soc_min_mwh - soc;
                        sl = s;
                    }
                }
                for (s0, sg) in [(su, 1i8), (sl, -1i8)] {
                    if s0 == usize::MAX {
                        continue;
                    }
                    have.push((1, s0, b, sg));
                    let sgf = sg as f64;
                    let mut idx = Vec::with_capacity(2 * (s0 + 1));
                    let mut val = Vec::with_capacity(2 * (s0 + 1));
                    for s in 0..=s0 {
                        idx.push((s * m + b) * 2);
                        val.push(sgf * bat.efficiency_charge * DT);
                        idx.push((s * m + b) * 2 + 1);
                        val.push(-sgf * DT / bat.efficiency_discharge);
                    }
                    let rhs = if sg > 0 { bat.soc_max_mwh - socs[b] } else { socs[b] - bat.soc_min_mwh };
                    lp.add_row(idx, val, rhs.max(0.0));
                    added += 1;
                }
            }
            if added == 0 {
                for s in 0..k {
                    f.copy_from_slice(&self.base[(t + s) * nlp..][..nl]);
                    for b in 0..m {
                        let u = lp.x[(s * m + b) * 2 + 1].clamp(0.0, lp.ub[(s * m + b) * 2 + 1]) - lp.x[(s * m + b) * 2].clamp(0.0, lp.ub[(s * m + b) * 2]);
                        if u != 0.0 {
                            let col = &self.ptb[b * nlp..][..nl];
                            for (fx, a) in f.iter_mut().zip(col.iter()) {
                                *fx += a * u;
                            }
                        }
                    }
                    for l in 0..nl {
                        let tol = lim[l] * 1e-9;
                        let sg: i8 = if f[l] > lim[l] + tol { 1 } else if f[l] < -lim[l] - tol { -1 } else { 0 };
                        if sg != 0 && !have.contains(&(0, s, l, sg)) {
                            have.push((0, s, l, sg));
                            let sgf = sg as f64;
                            let mut idx = Vec::with_capacity(2 * m);
                            let mut val = Vec::with_capacity(2 * m);
                            for b in 0..m {
                                let a = sgf * self.ptb[b * nlp + l];
                                if a.abs() > 1e-12 {
                                    idx.push((s * m + b) * 2);
                                    val.push(-a);
                                    idx.push((s * m + b) * 2 + 1);
                                    val.push(a);
                                }
                            }
                            lp.add_row(idx, val, lim[l] - sgf * self.base[(t + s) * nlp + l]);
                            added += 1;
                        }
                    }
                }
            }
            if added == 0 {
                let u: Vec<f64> = (0..m).map(|b| (lp.x[b * 2 + 1].clamp(0.0, lp.ub[b * 2 + 1]) - lp.x[b * 2].clamp(0.0, lp.ub[b * 2])).clamp(bounds[b].0, bounds[b].1)).collect();
                return Some(u);
            }
            if !lp.solve(20000) {
                return None;
            }
        }
        None
    }
}
