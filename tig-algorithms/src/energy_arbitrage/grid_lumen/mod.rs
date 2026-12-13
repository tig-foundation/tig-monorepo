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
// 3. Deliverability. The tables are rebuilt with per-step power caps and congestion charges estimated from
//    Monte Carlo rollouts of the policy itself (prices from the model above, fleet stepped through the network
//    LP), split by the common price factor. A few rounds of rollouts -> caps/charges -> tables.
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

#[derive(Clone, Debug)]
pub struct Params {
    pub grid: usize,
    pub zbins: usize,
    pub ebins: usize,
    pub ebins_cong: usize,
    pub nz: usize,
    pub cong_model: bool,
    pub lp_iter_cap: usize,
    pub rounds: usize,
    pub rollouts: usize,
    pub damp: f64,
    pub prior: f64,
    pub endgame: usize,
    pub grid_ro: usize,
    pub ecap: usize,
    pub capscale: f64,
    pub use_caps: bool,
    pub use_shift: bool,
    pub sprior: f64,
    pub sdamp: f64,
    pub ssmooth: usize,
    pub refresh: usize,
    pub rf_rounds: usize,
    pub rf_blend: f64,
    pub cfloor: f64,
    pub sscale: f64,
    pub sjump: f64,
    pub strat: bool,
    pub nend: usize,
    pub fend: f64,
    pub fall: f64,
    pub rf_rollouts: usize,
    pub lp_dual: bool,
    pub eg_live: bool,
    pub eg_dual: bool,
    pub rkeep: usize,
    pub ro_stride: usize,
    pub it_short: usize,
    pub disc: f64,
    pub disc_t: usize,
    pub rf_len: usize,
    pub sel: bool,
    pub ro_cap: usize,
    pub banks: usize,
    pub bjam: f64,
    pub bfrac: f64,
    pub rf_pow: f64,
    pub rf_far: f64,
    pub rf_tau: f64,
    pub anti: bool,
    pub live_stride: usize,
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
            grid: hp_usize(hp, "grid", 51).clamp(21, 2001),
            zbins: hp_usize(hp, "zbins", if m > 30 { 1 } else { 3 }).clamp(1, 16),
            ebins: hp_usize(hp, "ebins", 4).clamp(1, 64),
            ebins_cong: hp_usize(hp, "ebins_cong", 2).clamp(1, 16),
            nz: hp_usize(hp, "nz", if m > 30 { 1 } else { 4 }).clamp(1, 32),
            cong_model: hp_bool(hp, "cong_model", true),
            lp_iter_cap: hp_usize(hp, "lp_iter_cap", 20000),
            rounds: hp_usize(hp, "rounds", if m > 30 { 3 } else { 4 }),
            rollouts: hp_usize(hp, "rollouts", if m > 30 { 2 } else { 4 }),
            damp: hp_f64(hp, "damp", 0.0),
            prior: hp_f64(hp, "prior", 2.0),
            endgame: hp_usize(hp, "endgame", if m > 50 { 0 } else if m > 30 { 3 } else { 6 }),
            grid_ro: hp_usize(hp, "grid_ro", 11),
            ecap: hp_usize(hp, "ecap", 1).clamp(1, 8),
            capscale: hp_f64(hp, "capscale", 1.0).clamp(0.1, 10.0),
            use_caps: hp_bool(hp, "use_caps", true),
            use_shift: hp_bool(hp, "use_shift", true),
            sprior: hp_f64(hp, "sprior", if m > 30 { 0.1 } else { 2.0 }),
            sdamp: hp_f64(hp, "sdamp", if m > 30 { 0.9 } else { 0.6 }),
            ssmooth: hp_usize(hp, "ssmooth", 0),
            refresh: hp_usize(hp, "refresh", if m > 50 { 10 } else if m > 30 { 12 } else { 5 }),
            rf_rounds: hp_usize(hp, "rf_rounds", 1),
            rf_blend: hp_f64(hp, "rf_blend", if m > 80 { 0.7 } else if m > 30 { 0.6 } else { 0.5 }),
            cfloor: hp_f64(hp, "cfloor", 0.5),
            sscale: hp_f64(hp, "sscale", if m > 80 { 0.95 } else if m > 30 { 0.93 } else { 0.96 }),
            sjump: hp_f64(hp, "sjump", 1.0),
            strat: hp_bool(hp, "strat", true),
            nend: hp_usize(hp, "nend", 12),
            fend: hp_f64(hp, "fend", 0.8),
            fall: hp_f64(hp, "fall", 1.0),
            rf_rollouts: hp_usize(hp, "rf_rollouts", if m > 80 { 3 } else { 0 }),
            lp_dual: hp_bool(hp, "lp_dual", true),
            eg_live: hp_bool(hp, "eg_live", true),
            eg_dual: hp_bool(hp, "eg_dual", true),
            rkeep: hp_usize(hp, "rkeep", 4),
            ro_stride: hp_usize(hp, "ro_stride", if m > 30 { 50 } else { 1 }),
            it_short: hp_usize(hp, "it_short", 400),
            disc: hp_f64(hp, "disc", if m > 80 { 0.996 } else if m > 50 { 0.998 } else if m > 30 { 0.999 } else { 1.0 }).clamp(0.9, 1.0),
            disc_t: hp_usize(hp, "disc_t", 0),
            rf_len: hp_usize(hp, "rf_len", 0),
            sel: hp_bool(hp, "sel", m > 30),
            ro_cap: hp_usize(hp, "ro_cap", if m > 30 { (m / 2).saturating_sub(20).max(10) } else { 0 }),
            banks: hp_usize(hp, "banks", 0),
            bjam: hp_f64(hp, "bjam", 0.5),
            bfrac: hp_f64(hp, "bfrac", if m > 80 { 1.0 } else { 0.0 }),
            rf_pow: hp_f64(hp, "rf_pow", if m > 30 && m <= 50 { 1.3 } else { 1.0 }).clamp(0.3, 3.0),
            rf_far: hp_f64(hp, "rf_far", if m > 80 { 0.8 } else { -1.0 }),
            rf_tau: hp_f64(hp, "rf_tau", 24.0).max(1.0),
            anti: hp_bool(hp, "anti", m > 30),
            live_stride: hp_usize(hp, "live_stride", if m > 30 { 2 } else { 1 }),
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
/// Pareto(alpha) (support [1, inf)) in bins of the uniform: (conditional mean, probability).
fn pareto_bins(alpha: f64) -> Vec<(f64, f64)> {
    let edges: [f64; 10] = [0.0, 0.3, 0.55, 0.75, 0.88, 0.95, 0.985, 0.996, 0.999, 1.0];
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
struct Class {
    node: usize,
    ratio: f64, // power per unit capacity (MW / MWh)
    fmin: f64,
    fmax: f64,
    eta_c: f64,
    eta_d: f64,
}

pub struct Planner {
    n: usize, // grid points
    h: usize, // horizon
    classes: Vec<Class>, // one per battery (normalised parameters)
    nodes: Vec<usize>,
    base: Vec<Vec<f64>>, // exogenous line flows per step
    cong: Vec<Vec<f64>>, // congestion-premium probability per step and node
    exp_price: Vec<Vec<f64>>, // expected RT price per step and node
    // values[b][t * n + k] = V_t(x_k) for battery b scaled to unit capacity, t = 0..=h
    values: Vec<Vec<f64>>,
    // shift[(b * h + t) * nzb + k]: expected congestion charge ($/MWh) on battery b's injection at step t, price bin k
    shift: Vec<f64>,
    caps: Vec<(f64, f64)>,
    // fleet_theta[b * h + t]: share of a simultaneous full-fleet (charge, discharge) move that battery b's lines carry
    fleet_theta: Vec<(f64, f64)>,
    // ptb[b * nl + l] = PTDF of line l at battery b's node (contiguous per battery)
    ptb: Vec<f64>,
    // ptl[l * m + b] = same PTDF, contiguous per line
    ptl: Vec<f64>,
    // headroom ratios: |1/a| (0 when |a| < 1e-12), side flag (1 when a > 0), skip offset (1e300 when |a| < 1e-12)
    hr_ia: Vec<f64>,
    hr_pos: Vec<bool>,
    hr_big: Vec<f64>,
    // per line: largest |PTDF| over the battery nodes; 2 x largest battery power (headroom filter)
    amax: Vec<f64>,
    pmax2: f64,
    // flows of the last decided action (valid when lastf_ok)
    lastf: core::cell::RefCell<Vec<f64>>,
    lastf_ok: core::cell::Cell<bool>,
    // congestion indicator draw per step: (line, probability) for lines with a non-negligible probability
    cong_lines: Vec<Vec<(usize, f64)>>,
    // price atoms per (battery, step) before the congestion-charge shift: (price, weight, bin, shift factor)
    atom_cache: Vec<(f64, f64, usize, f64)>,
    atom_off: Vec<usize>,
    params: Params,
    live: bool,
    // banks: the planning fleet (one aggregate battery per bank) used for the rollouts, and each battery's bank
    bank_of: Vec<usize>,
    bank: Option<Box<(Challenge, Planner)>>,
    // bank fleet only: member nodes whose congestion charges are read off the line prices of every rollout LP
    mnodes: Vec<usize>,
    lasty: core::cell::RefCell<Vec<(usize, f64)>>,
    msh: core::cell::RefCell<Vec<f64>>,
    mshb: Vec<f64>,
    // full fleet: index of each battery's node in the bank fleet's member nodes
    mnode_of: Vec<usize>,
    // first battery at the same node (banked fleets: same node = same normalised table)
    twin: Vec<usize>,
}

impl Planner {
    pub fn new(ch: &Challenge, params: Params) -> Self {
        Self::new_m(ch, params, Vec::new())
    }

    fn new_m(ch: &Challenge, params: Params, mnodes: Vec<usize>) -> Self {
        let h = ch.num_steps;
        let n = params.grid;
        let classes: Vec<Class> = ch
            .batteries
            .iter()
            .map(|b| Class {
                node: b.node,
                ratio: b.power_discharge_mw.min(b.power_charge_mw) / b.capacity_mwh,
                fmin: b.soc_min_mwh / b.capacity_mwh,
                fmax: b.soc_max_mwh / b.capacity_mwh,
                eta_c: b.efficiency_charge,
                eta_d: b.efficiency_discharge,
            })
            .collect();
        let base: Vec<Vec<f64>> = (0..h).map(|t| line_flows(&ch.network.ptdf, &ch.exogenous_injections[t])).collect();
        let cong = if params.cong_model { congestion_probabilities(ch, &base) } else { vec![vec![0.0; ch.network.num_nodes]; h] };
        let nodes = ch.batteries.iter().map(|b| b.node).collect();
        let alpha = ch.market.params.tail_index;
        let jmean = if alpha > 1.0 { alpha / (alpha - 1.0) } else { 10.0 };
        let exp_price: Vec<Vec<f64>> = (0..h)
            .map(|t| {
                (0..ch.network.num_nodes)
                    .map(|i| {
                        let da = ch.market.day_ahead_prices[t][i];
                        da * (1.0 + ch.market.params.jump_probability * jmean) + CONG_PREMIUM * cong[t][i] * 0.398_942_280_401_432_7
                    })
                    .collect()
            })
            .collect();
        let nl = ch.network.flow_limits.len();
        let mut ptb = vec![0.0; ch.num_batteries * nl];
        let mut hr_ia = vec![0.0; ch.num_batteries * nl];
        let mut hr_pos = vec![true; ch.num_batteries * nl];
        let mut hr_big = vec![0.0; ch.num_batteries * nl];
        for (b, bat) in ch.batteries.iter().enumerate() {
            for l in 0..nl {
                let a = ch.network.ptdf[l][bat.node];
                ptb[b * nl + l] = a;
                if a.abs() < 1e-12 {
                    hr_big[b * nl + l] = 1e300;
                } else {
                    hr_ia[b * nl + l] = 1.0 / a.abs();
                    hr_pos[b * nl + l] = a > 0.0;
                }
            }
        }
        let amax: Vec<f64> = (0..nl).map(|l| (0..ch.num_batteries).map(|b| ptb[b * nl + l].abs()).fold(0.0, f64::max)).collect();
        let pmax2 = 2.0 * ch.batteries.iter().map(|b| b.power_charge_mw.max(b.power_discharge_mw)).fold(0.0, f64::max);
        let cong_lines: Vec<Vec<(usize, f64)>> = (0..h)
            .map(|t| {
                if t == 0 {
                    return Vec::new();
                }
                base[t - 1].iter().enumerate().filter_map(|(l, &fl)| {
                    let p = (fl.abs() / (CONG_TAU * ch.network.flow_limits[l])).powf(10.0);
                    if p > 1e-9 { Some((l, p)) } else { None }
                }).collect()
            })
            .collect();
        let ft = fleet_theta(ch, &base);
        let mut planner = Planner { n, h, classes, nodes, base, cong, exp_price, values: Vec::new(), shift: Vec::new(), caps: Vec::new(), fleet_theta: ft, ptl: (0..nl).flat_map(|l| (0..ch.num_batteries).map(move |b| (l, b))).map(|(l, b)| ptb[b * nl + l]).collect(), ptb, hr_ia, hr_pos, hr_big, amax, pmax2, lastf: core::cell::RefCell::new(Vec::new()), lastf_ok: core::cell::Cell::new(false), cong_lines, atom_cache: Vec::new(), atom_off: Vec::new(), params, live: false, bank_of: Vec::new(), bank: None, mnodes, lasty: core::cell::RefCell::new(Vec::new()), msh: core::cell::RefCell::new(Vec::new()), mshb: Vec::new(), mnode_of: Vec::new(), twin: Vec::new() };
        planner.build_atom_cache(ch);
        let nzb = planner.params.zbins * planner.params.ecap;
        let mut caps: Vec<(f64, f64)> = solo_caps(ch, &planner.base).into_iter().flat_map(|c| core::iter::repeat(c).take(nzb)).collect();
        if !planner.params.use_caps {
            caps = ch.batteries.iter().flat_map(|b| core::iter::repeat((b.power_charge_mw, b.power_discharge_mw)).take(h * nzb)).collect();
        }
        planner.shift = vec![0.0; ch.num_batteries * h * nzb];
        planner.mshb = vec![0.0; planner.mnodes.len() * h * nzb];
        if planner.params.bfrac > 0.0 {
            let mut u: Vec<usize> = ch.batteries.iter().map(|b| b.node).collect();
            u.sort();
            u.dedup();
            planner.params.banks = ((planner.params.bfrac * u.len() as f64).round() as usize).max(1);
        }
        if planner.params.banks > 0 && planner.params.banks < ch.num_batteries {
            planner.init_banks(ch);
            return planner;
        }
        let rounds = planner.params.rounds;
        // rollout rounds may run on a coarser grid; the final tables use the full grid
        let n_ro = planner.params.grid_ro;
        if rounds > 0 && n_ro >= 11 && n_ro < n {
            planner.n = n_ro;
        }
        planner.values = planner.build_values(ch, &caps, 0);
        for round in 0..rounds {
            let s0: Vec<f64> = ch.batteries.iter().map(|b| b.soc_initial_mwh).collect();
            let (est, sh) = planner.rollout_caps(ch, &caps, round as u64, 0, &s0);
            if planner.params.use_caps {
                let a = planner.params.damp;
                for (c, e) in caps.iter_mut().zip(est.iter()) {
                    c.0 = (1.0 - a) * c.0 + a * e.0;
                    c.1 = (1.0 - a) * c.1 + a * e.1;
                }
            }
            if planner.params.use_shift {
                let a = planner.params.sdamp;
                for (x, e) in planner.shift.iter_mut().zip(sh.iter()) {
                    *x = (1.0 - a) * *x + a * e;
                }
                let ms = planner.msh.borrow();
                for (x, e) in planner.mshb.iter_mut().zip(ms.iter()) {
                    *x = (1.0 - a) * *x + a * e;
                }
            }
            planner.values = planner.build_values(ch, &caps, 0);
        }
        if planner.n != n {
            planner.n = n;
            planner.values = planner.build_values(ch, &caps, 0);
        }
        planner.caps = caps;
        planner
    }

    /// Banks. Batteries are grouped by where they sit electrically: nodes whose PTDF on the lines that come close
    /// to their limits ("jam lines") is nearly the same see the same congestion, so their batteries behave as one.
    /// Each bank is one aggregate battery (summed capacity and power) at its capacity-weighted medoid node. The
    /// Monte Carlo rounds run on the bank fleet (far smaller step LPs); the congestion charges and power caps it
    /// learns are handed to every member, and the member tables are built once from them.
    fn init_banks(&mut self, ch: &Challenge) {
        let m = ch.num_batteries;
        let h = self.h;
        let nzb = self.params.zbins * self.params.ecap;
        let lim = &ch.network.flow_limits;
        let nl = lim.len();
        // jam lines: peak exogenous loading above bjam of the limit, weighted by that loading
        let jam: Vec<(usize, f64)> = (0..nl).filter_map(|l| {
            let r = (0..h).map(|t| self.base[t][l].abs()).fold(0.0, f64::max) / lim[l];
            if r > self.params.bjam { Some((l, r)) } else { None }
        }).collect();
        // feature of a node: MW of line flow per MW of nominal injection, relative to the line limit
        let feat = |nd: usize| -> Vec<f64> { jam.iter().map(|&(l, w)| w * ch.network.ptdf[l][nd] * 25.0 / lim[l]).collect() };
        let mut nodes: Vec<usize> = ch.batteries.iter().map(|b| b.node).collect();
        nodes.sort();
        nodes.dedup();
        // clusters: (members' nodes, capacity weight, weighted feature sum)
        let mut cl: Vec<(Vec<usize>, f64, Vec<f64>)> = nodes.iter().map(|&nd| {
            let w: f64 = ch.batteries.iter().filter(|b| b.node == nd).map(|b| b.capacity_mwh).sum();
            let f = feat(nd);
            (vec![nd], w, f.iter().map(|x| x * w).collect())
        }).collect();
        let k = self.params.banks;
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
        let mut red = ch.clone();
        red.batteries.clear();
        self.bank_of = vec![0; m];
        for (ci, c) in cl.iter().enumerate() {
            let cen: Vec<f64> = c.2.iter().map(|x| x / c.1).collect();
            let rep = *c.0.iter().min_by(|&&a, &&b| {
                let (fa, fb) = (feat(a), feat(b));
                let da: f64 = fa.iter().zip(cen.iter()).map(|(x, y)| (x - y).powi(2)).sum();
                let db: f64 = fb.iter().zip(cen.iter()).map(|(x, y)| (x - y).powi(2)).sum();
                da.partial_cmp(&db).unwrap()
            }).unwrap();
            let mut nb = ch.batteries[0].clone();
            nb.node = rep;
            let (mut e, mut pc, mut pd, mut lo, mut hi, mut s0) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
            for (b, bat) in ch.batteries.iter().enumerate() {
                if c.0.contains(&bat.node) {
                    self.bank_of[b] = ci;
                    e += bat.capacity_mwh; pc += bat.power_charge_mw; pd += bat.power_discharge_mw;
                    lo += bat.soc_min_mwh; hi += bat.soc_max_mwh; s0 += bat.soc_initial_mwh;
                }
            }
            nb.capacity_mwh = e; nb.power_charge_mw = pc; nb.power_discharge_mw = pd;
            nb.soc_min_mwh = lo; nb.soc_max_mwh = hi; nb.soc_initial_mwh = s0;
            red.batteries.push(nb);
        }
        red.num_batteries = red.batteries.len();
        let mut bp = self.params.clone();
        bp.banks = 0;
        bp.bfrac = 0.0;
        if bp.ro_cap > 0 { bp.ro_cap = (red.num_batteries / 2).saturating_sub(20).max(10); }
        let mut mn: Vec<usize> = ch.batteries.iter().map(|b| b.node).collect();
        mn.sort();
        mn.dedup();
        self.mnode_of = ch.batteries.iter().map(|b| mn.iter().position(|&x| x == b.node).unwrap()).collect();
        self.twin = ch.batteries.iter().map(|b| ch.batteries.iter().position(|c| c.node == b.node).unwrap()).collect();
        let rp = Planner::new_m(&red, bp, mn);
        self.take_bank(ch, &rp, 0, 1.0, 1.0);
        let mut caps = Vec::with_capacity(m * h * nzb);
        for b in 0..m {
            let (bat, bb) = (&ch.batteries[b], &red.batteries[self.bank_of[b]]);
            let o = self.bank_of[b] * h * nzb;
            for i in 0..h * nzb {
                caps.push((rp.caps[o + i].0 * bat.power_charge_mw / bb.power_charge_mw, rp.caps[o + i].1 * bat.power_discharge_mw / bb.power_discharge_mw));
            }
        }
        self.caps = caps;
        self.values = self.build_values(ch, &self.caps, 0);
        self.bank = Some(Box::new((red, rp)));
    }

    /// Member congestion charges from the bank fleet's (blend weight a from step t0 on).
    fn take_bank(&mut self, ch: &Challenge, rp: &Planner, t0: usize, a: f64, _w: f64) {
        let h = self.h;
        let nzb = self.params.zbins * self.params.ecap;
        for b in 0..ch.num_batteries {
            let k = self.mnode_of[b];
            for i in t0 * nzb..h * nzb {
                let x = &mut self.shift[b * h * nzb + i];
                *x = (1.0 - a) * *x + a * rp.mshb[k * h * nzb + i];
            }
        }
    }

    fn build_atom_cache(&mut self, ch: &Challenge) {
        let h = self.h;
        let ne = self.params.ecap;
        let zq = normal_bins(self.params.zbins);
        let eq = normal_bins(self.params.ebins);
        let eqc = normal_bins(self.params.ebins_cong);
        let zb = halfnormal_bins(self.params.nz);
        let pb = pareto_bins(ch.market.params.tail_index);
        let nj = if ch.market.params.jump_probability > 0.0 { zq.len() * pb.len() } else { 0 };
        let mut atoms: Vec<(f64, f64, usize)> = Vec::new();
        self.atom_cache.clear();
        self.atom_off = vec![0; ch.num_batteries * h + 1];
        for (bi, c) in self.classes.iter().enumerate() {
            for t in 0..h {
                self.atom_off[bi * h + t] = self.atom_cache.len();
                if t == 0 {
                    continue;
                }
                let da = ch.market.day_ahead_prices[t][c.node];
                build_atoms(&mut atoms, da, ch.market.params.volatility, ch.market.params.jump_probability, self.cong[t][c.node], &zq, &eq, &eqc, &zb, &pb, ne);
                let na = atoms.len();
                for (ai, a) in atoms.iter().enumerate() {
                    let f = if ai + nj >= na { self.params.sjump } else { 1.0 };
                    self.atom_cache.push((a.0, a.1, a.2, f));
                }
            }
        }
        self.atom_off[ch.num_batteries * h] = self.atom_cache.len();
    }

    fn build_values(&self, ch: &Challenge, caps: &[(f64, f64)], tmin: usize) -> Vec<Vec<f64>> {
        let h = self.h;
        let n = self.n;
        let ne = self.params.ecap;
        let zq = normal_bins(self.params.zbins);
        let nzb = self.params.zbins * ne;
        let eq = normal_bins(self.params.ebins);
        let eqc = normal_bins(self.params.ebins_cong);
        let zb = halfnormal_bins(self.params.nz);
        let pb = pareto_bins(ch.market.params.tail_index);
        let mut values: Vec<Vec<f64>> = Vec::with_capacity(ch.num_batteries);
        let mut kc = vec![0.0; nzb];
        let mut kd = vec![0.0; nzb];
        let mut scratch = DpScratch::default();
        let mut dtmp: Vec<f64> = Vec::with_capacity(n);
        let _ = (&zq, &eq, &eqc, &zb, &pb);
        for (bi, bat) in ch.batteries.iter().enumerate() {
            if !self.twin.is_empty() && self.twin[bi] != bi {
                let v = values[self.twin[bi]].clone();
                values.push(v);
                continue;
            }
            let c = &self.classes[bi];
            let mut v = vec![0.0; (h + 1) * n];
            for t in (tmin.max(1)..h).rev() {
                let atoms = &self.atom_cache[self.atom_off[bi * h + t]..self.atom_off[bi * h + t + 1]];
                let sh = &self.shift[(bi * h + t) * nzb..(bi * h + t + 1) * nzb];
                let (head, tail) = v.split_at_mut((t + 1) * n);
                let next = &tail[..n];
                let cur = &mut head[t * n..(t + 1) * n];
                for k in 0..nzb {
                    let (cc, cd) = caps[(bi * h + t) * nzb + k];
                    kc[k] = { let f = self.params.cfloor; f + (1.0 - f) * (self.params.capscale * cc / bat.power_charge_mw).clamp(0.0, 1.0) };
                    kd[k] = { let f = self.params.cfloor; f + (1.0 - f) * (self.params.capscale * cd / bat.power_discharge_mw).clamp(0.0, 1.0) };
                    if t + self.params.nend >= h || self.params.fall < 1.0 {
                        let (tc, td) = self.fleet_theta[bi * h + t];
                        let f = if t + self.params.nend >= h { self.params.fend } else { self.params.fall };
                        kc[k] = kc[k].min(f + (1.0 - f) * tc);
                        kd[k] = kd[k].min(f + (1.0 - f) * td);
                    }
                }
                if self.params.disc < 1.0 && (self.params.disc_t == 0 || t < self.params.disc_t) {
                    dtmp.clear();
                    let g = self.params.disc;
                    dtmp.extend(next.iter().map(|x| g * x));
                    dp_step(c, &dtmp, cur, atoms, sh, self.params.sscale, &kc, &kd, &mut scratch);
                } else {
                    dp_step(c, next, cur, atoms, sh, self.params.sscale, &kc, &kd, &mut scratch);
                }
            }
            values.push(v);
        }
        values
    }

    /// Monte Carlo rollouts of the current policy on prices sampled from the published RT model.
    /// For every battery and step: the power it could have moved given what the other batteries actually did
    /// (residual line headroom), averaged over the rollouts in which it wanted to move that way.
    fn rollout_caps(&self, ch: &Challenge, prev: &[(f64, f64)], round: u64, t0: usize, socs0: &[f64]) -> (Vec<(f64, f64)>, Vec<f64>) {
        let h = self.h;
        let m = ch.num_batteries;
        let nn = ch.network.num_nodes;
        let lim = &ch.network.flow_limits;
        let ptdf = &ch.network.ptdf;
        let mut seed = [0u8; 32];
        seed.copy_from_slice(&ch.seed);
        seed[0] ^= 0x5a;
        seed[1] ^= round as u8;
        let mut rng = SmallRng::from_seed(seed);
        let r_count = self.params.rollouts.max(1);
        // power caps are only read from the start rounds (refreshes keep the congestion charges alone)
        let need_caps = t0 == 0 && self.params.use_caps;
        let ne = self.params.ecap;
        let nzb = self.params.zbins * ne;
        let edges: Vec<f64> = (1..self.params.zbins).map(|k| norm_ppf(k as f64 / self.params.zbins as f64)).collect();
        let eedges: Vec<f64> = (1..ne).map(|k| norm_ppf(k as f64 / ne as f64)).collect();
        let mut own = vec![0usize; nn];
        // per (b, t, zbin): (sum cap charge, sum cap discharge, count)
        let mut acc = vec![[0.0f64; 3]; m * h * nzb];
        let mut accp = vec![0.0f64; m * h * nzb];
        let nm = self.mnodes.len();
        let mut accm = vec![0.0f64; nm * h * nzb];
        let mut cntm = vec![0.0f64; nm * h * nzb];
        let sigma = ch.market.params.volatility;
        let rho = ch.market.params.jump_probability;
        let alpha = ch.market.params.tail_index;
        let mut prices = vec![0.0; nn];
        let mut congested = vec![false; nn];
        let mut tight: Vec<(usize, f64, f64)> = Vec::with_capacity(lim.len());
        let mut bounds: Vec<(f64, f64)> = Vec::with_capacity(m);
        let anti = self.params.anti && r_count > 1;
        let mut epsv = if anti { vec![0.0f64; (h - t0) * nn] } else { Vec::new() };
        for _r in 0..r_count {
            let mut socs: Vec<f64> = socs0.to_vec();
            let t_end = if t0 > 0 && self.params.rf_len > 0 { (t0 + self.params.rf_len).min(h) } else { h };
            for t in t0..t_end {
                // sample RT prices for step t (common factor optionally stratified over the rollouts)
                let zc = if self.params.strat {
                    let nb = (r_count as f64).max(1.0);
                    let k = ((_r + t * 5) % r_count) as f64;
                    norm_ppf(((k + rng.gen::<f64>()) / nb).clamp(1e-9, 1.0 - 1e-9))
                } else { gauss(&mut rng) };
                let zbin = edges.iter().filter(|&&e| e < zc).count();
                let zeta = gauss(&mut rng).max(0.0);
                for x in congested.iter_mut() {
                    *x = false;
                }
                for &(l, p) in self.cong_lines[t].iter() {
                    if p > rng.gen::<f64>() {
                        let (a, b) = ch.network.lines[l];
                        congested[a] = true;
                        congested[b] = true;
                    }
                }
                for i in 0..nn {
                    let da = ch.market.day_ahead_prices[t][i];
                    let k = (t - t0) * nn + i;
                    let eps = if anti && _r % 2 == 1 {
                        // antithetic pairs: odd rollouts take the mirrored node noise of the previous rollout
                        let _ = gauss(&mut rng);
                        -epsv[k]
                    } else {
                        let g = gauss(&mut rng);
                        if anti { epsv[k] = g; }
                        g
                    };
                    own[i] = eedges.iter().filter(|&&e| e < eps).count();
                    let xi = 0.7f64.sqrt() * zc + 0.3f64.sqrt() * eps;
                    let mut p = da * (1.0 + sigma * xi);
                    if congested[i] {
                        p += CONG_PREMIUM * zeta;
                    }
                    if rng.gen::<f64>() < rho {
                        let u = rng.gen::<f64>().max(1e-10);
                        p += da * (1.0 - u).powf(-1.0 / alpha);
                        own[i] = ne - 1;
                    }
                    prices[i] = p.clamp(PRICE_MIN, PRICE_MAX);
                }
                bounds.clear();
                bounds.extend(ch.batteries.iter().zip(socs.iter()).map(|(b, &s)| action_bounds(b, s)));
                let (u, want) = self.decide(ch, t, &socs, &prices, &bounds);
                if need_caps {
                // residual headroom for each battery given everyone's action
                let nl = lim.len();
                let f = if self.lastf_ok.get() { core::mem::take(&mut *self.lastf.borrow_mut()) } else {
                    let mut f = self.base[t].clone();
                    self.add_flows(&mut f, &u);
                    f
                };
                // only lines whose headroom could cap some battery below its rating matter
                tight.clear();
                for l in 0..nl {
                    let (a, b) = ((lim[l] - f[l]).max(0.0), (lim[l] + f[l]).max(0.0));
                    if a.min(b) < self.amax[l] * self.pmax2 {
                        tight.push((l, a, b));
                    }
                }
                if self.params.sel && !tight.is_empty() {
                    // pad to a multiple of 4 with copies of the first line (minima unchanged)
                    let t0 = tight[0];
                    while tight.len() % 4 != 0 {
                        tight.push(t0);
                    }
                }
                for (b, bat) in ch.batteries.iter().enumerate() {
                    let nd = self.nodes[b];
                    let o = b * nl;
                    let (mut dd, mut dc) = (f64::INFINITY, f64::INFINITY);
                    if self.params.sel {
                        let (ia_b, pos_b, big_b) = (&self.hr_ia[o..o + nl], &self.hr_pos[o..o + nl], &self.hr_big[o..o + nl]);
                        let mut md = [f64::INFINITY; 4];
                        let mut mc = [f64::INFINITY; 4];
                        for ch4 in tight.chunks_exact(4) {
                            for k in 0..4 {
                                let (l, a, bb) = ch4[k];
                                let (ia, p, g) = unsafe { (*ia_b.get_unchecked(l), *pos_b.get_unchecked(l), *big_b.get_unchecked(l)) };
                                md[k] = md[k].min(if p { a } else { bb } * ia + g);
                                mc[k] = mc[k].min(if p { bb } else { a } * ia + g);
                            }
                        }
                        dd = md[0].min(md[1]).min(md[2].min(md[3]));
                        dc = mc[0].min(mc[1]).min(mc[2].min(mc[3]));
                    } else {
                    for &(l, a, bb) in tight.iter() {
                        let ia = self.hr_ia[o + l];
                        if ia > 0.0 {
                            let (cd, cc) = if self.hr_pos[o + l] { (a * ia, bb * ia) } else { (bb * ia, a * ia) };
                            dd = dd.min(cd);
                            dc = dc.min(cc);
                        }
                    }
                    }
                    let capd = (u[b] + dd).clamp(0.0, bat.power_discharge_mw);
                    let capc = (dc - u[b]).clamp(0.0, bat.power_charge_mw);
                    accp[(b * h + t) * nzb + zbin * ne + own[nd]] += want[b];
                    let s = &mut acc[(b * h + t) * nzb + zbin * ne + own[nd]];
                    s[0] += capc;
                    s[1] += capd;
                    s[2] += 1.0;
                }
                } else {
                    // refresh rollouts keep only the congestion charges: the power caps are not used there
                    for b in 0..m {
                        let i = (b * h + t) * nzb + zbin * ne + own[self.nodes[b]];
                        accp[i] += want[b];
                        acc[i][2] += 1.0;
                    }
                }
                if nm > 0 {
                    let ly = self.lasty.borrow();
                    for (j, &nd) in self.mnodes.iter().enumerate() {
                        let v: f64 = ly.iter().map(|&(l, cf)| cf * ptdf[l][nd]).sum();
                        let i = (j * h + t) * nzb + zbin * ne + own[nd];
                        accm[i] += v;
                        cntm[i] += 1.0;
                    }
                }
                for b in 0..m {
                    socs[b] = soc_next(&ch.batteries[b], u[b], socs[b]);
                }
            }
        }
        let ks = self.params.sprior;
        if nm > 0 {
            let mut ms = vec![0.0; nm * h * nzb];
            for bt in 0..nm * h {
                let (mut sp, mut cnt) = (0.0, 0.0);
                for z in 0..nzb { sp += accm[bt * nzb + z]; cnt += cntm[bt * nzb + z]; }
                let mp = if cnt > 0.0 { sp / cnt } else { 0.0 };
                for z in 0..nzb { ms[bt * nzb + z] = (accm[bt * nzb + z] + ks * mp) / (cntm[bt * nzb + z] + ks); }
            }
            *self.msh.borrow_mut() = ms;
        }
        let mut sh = vec![0.0; m * h * nzb];
        for bt in 0..m * h {
            let (mut sp, mut cnt) = (0.0, 0.0);
            for z in 0..nzb {
                sp += accp[bt * nzb + z];
                cnt += acc[bt * nzb + z][2];
            }
            let mp = if cnt > 0.0 { sp / cnt } else { 0.0 };
            for z in 0..nzb {
                sh[bt * nzb + z] = (accp[bt * nzb + z] + ks * mp) / (acc[bt * nzb + z][2] + ks);
            }
        }
        let w = self.params.ssmooth;
        if w > 0 {
            let raw = sh.clone();
            for b in 0..m {
                for z in 0..nzb {
                    for t in 0..h {
                        let (a0, a1) = (t.saturating_sub(w), (t + w + 1).min(h));
                        sh[(b * h + t) * nzb + z] = (a0..a1).map(|u| raw[(b * h + u) * nzb + z]).sum::<f64>() / (a1 - a0) as f64;
                    }
                }
            }
        }
        let k = self.params.prior;
        let mut out = vec![(0.0, 0.0); m * h * nzb];
        for bt in 0..m * h {
            let (mut sc, mut sd, mut cnt) = (0.0, 0.0, 0.0);
            for z in 0..nzb {
                let s = &acc[bt * nzb + z];
                sc += s[0];
                sd += s[1];
                cnt += s[2];
            }
            let (mc, md) = if cnt > 0.0 { (sc / cnt, sd / cnt) } else { prev[bt * nzb] };
            for z in 0..nzb {
                let s = &acc[bt * nzb + z];
                out[bt * nzb + z] = ((s[0] + k * mc) / (s[2] + k), (s[1] + k * md) / (s[2] + k));
            }
        }
        (out, sh)
    }

    /// Unconstrained per-battery optimum (thresholds on the slope of V_{t+1}).
    fn desired(&self, ch: &Challenge, t: usize, socs: &[f64], prices: &[f64], bounds: &[(f64, f64)]) -> Vec<f64> {
        let n = self.n;
        let mut u = vec![0.0; ch.num_batteries];
        for (b, bat) in ch.batteries.iter().enumerate() {
            let c = &self.classes[b];
            let v = &self.values[b][(t + 1) * n..(t + 2) * n];
            let p = prices[bat.node];
            let r = c.fmax - c.fmin;
            let x0 = ((socs[b] / bat.capacity_mwh - c.fmin) / r).clamp(0.0, 1.0);
            let (xc, xd) = if self.params.sel && n <= 65 { (target_bl(v, n, r * p_charge_coef(c, p)), target_bl(v, n, r * p_discharge_coef(c, p))) } else { targets(v, n, r * p_charge_coef(c, p), r * p_discharge_coef(c, p)) };
            let (lo, hi) = bounds[b];
            // both candidate moves computed, then selected without a branch (same values as the if / else if)
            let ac = -((xc - x0) * r * bat.capacity_mwh / (c.eta_c * DT));
            let ad = (x0 - xd) * r * bat.capacity_mwh * c.eta_d / DT;
            let cc = x0 < xc - 1e-12;
            let cd = !cc & (x0 > xd + 1e-12);
            let a = if cc { ac } else if cd { ad } else { 0.0 };
            u[b] = a.clamp(lo, hi);
        }
        u
    }

    /// Step decision: unconstrained optimum if it respects every line, else the exact step LP.
    /// Returns (action, unconstrained wish).
    fn decide(&self, ch: &Challenge, t: usize, socs: &[f64], prices: &[f64], bounds: &[(f64, f64)]) -> (Vec<f64>, Vec<f64>) {
        self.lastf_ok.set(false);
        if !self.mnodes.is_empty() { self.lasty.borrow_mut().clear(); }
        let want = self.desired(ch, t, socs, prices, bounds);
        if self.params.endgame > 0 && t + self.params.endgame >= self.h && (!self.params.eg_live || self.live) {
            let r = if self.params.eg_dual { self.endgame_dual(ch, t, socs, prices, bounds).or_else(|| if ch.num_batteries <= 30 { self.endgame_lp(ch, t, socs, prices, bounds) } else { None }) } else { self.endgame_lp(ch, t, socs, prices, bounds) };
            if let Some(u) = r {
                let f = self.flows(t, &u);
                if f.iter().zip(ch.network.flow_limits.iter()).all(|(x, l)| x.abs() <= *l * (1.0 + 1e-7)) {
                    return (u, vec![0.0; want.len()]);
                }
            }
        }
        let f = self.flows(t, &want);
        let lim = &ch.network.flow_limits;
        if all_within(&f, lim) {
            let z = vec![0.0; want.len()];
            *self.lastf.borrow_mut() = f;
            self.lastf_ok.set(true);
            return (want, z);
        }
        self.lastf_ok.set(false);
        match self.step_lp(ch, t, socs, prices, bounds, &f) {
            Some((x, pi)) => (x, pi),
            None => { let z = vec![0.0; want.len()]; (want, z) }
        }
    }

    /// Receding-horizon refresh: congestion charges of the remaining steps re-estimated by rollouts from the
    /// realised fleet state, blended with the previous ones, tables rebuilt for the remaining steps.
    fn refresh(&mut self, ch: &Challenge, st: &State) {
        if let Some(bx) = self.bank.take() {
            let (red, mut rp) = *bx;
            let mut bs = vec![0.0; red.num_batteries];
            for b in 0..ch.num_batteries { bs[self.bank_of[b]] += st.socs[b]; }
            let sb = State { time_step: st.time_step, socs: bs, rt_prices: st.rt_prices.clone(), exogenous_injections: st.exogenous_injections.clone(), action_bounds: Vec::new(), total_profit: 0.0 };
            rp.refresh(&red, &sb);
            // the bank fleet's charges already carry its blend, so take them as they are
            self.take_bank(ch, &rp, st.time_step, 1.0, 1.0);
            self.values = self.build_values(ch, &self.caps, st.time_step);
            self.bank = Some(Box::new((red, rp)));
            return;
        }
        let t0 = st.time_step;
        let a = self.params.rf_blend;
        let nzb = self.params.zbins * self.params.ecap;
        let h = self.h;
        let keep = self.params.rollouts;
        if self.params.rf_rollouts > 0 { self.params.rollouts = self.params.rf_rollouts; }
        for r in 0..self.params.rf_rounds {
            let (_, sh) = self.rollout_caps(ch, &self.caps, 100 + (t0 * 7 + r) as u64, t0, &st.socs);
            let t1 = if self.params.rf_len > 0 { (t0 + self.params.rf_len).min(h) } else { h };
            // blend weight of the new estimate: rf_blend at the refresh step, easing to rf_far for the distant steps
            let far = self.params.rf_far;
            let wt: Vec<f64> = (t0..t1).map(|t| if far < 0.0 { a } else { far + (a - far) * (-((t - t0) as f64) / self.params.rf_tau).exp() }).collect();
            for b in 0..ch.num_batteries {
                for t in t0..t1 {
                    let w = wt[t - t0];
                    for i in (b * h + t) * nzb..(b * h + t + 1) * nzb {
                        self.shift[i] = (1.0 - w) * self.shift[i] + w * sh[i];
                    }
                }
            }
            {
                let ms = self.msh.borrow();
                for j in 0..self.mnodes.len() {
                    for i in (j * h + t0) * nzb..(j * h + t1) * nzb {
                        self.mshb[i] = (1.0 - a) * self.mshb[i] + a * ms[i];
                    }
                }
            }
            self.values = self.build_values(ch, &self.caps, t0);
        }
        self.params.rollouts = keep;
    }

    /// Step of the k-th of nr refreshes: evenly spaced (rf_pow 1) or bunched toward the end (rf_pow > 1).
    fn rf_time(&self, k: usize, nr: usize) -> usize {
        let p = self.params.rf_pow;
        if p == 1.0 { return k * self.h / (nr + 1); }
        let x = k as f64 / (nr + 1) as f64;
        (self.h as f64 * (1.0 - (1.0 - x).powf(p))).floor() as usize
    }

    fn act(&mut self, ch: &Challenge, st: &State) -> Vec<f64> {
        let nr = self.params.refresh;
        if nr > 0 && self.params.use_shift && st.time_step > 0 && (1..=nr).any(|k| self.rf_time(k, nr) == st.time_step) {
            self.refresh(ch, st);
        }
        let m = ch.num_batteries;
        let t = st.time_step;
        if t >= self.h {
            return vec![0.0; m];
        }
        self.live = true;
        let (u, _) = self.decide(ch, t, &st.socs, &st.rt_prices, &st.action_bounds);
        self.live = false;
        let mut u = u;
        for b in 0..m {
            let (lo, hi) = st.action_bounds[b];
            u[b] = u[b].clamp(lo, hi);
        }
        if feasible(ch, st, &u) {
            return u;
        }
        shrink_to_feasible(ch, st, u)
    }

    /// Exact LP over piecewise-linear value segments with constraint generation on the line limits.
    fn step_lp(&self, ch: &Challenge, t: usize, socs: &[f64], prices: &[f64], bounds: &[(f64, f64)], f_want: &[f64]) -> Option<(Vec<f64>, Vec<f64>)> {
        let n = self.n;
        let stride = if self.live { self.params.live_stride.max(1) } else { self.params.ro_stride.max(1) };
        let h1 = stride as f64 / (n - 1) as f64;
        let cap0 = ch.num_batteries * 2 * (n / 4 + 3);
        let mut seg_bat: Vec<usize> = Vec::with_capacity(cap0);
        let mut seg_sign: Vec<f64> = Vec::with_capacity(cap0); // +1 discharge (injection), -1 charge
        let mut seg_ub: Vec<f64> = Vec::with_capacity(cap0);
        let mut seg_c: Vec<f64> = Vec::with_capacity(cap0);
        let mut groups: Vec<(usize, usize, usize, f64)> = Vec::with_capacity(2 * ch.num_batteries); // (battery, start, end, sign)
        for (b, bat) in ch.batteries.iter().enumerate() {
            let c = &self.classes[b];
            let v = &self.values[b][(t + 1) * n..(t + 2) * n];
            let p = prices[bat.node];
            let cap = bat.capacity_mwh;
            let r = c.fmax - c.fmin;
            let x0 = ((socs[b] / cap - c.fmin) / r).clamp(0.0, 1.0);
            let (lo, hi) = bounds[b];
            if hi > 1e-9 {
                let xend = (x0 - hi * DT / (c.eta_d * r * cap)).max(0.0);
                let start = seg_c.len();
                let mut xa = x0;
                let mut ua = 0.0;
                let mut va = interp(v, n, x0);
                // the end value is computed once, the push is a write + conditional length bump
                let vend = interp(v, n, xend);
                seg_c.reserve(n + 2); seg_ub.reserve(n + 2); seg_bat.reserve(n + 2); seg_sign.reserve(n + 2);
                while xa > xend + 1e-12 {
                    let k = ((xa / h1) - 1e-9).floor();
                    let kb = k * h1;
                    let inb = kb > xend;
                    let vk = if stride == 1 { unsafe { *v.get_unchecked((k as usize).min(n - 1)) } } else if inb { interp(v, n, kb) } else { 0.0 };
                    let (xb, vb) = if inb { (kb, vk) } else { (xend, vend) };
                    let ub = ((x0 - xb) * r * cap * c.eta_d / DT).min(hi);
                    let len = ub - ua;
                    let vprev = va;
                    va = vb;
                    let dv = cap * (vprev - vb);
                    let deg = DT * DT * (ua + ub) / (cap * cap);
                    let cv = DT * (p - TX) - deg - dv / len;
                    let keep = (len > 1e-12) as usize;
                    unsafe {
                        let i = seg_c.len();
                        *seg_c.as_mut_ptr().add(i) = cv; *seg_ub.as_mut_ptr().add(i) = len;
                        *seg_bat.as_mut_ptr().add(i) = b; *seg_sign.as_mut_ptr().add(i) = 1.0;
                        seg_c.set_len(i + keep); seg_ub.set_len(i + keep); seg_bat.set_len(i + keep); seg_sign.set_len(i + keep);
                    }
                    xa = xb;
                    ua = ub;
                }
                if seg_c.len() > start {
                    groups.push((b, start, seg_c.len(), 1.0));
                }
            }
            if lo < -1e-9 {
                let cmax = -lo;
                let xend = (x0 + cmax * DT * c.eta_c / (r * cap)).min(1.0);
                let start = seg_c.len();
                let mut xa = x0;
                let mut ua = 0.0;
                let mut va = interp(v, n, x0);
                let vend = interp(v, n, xend);
                seg_c.reserve(n + 2); seg_ub.reserve(n + 2); seg_bat.reserve(n + 2); seg_sign.reserve(n + 2);
                while xa < xend - 1e-12 {
                    let k = ((xa / h1) + 1e-9).floor() + 1.0;
                    let kb = k * h1;
                    let inb = kb < xend;
                    let vk = if stride == 1 { unsafe { *v.get_unchecked((k as usize).min(n - 1)) } } else if inb { interp(v, n, kb) } else { 0.0 };
                    let (xb, vb) = if inb { (kb, vk) } else { (xend, vend) };
                    let ub = ((xb - x0) * r * cap / (c.eta_c * DT)).min(cmax);
                    let len = ub - ua;
                    let vprev = va;
                    va = vb;
                    let dv = cap * (vb - vprev);
                    let deg = DT * DT * (ua + ub) / (cap * cap);
                    let cv = -DT * (p + TX) - deg + dv / len;
                    let keep = (len > 1e-12) as usize;
                    unsafe {
                        let i = seg_c.len();
                        *seg_c.as_mut_ptr().add(i) = cv; *seg_ub.as_mut_ptr().add(i) = len;
                        *seg_bat.as_mut_ptr().add(i) = b; *seg_sign.as_mut_ptr().add(i) = -1.0;
                        seg_c.set_len(i + keep); seg_ub.set_len(i + keep); seg_bat.set_len(i + keep); seg_sign.set_len(i + keep);
                    }
                    xa = xb;
                    ua = ub;
                }
                if seg_c.len() > start {
                    groups.push((b, start, seg_c.len(), -1.0));
                }
            }
        }
        let base = &self.base[t];
        let lim = &ch.network.flow_limits;
        let ptdf = &ch.network.ptdf;
        let mut rows: Vec<(usize, i8)> = Vec::with_capacity(16);
        for l in 0..lim.len() {
            if f_want[l] > lim[l] {
                rows.push((l, 1));
            } else if f_want[l] < -lim[l] {
                rows.push((l, -1));
            }
        }
        if rows.is_empty() {
            return None;
        }
        if self.params.lp_dual {
            let mut rws = rows.clone();
            let mut fo = Vec::new();
            let mut rmx = RMAX.max(2 * rows.len() + 8).min(lim.len());
            let mut res = None;
            // first try: top-violated rows only and a short iteration cap; on failure all rows, full cap
            let mut rk = self.params.rkeep;
            let mut cap = if rk > 0 { self.params.lp_iter_cap.min(self.params.it_short) } else { self.params.lp_iter_cap };
            loop {
                rws.clear();
                rws.extend_from_slice(&rows);
                res = lp_dual(&mut rws, &groups, &seg_bat, &seg_sign, &seg_ub, &seg_c, base, lim, &self.ptb, ch.num_batteries, cap, &mut fo, rmx, rk, self.params.sel, &self.ptl, if self.live { 0 } else { self.params.ro_cap });
                if res.is_some() { break; }
                if rws.len() >= rmx && rmx < lim.len() {
                    rmx = (2 * rmx).min(lim.len());
                    continue;
                }
                if rk > 0 {
                    rk = 0;
                    cap = self.params.lp_iter_cap;
                    continue;
                }
                break;
            }
            if let Some((x, y)) = res {
                *self.lastf.borrow_mut() = fo;
                self.lastf_ok.set(true);
                let m = ch.num_batteries;
                let nl = lim.len();
                let mut pi = vec![0.0; m];
                let rec = !self.mnodes.is_empty();
                let mut ly = self.lasty.borrow_mut();
                ly.clear();
                for (&(l, d), &yy) in rws.iter().zip(y.iter()) {
                    if yy != 0.0 {
                        let cf = yy * d as f64 / DT;
                        if rec { ly.push((l, cf)); }
                        if self.params.sel {
                            for (pb, a) in pi.iter_mut().zip(self.ptl[l * m..(l + 1) * m].iter()) {
                                *pb += cf * a;
                            }
                        } else {
                        for b in 0..m {
                            pi[b] += cf * self.ptb[b * nl + l];
                        }
                        }
                    }
                }
                let mut uu = vec![0.0; ch.num_batteries];
                scatter_add(&mut uu, &seg_bat, &seg_sign, &x);
                for b in 0..ch.num_batteries {
                    let (lo, hi) = bounds[b];
                    uu[b] = uu[b].clamp(lo, hi);
                }
                return Some((uu, pi));
            }
        }
        let mut best: Option<(Vec<f64>, Vec<f64>)> = None;
        for _round in 0..12 {
            let (x, y) = lp_solve(&rows, &groups, &seg_bat, &seg_sign, &seg_ub, &seg_c, base, lim, &self.ptb, &self.nodes, self.params.lp_iter_cap)?;
            let pi: Vec<f64> = self.nodes.iter().map(|&nd| rows.iter().zip(y.iter()).map(|(&(l, d), &yy)| yy * d as f64 * ptdf[l][nd]).sum::<f64>() / DT).collect();
            let mut uu = vec![0.0; ch.num_batteries];
            for j in 0..x.len() {
                uu[seg_bat[j]] += seg_sign[j] * x[j];
            }
            for b in 0..ch.num_batteries {
                let (lo, hi) = bounds[b];
                uu[b] = uu[b].clamp(lo, hi);
            }
            let f = self.flows(t, &uu);
            let mut added = false;
            for l in 0..lim.len() {
                let tol = lim[l] * 1e-9;
                if f[l] > lim[l] + tol && !rows.contains(&(l, 1)) {
                    rows.push((l, 1));
                    added = true;
                } else if f[l] < -lim[l] - tol && !rows.contains(&(l, -1)) {
                    rows.push((l, -1));
                    added = true;
                }
            }
            best = Some((uu, pi));
            if !added {
                break;
            }
        }
        best
    }
}

/// Per battery and step: the share of a simultaneous full-power move of the whole fleet (charge, discharge) that
/// the lines electrically close to the battery can carry on top of the exogenous flows of that step.
fn fleet_theta(ch: &Challenge, base: &[Vec<f64>]) -> Vec<(f64, f64)> {
    let (h, m) = (ch.num_steps, ch.num_batteries);
    let ptdf = &ch.network.ptdf;
    let lim = &ch.network.flow_limits;
    let nl = lim.len();
    let mv: Vec<f64> = (0..nl).map(|l| ch.batteries.iter().map(|b| ptdf[l][b.node] * b.power_discharge_mw).sum()).collect();
    let share = |f: f64, d: f64, l: f64| -> f64 {
        if d.abs() < 1e-9 { 1.0 } else if d > 0.0 { ((l - f) / d).clamp(0.0, 1.0) } else { ((l + f) / -d).clamp(0.0, 1.0) }
    };
    // lines electrically close to each battery (static), share of a full-fleet move per line and step
    let near: Vec<Vec<usize>> = ch.batteries.iter().map(|bat| {
        let reach = (0..nl).map(|l| ptdf[l][bat.node].abs()).fold(0.0, f64::max);
        (0..nl).filter(|&l| !(ptdf[l][bat.node].abs() < 0.1 * reach)).collect()
    }).collect();
    let mut out = vec![(1.0, 1.0); m * h];
    let mut sd = vec![0.0; nl];
    let mut sc = vec![0.0; nl];
    for t in 0..h {
        let f = &base[t];
        for l in 0..nl {
            sd[l] = share(f[l], mv[l], lim[l]);
            sc[l] = share(f[l], -mv[l], lim[l]);
        }
        for b in 0..m {
            let (mut tc, mut td) = (1.0f64, 1.0f64);
            for &l in near[b].iter() {
                td = td.min(sd[l]);
                tc = tc.min(sc[l]);
            }
            out[b * h + t] = (tc, td);
        }
    }
    out
}

/// Same as Battery::compute_action_bounds (crate-private in tig-challenges).
/// Same arithmetic as Battery::apply_action_to_soc (inlined here).
#[inline(always)]
fn soc_next(b: &Battery, action: f64, soc: f64) -> f64 {
    let c = (-action).max(0.0);
    let d = action.max(0.0);
    let new_soc = soc + b.efficiency_charge * c * DT - d * DT / b.efficiency_discharge;
    new_soc.clamp(b.soc_min_mwh, b.soc_max_mwh)
}

#[inline(always)]
fn action_bounds(b: &Battery, soc: f64) -> (f64, f64) {
    let headroom = (b.soc_max_mwh - soc).max(0.0);
    let available = (soc - b.soc_min_mwh).max(0.0);
    let mc = if b.efficiency_charge > 0.0 { headroom / (b.efficiency_charge * DT) } else { 0.0 };
    let md = if b.efficiency_discharge > 0.0 { available * b.efficiency_discharge / DT } else { 0.0 };
    (-(mc.min(b.power_charge_mw).max(0.0)), md.min(b.power_discharge_mw).max(0.0))
}

#[inline(always)]
fn gauss(rng: &mut SmallRng) -> f64 {
    // Box-Muller
    let u1: f64 = rng.gen::<f64>().max(1e-300);
    let u2: f64 = rng.gen::<f64>();
    (-2.0 * u1.ln()).sqrt() * (2.0 * core::f64::consts::PI * u2).cos()
}

#[inline(always)]
fn p_charge_coef(c: &Class, p: f64) -> f64 {
    // value of one unit of x (per unit capacity, per unit range r) bought now: (p + TX) / eta_c
    (p + TX) / c.eta_c
}
#[inline(always)]
fn p_discharge_coef(c: &Class, p: f64) -> f64 {
    (p - TX) * c.eta_d
}

/// Charge-to and discharge-to targets for thresholds tau_c >= tau_d on the slope of V (V per unit x).
/// target(tau) = first grid point whose following segment has slope <= tau (1.0 if none).
#[inline(always)]
fn targets(v: &[f64], n: usize, tau_c: f64, tau_d: f64) -> (f64, f64) {
    (target(v, n, tau_c), target(v, n, tau_d))
}
#[inline(always)]
fn target(v: &[f64], n: usize, tau: f64) -> f64 {
    let h = 1.0 / (n - 1) as f64;
    // slopes are non-increasing (concave V); binary search first k with slope_k <= tau (compared as differences)
    let tau = tau * h;
    let slope = |k: usize| v[k + 1] - v[k];
    if slope(0) <= tau {
        return 0.0;
    }
    if slope(n - 2) > tau {
        return 1.0;
    }
    let (mut lo, mut hi) = (0usize, n - 2); // slope(lo) > tau, slope(hi) <= tau
    while hi - lo > 1 {
        let mid = (lo + hi) / 2;
        if slope(mid) <= tau {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    hi as f64 * h
}
/// Branch-free version of target for n <= 65 grid points (fixed 6 halvings over the n - 1 slopes).
#[inline(always)]
fn target_bl(v: &[f64], n: usize, tau: f64) -> f64 {
    let h = 1.0 / (n - 1) as f64;
    let tau = tau * h;
    let m1 = n - 1;
    let mut b = 0usize;
    let mut s = 32usize;
    for _ in 0..6 {
        let k = b + s - 1;
        let kk = k.min(m1 - 1);
        let sl = unsafe { *v.get_unchecked(kk + 1) - *v.get_unchecked(kk) };
        b += ((k < m1) & (sl > tau)) as usize * s;
        s >>= 1;
    }
    if b >= m1 { 1.0 } else { b as f64 * h }
}
#[inline(always)]
fn interp(v: &[f64], n: usize, x: f64) -> f64 {
    let w = (x.clamp(0.0, 1.0) * (n - 1) as f64).clamp(0.0, (n - 1) as f64);
    let j = (w.floor() as usize).min(n - 2);
    let z = w - j as f64;
    v[j] * (1.0 - z) + v[j + 1] * z
}

/// Solo deliverable power per battery and step: (max charge MW, max discharge MW) when every other battery
/// idles, from the exogenous flows of that step (known in advance) and the line limits.
fn solo_caps(ch: &Challenge, base: &[Vec<f64>]) -> Vec<(f64, f64)> {
    let h = ch.num_steps;
    let m = ch.num_batteries;
    let lim = &ch.network.flow_limits;
    let nl = lim.len();
    // per battery and line: |PTDF| (1 when negligible), side flag, skip offset (1e300 when negligible)
    let mut aa = vec![1.0; m * nl];
    let mut pos = vec![false; m * nl];
    let mut big = vec![0.0; m * nl];
    for (b, bat) in ch.batteries.iter().enumerate() {
        for l in 0..nl {
            let a = ch.network.ptdf[l][bat.node];
            if a.abs() < 1e-12 {
                big[b * nl + l] = 1e300;
            } else {
                aa[b * nl + l] = a.abs();
                pos[b * nl + l] = a > 0.0;
            }
        }
    }
    let mut out = vec![(0.0, 0.0); m * h];
    let mut up = vec![0.0; nl];
    let mut dn = vec![0.0; nl];
    for t in 0..h {
        let f = &base[t];
        for l in 0..nl {
            up[l] = (lim[l] - f[l]).max(0.0);
            dn[l] = (lim[l] + f[l]).max(0.0);
        }
        for (b, bat) in ch.batteries.iter().enumerate() {
            let o = b * nl;
            let (ab, pb, gb) = (&aa[o..o + nl], &pos[o..o + nl], &big[o..o + nl]);
            let mut md = [f64::INFINITY; 4];
            let mut mc = [f64::INFINITY; 4];
            let n4 = nl / 4 * 4;
            let mut l = 0;
            while l < n4 {
                for k in 0..4 {
                    let j = l + k;
                    let (u, d, a, p, g) = unsafe { (*up.get_unchecked(j), *dn.get_unchecked(j), *ab.get_unchecked(j), *pb.get_unchecked(j), *gb.get_unchecked(j)) };
                    md[k] = md[k].min(if p { u } else { d } / a + g);
                    mc[k] = mc[k].min(if p { d } else { u } / a + g);
                }
                l += 4;
            }
            while l < nl {
                let (u, d, a, p, g) = (up[l], dn[l], ab[l], pb[l], gb[l]);
                md[0] = md[0].min(if p { u } else { d } / a + g);
                mc[0] = mc[0].min(if p { d } else { u } / a + g);
                l += 1;
            }
            let dmax = bat.power_discharge_mw.min(md[0].min(md[1]).min(md[2].min(md[3])));
            let cmax = bat.power_charge_mw.min(mc[0].min(mc[1]).min(mc[2].min(mc[3])));
            out[b * h + t] = (cmax, dmax);
        }
    }
    out
}

/// Probability that node i carries the congestion premium at step t (indicator drawn from the flows of
/// the exogenous injections of step t-1; none at t = 0).
fn congestion_probabilities(ch: &Challenge, base: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let h = ch.num_steps;
    let nn = ch.network.num_nodes;
    let mut out = vec![vec![0.0; nn]; h];
    for t in 1..h {
        let f = &base[t - 1];
        let mut none = vec![1.0; nn];
        for (l, &fl) in f.iter().enumerate() {
            let p = (fl.abs() / (CONG_TAU * ch.network.flow_limits[l])).powf(10.0).min(1.0);
            let (a, b) = ch.network.lines[l];
            none[a] *= 1.0 - p;
            none[b] *= 1.0 - p;
        }
        for i in 0..nn {
            out[t][i] = 1.0 - none[i];
        }
    }
    out
}

/// Discretised RT price at one node and step: (price, probability, common-factor bin).
/// xi = sqrt(0.7) z + sqrt(0.3) eps, z = common factor (binned, the fleet moves with it), eps idiosyncratic.
#[allow(clippy::too_many_arguments)]
fn build_atoms(atoms: &mut Vec<(f64, f64, usize)>, da: f64, sigma: f64, rho: f64, q: f64, zq: &[f64], eq: &[f64], eqc: &[f64], zb: &[f64], pb: &[(f64, f64)], ne: usize) {
    atoms.clear();
    let clampp = |p: f64| p.clamp(PRICE_MIN, PRICE_MAX);
    let (sa, sb) = (0.7f64.sqrt(), 0.3f64.sqrt());
    let nzq = zq.len() as f64;
    // no jump, no premium (premium zero with prob 1/2 when congested)
    let w0 = (1.0 - rho) * (1.0 - 0.5 * q) / (nzq * eq.len() as f64);
    for (k, &z) in zq.iter().enumerate() {
        for (j, &e) in eq.iter().enumerate() {
            atoms.push((clampp(da * (1.0 + sigma * (sa * z + sb * e))), w0, k * ne + j * ne / eq.len()));
        }
    }
    // no jump, positive premium
    if q > 1e-6 {
        let w1 = (1.0 - rho) * 0.5 * q / (nzq * (eqc.len() * zb.len()) as f64);
        for (k, &z) in zq.iter().enumerate() {
            for (j, &e) in eqc.iter().enumerate() {
                for &zz in zb {
                    atoms.push((clampp(da * (1.0 + sigma * (sa * z + sb * e)) + CONG_PREMIUM * zz), w1, k * ne + j * ne / eqc.len()));
                }
            }
        }
    }
    // jump (premium at its mean, idiosyncratic noise at its mean)
    if rho > 0.0 {
        let prem = CONG_PREMIUM * q * 0.398_942_280_401_432_7;
        for (k, &z) in zq.iter().enumerate() {
            for &(x, pr) in pb {
                atoms.push((clampp(da * (1.0 + sigma * sa * z) + prem + da * x), rho * pr / nzq, k * ne + ne - 1));
            }
        }
    }
}

/// Reusable buffers of dp_step (one allocation per table build instead of one per battery and step).
#[derive(Default)]
struct DpScratch {
    pad: Vec<f64>,
    sh_c: Vec<usize>,
    sh_d: Vec<usize>,
    fr_c: Vec<f64>,
    fr_d: Vec<f64>,
    dcs: Vec<f64>,
    d_wc: Vec<f64>,
    d_wd: Vec<f64>,
    d_wi: Vec<f64>,
    d_k0: Vec<f64>,
    d_k1: Vec<f64>,
    wc: Vec<f64>,
    wd: Vec<f64>,
}

fn reset(v: &mut Vec<f64>, len: usize) {
    v.clear();
    v.reserve(len);
    // all-zero bytes are +0.0: one memset instead of an element loop
    unsafe {
        core::ptr::write_bytes(v.as_mut_ptr(), 0, len);
        v.set_len(len);
    }
}

/// One backward step for a unit-capacity battery of class c: cur = E_p[ max_x' { rev(x -> x', p) + next(x') } ].
/// kc[k], kd[k]: deliverable share of full charge / discharge power when the common price factor is in bin k.
/// The price is observed before acting, so for each price atom the decision is a pair of SOC targets (charge up to
/// grid point ic, discharge down to grid point id); the expectation over atoms is accumulated in difference arrays.
/// All index arithmetic is in grid units, so the per-atom work is two binary searches on the slopes of `next`.
fn dp_step(c: &Class, next: &[f64], cur: &mut [f64], atoms: &[(f64, f64, usize, f64)], sh: &[f64], ss: f64, kc: &[f64], kd: &[f64], sc: &mut DpScratch) {
    let n = next.len();
    let nb = kc.len();
    let fl = (n - 1) as f64;
    let h = 1.0 / fl;
    let r = c.fmax - c.fmin;
    // slopes of next per unit x
    reset(&mut sc.dcs, n - 1);
    {
        let m1 = n - 1;
        let nx = &next[..n];
        let d = &mut sc.dcs[..m1];
        let m4 = m1 / 4 * 4;
        let mut k = 0;
        while k < m4 {
            unsafe {
                *d.get_unchecked_mut(k) = (*nx.get_unchecked(k + 1) - *nx.get_unchecked(k)) * fl;
                *d.get_unchecked_mut(k + 1) = (*nx.get_unchecked(k + 2) - *nx.get_unchecked(k + 1)) * fl;
                *d.get_unchecked_mut(k + 2) = (*nx.get_unchecked(k + 3) - *nx.get_unchecked(k + 2)) * fl;
                *d.get_unchecked_mut(k + 3) = (*nx.get_unchecked(k + 4) - *nx.get_unchecked(k + 3)) * fl;
            }
            k += 4;
        }
        while k < m1 {
            d[k] = (nx[k + 1] - nx[k]) * fl;
            k += 1;
        }
    }
    let n1 = n + 1;
    // next padded with n copies of next[0] in front and n copies of next[n-1] behind: shifted interpolation
    // (value after a full move) needs no range checks
    sc.pad.clear();
    sc.pad.reserve(3 * n + 1);
    unsafe {
        // n copies of next[0], next itself (memcpy), n + 1 copies of next[n - 1]
        let p = sc.pad.as_mut_ptr();
        let (v0, v1) = (next[0], next[n - 1]);
        let mut i = 0;
        while i + 4 <= n {
            *p.add(i) = v0; *p.add(i + 1) = v0; *p.add(i + 2) = v0; *p.add(i + 3) = v0;
            i += 4;
        }
        while i < n { *p.add(i) = v0; i += 1; }
        core::ptr::copy_nonoverlapping(next.as_ptr(), p.add(n), n);
        let e = 3 * n + 1;
        let mut i = 2 * n;
        while i + 4 <= e {
            *p.add(i) = v1; *p.add(i + 1) = v1; *p.add(i + 2) = v1; *p.add(i + 3) = v1;
            i += 4;
        }
        while i < e { *p.add(i) = v1; i += 1; }
        sc.pad.set_len(e);
    }
    sc.sh_c.clear();
    sc.sh_c.resize(nb, 0);
    sc.sh_d.clear();
    sc.sh_d.resize(nb, 0);
    sc.fr_c.clear();
    sc.fr_c.resize(nb, 0.0);
    sc.fr_d.clear();
    sc.fr_d.resize(nb, 0.0);
    reset(&mut sc.d_wc, nb * n1);
    reset(&mut sc.d_wd, nb * n1);
    reset(&mut sc.d_wi, n1);
    reset(&mut sc.d_k0, n1);
    reset(&mut sc.d_k1, n1);
    reset(&mut sc.wc, 3 * nb);
    reset(&mut sc.wd, 3 * nb);
    let gc = c.ratio * c.eta_c * DT / r * fl;
    let gd = c.ratio * DT / (c.eta_d * r) * fl;
    for z in 0..nb {
        // full-power moves in grid units; value after a full charge / discharge from every grid point
        let dcg = kc[z] * gc;
        let ddg = kd[z] * gd;
        let (fc, fr) = (dcg.floor(), dcg - dcg.floor());
        let fc = fc as usize;
        let cl = dcg_ceil(ddg);
        let fr2 = cl as f64 - ddg;
        sc.sh_c[z] = fc.min(n - 1);
        sc.fr_c[z] = fr;
        sc.sh_d[z] = cl.min(n);
        sc.fr_d[z] = fr2;
        // offsets of the start of full-charge region (idx_gt(xc - dc)) and end of full-discharge region (idx_ge(xd + dd))
        sc.wc[nb + z] = ((1e-9 - dcg).floor() + 1.0) as f64;
        sc.wd[nb + z] = (ddg - 1e-9).ceil().max(0.0);
        sc.wc[2 * nb + z] = dcg * h;
        sc.wd[2 * nb + z] = ddg * h;
    }
    // slopes padded with -inf to a power of two: branch-free binary searches in the atom pass
    let pw = if n <= 16 { 16 } else if n <= 32 { 32 } else if n <= 64 { 64 } else if n <= 128 { 128 } else { 2048 };
    {
        // pad the slopes with -inf up to pw
        let len0 = sc.dcs.len();
        sc.dcs.reserve(pw - len0);
        unsafe {
            let p = sc.dcs.as_mut_ptr();
            let mut i = len0;
            while i + 4 <= pw {
                *p.add(i) = f64::NEG_INFINITY; *p.add(i + 1) = f64::NEG_INFINITY; *p.add(i + 2) = f64::NEG_INFINITY; *p.add(i + 3) = f64::NEG_INFINITY;
                i += 4;
            }
            while i < pw { *p.add(i) = f64::NEG_INFINITY; i += 1; }
            sc.dcs.set_len(pw);
        }
    }
    let a = AtomPass { n, h, inv_ec: r / c.eta_c, ed: r * c.eta_d, nb };
    match pw {
        16 => a.run::<16>(next, atoms, sh, ss, sc),
        32 => a.run::<32>(next, atoms, sh, ss, sc),
        64 => a.run::<64>(next, atoms, sh, ss, sc),
        128 => a.run::<128>(next, atoms, sh, ss, sc),
        _ => a.run::<2048>(next, atoms, sh, ss, sc),
    }
    for z in 0..nb {
        sc.wc[z] = 0.0;
        sc.wd[z] = 0.0;
    }
    match nb {
        1 => accumulate::<1>(n, h, next, cur, sc),
        2 => accumulate::<2>(n, h, next, cur, sc),
        3 => accumulate::<3>(n, h, next, cur, sc),
        4 => accumulate::<4>(n, h, next, cur, sc),
        6 => accumulate::<6>(n, h, next, cur, sc),
        _ => {
            let (mut wi, mut k0, mut k1) = (0.0, 0.0, 0.0);
            for k in 0..n {
                wi += sc.d_wi[k];
                k0 += sc.d_k0[k];
                k1 += sc.d_k1[k];
                let mut acc = wi * next[k] + k0 + k1 * (k as f64 * h);
                for z in 0..nb {
                    sc.wc[z] += sc.d_wc[z * n1 + k];
                    sc.wd[z] += sc.d_wd[z * n1 + k];
                    let (ic, id) = (n + k + sc.sh_c[z], n + k - sc.sh_d[z]);
                    let vcv = sc.pad[ic] + sc.fr_c[z] * (sc.pad[ic + 1] - sc.pad[ic]);
                    let vdv = sc.pad[id] + sc.fr_d[z] * (sc.pad[id + 1] - sc.pad[id]);
                    acc += sc.wc[z] * vcv + sc.wd[z] * vdv;
                }
                cur[k] = acc;
            }
        }
    }
}

/// Prefix sums of the difference arrays and the value of every grid point; NB price bins unrolled.
#[inline(always)]
fn accumulate<const NB: usize>(n: usize, h: f64, next: &[f64], cur: &mut [f64], sc: &mut DpScratch) {
    let n1 = n + 1;
    let (mut wi, mut k0, mut k1) = (0.0, 0.0, 0.0);
    let mut wc = [0.0f64; NB];
    let mut wd = [0.0f64; NB];
    let mut oc = [0usize; NB];
    let mut od = [0usize; NB];
    let mut fc = [0.0f64; NB];
    let mut fd = [0.0f64; NB];
    for z in 0..NB {
        oc[z] = n + sc.sh_c[z];
        od[z] = n - sc.sh_d[z];
        fc[z] = sc.fr_c[z];
        fd[z] = sc.fr_d[z];
    }
    let pad = &sc.pad[..3 * n + 1];
    let (dwi, dk0, dk1) = (&sc.d_wi[..n], &sc.d_k0[..n], &sc.d_k1[..n]);
    let (dwc, dwd) = (&sc.d_wc[..NB * n1], &sc.d_wd[..NB * n1]);
    let next = &next[..n];
    let cur = &mut cur[..n];
    // two grid points at a time (same operations in the same order as one point at a time)
    let n2 = n / 2 * 2;
    let mut k = 0;
    while k < n2 {
        for kk in k..k + 2 {
            let mut acc;
            unsafe {
                wi += *dwi.get_unchecked(kk);
                k0 += *dk0.get_unchecked(kk);
                k1 += *dk1.get_unchecked(kk);
                acc = wi * *next.get_unchecked(kk) + k0 + k1 * (kk as f64 * h);
            }
            for z in 0..NB {
                unsafe {
                    wc[z] += *dwc.get_unchecked(z * n1 + kk);
                    wd[z] += *dwd.get_unchecked(z * n1 + kk);
                    let (ic, id) = (oc[z] + kk, od[z] + kk);
                    let (c0, c1) = (*pad.get_unchecked(ic), *pad.get_unchecked(ic + 1));
                    let (d0, d1) = (*pad.get_unchecked(id), *pad.get_unchecked(id + 1));
                    acc += wc[z] * (c0 + fc[z] * (c1 - c0)) + wd[z] * (d0 + fd[z] * (d1 - d0));
                }
            }
            unsafe { *cur.get_unchecked_mut(kk) = acc; }
        }
        k += 2;
    }
    for k in n2..n {
        wi += dwi[k];
        k0 += dk0[k];
        k1 += dk1[k];
        let mut acc = wi * next[k] + k0 + k1 * (k as f64 * h);
        for z in 0..NB {
            unsafe {
                wc[z] += *dwc.get_unchecked(z * n1 + k);
                wd[z] += *dwd.get_unchecked(z * n1 + k);
                let (ic, id) = (oc[z] + k, od[z] + k);
                let (c0, c1) = (*pad.get_unchecked(ic), *pad.get_unchecked(ic + 1));
                let (d0, d1) = (*pad.get_unchecked(id), *pad.get_unchecked(id + 1));
                acc += wc[z] * (c0 + fc[z] * (c1 - c0)) + wd[z] * (d0 + fd[z] * (d1 - d0));
            }
        }
        cur[k] = acc;
    }
}

struct AtomPass {
    n: usize,
    h: f64,
    inv_ec: f64,
    ed: f64,
    nb: usize,
}

/// Number of leading entries of a non-increasing, -inf padded array (length P) that exceed tau.
#[inline(always)]
fn count_gt<const P: usize>(sl: &[f64], tau: f64) -> usize {
    let mut b = 0usize;
    let mut s = P / 2;
    for _ in 0..P.trailing_zeros() {
        b += ((unsafe { *sl.get_unchecked(b + s - 1) }) > tau) as usize * s;
        s >>= 1;
    }
    b
}

impl AtomPass {
    /// Per price atom: charge-to / discharge-to grid points and the difference-array updates, branch-free.
    #[inline(always)]
    fn run<const P: usize>(&self, next: &[f64], atoms: &[(f64, f64, usize, f64)], sh: &[f64], ss: f64, sc: &mut DpScratch) {
        let (n, h, nb) = (self.n, self.h, self.nb);
        let n1 = n + 1;
        let sl = &sc.dcs[..P];
        let (wc, wd) = (&sc.wc, &sc.wd);
        let ni = n as i64;
        let dk0 = sc.d_k0.as_mut_ptr();
        let dk1 = sc.d_k1.as_mut_ptr();
        let dwi = sc.d_wi.as_mut_ptr();
        let dwc = sc.d_wc.as_mut_ptr();
        let dwd = sc.d_wd.as_mut_ptr();
        for &(p0, w, zbin, fac) in atoms {
            let p = p0 - ss * fac * unsafe { *sh.get_unchecked(zbin) };
            let tau_c = (p + TX) * self.inv_ec;
            let tau_d = (p - TX) * self.ed;
            let ic = count_gt::<P>(sl, tau_c);
            let id = count_gt::<P>(sl, tau_d).max(ic);
            unsafe {
                let vxc = *next.get_unchecked(ic);
                let vxd = *next.get_unchecked(id);
                let xc = ic as f64 * h;
                let xd = id as f64 * h;
                let i1 = (ic as i64 + *wc.get_unchecked(nb + zbin) as i64).clamp(0, ni) as usize;
                let i2 = ic.max(i1);
                let i3 = (id + 1).min(n).max(i2);
                let i4 = (id + *wd.get_unchecked(nb + zbin) as usize).min(n).max(i3);
                let dc = *wc.get_unchecked(2 * nb + zbin);
                let dd = *wd.get_unchecked(2 * nb + zbin);
                let wtc = w * tau_c;
                let wtd = w * tau_d;
                let o = zbin * n1;
                // empty ranges cancel (same index added and removed)
                *dwc.add(o) += w;
                *dwc.add(o + i1) -= w;
                *dk0 -= wtc * dc;
                *dk0.add(i1) += wtc * dc;
                let a1 = w * vxc - wtc * xc;
                *dk0.add(i1) += a1;
                *dk0.add(i2) -= a1;
                *dk1.add(i1) += wtc;
                *dk1.add(i2) -= wtc;
                *dwi.add(i2) += w;
                *dwi.add(i3) -= w;
                let a3 = w * vxd - wtd * xd;
                *dk0.add(i3) += a3;
                *dk0.add(i4) -= a3;
                *dk1.add(i3) += wtd;
                *dk1.add(i4) -= wtd;
                *dwd.add(o + i4) += w;
                *dwd.add(o + n) -= w;
                *dk0.add(i4) += wtd * dd;
                *dk0.add(n) -= wtd * dd;
            }
        }

    }
}

#[inline(always)]
fn dcg_ceil(x: f64) -> usize {
    let c = x.ceil();
    if c <= 0.0 { 0 } else { c as usize }
}

impl Planner {
    /// f += sum_b ptdf(., node_b) * u_b (contiguous per-battery columns).
    #[inline]
    fn add_flows(&self, f: &mut [f64], u: &[f64]) {
        let nl = f.len();
        if self.params.sel {
            // nonzero batteries two at a time: f[l] += a1 * x1[l], then += a2 * x2[l] (same order as one by one)
            let mut pend: Option<usize> = None;
            for (b, &ub) in u.iter().enumerate() {
                if ub != 0.0 {
                    match pend {
                        None => pend = Some(b),
                        Some(b1) => {
                            axpy_pair(f, &self.ptb[b1 * nl..(b1 + 1) * nl], u[b1], &self.ptb[b * nl..(b + 1) * nl], ub);
                            pend = None;
                        }
                    }
                }
            }
            if let Some(b1) = pend {
                axpy16(f, &self.ptb[b1 * nl..(b1 + 1) * nl], u[b1]);
            }
            return;
        }
        for (b, &ub) in u.iter().enumerate() {
            if ub != 0.0 {
                let col = &self.ptb[b * nl..(b + 1) * nl];
                if self.params.sel {
                    axpy16(f, col, ub);
                    continue;
                }
                for (x, a) in f.iter_mut().zip(col.iter()) {
                    *x += a * ub;
                }
            }
        }
    }
    fn flows(&self, t: usize, u: &[f64]) -> Vec<f64> {
        let mut f = self.base[t].clone();
        self.add_flows(&mut f, u);
        f
    }
}

/// PTDF times injections, sequential sums per line (as Network::compute_flows), 16 nodes at a time.
fn line_flows(ptdf: &[Vec<f64>], x: &[f64]) -> Vec<f64> {
    ptdf.iter().map(|row| {
        let n = row.len().min(x.len());
        let n16 = n / 16 * 16;
        let mut s = -0.0f64;
        let mut i = 0;
        while i < n16 {
            for k in 0..16 {
                s += unsafe { *row.get_unchecked(i + k) * *x.get_unchecked(i + k) };
            }
            i += 16;
        }
        while i < n {
            s += row[i] * x[i];
            i += 1;
        }
        s
    }).collect()
}

/// y += a * x, (then 4, then single).
#[inline(always)]
fn axpy16(y: &mut [f64], x: &[f64], a: f64) {
    let n = y.len().min(x.len());
    let n16 = n / 16 * 16;
    let n4 = n / 4 * 4;
    let (y, x) = (&mut y[..n], &x[..n]);
    let mut i = 0;
    while i < n16 {
        for k in 0..16 {
            unsafe { *y.get_unchecked_mut(i + k) += a * *x.get_unchecked(i + k); }
        }
        i += 16;
    }
    while i < n4 {
        for k in 0..4 {
            unsafe { *y.get_unchecked_mut(i + k) += a * *x.get_unchecked(i + k); }
        }
        i += 4;
    }
    while i < n {
        y[i] += a * x[i];
        i += 1;
    }
}

/// y[i] += a1 * x1[i]; y[i] += a2 * x2[i] (exactly two axpy16 calls in sequence),.
#[inline(always)]
fn axpy_pair(y: &mut [f64], x1: &[f64], a1: f64, x2: &[f64], a2: f64) {
    let n = y.len().min(x1.len()).min(x2.len());
    let n8 = n / 8 * 8;
    let (y, x1, x2) = (&mut y[..n], &x1[..n], &x2[..n]);
    let mut i = 0;
    while i < n8 {
        for k in 0..8 {
            unsafe {
                let v = *y.get_unchecked(i + k) + a1 * *x1.get_unchecked(i + k);
                *y.get_unchecked_mut(i + k) = v + a2 * *x2.get_unchecked(i + k);
            }
        }
        i += 8;
    }
    while i < n {
        let v = y[i] + a1 * x1[i];
        y[i] = v + a2 * x2[i];
        i += 1;
    }
}

/// f += sum over b (in order, skipping u[b] == 0) of u[b] * ptb[b], two batteries per pass.
#[inline(always)]
fn add_cols(f: &mut [f64], ptb: &[f64], nl: usize, u: &[f64]) {
    let mut pend: Option<usize> = None;
    for (b, &ub) in u.iter().enumerate() {
        if ub != 0.0 {
            match pend {
                None => pend = Some(b),
                Some(b1) => {
                    axpy_pair(f, &ptb[b1 * nl..(b1 + 1) * nl], u[b1], &ptb[b * nl..(b + 1) * nl], ub);
                    pend = None;
                }
            }
        }
    }
    if let Some(b1) = pend {
        axpy16(f, &ptb[b1 * nl..(b1 + 1) * nl], u[b1]);
    }
}

/// |f[l]| <= lim[l] for every line (same test as an early-exit scan, evaluated for all lines,.
#[inline(always)]
fn all_within(f: &[f64], lim: &[f64]) -> bool {
    let n = f.len().min(lim.len());
    let n4 = n / 4 * 4;
    let mut ok = [true; 4];
    let mut i = 0;
    while i < n4 {
        for k in 0..4 {
            unsafe { ok[k] &= (*f.get_unchecked(i + k)).abs() <= *lim.get_unchecked(i + k); }
        }
        i += 4;
    }
    let mut o = (ok[0] & ok[1]) & (ok[2] & ok[3]);
    while i < n {
        o &= f[i].abs() <= lim[i];
        i += 1;
    }
    o
}

/// y1 += a1 * x and y2 += a2 * x in one pass (per element exactly as two axpy16 calls),.
#[inline(always)]
fn axpy2(y1: &mut [f64], y2: &mut [f64], x: &[f64], a1: f64, a2: f64) {
    let n = y1.len().min(y2.len()).min(x.len());
    let n8 = n / 8 * 8;
    let (y1, y2, x) = (&mut y1[..n], &mut y2[..n], &x[..n]);
    let mut i = 0;
    while i < n8 {
        for k in 0..8 {
            unsafe {
                let xv = *x.get_unchecked(i + k);
                *y1.get_unchecked_mut(i + k) += a1 * xv;
                *y2.get_unchecked_mut(i + k) += a2 * xv;
            }
        }
        i += 8;
    }
    while i < n {
        y1[i] += a1 * x[i];
        y2[i] += a2 * x[i];
        i += 1;
    }
}

/// Dot product with 4 independent partial sums.
#[inline(always)]
fn dot4(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    let mut s = [0.0f64; 4];
    let full = n / 4 * 4;
    let mut i = 0;
    while i < full {
        for k in 0..4 {
            s[k] += unsafe { *a.get_unchecked(i + k) * *b.get_unchecked(i + k) };
        }
        i += 4;
    }
    let mut t = (s[0] + s[1]) + (s[2] + s[3]);
    while i < n {
        t += a[i] * b[i];
        i += 1;
    }
    t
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
// Bounded revised primal simplex for:  max c.x  s.t.  sum_j A_rj x_j + s_r = b_r,  0 <= x_j <= ub_j, s_r >= 0.
// Column of segment j on row r = sign_j * dir_r * ptdf[line_r][node_j]; b_r = lim - dir_r * base flow (> 0).
// Segments of one battery/direction share a column and have decreasing costs, so pricing only looks at the
// first non-full and the last full segment of each group.
#[allow(clippy::too_many_arguments)]
fn lp_solve(
    rows: &[(usize, i8)],
    groups: &[(usize, usize, usize, f64)],
    seg_bat: &[usize],
    seg_sign: &[f64],
    seg_ub: &[f64],
    seg_c: &[f64],
    base: &[f64],
    lim: &[f64],
    ptb: &[f64],
    nodes: &[usize],
    iter_cap: usize,
) -> Option<(Vec<f64>, Vec<f64>)> {
    let r = rows.len();
    let ns = seg_c.len();
    // column for a battery b (before sign): a_b[row]
    let m = nodes.len();
    let mut acol = vec![0.0; m * r];
    let nl = lim.len();
    for b in 0..m {
        for (i, &(l, d)) in rows.iter().enumerate() {
            acol[b * r + i] = d as f64 * ptb[b * nl + l];
        }
    }
    let cost = |j: usize| if j < ns { seg_c[j] } else { 0.0 };
    let ubound = |j: usize| if j < ns { seg_ub[j] } else { f64::INFINITY };
    let mut x = vec![0.0; ns + r];
    let mut basic_pos = vec![usize::MAX; ns + r];
    let mut basis: Vec<usize> = (0..r).map(|i| ns + i).collect();
    for i in 0..r {
        basic_pos[ns + i] = i;
        let (l, d) = rows[i];
        x[ns + i] = lim[l] - d as f64 * base[l];
        if x[ns + i] < -1e-9 {
            return None; // zero action already infeasible on this row (should not happen)
        }
        x[ns + i] = x[ns + i].max(0.0);
    }
    let mut binv = vec![0.0; r * r];
    for i in 0..r {
        binv[i * r + i] = 1.0;
    }
    let mut y = vec![0.0; r];
    let mut alpha = vec![0.0; r];
    let tol = 1e-9;
    let mut iters = 0usize;
    let mut y_dirty = true;
    let mut gya = vec![0.0; groups.len()];
    let mut seg_grp = vec![0usize; ns];
    for (g, &(_, gs, ge, _)) in groups.iter().enumerate() {
        for j in gs..ge {
            seg_grp[j] = g;
        }
    }
    let ng = groups.len();
    let (mut cfw, mut jfw, mut cbw, mut jbw) = (vec![f64::NEG_INFINITY; ng], vec![usize::MAX; ng], vec![f64::INFINITY; ng], vec![usize::MAX; ng]);
    // forward candidate: first segment that is not (nonbasic and full), if nonbasic; backward: last nonbasic segment
    // with x > 0 before any basic one (scanning from the end)
    let cursor = |g: usize, x: &[f64], basic_pos: &[usize], cfw: &mut [f64], jfw: &mut [usize], cbw: &mut [f64], jbw: &mut [usize]| {
        let (_, s, e, _) = groups[g];
        let mut j = s;
        while j < e && basic_pos[j] == usize::MAX && x[j] >= seg_ub[j] - 1e-15 {
            j += 1;
        }
        if j < e && basic_pos[j] == usize::MAX {
            cfw[g] = seg_c[j];
            jfw[g] = j;
        } else {
            cfw[g] = f64::NEG_INFINITY;
            jfw[g] = usize::MAX;
        }
        cbw[g] = f64::INFINITY;
        jbw[g] = usize::MAX;
        let mut k = e;
        while k > s {
            let kk = k - 1;
            if basic_pos[kk] == usize::MAX && x[kk] > 0.0 {
                cbw[g] = seg_c[kk];
                jbw[g] = kk;
                break;
            }
            if basic_pos[kk] != usize::MAX {
                break;
            }
            k -= 1;
        }
    };
    for g in 0..ng {
        cursor(g, &x, &basic_pos, &mut cfw, &mut jfw, &mut cbw, &mut jbw);
    }
    loop {
        iters += 1;
        if iters > iter_cap {
            break;
        }
        if y_dirty {
            // y = c_B B^-1, and y . column for every group
            for v in y.iter_mut() {
                *v = 0.0;
            }
            for i in 0..r {
                let cb = cost(basis[i]);
                if cb != 0.0 {
                    let row = &binv[i * r..(i + 1) * r];
                    for (v, bv) in y.iter_mut().zip(row.iter()) {
                        *v += cb * bv;
                    }
                }
            }
            for (g, &(b, _, _, sg)) in groups.iter().enumerate() {
                gya[g] = dot4(&y, &acol[b * r..(b + 1) * r]) * sg;
            }
            y_dirty = false;
        }
        // pricing: per group the forward / backward candidates are kept up to date (cursor arrays)
        let mut best_j = usize::MAX;
        let mut best_d = tol;
        let mut best_dir = 0.0; // +1 increase, -1 decrease
        for g in 0..groups.len() {
            let ya = gya[g];
            let df = cfw[g] - ya;
            let db = ya - cbw[g];
            if df > best_d {
                best_d = df;
                best_j = jfw[g];
                best_dir = 1.0;
            }
            if db > best_d {
                best_d = db;
                best_j = jbw[g];
                best_dir = -1.0;
            }
        }
        for i in 0..r {
            let j = ns + i;
            if basic_pos[j] == usize::MAX {
                // slack nonbasic at 0: reduced cost = -y_i; increasing allowed
                let d = -y[i];
                if d > best_d {
                    best_d = d;
                    best_j = j;
                    best_dir = 1.0;
                }
            }
        }
        if best_j == usize::MAX {
            break;
        }
        // alpha = B^-1 a_j
        if best_j < ns {
            let b = seg_bat[best_j];
            let sg = seg_sign[best_j];
            let ac = &acol[b * r..(b + 1) * r];
            for i in 0..r {
                alpha[i] = sg * dot4(&binv[i * r..(i + 1) * r], ac);
            }
        } else {
            let k = best_j - ns;
            for i in 0..r {
                alpha[i] = binv[i * r + k];
            }
        }
        // ratio test: x_B -= theta * dir * alpha. Segments of one group share the column (and alpha): after a bound
        // flip the next segment of the same group enters directly while its reduced cost stays favourable.
        let mut leave;
        let mut leave_to_upper;
        loop {
            let mut theta = if best_dir > 0.0 { ubound(best_j) - x[best_j] } else { x[best_j] };
            leave = usize::MAX;
            leave_to_upper = false;
            for i in 0..r {
                let a = alpha[i] * best_dir;
                let jb = basis[i];
                if a > 1e-12 {
                    let lim_t = x[jb] / a;
                    if lim_t < theta {
                        theta = lim_t;
                        leave = i;
                        leave_to_upper = false;
                    }
                } else if a < -1e-12 {
                    let ubj = ubound(jb);
                    if ubj.is_finite() {
                        let lim_t = (ubj - x[jb]) / (-a);
                        if lim_t < theta {
                            theta = lim_t;
                            leave = i;
                            leave_to_upper = true;
                        }
                    }
                }
            }
            if !theta.is_finite() {
                return None; // unbounded (cannot happen: all segments bounded)
            }
            let theta = theta.max(0.0);
            for i in 0..r {
                let jb = basis[i];
                x[jb] -= theta * best_dir * alpha[i];
            }
            x[best_j] += theta * best_dir;
            if leave != usize::MAX {
                break;
            }
            // bound flip
            if best_dir > 0.0 {
                x[best_j] = ubound(best_j);
            } else {
                x[best_j] = 0.0;
            }
            if best_j >= ns {
                break;
            }
            let g = seg_grp[best_j];
            let (_, gs, ge, _) = groups[g];
            let ya = gya[g];
            if best_dir > 0.0 {
                let nj = best_j + 1;
                if nj < ge && basic_pos[nj] == usize::MAX && x[nj] <= 0.0 && seg_c[nj] - ya > tol {
                    best_j = nj;
                    continue;
                }
            } else if best_j > gs {
                let nj = best_j - 1;
                if basic_pos[nj] == usize::MAX && x[nj] >= seg_ub[nj] - 1e-15 && ya - seg_c[nj] > tol {
                    best_j = nj;
                    continue;
                }
            }
            break;
        }
        if best_j < ns {
            cursor(seg_grp[best_j], &x, &basic_pos, &mut cfw, &mut jfw, &mut cbw, &mut jbw);
        }
        if leave == usize::MAX {
            continue;
        }
        // pivot: best_j enters at position leave
        y_dirty = true;
        let jl = basis[leave];
        x[jl] = if leave_to_upper { ubound(jl) } else { 0.0 };
        basic_pos[jl] = usize::MAX;
        basis[leave] = best_j;
        basic_pos[best_j] = leave;
        if best_j < ns {
            cursor(seg_grp[best_j], &x, &basic_pos, &mut cfw, &mut jfw, &mut cbw, &mut jbw);
        }
        if jl < ns {
            cursor(seg_grp[jl], &x, &basic_pos, &mut cfw, &mut jfw, &mut cbw, &mut jbw);
        }
        let piv = alpha[leave];
        if piv.abs() < 1e-14 {
            return None;
        }
        let ip = 1.0 / piv;
        for k in 0..r {
            binv[leave * r + k] *= ip;
        }
        let (lo_rows, rest) = binv.split_at_mut(leave * r);
        let (lrow, hi_rows) = rest.split_at_mut(r);
        for (i, row) in lo_rows.chunks_exact_mut(r).chain(hi_rows.chunks_exact_mut(r).map(|x| x)).enumerate() {
            let ii = if i < leave { i } else { i + 1 };
            let f = alpha[ii];
            if f != 0.0 {
                for (x, lv) in row.iter_mut().zip(lrow.iter()) {
                    *x -= f * lv;
                }
            }
        }
    }
    // clean small negatives / overshoots
    let mut out = vec![0.0; ns];
    for j in 0..ns {
        out[j] = x[j].clamp(0.0, seg_ub[j]);
    }
    Some((out, y))
}

// ---------------------------------------------------------------------------------------------
// Bounded dual simplex for the step LP, started from the unconstrained optimum (every segment at the bound its
// cost sign asks for, all slacks basic): that start is dual feasible, so only the violated lines need pivots.
// Long-step ratio test: segments whose reduced-cost ratio is passed are flipped to their other bound.
// Lines violated by the final action are added as new rows (warm: the basis grows by their slacks).
/// s = sum a[i] * b[i] over i < n4 (n4 a multiple of 4), summed in index order.
#[inline(always)]
unsafe fn dotu(a: *const f64, b: *const f64, n4: usize) -> f64 {
    let mut s = 0.0;
    let mut i = 0;
    while i < n4 {
        s += *a.add(i) * *b.add(i);
        s += *a.add(i + 1) * *b.add(i + 1);
        s += *a.add(i + 2) * *b.add(i + 2);
        s += *a.add(i + 3) * *b.add(i + 3);
        i += 4;
    }
    s
}
/// y[i] += a * x[i] over i < n4 (n4 a multiple of 4).
#[inline(always)]
unsafe fn axpyu(y: *mut f64, x: *const f64, a: f64, n4: usize) {
    let mut i = 0;
    while i < n4 {
        *y.add(i) += a * *x.add(i);
        *y.add(i + 1) += a * *x.add(i + 1);
        *y.add(i + 2) += a * *x.add(i + 2);
        *y.add(i + 3) += a * *x.add(i + 3);
        i += 4;
    }
}
/// u[bat[j]] += sg[j] * x[j] for every j in index order (bat[j] < u.len() by construction),.
#[inline(always)]
fn scatter_add(u: &mut [f64], bat: &[usize], sg: &[f64], x: &[f64]) {
    let ns = x.len().min(bat.len()).min(sg.len());
    let m = u.len();
    let n4 = ns / 4 * 4;
    let mut j = 0;
    unsafe {
        while j < n4 {
            for k in 0..4 {
                let b = *bat.get_unchecked(j + k);
                debug_assert!(b < m);
                *u.get_unchecked_mut(b) += *sg.get_unchecked(j + k) * *x.get_unchecked(j + k);
            }
            j += 4;
        }
    }
    while j < ns {
        u[bat[j]] += sg[j] * x[j];
        j += 1;
    }
    let _ = m;
}
const RMAX: usize = 48;
#[allow(clippy::too_many_arguments)]
fn lp_dual(
    rows: &mut Vec<(usize, i8)>,
    groups: &[(usize, usize, usize, f64)],
    seg_bat: &[usize],
    seg_sign: &[f64],
    seg_ub: &[f64],
    seg_c: &[f64],
    base: &[f64],
    lim: &[f64],
    ptb: &[f64],
    m: usize,
    iter_cap: usize,
    fout: &mut Vec<f64>,
    rmx: usize,
    rkeep: usize,
    sel: bool,
    ptl: &[f64],
    soft_cap: usize,
) -> Option<(Vec<f64>, Vec<f64>)> {
    let ns = seg_c.len();
    let nl = lim.len();
    let rs = (rmx + 3) & !3;
    let mut binv = vec![0.0f64; rs * rs];
    let mut acol = vec![0.0f64; m * rs];
    let mut basis = vec![0usize; rmx];
    let mut sbas = vec![false; rmx]; // slack i basic
    let mut xs = vec![0.0f64; rmx]; // slack values
    let mut isb = vec![false; ns];
    let mut x: Vec<f64> = (0..ns).map(|j| if seg_c[j] > 0.0 { seg_ub[j] } else { 0.0 }).collect();
    let mut u = vec![0.0f64; m];
    let mut y = vec![0.0f64; rs];
    let mut rho = vec![0.0f64; rs];
    let mut acl = vec![0.0f64; rs];
    let mut dbv = vec![0.0f64; rs];
    let mut ga = vec![0.0f64; m];
    let mut gy = vec![0.0f64; m];
    let mut cand: Vec<(f64, usize, f64)> = Vec::with_capacity(ns + rmx);
    let ns4 = (ns + 3) & !3;
    let mut arow = vec![0.0f64; if sel { rs * m } else { 0 }];
    let mut finc: Vec<f64> = if sel { base.to_vec() } else { Vec::new() };
    let mut uinc = vec![0.0f64; if sel { m } else { 0 }];
    let mut rat = vec![f64::INFINITY; if sel { ns4 + rs + 8 } else { 0 }];
    let mut capv = vec![0.0f64; if sel { ns4 + rs } else { 0 }];
    let mut r = 0usize;
    let mut pending: Vec<(usize, i8)> = core::mem::take(rows);
    let mut iters = 0usize;
    loop {
        // add pending rows (slack basic, warm)
        if !pending.is_empty() {
            for j in 0..m {
                u[j] = 0.0;
            }
            scatter_add(&mut u, seg_bat, seg_sign, &x[..ns]);
            if rkeep > 0 && pending.len() > rkeep {
                // keep only the most violated lines; the rest are re-checked once these are satisfied
                let mut pv: Vec<(f64, usize, i8)> = pending.iter().map(|&(l, d)| {
                    let mut fl = base[l];
                    if sel { fl += dot4(&ptl[l * m..(l + 1) * m], &u); } else {
                    for b in 0..m { fl += ptb[b * nl + l] * u[b]; }
                    }
                    ((d as f64 * fl - lim[l]) / lim[l], l, d)
                }).collect();
                pv.sort_unstable_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(core::cmp::Ordering::Equal));
                pending.clear();
                pending.extend(pv.iter().take(rkeep).map(|&(_, l, d)| (l, d)));
            }
            for &(l, d) in pending.iter() {
                if r >= rmx {
                    { return None; }
                }
                let i = r;
                let df = d as f64;
                let mut lhs = 0.0;
                if sel {
                    // line-major column,
                    let col = &ptl[l * m..(l + 1) * m];
                    let mut ls = [0.0f64; 4];
                    let m4 = m / 4 * 4;
                    let mut b = 0;
                    while b < m4 {
                        for k in 0..4 {
                            unsafe {
                                let a = df * *col.get_unchecked(b + k);
                                *acol.get_unchecked_mut((b + k) * rs + i) = a;
                                *arow.get_unchecked_mut(i * m + b + k) = a;
                                ls[k] += a * *u.get_unchecked(b + k);
                            }
                        }
                        b += 4;
                    }
                    while b < m {
                        let a = df * col[b];
                        acol[b * rs + i] = a;
                        arow[i * m + b] = a;
                        ls[0] += a * u[b];
                        b += 1;
                    }
                    lhs = (ls[0] + ls[1]) + (ls[2] + ls[3]);
                } else {
                for b in 0..m {
                    let a = df * ptb[b * nl + l];
                    acol[b * rs + i] = a;
                    lhs += a * u[b];
                }
                }
                // new row of B^-1: -a_B^T B^-1, then 1 on the diagonal
                for c in 0..rs {
                    binv[i * rs + c] = 0.0;
                }
                let r4 = (r + 3) & !3;
                for k in 0..r {
                    let jb = basis[k];
                    if jb < ns {
                        let a = seg_sign[jb] * acol[seg_bat[jb] * rs + i];
                        if a != 0.0 {
                            unsafe { axpyu(binv.as_mut_ptr().add(i * rs), binv.as_ptr().add(k * rs), -a, r4); }
                        }
                    }
                }
                for k in 0..r {
                    binv[k * rs + i] = 0.0;
                }
                binv[i * rs + i] = 1.0;
                basis[i] = ns + i;
                sbas[i] = true;
                xs[i] = lim[l] - df * base[l] - lhs;
                rows.push((l, d));
                r += 1;
            }
            pending.clear();
        }
        // leaving row: largest bound violation among the basic variables
        let mut p = usize::MAX;
        let mut worst = 1e-9;
        let mut need_up = true;
        if sel {
            // dual steepest edge: violation^2 / ||row k of B^-1||^2 (exact weights, rows are few)
            let r4w = (r + 3) & !3;
            let mut best = 0.0;
            for k in 0..r {
                let jb = basis[k];
                let (v, ub) = if jb < ns { (x[jb], seg_ub[jb]) } else { (xs[jb - ns], f64::INFINITY) };
                let (vi, up) = if -v > v - ub { (-v, true) } else { (v - ub, false) };
                if vi > 1e-9 {
                    let w = unsafe { dotu(binv.as_ptr().add(k * rs), binv.as_ptr().add(k * rs), r4w) };
                    let sc = vi * vi / w.max(1e-12);
                    let bt = sc > best;
                    best = if bt { sc } else { best };
                    p = if bt { k } else { p };
                    worst = if bt { vi } else { worst };
                    need_up = if bt { up } else { need_up };
                }
            }
        }
        // branch-free: both values read (clamped index), then selected; same comparisons in the same order
        for k in 0..if sel || ns == 0 || xs.is_empty() { 0 } else { r } {
            let jb = unsafe { *basis.get_unchecked(k) };
            let isn = jb < ns;
            let ia = if isn { jb } else { 0 };
            let ib = if isn { 0 } else { jb - ns };
            let (xa, ua, xv) = unsafe { (*x.get_unchecked(ia), *seg_ub.get_unchecked(ia), *xs.get_unchecked(ib)) };
            let v = if isn { xa } else { xv };
            let ub = if isn { ua } else { f64::INFINITY };
            let c1 = -v > worst;
            let c2 = !c1 & (v - ub > worst);
            let nw = if c2 { v - ub } else { worst };
            worst = if c1 { -v } else { nw };
            p = if c1 | c2 { k } else { p };
            need_up = if c1 { true } else if c2 { false } else { need_up };
        }
        for k in 0..if !sel && (ns == 0 || xs.is_empty()) { r } else { 0 } {
            let jb = basis[k];
            let (v, ub) = if jb < ns { (x[jb], seg_ub[jb]) } else { (xs[jb - ns], f64::INFINITY) };
            if -v > worst {
                worst = -v;
                p = k;
                need_up = true;
            } else if v - ub > worst {
                worst = v - ub;
                p = k;
                need_up = false;
            }
        }
        if p == usize::MAX {
            // optimal for the current rows: add any violated line
            for j in 0..m {
                u[j] = 0.0;
            }
            for j in 0..ns {
                unsafe {
                    let b = *seg_bat.get_unchecked(j);
                    *u.get_unchecked_mut(b) += *seg_sign.get_unchecked(j) * (*x.get_unchecked(j)).clamp(0.0, *seg_ub.get_unchecked(j));
                }
            }
            let mut f = if sel {
                // flows kept incrementally between checks: only batteries whose action moved since the last check
                for b in 0..m {
                    let du = u[b] - uinc[b];
                    if du != 0.0 {
                        axpy16(&mut finc, &ptb[b * nl..(b + 1) * nl], du);
                        uinc[b] = u[b];
                    }
                }
                finc.clone()
            } else { base.to_vec() };
            if !sel {
            for b in 0..m {
                let ub = u[b];
                if ub != 0.0 {
                    let col = &ptb[b * nl..(b + 1) * nl];
                    for (fx, a) in f.iter_mut().zip(col.iter()) {
                        *fx += a * ub;
                    }
                }
            }
            }
            let mut any = !sel;
            if sel {
                // branch-free screen first: most checks find nothing
                let n4 = nl / 4 * 4;
                let mut ex = [f64::NEG_INFINITY; 4];
                let mut l = 0;
                while l < n4 {
                    for k in 0..4 {
                        let (fx, lm) = unsafe { (*f.get_unchecked(l + k), *lim.get_unchecked(l + k)) };
                        ex[k] = ex[k].max(fx.abs() - lm * (1.0 + 1e-9));
                    }
                    l += 4;
                }
                while l < nl {
                    ex[0] = ex[0].max(f[l].abs() - lim[l] * (1.0 + 1e-9));
                    l += 1;
                }
                any = ex[0].max(ex[1]).max(ex[2].max(ex[3])) > -1e-7;
            }
            if any {
            // same tests as one pass per line, flags computed branch-free first
            for l0 in (0..nl).step_by(64) {
                let l1 = (l0 + 64).min(nl);
                let mut mk = 0u64;
                for l in l0..l1 {
                    let (fl, lm) = unsafe { (*f.get_unchecked(l), *lim.get_unchecked(l)) };
                    let tol = lm * 1e-9;
                    mk |= (((fl > lm + tol) | (fl < -lm - tol)) as u64) << (l - l0);
                }
                while mk != 0 {
                    let l = l0 + mk.trailing_zeros() as usize;
                    mk &= mk - 1;
                    let tol = lim[l] * 1e-9;
                    if f[l] > lim[l] + tol && !rows.contains(&(l, 1)) {
                        pending.push((l, 1));
                    } else if f[l] < -lim[l] - tol && !rows.contains(&(l, -1)) {
                        pending.push((l, -1));
                    }
                }
            }
            }
            if pending.is_empty() {
                if sel {
                    // exact flows of the final action
                    f.copy_from_slice(base);
                    add_cols(&mut f, ptb, nl, &u[..m]);
                }
                *fout = f;
                break;
            }
            continue;
        }
        iters += 1;
        if soft_cap > 0 && iters > soft_cap {
            // rollouts: stop early, keep the current (clamped) moves and duals
            for j in 0..m {
                u[j] = 0.0;
            }
            for j in 0..ns {
                unsafe {
                    let b = *seg_bat.get_unchecked(j);
                    *u.get_unchecked_mut(b) += *seg_sign.get_unchecked(j) * (*x.get_unchecked(j)).clamp(0.0, *seg_ub.get_unchecked(j));
                }
            }
            let mut f = base.to_vec();
            add_cols(&mut f, ptb, nl, &u[..m]);
            *fout = f;
            break;
        }
        if iters > iter_cap {
            { return None; }
        }
        // duals y = c_B B^-1 and tableau row p
        let r4 = (r + 3) & !3;
        for c in 0..r4 {
            y[c] = 0.0;
            rho[c] = binv[p * rs + c];
        }
        for k in 0..r {
            let jb = basis[k];
            if jb < ns {
                let cb = seg_c[jb];
                unsafe { axpyu(y.as_mut_ptr(), binv.as_ptr().add(k * rs), cb, r4); }
            }
        }
        if sel {
            // A^T rho as rows times multipliers (row-major copy of the line coefficients), same summation order
            // with y^T A in the same pass (each sum keeps its own order and its own zero skips)
            for b in 0..m {
                ga[b] = 0.0;
                gy[b] = 0.0;
            }
            for k in 0..r4 {
                let (rk, yk) = (rho[k], y[k]);
                let row = &arow[k * m..(k + 1) * m];
                if rk != 0.0 && yk != 0.0 {
                    axpy2(&mut ga[..m], &mut gy[..m], row, rk, yk);
                } else if rk != 0.0 {
                    axpy16(&mut ga[..m], row, rk);
                } else if yk != 0.0 {
                    axpy16(&mut gy[..m], row, yk);
                }
            }
        } else {
        for b in 0..m {
            ga[b] = unsafe { dotu(rho.as_ptr(), acol.as_ptr().add(b * rs), r4) };
        }
        }
        // candidates: dx_B[p] = -alpha * dx_j; need_up: increase x_B[p]
        let sdir = if need_up { 1.0 } else { -1.0 };
        let mut slope = worst;
        let mut q = usize::MAX;
        let mut nflip = 0;
        if sel {
            for c in 0..r4 {
                dbv[c] = 0.0;
            }
            // every battery's row products, then every breakpoint ratio branch-free (+inf when not a candidate)
            let inf_bits = f64::INFINITY.to_bits();
            let cand1 = |jj: usize, rat: &mut [f64], capv: &mut [f64]| {
                let b = unsafe { *seg_bat.get_unchecked(jj) };
                let sg = unsafe { *seg_sign.get_unchecked(jj) };
                let (gab, gyb) = unsafe { (*ga.get_unchecked(b), *gy.get_unchecked(b)) };
                let (xj, uj, cj, bj) = unsafe { (*x.get_unchecked(jj), *seg_ub.get_unchecked(jj), *seg_c.get_unchecked(jj), *isb.get_unchecked(jj)) };
                let a = sg * gab * sdir;
                let aa = a.abs();
                let ya = sg * gyb;
                let neg = a < 0.0;
                let ok = !bj & (aa >= 1e-12) & ((neg & (xj <= 0.0)) | (!neg & (xj >= uj)));
                // (c - ya) with the sign of -a, without a branch
                let num = (cj - ya) * (1.0 - 2.0 * (neg as u8 as f64));
                let rt = num.max(0.0) / aa.max(1e-300);
                let mk = (ok as u64).wrapping_neg();
                unsafe {
                    *rat.get_unchecked_mut(jj) = f64::from_bits((rt.to_bits() & mk) | (inf_bits & !mk));
                    *capv.get_unchecked_mut(jj) = aa * uj;
                }
            };
            let ns_4 = ns / 4 * 4;
            let mut jj = 0;
            while jj < ns_4 {
                cand1(jj, &mut rat, &mut capv);
                cand1(jj + 1, &mut rat, &mut capv);
                cand1(jj + 2, &mut rat, &mut capv);
                cand1(jj + 3, &mut rat, &mut capv);
                jj += 4;
            }
            while jj < ns {
                cand1(jj, &mut rat, &mut capv);
                jj += 1;
            }
            for jj in ns..ns4 {
                rat[jj] = f64::INFINITY;
            }
            for k in 0..r4 {
                let a = rho[k] * sdir;
                let ok = k < r && !sbas[k] && a < -1e-12;
                rat[ns4 + k] = if ok { y[k].max(0.0) / (-a) } else { f64::INFINITY };
                capv[ns4 + k] = f64::INFINITY;
            }
            let tot = ns4 + r4;
            let mut first = true;
            // 8 lanes (index mod 8) over a +inf padded range; each lane keeps its minimum with the lowest index.
            // A flip changes one entry, so only that lane is scanned again: same picks as a full scan every time.
            let mut bv = [f64::INFINITY; 8];
            let mut bi = [usize::MAX; 8];
            let mut i0 = 0;
            while i0 < tot {
                for k in 0..8 {
                    let v = unsafe { *rat.get_unchecked(i0 + k) };
                    let lt = v < bv[k];
                    bv[k] = if lt { v } else { bv[k] };
                    bi[k] = if lt { i0 + k } else { bi[k] };
                }
                i0 += 8;
            }
            loop {
                let (mut v, mut jsel) = (bv[0], bi[0]);
                for k in 1..8 {
                    let take = (bv[k] < v) | ((bv[k] == v) & (bi[k] < jsel));
                    v = if take { bv[k] } else { v };
                    jsel = if take { bi[k] } else { jsel };
                }
                if jsel == usize::MAX {
                    if first {
                        return None;
                    }
                    break;
                }
                first = false;
                let cap = capv[jsel];
                if jsel < ns && slope - cap > 1e-12 {
                    let jx = jsel;
                    let dx = if x[jx] <= 0.0 { seg_ub[jx] } else { -seg_ub[jx] };
                    x[jx] += dx;
                    let w = seg_sign[jx] * dx;
                    unsafe { axpyu(dbv.as_mut_ptr(), acol.as_ptr().add(seg_bat[jx] * rs), w, r4); }
                    slope -= cap;
                    nflip += 1;
                    rat[jx] = f64::INFINITY;
                    let ln = jx & 7;
                    let (mut lv, mut li) = (f64::INFINITY, usize::MAX);
                    let mut i = ln;
                    while i < tot {
                        let v = unsafe { *rat.get_unchecked(i) };
                        let lt = v < lv;
                        lv = if lt { v } else { lv };
                        li = if lt { i } else { li };
                        i += 8;
                    }
                    bv[ln] = lv;
                    bi[ln] = li;
                } else {
                    q = if jsel < ns4 { jsel } else { ns + (jsel - ns4) };
                    break;
                }
            }
        } else {
        for b in 0..m {
            gy[b] = f64::NAN;
        }
        cand.clear();
        for &(gb, s, e, sg) in groups.iter() {
            let a = sg * ga[gb] * sdir;
            if a.abs() < 1e-12 {
                continue;
            }
            let aa = a.abs();
            if gy[gb].is_nan() {
                gy[gb] = unsafe { dotu(y.as_ptr(), acol.as_ptr().add(gb * rs), r4) };
            }
            let ya = sg * gy[gb];
            if a < 0.0 {
                // increase a segment at its lower bound (reduced cost c - ya <= 0)
                for j in s..e {
                    if !isb[j] && x[j] <= 0.0 {
                        cand.push((((ya - seg_c[j]).max(0.0)) / aa, j, aa * seg_ub[j]));
                    }
                }
            } else {
                for j in s..e {
                    if !isb[j] && x[j] >= seg_ub[j] {
                        cand.push((((seg_c[j] - ya).max(0.0)) / aa, j, aa * seg_ub[j]));
                    }
                }
            }
        }
        for k in 0..r {
            // nonbasic slack k at 0 (dual y_k >= 0): alpha = rho[k]
            if sbas[k] {
                continue;
            }
            let a = rho[k] * sdir;
            if a < -1e-12 {
                cand.push((y[k].max(0.0) / (-a), ns + k, f64::INFINITY));
            }
        }
        if cand.is_empty() {
            { return None; }
        }
        for c in 0..r4 {
            dbv[c] = 0.0;
        }
        if sel {
            // breakpoints taken in ascending order by repeated minimum scans (few flips per iteration)
            let mut left = cand.len();
            while left > 0 {
                let mut bi = 0;
                let mut bv = cand[0].0;
                for (i, c) in cand[1..left].iter().enumerate() {
                    if c.0 < bv {
                        bv = c.0;
                        bi = i + 1;
                    }
                }
                let (_, j, cap) = cand[bi];
                if slope - cap > 1e-12 && j < ns {
                    let dx = if x[j] <= 0.0 { seg_ub[j] } else { -seg_ub[j] };
                    x[j] += dx;
                    let w = seg_sign[j] * dx;
                    unsafe { axpyu(dbv.as_mut_ptr(), acol.as_ptr().add(seg_bat[j] * rs), w, r4); }
                    slope -= cap;
                    nflip += 1;
                    cand.swap(bi, left - 1);
                    left -= 1;
                } else {
                    q = j;
                    break;
                }
            }
            cand.clear();
        } else {
            cand.sort_unstable_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(core::cmp::Ordering::Equal));
        }
        for &(_, j, cap) in cand.iter() {
            if slope - cap > 1e-12 && j < ns {
                // flip j to its other bound
                let dx = if x[j] <= 0.0 { seg_ub[j] } else { -seg_ub[j] };
                x[j] += dx;
                let w = seg_sign[j] * dx;
                unsafe { axpyu(dbv.as_mut_ptr(), acol.as_ptr().add(seg_bat[j] * rs), w, r4); }
                slope -= cap;
                nflip += 1;
            } else {
                q = j;
                break;
            }
        }
        }
        if nflip > 0 {
            // x_B -= B^-1 (A dx)
            for k in 0..r {
                let s = unsafe { dotu(binv.as_ptr().add(k * rs), dbv.as_ptr(), r4) };
                let jb = basis[k];
                if jb < ns { x[jb] -= s; } else { xs[jb - ns] -= s; }
            }
        }
        if q == usize::MAX {
            // every candidate flipped and p is still infeasible: should not happen (x = 0 is feasible)
            { return None; }
        }
        // entering column alpha = B^-1 a_q
        if q < ns {
            let ap = unsafe { acol.as_ptr().add(seg_bat[q] * rs) };
            let sg = seg_sign[q];
            for k in 0..r {
                acl[k] = sg * unsafe { dotu(binv.as_ptr().add(k * rs), ap, r4) };
            }
        } else {
            let kq = q - ns;
            for k in 0..r {
                acl[k] = binv[k * rs + kq];
            }
        }
        let piv = acl[p];
        if piv.abs() < 1e-13 {
            { return None; }
        }
        let jl = basis[p];
        let (vl, bl) = if jl < ns { (x[jl], if need_up { 0.0 } else { seg_ub[jl] }) } else { (xs[jl - ns], 0.0) };
        let dq = (vl - bl) / piv;
        for k in 0..r {
            let jb = basis[k];
            if jb < ns { x[jb] -= acl[k] * dq; } else { xs[jb - ns] -= acl[k] * dq; }
        }
        if q < ns { x[q] += dq; } else { xs[q - ns] += dq; }
        if jl < ns {
            x[jl] = bl;
            isb[jl] = false;
        } else {
            xs[jl - ns] = 0.0;
            sbas[jl - ns] = false;
        }
        basis[p] = q;
        if q < ns {
            isb[q] = true;
        } else {
            sbas[q - ns] = true;
        }
        let ip = 1.0 / piv;
        for c in 0..r4 {
            binv[p * rs + c] *= ip;
        }
        for k in 0..r {
            if k != p {
                let f = acl[k];
                if f != 0.0 {
                    unsafe { axpyu(binv.as_mut_ptr().add(k * rs), binv.as_ptr().add(p * rs), -f, r4); }
                }
            }
        }
    }
    // final duals
    let r4 = (r + 3) & !3;
    for c in 0..r4 {
        y[c] = 0.0;
    }
    for k in 0..r {
        let jb = basis[k];
        if jb < ns {
            let cb = seg_c[jb];
            unsafe { axpyu(y.as_mut_ptr(), binv.as_ptr().add(k * rs), cb, r4); }
        }
    }
    let out: Vec<f64> = (0..ns).map(|j| x[j].clamp(0.0, seg_ub[j])).collect();
    Some((out, y[..r].to_vec()))
}

// ---------------------------------------------------------------------------------------------
// Generic bounded revised primal simplex:  max c.x  s.t.  A x + s = b (b >= 0), 0 <= x <= ub, s >= 0.
// A is dense row-major (r x n). Starts from x = 0 (feasible because b >= 0). Returns x.
fn lp_bounded(a: &[f64], r: usize, n: usize, bvec: &[f64], c: &[f64], ub: &[f64], iter_cap: usize) -> Option<Vec<f64>> {
    let tot = n + r;
    let colv = |j: usize, i: usize| -> f64 {
        if j < n {
            a[i * n + j]
        } else if j - n == i {
            1.0
        } else {
            0.0
        }
    };
    let cost = |j: usize| if j < n { c[j] } else { 0.0 };
    let ubound = |j: usize| if j < n { ub[j] } else { f64::INFINITY };
    let mut x = vec![0.0; tot];
    let mut basic_pos = vec![usize::MAX; tot];
    let mut basis: Vec<usize> = (0..r).map(|i| n + i).collect();
    for i in 0..r {
        basic_pos[n + i] = i;
        if bvec[i] < -1e-9 {
            return None;
        }
        x[n + i] = bvec[i].max(0.0);
    }
    let mut binv = vec![0.0; r * r];
    for i in 0..r {
        binv[i * r + i] = 1.0;
    }
    let mut y = vec![0.0; r];
    let mut d = vec![0.0; tot];
    let mut alpha = vec![0.0; r];
    let mut dirty = true;
    let tol = 1e-9;
    let mut iters = 0usize;
    loop {
        iters += 1;
        if iters > iter_cap {
            break;
        }
        if dirty {
            for k in 0..r {
                let mut s = 0.0;
                for i in 0..r {
                    s += cost(basis[i]) * binv[i * r + k];
                }
                y[k] = s;
            }
            for j in 0..n {
                let mut s = c[j];
                for i in 0..r {
                    s -= y[i] * a[i * n + j];
                }
                d[j] = s;
            }
            for i in 0..r {
                d[n + i] = -y[i];
            }
            dirty = false;
        }
        let mut best_j = usize::MAX;
        let mut best_v = tol;
        let mut best_dir = 0.0;
        for j in 0..tot {
            if basic_pos[j] != usize::MAX {
                continue;
            }
            let dj = d[j];
            if dj > best_v && x[j] < ubound(j) - 1e-15 {
                best_v = dj;
                best_j = j;
                best_dir = 1.0;
            } else if -dj > best_v && x[j] > 1e-15 {
                best_v = -dj;
                best_j = j;
                best_dir = -1.0;
            }
        }
        if best_j == usize::MAX {
            break;
        }
        for i in 0..r {
            let mut s = 0.0;
            for k in 0..r {
                let v = colv(best_j, k);
                if v != 0.0 {
                    s += binv[i * r + k] * v;
                }
            }
            alpha[i] = s;
        }
        let mut theta = if best_dir > 0.0 { ubound(best_j) - x[best_j] } else { x[best_j] };
        let mut leave = usize::MAX;
        let mut leave_up = false;
        for i in 0..r {
            let av = alpha[i] * best_dir;
            let jb = basis[i];
            if av > 1e-12 {
                let tl = x[jb] / av;
                if tl < theta {
                    theta = tl;
                    leave = i;
                    leave_up = false;
                }
            } else if av < -1e-12 {
                let u = ubound(jb);
                if u.is_finite() {
                    let tl = (u - x[jb]) / (-av);
                    if tl < theta {
                        theta = tl;
                        leave = i;
                        leave_up = true;
                    }
                }
            }
        }
        if !theta.is_finite() {
            return None;
        }
        let theta = theta.max(0.0);
        for i in 0..r {
            let jb = basis[i];
            x[jb] -= theta * best_dir * alpha[i];
        }
        x[best_j] += theta * best_dir;
        if leave == usize::MAX {
            x[best_j] = if best_dir > 0.0 { ubound(best_j) } else { 0.0 };
            continue;
        }
        let jl = basis[leave];
        x[jl] = if leave_up { ubound(jl) } else { 0.0 };
        basic_pos[jl] = usize::MAX;
        basis[leave] = best_j;
        basic_pos[best_j] = leave;
        let piv = alpha[leave];
        if piv.abs() < 1e-14 {
            return None;
        }
        for k in 0..r {
            binv[leave * r + k] /= piv;
        }
        for i in 0..r {
            if i != leave {
                let f = alpha[i];
                if f != 0.0 {
                    for k in 0..r {
                        binv[i * r + k] -= f * binv[leave * r + k];
                    }
                }
            }
        }
        dirty = true;
    }
    Some((0..n).map(|j| x[j].clamp(0.0, ub[j])).collect())
}

impl Planner {
    /// Endgame: one LP over all remaining steps (actual price now, expected prices later) with every line and
    /// state-of-charge limit; stored energy is worth nothing after the horizon. Returns this step's action.
    fn endgame_lp(&self, ch: &Challenge, t: usize, socs: &[f64], prices: &[f64], bounds: &[(f64, f64)]) -> Option<Vec<f64>> {
        let m = ch.num_batteries;
        let k = self.h - t; // steps t..h-1
        let nv = 2 * m * k; // var (b, s, dir): idx = ((s * m) + b) * 2 + dir, dir 0 = charge, 1 = discharge
        let lim = &ch.network.flow_limits;
        let ptdf = &ch.network.ptdf;
        let mut cvec = vec![0.0; nv];
        let mut ub = vec![0.0; nv];
        for s in 0..k {
            for (b, bat) in ch.batteries.iter().enumerate() {
                let p = if s == 0 { prices[bat.node] } else { self.exp_price[t + s][bat.node] };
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
        // rows: (kind, a, b, sign): kind 0 = line (step s, line l, side), kind 1 = soc (step s, battery b, upper/lower)
        let mut rows: Vec<(u8, usize, usize, i8)> = Vec::new();
        // unconstrained start: every profitable variable at its bound
        let mut xsol: Vec<f64> = (0..nv).map(|j| if cvec[j] > 0.0 { ub[j] } else { 0.0 }).collect();
        for _round in 0..30 {
            // check violations of the current solution
            let mut added = 0;
            for s in 0..k {
                let mut f = self.base[t + s].clone();
                for b in 0..m {
                    let u = xsol[(s * m + b) * 2 + 1] - xsol[(s * m + b) * 2];
                    if u != 0.0 {
                        let nd = self.nodes[b];
                        for l in 0..f.len() {
                            f[l] += ptdf[l][nd] * u;
                        }
                    }
                }
                for l in 0..f.len() {
                    let tol = lim[l] * 1e-9;
                    if f[l] > lim[l] + tol && !rows.contains(&(0, s, l, 1)) {
                        rows.push((0, s, l, 1));
                        added += 1;
                    } else if f[l] < -lim[l] - tol && !rows.contains(&(0, s, l, -1)) {
                        rows.push((0, s, l, -1));
                        added += 1;
                    }
                }
            }
            for (b, bat) in ch.batteries.iter().enumerate() {
                let mut soc = socs[b];
                for s in 0..k {
                    soc += bat.efficiency_charge * DT * xsol[(s * m + b) * 2] - DT / bat.efficiency_discharge * xsol[(s * m + b) * 2 + 1];
                    let tol = 1e-9 * bat.capacity_mwh;
                    if soc > bat.soc_max_mwh + tol && !rows.contains(&(1, s, b, 1)) {
                        rows.push((1, s, b, 1));
                        added += 1;
                    } else if soc < bat.soc_min_mwh - tol && !rows.contains(&(1, s, b, -1)) {
                        rows.push((1, s, b, -1));
                        added += 1;
                    }
                }
            }
            if added == 0 {
                let u: Vec<f64> = (0..m).map(|b| (xsol[b * 2 + 1] - xsol[b * 2]).clamp(bounds[b].0, bounds[b].1)).collect();
                return Some(u);
            }
            let r = rows.len();
            let mut a = vec![0.0; r * nv];
            let mut bv = vec![0.0; r];
            for (i, &(kind, s0, idx, sg)) in rows.iter().enumerate() {
                let sg = sg as f64;
                if kind == 0 {
                    let l = idx;
                    bv[i] = lim[l] - sg * self.base[t + s0][l];
                    for b in 0..m {
                        let av = sg * ptdf[l][self.nodes[b]];
                        a[i * nv + (s0 * m + b) * 2] = -av;
                        a[i * nv + (s0 * m + b) * 2 + 1] = av;
                    }
                } else {
                    let b = idx;
                    let bat = &ch.batteries[b];
                    bv[i] = if sg > 0.0 { bat.soc_max_mwh - socs[b] } else { socs[b] - bat.soc_min_mwh };
                    bv[i] = bv[i].max(0.0);
                    for s in 0..=s0 {
                        a[i * nv + (s * m + b) * 2] = sg * bat.efficiency_charge * DT;
                        a[i * nv + (s * m + b) * 2 + 1] = -sg * DT / bat.efficiency_discharge;
                    }
                }
            }
            xsol = lp_bounded(&a, r, nv, &bv, &cvec, &ub, 50_000)?;
        }
        None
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
    fn endgame_dual(&self, ch: &Challenge, t: usize, socs: &[f64], prices: &[f64], bounds: &[(f64, f64)]) -> Option<Vec<f64>> {
        let m = ch.num_batteries;
        let k = self.h - t;
        let nv = 2 * m * k;
        let lim = &ch.network.flow_limits;
        let nl = lim.len();
        let mut cvec = vec![0.0; nv];
        let mut ub = vec![0.0; nv];
        for s in 0..k {
            for (b, bat) in ch.batteries.iter().enumerate() {
                let p = if s == 0 { prices[bat.node] } else { self.exp_price[t + s][bat.node] };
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
                    f.copy_from_slice(&self.base[t + s]);
                    for b in 0..m {
                        let u = lp.x[(s * m + b) * 2 + 1].clamp(0.0, lp.ub[(s * m + b) * 2 + 1]) - lp.x[(s * m + b) * 2].clamp(0.0, lp.ub[(s * m + b) * 2]);
                        if u != 0.0 {
                            let col = &self.ptb[b * nl..(b + 1) * nl];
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
                                let a = sgf * self.ptb[b * nl + l];
                                if a.abs() > 1e-12 {
                                    idx.push((s * m + b) * 2);
                                    val.push(-a);
                                    idx.push((s * m + b) * 2 + 1);
                                    val.push(a);
                                }
                            }
                            lp.add_row(idx, val, lim[l] - sgf * self.base[t + s][l]);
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
