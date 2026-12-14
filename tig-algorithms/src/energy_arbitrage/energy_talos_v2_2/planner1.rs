// Derived from TIG energy_arbitrage/dispatch_moment (c4ecf91b8362098ebb5d056d4e5a2da41f8879fb), adapted by Energy Talos.
// linepulse: energy_arbitrage solver, congestion-priced stochastic DP with exact step LPs.
//
// 1. Per-battery value tables: backward Bellman recursion over a state-of-charge grid,
//    taking the expectation over the public real-time price model (Gauss-Hermite nodes
//    for the Gaussian noise, conditional-mean bins for the Pareto jumps).
// 2. Congestion pricing: roll the fleet forward on day-ahead prices, solving the step LP
//    at every step; line dual prices x PTDF give a per-battery price shift; rebuild the
//    tables on shifted prices; repeat as a damped fixed point.
// 3. Fleet-aggregate correction: a DP of the whole fleet as one battery limited by the
//    network's deliverable move corrects each battery's marginal value of energy.
// 4. Decisions: an exact LP per step (piecewise-linear table values, every line limit,
//    constraint generation); over the last few steps, one LP plans all remaining steps.
// Only causal information is used (day-ahead prices, the public RT model parameters and
// the realised current state).
use super::dispatch_lp::{RevLP, Tableau};
use super::descending_order;
use anyhow::Result;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use tig_challenges::energy_arbitrage::*;

const S: usize = 25;              // Forecast SOC grid
const K: usize = 13;             // Candidate power grid
const K_FULL_MAX_M: usize = 40;
const K_LARGE: usize = 9;
const DT: f64 = 0.25;             // hours
const TX: f64 = 0.25;             // $/MWh
const EPS: f64 = 1e-12;
// P2: value tables are the expectation over the public RT model
// RT = DA*(1 + sigma*xi) + jump, jump = DA*X w.p. rho, X ~ Pareto(alpha) on [1, inf).
const SDP: bool = true;
// P1: future power in the tables is scaled by deliverability theta in [0,1]
// (share of a simultaneous fleet move the battery's lines can carry);
// effective power = P * (DELIVER_FLOOR + (1 - DELIVER_FLOOR) * theta). 1.0 = off.
const DELIVER_FLOOR: f64 = 1.0;
// Capstone-size fleets (m >= END_DRAIN_MIN_FLEET) before the end-drain window.
const DELIVER_FLOOR_CAP: f64 = 0.65;
// Multiday-size fleets (21..=40).
const DELIVER_FLOOR_MID: f64 = 0.8;
// Deliverability floor used in the last END_DRAIN_STEPS steps of the tables.
const END_DRAIN_FLOOR: f64 = 0.6;
// G2: terminal salvage price on stored energy, as a fraction of the last-24-step mean DA.
const SALVAGE: f64 = 0.2;
const SALVAGE_STEPS: usize = 24;
const SALVAGE_MIN_FLEET: usize = 60;
// G7: exact multi-step LP over the last ENDGAME_STEPS steps (fleets up to ENDGAME_MAX_M).
const ENDGAME_STEPS: usize = 6;
const ENDGAME_MAX_M: usize = 40;
const ENDGAME_HINTS: bool = true;
const ENDGAME_STEPS_LARGE: usize = 4;
const END_DRAIN_STEPS: usize = 48;
// ...on fleets of at least this many batteries (capstone strands energy; dense does not).
const END_DRAIN_MIN_FLEET: usize = 100;
// Step LP constraint generation: line sides added per round (most overloaded first).
const LP_ROWS_PER_ROUND: usize = 8;
// E4: rebuild the tables once on DA prices net of per-battery congestion prices
// (step-LP line duals x PTDF along a DA-price rollout).
const CONGESTION_TABLES: bool = true;
// Half-width (steps) of the moving average applied to the congestion prices.
const CONGESTION_SMOOTH: usize = 4;
// Rollouts in the damped fixed-point iteration for the congestion prices.
const CONGESTION_ROUNDS: usize = 4;
// Rollout step LPs use every ROLLOUT_GRID_STRIDE-th SOC breakpoint of V (coarser, cheaper).
const ROLLOUT_GRID_STRIDE: usize = 8;
// The decision step LP uses every MAIN_GRID_STRIDE-th SOC breakpoint of V.
const MAIN_GRID_STRIDE: usize = 1;
const CAP_MAIN_STRIDE: usize = 8;
const DENSE_MAIN_STRIDE: usize = 2;
const MID_MAIN_STRIDE: usize = 4;
// Seed each rollout step LP with the previous round's positive-dual rows at that step.
const ROLLOUT_HINTS: bool = true;
// ...and the decision LP with the last rollout's rows at that step.
const DECISION_HINTS_ON: bool = true;
// F1: weight of the fleet-aggregate marginal-value correction in the step LP (0 = off).
const FLEET_CORRECTION: f64 = 0.05;
const MOVE_EVERY: usize = 8;
const DENSE_ROUNDS: usize = 3;
const CAP_ROUNDS: usize = 3;
// Rollout SOC-breakpoint stride on dense-size fleets (cheaper rollouts there).
const DENSE_ROLLOUT_STRIDE: usize = 16;
// Per-node table reuse across batteries with identical normalised parameters.
const TABLE_REUSE: bool = true;
// 5-point Gauss-Hermite rule for N(0,1): nodes 0, +-sqrt(5 -+ sqrt(10)).
const GH_Z: [f64; 5] = [0.0, 1.355626, -1.355626, 2.856970, -2.856970];
const GH_W: [f64; 5] = [0.533333, 0.222076, 0.222076, 0.011257, 0.011257];
// Pareto jump discretised by conditional means over these U-quantile bins.
const JUMP_BINS: [f64; 4] = [0.0, 0.9, 0.99, 1.0];
const PREMIUM_LEVELS: [f64; 3] = [0.324737, 1.073178, 2.062712];
const PREMIUM_WEIGHTS: [f64; 3] = [0.25, 0.2, 0.05];
const PREMIUM_MEAN: f64 = 7.978846;
const PREMIUM_MIN_PROB: f64 = 0.1;
fn premium_probs(ch: &Challenge, flows: &[PeriodFlows]) -> Vec<Vec<f64>> {
    let net = &ch.network;
    let mut out = vec![vec![0.0; net.num_nodes]; ch.num_steps];
    for t in 1..ch.num_steps {
        let f = &flows[t - 1].base;
        let none = &mut out[t];
        none.fill(1.0);
        for (l, &(u, v)) in net.lines.iter().enumerate() {
            let p = (f[l].abs() / (net.congestion_threshold * net.flow_limits[l])).powf(10.0).min(1.0);
            none[u] *= 1.0 - p;
            none[v] *= 1.0 - p;
        }
        for x in none { *x = 1.0 - *x; }
    }
    out
}

#[derive(Serialize, Deserialize)]
pub struct Hyperparameters {
    // 1 (default) full IID refinement. 2/3 use antithetic pricing and marginal wear with 3-4/2-3 rounds.
    #[serde(default = "default_variant")]
    pub variant: usize,
}
fn default_variant() -> usize { 1 }

pub fn solve_challenge(
    challenge: &Challenge,
    save_solution: &dyn Fn(&Solution) -> Result<()>,
    hyperparameters: &Option<Map<String, Value>>,
) -> Result<()> {
    let variant = hyperparameters.as_ref().and_then(|hp| hp.get("variant")).and_then(Value::as_u64)
        .filter(|v| (1..=3).contains(v)).unwrap_or(1) as usize;
    // Per-instance caches start empty, so results do not depend on run order.
    reset_caches();
    let mut planner = Planner::new(challenge);
    planner.net.variant = variant;
    let solution = challenge.grid_optimize(&|ch, state| planner.act(ch, state))?;
    save_solution(&solution)?;
    Ok(())
}

/// The full policy: forecast tables, then (at the first decision, when the initial
/// state is first seen) congestion-priced tables and the fleet correction.
/// No realised future real-time price is accessed.
pub struct Planner {
    values: Vec<f64>,
    net: Net,
    law: ShockLaw,
    refined: std::cell::RefCell<Option<Vec<f64>>>,
}

impl Planner {
    pub fn new(ch: &Challenge) -> Self {
        let net = Net::new(ch);
        let law = ShockLaw::new(ch);
        let values = compile_tables_shift(ch, &[], &law, &net, &[]);
        Planner { values, net, refined: std::cell::RefCell::new(None), law }
    }

    /// E4: roll the fleet forward on DA prices with the step LP from `state`, then
    /// rebuild the tables on congestion-adjusted prices (and the F1 aggregate).
    pub fn prepare(&self, ch: &Challenge, state: &State) {
        if !CONGESTION_TABLES || self.refined.borrow().is_some() { return; }
        // Damped fixed point: pi <- (pi + rollout prices on tables(pi)) / 2.
        let mut hints = vec![Vec::new(); ch.num_steps];
        let mut pi = congestion_prices(ch, state, &self.values, &self.net, &mut hints);
        let m = ch.batteries.len();
        let paired = self.net.variant > 1 && m <= 15;
        let rounds = if paired {
            // Spend another refinement when average congestion exceeds trading friction.
            let strong = pi.iter().map(|x| x.abs()).sum::<f64>() > TX * DT * pi.len() as f64;
            (if self.net.variant == 2 { 3 } else { 2 }) + strong as usize
        } else if (60..END_DRAIN_MIN_FLEET).contains(&m) { DENSE_ROUNDS } else if m >= END_DRAIN_MIN_FLEET { CAP_ROUNDS } else { CONGESTION_ROUNDS };
        let fixed = pi.iter().all(|&x| x == 0.0);
        for r in 1..rounds {
            if fixed && r + 1 < rounds { continue; }
            let updated = (!fixed).then(|| compile_tables_shift(ch, &pi, &self.law, &self.net, &self.values));
            let tk = updated.as_deref().unwrap_or(&self.values);
            let pk = if r + 1 == rounds && m <= 40 {
                // G6: two sigma-perturbed full-horizon rollouts (small fleets).
                let mut acc = vec![0.0; pi.len()];
                for sd in 1..=2u64 {
                    let pair = if paired { 2.0 * sd as f64 - 3.0 } else { 0.0 };
                    let q = congestion_prices_seeded(ch, state, tk, &self.net, &mut hints, sd, 0, pair);
                    for (a, b) in acc.iter_mut().zip(q.iter()) { *a += 0.5 * b; }
                }
                acc
            } else if r + 1 == rounds && m >= END_DRAIN_MIN_FLEET {
                // G19 run 8: RT sampled over the last 48 steps (multiday/capstone).
                congestion_prices_seeded(ch, state, tk, &self.net, &mut hints, 1, 48, 0.0)
            } else { congestion_prices(ch, state, tk, &self.net, &mut hints) };
            for (a, b) in pi.iter_mut().zip(pk.iter()) { let d = if (60..END_DRAIN_MIN_FLEET).contains(&m) { 0.8 } else { 0.5 }; *a = (1.0 - d) * *a + d * b; }
        }
        if DECISION_HINTS_ON { DECISION_HINTS.with(|d| *d.borrow_mut() = hints); }
        if FLEET_CORRECTION > 0.0 { AGG.with(|a| *a.borrow_mut() = Some(aggregate_table(ch, &pi, &self.law, &self.net))); }
        let v = if pi.iter().all(|&x| x == 0.0) { self.values.clone() } else { compile_tables_shift(ch, &pi, &self.law, &self.net, &self.values) };
        *self.refined.borrow_mut() = Some(v);
    }

    pub fn act(&self, ch: &Challenge, state: &State) -> Result<Vec<f64>> {
        self.prepare(ch, state);
        match self.refined.borrow().as_ref() {
            Some(v) => decide(ch, state, v, &self.net),
            None => decide(ch, state, &self.values, &self.net),
        }
    }

    /// The tables the decisions use (for diagnostics).
    pub fn tables(&self) -> Vec<f64> { self.refined.borrow().clone().unwrap_or_else(|| self.values.clone()) }
}

fn value_idx(bi: usize, t: usize, si: usize, horizon: usize) -> usize {
    (bi * (horizon + 1) + t) * S + si
}

fn interpolate(values: &[f64], bi: usize, t: usize, soc: f64, capacity: f64, horizon: usize) -> f64 {
    let low = capacity * 0.10;
    let high = capacity * 0.90;
    let w = ((soc.clamp(low, high) - low) / (high - low) * (S - 1) as f64)
        .clamp(0.0, (S - 1) as f64);
    let j = (w.floor() as usize).min(S - 2);
    let z = w - j as f64;
    let left = values[value_idx(bi, t, j, horizon)];
    let right = values[value_idx(bi, t, j + 1, horizon)];
    left * (1.0 - z) + right * z
}

fn next_soc(soc: f64, action: f64, eta_charge: f64, eta_discharge: f64) -> f64 {
    if action >= 0.0 { soc - DT * action / eta_discharge }
    else { soc - DT * action * eta_charge }
}

/// Candidate power grid size per fleet: small/mid fleets use the full K, large fleets 9.
fn k_eff(m: usize) -> usize { if m <= 20 { K } else if m <= K_FULL_MAX_M { 9 } else if m < END_DRAIN_MIN_FLEET { 7 } else { K_LARGE } }

fn action_at(k: usize, power_charge: f64, power_discharge: f64, kk: usize) -> f64 {
    -power_charge + k as f64 * (power_charge + power_discharge) / (kk - 1) as f64
}

fn pnl(action: f64, price: f64, cap: f64) -> f64 {
    let amp = action.abs();
    action * price * DT - TX * amp * DT - (amp * DT / cap).powi(2)
}

/// Price scenarios (multiplier of DA, weight) for the RT distribution.
fn price_scenarios(ch: &Challenge) -> Vec<(f64, f64)> {
    if !SDP { return vec![(1.0, 1.0)]; }
    let sigma = ch.market.params.volatility;
    let rho = ch.market.params.jump_probability;
    let alpha = ch.market.params.tail_index;
    let mut out: Vec<(f64, f64)> = GH_Z.iter().zip(GH_W.iter())
        .map(|(&z, &w)| (1.0 + sigma * z, (1.0 - rho) * w)).collect();
    // E[X | U in [a,b]] with X = (1-U)^(-1/alpha); preserves the jump mean for alpha > 1.
    let e = 1.0 - 1.0 / alpha;
    for win in JUMP_BINS.windows(2) {
        let (a, b) = (win[0], win[1]);
        let mean = ((1.0 - a).powf(e) - (1.0 - b).powf(e)) / (e * (b - a));
        out.push((1.0 + mean, rho * (b - a)));
    }
    out
}

/// Per battery and step: (charge, discharge) deliverability in [0,1].
/// F1: value table [t][S grid over lo..hi] of the fleet as one aggregate battery.
/// Capacity and power are summed; power is scaled by the fleet-wide corridor room
/// (the share of a full simultaneous fleet move the lines carry). Price is the
/// capacity-weighted DA minus congestion shift; the same RT scenarios as the tables.
/// Returns (table, lo, hi).
fn aggregate_table(ch: &Challenge, pi: &[f64], law: &ShockLaw, net: &Net) -> (Vec<f64>, f64, f64) {
    let h = ch.num_steps;
    let m = ch.batteries.len();
    let bats = &ch.batteries;
    let cap: f64 = bats.iter().map(|b| b.capacity_mwh).sum();
    let lo: f64 = bats.iter().map(|b| b.soc_min_mwh).sum();
    let hi: f64 = bats.iter().map(|b| b.soc_max_mwh).sum();
    let ec = bats.iter().map(|b| b.efficiency_charge * b.capacity_mwh).sum::<f64>() / cap;
    let ed = bats.iter().map(|b| b.efficiency_discharge * b.capacity_mwh).sum::<f64>() / cap;
    let (pc0, pd0): (f64, f64) = (bats.iter().map(|b| b.power_charge_mw).sum(), bats.iter().map(|b| b.power_discharge_mw).sum());
    let scen = price_scenarios(ch);
    let mut v = vec![0.0; (h + 1) * S];
    let grid = |si: usize| lo + (hi - lo) * si as f64 / (S - 1) as f64;
    if SALVAGE > 0.0 && m >= SALVAGE_MIN_FLEET {
        let w0 = h.saturating_sub(SALVAGE_STEPS);
        let tail = (w0..h).map(|t| bats.iter().map(|b| ch.market.day_ahead_prices[t][b.node] * b.capacity_mwh).sum::<f64>() / cap).sum::<f64>() / (h - w0).max(1) as f64;
        for si in 0..S { v[h * S + si] = SALVAGE * tail * (grid(si) - lo); }
    }
    let interp = |v: &[f64], t: usize, x: f64| -> f64 {
        let w = ((x.clamp(lo, hi) - lo) / (hi - lo) * (S - 1) as f64).clamp(0.0, (S - 1) as f64);
        let j = (w.floor() as usize).min(S - 2);
        let z = w - j as f64;
        v[t * S + j] * (1.0 - z) + v[t * S + j + 1] * z
    };
    // Interpolate public corridor forecasts between LP samples, including the final step.
    let mut moves = vec![(0.0, 0.0); h];
    let mut start = 0;
    for t in (0..h).filter(|&t| t % MOVE_EVERY == 0 || t + 1 == h) {
        let flow = &net.flows[t];
        moves[t] = if flow.live.is_empty() { (pd0, pc0) } else {
            (fleet_max_move(ch, &flow.base, 1.0), fleet_max_move(ch, &flow.base, -1.0))
        };
        for k in start + 1..t {
            let z = (k - start) as f64 / (t - start) as f64;
            moves[k] = ((1.0-z)*moves[start].0 + z*moves[t].0, (1.0-z)*moves[start].1 + z*moves[t].1);
        }
        start = t;
    }
    for t in (0..h).rev() {
        let (pd, pc) = moves[t];
        let (mut da, mut adj) = (0.0, 0.0);
        for (i, b) in bats.iter().enumerate() {
            let shift = if pi.is_empty() { 0.0 } else { pi[i * h + t] / DT };
            da += ch.market.day_ahead_prices[t][b.node] * b.capacity_mwh;
            adj += (shift - PREMIUM_MEAN * net.premium[t][b.node]) * b.capacity_mwh;
        }
        da /= cap;
        if law.step(&mut v[t*S..(t+2)*S], (hi-lo)/(S-1) as f64, cap, ec, ed, pc, pd, da, adj/cap, 0.0) { continue; }
        da -= adj / cap;
        for si in 0..S {
            let soc = grid(si);
            let mut cand: Vec<(f64, f64)> = Vec::with_capacity(K);
            let kk = k_eff(m);
            for k in 0..kk {
                let a = action_at(k, pc, pd, kk);
                let s2 = next_soc(soc, a, ec, ed);
                if s2 < lo - 1e-9 || s2 > hi + 1e-9 { continue; }
                cand.push((a, pnl(a, 0.0, cap) + interp(&v, t + 1, s2)));
            }
            let mut e = 0.0;
            for &(mult, w) in &scen {
                let price = da * mult;
                let best = cand.iter().map(|&(a, c)| a * price * DT + c).fold(f64::NEG_INFINITY, f64::max);
                e += w * if best.is_finite() { best } else { 0.0 };
            }
            v[t * S + si] = e;
        }
    }
    (v, lo, hi)
}

/// Max of sum_i u_i (dir = +1, discharge) or of -sum_i u_i (dir = -1, charge) over
/// power bounds and line limits, by constraint generation on the bounded tableau.
fn fleet_max_move(ch: &Challenge, base: &[f64], dir: f64) -> f64 {
    let m = ch.batteries.len();
    let limits = &ch.network.flow_limits;
    if base.iter().zip(limits).any(|(f, l)| f.abs() > l - 1e-7) { return 0.0; }
    let ub: Vec<f64> = ch.batteries.iter().map(|b| if dir > 0.0 { b.power_discharge_mw } else { b.power_charge_mw }).collect();
    let mut lp = Tableau::new(&vec![1.0; m], &ub, 2 * limits.len());
    let coef = |l: usize, i: usize| dir * ch.network.ptdf[l][ch.batteries[i].node];
    let mut added = vec![[false; 2]; limits.len()];
    for _ in 0..200 {
        let x = lp.x();
        let mut grew = false;
        for l in 0..limits.len() {
            let f = base[l] + (0..m).map(|i| coef(l, i) * x[i]).sum::<f64>();
            for (side, sg) in [(0usize, 1.0_f64), (1, -1.0)] {
                if sg * f > limits[l] - 1e-7 + 1e-9 && !added[l][side] {
                    added[l][side] = true; grew = true;
                    let a: Vec<f64> = (0..m).map(|i| sg * coef(l, i)).collect();
                    lp.add_row(&a, limits[l] - 1e-7 - sg * base[l]);
                }
            }
        }
        if !grew { return x.iter().sum(); }
        if !lp.dual() || !lp.primal() { return 0.0; }
    }
    0.0
}

thread_local! {
    // F1: (aggregate table, lo, hi) once the congestion prices are final.
    static AGG: std::cell::RefCell<Option<(Vec<f64>, f64, f64)>> = std::cell::RefCell::new(None);
}

fn deliverability_compute(ch: &Challenge, flows: &[PeriodFlows]) -> Vec<(f64, f64)> {
    let h = ch.num_steps;
    let m = ch.batteries.len();
    if DELIVER_FLOOR >= 1.0 && END_DRAIN_FLOOR >= 1.0 { return vec![(1.0, 1.0); m * h]; }
    let ptdf = &ch.network.ptdf;
    let limits = &ch.network.flow_limits;
    let lcount = limits.len();
    // Flow change if the whole fleet discharges (charges) at full power.
    let mut d_dis = vec![0.0; lcount];
    let mut d_chg = vec![0.0; lcount];
    for l in 0..lcount {
        for b in &ch.batteries {
            d_dis[l] += ptdf[l][b.node] * b.power_discharge_mw;
            d_chg[l] -= ptdf[l][b.node] * b.power_charge_mw;
        }
    }
    let room = |f: f64, d: f64, lim: f64| -> f64 {
        if d.abs() < 1e-9 { 1.0 }
        else if d > 0.0 { ((lim - f) / d).clamp(0.0, 1.0) }
        else { ((lim + f) / -d).clamp(0.0, 1.0) }
    };
    let mut out = vec![(1.0, 1.0); m * h];
    let reaches: Vec<f64> = ch.batteries.iter().map(|b| (0..lcount).map(|l| ptdf[l][b.node].abs()).fold(0.0, f64::max)).collect();
    for t in 0..h {
        let base = &flows[t].base;
        let th_dis: Vec<f64> = (0..lcount).map(|l| room(base[l], d_dis[l], limits[l])).collect();
        let th_chg: Vec<f64> = (0..lcount).map(|l| room(base[l], d_chg[l], limits[l])).collect();
        for (bi, b) in ch.batteries.iter().enumerate() {
            let reach = reaches[bi];
            let (mut tc, mut td) = (1.0_f64, 1.0_f64);
            for l in 0..lcount {
                if ptdf[l][b.node].abs() < 0.1 * reach { continue; }
                tc = tc.min(th_chg[l]);
                td = td.min(th_dis[l]);
            }
            out[bi * h + t] = (tc, td);
        }
    }
    out
}

// Energy Talos v3 extension of dispatch_moment: tabulate E[(sigma*Z + jump - x)+] once.
struct ShockLaw { sigma: f64, rho: f64, alpha: f64, mean: f64, scale: f64, calls: Box<[f64; 4097]> }
impl ShockLaw {
    fn new(ch: &Challenge) -> Self {
        let p = &ch.market.params;
        let (sigma, rho, alpha) = (p.volatility, p.jump_probability, p.tail_index);
        let scale = 1024.0 / (1.0 + 8.0 * sigma);
        let mut s = Self { sigma, rho, alpha, mean: rho*alpha/(alpha-1.0), scale, calls: Box::new([0.0; 4097]) };
        for i in 0..=4096 {
            let x = (i as f64 - 1024.0) / scale;
            let z = x.abs() / sigma.max(1e-15);
            let t = 1.0 / (1.0 + 0.2316419*z);
            let r = t*(0.319381530+t*(-0.356563782+t*(1.781477937+t*(-1.821255978+t*1.330274429))));
            let g = (-x).max(0.0) + sigma*0.3989422804014327*(-0.5*z*z).exp()*(1.0-z*r).max(0.0);
            let c = (1.0-rho)*g + rho*s.jump(x);
            s.calls[i] = c;
        }
        s
    }
    // Integrate the Pareto tail analytically conditional on each Gaussian quadrature node.
    fn jump(&self, x: f64) -> f64 {
        let a = self.alpha - 1.0;
        if x + 2.856970*self.sigma <= 1.0 { return 1.0-x+1.0/a; }
        GH_Z.iter().zip(GH_W).map(|(&z,w)| {
            let u = x - self.sigma*z;
            w * if u <= 1.0 { 1.0-u+1.0/a } else { u.powf(-a)/a }
        }).sum::<f64>() / GH_W.iter().sum::<f64>()
    }
    #[inline(always)]
    fn call(&self, x: f64) -> f64 {
        let k = 1024.0 + x*self.scale;
        if k <= 0.0 { return self.mean-x; }
        if k >= 4096.0 { return self.rho*self.jump(x); }
        let i = (k as u32).min(4095);
        let j = i as usize;
        let c = self.calls[j];
        c + (k-i as f64)*(self.calls[j+1]-c)
    }
    // Concavity orders the marginal trades. Sum their option values with exact segment wear.
    fn step(&self, row: &mut [f64], ds: f64, cap: f64, ec: f64, ed: f64,
            pc: f64, pd: f64, da: f64, shift: f64, pp: f64) -> bool {
        let (now, v) = row.split_at_mut(S);
        if (v[S-1]-v[S-2])*(1.0/ed-ec) < -2.0*TX*ds
            || v.windows(3).any(|a| a[0]+a[2] > 2.0*a[1]+1e-8) { return false; }
        now.copy_from_slice(v);
        let inv = if da.abs() > 1e-12 { da.recip() } else { 0.0 };
        let shift = if pp <= PREMIUM_MIN_PROB { shift-PREMIUM_MEAN*pp } else { shift };
        for (sell, unit, limit) in [(true, ds*ed, pd*DT), (false, ds/ec, pc*DT)] {
            let (sign, norm) = (if sell { 1.0 } else { -1.0 }, unit.recip());
            let gain = |x: f64| {
                if inv == 0.0 { return (-sign*x).max(0.0); }
                let u = x*inv;
                let c = self.call(u);
                da.abs() * if sell == (da > 0.0) { c } else { (c+u-self.mean).max(0.0) }
            };
            // Each continuation slope is reused across all reachable trade depths.
            let slopes: [f64; S-1] = std::array::from_fn(|j| (v[j+1]-v[j])*norm);
            let weights = PREMIUM_WEIGHTS.map(|w| pp*w);
            for d in 0..S-1 {
                let used = d as f64*unit;
                let width = (limit-used).min(unit);
                if width <= 0.0 { break; }
                let offset = shift-da + sign*(TX+(2.0*used+width)/(cap*cap));
                let (src, dst) = if sell { (&slopes[..S-1-d], &mut now[d+1..]) }
                    else { (&slopes[d..], &mut now[..S-1-d]) };
                if pp > PREMIUM_MIN_PROB {
                    for (y, &a) in dst.iter_mut().zip(src) {
                        let x = a + offset;
                        let mut g = gain(x)*(1.0-0.5*pp);
                        for k in 0..3 { g += weights[k]*gain(x-20.0*PREMIUM_LEVELS[k]); }
                        *y += width*g;
                    }
                } else if inv == 0.0 {
                    for (y, &a) in dst.iter_mut().zip(src) { *y += width*(-sign*(a+offset)).max(0.0); }
                } else if sell == (da > 0.0) {
                    for (y, &a) in dst.iter_mut().zip(src) {
                        *y += width*(da.abs()*self.call((a+offset)*inv));
                    }
                } else {
                    for (y, &a) in dst.iter_mut().zip(src) {
                        let u = (a+offset)*inv;
                        *y += width*(da.abs()*(self.call(u)+u-self.mean).max(0.0));
                    }
                }
            }
        }
        true
    }
}

/// Congestion price ($ per MW of injection, per step) for each battery and step
/// along a rollout that uses DA prices as the RT forecast.
/// `hints[t]` carries each step's positive-dual line sides from one rollout round to the next.
fn congestion_prices(ch: &Challenge, st0: &State, values: &[f64], net: &Net, hints: &mut [Vec<(usize, usize)>]) -> Vec<f64> {
    congestion_prices_seeded(ch, st0, values, net, hints, 0, 0, 0.0)
}

/// Deterministic standard normal from (seed, t, k) (splitmix64 + Box-Muller).
fn hash_normal(seed: u64, t: usize, k: usize) -> f64 {
    let mix = |mut z: u64| { z = z.wrapping_add(0x9E3779B97F4A7C15); z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9); z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB); z ^ (z >> 31) };
    let a = mix(seed.wrapping_mul(0x100000001B3) ^ ((t as u64) << 20) ^ k as u64);
    let b = mix(a);
    let u1 = ((a >> 11) as f64 + 0.5) / (1u64 << 53) as f64;
    let u2 = ((b >> 11) as f64) / (1u64 << 53) as f64;
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}
fn hash_uniform(seed: u64, t: usize, k: usize) -> f64 { 1.0 / (1.0 + (-1.702 * hash_normal(seed, t, k)).exp()) }

/// seed 0: rollout on DA. seed > 0 with tail 0: iid sigma noise over the whole horizon (G6).
/// seed > 0 with tail L: RT-model sample (common factor, noise, jumps) over the last L steps only.
fn congestion_prices_seeded(ch: &Challenge, st0: &State, values: &[f64], net: &Net, hints: &mut [Vec<(usize, usize)>], seed: u64, tail: usize, pair: f64) -> Vec<f64> {
    let h = ch.num_steps;
    let m = ch.batteries.len();
    let mut pi = vec![0.0; m * h];
    let mut st = st0.clone();
    for t in st0.time_step..h {
        let hint: &[(usize, usize)] = if ROLLOUT_HINTS { &hints[t] } else { &[] };
        let stride = if m >= 60 { DENSE_ROLLOUT_STRIDE } else { ROLLOUT_GRID_STRIDE };
        let (mut u, p, tight) = lp_step_duals(ch, &st, values, net, stride, hint)
            .unwrap_or_else(|| (vec![0.0; m], vec![0.0; m], Vec::new()));
        hints[t] = tight;
        for i in 0..m { pi[i * h + t] = p[i]; }
        if t + 1 >= h { break; }
        if net.variant > 1 && m <= 15 {
            // Auxiliary rollouts need only SOC, power bounds and battery-node prices.
            let j = t + 1;
            st.time_step = j;
            st.exogenous_injections.copy_from_slice(&ch.exogenous_injections[j]);
            let common = if pair == 0.0 { 0.0 } else { 0.836660 * hash_normal(1, j, usize::MAX >> 1) };
            for (i, b) in ch.batteries.iter().enumerate() {
                let s = next_soc(st.socs[i], u[i], b.efficiency_charge, b.efficiency_discharge)
                    .clamp(b.soc_min_mwh, b.soc_max_mwh);
                st.socs[i] = s;
                st.action_bounds[i] = (
                    -b.power_charge_mw.min((b.soc_max_mwh-s)/(DT*b.efficiency_charge)),
                    b.power_discharge_mw.min((s-b.soc_min_mwh)*b.efficiency_discharge/DT)
                );
                let k = b.node;
                let da = ch.market.day_ahead_prices[j][k];
                let mut price = da + PREMIUM_MEAN * net.premium[j][k];
                if pair != 0.0 {
                    let z = common + 0.547723 * hash_normal(1, j, k);
                    price += da * (pair*ch.market.params.volatility*z).max(-0.95);
                }
                st.rt_prices[k] = price;
            }
            continue;
        }
        let mut next = ch.market.day_ahead_prices[t + 1].clone();
        for (k, x) in next.iter_mut().enumerate() { *x += PREMIUM_MEAN * net.premium[t+1][k]; }
        if seed > 0 {
            let p = &ch.market.params;
            if tail == 0 {
                for (k, x) in next.iter_mut().enumerate() { *x *= (1.0 + p.volatility * hash_normal(seed, t + 1, k)).max(0.05); }
            } else if t + 1 + tail >= h {
                let zc = hash_normal(seed, t + 1, usize::MAX >> 1);
                for (k, x) in next.iter_mut().enumerate() {
                    let da = *x;
                    *x = da * (1.0 + p.volatility * (0.836660 * zc + 0.547723 * hash_normal(seed, t + 1, k))).max(0.05);
                    if hash_uniform(seed ^ 0xA5A5, t + 1, k) < p.jump_probability {
                        *x += da * (1.0 - hash_uniform(seed ^ 0x5A5A, t + 1, k).min(0.999)).powf(-1.0 / p.tail_index);
                    }
                }
            }
        }
        let mut ok = false;
        for _ in 0..4 {
            if let Ok(s2) = ch.take_step(&st, &u, NextRTPrices::Override(next.clone())) { st = s2; ok = true; break; }
            for x in &mut u { *x *= 0.999; }
        }
        if !ok {
            match ch.take_step(&st, &vec![0.0; m], NextRTPrices::Override(next)) { Ok(s2) => st = s2, Err(_) => break }
        }
    }
    // Single-step duals jump between LP vertices; smooth each battery's series.
    let w = CONGESTION_SMOOTH as isize;
    let mut out = vec![0.0; m * h];
    for i in 0..m {
        for t in 0..h as isize {
            let (a, b) = ((t - w).max(0), (t + w).min(h as isize - 1));
            out[i * h + t as usize] = (a..=b).map(|k| pi[i * h + k as usize]).sum::<f64>() / (b - a + 1) as f64;
        }
    }
    out
}

fn compile_tables_shift(ch: &Challenge, pi: &[f64], law: &ShockLaw, net: &Net, initial: &[f64]) -> Vec<f64> {
    let h = ch.num_steps;
    let m = ch.batteries.len();
    let scen = price_scenarios(ch);
    let deliver = &net.deliver;
    let mut values = vec![0.0; m * (h + 1) * S];
    let mut acts = [0.0_f64; K];
    let mut cont = [0.0_f64; K];
    let mut tr = vec![(0.0_f64, 0.0_f64, 0usize, 0.0_f64); S * K];
    let mut tr_n = [0usize; S];
    // Per (SOC, candidate) transition: action, friction, V-grid cell and weight.
    // They depend on t only through (pc, pd), so they are rebuilt only when those change.
    let (mut qp, mut qw): (Vec<f64>, Vec<f64>) = (Vec::with_capacity(64), Vec::with_capacity(64));
    // Batteries at one node with the same power/capacity ratios and efficiencies see the
    // same prices, deliverability and congestion shift: reuse the first one's table scaled
    // by capacity (exact except the small quadratic friction term).
    let q = |x: f64| (x * 1e6).round() as i64;
    let class = |b: &Battery| (b.node, q(b.power_charge_mw / b.capacity_mwh), q(b.power_discharge_mw / b.capacity_mwh), q(b.efficiency_charge), q(b.efficiency_discharge), q(b.soc_min_mwh / b.capacity_mwh), q(b.soc_max_mwh / b.capacity_mwh));
    let reps: Vec<usize> = (0..m).map(|i| if TABLE_REUSE { (0..i).find(|&j| class(&ch.batteries[j]) == class(&ch.batteries[i])).unwrap_or(i) } else { i }).collect();
    for (bi, battery) in ch.batteries.iter().enumerate() {
        if reps[bi] != bi && (pi.is_empty() || (0..h).all(|t| pi[bi * h + t] == pi[reps[bi] * h + t])) {
            let r = reps[bi];
            let ratio = battery.capacity_mwh / ch.batteries[r].capacity_mwh;
            for t in 0..=h { for si in 0..S { values[value_idx(bi, t, si, h)] = ratio * values[value_idx(r, t, si, h)]; } }
            continue;
        }
        // Backward recursion is identical beyond the last nonzero shift.
        let stop = if pi.is_empty() || reps[bi] != bi { h } else {
            pi[bi*h..(bi+1)*h].iter().rposition(|&x| x != 0.0).map_or(0, |t| t+1)
        };
        if stop < h {
            let a = value_idx(bi, stop, 0, h);
            let b = value_idx(bi, h, 0, h) + S;
            values[a..b].copy_from_slice(&initial[a..b]);
            if stop == 0 { continue; }
        }
        let cap = battery.capacity_mwh;
        let lo = battery.soc_min_mwh;
        let hi = battery.soc_max_mwh;
        let (glo, ghi) = (cap * 0.10, cap * 0.90);
        let mut key = (f64::NAN, f64::NAN);
        let cached = m >= 60 || m <= 15;
        let (ec, ed) = (battery.efficiency_charge, battery.efficiency_discharge);
        let gstep = (hi - lo) / (S - 1) as f64;
        let (mut land_c, mut land_cp, mut land_d, mut land_dp) = ([0.0f64; S], [0.0f64; S], [0.0f64; S], [0.0f64; S]);
        for d in 1..S {
            land_c[d] = -(d as f64 * gstep) / (DT * ec);
            land_cp[d] = pnl(land_c[d], 0.0, cap);
            land_d[d] = d as f64 * gstep * ed / DT;
            land_dp[d] = pnl(land_d[d], 0.0, cap);
        }
        if SALVAGE > 0.0 && m >= SALVAGE_MIN_FLEET {
            let w0 = h.saturating_sub(SALVAGE_STEPS);
            let tail = (w0..h).map(|t| ch.market.day_ahead_prices[t][battery.node]).sum::<f64>() / (h - w0).max(1) as f64;
            for si in 0..S {
                let soc = glo + (ghi - glo) * si as f64 / (S - 1) as f64;
                values[value_idx(bi, h, si, h)] = SALVAGE * tail * (soc - lo).max(0.0);
            }
        }
        for t in (0..stop).rev() {
            let da = ch.market.day_ahead_prices[t][battery.node];
            let shift = if pi.is_empty() { 0.0 } else { pi[bi * h + t] / DT };
            let (tc, td) = deliver[bi * h + t];
            // Only the end-of-horizon drain is scaled by deliverability: there the whole
            // fleet sells at once through the binding lines and energy is stranded.
            let floor = if m >= END_DRAIN_MIN_FLEET && t + END_DRAIN_STEPS >= h { END_DRAIN_FLOOR } else if m >= END_DRAIN_MIN_FLEET { DELIVER_FLOOR_CAP } else if m <= 40 { DELIVER_FLOOR_MID } else { DELIVER_FLOOR };
            let pc = battery.power_charge_mw * (floor + (1.0 - floor) * tc);
            let pd = battery.power_discharge_mw * (floor + (1.0 - floor) * td);
            let off = value_idx(bi, t, 0, h);
            let pp = net.premium[t][battery.node];
            if m <= 15 && law.step(&mut values[off..off+2*S], gstep, cap, ec, ed, pc, pd, da, shift, pp) { continue; }
            if cached && (pc, pd) != key {
                key = (pc, pd);
                let cell = |x: f64| -> (usize, f64) {
                    let w = ((x.clamp(glo, ghi) - glo) / (ghi - glo) * (S - 1) as f64).clamp(0.0, (S - 1) as f64);
                    let j = (w.floor() as usize).min(S - 2);
                    (j, w - j as f64)
                };
                let node = |g: usize| -> (usize, f64) { if g == S - 1 { (S - 2, 1.0) } else { (g, 0.0) } };
                for si in 0..S {
                    let soc = lo + gstep * si as f64;
                    let smax = (soc + pc * DT * ec).min(hi);
                    let smin = (soc - pd * DT / ed).max(lo);
                    let row = &mut tr[si * K..(si + 1) * K];
                    let mut n = 0usize;
                    if smax > soc + 1e-12 { let a = -(smax - soc) / (DT * ec); let (j, z) = cell(smax); row[n] = (a, pnl(a, 0.0, cap), j, z); n += 1; }
                    let up = (((smax - lo) / gstep).ceil() as usize).min(S - 1);
                    for g in (si + 1..=up).rev() {
                        if lo + gstep * (g as f64) < smax - 1e-12 && n < K - 1 { let (j, z) = node(g); row[n] = (land_c[g - si], land_cp[g - si], j, z); n += 1; }
                    }
                    let (j, z) = node(si);
                    row[n] = (0.0, 0.0, j, z);
                    n += 1;
                    let dn = (((smin - lo) / gstep).floor().max(0.0)) as usize;
                    for g in (dn..si).rev() {
                        if lo + gstep * (g as f64) > smin + 1e-12 && n < K - 1 { let (j, z) = node(g); row[n] = (land_d[si - g], land_dp[si - g], j, z); n += 1; }
                    }
                    if smin < soc - 1e-12 && n < K { let a = (soc - smin) * ed / DT; let (j, z) = cell(smin); row[n] = (a, pnl(a, 0.0, cap), j, z); n += 1; }
                    tr_n[si] = n;
                }
            }
            qp.clear();
            qw.clear();
            for &(mult, w) in &scen {
                let price = da * mult - shift;
                if pp > PREMIUM_MIN_PROB {
                    qp.push(price);
                    qw.push(w * (1.0 - 0.5 * pp));
                    for (&z, &wz) in PREMIUM_LEVELS.iter().zip(PREMIUM_WEIGHTS.iter()) { qp.push(price + 20.0 * z); qw.push(w * pp * wz); }
                } else { qp.push(price); qw.push(w); }
            }
            // Order the price nodes once. The maximizing charge/discharge rate
            // is nondecreasing in price on the upper envelope of affine payoffs.
            let mut order: Vec<usize> = (0..qp.len()).collect();
            order.sort_unstable_by(|&a,&b| qp[a].total_cmp(&qp[b]));
            // Prefix moments let each winning affine action price a whole interval.
            let prices:Vec<f64>=order.iter().map(|&i|qp[i]).collect();
            let mut mass=vec![0.0;prices.len()+1];
            let mut moment=vec![0.0;prices.len()+1];
            for (j,&i) in order.iter().enumerate(){
                mass[j+1]=mass[j]+qw[i];moment[j+1]=moment[j]+qw[i]*qp[i];
            }
            let next = value_idx(bi, t + 1, 0, h);
            let vn: [f64;S] = values[next..next + S].try_into().unwrap();
            for si in 0..S {
                // Price-independent part of each candidate: friction + continuation.
                let n = if cached {
                    let n = tr_n[si];
                    for ((ak, ck), &(a, p, j, z)) in acts.iter_mut().zip(cont.iter_mut()).zip(&tr[si * K..si * K + n]) {
                        *ak = a;
                        *ck = p + (vn[j] * (1.0 - z) + vn[j + 1] * z);
                    }
                    n
                } else {
                    let soc = lo + gstep * si as f64;
                    let smax = (soc + pc * DT * ec).min(hi);
                    let smin = (soc - pd * DT / ed).max(lo);
                    let at = |x: f64| -> f64 {
                        let w = ((x.clamp(glo, ghi) - glo) / (ghi - glo) * (S - 1) as f64).clamp(0.0, (S - 1) as f64);
                        let j = (w.floor() as usize).min(S - 2);
                        let z = w - j as f64;
                        vn[j] * (1.0 - z) + vn[j + 1] * z
                    };
                    let mut n = 0usize;
                    if smax > soc + 1e-12 { let a = -(smax - soc) / (DT * ec); acts[n] = a; cont[n] = pnl(a, 0.0, cap) + at(smax); n += 1; }
                    let up = (((smax - lo) / gstep).ceil() as usize).min(S - 1);
                    for g in (si + 1..=up).rev() {
                        if lo + gstep * (g as f64) < smax - 1e-12 && n < K - 1 { acts[n] = land_c[g - si]; cont[n] = land_cp[g - si] + vn[g]; n += 1; }
                    }
                    acts[n] = 0.0;
                    cont[n] = vn[si];
                    n += 1;
                    let dn = (((smin - lo) / gstep).floor().max(0.0)) as usize;
                    for g in (dn..si).rev() {
                        if lo + gstep * (g as f64) > smin + 1e-12 && n < K - 1 { acts[n] = land_d[si - g]; cont[n] = land_dp[si - g] + vn[g]; n += 1; }
                    }
                    if smin < soc - 1e-12 && n < K { let a = (soc - smin) * ed / DT; acts[n] = a; cont[n] = pnl(a, 0.0, cap) + at(smin); n += 1; }
                    n
                };
                // RT is observed before acting, so the max sits inside the expectation.
                let mut hull = [0usize; K];
                let mut used = 0usize;
                for j in 0..n {
                    // actions are generated from maximum charge through idle to discharge.
                    while used >= 2 {
                        let l=hull[used-2]; let r=hull[used-1];
                        if (cont[l]-cont[r])*(acts[j]-acts[r]) <
                           (cont[r]-cont[j])*(acts[r]-acts[l]) {break;}
                        used-=1;
                    }
                    hull[used]=j;used+=1;
                }
                let mut start=0;
                let mut expected=0.0;
                for g in 0..used{
                    let j=hull[g];
                    let end=if g+1==used{prices.len()}else{
                        let k=hull[g+1];
                        let switch=(cont[j]-cont[k])/((acts[k]-acts[j])*DT);
                        start+prices[start..].partition_point(|&x|x<switch)
                    };
                    expected+=cont[j]*(mass[end]-mass[start])+acts[j]*DT*(moment[end]-moment[start]);
                    start=end;
                    if start==prices.len(){break;}
                }
                values[value_idx(bi, t, si, h)] = expected;
            }
        }
    }
    values
}

fn choose_requests(ch: &Challenge, state: &State, values: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let m = ch.batteries.len();
    let t = state.time_step;
    let h = ch.num_steps;
    let mut target = vec![0.0; m];
    let mut benefit = vec![0.0; m];
    for (bi, battery) in ch.batteries.iter().enumerate() {
        let cap = battery.capacity_mwh;
        let soc = state.socs[bi];
        let price = state.rt_prices[battery.node];
        let (alo, ahi) = state.action_bounds[bi];
        let baseline = interpolate(values, bi, t + 1, soc, cap, h);
        let mut best = f64::NEG_INFINITY;
        let mut best_action = 0.0;
        let kk = k_eff(m);
        for k in 0..kk {
            let a = action_at(k, battery.power_charge_mw, battery.power_discharge_mw, kk);
            if a < alo - 1e-9 || a > ahi + 1e-9 { continue; }
            let s2 = next_soc(soc, a, battery.efficiency_charge, battery.efficiency_discharge);
            let q = pnl(a, price, cap) + interpolate(values, bi, t + 1, s2, cap, h);
            if q > best { best = q; best_action = a; }
        }
        if best.is_finite() {
            target[bi] = best_action.clamp(alo, ahi);
            benefit[bi] = (best - baseline).max(0.0);
        }
    }
    (target, benefit)
}


fn greedy(a: &[f64], b: &[f64], base: &[f64], limits: &[f64], order: &[usize]) -> Vec<f64> {
    let m = b.len();
    let lcount = limits.len();
    let mut x = vec![0.0; m];
    let mut flow = base.to_vec();
    for &i in order {
        if b[i] <= 0.0 { continue; }
        let mut room: f64 = 1.0;
        for l in 0..lcount {
            let direction = a[l * m + i];
            if direction > EPS {
                room = room.min((limits[l] - flow[l]) / direction);
            } else if direction < -EPS {
                room = room.min((-limits[l] - flow[l]) / direction);
            }
        }
        let frac = room.clamp(0.0, 1.0) * 0.999999999;
        if frac > 0.0 {
            x[i] = frac;
            for l in 0..lcount { flow[l] += a[l * m + i] * frac; }
        }
    }
    x
}
fn merit(a: &[f64], b: &[f64], base: &[f64], limits: &[f64], amps: &[f64]) -> Vec<f64> {
    let score: Vec<f64> = b.iter().zip(amps.iter()).map(|(&v, &amp)| v / amp.max(1e-9)).collect();
    greedy(a, b, base, limits, &descending_order(&score))
}


#[derive(Clone)]
struct PeriodFlows {
    base: Vec<f64>,
    live: Vec<usize>,
}

/// Public network forecasts shared by the DP, auxiliary rollouts and decision LPs.
struct Net {
    pm: Vec<f64>,
    flows: Vec<PeriodFlows>,
    premium: Vec<Vec<f64>>,
    deliver: Vec<(f64, f64)>,
    grid: Vec<[f64; S]>,
    variant: usize,
}

impl Net {
    fn new(ch: &Challenge) -> Self {
        let m = ch.batteries.len();
        let lcount = ch.network.flow_limits.len();
        let mut pm = vec![0.0; lcount * m];
        let mut radius = vec![0.0; lcount];
        for l in 0..lcount {
            for (i, b) in ch.batteries.iter().enumerate() {
                let p = ch.network.ptdf[l][b.node];
                pm[l*m+i] = p;
                radius[l] += p.abs()*b.power_charge_mw.max(b.power_discharge_mw);
            }
        }
        // Triangle inequality certifies excluded lines for every bounded fleet action.
        let flows: Vec<_> = (0..ch.num_steps).map(|t| {
            let base = ch.network.compute_flows(&ch.exogenous_injections[t]);
            let live = (0..lcount).filter(|&l| base[l].abs()+radius[l]+1e-6 >= ch.network.flow_limits[l]).collect();
            PeriodFlows { base, live }
        }).collect();
        let premium = premium_probs(ch, &flows);
        let deliver = deliverability_compute(ch, &flows);
        let grid = ch.batteries.iter().map(|b| {
            let (lo, hi) = (b.capacity_mwh*0.10, b.capacity_mwh*0.90);
            std::array::from_fn(|k| lo+(hi-lo)*k as f64/(S-1) as f64)
        }).collect();
        Net { pm, flows, premium, deliver, grid, variant: 1 }
    }

    fn current(&self, ch: &Challenge, st: &State) -> std::borrow::Cow<'_, PeriodFlows> {
        if st.exogenous_injections[..] == ch.exogenous_injections[st.time_step][..] {
            std::borrow::Cow::Borrowed(&self.flows[st.time_step])
        } else {
            std::borrow::Cow::Owned(PeriodFlows {
                base: ch.network.compute_flows(&st.exogenous_injections),
                live: (0..ch.network.flow_limits.len()).collect(),
            })
        }
    }

    fn fits(&self, ch: &Challenge, flow: &PeriodFlows, u: &[f64]) -> bool {
        let m = u.len();
        flow.live.iter().all(|&l| {
            let row = &self.pm[l*m..(l+1)*m];
            let f = flow.base[l] + row.iter().zip(u).map(|(a,b)| a*b).sum::<f64>();
            f.abs() <= ch.network.flow_limits[l] - 1e-7 + 1e-9
        })
    }
}

/// Exact step LP: per-battery segment variables over V's SOC grid (degradation,
/// <= ~$1, dropped), |line flow| <= limit. Returns the LP action, or None when
/// the zero action is already infeasible.
fn lp_step(ch: &Challenge, st: &State, values: &[f64], net: &Net) -> Option<Vec<f64>> {
    let hint = DECISION_HINTS.with(|d| d.borrow().get(st.time_step).cloned().unwrap_or_default());
    let stride = if ch.batteries.len() >= END_DRAIN_MIN_FLEET { CAP_MAIN_STRIDE } else if ch.batteries.len() >= 60 { DENSE_MAIN_STRIDE } else if ch.batteries.len() > 15 { MID_MAIN_STRIDE } else { MAIN_GRID_STRIDE };
    lp_step_duals(ch, st, values, net, stride, &hint).map(|(u, _, _)| u)
}

thread_local! {
    // Positive-dual line sides per step from the last congestion rollout: seeds the
    // decision LP at the same step (valid rows, so the optimum is unchanged).
    static DECISION_HINTS: std::cell::RefCell<Vec<Vec<(usize, usize)>>> = std::cell::RefCell::new(Vec::new());
}

/// lp_step plus each battery's congestion price: sum over generated line sides of
/// dual x signed PTDF ($ per MW of injection this step).
/// `hint`: line sides (line, side 0 = +, 1 = -) to add before generation starts; valid
/// rows, so the optimum is unchanged. Also returns the sides with a positive dual.
fn lp_step_duals(ch: &Challenge, st: &State, values: &[f64], net: &Net, stride: usize, hint: &[(usize, usize)])
    -> Option<(Vec<f64>, Vec<f64>, Vec<(usize, usize)>)> {
    let m = ch.batteries.len();
    let t = st.time_step;
    let h = ch.num_steps;
    let lcount = ch.network.flow_limits.len();
    let flow = net.current(ch, st);
    let base = &flow.base;
    if flow.live.iter().any(|&l| base[l].abs() > ch.network.flow_limits[l] - 1e-7) { return None; }
    let reserve = if flow.live.is_empty() { 0 } else { m*(2+(S-1)/stride) };
    let (mut c, mut ub, mut owner) = (Vec::with_capacity(reserve), Vec::with_capacity(reserve), Vec::with_capacity(reserve));
    let mut free = vec![0.0_f64; m];
    // F1: common correction delta = aggregate marginal value at the fleet SOC minus
    // the capacity-weighted mean of the batteries' own marginal values.
    let delta = AGG.with(|a| a.borrow().as_ref().map(|(av, alo, ahi)| {
        let tot: f64 = st.socs.iter().sum();
        let span = (ahi - alo) / (S - 1) as f64;
        // Compare equal fleet fill fractions so local SOC dispersion stays in the individual tables.
        let x = ((tot-*alo)/span).clamp(0.0, (S-1) as f64);
        let gap = |j: usize| av[(t+1)*S+j] - (0..m).map(|i| values[value_idx(i,t+1,j,h)]).sum::<f64>();
        let slope = |k: usize| {
            let (l,r) = (k.saturating_sub(1), (k+1).min(S-1));
            (gap(r)-gap(l)) / ((r-l) as f64*span)
        };
        let j = (x as usize).min(S-2);
        FLEET_CORRECTION * ((j as f64+1.0-x)*slope(j) + (x-j as f64)*slope(j+1))
    })).unwrap_or(0.0);
    // Stream the segments in their original order and accumulate the box optimum.
    for (i, b) in ch.batteries.iter().enumerate() {
        let cap = b.capacity_mwh;
        let (lo, hi) = st.action_bounds[i];
        let s0 = st.socs[i];
        let p = st.rt_prices[b.node];
        let grid = &net.grid[i];
        let v = |x: f64| interpolate(values, i, t + 1, x, cap, h);
        let v0 = v(s0);
        let wear = if net.variant > 1 && stride == MAIN_GRID_STRIDE { (DT/cap).powi(2) } else { 0.0 };
        for (dir, amax) in [(1.0_f64, hi.max(0.0)), (-1.0_f64, (-lo).max(0.0))] {
            if amax <= 1e-9 { continue; }
            let send = next_soc(s0, dir * amax, b.efficiency_charge, b.efficiency_discharge);
            let (mut prev, mut vp, mut sent) = (s0, v0, 0.0);
            let mut segment = |end: f64| {
                let ve = v(end);
                let ds = (end-prev).abs();
                if ds >= 1e-12 {
                    let mw = if dir > 0.0 { ds*b.efficiency_discharge/DT } else { ds/(DT*b.efficiency_charge) };
                    let gain = dir*p*DT - TX*DT + (ve-vp+delta*(end-prev))/mw - wear*(2.0*sent+mw);
                    if gain > 0.0 { free[i] += dir*mw; }
                    if !flow.live.is_empty() {
                        c.push(gain);
                        ub.push(mw);
                        owner.push((i,dir));
                    }
                    sent += mw;
                }
                prev = end;
                vp = ve;
            };
            if dir < 0.0 {
                for &g in grid.iter().step_by(stride) {
                    if g >= send { break; }
                    if g > s0 { segment(g); }
                }
            } else {
                for &g in grid.iter().step_by(stride).rev() {
                    if g <= send { break; }
                    if g < s0 { segment(g); }
                }
            }
            segment(send);
        }
    }
    // A feasible box optimum certifies zero congestion duals without a tableau.
    if net.fits(ch, &flow, &free) {
        for (x, &(lo,hi)) in free.iter_mut().zip(st.action_bounds.iter()) { *x = x.clamp(lo,hi); }
        return Some((free, vec![0.0; m], Vec::new()));
    }
    let n = c.len();
    let mut lp = Tableau::new(&c, &ub, 2 * flow.live.len() + hint.len());
    let mut added = vec![[false; 2]; lcount];
    let mut meta: Vec<(usize, f64)> = Vec::new();
    for &(l, side) in hint {
        if l >= lcount || added[l][side] { continue; }
        let sg = if side == 0 { 1.0 } else { -1.0 };
        let row = &net.pm[l * m..(l + 1) * m];
        added[l][side] = true;
        meta.push((l, sg));
        let a: Vec<f64> = owner.iter().map(|&(i, d)| sg * d * row[i]).collect();
        lp.add_row(&a, ch.network.flow_limits[l] - 1e-7 - sg * base[l]);
    }
    if !hint.is_empty() && (!lp.dual() || !lp.primal()) { return None; }
    let mut x = lp.x();
    let mut converged = false;
    for _round in 0..200 {
        let mut over: Vec<(f64, usize, usize)> = Vec::new();
        // Collapse segments to per-battery actions once; each line is then an m-term dot.
        let mut ub_act = vec![0.0; m];
        for k in 0..n { ub_act[owner[k].0] += owner[k].1 * x[k]; }
        for &l in &flow.live {
            let lim = ch.network.flow_limits[l] - 1e-7;
            let row = &net.pm[l * m..(l + 1) * m];
            let f = base[l] + row.iter().zip(&ub_act).map(|(r, u)| r * u).sum::<f64>();
            for (side, sg) in [(0usize, 1.0_f64), (1, -1.0)] {
                if sg * f > lim + 1e-9 && !added[l][side] { over.push(((sg * f - lim) / lim, l, side)); }
            }
        }
        if over.is_empty() { converged = true; break; }
        super::sort_overloads(&mut over);
        for &(_, l, side) in over.iter().take(LP_ROWS_PER_ROUND) {
            let sg = if side == 0 { 1.0 } else { -1.0 };
            let row = &net.pm[l * m..(l + 1) * m];
            added[l][side] = true;
            meta.push((l, sg));
            let a: Vec<f64> = owner.iter().map(|&(i, d)| sg * d * row[i]).collect();
            lp.add_row(&a, ch.network.flow_limits[l] - 1e-7 - sg * base[l]);
        }
        if !lp.dual() || !lp.primal() { return None; }
        x = lp.x();
    }
    let y = lp.duals();
    if !converged { return None; }
    let mut u = vec![0.0; m];
    for k in 0..n { u[owner[k].0] += owner[k].1 * x[k]; }
    for i in 0..m { u[i] = u[i].clamp(st.action_bounds[i].0, st.action_bounds[i].1); }
    let mut pi = vec![0.0; m];
    let mut tight = Vec::new();
    for (r, &(l, sg)) in meta.iter().enumerate() {
        if y[r] <= 0.0 { continue; }
        tight.push((l, if sg > 0.0 { 0 } else { 1 }));
        let row = &net.pm[l * m..(l + 1) * m];
        for i in 0..m { pi[i] += y[r] * sg * row[i]; }
    }
    Some((u, pi, tight))
}

fn endgame_lp(ch: &Challenge, st: &State, net: &Net) -> Option<Vec<f64>> {
    let m = ch.batteries.len();
    let t0 = st.time_step;
    let h = ch.num_steps;
    let len = h - t0;
    let lcount = ch.network.flow_limits.len();
    let current = net.current(ch, st);
    let flows: Vec<_> = std::iter::once(&*current).chain(net.flows[t0+1..h].iter()).collect();
    for f in &flows {
        if f.live.iter().any(|&l| f.base[l].abs() > ch.network.flow_limits[l] - 1e-7) { return None; }
    }
    if len == 1 {
        // Cash-only optimum, including quadratic wear in the paired variants.
        let u: Vec<f64> = ch.batteries.iter().enumerate().map(|(i,b)| {
            let p = st.rt_prices[b.node];
            let (lo,hi) = st.action_bounds[i];
            if net.variant == 1 {
                if p > TX { hi.max(0.0) } else if p < -TX { lo.min(0.0) } else { 0.0 }
            } else {
                (p.signum()*(p.abs()-TX).max(0.0)*b.capacity_mwh.powi(2)/(2.0*DT)).clamp(lo,hi)
            }
        }).collect();
        if net.fits(ch, &current, &u) { return Some(u); }
    }
    let scen = price_scenarios(ch);
    let mean_mult: f64 = scen.iter().map(|&(x, w)| x * w).sum::<f64>()
        / scen.iter().map(|&(_, w)| w).sum::<f64>();
    // var index: ((k * m) + i) * 2 + {0: discharge, 1: charge}
    let n = len * m * 2;
    let (mut c, mut ub) = (vec![0.0; n], vec![0.0; n]);
    for k in 0..len {
        for (i, b) in ch.batteries.iter().enumerate() {
            let p = if k == 0 { st.rt_prices[b.node] } else { ch.market.day_ahead_prices[t0 + k][b.node] * mean_mult + PREMIUM_MEAN * net.premium[t0+k][b.node] };
            let j = (k * m + i) * 2;
            c[j] = p * DT - TX * DT;
            c[j + 1] = -p * DT - TX * DT;
            if k == 0 { ub[j] = st.action_bounds[i].1.max(0.0); ub[j + 1] = (-st.action_bounds[i].0).max(0.0); }
            else { ub[j] = b.power_discharge_mw; ub[j + 1] = b.power_charge_mw; }
        }
    }
    // Candidate rows: (kind, battery or line, step, side).
    let soc_rows = m * len * 2;
    let mut lp = RevLP::new(&c, &ub, soc_rows + 2 * lcount * len);
    // Added rows: flags per (kind, battery/line, step, side) plus insertion order (deterministic).
    let mut flag_soc = vec![[false; 2]; m * len];
    let mut flag_line = vec![[false; 2]; lcount * len];
    let mut added_list: Vec<(u8, usize, usize, usize)> = Vec::new();
    let mut insert = |kind: u8, a_: usize, k: usize, side: usize, fs: &mut Vec<[bool; 2]>, fl: &mut Vec<[bool; 2]>| -> bool {
        let f = if kind == 0 { &mut fs[a_ * len + k][side] } else { &mut fl[a_ * len + k][side] };
        if *f { return false; }
        *f = true; added_list.push((kind, a_, k, side)); true
    };
    let mk = |kind: u8, a_: usize, k: usize, side: usize| -> (Vec<f64>, f64) {
        let mut a = vec![0.0; n];
        let sg = if side == 0 { 1.0 } else { -1.0 };
        let rhs;
        if kind == 0 {
            let (i, b) = (a_, &ch.batteries[a_]);
            for kk in 0..=k {
                let j = (kk * m + i) * 2;
                a[j] = -sg * DT / b.efficiency_discharge;
                a[j + 1] = sg * DT * b.efficiency_charge;
            }
            rhs = if side == 0 { b.soc_max_mwh - st.socs[i] } else { st.socs[i] - b.soc_min_mwh };
        } else {
            let l = a_;
            let row = &net.pm[l * m..(l + 1) * m];
            for i in 0..m { let j = (k * m + i) * 2; a[j] = sg * row[i]; a[j + 1] = -sg * row[i]; }
            rhs = ch.network.flow_limits[l] - 1e-7 - sg * flows[k].base[l];
        }
        (a, rhs.max(0.0))
    };
    // Seed with the rows the previous step's endgame added (absolute steps); they are
    // valid constraints of this problem too, so the optimum is unchanged.
    if ENDGAME_HINTS {
        let prev = EG_ROWS.with(|r| r.borrow().clone());
        let mut any = false;
        for (kind, a_, abs, side) in prev {
            if abs < t0 || abs >= h { continue; }
            let k = abs - t0;
            if insert(kind, a_, k, side, &mut flag_soc, &mut flag_line) { let (a, r) = mk(kind, a_, k, side); lp.add_row(&a, r); any = true; }
        }
        if any && (!lp.dual() || !lp.primal()) { return None; }
    }
    for _round in 0..400 {
        let x = lp.x();
        let mut over: Vec<(f64, u8, usize, usize, usize)> = Vec::new();
        // SOC after step k (k = 0..len-1) for each battery.
        for (i, b) in ch.batteries.iter().enumerate() {
            let mut s = st.socs[i];
            for k in 0..len {
                let j = (k * m + i) * 2;
                s += (b.efficiency_charge * x[j + 1] - x[j] / b.efficiency_discharge) * DT;
                if s > b.soc_max_mwh + 1e-7 && !flag_soc[i * len + k][0] { over.push(((s - b.soc_max_mwh) / b.capacity_mwh, 0, i, k, 0)); }
                if s < b.soc_min_mwh - 1e-7 && !flag_soc[i * len + k][1] { over.push(((b.soc_min_mwh - s) / b.capacity_mwh, 0, i, k, 1)); }
            }
        }
        for k in 0..len {
            for &l in &flows[k].live {
                let row = &net.pm[l * m..(l + 1) * m];
                let mut f = flows[k].base[l];
                for i in 0..m { let j = (k * m + i) * 2; f += row[i] * (x[j] - x[j + 1]); }
                let lim = ch.network.flow_limits[l] - 1e-7;
                for (side, sg) in [(0usize, 1.0_f64), (1, -1.0)] {
                    if sg * f > lim + 1e-9 && !flag_line[l * len + k][side] { over.push(((sg * f - lim) / lim, 1, l, k, side)); }
                }
            }
        }
        if over.is_empty() {
            if ENDGAME_HINTS {
                // Seed the next step with the rows binding here only (slack nonbasic or at zero).
                let keep: Vec<(u8, usize, usize, usize)> = added_list.iter().enumerate()
                    .filter(|&(r, _)| { let p = lp.pos[lp.n + r]; p == usize::MAX || lp.beta[p] <= 1e-7 })
                    .map(|(_, &(kind, a_, k, side))| (kind, a_, k + t0, side)).collect();
                EG_ROWS.with(|r| *r.borrow_mut() = keep);
            }
            let mut u = vec![0.0; m];
            for i in 0..m { u[i] = (x[2 * i] - x[2 * i + 1]).clamp(st.action_bounds[i].0, st.action_bounds[i].1); }
            return Some(u);
        }
        super::sort_endgame_overloads(&mut over);
        for &(_, kind, a_, k, side) in over.iter().take(LP_ROWS_PER_ROUND) {
            insert(kind, a_, k, side, &mut flag_soc, &mut flag_line);
            let (a, r) = mk(kind, a_, k, side);
            lp.add_row(&a, r);
        }
        if !lp.dual() || !lp.primal() { return None; }
    }
    None
}

thread_local! {
    // Endgame rows (kind, battery/line, absolute step, side) from the previous step.
    static EG_ROWS: std::cell::RefCell<Vec<(u8, usize, usize, usize)>> = std::cell::RefCell::new(Vec::new());
}

fn decide(ch: &Challenge, state: &State, values: &[f64], net: &Net) -> Result<Vec<f64>> {
    // Exact step LP, or the multi-step endgame LP over the last steps. The merit
    // allocator below is the fallback when no LP answer exists (base flows already
    // at a limit) or the LP action stays infeasible after scaling back.
    let m0 = ch.batteries.len();
    let egs = if m0 <= 20 { 6 } else if m0 <= ENDGAME_MAX_M { ENDGAME_STEPS } else { ENDGAME_STEPS_LARGE };
    let eg = if egs > 0 && state.time_step + egs >= ch.num_steps { endgame_lp(ch, state, net) } else { None };
    let lp = if eg.is_some() { eg } else { lp_step(ch, state, values, net) };
    let limits = &ch.network.flow_limits;
    let within = |act: &[f64]| -> bool {
        let flows = ch.network.compute_flows(&ch.compute_total_injections(state, act));
        flows.iter().zip(limits.iter()).all(|(&f, &lim)| f.abs() <= lim + 1e-9)
    };
    if let Some(u) = &lp {
        let mut action = u.clone();
        for _ in 0..4 {
            if within(&action) { return Ok(action); }
            for v in &mut action { *v *= 0.999; }
        }
    }
    FALLBACK_STEPS.with(|c| c.set(c.get() + 1));
    // Merit allocator: each battery requests its one-step Bellman action; requests are
    // granted in order of value per MW until a line binds.
    let (target, benefit) = choose_requests(ch, state, values);
    let m = target.len();
    let lcount = limits.len();
    let base = ch.network.compute_flows(&state.exogenous_injections);
    let amps: Vec<f64> = target.iter().map(|u| u.abs()).collect();
    let mut a = vec![0.0; lcount * m];
    for l in 0..lcount {
        for i in 0..m { a[l * m + i] = ch.network.ptdf[l][ch.batteries[i].node] * target[i]; }
    }
    let x = merit(&a, &benefit, &base, limits, &amps);
    let greedy_action: Vec<f64> = target.iter().zip(x.iter()).map(|(&u, &f)| u * f).collect();
    let eval_act = |act: &[f64]| -> f64 {
        let mut total = 0.0_f64;
        for (i, battery) in ch.batteries.iter().enumerate() {
            let soc = state.socs[i];
            let price = state.rt_prices[battery.node];
            let cap = battery.capacity_mwh;
            let s2 = next_soc(soc, act[i], battery.efficiency_charge, battery.efficiency_discharge);
            total += pnl(act[i], price, cap) + interpolate(values, i, state.time_step + 1, s2, cap, ch.num_steps);
        }
        total
    };
    let mut action = greedy_action;
    if let Some(u) = &lp { if eval_act(u) > eval_act(&action) { action = u.clone(); } }
    for _ in 0..4 {
        if within(&action) { return Ok(action); }
        for u in &mut action { *u *= 0.999; }
    }
    Ok(vec![0.0; m])
}

thread_local! {
    // Decision steps that used the merit fallback (diagnostics only).
    pub static FALLBACK_STEPS: std::cell::Cell<usize> = std::cell::Cell::new(0);
}

/// Clear every per-instance thread-local cache.
fn reset_caches() {
    AGG.with(|a| *a.borrow_mut() = None);
    DECISION_HINTS.with(|d| d.borrow_mut().clear());
    EG_ROWS.with(|r| r.borrow_mut().clear());
    FALLBACK_STEPS.with(|c| c.set(0));
}
