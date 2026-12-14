// Derived from lineplus, © 2026 Iain Jackson. See README.md for upstream credits.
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
const LP_ROWS_PER_ROUND: usize = 4;
const ENDGAME_ROWS_PER_ROUND: usize = 8;
// E4: rebuild the tables once on DA prices net of per-battery congestion prices
// (step-LP line duals x PTDF along a DA-price rollout).
const CONGESTION_TABLES: bool = true;
// Half-width (steps) of the moving average applied to the congestion prices.
const CONGESTION_SMOOTH: usize = 4;
/// Congested-size fleets (16 to 20 batteries): dual smoothing window and number of perturbed rollouts averaged in the last round.
const CONG_SMOOTH_SMALL: usize = 1;
const CONG_SEEDS_SMALL: u64 = 4;
fn is_congested_size(m: usize) -> bool { (16..=20).contains(&m) }
/// Receding-horizon repricing (lineplus): once, at mid-horizon, the congestion prices of the remaining steps are
/// re-estimated from the actual fleet state and the tables are recompiled for them. Per fleet size:
/// (fixed-point rounds, perturbed rollouts per round, blend weight of the new prices).
fn refresh_params(m: usize) -> (usize, u64, f64) {
    if m <= 20 { (2, 4, 0.5) } else if m <= 40 { (1, 4, 0.5) } else { (2, 1, 0.5) }
}
fn refresh_size(m: usize) -> bool { (16..=80).contains(&m) }
const CONGESTION_ROUNDS: usize = 4;
// Rollout step LPs use every ROLLOUT_GRID_STRIDE-th SOC breakpoint of V (coarser, cheaper).
const ROLLOUT_GRID_STRIDE: usize = 8;
// The decision step LP uses every MAIN_GRID_STRIDE-th SOC breakpoint of V.
const MAIN_GRID_STRIDE: usize = 1;
const CAP_MAIN_STRIDE: usize = 8;
const DENSE_MAIN_STRIDE: usize = 2;
const MID_MAIN_STRIDE: usize = 2;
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
thread_local! {
    static K_COARSE: std::cell::Cell<Option<usize>> = std::cell::Cell::new(None);
}
// 5-point Gauss-Hermite rule for N(0,1): nodes 0, +-sqrt(5 -+ sqrt(10)).
const GH_Z: [f64; 5] = [0.0, 1.355626, -1.355626, 2.856970, -2.856970];
const GH_W: [f64; 5] = [0.533333, 0.222076, 0.222076, 0.011257, 0.011257];
// Pareto jump discretised by conditional means over these U-quantile bins.
const JUMP_BINS: [f64; 4] = [0.0, 0.9, 0.99, 1.0];
const PREMIUM_LEVELS: [f64; 3] = [0.324737, 1.073178, 2.062712];
const PREMIUM_WEIGHTS: [f64; 3] = [0.25, 0.2, 0.05];
const PREMIUM_MEAN: f64 = 7.978846;
const PREMIUM_MIN_PROB: f64 = 0.1;
thread_local! {
    /// First time step the table recompilation covers (0 except during a refresh).
    static T_MIN: std::cell::Cell<usize> = std::cell::Cell::new(0);
}

thread_local! {
    static PREMIUM_PROB: std::cell::RefCell<(usize, Vec<f64>)> = std::cell::RefCell::new((0, Vec::new()));
}

fn premium_init(ch: &Challenge, base: &[Vec<f64>]) {
    let net = &ch.network;
    let (h, n) = (ch.num_steps, net.num_nodes);
    let mut out = vec![0.0; h * n];
    for t in 1..h {
        let f = &base[t-1];
        let none = &mut out[t*n..(t+1)*n];
        none.fill(1.0);
        for (l, &(u, v)) in net.lines.iter().enumerate() {
            let p = (f[l].abs() / (net.congestion_threshold * net.flow_limits[l])).powf(10.0).min(1.0);
            none[u] *= 1.0 - p;
            none[v] *= 1.0 - p;
        }
        for x in none { *x = 1.0 - *x; }
    }
    PREMIUM_PROB.with(|p| *p.borrow_mut() = (n, out));
}

fn premium_prob(t: usize, node: usize) -> f64 {
    PREMIUM_PROB.with(|p| { let p = p.borrow(); p.1.get(t * p.0 + node).copied().unwrap_or(0.0) })
}

#[derive(Serialize, Deserialize)]
pub struct Hyperparameters {
    // No hyperparameters: the operating point is fixed by the constants above.
}

pub fn solve_challenge(
    challenge: &Challenge,
    save_solution: &dyn Fn(&Solution) -> Result<()>,
    hyperparameters: &Option<Map<String, Value>>,
) -> Result<()> {
    let _ = hyperparameters;
    // Per-instance caches start empty, so results do not depend on run order.
    reset_caches();
    let planner = Planner::new(challenge);
    let solution = challenge.grid_optimize(&|ch, state| planner.act(ch, state))?;
    save_solution(&solution)?;
    Ok(())
}

/// The full policy: forecast tables, then (at the first decision, when the initial
/// state is first seen) congestion-priced tables and the fleet correction.
/// No realised future real-time price is accessed.
pub struct Planner {
    values: Vec<f64>,
    stages: Moves,
    net: Net,
    refined: std::cell::RefCell<Option<Vec<f64>>>,
    pi_cur: std::cell::RefCell<Vec<f64>>,
}

impl Planner {
    pub fn new(ch: &Challenge) -> Self {
        let net = Net::new(ch);
        let stages = Moves::new(ch, &net.base);
        let values = compile_tables_shift(ch, &[], &stages);
        Planner { values, stages, net, refined: std::cell::RefCell::new(None), pi_cur: std::cell::RefCell::new(Vec::new()) }
    }

    /// E4: roll the fleet forward on DA prices with the step LP from `state`, then
    /// rebuild the tables on congestion-adjusted prices (and the F1 aggregate).
    pub fn prepare(&self, ch: &Challenge, state: &State) {
        if !CONGESTION_TABLES || self.refined.borrow().is_some() { return; }
        // Damped fixed point: pi <- (pi + rollout prices on tables(pi)) / 2.
        let mut hints = vec![Vec::new(); ch.num_steps];
        let mut pi = congestion_prices(ch, state, &self.values, &self.net, &mut hints);
        // Dense-size fleets (60 <= m < 100) dominate seconds: one round fewer there.
        let m = ch.batteries.len();
        let rounds = if (60..END_DRAIN_MIN_FLEET).contains(&m) { DENSE_ROUNDS } else if m >= END_DRAIN_MIN_FLEET { CAP_ROUNDS } else if m <= 15 { 2 } else { CONGESTION_ROUNDS };
        for r in 1..rounds {
            let tk = compile_tables_shift(ch, &pi, &self.stages);
            let pk = if r + 1 == rounds && m <= 40 {
                // G6: two sigma-perturbed full-horizon rollouts (small fleets).
                let mut acc = vec![0.0; pi.len()];
                let ns: u64 = if is_congested_size(m) { CONG_SEEDS_SMALL } else { 2 };
                for sd in 1..=ns {
                    let q = congestion_prices_seeded(ch, state, &tk, &self.net, &mut hints, sd, 0);
                    for (a, b) in acc.iter_mut().zip(q.iter()) { *a += b / ns as f64; }
                }
                acc
            } else if r + 1 == rounds && m >= END_DRAIN_MIN_FLEET {
                // G19 run 8: RT sampled over the last 48 steps (multiday/capstone).
                congestion_prices_seeded(ch, state, &tk, &self.net, &mut hints, 1, 48)
            } else { congestion_prices(ch, state, &tk, &self.net, &mut hints) };
            for (a, b) in pi.iter_mut().zip(pk.iter()) { let d = if (60..END_DRAIN_MIN_FLEET).contains(&m) { 0.8 } else { 0.5 }; *a = (1.0 - d) * *a + d * b; }
        }
        if DECISION_HINTS_ON { DECISION_HINTS.with(|d| *d.borrow_mut() = hints); }
        if FLEET_CORRECTION > 0.0 { AGG.with(|a| *a.borrow_mut() = Some(aggregate_table(ch, &pi, &self.net))); }
        *self.refined.borrow_mut() = Some(compile_tables_shift(ch, &pi, &self.stages));
        *self.pi_cur.borrow_mut() = pi;
    }

    /// Receding-horizon repricing, once at t = h/2: from the actual state, re-run the perturbed congestion rollouts
    /// on the current tables, blend the new prices into the remaining steps and recompile the tables for them.
    /// A second round repeats this on the recompiled tables (a damped fixed point started from the actual state).
    fn refresh(&self, ch: &Challenge, state: &State) {
        let t = state.time_step;
        let (h, m) = (ch.num_steps, ch.batteries.len());
        if !refresh_size(m) || t == 0 || t != h / 2 || t + 8 >= h { return; }
        let (rounds, seeds, w) = refresh_params(m);
        let mut hints = DECISION_HINTS.with(|d| d.take());
        if hints.len() < h { hints.resize(h, Vec::new()); }
        let mut cur = match self.refined.take() { Some(v) => v, None => return };
        let mut pi = self.pi_cur.take();
        for round in 0..rounds {
            let mut newp = vec![0.0; m * h];
            for sd in 1..=seeds {
                let q = congestion_prices_seeded(ch, state, &cur, &self.net, &mut hints, 100 + sd + 10 * round as u64, 0);
                for (a, b) in newp.iter_mut().zip(q.iter()) { *a += b / seeds as f64; }
            }
            for i in 0..m { for k in t..h { let o = i * h + k; pi[o] = (1.0 - w) * pi[o] + w * newp[o]; } }
            T_MIN.with(|c| c.set(t));
            cur = compile_tables_shift(ch, &pi, &self.stages);
            T_MIN.with(|c| c.set(0));
        }
        if DECISION_HINTS_ON { DECISION_HINTS.with(|d| *d.borrow_mut() = hints); }
        *self.pi_cur.borrow_mut() = pi;
        *self.refined.borrow_mut() = Some(cur);
    }

    pub fn act(&self, ch: &Challenge, state: &State) -> Result<Vec<f64>> {
        self.prepare(ch, state);
        self.refresh(ch, state);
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

#[inline(always)]
fn interpolate(values: &[f64], bi: usize, t: usize, soc: f64, capacity: f64, horizon: usize) -> f64 {
    let ix = value_idx(bi,t,0,horizon);
    sample(&values[ix..ix+S],soc,capacity).0
}

#[inline(always)]
fn sample(v: &[f64], soc: f64, capacity: f64) -> (f64,usize) {
    let low = 0.10*capacity;
    let high = 0.90*capacity;
    let w = (soc-low)/(high-low)*N as f64;
    let w = if w<0.0 {0.0} else if w>N as f64 { N as f64 } else { w };
    let j = (w as u32 as usize).min(N-1);
    let z = w - j as f64;
    (v[j]*(1.0-z)+v[j+1]*z,j)
}

#[inline(always)]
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
fn aggregate_table(ch: &Challenge, pi: &[f64], net: &Net) -> (Vec<f64>, f64, f64) {
    let h = ch.num_steps;
    let m = ch.batteries.len();
    let bats = &ch.batteries;
    let cap: f64 = bats.iter().map(|b| b.capacity_mwh).sum();
    let lo: f64 = bats.iter().map(|b| b.soc_min_mwh).sum();
    let hi: f64 = bats.iter().map(|b| b.soc_max_mwh).sum();
    let ec = bats.iter().map(|b| b.efficiency_charge * b.capacity_mwh).sum::<f64>() / cap;
    let ed = bats.iter().map(|b| b.efficiency_discharge * b.capacity_mwh).sum::<f64>() / cap;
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
        let j = (w as u32 as usize).min(S - 2);
        let z = w - j as f64;
        v[t * S + j] * (1.0 - z) + v[t * S + j + 1] * z
    };
    // Largest fleet net discharge / charge the lines carry, every MOVE_EVERY steps
    // (exogenous flows change slowly), held in between.
    let mut moves = vec![(0.0, 0.0); h];
    let mut workspace = net.work.borrow_mut();
    for t in 0..h {
        moves[t] = if t % MOVE_EVERY == 0 {
            (fleet_max_move(ch, net, t, 1.0, &mut workspace), fleet_max_move(ch, net, t, -1.0, &mut workspace))
        } else { moves[t - 1] };
    }
    for t in (0..h).rev() {
        let (pd, pc) = moves[t];
        let mut da = 0.0;
        for (i, b) in bats.iter().enumerate() {
            let shift = if pi.is_empty() { 0.0 } else { pi[i * h + t] / DT };
            da += (ch.market.day_ahead_prices[t][b.node] - shift + PREMIUM_MEAN * premium_prob(t, b.node)) * b.capacity_mwh;
        }
        da /= cap;
        let prices: [f64; 8] = std::array::from_fn(|j| da*scen[j].0);
        let kk = k_eff(m);
        let mut powers = [0.0; K];
        let mut fees = [0.0; K];
        for k in 0..kk {
            powers[k] = action_at(k,pc,pd,kk);
            fees[k] = pnl(powers[k],0.0,cap);
        }
        for si in 0..S {
            let soc = grid(si);
            let mut best = [f64::NEG_INFINITY; 8];
            for k in 0..kk {
                let a = powers[k];
                let s2 = next_soc(soc, a, ec, ed);
                if s2 < lo - 1e-9 || s2 > hi + 1e-9 { continue; }
                let cont = fees[k] + interp(&v, t+1, s2);
                for j in 0..8 {
                    let val = a * prices[j] * DT + cont;
                    best[j] = if val>best[j] { val } else { best[j] };
                }
            }
            let mut e = 0.0;
            for j in 0..8 { if best[j].is_finite() { e += scen[j].1*best[j]; } }
            v[t*S+si] = e;
        }
    }
    (v, lo, hi)
}

/// Max of sum_i u_i (dir = +1, discharge) or of -sum_i u_i (dir = -1, charge) over
/// power bounds and line limits, by constraint generation on the bounded tableau.
fn fleet_max_move(ch: &Challenge, net: &Net, t: usize, dir: f64, work: &mut StepWork) -> f64 {
    let m = ch.batteries.len();
    let base = &net.base[t];
    let limits = &ch.network.flow_limits;
    if !net.base_ok[t] { return 0.0; }
    let StepWork { lp,added,x,.. } = work;
    lp.clear();
    lp.d.resize(m,1.0);
    lp.ubt.extend(ch.batteries.iter().map(|b| if dir > 0.0 { b.power_discharge_mw } else { b.power_charge_mw }));
    lp.init();
    added.clear();
    added.resize(limits.len(),[false;2]);
    for _ in 0..200 {
        lp.read_x(x);
        let mut grew = false;
        for (tile,ids) in net.tiles.chunks_exact(m).zip(net.active.chunks(8)) {
            let mut flow = [0.0;8];
            for (col,&power) in tile.iter().zip(x.iter()) {
                for j in 0..8 { flow[j] += col[j]*power; }
            }
            for (j,&l) in ids.iter().enumerate() {
                let f = base[l] + dir*flow[j];
                if f.abs() > limits[l]-1e-7+1e-9 {
                    let side = (f<0.0) as usize;
                    if added[l][side] { continue; }
                    added[l][side] = true;
                    grew = true;
                    let sg = if side==0 {1.0} else {-1.0};
                    let a = net.pm[l*m..(l+1)*m].iter().map(|&v| sg*dir*v);
                    lp.add_row(x, a, limits[l]-1e-7-sg*base[l]);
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

thread_local! {
    // (num_steps, fleet size, total capacity) -> deliverability; one instance per thread.
    static DELIVER_CACHE: std::cell::RefCell<Option<((usize, usize, u64), std::rc::Rc<Vec<(f64, f64)>>)>> = std::cell::RefCell::new(None);
}

fn deliverability_compute(ch: &Challenge, flows: &[Vec<f64>]) -> Vec<(f64, f64)> {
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
    let mut cols = Vec::with_capacity(m);
    for (i,b) in ch.batteries.iter().enumerate() {
        let cutoff = 0.1*reaches[i];
        cols.push((0..lcount).filter(|&l| ptdf[l][b.node].abs() >= cutoff).collect::<Vec<_>>());
    }
    let mut th = vec![(1.0,1.0); lcount];
    for (t,base) in flows.iter().take(h).enumerate() {
        for l in 0..lcount {
            th[l] = (room(base[l],d_chg[l],limits[l]),room(base[l],d_dis[l],limits[l]));
        }
        for (bi,lines) in cols.iter().enumerate() {
            let (mut tc,mut td) = (1.0_f64,1.0_f64);
            for &l in lines {
                let (c,d) = th[l];
                if c < tc { tc=c; }
                if d < td { td=d; }
            }
            out[bi*h+t] = (tc,td);
        }
    }
    out
}


/// Congestion price ($ per MW of injection, per step) for each battery and step
/// along a rollout that uses DA prices as the RT forecast.
/// `hints[t]` carries each step's positive-dual line sides from one rollout round to the next.
fn congestion_prices(ch: &Challenge, st0: &State, values: &[f64], net: &Net, hints: &mut [Vec<(usize, usize)>]) -> Vec<f64> {
    congestion_prices_seeded(ch, st0, values, net, hints, 0, 0)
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
fn congestion_prices_seeded(ch: &Challenge, st0: &State, values: &[f64], net: &Net, hints: &mut [Vec<(usize, usize)>], seed: u64, tail: usize) -> Vec<f64> {
    let h = ch.num_steps;
    let m = ch.batteries.len();
    let mut pi = vec![0.0; m * h];
    let mut st = st0.clone();
    for t in st0.time_step..h {
        let hint: &[(usize, usize)] = if ROLLOUT_HINTS { &hints[t] } else { &[] };
        let stride = if m >= 60 { DENSE_ROLLOUT_STRIDE } else { ROLLOUT_GRID_STRIDE };
        let (u, p, tight) = lp_step_duals(ch, &st, values, net, stride, hint, true)
            .unwrap_or_else(|| (vec![0.0; m], vec![0.0; m], Vec::new()));
        hints[t] = tight;
        for i in 0..m { pi[i * h + t] = p[i]; }
        if t + 1 >= h { break; }
        st.rt_prices.clone_from(&net.forecasts[t+1]);
        let next = &mut st.rt_prices;
        if seed > 0 {
            let p = &ch.market.params;
            if tail == 0 {
                for &k in &net.nodes { next[k] *= (1.0 + p.volatility * hash_normal(seed, t + 1, k)).max(0.05); }
            } else if t + 1 + tail >= h {
                let zc = hash_normal(seed, t + 1, usize::MAX >> 1);
                for &k in &net.nodes {
                    let x = &mut next[k];
                    let da = *x;
                    *x = da * (1.0 + p.volatility * (0.836660 * zc + 0.547723 * hash_normal(seed, t + 1, k))).max(0.05);
                    if hash_uniform(seed ^ 0xA5A5, t + 1, k) < p.jump_probability {
                        *x += da * (1.0 - hash_uniform(seed ^ 0x5A5A, t + 1, k).min(0.999)).powf(-1.0 / p.tail_index);
                    }
                }
            }
        }
        // The price rollout only consumes SOC, bounds and prices. Flows are
        // already checked in the LP, and exogenous flows cached by time.
        st.time_step = t + 1;
        for (i, b) in ch.batteries.iter().enumerate() {
            let soc = b.apply_action_to_soc(u[i], st.socs[i]);
            st.socs[i] = soc;
            let charge = (b.soc_max_mwh - soc).max(0.0) / (b.efficiency_charge * DT);
            let discharge = (soc - b.soc_min_mwh).max(0.0) * b.efficiency_discharge / DT;
            st.action_bounds[i] = (-charge.min(b.power_charge_mw), discharge.min(b.power_discharge_mw));
        }
    }
    // Single-step duals jump between LP vertices; smooth each battery's series.
    let w = (if is_congested_size(m) { CONG_SMOOTH_SMALL } else { CONGESTION_SMOOTH }) as isize;
    let mut out = vec![0.0; m * h];
    for i in 0..m {
        for t in st0.time_step as isize..h as isize {
            let (a, b) = ((t - w).max(0), (t + w).min(h as isize - 1));
            out[i * h + t as usize] = (a..=b).map(|k| pi[i * h + k as usize]).sum::<f64>() / (b - a + 1) as f64;
        }
    }
    out
}

// Store the two full-power SOC displacements in units of grid cells.
// No per-SOC arcs are needed, even with time-dependent derating.
const N: usize = S-1;
#[derive(Copy,Clone)]
struct MovesAt { c: usize, d: usize, fc: f64, fd: f64 }
struct Moves(Vec<MovesAt>);

impl Moves {
    fn new(ch: &Challenge, flows: &[Vec<f64>]) -> Self {
        let h = ch.num_steps;
        let m = ch.batteries.len();
        let derate = m <= 40 || m >= END_DRAIN_MIN_FLEET;
        let deliver = if derate { deliverability_compute(ch,flows) } else { Vec::new() };
        let mut moves = Vec::with_capacity(m*h);
        for (bi,b) in ch.batteries.iter().enumerate() {
            let step = (b.soc_max_mwh - b.soc_min_mwh) / N as f64;
            let c = b.power_charge_mw * DT * b.efficiency_charge / step;
            let d = b.power_discharge_mw * DT / (step * b.efficiency_discharge);
            for t in 0..h {
                let (tc,td) = if derate { deliver[bi*h+t] } else { (1.0,1.0) };
                let floor = if m >= END_DRAIN_MIN_FLEET && t + END_DRAIN_STEPS >= h { END_DRAIN_FLOOR }
                    else if m >= END_DRAIN_MIN_FLEET { DELIVER_FLOOR_CAP }
                    else if m <= 40 { DELIVER_FLOOR_MID } else { DELIVER_FLOOR };
                let x = (c * (floor + (1.0-floor)*tc)).min(N as f64);
                let y = (d * (floor + (1.0-floor)*td)).min(N as f64);
                moves.push(MovesAt { c:x as usize, d:y as usize, fc:x-x.floor(), fd:y-y.floor() });
            }
        }
        Self(moves)
    }
}

// Bellman recursion in marginal values. For a concave piecewise linear
// continuation, a unit at s is worth v(s). It has two option payoffs:
//   B(s) = (v(s) - buy)+,   D(s) = (sell - v(s))+.
// With charge/discharge ranges c,d, optimal step profit over idling is
// the integral of B from s to s+c plus that of D from s-d to s. Thus the
// new marginal is v(s) - B(s) + B(s+c) + D(s) - D(s-d). Expectation now
// commutes with the shifts. Integrate exactly over each SOC interval by
// shifting the two *expected* payoffs with fractional interpolation. Use
// zero extension for energy bounds. As in the LP, ignore quadratic wear.
#[inline(always)]
fn add_options(buy: &mut [f64], sell: &mut [f64], v: &[f64;N], p: f64, prob: f64, ic: f64, ed: f64) {
    let a = (p + TX) * ic;
    let b = (p - TX) * ed;
    let buy = &mut buy[..N];
    let sell = &mut sell[..N];
    for i in 0..N {
        let x = v[i] - a;
        let y = b - v[i];
        buy[i] += prob * (if x > 0.0 { x } else { 0.0 });
        sell[i] += prob * (if y > 0.0 { y } else { 0.0 });
    }
}

fn compile_tables_shift(ch: &Challenge, pi: &[f64], moves: &Moves) -> Vec<f64> {
    let h = ch.num_steps;
    let m = ch.batteries.len();
    let start = T_MIN.with(|c| c.get());
    let scen = price_scenarios(ch);
    let mut values = vec![0.0; m*(h+1)*S];
    let mut buy = [0.0;2*N+1];
    let mut sell = [0.0;2*N+1];
    for (i, b) in ch.batteries.iter().enumerate() {
        let step = (b.soc_max_mwh-b.soc_min_mwh)/N as f64;
        if TABLE_REUSE {
            let prior = ch.batteries[..i].iter().position(|a| {
                a.node == b.node && a.efficiency_charge == b.efficiency_charge
                    && a.efficiency_discharge == b.efficiency_discharge
                    && (a.power_charge_mw/a.capacity_mwh-b.power_charge_mw/b.capacity_mwh).abs() < 1e-12
                    && (a.power_discharge_mw/a.capacity_mwh-b.power_discharge_mw/b.capacity_mwh).abs() < 1e-12
                    && ((a.soc_max_mwh-a.soc_min_mwh)/a.capacity_mwh-step*N as f64/b.capacity_mwh).abs() < 1e-12
            });
            if let Some(r) = prior {
                if pi.is_empty() || pi[r*h+start..r*h+h]==pi[i*h+start..i*h+h] {
                    let ratio = b.capacity_mwh/ch.batteries[r].capacity_mwh;
                    let k = value_idx(i,start,0,h);
                    let j = value_idx(r,start,0,h);
                    let (src,dst) = values.split_at_mut(k);
                    for (x,&v) in dst[..(h+1-start)*S].iter_mut().zip(&src[j..]) { *x = ratio*v; }
                    continue;
                }
            }
        }
        let term = if SALVAGE > 0.0 && m >= SALVAGE_MIN_FLEET {
            let w0 = h.saturating_sub(SALVAGE_STEPS);
            SALVAGE * (w0..h).map(|t| ch.market.day_ahead_prices[t][b.node]).sum::<f64>() / (h-w0).max(1) as f64
        } else { 0.0 };
        let (ic,ed) = (b.efficiency_charge.recip(),b.efficiency_discharge);
        let mut v = [term;N];
        let (mut vmin,mut vmax) = (term,term);
        for j in 1..S { values[value_idx(i,h,j,h)] = term * step * j as f64; }
        for t in (start..h).rev() {
            let da = ch.market.day_ahead_prices[t][b.node];
            let shift = if pi.is_empty() { 0.0 } else { pi[i*h+t] / DT };
            let pp = premium_prob(t,b.node);
            let bv = &mut buy[..N];
            let sv = &mut sell[N+1..];
            bv.fill(0.0);
            sv.fill(0.0);
            // Outside the continuation price band, one of the two
            // payoffs is identically zero and the other is affine. In
            // particular, combine the high Pareto/price-premium cases.
            let (mut bw, mut bs, mut sw, mut ss) = (0.0,0.0,0.0,0.0);
            let mut pay = |p: f64, w: f64| {
                let a = (p+TX)*ic;
                let b = (p-TX)*ed;
                if a>=vmax && b>=vmax { sw+=w; ss+=w*b; }
                else if a<=vmin && b<=vmin { bw+=w; bs+=w*a; }
                else { add_options(bv,sv,&v,p,w,ic,ed); }
            };
            if pp > PREMIUM_MIN_PROB {
                for &(x,w) in &scen {
                    let p = da*x-shift;
                    pay(p,w*(1.0-0.5*pp));
                    for k in 0..3 { pay(p+20.0*PREMIUM_LEVELS[k],w*pp*PREMIUM_WEIGHTS[k]); }
                }
            } else {
                for &(x,w) in &scen { pay(da*x-shift,w); }
            }
            for j in 0..N {
                bv[j] += bw*v[j]-bs;
                sv[j] += ss-sw*v[j];
            }
            let MovesAt { c,d,fc,fd } = moves.0[i*h+t];
            let right = &buy[c..c+N+1];
            let left = &sell[N-d..N-d+N+1];
            for j in 0..N {
                v[j] += (sell[N+1+j]-buy[j])
                    + (right[j]*(1.0-fc)+right[j+1]*fc)
                    - (left[j+1]*(1.0-fd)+left[j]*fd);
            }
            let ix = value_idx(i,t,0,h);
            let mut total = 0.0;
            vmin=v[0]; vmax=v[0];
            for (out,&q) in values[ix+1..ix+S].iter_mut().zip(&v) {
                if q<vmin { vmin=q; }
                if q>vmax { vmax=q; }
                total += q * step;
                *out = total;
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

fn descending_order(scores: &[f64]) -> Vec<usize> {
    let mut ids: Vec<usize> = (0..scores.len()).collect();
    ids.sort_by(|&i, &j| scores[j].total_cmp(&scores[i]).then(i.cmp(&j)));
    ids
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


/// Instance-constant network data: battery PTDF rows (pm[l*m + i] = ptdf[l][node_i]).
#[derive(Default)]
struct StepWork {
    lp: Tableau,
    owner: Vec<(usize, f64)>,
    meta: Vec<(usize, f64)>,
    over: Vec<(f64, usize, usize)>,
    added: Vec<[bool; 2]>,
    x: Vec<f64>,
}

#[derive(Clone, Copy)]
struct Breakpoint { soc: f64, j: usize, z: f64 }

struct Net {
    grid: Vec<[Breakpoint; S]>,
    forecasts: Vec<Vec<f64>>,
    nodes: Vec<usize>,
    work: std::cell::RefCell<StepWork>,
    tiles: Vec<[f64; 8]>,
    pm: Vec<f64>,
    base: Vec<Vec<f64>>,
    base_ok: Vec<bool>,
    active: Vec<usize>,
    zero_slack: bool,
}

impl Net {
    fn new(ch: &Challenge) -> Self {
        let m = ch.batteries.len();
        let lcount = ch.network.flow_limits.len();
        let mut pm = vec![0.0; lcount * m];
        for l in 0..lcount {
            for (i, b) in ch.batteries.iter().enumerate() { pm[l * m + i] = ch.network.ptdf[l][b.node]; }
        }
        let base: Vec<_> = ch.exogenous_injections.iter().map(|inj| ch.network.compute_flows(inj)).collect();
        premium_init(ch, &base);
        let limits = &ch.network.flow_limits;
        let base_ok = base.iter().map(|f| f.iter().zip(limits).all(|(&x,&l)| x.abs() <= l-1e-7)).collect();
        // Presolve line limits with a box support bound covering *all*
        // powers at every step. Allow slack for LP primal tolerances and
        // summation error. Keep the original line order and final check.
        let active: Vec<_> = (0..lcount).filter(|&l| {
            let (mut pos, mut neg) = (0.0,0.0);
            for (b,&p) in ch.batteries.iter().zip(&pm[l*m..][..m]) {
                let c = -b.power_charge_mw*p;
                let d = b.power_discharge_mw*p;
                let cushion = p.abs()*1e-5;
                pos += c.max(d)+cushion;
                neg += c.min(d)-cushion;
            }
            let lim = limits[l]*(1.0-1e-9) - 1e-6;
            base.iter().any(|f| f[l]+pos >= lim || f[l]+neg <= -lim)
        }).collect();
        // Transpose the remaining rows eight at a time. These are separate
        // SIMD accumulators, not a reassociation of each row's dot product.
        let mut tiles = vec![[0.0;8]; ((active.len()+7)/8)*m];
        for (a,&l) in active.iter().enumerate() {
            for i in 0..m { tiles[(a/8)*m+i][a%8] = pm[l*m+i]; }
        }
        let grid = ch.batteries.iter().map(|b| {
            let (lo, hi) = (b.capacity_mwh * 0.10, b.capacity_mwh * 0.90);
            std::array::from_fn(|k| {
                let soc = lo + (hi - lo) * k as f64 / (S-1) as f64;
                // Retain the weights actually used in interpolate() even
                // at the nominal grid SOC (which can be off by an ulp).
                let w = ((soc.clamp(lo,hi)-lo)/(hi-lo)*(S-1) as f64).clamp(0.0,(S-1) as f64);
                let j = (w as u32 as usize).min(S-2);
                Breakpoint { soc, j, z:w-j as f64 }
            })
        }).collect();
        // Only prices at battery nodes enter a rollout LP. Noise is a
        // pure function of (seed,t,node), so omitting other draws is exact.
        let mut nodes: Vec<_> = ch.batteries.iter().map(|b| b.node).collect();
        nodes.sort_unstable();
        nodes.dedup();
        let mut forecasts = ch.market.day_ahead_prices.clone();
        for (t,prices) in forecasts.iter_mut().enumerate() {
            for &k in &nodes { prices[k] += PREMIUM_MEAN * premium_prob(t,k); }
        }
        let zero_slack = ch.network.ptdf.iter().all(|l| l[ch.network.slack_bus] == 0.0);
        Net { pm, base, active, base_ok, zero_slack, tiles, grid, forecasts, nodes, work: Default::default() }
    }
}

/// Exact step LP: per-battery segment variables over V's SOC grid (degradation,
/// <= ~$1, dropped), |line flow| <= limit. Returns the LP action, or None when
/// the zero action is already infeasible.
fn lp_step(ch: &Challenge, st: &State, values: &[f64], net: &Net) -> Option<Vec<f64>> {
    let stride = if ch.batteries.len() >= END_DRAIN_MIN_FLEET { CAP_MAIN_STRIDE } else if ch.batteries.len() >= 60 { DENSE_MAIN_STRIDE } else if ch.batteries.len() > 15 { MID_MAIN_STRIDE } else { MAIN_GRID_STRIDE };
    DECISION_HINTS.with(|d| {
        let hints = d.borrow();
        let hint = hints.get(st.time_step).map(|v|v.as_slice()).unwrap_or_default();
        lp_step_duals(ch, st, values, net, stride, hint, false).map(|(u, _, _)| u)
    })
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
fn lp_step_duals(ch: &Challenge, st: &State, values: &[f64], net: &Net, stride: usize, hint: &[(usize, usize)], want_duals: bool)
    -> Option<(Vec<f64>, Vec<f64>, Vec<(usize, usize)>)> {
    let m = ch.batteries.len();
    let t = st.time_step;
    let h = ch.num_steps;
    let lcount = ch.network.flow_limits.len();
    let base = &net.base[t];
    // Reuse allocation capacity, but never an objective, basis or cuts.
    let mut work = net.work.borrow_mut();
    let StepWork { lp, owner, meta, over, added, x } = &mut *work;
    owner.clear();
    meta.clear();
    lp.clear();
    owner.reserve(4*m);
    lp.d.reserve(4*m);
    lp.ubt.reserve(4*m);
    // F1: common correction delta = aggregate marginal value at the fleet SOC minus
    // the capacity-weighted mean of the batteries' own marginal values.
    let delta = AGG.with(|a| a.borrow().as_ref().map(|(av, alo, ahi)| {
        let tot: f64 = st.socs.iter().sum();
        let span = (ahi - alo) / (S - 1) as f64;
        let ai = |x: f64| -> f64 {
            let w = ((x.clamp(*alo, *ahi) - alo) / (ahi - alo) * (S - 1) as f64).clamp(0.0, (S - 1) as f64);
            let j = (w as u32 as usize).min(S - 2);
            let z = w - j as f64;
            av[(t + 1) * S + j] * (1.0 - z) + av[(t + 1) * S + j + 1] * z
        };
        let lam = (ai(tot + span) - ai(tot - span)) / (2.0 * span);
        let (mut num, mut capsum) = (0.0, 0.0);
        for (i, b) in ch.batteries.iter().enumerate() {
            let e = 0.02 * b.capacity_mwh;
            let sl = (interpolate(values, i, t + 1, st.socs[i] + e, b.capacity_mwh, h) - interpolate(values, i, t + 1, st.socs[i] - e, b.capacity_mwh, h)) / (2.0 * e);
            num += sl * b.capacity_mwh; capsum += b.capacity_mwh;
        }
        FLEET_CORRECTION * (lam - num / capsum)
    })).unwrap_or(0.0);
    // Stream breakpoints into the LP. Start each search near the actual
    // SOC rather than at an end of the grid, including the nearest grid
    // points in the test to handle round-off at an exact grid SOC.
    for (i,b) in ch.batteries.iter().enumerate() {
        let (lo,hi) = st.action_bounds[i];
        let s0 = st.socs[i];
        let p = st.rt_prices[b.node];
        let offset = value_idx(i,t+1,0,h);
        let v: &[f64;S] = values[offset..offset+S].try_into().unwrap();
        let charge = b.efficiency_charge;
        let discharge = b.efficiency_discharge;
        let grid = &net.grid[i];
        let value = |soc: f64| sample(v,soc,b.capacity_mwh);
        let (start,j0) = value(s0);
        let mut emit = |dir: f64, amax: f64| {
            if amax <= 1e-9 { return; }
            let send = next_soc(s0,dir*amax,charge,discharge);
            let (mut prev,mut old) = (s0,start);
            let price = dir*p*DT - TX*DT;
            let mut cut = |soc: f64, end: f64| {
                let ds = soc-prev;
                if ds.abs() >= 1e-12 {
                    let mw = if dir > 0.0 { ds.abs()*discharge/DT } else { ds.abs()/(DT*charge) };
                    lp.d.push(price + (end-old + delta*ds)/mw);
                    lp.ubt.push(mw);
                    owner.push((i,dir));
                }
                prev = soc;
                old = end;
            };
            // All configured strides are powers of two.
            let mask = !(stride-1);
            let (mut k,inc) = if dir>0.0 { ((j0+1)&mask,stride.wrapping_neg()) }
                else { (j0&mask,stride) };
            while k<S {
                let Breakpoint { soc:g,j,z } = grid[k];
                if (g-send)*dir <= 0.0 { break; }
                if (s0-g)*dir > 0.0 { cut(g,v[j]*(1.0-z) + v[j+1]*z); }
                k=k.wrapping_add(inc);
            }
            cut(send,value(send).0);
        };
        emit(1.0,hi);
        emit(-1.0,-lo);
    }
    let n = owner.len();
    // Constraint generation: solve with the line sides added so far, then add the
    // LP_ROWS_PER_ROUND most overloaded (relative to limit), repeat. Only ~15% of
    // overloaded sides bind at the optimum, so the tableau stays small.
    if !net.base_ok[t] { return None; }
    // Rows are appended to the optimal tableau and repaired by dual simplex, so
    // no round re-solves from scratch.
    lp.init();
    added.clear();
    added.resize(lcount, [false; 2]);
    lp.read_x(x);
    for &(l, side) in hint {
        if l >= lcount || added[l][side] { continue; }
        let sg = if side == 0 { 1.0 } else { -1.0 };
        let row = &net.pm[l * m..(l + 1) * m];
        added[l][side] = true;
        meta.push((l, sg));
        let a = owner.iter().map(|&(i, d)| sg * d * row[i]);
        lp.add_row(x, a, ch.network.flow_limits[l] - 1e-7 - sg * base[l]);
    }
    if !hint.is_empty() && (!lp.dual() || !lp.primal()) { return None; }
    if !hint.is_empty() { lp.read_x(x); }
    let mut converged = false;
    let mut u = vec![0.0; m];
    for _round in 0..200 {
        over.clear();
        u.fill(0.0);
        for (&(i,d),&v) in owner.iter().zip(x.iter()) { u[i] += d*v; }
        for (block,tile) in net.tiles.chunks_exact(m).enumerate() {
            let mut flow = [0.0;8];
            for (col,&power) in tile.iter().zip(&u) {
                for j in 0..8 { flow[j] += col[j] * power; }
            }
            for j in 0..8.min(net.active.len()-block*8) {
                let l = net.active[block*8+j];
                let lim = ch.network.flow_limits[l] - 1e-7;
                let f = base[l]+flow[j];
                if f.abs() > lim + 1e-9 {
                    let side = (f < 0.0) as usize;
                    if !added[l][side] { over.push(((f.abs()-lim)/lim,l,side)); }
                }
            }
        }
        if over.is_empty() { converged = true; break; }
        // Ties retain line order. Only the first few violations are used.
        let by_excess = |a: &(f64,usize,usize), b: &(f64,usize,usize)|
            b.0.total_cmp(&a.0).then(a.1.cmp(&b.1));
        if over.len()>3*LP_ROWS_PER_ROUND {
            over.select_nth_unstable_by(LP_ROWS_PER_ROUND, by_excess);
            over.truncate(LP_ROWS_PER_ROUND);
        }
        over.sort_unstable_by(by_excess);
        for &(_, l, side) in over.iter().take(LP_ROWS_PER_ROUND) {
            let sg = if side == 0 { 1.0 } else { -1.0 };
            let row = &net.pm[l * m..(l + 1) * m];
            added[l][side] = true;
            meta.push((l, sg));
            let a = owner.iter().map(|&(i, d)| sg * d * row[i]);
            lp.add_row(x, a, ch.network.flow_limits[l] - 1e-7 - sg * base[l]);
        }
        if !lp.dual() || !lp.primal() { return None; }
        lp.read_x(x);
    }
    if !converged { return None; }
    for i in 0..m { u[i] = u[i].clamp(st.action_bounds[i].0, st.action_bounds[i].1); }
    if !want_duals { return Some((u,Vec::new(),Vec::new())); }
    let mut pi = vec![0.0; m];
    let mut tight = Vec::new();
    for (r, &(l, sg)) in meta.iter().enumerate() {
        let y = -lp.d[n+r];
        if y <= 0.0 { continue; }
        tight.push((l, if sg > 0.0 { 0 } else { 1 }));
        let row = &net.pm[l * m..(l + 1) * m];
        for i in 0..m { pi[i] += y * sg * row[i]; }
    }
    Some((u, pi, tight))
}

// Long-step dual ratio test shared by the two simplex engines.
// Candidate comparisons used to materialize total_cmp keys at *each*
// comparison. Cache the ratio's signed key (the same mapping used by
// f64::total_cmp), including its signed-zero order. Strength is abs(a)
// and strictly positive so its unsigned bits are ordered already.
#[derive(Clone,Copy)]
struct Candidate { key: i64, strength: f64, j: usize }
impl Candidate {
    #[inline(always)]
    fn new(ratio: f64, strength: f64, j: usize) -> Self {
        let bits = ratio.to_bits() as i64;
        let key = bits ^ (((bits >> 63) as u64 >> 1) as i64);
        Self { key, strength, j }
    }

    #[inline(always)]
    fn compare(&self, other: &Self) -> std::cmp::Ordering {
        self.key.cmp(&other.key)
            .then_with(|| other.strength.to_bits().cmp(&self.strength.to_bits()))
            .then_with(|| self.j.cmp(&other.j))
    }
}

fn ratio_test(cands: &mut [Candidate], flips: &mut Vec<usize>, ub: &[f64], mut slope: f64) -> usize {
    flips.clear();
    let mut sorted = 0;
    for k in 0..cands.len() {
        if k<4 {
            let mut pos = k;
            let mut best = cands[k];
            for (i,&x) in cands[k+1..].iter().enumerate() {
                if x.compare(&best).is_lt() { pos=k+1+i; best=x; }
            }
            cands.swap(k,pos);
        } else if k>=sorted {
            let span = 2*k;
            sorted = if cands.len()-k > 2*span {
                cands[k..].select_nth_unstable_by(span,Candidate::compare);
                k+span
            } else { cands.len() };
            cands[k..sorted].sort_unstable_by(Candidate::compare);
        }
        let Candidate {strength: aa,j,..} = cands[k];
        let u = ub[j];
        if !u.is_finite() || slope-aa*u <= 1e-9 { return j; }
        slope -= aa*u;
        flips.push(j);
    }
    flips.pop().unwrap()
}

// Only the RHS and row multipliers have loop-carried dependencies.
// Tableau columns are independent. Padding is never an LP variable.
#[inline(always)]
fn subtract_row(dst: &mut [f64], src: &[f64], f: f64) {
    for (d,s) in dst.chunks_exact_mut(8).zip(src.chunks_exact(8)) {
        let d: &mut [f64;8] = d.try_into().unwrap();
        let s: &[f64;8] = s.try_into().unwrap();
        for k in 0..8 { d[k] -= f*s[k]; }
    }
}

/// Maximise c.x subject to appended rows a.x <= b (b >= 0, so x = 0 is feasible)
/// and 0 <= x <= ub: dense bounded-variable tableau with one slack per row.
/// Starts optimal with no rows; after add_row, dual() restores primal feasibility
/// and primal() cleans up.
#[derive(Default)]
struct Tableau {
    n: usize,
    nt: usize,
    tab: Vec<Vec<f64>>,
    spare: Vec<Vec<f64>>,
    d: Vec<f64>,
    ubt: Vec<f64>,
    basis: Vec<usize>,
    // Feasible nonbasic direction from the current bound; zero for basics.
    sign: Vec<f64>,
    beta: Vec<f64>,
    cands: Vec<Candidate>,
    flips: Vec<usize>,
}

impl Tableau {
    const EPS: f64 = 1e-9;

    fn clear(&mut self) {
        self.spare.append(&mut self.tab);
        self.d.clear();
        self.ubt.clear();
        self.basis.clear();
        self.beta.clear();
        self.sign.clear();
    }

    fn init(&mut self) {
        self.n = self.d.len();
        self.nt = self.n;
        self.sign.extend(self.d.iter().map(|&v| if v>0.0 {-1.0} else {1.0}));
    }

    fn read_x(&self, x: &mut Vec<f64>) {
        x.clear();
        x.extend(self.sign[..self.n].iter().zip(&self.ubt[..self.n]).map(|(&s,&u)| if s<0.0 {u} else {0.0}));
        for (&bv,&b) in self.basis.iter().zip(&self.beta) { if bv < self.n { x[bv] = b; } }
    }

    // All cuts of a round see the same primal solution. Only allocate
    // space for generated sides, not for both sides of every line.
    fn add_row(&mut self, xv: &[f64], a: impl Iterator<Item=f64>, b: f64) {
        let s = self.nt;
        let mut row = self.spare.pop().unwrap_or_default();
        row.clear();
        let width = (s+8) & !7;
        row.reserve(width);
        row.extend(a);
        let slack = b - row[..self.n].iter().zip(xv).map(|(aj,xj)| aj*xj).sum::<f64>();
        row.resize(width,0.0);
        for (i,&bv) in self.basis.iter().enumerate() {
            let prev = &mut self.tab[i];
            if s >= prev.len() { prev.resize(width,0.0); }
            prev[s] = 0.0;
            let f = row[bv];
            if f.abs() < 1e-15 { continue; }
            subtract_row(&mut row,prev,f);
        }
        row[s] = 1.0;
        self.tab.push(row);
        self.basis.push(s);
        self.beta.push(slack);
        self.d.push(0.0);
        self.ubt.push(f64::INFINITY);
        self.sign.push(0.0);
        self.nt += 1;
    }

    /// Basic `e` enters at row `leave`, moving by dir * theta; the leaving variable
    /// goes to its upper bound if `leave_up`.
    fn pivot(&mut self, e: usize, leave: usize, dir: f64, theta: f64, leave_up: bool) {
        let nt = self.nt;
        let entering_value = (if dir < 0.0 { self.ubt[e] } else { 0.0 }) + dir * theta;
        let lv = self.basis[leave];
        self.sign[lv] = if leave_up { -1.0 } else { 1.0 };
        self.basis[leave] = e; self.sign[e] = 0.0;
        self.beta[leave] = entering_value;
        let piv = self.tab[leave][e];
        for a in self.tab[leave].chunks_exact_mut(8) {
            let a: &mut [f64;8] = a.try_into().unwrap();
            for v in a { *v /= piv; }
        }
        let (before, after) = self.tab.split_at_mut(leave);
        let (pivot_row, after) = after.split_first_mut().unwrap();
        let (b1,b2) = self.beta.split_at_mut(leave);
        for (r,b) in before.iter_mut().zip(b1).chain(after.iter_mut().zip(&mut b2[1..])) {
            let f = r[e];
            *b -= f * dir * theta;
            if f.abs() < 1e-15 { continue; }
            subtract_row(r,pivot_row,f);
        }
        let prow = &pivot_row[..nt];
        let f = self.d[e];
        for (dj, pj) in self.d[..nt].iter_mut().zip(prow) { *dj -= f * pj; }
    }

    /// Bounded primal simplex (Dantzig) from a primal-feasible basis.
    fn primal(&mut self) -> bool {
        let eps = Self::EPS;
        // The dual algorithm normally leaves no possible primal
        // improvement. Test that case in independent lanes before the
        // ordered Dantzig search.
        let mut gain = [0.0;8];
        for (x,y) in self.sign.chunks_exact(8).zip(self.d.chunks_exact(8)) {
            for j in 0..8 {
                let q = x[j]*y[j];
                if q>gain[j] { gain[j]=q; }
            }
        }
        if gain.iter().all(|&v| v<=eps) && ((self.nt & !7)..self.nt).all(|j| self.sign[j]*self.d[j]<=eps) { return true; }
        for _ in 0..20000 {
            let (mut e, mut best) = (usize::MAX, eps);
            for j in 0..self.nt {
                let gain = self.sign[j] * self.d[j];
                if gain > best { best = gain; e = j; }
            }
            if e == usize::MAX { return true; }
            let dir = self.sign[e];
            let mut theta = self.ubt[e];
            let (mut leave, mut leave_up) = (usize::MAX, false);
            for i in 0..self.beta.len() {
                let a = self.tab[i][e] * dir;
                let bv = self.basis[i];
                if a > eps {
                    let lim = self.beta[i] / a;
                    if lim < theta { theta = lim; leave = i; leave_up = false; }
                } else if a < -eps && self.ubt[bv].is_finite() {
                    let lim = (self.ubt[bv] - self.beta[i]) / (-a);
                    if lim < theta { theta = lim; leave = i; leave_up = true; }
                }
            }
            if !theta.is_finite() { return false; }
            if leave == usize::MAX {
                for i in 0..self.beta.len() { self.beta[i] -= self.tab[i][e] * dir * theta; }
                self.sign[e] = -self.sign[e];
                continue;
            }
            self.pivot(e, leave, dir, theta, leave_up);
        }
        false
    }

    /// Bounded dual simplex from a dual-feasible basis: bring each variable in the basis
    /// back inside its bounds.
    fn dual(&mut self) -> bool {
        let eps = Self::EPS;

        for _ in 0..20000 {
            let (mut leave, mut worst, mut to_up) = (usize::MAX, 1e-9, false);
            for i in 0..self.beta.len() {
                let (b, u) = (self.beta[i], self.ubt[self.basis[i]]);
                if -b > worst { worst = -b; leave = i; to_up = false; }
                if b - u > worst { worst = b - u; leave = i; to_up = true; }
            }
            if leave == usize::MAX { return true; }
            let lrow = &self.tab[leave];
            // Long-step (bound-flipping) ratio test, as in the endgame RevLP.
            let cands = &mut self.cands;
            let flips = &mut self.flips;
            cands.clear();
            let orient = if to_up { 1.0 } else { -1.0 };
            // A single move that could cover the deficit bounds the dual
            // step, even if other variables flip before reaching it.
            let mut bound = f64::INFINITY;
            for (j, ((&coef,&dir),&d)) in lrow[..self.nt].iter().zip(&self.sign).zip(&self.d).enumerate() {
                let a = coef * dir * orient;
                if a > eps {
                    let ratio = (-dir*d).max(0.0) / a;
                    if ratio <= bound {
                        if worst-a*self.ubt[j] <= eps { bound = ratio; }
                        cands.push(Candidate::new(ratio,a,j));
                    }
                }
            }
            if cands.is_empty() { return false; }
            let e = ratio_test(cands, flips, &self.ubt, worst);
            for &j in flips.iter() {
                let dj = self.sign[j];
                let u = self.ubt[j];
                for (b, r) in self.beta.iter_mut().zip(&self.tab) { *b -= r[j] * dj * u; }
                self.sign[j] = -self.sign[j];
            }
            let dir = self.sign[e];
            let target = if to_up { self.ubt[self.basis[leave]] } else { 0.0 };
            let theta = (self.beta[leave] - target) / (self.tab[leave][e] * dir);
            self.pivot(e, leave, dir, theta, to_up);
        }
        false
    }
}

/// G7: the remaining horizon as one LP. Variables: discharge and charge per battery
/// per remaining step; rows: cumulative SOC bounds and per-step line limits, added by
/// constraint generation. Step 0 is priced at the observed RT, later steps at
/// DA x the scenario-mean multiplier; stored energy is worth 0 at the end. Returns
/// the first step's action.
/// Revised bounded simplex for the endgame: same pivot rules as Tableau, but keeps
/// B^-1 (column-major) and sparse rows, computing only the pivot row and column.
struct RevLP {
    n: usize,
    nt: usize,
    d: Vec<f64>,
    ubt: Vec<f64>,
    basis: Vec<usize>,
    pos: Vec<usize>,
    at_up: Vec<bool>,
    beta: Vec<f64>,
    rows: Vec<Vec<(usize, f64)>>,
    cols: Vec<Vec<(usize, f64)>>,
    bc: Vec<Vec<f64>>,
}

impl RevLP {
    const EPS: f64 = 1e-9;

    fn new(c: &[f64], ub: &[f64], max_rows: usize) -> Self {
        let n = c.len();
        let cap = n + max_rows;
        let mut d = c.to_vec(); d.resize(cap, 0.0);
        let mut ubt = ub.to_vec(); ubt.resize(cap, f64::INFINITY);
        let at_up = (0..cap).map(|j| j < n && d[j] > 0.0).collect();
        RevLP { n, nt: n, d, ubt, basis: Vec::new(), pos: vec![usize::MAX; cap], at_up, beta: Vec::new(),
                rows: Vec::new(), cols: vec![Vec::new(); n], bc: Vec::new() }
    }

    fn value(&self, j: usize) -> f64 {
        if self.pos[j] != usize::MAX { self.beta[self.pos[j]] } else if self.at_up[j] { self.ubt[j] } else { 0.0 }
    }

    fn x(&self) -> Vec<f64> {
        let mut x: Vec<f64> = self.at_up[..self.n].iter().zip(&self.ubt[..self.n]).map(|(&up, &u)| if up { u } else { 0.0 }).collect();
        for (&bv, &b) in self.basis.iter().zip(&self.beta) { if bv < self.n { x[bv] = b; } }
        x
    }

    fn add_row(&mut self, xv: &[f64], a: &[f64], b: f64) {
        let r = self.beta.len();
        let s = self.nt;
        let mut sp = Vec::with_capacity(12);
        let mut dot = 0.0;
        let mut q = Vec::new();
        for (j, &coeff) in a.iter().enumerate() {
            if coeff == 0.0 { continue; }
            dot += coeff*xv[j];
            sp.push((j,coeff));
            self.cols[j].push((r,coeff));
            let p = self.pos[j];
            if p != usize::MAX { q.push((p,coeff)); }
        }
        self.rows.push(sp);
        let slack = b - dot;
        // Sparse a_B B^-1 in basis order. During the initial batch of
        // cuts B is the identity and the entire product is zero.
        q.sort_unstable_by_key(|p| p.0);
        for col in &mut self.bc {
            let mut v = 0.0;
            for &(j,coef) in &q { v += coef*col[j]; }
            col.push(-v);
        }
        let mut e = Vec::with_capacity(r+32); e.resize(r+1,0.0); e[r] = 1.0;
        self.bc.push(e);
        self.basis.push(s);
        self.pos[s] = r;
        self.beta.push(slack);
        self.nt += 1;
    }

    /// B^-1 A_j.
    fn column(&self, j: usize, w: &mut [f64]) {
        if j >= self.n { w.copy_from_slice(&self.bc[j-self.n]); return; }
        w.fill(0.0);
        for &(r,v) in &self.cols[j] { for (wi,ci) in w.iter_mut().zip(&self.bc[r]) { *wi += v * ci; } }
    }

    /// Row `leave` of B^-1 [A I] over all nt columns.
    fn row_alpha(&self, leave: usize, al: &mut [f64]) {
        al[..self.n].fill(0.0);
        for (r, col) in self.bc.iter().enumerate() {
            let rho = col[leave];
            al[self.n + r] = rho;
            if rho == 0.0 { continue; }
            for &(j, v) in &self.rows[r] { al[j] += rho * v; }
        }
    }

    fn pivot(&mut self, e: usize, leave: usize, dir: f64, theta: f64, leave_up: bool, w: &[f64], al: &[f64]) {
        let nt = self.nt;
        let entering_value = self.value(e) + dir * theta;
        for (b, wi) in self.beta.iter_mut().zip(w) { *b -= wi * dir * theta; }
        let lv = self.basis[leave];
        self.pos[lv] = usize::MAX; self.at_up[lv] = leave_up;
        self.basis[leave] = e; self.pos[e] = leave; self.at_up[e] = false;
        self.beta[leave] = entering_value;
        let piv = w[leave];
        for col in self.bc.iter_mut() {
            if col[leave] == 0.0 { continue; }
            let xl = col[leave] / piv;
            if xl != 0.0 { for (ci, wi) in col.iter_mut().zip(w) { *ci -= wi * xl; } }
            col[leave] = xl;
        }
        let f = self.d[e] / al[e];
        for (dj, aj) in self.d[..nt].iter_mut().zip(al) { *dj -= f * aj; }
    }

    fn primal(&mut self) -> bool {
        let eps = Self::EPS;
        let mut w = Vec::new();
        let mut al = Vec::new();
        for _ in 0..20000 {
            let (mut e, mut best) = (usize::MAX, eps);
            for j in 0..self.nt {
                if self.pos[j] != usize::MAX { continue; }
                let gain = if self.at_up[j] { -self.d[j] } else { self.d[j] };
                if gain > best { best = gain; e = j; }
            }
            if e == usize::MAX { return true; }
            let dir = if self.at_up[e] { -1.0 } else { 1.0 };
            w.resize(self.beta.len(),0.0);
            self.column(e,&mut w);
            let mut theta = self.ubt[e];
            let (mut leave, mut leave_up) = (usize::MAX, false);
            for i in 0..self.beta.len() {
                let a = w[i] * dir;
                let bv = self.basis[i];
                if a > eps {
                    let lim = self.beta[i] / a;
                    if lim < theta { theta = lim; leave = i; leave_up = false; }
                } else if a < -eps && self.ubt[bv].is_finite() {
                    let lim = (self.ubt[bv] - self.beta[i]) / (-a);
                    if lim < theta { theta = lim; leave = i; leave_up = true; }
                }
            }
            if !theta.is_finite() { return false; }
            if leave == usize::MAX {
                for i in 0..self.beta.len() { self.beta[i] -= w[i] * dir * theta; }
                self.at_up[e] = !self.at_up[e];
                continue;
            }
            al.resize(self.nt,0.0);
            self.row_alpha(leave,&mut al);
            self.pivot(e, leave, dir, theta, leave_up, &w, &al);
        }
        false
    }

    fn dual(&mut self) -> bool {
        let eps = Self::EPS;
        let mut cands: Vec<Candidate> = Vec::with_capacity(self.nt);
        let mut flips = Vec::new();
        let mut w = vec![0.0;self.beta.len()];
        let mut lrow = vec![0.0;self.nt];
        for _ in 0..20000 {
            let (mut leave, mut worst, mut to_up) = (usize::MAX, 1e-9, false);
            for i in 0..self.beta.len() {
                let (b, u) = (self.beta[i], self.ubt[self.basis[i]]);
                if -b > worst { worst = -b; leave = i; to_up = false; }
                if b - u > worst { worst = b - u; leave = i; to_up = true; }
            }
            if leave == usize::MAX { return true; }
            self.row_alpha(leave,&mut lrow);
            // Bound-flipping (long-step) ratio test: walk the breakpoints in ratio order,
            // flipping boxed candidates while the leaving row stays infeasible.
            cands.clear();
            let orient = if to_up { 1.0 } else { -1.0 };
            let mut bound = f64::INFINITY;
            for (j,&v) in lrow.iter().enumerate() {
                if v.abs() <= eps || self.pos[j] != usize::MAX { continue; }
                let dir = if self.at_up[j] { -1.0 } else { 1.0 };
                let a = v * dir * orient;
                if a > eps {
                    let ratio = (-dir*self.d[j]).max(0.0) / a;
                    if ratio <= bound {
                        if worst-a*self.ubt[j] <= eps { bound = ratio; }
                        cands.push(Candidate::new(ratio,a,j));
                    }
                }
            }
            if cands.is_empty() { return false; }
            let e = ratio_test(&mut cands, &mut flips, &self.ubt, worst);
            for &j in &flips {
                let dj = if self.at_up[j] { -1.0 } else { 1.0 };
                self.column(j,&mut w);
                let u = self.ubt[j];
                for (b, wi) in self.beta.iter_mut().zip(&w) { *b -= wi * dj * u; }
                self.at_up[j] = !self.at_up[j];
            }
            let dir = if self.at_up[e] { -1.0 } else { 1.0 };
            let target = if to_up { self.ubt[self.basis[leave]] } else { 0.0 };
            self.column(e,&mut w);
            let theta = (self.beta[leave] - target) / (w[leave] * dir);
            self.pivot(e, leave, dir, theta, to_up, &w, &lrow);
        }
        false
    }
}

fn endgame_lp(ch: &Challenge, st: &State, net: &Net) -> Option<Vec<f64>> {
    let m = ch.batteries.len();
    let t0 = st.time_step;
    let h = ch.num_steps;
    let len = h - t0;
    let lcount = ch.network.flow_limits.len();
    let mean_mult: f64 = price_scenarios(ch).iter().map(|&(x, w)| x * w).sum::<f64>()
        / price_scenarios(ch).iter().map(|&(_, w)| w).sum::<f64>();
    let bases = &net.base[t0..h];
    for b in bases { for l in 0..lcount { if b[l].abs() > ch.network.flow_limits[l] - 1e-7 { return None; } } }
    // var index: ((k * m) + i) * 2 + {0: discharge, 1: charge}
    let n = len * m * 2;
    let (mut c, mut ub) = (vec![0.0; n], vec![0.0; n]);
    for k in 0..len {
        for (i, b) in ch.batteries.iter().enumerate() {
            let p = if k == 0 { st.rt_prices[b.node] } else { ch.market.day_ahead_prices[t0 + k][b.node] * mean_mult + PREMIUM_MEAN * premium_prob(t0 + k, b.node) };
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
            rhs = ch.network.flow_limits[l] - 1e-7 - sg * bases[k][l];
        }
        (a, rhs.max(0.0))
    };
    // Seed with the rows the previous step's endgame added (absolute steps); they are
    // valid constraints of this problem too, so the optimum is unchanged.
    if ENDGAME_HINTS {
        let prev = EG_ROWS.with(|r| r.take());
        let mut any = false;
        let x = lp.x();
        for (kind, a_, abs, side) in prev {
            if abs < t0 || abs >= h { continue; }
            let k = abs - t0;
            if insert(kind, a_, k, side, &mut flag_soc, &mut flag_line) { let (a, r) = mk(kind, a_, k, side); lp.add_row(&x, &a, r); any = true; }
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
            let actions = &x[k*m*2..(k+1)*m*2];
            for (block,tile) in net.tiles.chunks_exact(m).enumerate() {
                let first = block*8;
                let count = 8.min(net.active.len()-first);
                let mut f = [0.0;8];
                for j in 0..count { f[j] = bases[k][net.active[first+j]]; }
                for (col,pair) in tile.iter().zip(actions.chunks_exact(2)) {
                    let power = pair[0]-pair[1];
                    for j in 0..8 { f[j] += col[j]*power; }
                }
                for j in 0..count {
                    let l = net.active[first+j];
                    let lim = ch.network.flow_limits[l]-1e-7;
                    if f[j].abs() > lim+1e-9 {
                        let side = (f[j]<0.0) as usize;
                        if !flag_line[l*len+k][side] { over.push(((f[j].abs()-lim)/lim,1,l,k,side)); }
                    }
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
        over.sort_by(|a, b| b.0.total_cmp(&a.0));
        for &(_, kind, a_, k, side) in over.iter().take(ENDGAME_ROWS_PER_ROUND) {
            insert(kind, a_, k, side, &mut flag_soc, &mut flag_line);
            let (a, r) = mk(kind, a_, k, side);
            lp.add_row(&x, &a, r);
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
        if act.iter().any(|u| !u.is_finite()) { return false; }
        // With the slack column zero and known exogenous flow, it suffices
        // to add the battery injections to the unscreened lines. Keep the
        // full verification path for any close call.
        if net.zero_slack {
            let mut inside = true;
            let base = &net.base[state.time_step];
            for (tile,ids) in net.tiles.chunks_exact(m0).zip(net.active.chunks(8)) {
                let mut f = [0.0;8];
                for (col,&u) in tile.iter().zip(act) {
                    for j in 0..8 { f[j] += u*col[j]; }
                }
                for (j,&l) in ids.iter().enumerate() {
                    if (base[l]+f[j]).abs() > limits[l]-1e-8 { inside = false; break; }
                }
                if !inside { break; }
            }
            if inside { return true; }
        }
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
    DELIVER_CACHE.with(|c| *c.borrow_mut() = None);
    DECISION_HINTS.with(|d| d.borrow_mut().clear());
    EG_ROWS.with(|r| r.borrow_mut().clear());
    FALLBACK_STEPS.with(|c| c.set(0));
    T_MIN.with(|c| c.set(0));
    K_COARSE.with(|c| c.set(None));
    PREMIUM_PROB.with(|p| *p.borrow_mut() = (0, Vec::new()));
}
