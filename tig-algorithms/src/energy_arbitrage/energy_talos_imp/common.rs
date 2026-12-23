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
const K: usize = 25;             // Candidate power grid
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
// Long-step (bound-flipping) dual ratio test in both simplex codes.
const EG_BFRT: bool = true;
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
const MAIN_GRID_STRIDE: usize = 4;
const CAP_MAIN_STRIDE: usize = 8;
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
// Candidate power levels in the intermediate fixed-point tables (rollouts only); the
// decision tables keep k_eff(m).
const INTERMEDIATE_K: usize = 5;
// 5-point Gauss-Hermite rule for N(0,1): nodes 0, +-sqrt(5 -+ sqrt(10)).
const GH_Z: [f64; 5] = [0.0, 1.355626, -1.355626, 2.856970, -2.856970];
const GH_W: [f64; 5] = [0.533333, 0.222076, 0.222076, 0.011257, 0.011257];
// Pareto jump discretised by conditional means over these U-quantile bins.
const JUMP_BINS: [f64; 4] = [0.0, 0.9, 0.99, 1.0];

#[derive(Serialize, Deserialize)]
pub struct Hyperparameters {
    // No hyperparameters: the operating point is fixed by the constants above.
}

/// Per-track tuning, supplied by each track file.
#[inline(always)]
pub fn xv(_i: usize) -> f64 { 1.0 }
#[derive(Clone, Copy)]
pub struct Params {
    pub rounds: usize,       // congestion fixed-point rounds
    pub damp: f64,           // damping toward the new rollout prices
    pub k_eff: usize,        // candidate actions in the decision tables
    pub k_coarse: usize,     // candidate actions in rollout tables
    pub roll_stride: usize,  // SOC-grid stride of the rollout LPs
    pub main_stride: usize,  // SOC-grid stride of the decision LPs
    pub adaptive_soc_knots: bool, // use all table knots only inside a decision's reachable SOC interval
    pub solo_power_floor: f64, // blend future table power toward solo battery line headroom; 1 disables
    pub solo_charge_floor: Option<f64>, // optional charge-only override; None preserves shared blend
    pub solo_discharge_floor: Option<f64>, // optional discharge-only override; None preserves shared blend
    pub solo_discharge_floor_window: Option<(usize, usize, f64)>, // optional [start,end) discharge-floor override
    pub solo_reciprocal: bool, // precompute line-flow reciprocals for solo headroom
    pub solo_slack_prune: bool, // skip solo-headroom lines that cannot bind at rated power
    pub precompute_deliverability_lines: bool, // cache each battery's active PTDF lines
    pub spike_min: f64,      // minimum jump probability modelled as a spike
    pub smooth: usize,       // dual smoothing half-window
    pub eg_steps: usize,     // steps planned by the multi-step endgame LP
    pub landing_actions: bool, // table candidates land exactly on SOC grid nodes (small fleets)
    pub spike_fine: bool,    // 3-level congestion spike distribution (needs landing_actions)
    pub eg_recourse: bool,   // endgame with a two-branch recourse at the second step (baseline)
    pub refit_every: usize, pub refit_window: usize, pub refit_w: f64,
    pub refit_skip_threshold: f64, // skip recompiling tables below this shadow-price change; 0 disables
    pub screen_lines: bool, // omit lines whose static action envelope cannot reach a limit
    pub screen_endgame_lines: bool, // apply the same exact line screen in the endgame LP
    pub aggregate_endgame_flows: bool, // aggregate same-node battery actions during endgame checks
    pub aggregate_flow_nodes: bool, // sum same-bus battery actions before checking line flows
    pub fast_validate_lines: bool, // reuse the static screen and bus aggregation in action validation
    pub fast_roll_validate_lines: bool, // use the static screen in rollout flow repair checks
    pub skip_validated_rollout_flow_check: bool, // skip the duplicate flow check after a successful constrained rollout LP
    pub coarse_half: bool, pub far_after: usize,
    pub rt_pilots: bool,     // pilot rollouts sample the full RT model (common factor, premiums, jumps)
    pub pilot_uniform_exact: bool, // use uniform hash bits for sampled pilot events
    pub deg_lp: bool,        // price quadratic degradation into the step and endgame LPs
    pub skip_step_lp_primal_cleanup: bool, // accept the dual-feasible step LP without the extra primal cleanup pass
    pub reuse_step_lp_solution_for_rows: bool, // reuse the unchanged primal vector while appending a batch of step-LP rows
    pub direct_step_row_coefficients: bool, // build step-LP row coefficients directly in the tableau
    pub aggregate_terminal_salvage: f64, // terminal salvage used only by the fleet-aggregate correction
    pub aggregate_fixed_kernel: bool, // fixed-size fleet Bellman kernel for a track-specific action/scenario count
    pub dense_rt_pilot_count: usize, // dense: final-round full-horizon full-RT pilots (with rt_pilots); 0 disables
    pub capstone_rt_pilot_count: usize, // capstone: final-round full-horizon full-RT pilots; 0 preserves tail pilot
    pub dual_headroom_scale: f64, // adjust directional solo headroom using future congestion shadow prices; 0 disables
    pub skip_decision_lp_duals: bool, // avoid collecting unused line duals on live decisions
    pub skip_step_lp_flow_check: bool, // skip redundant validation after a feasible constrained step LP
    pub table_terminal_salvage_scale: f64, // scale per-battery terminal DP water value
    pub zero_anchored_actions: bool, // odd action grids put exactly zero in the middle, charge and discharge scaled separately
    pub table_salvage_min_fleet: usize, // fleets at least this big get per-battery terminal salvage (was the SALVAGE_MIN_FLEET const)
    pub multiday_rt_pilots: bool,
    pub conditional_headroom_weight: f64, // blend forecast deliverability with headroom against planned fleet actions
    pub pilot_price_hedge: f64,
    pub reuse_normalized_tables: bool, // scale representative value tables across battery sizes
    pub pilot_battery_nodes_only: bool,
    pub endpoint_feasible_fastpath: bool, // optimize table states whose candidate action endpoints are feasible
    pub spread_water_bias: f64, // adjust continuation value by the current-vs-forward price spread; 0 disables
    pub dense_spread_water_bias: bool, // adjust dense continuation water values using near-term DA prices
    pub multiday_price_aware_dual_smoothing: bool, // smooth rollout duals using local price similarity
    pub dense_price_aware_dual_smoothing: bool,
    pub dense_regime_crossday_smoothing: bool,
    pub multiday_duration_matched_water: bool,
    pub dense_duration_matched_water: bool,
    pub capstone_duration_matched_water: bool,
    pub multiday_crossday_dual_smoothing: bool,
    pub capstone_smooth_conditional_headroom: bool,
    pub capstone_crossday_dual_smoothing: bool,
    pub capstone_terminal_conditional_salvage: bool,
}

pub fn run(
    challenge: &Challenge,
    save_solution: &dyn Fn(&Solution) -> Result<()>,
    p: Params,
) -> Result<()> {
    let planner = Planner::new(challenge, p);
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
    refined: std::cell::RefCell<Option<Vec<f64>>>,
    pi_cur: std::cell::RefCell<Vec<f64>>,
    plan: std::cell::RefCell<Option<(usize, Vec<f64>, usize)>>,
}

impl Planner {
    pub fn new(ch: &Challenge, p: Params) -> Self {
        let net = Net::new(ch, p);
        let values = compile_tables_shift(ch, &[], true, &net);
        Planner { values, net, refined: std::cell::RefCell::new(None), pi_cur: std::cell::RefCell::new(Vec::new()), plan: std::cell::RefCell::new(None) }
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
        let rounds = self.net.p.rounds;
        for r in 1..rounds {
            let tk = compile_tables_shift(ch, &pi, true, &self.net);
            let pk = if r + 1 == rounds && m <= 40 && self.net.p.multiday_rt_pilots {
                let mut acc = vec![0.0; pi.len()];
                let capture_actions = self.net.p.conditional_headroom_weight > 0.0;
                let capture_pilots = capture_actions || self.net.p.pilot_price_hedge > 0.0;
                let mut conditional_acc: Vec<(f64, f64)> = if capture_actions { vec![(0.0, 0.0); m * ch.num_steps] } else { Vec::new() };
                let mut first_prices = None;
                let mut first_shifts = None;
                for seed in 1..=2u64 {
                    let q = if capture_pilots {
                        let mut actions = vec![0.0; m * ch.num_steps];
                        let mut prices = if self.net.p.pilot_price_hedge > 0.0 { vec![0.0; m * ch.num_steps] } else { Vec::new() };
                        let q = congestion_prices_seeded_capture(ch, state, &tk, &self.net, &mut hints, seed, 0, ch.num_steps, &mut actions, if self.net.p.pilot_price_hedge > 0.0 { Some(&mut prices) } else { None });
                        if capture_actions {
                            let forecast = conditional_deliverability(ch, &self.net, &actions);
                            for (sum, value) in conditional_acc.iter_mut().zip(forecast) {
                                sum.0 += 0.5 * value.0;
                                sum.1 += 0.5 * value.1;
                            }
                        }
                        if self.net.p.pilot_price_hedge > 0.0 {
                            if seed == 1 {
                                first_prices = Some(prices);
                                first_shifts = Some(q.clone());
                            } else if let (Some(prices0), Some(shifts0)) = (&first_prices, &first_shifts) {
                                *self.net.price_hedge.borrow_mut() = Some(estimate_price_hedge(ch, prices0, &prices, shifts0, &q));
                            }
                        }
                        q
                    } else {
                        congestion_prices_seeded(ch, state, &tk, &self.net, &mut hints, seed, 0, ch.num_steps, None)
                    };
                    for (a, b) in acc.iter_mut().zip(q.iter()) { *a += 0.5 * b; }
                }
                if capture_actions {
                    *self.net.conditional.borrow_mut() = Some(conditional_acc);
                }
                acc
            } else if r + 1 == rounds && m <= 40 {
                // G6: two sigma-perturbed full-horizon rollouts (small fleets).
                let mut acc = vec![0.0; pi.len()];
                for sd in 1..=2u64 {
                    let q = congestion_prices_seeded(ch, state, &tk, &self.net, &mut hints, sd, 0, ch.num_steps, None);
                    for (a, b) in acc.iter_mut().zip(q.iter()) { *a += 0.5 * b; }
                }
                acc
            } else if r + 1 == rounds && m >= END_DRAIN_MIN_FLEET && self.net.p.capstone_rt_pilot_count > 0 {
                let count = self.net.p.capstone_rt_pilot_count;
                let mut acc = vec![0.0; pi.len()];
                let mut action_acc = vec![0.0; m * ch.num_steps];
                for seed in 1..=count as u64 {
                    let q = if self.net.p.conditional_headroom_weight > 0.0 {
                        let mut actions = vec![0.0; m * ch.num_steps];
                        let q = congestion_prices_seeded_capture(ch, state, &tk, &self.net, &mut hints, seed, 0, ch.num_steps, &mut actions, None);
                        for (sum, action) in action_acc.iter_mut().zip(actions) { *sum += action / count as f64; }
                        q
                    } else {
                        congestion_prices_seeded(ch, state, &tk, &self.net, &mut hints, seed, 0, ch.num_steps, None)
                    };
                    for (a, b) in acc.iter_mut().zip(q.iter()) { *a += b / count as f64; }
                }
                if self.net.p.conditional_headroom_weight > 0.0 {
                    *self.net.conditional.borrow_mut() = Some(conditional_deliverability(ch, &self.net, &action_acc));
                }
                acc
            } else if r + 1 == rounds && m >= END_DRAIN_MIN_FLEET {
                // G19 run 8: RT sampled over the last 48 steps (multiday/capstone).
                congestion_prices_seeded(ch, state, &tk, &self.net, &mut hints, 1, 48, ch.num_steps, None)
            } else if r + 1 == rounds && m == 60 && self.net.p.rt_pilots && self.net.p.dense_rt_pilot_count > 0 {
                let mut acc = vec![0.0; pi.len()];
                for seed in 1..=self.net.p.dense_rt_pilot_count as u64 {
                    let q = congestion_prices_seeded(ch, state, &tk, &self.net, &mut hints, seed, 0, ch.num_steps, None);
                    for (a, b) in acc.iter_mut().zip(q.iter()) { *a += b / self.net.p.dense_rt_pilot_count as f64; }
                }
                acc
            } else { congestion_prices(ch, state, &tk, &self.net, &mut hints) };
            for (a, b) in pi.iter_mut().zip(pk.iter()) { let d = self.net.p.damp; *a = (1.0 - d) * *a + d * b; }
        }
        if DECISION_HINTS_ON { *self.net.hints.borrow_mut() = hints.clone(); }
        if FLEET_CORRECTION > 0.0 && xv(9) < 1.5 { *self.net.agg.borrow_mut() = Some(aggregate_table(ch, &pi, &self.net)); }
        *self.pi_cur.borrow_mut() = pi.clone();
        let mut tbl = compile_tables_shift(ch, &pi, false, &self.net);
        let (l0, tl) = (xv(7), xv(8) - 1.0);
        if l0 != 1.0 || tl != 0.0 {
            let h = ch.num_steps; let bn = ch.batteries.len();
            for bi in 0..bn { for t in 0..=h {
                let f = l0 * (1.0 + tl * (2.0 * t as f64 / h as f64 - 1.0));
                for si in 0..S { tbl[value_idx(bi, t, si, h)] *= f; }
            } }
        }
        *self.refined.borrow_mut() = Some(tbl);
    }

    fn refit(&self, ch: &Challenge, state: &State) {
        let p = &self.net.p;
        let (t, h) = (state.time_step, ch.num_steps);
        if p.refit_every == 0 || t == 0 || t % p.refit_every != 0 || t + 2 >= h || self.refined.borrow().is_none() { return; }
        let m = ch.batteries.len();
        {
            let plan = self.plan.borrow();
            if let Some((start, soc, last)) = plan.as_ref() {
                let age = t - start;
                if (age + 1) * m <= soc.len() && t - last < xv(13) as usize {
                    let dev: f64 = (0..m).map(|i| (state.socs[i] - soc[age * m + i]).abs()).sum();
                    let one: f64 = ch.batteries.iter().map(|b| 0.5 * DT * (b.power_charge_mw + b.power_discharge_mw)).sum();
                    if dev < xv(12) * one { return; }
                }
            }
        }
        let e = (t + p.refit_window).min(h);
        let mut rec: Vec<f64> = Vec::new();
        let tbl = self.refined.borrow_mut().take().unwrap();
        let mut hints = self.net.hints.borrow().clone();
        if hints.len() != h { hints = vec![Vec::new(); h]; }
        let pk = if xv(11) > 1.5 {
            let q1 = congestion_prices_seeded(ch, state, &tbl, &self.net, &mut hints, 1, 0, e, None);
            let q2 = congestion_prices_seeded(ch, state, &tbl, &self.net, &mut hints, 2, 0, e, None);
            q1.iter().zip(q2.iter()).map(|(a, b)| 0.5 * (a + b)).collect()
        } else { congestion_prices_seeded(ch, state, &tbl, &self.net, &mut hints, 0, 0, e, Some(&mut rec)) };
        let mut pi = self.pi_cur.borrow_mut();
        let w = p.refit_w;
        let thr = p.refit_skip_threshold;
        let mut blended = Vec::with_capacity(m * (e - t));
        let mut skip_mask = Vec::with_capacity(m);
        for i in 0..m {
            let mut unchanged = thr > 0.0;
            for tau in t..e {
                let k = i * h + tau;
                let old = pi[k];
                let value = (1.0 - w) * old + w * pk[k];
                blended.push(value);
                if thr > 0.0 { unchanged &= (value - old).abs() < thr; }
            }
            if thr > 0.0 { skip_mask.push(unchanged); }
        }
        if thr > 0.0 {
            for i in 0..m {
                if !skip_mask[i] {
                    for tau in t..e { pi[i * h + tau] = blended[i * (e - t) + tau - t]; }
                }
            }
        } else {
            for i in 0..m { for tau in t..e { pi[i * h + tau] = blended[i * (e - t) + tau - t]; } }
        }
        let skip = if thr > 0.0 { Some(skip_mask) } else { None };
        let new = compile_range_m(ch, pi.as_slice(), false, &self.net, Some(tbl), t, e, skip.as_deref());
        if DECISION_HINTS_ON { *self.net.hints.borrow_mut() = hints; }
        if FLEET_CORRECTION > 0.0 && xv(9) < 1.5 { let old = self.net.agg.borrow().clone(); let na = aggregate_range(ch, pi.as_slice(), &self.net, old.as_ref(), t, e); *self.net.agg.borrow_mut() = Some(na); }
        *self.plan.borrow_mut() = Some((t, rec, t));
        *self.refined.borrow_mut() = Some(new);
    }

    pub fn act(&self, ch: &Challenge, state: &State) -> Result<Vec<f64>> {
        self.prepare(ch, state);
        self.refit(ch, state);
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
    let left = unsafe { *values.get_unchecked(value_idx(bi, t, j, horizon)) };
    let right = unsafe { *values.get_unchecked(value_idx(bi, t, j + 1, horizon)) };
    left * (1.0 - z) + right * z
}

fn next_soc(soc: f64, action: f64, eta_charge: f64, eta_discharge: f64) -> f64 {
    if action >= 0.0 { soc - DT * action / eta_discharge }
    else { soc - DT * action * eta_charge }
}

/// Candidate power grid size per fleet: small/mid fleets use the full K, large fleets 9.

fn action_at(k: usize, power_charge: f64, power_discharge: f64, kk: usize) -> f64 {
    -power_charge + k as f64 * (power_charge + power_discharge) / (kk - 1) as f64
}

/// `action_at`, or with `zero` and an odd grid: -power_charge .. 0 .. +power_discharge with an exact zero action.
fn action_at_mode(k: usize, power_charge: f64, power_discharge: f64, kk: usize, zero: bool) -> f64 {
    if !zero || kk < 3 || kk % 2 == 0 { return action_at(k, power_charge, power_discharge, kk); }
    let mid = (kk - 1) / 2;
    if k < mid { -power_charge * (mid - k) as f64 / mid as f64 } else { power_discharge * (k - mid) as f64 / mid as f64 }
}

fn pnl(action: f64, price: f64, cap: f64) -> f64 {
    let amp = action.abs();
    action * price * DT - TX * amp * DT - (amp * DT / cap).powi(2)
}

/// Price scenarios (multiplier of DA, weight) for the RT distribution.
fn price_scenarios(ch: &Challenge) -> Vec<(f64, f64)> {
    if !SDP { return vec![(1.0, 1.0)]; }
    let sigma = ch.market.params.volatility * xv(0);
    let rho = (ch.market.params.jump_probability * xv(1)).min(0.9);
    let alpha = ch.market.params.tail_index;
    let mut out: Vec<(f64, f64)> = GH_Z.iter().zip(GH_W.iter())
        .map(|(&z, &w)| (1.0 + sigma * z, (1.0 - rho) * w)).collect();
    // E[X | U in [a,b]] with X = (1-U)^(-1/alpha); preserves the jump mean for alpha > 1.
    let e = 1.0 - 1.0 / alpha;
    let fine: Vec<f64> = JUMP_BINS.to_vec();
    for win in fine.windows(2) {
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
fn aggregate_table(ch: &Challenge, pi: &[f64], net: &Net) -> (Vec<f64>, f64, f64) { aggregate_range(ch, pi, net, None, 0, ch.num_steps) }

fn aggregate_range(ch: &Challenge, pi: &[f64], net: &Net, base: Option<&(Vec<f64>, f64, f64)>, lo_t: usize, hi_t: usize) -> (Vec<f64>, f64, f64) {
    let premium = &net.prem;
    let h = ch.num_steps;
    let m = ch.batteries.len();
    let bats = &ch.batteries;
    let cap: f64 = bats.iter().map(|b| b.capacity_mwh).sum();
    let lo: f64 = bats.iter().map(|b| b.soc_min_mwh).sum();
    let hi: f64 = bats.iter().map(|b| b.soc_max_mwh).sum();
    let ec = bats.iter().map(|b| b.efficiency_charge * b.capacity_mwh).sum::<f64>() / cap;
    let ed = bats.iter().map(|b| b.efficiency_discharge * b.capacity_mwh).sum::<f64>() / cap;
    let scen = &net.scen;
    let mut v = match base { Some(b) => b.0.clone(), None => vec![0.0; (h + 1) * S] };
    let fixed_aggregate = net.p.aggregate_fixed_kernel && net.p.k_eff == 9 && scen.len() == 8;
    let fixed_dense = net.p.aggregate_fixed_kernel && !net.p.zero_anchored_actions && net.p.k_eff == 5 && scen.len() == 8;
    let fixed_baseline = net.p.aggregate_fixed_kernel && !net.p.zero_anchored_actions && net.p.k_eff == 13 && scen.len() == 8;
    let kk = net.p.k_eff;
    let mut fast_weights = [0.0; 8];
    if fixed_aggregate {
        for j in 0..8 { fast_weights[j] = scen[j].1; }
    }
    let grid = |si: usize| lo + (hi - lo) * si as f64 / (S - 1) as f64;
    let mut soc_grid = [0.0; S];
    for si in 0..S { soc_grid[si] = grid(si); }
    if base.is_none() && net.p.aggregate_terminal_salvage > 0.0 && m >= SALVAGE_MIN_FLEET {
        let w0 = h.saturating_sub(SALVAGE_STEPS);
        let tail = (w0..h).map(|t| bats.iter().map(|b| ch.market.day_ahead_prices[t][b.node] * b.capacity_mwh).sum::<f64>() / cap).sum::<f64>() / (h - w0).max(1) as f64;
        for si in 0..S { v[h * S + si] = net.p.aggregate_terminal_salvage * xv(5) * tail * (soc_grid[si] - lo); }
    }
    let interp = |v: &[f64], t: usize, x: f64| -> f64 {
        let w = ((x.clamp(lo, hi) - lo) / (hi - lo) * (S - 1) as f64).clamp(0.0, (S - 1) as f64);
        let j = (w.floor() as usize).min(S - 2);
        let z = w - j as f64;
        v[t * S + j] * (1.0 - z) + v[t * S + j + 1] * z
    };
    // Largest fleet net discharge / charge the lines carry, every MOVE_EVERY steps
    // (exogenous flows change slowly), held in between.
    let mut moves = net.moves.borrow().clone();
    if moves.len() != h {
        moves = vec![(0.0, 0.0); h];
        for t in 0..h {
            moves[t] = if t % MOVE_EVERY == 0 {
                let base = &net.bf[t];
                (fleet_max_move(ch, base, 1.0), fleet_max_move(ch, base, -1.0))
            } else { moves[t - 1] };
        }
        *net.moves.borrow_mut() = moves.clone();
    }
    for t in (lo_t..hi_t).rev() {
        let (pd, pc) = moves[t];
        let mut da = 0.0;
        for (i, b) in bats.iter().enumerate() {
            let shift = if pi.is_empty() { 0.0 } else { pi[i * h + t] / DT };
            da += (ch.market.day_ahead_prices[t][b.node] + premium[t * ch.network.num_nodes + b.node] - shift) * b.capacity_mwh;
        }
        da /= cap;
        if fixed_aggregate {
            let mut fast_actions = [0.0; 9];
            let mut fast_action_cost = [0.0; 9];
            let mut fast_pdt = [[0.0; 8]; 9];
            for k in 0..9 {
                fast_actions[k] = action_at(k, pc, pd, 9);
                fast_action_cost[k] = pnl(fast_actions[k], 0.0, cap);
            }
            let mut fast_soc_deltas = [0.0; 9];
            for k in 0..9 {
                let action = fast_actions[k];
                fast_soc_deltas[k] = if action >= 0.0 { DT * action / ed } else { DT * action * ec };
            }
            for j in 0..8 {
                let price = da * scen[j].0;
                for k in 0..9 { fast_pdt[k][j] = fast_actions[k] * price * DT; }
            }
            for si in 0..S {
                let soc = soc_grid[si];
                let mut cont = [f64::NEG_INFINITY; 9];
                for k in 0..9 {
                    let s2 = soc - fast_soc_deltas[k];
                    if s2 >= lo - 1e-9 && s2 <= hi + 1e-9 {
                        cont[k] = fast_action_cost[k] + interp(&v, t + 1, s2);
                    }
                }
                v[t * S + si] = aggregate_state_value_capstone(&fast_pdt, &cont, &fast_weights);
            }
            continue;
        }
        let _ = m;
        let mut actions = [0.0; K];
        let mut action_costs = [0.0; K];
        if !fixed_aggregate && !fixed_dense && !fixed_baseline {
            for k in 0..kk {
                actions[k] = action_at_mode(k, pc, pd, kk, net.p.zero_anchored_actions);
                action_costs[k] = pnl(actions[k], 0.0, cap);
            }
        }
        let mut dense_actions = [0.0; 5];
        let mut dense_action_cost = [0.0; 5];
        let mut dense_pdt = [[0.0; 8]; 5];
        let mut dense_weights = [0.0; 8];
        if fixed_dense {
            for k in 0..5 {
                dense_actions[k] = action_at(k, pc, pd, 5);
                dense_action_cost[k] = pnl(dense_actions[k], 0.0, cap);
            }
            for j in 0..8 {
                dense_weights[j] = scen[j].1;
                let price = da * scen[j].0;
                for k in 0..5 { dense_pdt[k][j] = dense_actions[k] * price * DT; }
            }
        }
        let baseline_kernel = if fixed_baseline {
            let mut pdt = [[0.0; 8]; 13];
            let mut weights = [0.0; 8];
            for k in 0..13 {
                actions[k] = action_at_mode(k, pc, pd, 13, net.p.zero_anchored_actions);
                action_costs[k] = pnl(actions[k], 0.0, cap);
            }
            for j in 0..8 {
                weights[j] = scen[j].1;
                let price = da * scen[j].0;
                for k in 0..13 { pdt[k][j] = actions[k] * price * DT; }
            }
            Some((pdt, weights))
        } else { None };
        let mut cand: Vec<(f64, f64)> = if fixed_aggregate || fixed_dense || fixed_baseline { Vec::new() } else { Vec::with_capacity(K) };
        for si in 0..S {
            let soc = soc_grid[si];
            if fixed_dense {
                let mut cont = [f64::NEG_INFINITY; 5];
                for k in 0..5 {
                    let s2 = next_soc(soc, dense_actions[k], ec, ed);
                    if s2 >= lo - 1e-9 && s2 <= hi + 1e-9 {
                        cont[k] = dense_action_cost[k] + interp(&v, t + 1, s2);
                    }
                }
                v[t * S + si] = aggregate_state_value_dense(&dense_pdt, &cont, &dense_weights);
                continue;
            }
            if let Some((pdt, weights)) = baseline_kernel.as_ref() {
                let mut cont = [0.0; 13];
                let mut valid = [false; 13];
                for k in 0..13 {
                    let s2 = next_soc(soc, actions[k], ec, ed);
                    if s2 >= lo - 1e-9 && s2 <= hi + 1e-9 {
                        cont[k] = action_costs[k] + interp(&v, t + 1, s2);
                        valid[k] = true;
                    }
                }
                v[t * S + si] = aggregate_state_value_baseline(pdt, &cont, &valid, weights);
                continue;
            }
            cand.clear();
            for k in 0..kk {
                let a = actions[k];
                let s2 = next_soc(soc, a, ec, ed);
                if s2 < lo - 1e-9 || s2 > hi + 1e-9 { continue; }
                cand.push((a, action_costs[k] + interp(&v, t + 1, s2)));
            }
            let mut e = 0.0;
            for &(mult, w) in scen {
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


fn deliverability_from<const PRECOMPUTE_LINES: bool>(ch: &Challenge, bf: &[Vec<f64>]) -> Vec<(f64, f64)> {
    let m = ch.batteries.len();
    if DELIVER_FLOOR >= 1.0 && m > 40 && (END_DRAIN_FLOOR >= 1.0 || m < END_DRAIN_MIN_FLEET) { return vec![(1.0, 1.0); m * ch.num_steps]; }
    deliverability_compute::<PRECOMPUTE_LINES>(ch, bf)
}

fn conditional_deliverability(ch: &Challenge, net: &Net, actions: &[f64]) -> Vec<(f64, f64)> {
    let h = ch.num_steps;
    let m = ch.batteries.len();
    let limits = &ch.network.flow_limits;
    let mut out = vec![(1.0, 1.0); m * h];
    let mut relevant_lines = Vec::with_capacity(limits.len());
    for t in 0..h {
        let line_count = if net.candidate_lines.is_empty() { limits.len() } else { net.candidate_lines[t].len() };
        let mut flow = net.bf[t].clone();
        relevant_lines.clear();
        for li in 0..line_count {
            let l = if net.candidate_lines.is_empty() { li } else { net.candidate_lines[t][li] };
            let row = &net.pm[l * m..(l + 1) * m];
            let mut largest_swing = 0.0_f64;
            for i in 0..m {
                let action = actions[t * m + i];
                let coeff = row[i];
                flow[l] += coeff * action;
                let swing = coeff.abs() * (action.abs() + ch.batteries[i].power_charge_mw.max(ch.batteries[i].power_discharge_mw));
                largest_swing = largest_swing.max(swing);
            }
            let limit = limits[l];
            let roundoff = 1e-10 * limit.max(1.0);
            if flow[l].abs() + largest_swing + roundoff >= limit { relevant_lines.push(l); }
        }
        for i in 0..m {
            let battery = &ch.batteries[i];
            let (mut charge, mut discharge) = (1.0_f64, 1.0_f64);
            for &l in &relevant_lines {
                let coeff = net.pm[l * m + i];
                if coeff.abs() < 1e-12 { continue; }
                let other = flow[l] - coeff * actions[t * m + i];
                let limit = limits[l];
                if other.abs() + coeff.abs() * battery.power_charge_mw.max(battery.power_discharge_mw) < limit { continue; }
                let discharge_room = if coeff > 0.0 { (limit - other) / coeff } else { (limit + other) / -coeff };
                let charge_coeff = -coeff;
                let charge_room = if charge_coeff > 0.0 { (limit - other) / charge_coeff } else { (limit + other) / -charge_coeff };
                discharge = discharge.min((discharge_room / battery.power_discharge_mw).clamp(0.0, 1.0));
                charge = charge.min((charge_room / battery.power_charge_mw).clamp(0.0, 1.0));
            }
            out[i * h + t] = (charge, discharge);
        }
    }
    out
}

fn estimate_price_hedge(ch: &Challenge, first_prices: &[f64], second_prices: &[f64], first_shifts: &[f64], second_shifts: &[f64]) -> Vec<f64> {
    let m = ch.batteries.len();
    let h = ch.num_steps;
    let mut beta = vec![0.0; h];
    for t in 1..h {
        let (mut xx, mut xy, mut n) = (0.0, 0.0, 0usize);
        for i in 0..m {
            let node = ch.batteries[i].node;
            if ch.batteries[..i].iter().any(|b| b.node == node) { continue; }
            let scale = ch.market.day_ahead_prices[t][node].abs().max(50.0);
            let x = (second_prices[i * h + t] - first_prices[i * h + t]) / scale;
            let y = (second_shifts[i * h + t] - first_shifts[i * h + t]) / (DT * scale);
            xx += x * x;
            xy += x * y;
            n += 1;
        }
        let raw = if xx > 1e-12 { xy / xx } else { 0.0 };
        let shrink = xx / (xx + 0.02 * n as f64);
        beta[t] = (raw * shrink).clamp(0.0, 0.8);
    }
    beta
}

fn deliverability_compute<const PRECOMPUTE_LINES: bool>(ch: &Challenge, bf: &[Vec<f64>]) -> Vec<(f64, f64)> {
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
    let relevant_lines: Vec<Vec<usize>> = if PRECOMPUTE_LINES {
        (0..m).map(|bi| (0..lcount).filter(|&l| ptdf[l][ch.batteries[bi].node].abs() >= 0.1 * reaches[bi]).collect()).collect()
    } else { Vec::new() };
    for t in 0..h {
        let base = &bf[t];
        let th_dis: Vec<f64> = (0..lcount).map(|l| room(base[l], d_dis[l], limits[l])).collect();
        let th_chg: Vec<f64> = (0..lcount).map(|l| room(base[l], d_chg[l], limits[l])).collect();
        for (bi, b) in ch.batteries.iter().enumerate() {
            let reach = reaches[bi];
            let (mut tc, mut td) = (1.0_f64, 1.0_f64);
            if PRECOMPUTE_LINES {
                for &l in &relevant_lines[bi] {
                    tc = tc.min(th_chg[l]);
                    td = td.min(th_dis[l]);
                }
            } else {
                for l in 0..lcount {
                    if ptdf[l][b.node].abs() < 0.1 * reach { continue; }
                    tc = tc.min(th_chg[l]);
                    td = td.min(th_dis[l]);
                }
            }
            out[bi * h + t] = (tc, td);
        }
    }
    out
}

fn solo_deliverability<const RECIPROCAL: bool, const SLACK_PRUNE: bool>(ch: &Challenge, bf: &[Vec<f64>]) -> Vec<(f64, f64)> {
    let h = ch.num_steps;
    let m = ch.batteries.len();
    let ptdf = &ch.network.ptdf;
    let limits = &ch.network.flow_limits;
    let mut out = vec![(1.0, 1.0); m * h];
    if RECIPROCAL {
        let mut charge_reciprocals = vec![(0.0, false); m * limits.len()];
        let mut discharge_reciprocals = vec![(0.0, false); m * limits.len()];
        let mut max_solo_flow = if SLACK_PRUNE { vec![0.0; m * limits.len()] } else { Vec::new() };
        for (bi, battery) in ch.batteries.iter().enumerate() {
            for l in 0..limits.len() {
                let coeff = ptdf[l][battery.node];
                let charge_flow = -coeff * battery.power_charge_mw;
                let discharge_flow = coeff * battery.power_discharge_mw;
                let idx = bi * limits.len() + l;
                if SLACK_PRUNE {
                    max_solo_flow[idx] = coeff.abs() * battery.power_charge_mw.max(battery.power_discharge_mw);
                }
                if charge_flow > 1e-9 {
                    charge_reciprocals[idx] = (1.0 / charge_flow, true);
                } else if charge_flow < -1e-9 {
                    charge_reciprocals[idx] = (1.0 / -charge_flow, false);
                }
                if discharge_flow > 1e-9 {
                    discharge_reciprocals[idx] = (1.0 / discharge_flow, true);
                } else if discharge_flow < -1e-9 {
                    discharge_reciprocals[idx] = (1.0 / -discharge_flow, false);
                }
            }
        }
        for t in 0..h {
            for bi in 0..m {
                let mut charge = 1.0_f64;
                let mut discharge = 1.0_f64;
                for l in 0..limits.len() {
                    let idx = bi * limits.len() + l;
                    if SLACK_PRUNE && bf[t][l].abs() + max_solo_flow[idx] < limits[l] {
                        continue;
                    }
                    let (charge_recip, charge_positive) = charge_reciprocals[idx];
                    if charge_recip > 0.0 {
                        let room = if charge_positive { limits[l] - bf[t][l] } else { limits[l] + bf[t][l] };
                        charge = charge.min((room * charge_recip).clamp(0.0, 1.0));
                    }
                    let (discharge_recip, discharge_positive) = discharge_reciprocals[idx];
                    if discharge_recip > 0.0 {
                        let room = if discharge_positive { limits[l] - bf[t][l] } else { limits[l] + bf[t][l] };
                        discharge = discharge.min((room * discharge_recip).clamp(0.0, 1.0));
                    }
                }
                out[bi * h + t] = (charge, discharge);
            }
        }
        return out;
    }
    for t in 0..h {
        for (bi, battery) in ch.batteries.iter().enumerate() {
            let mut charge = 1.0_f64;
            let mut discharge = 1.0_f64;
            for l in 0..limits.len() {
                let coeff = ptdf[l][battery.node];
                let discharge_flow = coeff * battery.power_discharge_mw;
                let charge_flow = -coeff * battery.power_charge_mw;
                if discharge_flow > 1e-9 {
                    discharge = discharge.min(((limits[l] - bf[t][l]) / discharge_flow).clamp(0.0, 1.0));
                } else if discharge_flow < -1e-9 {
                    discharge = discharge.min(((limits[l] + bf[t][l]) / -discharge_flow).clamp(0.0, 1.0));
                }
                if charge_flow > 1e-9 {
                    charge = charge.min(((limits[l] - bf[t][l]) / charge_flow).clamp(0.0, 1.0));
                } else if charge_flow < -1e-9 {
                    charge = charge.min(((limits[l] + bf[t][l]) / -charge_flow).clamp(0.0, 1.0));
                }
            }
            out[bi * h + t] = (charge, discharge);
        }
    }
    out
}

/// Congestion price ($ per MW of injection, per step) for each battery and step
/// along a rollout that uses DA prices as the RT forecast.
/// `hints[t]` carries each step's positive-dual line sides from one rollout round to the next.
fn congestion_prices(ch: &Challenge, st0: &State, values: &[f64], net: &Net, hints: &mut [Vec<(usize, usize)>]) -> Vec<f64> {
    congestion_prices_seeded(ch, st0, values, net, hints, 0, 0, ch.num_steps, None)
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
fn hash_uniform_exact(seed: u64, t: usize, k: usize) -> f64 {
    let mut z = seed.wrapping_mul(0x100000001B3) ^ ((t as u64) << 20) ^ k as u64;
    z = z.wrapping_add(0x9E3779B97F4A7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
    z ^= z >> 31;
    ((z >> 11) as f64 + 0.5) / (1u64 << 53) as f64
}
fn pilot_uniform(seed: u64, t: usize, k: usize, exact: bool) -> f64 {
    if exact { hash_uniform_exact(seed, t, k) } else { hash_uniform(seed, t, k) }
}
/// Seed 0 rolls out on DA; sampled rollouts use correlated RT noise and jumps.
fn congestion_prices_seeded(ch: &Challenge, st0: &State, values: &[f64], net: &Net, hints: &mut [Vec<(usize, usize)>], seed: u64, tail: usize, t_end: usize, rec: Option<&mut Vec<f64>>) -> Vec<f64> {
    congestion_prices_seeded_inner_dispatch(ch, st0, values, net, hints, seed, tail, t_end, rec, None, None)
}

fn congestion_prices_seeded_capture(ch: &Challenge, st0: &State, values: &[f64], net: &Net, hints: &mut [Vec<(usize, usize)>], seed: u64, tail: usize, t_end: usize, actions: &mut Vec<f64>, prices: Option<&mut Vec<f64>>) -> Vec<f64> {
    congestion_prices_seeded_inner_dispatch(ch, st0, values, net, hints, seed, tail, t_end, None, Some(actions), prices)
}

fn congestion_prices_seeded_inner_dispatch(ch: &Challenge, st0: &State, values: &[f64], net: &Net, hints: &mut [Vec<(usize, usize)>], seed: u64, tail: usize, t_end: usize, rec: Option<&mut Vec<f64>>, actions: Option<&mut Vec<f64>>, prices: Option<&mut Vec<f64>>) -> Vec<f64> {
    if net.p.skip_validated_rollout_flow_check && net.p.screen_lines {
        if net.p.pilot_battery_nodes_only { congestion_prices_seeded_inner::<true, true>(ch, st0, values, net, hints, seed, tail, t_end, rec, actions, prices) }
        else { congestion_prices_seeded_inner::<true, false>(ch, st0, values, net, hints, seed, tail, t_end, rec, actions, prices) }
    } else {
        if net.p.pilot_battery_nodes_only { congestion_prices_seeded_inner::<false, true>(ch, st0, values, net, hints, seed, tail, t_end, rec, actions, prices) }
        else { congestion_prices_seeded_inner::<false, false>(ch, st0, values, net, hints, seed, tail, t_end, rec, actions, prices) }
    }
}

fn congestion_prices_seeded_inner<const SKIP_VALIDATED_FLOW_CHECK: bool, const PILOT_BATTERY_NODES_ONLY: bool>(ch: &Challenge, st0: &State, values: &[f64], net: &Net, hints: &mut [Vec<(usize, usize)>], seed: u64, tail: usize, t_end: usize, mut rec: Option<&mut Vec<f64>>, mut actions: Option<&mut Vec<f64>>, mut prices: Option<&mut Vec<f64>>) -> Vec<f64> {
    let premium = &net.prem;
    let h = ch.num_steps;
    let m = ch.batteries.len();
    let battery_nodes = if PILOT_BATTERY_NODES_ONLY { net.pilot_nodes.as_slice() } else { &[] };
    let mut pi = vec![0.0; m * h];
    let mut regime_prices = if net.p.dense_price_aware_dual_smoothing { vec![0.0; m * h] } else { Vec::new() };
    let mut st = st0.clone();
    for t in st0.time_step..t_end {
        if let Some(r) = rec.as_deref_mut() { r.extend_from_slice(&st.socs); }
        if net.p.dense_price_aware_dual_smoothing {
            for i in 0..m { regime_prices[i * h + t] = st.rt_prices[ch.batteries[i].node]; }
        }
        if let Some(captured) = prices.as_deref_mut() {
            for i in 0..m { captured[i * h + t] = st.rt_prices[ch.batteries[i].node]; }
        }
        let hint: &[(usize, usize)] = if ROLLOUT_HINTS { &hints[t] } else { &[] };
        let stride = if t_end < h && xv(10) > 1.5 { xv(10) as usize } else { net.p.roll_stride };
        let lp_result = lp_step_duals(ch, &st, values, net, stride, hint, true);
        let lp_succeeded = lp_result.is_some();
        let (mut u, p, tight) = lp_result
            .unwrap_or((vec![0.0; m], vec![0.0; m], Vec::new()));
        if let Some(captured) = actions.as_deref_mut() {
            for i in 0..m { captured[t * m + i] = u[i]; }
        }
        hints[t] = tight;
        for i in 0..m { pi[i * h + t] = p[i]; }
        if t + 1 >= t_end { break; }
        let mut next = ch.market.day_ahead_prices[t + 1].clone();
        let sampled = (net.p.rt_pilots || net.p.multiday_rt_pilots) && seed > 0 && (tail == 0 || t + 1 + tail >= h);
        if !net.p.rt_pilots && seed > 0 {
            let p = &ch.market.params;
            if tail == 0 {
                for (k, x) in next.iter_mut().enumerate() { *x *= (1.0 + p.volatility * hash_normal(seed, t + 1, k)).max(0.05); }
            } else if t + 1 + tail >= h {
                let zc = hash_normal(seed, t + 1, usize::MAX >> 1);
                for (k, x) in next.iter_mut().enumerate() {
                    let da = *x;
                    *x = da * (1.0 + p.volatility * (0.836660 * zc + 0.547723 * hash_normal(seed, t + 1, k))).max(0.05);
                    if pilot_uniform(seed ^ 0xA5A5, t + 1, k, net.p.pilot_uniform_exact) < p.jump_probability {
                        *x += da * (1.0 - pilot_uniform(seed ^ 0x5A5A, t + 1, k, net.p.pilot_uniform_exact).min(0.999)).powf(-1.0 / p.tail_index);
                    }
                }
            }
        }
        if sampled {
            let params = &ch.market.params;
            let zc = hash_normal(seed, t + 1, usize::MAX >> 1);
            let zeta = hash_normal(seed ^ 0xC0FFEE, t + 1, usize::MAX >> 2).max(0.0);
            let mut congested = vec![false; ch.network.num_nodes];
            if PILOT_BATTERY_NODES_ONLY {
                for (line, &flow) in net.bf[t].iter().enumerate() {
                    let (from, to) = ch.network.lines[line];
                    if !battery_nodes[from] && !battery_nodes[to] { continue; }
                    let probability = (flow.abs() / (ch.network.congestion_threshold * ch.network.flow_limits[line])).powi(10).clamp(0.0, 1.0);
                    if pilot_uniform(seed ^ 0xC0DE, t + 1, line, net.p.pilot_uniform_exact) < probability {
                        if battery_nodes[from] { congested[from] = true; }
                        if battery_nodes[to] { congested[to] = true; }
                    }
                }
                for (k, x) in next.iter_mut().enumerate() {
                    if !battery_nodes[k] { continue; }
                    let da = *x;
                    let mut price = da * (1.0 + params.volatility * (0.836660 * zc + 0.547723 * hash_normal(seed, t + 1, k))).max(0.05);
                    if congested[k] { price += 20.0 * zeta; }
                    if pilot_uniform(seed ^ 0xA5A5, t + 1, k, net.p.pilot_uniform_exact) < params.jump_probability {
                        price += da * (1.0 - pilot_uniform(seed ^ 0x5A5A, t + 1, k, net.p.pilot_uniform_exact).min(0.999)).powf(-1.0 / params.tail_index);
                    }
                    *x = price;
                }
            } else {
                for (line, &flow) in net.bf[t].iter().enumerate() {
                    let probability = (flow.abs() / (ch.network.congestion_threshold * ch.network.flow_limits[line])).powi(10).clamp(0.0, 1.0);
                    if pilot_uniform(seed ^ 0xC0DE, t + 1, line, net.p.pilot_uniform_exact) < probability {
                        let (from, to) = ch.network.lines[line];
                        congested[from] = true;
                        congested[to] = true;
                    }
                }
                for (k, x) in next.iter_mut().enumerate() {
                    let da = *x;
                    let mut price = da * (1.0 + params.volatility * (0.836660 * zc + 0.547723 * hash_normal(seed, t + 1, k))).max(0.05);
                    if congested[k] { price += 20.0 * zeta; }
                    if pilot_uniform(seed ^ 0xA5A5, t + 1, k, net.p.pilot_uniform_exact) < params.jump_probability {
                        price += da * (1.0 - pilot_uniform(seed ^ 0x5A5A, t + 1, k, net.p.pilot_uniform_exact).min(0.999)).powf(-1.0 / params.tail_index);
                    }
                    *x = price;
                }
            }
        }
        if sampled {
            for price in next.iter_mut() { *price = price.clamp(-200.0, 5000.0); }
        } else {
            for (node, price) in next.iter_mut().enumerate() {
                *price = (*price + premium[(t + 1) * ch.network.num_nodes + node]).clamp(-200.0, 5000.0);
            }
        }
        let mut ok = false;
        if SKIP_VALIDATED_FLOW_CHECK && lp_succeeded {
            st = step_state(ch, &st, &u, next);
        } else {
            for _ in 0..4 {
                if flows_ok(ch, net, st.time_step, &u, 1e-6) { st = step_state(ch, &st, &u, next.clone()); ok = true; break; }
                for x in &mut u { *x *= 0.999; }
            }
            if !ok {
                st = step_state(ch, &st, &vec![0.0; m], next);
            }
        }
    }
    // Single-step duals jump between LP vertices; smooth each battery's series.
    let w = net.p.smooth as isize;
    let mut out = vec![0.0; m * h];
    let (lo_t, hi_t) = (st0.time_step as isize, t_end as isize - 1);
    for i in 0..m {
        let node = ch.batteries[i].node;
        for t in lo_t..=hi_t {
            let (a, b) = ((t - w).max(lo_t), (t + w).min(hi_t));
            if net.p.dense_price_aware_dual_smoothing {
                let center_price = regime_prices[i * h + t as usize];
                let scale = 50.0 + 0.15 * center_price.abs();
                let (mut weighted, mut weight_sum) = (0.0, 0.0);
                for k in a..=b {
                    let price_delta = (regime_prices[i * h + k as usize] - center_price).abs();
                    let time_delta = (k - t).abs() as f64;
                    let weight = (-price_delta / scale).exp() / (1.0 + time_delta);
                    weighted += weight * pi[i * h + k as usize];
                    weight_sum += weight;
                }
                if net.p.dense_regime_crossday_smoothing {
                    let center_regime = &hints[t as usize];
                    for matched in [t - 96, t + 96] {
                        if matched < lo_t || matched > hi_t { continue; }
                        let matched_regime = &hints[matched as usize];
                        let intersection = center_regime.iter().filter(|side| matched_regime.contains(side)).count();
                        let union = center_regime.len() + matched_regime.len() - intersection;
                        let similarity = if union == 0 { 1.0 } else { intersection as f64 / union as f64 };
                        if similarity == 0.0 { continue; }
                        let price_delta = (regime_prices[i * h + matched as usize] - center_price).abs();
                        let weight = 0.5 * similarity * (-price_delta / scale).exp();
                        weighted += weight * pi[i * h + matched as usize];
                        weight_sum += weight;
                    }
                }
                out[i * h + t as usize] = weighted / weight_sum;
            } else if net.p.multiday_price_aware_dual_smoothing {
                let center = prices.as_deref().map(|series| series[i * h + t as usize]).unwrap_or(ch.market.day_ahead_prices[t as usize][node]);
                let mut weighted = 0.0;
                let mut weight_sum = 0.0;
                for k in a..=b {
                    let price = prices.as_deref().map(|series| series[i * h + k as usize]).unwrap_or(ch.market.day_ahead_prices[k as usize][node]);
                    let distance = (price - center).abs() / (50.0 + center.abs());
                    let weight = 1.0 / (1.0 + distance * distance);
                    weighted += weight * pi[i * h + k as usize];
                    weight_sum += weight;
                }
                if net.p.multiday_crossday_dual_smoothing {
                    for matched in [t - 96, t + 96] {
                        if matched < lo_t || matched > hi_t { continue; }
                        let matched_price = prices.as_deref().map(|series| series[i * h + matched as usize]).unwrap_or(ch.market.day_ahead_prices[matched as usize][node]);
                        let distance = (matched_price - center).abs() / (50.0 + center.abs());
                        let weight = 0.5 / (1.0 + distance * distance);
                        weighted += weight * pi[i * h + matched as usize];
                        weight_sum += weight;
                    }
                }
                out[i * h + t as usize] = weighted / weight_sum;
            } else if net.p.capstone_crossday_dual_smoothing {
                let center = ch.market.day_ahead_prices[t as usize][node];
                let mut weighted = 0.0;
                let mut weight_sum = 0.0;
                for k in a..=b {
                    let price = ch.market.day_ahead_prices[k as usize][node];
                    let distance = (price - center).abs() / (50.0 + center.abs());
                    let weight = 1.0 / (1.0 + distance * distance);
                    weighted += weight * pi[i * h + k as usize];
                    weight_sum += weight;
                }
                for matched in [t - 96, t + 96] {
                    if matched < lo_t || matched > hi_t { continue; }
                    let matched_price = ch.market.day_ahead_prices[matched as usize][node];
                    let distance = (matched_price - center).abs() / (50.0 + center.abs());
                    let weight = 0.5 / (1.0 + distance * distance);
                    weighted += weight * pi[i * h + matched as usize];
                    weight_sum += weight;
                }
                out[i * h + t as usize] = weighted / weight_sum;
            } else {
                out[i * h + t as usize] = (a..=b).map(|k| pi[i * h + k as usize]).sum::<f64>() / (b - a + 1) as f64;
            }
        }
    }
    out
}

// The exogenous loading at t-1 determines the probability of the congestion
// flag at t. This is pre-revealed public data and is independent of dispatch.
fn congestion_premiums_bf(ch: &Challenge, bf: &[Vec<f64>]) -> Vec<f64> {
    let n = ch.network.num_nodes;
    let mut premiums = vec![0.0; ch.num_steps * n];
    for t in 1..ch.num_steps {
        let flows = &bf[t - 1];
        let mut survival = vec![1.0_f64; n];
        for (line, &flow) in flows.iter().enumerate() {
            let p = (flow.abs() / (ch.network.congestion_threshold * ch.network.flow_limits[line]))
                .powi(10).clamp(0.0, 1.0);
            let (a, b) = ch.network.lines[line];
            survival[a] *= 1.0 - p;
            survival[b] *= 1.0 - p;
        }
        for node in 0..n {
            premiums[t * n + node] = (1.0 - survival[node]) * 20.0 / (2.0 * std::f64::consts::PI).sqrt();
        }
    }
    premiums
}


/// Expected value at one SOC state: sum over price scenarios j of w_j * max_k(act_k * pdt_j + cont_k).
/// Fixed sizes so the loops unroll into straight-line code (no per-iteration basic blocks).
#[inline(always)]
fn state_value<const KP: usize, const NS: usize, const ENDPOINT_FEASIBLE: bool>(action_prices: &[[f64; NS]; KP], cont: &[f64; KP], w: &[f64; NS]) -> f64 {
    // Candidate-major: one broadcast line per candidate against all scenario prices,
    // so the max/accumulate loops run lane-wise over the scenarios.
    let mut best = [0.0_f64; NS];
    for j in 0..NS { best[j] = action_prices[0][j] + cont[0]; }
    for k in 1..KP {
        let c = cont[k];
        for j in 0..NS {
            let v = action_prices[k][j] + c;
            best[j] = if v > best[j] { v } else { best[j] };
        }
    }
    let mut expected = 0.0;
    if ENDPOINT_FEASIBLE {
        for j in 0..NS { expected += w[j] * best[j]; }
    } else {
        for j in 0..NS { expected += w[j] * if best[j] < -1e290 { 0.0 } else { best[j] }; }
    }
    expected
}

#[inline(always)]
fn aggregate_state_value_capstone(pdt: &[[f64; 8]; 9], cont: &[f64; 9], weights: &[f64; 8]) -> f64 {
    let mut best = [f64::NEG_INFINITY; 8];
    for k in 0..9 {
        if cont[k] == f64::NEG_INFINITY { continue; }
        for j in 0..8 {
            let value = pdt[k][j] + cont[k];
            best[j] = best[j].max(value);
        }
    }
    let mut expected = 0.0;
    for j in 0..8 { expected += weights[j] * if best[j].is_finite() { best[j] } else { 0.0 }; }
    expected
}

#[inline(always)]
fn aggregate_state_value_dense(pdt: &[[f64; 8]; 5], cont: &[f64; 5], weights: &[f64; 8]) -> f64 {
    let mut best = [f64::NEG_INFINITY; 8];
    for k in 0..5 {
        if !cont[k].is_finite() { continue; }
        for j in 0..8 {
            let value = pdt[k][j] + cont[k];
            best[j] = best[j].max(value);
        }
    }
    let mut expected = 0.0;
    for j in 0..8 { expected += weights[j] * if best[j].is_finite() { best[j] } else { 0.0 }; }
    expected
}

#[inline(always)]
fn aggregate_state_value_baseline(pdt: &[[f64; 8]; 13], cont: &[f64; 13], valid: &[bool; 13], weights: &[f64; 8]) -> f64 {
    let mut best = [f64::NEG_INFINITY; 8];
    for k in 0..13 {
        if !valid[k] { continue; }
        for j in 0..8 {
            let value = pdt[k][j] + cont[k];
            best[j] = best[j].max(value);
        }
    }
    let mut expected = 0.0;
    for j in 0..8 { expected += weights[j] * if best[j].is_finite() { best[j] } else { 0.0 }; }
    expected
}

/// One battery, one step: all S SOC states.
#[inline(always)]
fn step_states<const KP: usize, const NS: usize, const ST: usize, const ENDPOINT_FEASIBLE: bool>(
    vn: &[f64; S], out: &mut [f64], w0s: &[f64; S], ak: &[f64; KP], pk: &[f64; KP], dwk: &[f64; KP],
    wmin: f64, wmax: f64, pdt: &[f64; NS], wt: &[f64; NS],
) {
    let mut action_prices = [[0.0_f64; NS]; KP];
    for k in 0..KP {
        for j in 0..NS { action_prices[k][j] = ak[k] * pdt[j]; }
    }
    for si in (0..S).step_by(ST) {
        let w0 = w0s[si];
        let mut cont = [0.0_f64; KP];
        let all_valid = ENDPOINT_FEASIBLE && w0 + dwk[0] <= wmax && w0 + dwk[KP - 1] >= wmin;
        if all_valid {
            for k in 0..KP {
                let w = w0 + dwk[k];
                let wc = if w < 0.0 { 0.0 } else if w > (S - 1) as f64 { (S - 1) as f64 } else { w };
                let ji = wc as usize;
                let j = if ji > S - 2 { S - 2 } else { ji };
                let z = wc - j as f64;
                cont[k] = pk[k] + (vn[j] * (1.0 - z) + vn[j + 1] * z);
            }
        } else {
            for k in 0..KP {
                let w = w0 + dwk[k];
                let valid = w >= wmin && w <= wmax;
                if valid {
                    let wc = if w < 0.0 { 0.0 } else if w > (S - 1) as f64 { (S - 1) as f64 } else { w };
                    let ji = wc as usize;
                    let j = if ji > S - 2 { S - 2 } else { ji };
                    let z = wc - j as f64;
                    cont[k] = pk[k] + (vn[j] * (1.0 - z) + vn[j + 1] * z);
                } else {
                    cont[k] = -1e300;
                }
            }
        }
        out[si] = state_value::<KP, NS, ENDPOINT_FEASIBLE>(&action_prices, &cont, wt);
    }
    if ST == 2 { for i in (1..S - 1).step_by(2) { out[i] = 0.5 * (out[i - 1] + out[i + 1]); } }
}

fn compile_tables_shift(ch: &Challenge, pi: &[f64], coarse: bool, net: &Net) -> Vec<f64> {
    compile_range(ch, pi, coarse, net, None, 0, ch.num_steps)
}

fn compile_range(ch: &Challenge, pi: &[f64], coarse: bool, net: &Net, base: Option<Vec<f64>>, lo_t: usize, hi_t: usize) -> Vec<f64> { compile_range_m(ch, pi, coarse, net, base, lo_t, hi_t, None) }

fn compile_range_m(ch: &Challenge, pi: &[f64], coarse: bool, net: &Net, base: Option<Vec<f64>>, lo_t: usize, hi_t: usize, skip: Option<&[bool]>) -> Vec<f64> {
    if net.p.endpoint_feasible_fastpath {
        compile_range_m_impl::<true>(ch, pi, coarse, net, base, lo_t, hi_t, skip)
    } else {
        compile_range_m_impl::<false>(ch, pi, coarse, net, base, lo_t, hi_t, skip)
    }
}

fn compile_range_m_impl<const ENDPOINT_FEASIBLE: bool>(ch: &Challenge, pi: &[f64], coarse: bool, net: &Net, base: Option<Vec<f64>>, lo_t: usize, hi_t: usize, skip: Option<&[bool]>) -> Vec<f64> {
    let h = ch.num_steps;
    let m = ch.batteries.len();
    let scen = &net.scen;
    let scenario_mean = if net.p.pilot_price_hedge > 0.0 { scen.iter().map(|(m, w)| m * w).sum::<f64>() } else { 0.0 };
    let price_hedge = if net.p.pilot_price_hedge > 0.0 { net.price_hedge.borrow().clone() } else { None };
    let adjusted_multipliers: Vec<[f64; 8]> = (0..h).map(|t| {
        let beta = price_hedge.as_ref().map(|v| (v[t] * net.p.pilot_price_hedge).clamp(0.0, 0.8)).unwrap_or(0.0);
        let mut multipliers = [0.0_f64; 8];
        for (i, &(mult, _)) in scen.iter().enumerate() {
            multipliers[i] = if beta > 0.0 { scenario_mean + (1.0 - beta) * (mult - scenario_mean) } else { mult };
        }
        multipliers
    }).collect();
    let premium = &net.prem;
    let deliver = &net.deliver;
    let solo = &net.solo;
    let has_base = base.is_some();
    let conditional_guard = net.conditional.borrow();
    let conditional = if net.p.conditional_headroom_weight > 0.0 { conditional_guard.as_ref() } else { None };
    let mut values = match base { Some(b) => b, None => vec![0.0; m * (h + 1) * S] };
    let kk = if coarse { net.p.k_coarse } else { net.p.k_eff };
    let spike_min = net.p.spike_min;
    let solo_charge_floor = net.p.solo_charge_floor.unwrap_or(net.p.solo_power_floor);
    let solo_discharge_floor = net.p.solo_discharge_floor.unwrap_or(net.p.solo_power_floor);
    let reps = &net.table_reps;
    for (bi, battery) in ch.batteries.iter().enumerate() {
        if skip.map_or(false, |sk| sk[bi]) { continue; }
        if reps[bi] != bi && (pi.is_empty() || (0..h).all(|t| pi[bi * h + t] == pi[reps[bi] * h + t])) {
            let r = reps[bi];
            let ratio = battery.capacity_mwh / ch.batteries[r].capacity_mwh;
            for t in lo_t..=hi_t { for si in 0..S { values[value_idx(bi, t, si, h)] = ratio * values[value_idx(r, t, si, h)]; } }
            continue;
        }
        let cap = battery.capacity_mwh;
        let lo = battery.soc_min_mwh;
        let hi = battery.soc_max_mwh;
        let (glo, ghi) = (cap * 0.10, cap * 0.90);
        if !has_base && SALVAGE > 0.0 && m >= net.p.table_salvage_min_fleet {
            let w0 = h.saturating_sub(SALVAGE_STEPS);
            let tail = (w0..h).map(|t| ch.market.day_ahead_prices[t][battery.node]).sum::<f64>() / (h - w0).max(1) as f64;
            let salvage_headroom = if net.p.capstone_terminal_conditional_salvage {
                conditional.as_ref().map(|headroom| {
                    (w0..h).map(|t| {
                        let prev = headroom[bi * h + t.saturating_sub(1)].1;
                        let curr = headroom[bi * h + t].1;
                        let next = headroom[bi * h + (t + 1).min(h - 1)].1;
                        0.25 * (prev + next) + 0.5 * curr
                    }).sum::<f64>() / (h - w0).max(1) as f64
                }).unwrap_or(1.0)
            } else { 1.0 };
            for si in 0..S {
                let soc = glo + (ghi - glo) * si as f64 / (S - 1) as f64;
                values[value_idx(bi, h, si, h)] = net.p.table_terminal_salvage_scale * SALVAGE * xv(5) * tail * salvage_headroom * (soc - lo).max(0.0);
            }
        }
        let scale = (S - 1) as f64 / (ghi - glo);
        let mut w0s = [0.0_f64; S];
        for si in 0..S { w0s[si] = (lo + (hi - lo) * si as f64 / (S - 1) as f64 - glo) * scale; }
        let wmin = (lo - 1e-9 - glo) * scale;
        let wmax = (hi + 1e-9 - glo) * scale;
        let mut key = (f64::NAN, f64::NAN);
        let mut land = Box::new(LandTr::empty());
        let mut ak = [0.0_f64; K];
        let mut pk = [0.0_f64; K];
        let mut dwk = [0.0_f64; K];
        for t in (lo_t..hi_t).rev() {
            let da = ch.market.day_ahead_prices[t][battery.node];
            let shift = if pi.is_empty() { 0.0 } else { pi[bi * h + t] / DT };
            let (tc, td) = deliver[bi * h + t];
            let (tc, td) = if let Some(conditional) = conditional.as_ref() {
                let weight = net.p.conditional_headroom_weight.clamp(0.0, 1.0);
                let (cc, cd) = if net.p.capstone_smooth_conditional_headroom {
                    let prev = conditional[bi * h + t.saturating_sub(1)];
                    let curr = conditional[bi * h + t];
                    let next = conditional[bi * h + (t + 1).min(h - 1)];
                    (0.25 * (prev.0 + next.0) + 0.5 * curr.0,
                     0.25 * (prev.1 + next.1) + 0.5 * curr.1)
                } else {
                    conditional[bi * h + t]
                };
                ((1.0 - weight) * tc + weight * cc, (1.0 - weight) * td + weight * cd)
            } else { (tc, td) };
            let floor = if m >= END_DRAIN_MIN_FLEET && t + END_DRAIN_STEPS >= h { END_DRAIN_FLOOR } else if m >= END_DRAIN_MIN_FLEET { DELIVER_FLOOR_CAP } else if m <= 40 { DELIVER_FLOOR_MID } else { DELIVER_FLOOR };
            let base_pc = battery.power_charge_mw * (floor + (1.0 - floor) * tc);
            let base_pd = battery.power_discharge_mw * (floor + (1.0 - floor) * td);
            let (pc, pd) = if let Some(solo) = solo {
                let (solo_charge, solo_discharge) = solo[bi * h + t];
                let solo_discharge_floor = net.p.solo_discharge_floor_window
                    .filter(|&(start, end, _)| t >= start && t < end)
                    .map(|(_, _, floor)| floor)
                    .unwrap_or(solo_discharge_floor);
                if net.p.dual_headroom_scale != 0.0 && !pi.is_empty() {
                    let bias = (net.p.dual_headroom_scale * shift / (da.abs() + 50.0)).clamp(-1.0, 1.0);
                    let charge_headroom = (solo_charge * (1.0 + bias)).clamp(0.0, 1.0);
                    let discharge_headroom = (solo_discharge * (1.0 - bias)).clamp(0.0, 1.0);
                    (base_pc * (solo_charge_floor + (1.0 - solo_charge_floor) * charge_headroom),
                     base_pd * (solo_discharge_floor + (1.0 - solo_discharge_floor) * discharge_headroom))
                } else {
                    (base_pc * (solo_charge_floor + (1.0 - solo_charge_floor) * solo_charge),
                     base_pd * (solo_discharge_floor + (1.0 - solo_discharge_floor) * solo_discharge))
                }
            } else { (base_pc, base_pd) };
            if (pc, pd) != key {
                key = (pc, pd);
                for k in 0..kk {
                    let a = action_at_mode(k, pc, pd, kk, net.p.zero_anchored_actions);
                    ak[k] = a;
                    pk[k] = pnl(a, 0.0, cap);
                    let ds = if a >= 0.0 { -DT * a / battery.efficiency_discharge } else { -DT * a * battery.efficiency_charge };
                    dwk[k] = ds * scale;
                }
            }
            let next = value_idx(bi, t + 1, 0, h);
            let output = value_idx(bi, t, 0, h);
            let (prior, continuation) = values.split_at_mut(next);
            let vn: &[f64; S] = continuation[..S].try_into().unwrap();
            let out = &mut prior[output..output + S];
            let prem = premium[t * ch.network.num_nodes + battery.node];
            let probability = (prem / 7.978845608028654).clamp(0.0, 1.0);
            let three = probability > spike_min;
            let adjusted_multipliers = &adjusted_multipliers[t];
            // Dispatch on (candidates, scenarios): fixed sizes give straight-line inner code.
            let half = (coarse && net.p.coarse_half) || (has_base && t >= lo_t + net.p.far_after);
            macro_rules! run { ($kp:literal, $ns:literal, $pdt:expr, $wt:expr) => {{
                let (akk, pkk, dwkk) = (to_arr::<$kp>(&ak), to_arr::<$kp>(&pk), to_arr::<$kp>(&dwk));
                macro_rules! step { ($st:literal) => {
                    step_states::<$kp, $ns, $st, ENDPOINT_FEASIBLE>(vn, out, &w0s, &akk, &pkk, &dwkk, wmin, wmax, to_arr::<$ns>($pdt), to_arr::<$ns>($wt))
                }}
                if half { step!(2); } else { step!(1); }
            }}}
            macro_rules! dispatch { ($ns:literal, $pdt:expr, $wt:expr) => {{
                match kk {
                    5 => run!(5, $ns, $pdt, $wt),
                    7 => run!(7, $ns, $pdt, $wt),
                    9 => run!(9, $ns, $pdt, $wt),
                    13 => run!(13, $ns, $pdt, $wt),
                    3 => run!(3, $ns, $pdt, $wt),
                    11 => run!(11, $ns, $pdt, $wt),
                    17 => run!(17, $ns, $pdt, $wt),
                    25 => run!(25, $ns, $pdt, $wt),
                    _ => run!(9, $ns, $pdt, $wt),
                }
            }}}
            if three {
                let fine = net.p.landing_actions && net.p.spike_fine;
                let spikes3 = [(0.0, 1.0 - 0.5 * probability), (9.1972445857, 0.3413447460685429 * probability), (30.5027055232, 0.1586552539314571 * probability)];
                let spikes4 = [(0.0, 1.0 - 0.5 * probability), (20.0 * 0.324737, 0.25 * probability), (20.0 * 1.073178, 0.2 * probability), (20.0 * 2.062712, 0.05 * probability)];
                let spikes: &[(f64, f64)] = if fine { &spikes4 } else { &spikes3 };
                let mut pdt = [0.0_f64; 32];
                let mut wt = [0.0_f64; 32];
                let mut ns = 0usize;
                for (i, &(_, weight)) in scen.iter().enumerate() { for &(spike, spike_weight) in spikes {
                    pdt[ns] = ((da * adjusted_multipliers[i] + spike).clamp(-200.0, 5000.0) - shift) * DT;
                    wt[ns] = weight * spike_weight;
                    ns += 1;
                }}
                if net.p.landing_actions && (lo - glo).abs() < 1e-9 && (hi - ghi).abs() < 1e-9 {
                    if land.key != (pc, pd) { land.build(lo, hi, glo, ghi, cap, battery.efficiency_charge, battery.efficiency_discharge, pc, pd, kk); }
                    if fine { landing_step::<32>(&land, vn, out, to_arr::<32>(&pdt), to_arr::<32>(&wt)); } else { landing_step::<24>(&land, vn, out, to_arr::<24>(&pdt), to_arr::<24>(&wt)); }
                } else {
                    dispatch!(24, &pdt[..24], &wt[..24]);
                }
            } else {
                let mut pdt = [0.0_f64; 8];
                let mut wt = [0.0_f64; 8];
                let mut ns = 0usize;
                for (i, &(_, weight)) in scen.iter().enumerate() {
                    pdt[ns] = ((da * adjusted_multipliers[i] + prem).clamp(-200.0, 5000.0) - shift) * DT;
                    wt[ns] = weight * 1.0_f64;
                    ns += 1;
                }
                if net.p.landing_actions && (lo - glo).abs() < 1e-9 && (hi - ghi).abs() < 1e-9 {
                    if land.key != (pc, pd) { land.build(lo, hi, glo, ghi, cap, battery.efficiency_charge, battery.efficiency_discharge, pc, pd, kk); }
                    landing_step::<8>(&land, vn, out, to_arr::<8>(&pdt), to_arr::<8>(&wt));
                } else {
                    dispatch!(8, &pdt, &wt);
                }
            }
        }
    }
    values
}


/// Landing-action transitions for one (pc, pd) power limit pair: per SOC node, candidate actions that land
/// exactly on SOC grid nodes (plus the power-limited extremes), their friction P&L and V-grid interpolation.
struct LandTr { key: (f64, f64), n: [usize; S], a: [[f64; K]; S], p: [[f64; K]; S], j: [[u8; K]; S], z: [[f64; K]; S] }

impl LandTr {
    fn empty() -> Self { LandTr { key: (f64::NAN, f64::NAN), n: [0; S], a: [[0.0; K]; S], p: [[0.0; K]; S], j: [[0; K]; S], z: [[0.0; K]; S] } }
    fn build(&mut self, lo: f64, hi: f64, glo: f64, ghi: f64, cap: f64, ec: f64, ed: f64, pc: f64, pd: f64, kmax: usize) {
        self.key = (pc, pd);
        let gstep = (hi - lo) / (S - 1) as f64;
        let kmax = kmax.min(K);
        let cell = |x: f64| -> (u8, f64) {
            let w = ((x.clamp(glo, ghi) - glo) / (ghi - glo) * (S - 1) as f64).clamp(0.0, (S - 1) as f64);
            let j = (w.floor() as usize).min(S - 2);
            (j as u8, w - j as f64)
        };
        // Exact grid node: the SOC grid and the V grid coincide when lo==glo and hi==ghi.
        let node = |g: usize| -> (u8, f64) { if g == S - 1 { ((S - 2) as u8, 1.0) } else { (g as u8, 0.0) } };
        for si in 0..S {
            let soc = lo + gstep * si as f64;
            let smax = (soc + pc * DT * ec).min(hi);
            let smin = (soc - pd * DT / ed).max(lo);
            let mut n = 0usize;
            macro_rules! push { ($a:expr, $jz:expr) => {{ let aa = $a; let (jj, zz) = $jz; self.a[si][n] = aa; self.p[si][n] = pnl(aa, 0.0, cap); self.j[si][n] = jj; self.z[si][n] = zz; n += 1; }} }
            if smax > soc + 1e-12 { push!(-(smax - soc) / (DT * ec), cell(smax)); }
            let up = (((smax - lo) / gstep).ceil() as usize).min(S - 1);
            for g in (si + 1..=up).rev() {
                if lo + gstep * (g as f64) < smax - 1e-12 && n < kmax - 1 { push!(-((g - si) as f64 * gstep) / (DT * ec), node(g)); }
            }
            push!(0.0, node(si));
            let dn = (((smin - lo) / gstep).floor().max(0.0)) as usize;
            for g in (dn..si).rev() {
                if lo + gstep * (g as f64) > smin + 1e-12 && n < kmax - 1 { push!(((si - g) as f64 * gstep) * ed / DT, node(g)); }
            }
            if smin < soc - 1e-12 && n < kmax { push!((soc - smin) * ed / DT, cell(smin)); }
            self.n[si] = n;
        }
    }
}

/// One backward step with cached landing transitions. `pdt` = scenario price * DT; candidate-major lane-wise max over scenarios.
#[inline(always)]
fn landing_step<const NS: usize>(tr: &LandTr, vn: &[f64; S], out: &mut [f64], pdt: &[f64; NS], wt: &[f64; NS]) {
    for si in 0..S {
        let n = tr.n[si];
        let mut best = [f64::NEG_INFINITY; NS];
        for k in 0..n {
            let (j, z) = (tr.j[si][k] as usize, tr.z[si][k]);
            let c = tr.p[si][k] + (vn[j] * (1.0 - z) + vn[j + 1] * z);
            let a = tr.a[si][k];
            for s in 0..NS { let v = a * pdt[s] + c; best[s] = if v > best[s] { v } else { best[s] }; }
        }
        let mut expected = 0.0;
        for s in 0..NS { expected += wt[s] * if best[s].is_finite() { best[s] } else { 0.0 }; }
        out[si] = expected;
    }
}

#[inline(always)]
fn to_arr<const N: usize>(s: &[f64]) -> &[f64; N] { s[..N].try_into().unwrap() }

fn choose_requests(ch: &Challenge, state: &State, values: &[f64], net: &Net) -> (Vec<f64>, Vec<f64>) {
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
        let kk = net.p.k_eff;
        for k in 0..kk {
            let a = action_at_mode(k, battery.power_charge_mw, battery.power_discharge_mw, kk, net.p.zero_anchored_actions);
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
struct Net {
    p: Params,
    agg: std::cell::RefCell<Option<(Vec<f64>, f64, f64)>>,
    hints: std::cell::RefCell<Vec<Vec<(usize, usize)>>>,
    eg_rows: std::cell::RefCell<Vec<(u8, usize, usize, usize)>>,
    pm: Vec<f64>,
    bf: Vec<Vec<f64>>,
    candidate_lines: Vec<Vec<usize>>,
    aggregate_flow_nodes: bool,
    battery_flow_node: Vec<usize>,
    pm_nodes: Vec<f64>,
    flow_node_count: usize,
    prem: Vec<f64>,
    pilot_nodes: Vec<bool>,
    conditional: std::cell::RefCell<Option<Vec<(f64, f64)>>>,
    price_hedge: std::cell::RefCell<Option<Vec<f64>>>,
    moves: std::cell::RefCell<Vec<(f64, f64)>>,
    deliver: Vec<(f64, f64)>,
    solo: Option<Vec<(f64, f64)>>,
    scen: Vec<(f64, f64)>,
    table_reps: Vec<usize>,
}

impl Net {
    fn new(ch: &Challenge, p: Params) -> Self {
        let m = ch.batteries.len();
        let lcount = ch.network.flow_limits.len();
        let q = |x: f64| (x * 1e6).round() as i64;
        let class = |b: &Battery| (b.node, q(b.power_charge_mw / b.capacity_mwh), q(b.power_discharge_mw / b.capacity_mwh), q(b.efficiency_charge), q(b.efficiency_discharge), q(b.soc_min_mwh / b.capacity_mwh), q(b.soc_max_mwh / b.capacity_mwh));
        let table_reps: Vec<usize> = (0..m).map(|i| if TABLE_REUSE && p.reuse_normalized_tables { (0..i).find(|&j| class(&ch.batteries[j]) == class(&ch.batteries[i])).unwrap_or(i) } else { i }).collect();
        let pilot_nodes = if p.pilot_battery_nodes_only {
            let mut nodes = vec![false; ch.network.num_nodes];
            for battery in &ch.batteries { nodes[battery.node] = true; }
            nodes
        } else { Vec::new() };
        let mut pm = vec![0.0; lcount * m];
        for l in 0..lcount {
            for (i, b) in ch.batteries.iter().enumerate() { pm[l * m + i] = ch.network.ptdf[l][b.node]; }
        }
        let mut flow_nodes = Vec::new();
        let mut battery_flow_node = Vec::new();
        if p.aggregate_flow_nodes {
            for b in &ch.batteries {
                let j = flow_nodes.iter().position(|&node| node == b.node).unwrap_or_else(|| {
                    flow_nodes.push(b.node);
                    flow_nodes.len() - 1
                });
                battery_flow_node.push(j);
            }
        }
        let aggregate_flow_nodes = p.aggregate_flow_nodes && flow_nodes.len() * 20 <= m * 19;
        let flow_node_count = if aggregate_flow_nodes { flow_nodes.len() } else { 0 };
        let mut pm_nodes = Vec::new();
        if aggregate_flow_nodes {
            pm_nodes.reserve(lcount * flow_node_count);
            for l in 0..lcount {
                for &node in &flow_nodes { pm_nodes.push(ch.network.ptdf[l][node]); }
            }
        }
        let bf: Vec<Vec<f64>> = (0..ch.num_steps).map(|t| ch.network.compute_flows(&ch.exogenous_injections[t])).collect();
        let candidate_lines = if p.screen_lines || p.screen_endgame_lines || p.fast_roll_validate_lines {
            let max_move: Vec<f64> = (0..lcount).map(|l| {
                ch.batteries.iter().enumerate().map(|(i, b)| pm[l * m + i].abs() * b.power_charge_mw.max(b.power_discharge_mw)).sum()
            }).collect();
            (0..ch.num_steps).map(|t| {
                (0..lcount).filter(|&l| {
                    bf[t][l].abs() + max_move[l] >= ch.network.flow_limits[l] - 1e-6 * ch.network.flow_limits[l].max(1.0)
                }).collect()
            }).collect()
        } else { Vec::new() };
        let mut prem = congestion_premiums_bf(ch, &bf); for v in prem.iter_mut() { *v *= xv(2); }
        let scen = price_scenarios(ch);
        let deliver = if p.precompute_deliverability_lines {
            deliverability_from::<true>(ch, &bf)
        } else { deliverability_from::<false>(ch, &bf) };
        let solo = if p.solo_power_floor < 1.0 || p.solo_discharge_floor.is_some() {
            Some(if p.solo_reciprocal {
                if p.solo_slack_prune { solo_deliverability::<true, true>(ch, &bf) } else { solo_deliverability::<true, false>(ch, &bf) }
            } else { solo_deliverability::<false, false>(ch, &bf) })
        } else { None };
        Net { p, agg: std::cell::RefCell::new(None), hints: std::cell::RefCell::new(Vec::new()), eg_rows: std::cell::RefCell::new(Vec::new()), pm, bf, candidate_lines, aggregate_flow_nodes, battery_flow_node, pm_nodes, flow_node_count, prem, pilot_nodes, conditional: std::cell::RefCell::new(None), price_hedge: std::cell::RefCell::new(None), deliver, solo, scen, table_reps, moves: std::cell::RefCell::new(Vec::new()) }
    }
}

/// Exact step LP: per-battery segment variables over V's SOC grid with piecewise-linear
/// cycling degradation, |line flow| <= limit. Returns the LP action, or None when
/// the zero action is already infeasible.
fn lp_step(ch: &Challenge, st: &State, values: &[f64], net: &Net) -> Option<Vec<f64>> {
    let hints = net.hints.borrow();
    let hint = hints.get(st.time_step).map(Vec::as_slice).unwrap_or(&[]);
    let stride = net.p.main_stride;
    lp_step_duals(ch, st, values, net, stride, hint, !net.p.skip_decision_lp_duals).map(|(u, _, _)| u)
}


/// lp_step plus each battery's congestion price: sum over generated line sides of
/// dual x signed PTDF ($ per MW of injection this step).
/// `hint`: line sides (line, side 0 = +, 1 = -) to add before generation starts; valid
/// rows, so the optimum is unchanged. Also returns the sides with a positive dual.
fn lp_step_duals(ch: &Challenge, st: &State, values: &[f64], net: &Net, stride: usize, hint: &[(usize, usize)], collect_duals: bool)
    -> Option<(Vec<f64>, Vec<f64>, Vec<(usize, usize)>)> {
    let m = ch.batteries.len();
    let t = st.time_step;
    let h = ch.num_steps;
    let lamt = xv(3) * (1.0 + (xv(4) - 1.0) * (2.0 * t as f64 / h as f64 - 1.0));
    let lcount = ch.network.flow_limits.len();
    let base: &Vec<f64> = &net.bf[t];
    let max_segments = m * 2 * (S + 1);
    let (mut c, mut ub, mut owner) = (Vec::with_capacity(max_segments), Vec::with_capacity(max_segments), Vec::with_capacity(max_segments));
    // F1: common correction delta = aggregate marginal value at the fleet SOC minus
    // the capacity-weighted mean of the batteries' own marginal values.
    let delta = net.agg.borrow().as_ref().map(|(av, alo, ahi)| {
        let tot: f64 = st.socs.iter().sum();
        let span = (ahi - alo) / (S - 1) as f64;
        let ai = |x: f64| -> f64 {
            let w = ((x.clamp(*alo, *ahi) - alo) / (ahi - alo) * (S - 1) as f64).clamp(0.0, (S - 1) as f64);
            let j = (w.floor() as usize).min(S - 2);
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
        FLEET_CORRECTION * xv(6) * (lam - num / capsum)
    }).unwrap_or(0.0);
    // Reused buffers: grid points ascending, then s0 -> grid points -> send with V cached.
    let mut grid: Vec<f64> = Vec::with_capacity(S);
    let mut pts: Vec<f64> = Vec::with_capacity(S + 2);
    let mut vs: Vec<f64> = Vec::with_capacity(S + 2);
    for (i, b) in ch.batteries.iter().enumerate() {
        let cap = b.capacity_mwh;
        let (lo, hi) = st.action_bounds[i];
        let s0 = st.socs[i];
        let p = st.rt_prices[b.node];
        let spread_bias = if net.p.dense_spread_water_bias || net.p.capstone_duration_matched_water { 0.2 } else { net.p.spread_water_bias };
        let water_scale = if spread_bias != 0.0 {
            let forward_window = if net.p.capstone_duration_matched_water {
                let discharge_step_energy = (b.power_discharge_mw * DT).max(1e-9);
                (((s0 - b.soc_min_mwh).max(0.0) * b.efficiency_discharge / discharge_step_energy)
                    .ceil() as usize)
                    .clamp(1, 32)
            } else if net.p.multiday_duration_matched_water {
                let discharge_step = b.power_discharge_mw * DT / b.efficiency_discharge;
                (((s0 - cap * 0.10).max(0.0) / discharge_step).ceil() as usize).clamp(1, 24)
            } else if net.p.dense_duration_matched_water {
                let discharge_step_energy = (b.power_discharge_mw * DT).max(1e-9);
                (((s0 - b.soc_min_mwh).max(0.0) * b.efficiency_discharge / discharge_step_energy)
                    .round() as usize)
                    .clamp(4, 32)
            } else { 8 };
            let fwd_end = (t + 1 + forward_window).min(h);
            let fwd_count = (fwd_end - (t + 1)).max(1);
            let mut forward = 0.0;
            for forward_t in t + 1..fwd_end {
                forward += ch.market.day_ahead_prices[forward_t][b.node];
            }
            if fwd_count == 1 && fwd_end == t + 1 {
                forward = ch.market.day_ahead_prices[t][b.node];
            } else {
                forward /= fwd_count as f64;
            }
            let spread = ((p - forward) / (50.0 + forward.abs())).clamp(-0.5, 0.5);
            (1.0 - spread_bias * spread).clamp(0.8, 1.2)
        } else { 1.0 };
        let (gl, gh) = (cap * 0.10, cap * 0.90);
        grid.clear();
        grid.extend((0..S).step_by(stride).map(|k| gl + (gh - gl) * k as f64 / (S - 1) as f64));
        let v = |x: f64| interpolate(values, i, t + 1, x, cap, h);
        for (dir, amax) in [(1.0_f64, hi.max(0.0)), (-1.0_f64, (-lo).max(0.0))] {
            if amax <= 1e-9 { continue; }
            let send = next_soc(s0, dir * amax, b.efficiency_charge, b.efficiency_discharge);
            pts.clear();
            pts.push(s0);
            let keep = |g: f64| (g - s0) * (send - s0) > 0.0 && (g - send) * (s0 - send) > 0.0;
            // Charging moves SOC up (ascending grid order); discharging moves it down.
            if dir < 0.0 {
                if net.p.adaptive_soc_knots && stride == net.p.main_stride {
                    for k in 0..S { let g = gl + (gh - gl) * k as f64 / (S - 1) as f64; if keep(g) { pts.push(g); } }
                } else { for &g in grid.iter() { if keep(g) { pts.push(g); } } }
            } else if net.p.adaptive_soc_knots && stride == net.p.main_stride {
                for k in (0..S).rev() { let g = gl + (gh - gl) * k as f64 / (S - 1) as f64; if keep(g) { pts.push(g); } }
            } else { for &g in grid.iter().rev() { if keep(g) { pts.push(g); } } }
            pts.push(send);
            vs.clear();
            vs.extend(pts.iter().map(|&x| v(x)));
            let mut cumulative_mw = 0.0;
            for q in 0..pts.len() - 1 {
                let w = [pts[q], pts[q + 1]];
                let ds = (w[1] - w[0]).abs();
                if ds < 1e-12 { continue; }
                let mw = if dir > 0.0 { ds * b.efficiency_discharge / DT } else { ds / (DT * b.efficiency_charge) };
                let degradation_slope = if net.p.deg_lp { (2.0 * cumulative_mw + mw) * (DT / cap).powi(2) } else { 0.0 };
                cumulative_mw += mw;
                c.push(dir * p * DT - TX * DT - degradation_slope + (lamt * water_scale * (vs[q + 1] - vs[q]) + delta * (w[1] - w[0])) / mw);
                ub.push(mw);
                owner.push((i, dir));
            }
        }
    }
    let n = c.len();
    // Constraint generation: solve with the line sides added so far, then add the
    // LP_ROWS_PER_ROUND most overloaded (relative to limit), repeat. Only ~15% of
    // overloaded sides bind at the optimum, so the tableau stays small.
    if net.p.screen_lines {
        for &l in &net.candidate_lines[t] {
            if base[l].abs() > ch.network.flow_limits[l] - 1e-7 {
                return None;
            }
        }
    } else {
        for l in 0..lcount {
            if base[l].abs() > ch.network.flow_limits[l] - 1e-7 {
                return None;
            }
        }
    }
    // Rows are appended to the optimal tableau and repaired by dual simplex, so
    // no round re-solves from scratch.
    let mut lp = Tableau::new(&c, &ub, 2 * if net.p.screen_lines { net.candidate_lines[t].len() } else { lcount });
    let mut added = vec![[false; 2]; lcount];
    let mut meta: Vec<(usize, f64)> = Vec::new();
    let hinted_x = if net.p.reuse_step_lp_solution_for_rows && !hint.is_empty() { Some(lp.x()) } else { None };
    for &(l, side) in hint {
        if l >= lcount || added[l][side] { continue; }
        let sg = if side == 0 { 1.0 } else { -1.0 };
        let row = &net.pm[l * m..(l + 1) * m];
        added[l][side] = true;
        meta.push((l, sg));
        let rhs = ch.network.flow_limits[l] - 1e-7 - sg * base[l];
        if net.p.direct_step_row_coefficients {
            if let Some(x) = hinted_x.as_ref() { lp.add_row_from_owner_with_x(&owner, row, sg, rhs, x); }
            else { lp.add_row_from_owner(&owner, row, sg, rhs); }
        } else {
            let a: Vec<f64> = owner.iter().map(|&(i, d)| sg * d * row[i]).collect();
            if let Some(x) = hinted_x.as_ref() { lp.add_row_with_x(&a, rhs, x); } else { lp.add_row(&a, rhs); }
        }
    }
    if !hint.is_empty() && (!lp.dual() || (!net.p.skip_step_lp_primal_cleanup && !lp.primal())) { return None; }
    let mut x = lp.x();
    let mut converged = false;
    for _round in 0..200 {
        let mut over: Vec<(f64, usize, usize)> = Vec::new();
        // Collapse segments to per-battery actions once; each line is then an m-term dot.
        if net.p.screen_lines {
            if net.aggregate_flow_nodes {
                let mut node_act = vec![0.0; net.flow_node_count];
                for (&(battery, direction), &action) in owner.iter().zip(&x) {
                    node_act[net.battery_flow_node[battery]] += direction * action;
                }
                for &l in &net.candidate_lines[t] {
                    let lim = ch.network.flow_limits[l] - 1e-7;
                    let row = &net.pm_nodes[l * net.flow_node_count..(l + 1) * net.flow_node_count];
                    let f = base[l] + row.iter().zip(&node_act).map(|(r, u)| r * u).sum::<f64>();
                    for (side, sg) in [(0usize, 1.0_f64), (1, -1.0)] {
                        if sg * f > lim + 1e-9 && !added[l][side] { over.push(((sg * f - lim) / lim, l, side)); }
                    }
                }
            } else {
                let mut ub_act = vec![0.0; m];
                for (&(battery, direction), &action) in owner.iter().zip(&x) {
                    ub_act[battery] += direction * action;
                }
                for &l in &net.candidate_lines[t] {
                    let lim = ch.network.flow_limits[l] - 1e-7;
                    let row = &net.pm[l * m..(l + 1) * m];
                    let f = base[l] + row.iter().zip(&ub_act).map(|(r, u)| r * u).sum::<f64>();
                    for (side, sg) in [(0usize, 1.0_f64), (1, -1.0)] {
                        if sg * f > lim + 1e-9 && !added[l][side] { over.push(((sg * f - lim) / lim, l, side)); }
                    }
                }
            }
        } else {
            let mut ub_act = vec![0.0; m];
            for (&(battery, direction), &action) in owner.iter().zip(&x) {
                ub_act[battery] += direction * action;
            }
            for l in 0..lcount {
                let lim = ch.network.flow_limits[l] - 1e-7;
                let row = &net.pm[l * m..(l + 1) * m];
                let f = base[l] + row.iter().zip(&ub_act).map(|(r, u)| r * u).sum::<f64>();
                for (side, sg) in [(0usize, 1.0_f64), (1, -1.0)] {
                    if sg * f > lim + 1e-9 && !added[l][side] { over.push(((sg * f - lim) / lim, l, side)); }
                }
            }
        }
        if over.is_empty() { converged = true; break; }
        select_top(&mut over, LP_ROWS_PER_ROUND);
        for &(_, l, side) in over.iter().take(LP_ROWS_PER_ROUND) {
            let sg = if side == 0 { 1.0 } else { -1.0 };
            let row = &net.pm[l * m..(l + 1) * m];
            added[l][side] = true;
            meta.push((l, sg));
            let rhs = ch.network.flow_limits[l] - 1e-7 - sg * base[l];
            if net.p.direct_step_row_coefficients {
                if net.p.reuse_step_lp_solution_for_rows { lp.add_row_from_owner_with_x(&owner, row, sg, rhs, &x); }
                else { lp.add_row_from_owner(&owner, row, sg, rhs); }
            } else {
                let a: Vec<f64> = owner.iter().map(|&(i, d)| sg * d * row[i]).collect();
                if net.p.reuse_step_lp_solution_for_rows { lp.add_row_with_x(&a, rhs, &x); } else { lp.add_row(&a, rhs); }
            }
        }
        if !lp.dual() || (!net.p.skip_step_lp_primal_cleanup && !lp.primal()) { return None; }
        x = lp.x();
    }
    if !converged { return None; }
    let mut u = vec![0.0; m];
    for (&(battery, direction), &action) in owner.iter().zip(&x) {
        u[battery] += direction * action;
    }
    for i in 0..m { u[i] = u[i].clamp(st.action_bounds[i].0, st.action_bounds[i].1); }
    if !collect_duals { return Some((u, Vec::new(), Vec::new())); }
    let y = lp.duals();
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

/// Maximise c.x subject to appended rows a.x <= b (b >= 0, so x = 0 is feasible)
/// and 0 <= x <= ub: dense bounded-variable tableau with one slack per row.
/// Starts optimal with no rows; after add_row, dual() restores primal feasibility
/// and primal() cleans up.
/// dst[j] -= f * src[j], eight lanes per block (instrumented code pays per basic block).
#[inline(always)]
fn axpy_sub(dst: &mut [f64], src: &[f64], f: f64) {
    let n = dst.len().min(src.len());
    let (d8, s8) = (dst[..n].chunks_exact_mut(8), src[..n].chunks_exact(8));
    let m8 = n - n % 8;
    for (d, sv) in d8.zip(s8) {
        for q in 0..8 { d[q] -= f * sv[q]; }
    }
    for j in m8..n { dst[j] -= f * src[j]; }
}

struct Tableau {
    n: usize,
    nt: usize,
    tab: Vec<Vec<f64>>,
    d: Vec<f64>,
    ubt: Vec<f64>,
    basis: Vec<usize>,
    pos: Vec<usize>,
    at_up: Vec<bool>,
    beta: Vec<f64>,
    dual_idx: Vec<usize>,
    dual_cands: Vec<(f64, f64, usize)>,
    dual_flips: Vec<usize>,
}

impl Tableau {
    const EPS: f64 = 1e-9;

    fn new(c: &[f64], ub: &[f64], max_rows: usize) -> Self {
        let n = c.len();
        let cap = n + max_rows;
        let mut d = c.to_vec(); d.resize(cap, 0.0);
        let mut ubt = ub.to_vec(); ubt.resize(cap, f64::INFINITY);
        let at_up = (0..cap).map(|j| j < n && d[j] > 0.0).collect();
        Tableau { n, nt: n, tab: Vec::new(), d, ubt, basis: Vec::new(), pos: vec![usize::MAX; cap], at_up, beta: Vec::new(), dual_idx: Vec::new(), dual_cands: Vec::new(), dual_flips: Vec::new() }
    }

    fn value(&self, j: usize) -> f64 {
        if self.pos[j] != usize::MAX { self.beta[self.pos[j]] } else if self.at_up[j] { self.ubt[j] } else { 0.0 }
    }

    fn x(&self) -> Vec<f64> {
        // Nonbasic at their bound in one pass; basic values written through the basis.
        let mut x: Vec<f64> = self.at_up[..self.n].iter().zip(&self.ubt[..self.n]).map(|(&up, &u)| if up { u } else { 0.0 }).collect();
        for (&bv, &b) in self.basis.iter().zip(&self.beta) { if bv < self.n { x[bv] = b; } }
        x
    }

    /// Row duals: minus each slack's reduced cost.
    fn duals(&self) -> Vec<f64> { (0..self.nt - self.n).map(|i| (-self.d[self.n + i]).max(0.0)).collect() }

    fn add_row(&mut self, a: &[f64], b: f64) {
        let xv = self.x();
        self.add_row_with_x(a, b, &xv);
    }

    fn add_row_with_x(&mut self, a: &[f64], b: f64, xv: &[f64]) {
        let s = self.nt;
        let cap = self.d.len();
        let mut row = vec![0.0; cap];
        row[..self.n].copy_from_slice(a);
        row[s] = 1.0;
        let slack = b - a[..self.n].iter().zip(xv).map(|(aj, xj)| aj * xj).sum::<f64>();
        self.finish_add_row(row, slack, s);
    }

    fn add_row_from_owner(&mut self, owner: &[(usize, f64)], flow_row: &[f64], sg: f64, b: f64) {
        let xv = self.x();
        self.add_row_from_owner_with_x(owner, flow_row, sg, b, &xv);
    }

    fn add_row_from_owner_with_x(&mut self, owner: &[(usize, f64)], flow_row: &[f64], sg: f64, b: f64, xv: &[f64]) {
        let s = self.nt;
        let cap = self.d.len();
        let mut row = vec![0.0; cap];
        for (j, &(i, d)) in owner.iter().enumerate() { row[j] = sg * d * flow_row[i]; }
        row[s] = 1.0;
        let slack = b - row[..self.n].iter().zip(xv).map(|(aj, xj)| aj * xj).sum::<f64>();
        self.finish_add_row(row, slack, s);
    }

    fn finish_add_row(&mut self, mut row: Vec<f64>, slack: f64, s: usize) {
        for (i, &bv) in self.basis.iter().enumerate() {
            let f = row[bv];
            if f.abs() < 1e-15 { continue; }
            axpy_sub(&mut row[..s], &self.tab[i][..s], f);
        }
        self.tab.push(row);
        self.basis.push(s);
        self.pos[s] = self.basis.len() - 1;
        self.beta.push(slack);
        self.nt += 1;
    }

    /// Basic `e` enters at row `leave`, moving by dir * theta; the leaving variable
    /// goes to its upper bound if `leave_up`.
    fn pivot(&mut self, e: usize, leave: usize, dir: f64, theta: f64, leave_up: bool) {
        let nt = self.nt;
        let entering_value = self.value(e) + dir * theta;
        for (b, r) in self.beta.iter_mut().zip(&self.tab) { *b -= r[e] * dir * theta; }
        let lv = self.basis[leave];
        self.pos[lv] = usize::MAX; self.at_up[lv] = leave_up;
        self.basis[leave] = e; self.pos[e] = leave; self.at_up[e] = false;
        self.beta[leave] = entering_value;
        let piv = self.tab[leave][e];
        for v in self.tab[leave][..nt].iter_mut() { *v /= piv; }
        let prow: Vec<f64> = self.tab[leave][..nt].to_vec();
        for (i, r) in self.tab.iter_mut().enumerate() {
            if i == leave { continue; }
            let f = r[e];
            if f.abs() < 1e-15 { continue; }
            axpy_sub(&mut r[..nt], &prow, f);
        }
        let f = self.d[e];
        axpy_sub(&mut self.d[..nt], &prow, f);
    }

    /// Bounded primal simplex (Dantzig) from a primal-feasible basis.
    fn primal(&mut self) -> bool {
        let eps = Self::EPS;
        for _ in 0..20000 {
            let (mut e, mut best) = (usize::MAX, eps);
            for j in 0..self.nt {
                if self.pos[j] != usize::MAX { continue; }
                let gain = if self.at_up[j] { -self.d[j] } else { self.d[j] };
                if gain > best { best = gain; e = j; }
            }
            if e == usize::MAX { return true; }
            let dir = if self.at_up[e] { -1.0 } else { 1.0 };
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
                self.at_up[e] = !self.at_up[e];
                continue;
            }
            self.pivot(e, leave, dir, theta, leave_up);
        }
        false
    }

    /// Bounded dual simplex from a dual-feasible basis: drive every basic variable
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
            // Pass 1: branch-free compaction of the eligible nonbasic columns.
            let nt = self.nt;
            self.dual_idx.clear();
            self.dual_idx.resize(nt, 0);
            let mut kc = 0usize;
            {
                let (pos, at_up, lr) = (&self.pos[..nt], &self.at_up[..nt], &lrow[..nt]);
                let sgn = if to_up { 1.0 } else { -1.0 };
                let ip = self.dual_idx.as_mut_ptr();
                let m8 = nt - nt % 8;
                let mut j0 = 0;
                unsafe {
                    while j0 < m8 {
                        for q in 0..8 {
                            let j = j0 + q;
                            let dir = if *at_up.get_unchecked(j) { -1.0 } else { 1.0 };
                            let a = *lr.get_unchecked(j) * dir * sgn;
                            let ok = (*pos.get_unchecked(j) == usize::MAX) & (a > eps);
                            *ip.add(kc) = j;
                            kc += ok as usize;
                        }
                        j0 += 8;
                    }
                    for j in m8..nt {
                        let dir = if *at_up.get_unchecked(j) { -1.0 } else { 1.0 };
                        let a = *lr.get_unchecked(j) * dir * sgn;
                        let ok = (*pos.get_unchecked(j) == usize::MAX) & (a > eps);
                        *ip.add(kc) = j;
                        kc += ok as usize;
                    }
                }
            }
            if kc == 0 { return false; }
            // Pass 2: ratios for the eligible columns only.
            self.dual_cands.clear();
            for &j in &self.dual_idx[..kc] {
                let dir = if self.at_up[j] { -1.0 } else { 1.0 };
                let a = lrow[j] * dir;
                let g = (-dir * self.d[j]).max(0.0);
                self.dual_cands.push((g / a.abs(), a.abs(), j));
            }
            let mut slope = worst;
            let mut e = usize::MAX;
            self.dual_flips.clear();
            let nc = self.dual_cands.len();
            let cmp = |x: &(f64, f64, usize), y: &(f64, f64, usize)| x.0.total_cmp(&y.0).then(y.1.total_cmp(&x.1)).then(x.2.cmp(&y.2));
            // Only the few smallest ratios are normally consumed: partition, then sort the head.
            const HEAD: usize = 16;
            let head = HEAD.min(nc);
            if nc > head { self.dual_cands.select_nth_unstable_by(head - 1, cmp); }
            self.dual_cands[..head].sort_unstable_by(cmp);
            for pos in 0..nc {
                if pos == head && head < nc { self.dual_cands[head..].sort_unstable_by(cmp); }
                let (_, aa, j) = self.dual_cands[pos];
                let u = self.ubt[j];
                if u.is_finite() && slope - aa * u > 1e-9 { slope -= aa * u; self.dual_flips.push(j); } else { e = j; break; }
            }
            if e == usize::MAX { e = self.dual_flips.pop().unwrap(); }
            for &j in &self.dual_flips {
                let dj = if self.at_up[j] { -1.0 } else { 1.0 };
                let u = self.ubt[j];
                for (b, r) in self.beta.iter_mut().zip(&self.tab) { *b -= r[j] * dj * u; }
                self.at_up[j] = !self.at_up[j];
            }
            let dir = if self.at_up[e] { -1.0 } else { 1.0 };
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

    fn add_row(&mut self, a: &[f64], b: f64) {
        let r = self.beta.len();
        let s = self.nt;
        let xv = self.x();
        let slack = b - a[..self.n].iter().zip(&xv).map(|(aj, xj)| aj * xj).sum::<f64>();
        let mut sp = Vec::new();
        for j in 0..self.n { if a[j] != 0.0 { sp.push((j, a[j])); self.cols[j].push((r, a[j])); } }
        self.rows.push(sp);
        // New row of B^-1: -(a_B B^-1); new column: e_r.
        let q: Vec<f64> = self.basis.iter().map(|&bv| if bv < self.n { a[bv] } else { 0.0 }).collect();
        for col in self.bc.iter_mut() {
            let v: f64 = q.iter().zip(col.iter()).map(|(qi, ci)| qi * ci).sum();
            col.push(-v);
        }
        let mut e = vec![0.0; r + 1]; e[r] = 1.0;
        self.bc.push(e);
        self.basis.push(s);
        self.pos[s] = r;
        self.beta.push(slack);
        self.nt += 1;
    }

    /// B^-1 A_j.
    fn column_into(&self, j: usize, w: &mut Vec<f64>) {
        let rr = self.beta.len();
        if j >= self.n {
            w.clear();
            w.extend_from_slice(&self.bc[j - self.n]);
            return;
        }
        w.clear();
        w.resize(rr, 0.0);
        for &(r, v) in &self.cols[j] { for (wi, ci) in w.iter_mut().zip(&self.bc[r]) { *wi += v * ci; } }
    }

    /// Row `leave` of B^-1 [A I] over all nt columns.
    fn row_alpha_into(&self, leave: usize, al: &mut Vec<f64>) {
        al.clear();
        al.resize(self.nt, 0.0);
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
            self.column_into(e, &mut w);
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
            self.row_alpha_into(leave, &mut al);
            self.pivot(e, leave, dir, theta, leave_up, &w, &al);
        }
        false
    }

    fn dual(&mut self) -> bool {
        let eps = Self::EPS;
        let mut lrow = Vec::new();
        let mut cands = Vec::new();
        let mut flips = Vec::new();
        let mut w = Vec::new();
        for _ in 0..20000 {
            let (mut leave, mut worst, mut to_up) = (usize::MAX, 1e-9, false);
            for i in 0..self.beta.len() {
                let (b, u) = (self.beta[i], self.ubt[self.basis[i]]);
                if -b > worst { worst = -b; leave = i; to_up = false; }
                if b - u > worst { worst = b - u; leave = i; to_up = true; }
            }
            if leave == usize::MAX { return true; }
            self.row_alpha_into(leave, &mut lrow);
            // Bound-flipping (long-step) ratio test: walk the breakpoints in ratio order,
            // flipping boxed candidates while the leaving row stays infeasible.
            cands.clear();
            for j in 0..self.nt {
                if self.pos[j] != usize::MAX { continue; }
                let dir = if self.at_up[j] { -1.0 } else { 1.0 };
                let a = lrow[j] * dir;
                if (!to_up && a < -eps) || (to_up && a > eps) {
                    let g = (-dir * self.d[j]).max(0.0);
                    cands.push((g / a.abs(), a.abs(), j));
                }
            }
            if cands.is_empty() { return false; }
            let mut slope = worst;
            let mut e = usize::MAX;
            flips.clear();
            let nc = cands.len();
            for pos in 0..nc {
                let mut bi = pos;
                for q in pos + 1..nc {
                    let (x, y) = (&cands[q], &cands[bi]);
                    if x.0.total_cmp(&y.0).then(y.1.total_cmp(&x.1)).then(x.2.cmp(&y.2)) == std::cmp::Ordering::Less { bi = q; }
                }
                cands.swap(pos, bi);
                let (_, aa, j) = cands[pos];
                let u = self.ubt[j];
                if EG_BFRT && u.is_finite() && slope - aa * u > 1e-9 { slope -= aa * u; flips.push(j); } else { e = j; break; }
            }
            if e == usize::MAX { e = flips.pop().unwrap(); }
            for &j in &flips {
                let dj = if self.at_up[j] { -1.0 } else { 1.0 };
                self.column_into(j, &mut w);
                let u = self.ubt[j];
                for (b, wi) in self.beta.iter_mut().zip(&w) { *b -= wi * dj * u; }
                self.at_up[j] = !self.at_up[j];
            }
            let dir = if self.at_up[e] { -1.0 } else { 1.0 };
            let target = if to_up { self.ubt[self.basis[leave]] } else { 0.0 };
            self.column_into(e, &mut w);
            let theta = (self.beta[leave] - target) / (w[leave] * dir);
            self.pivot(e, leave, dir, theta, to_up, &w, &lrow);
        }
        false
    }
}

fn endgame_lp(ch: &Challenge, st: &State, net: &Net) -> Option<Vec<f64>> {
    let premium = &net.prem;
    let m = ch.batteries.len();
    let t0 = st.time_step;
    let h = ch.num_steps;
    let len = h - t0;
    let lcount = ch.network.flow_limits.len();
    let mean_mult: f64 = net.scen.iter().map(|&(x, w)| x * w).sum::<f64>()
        / net.scen.iter().map(|&(_, w)| w).sum::<f64>();
    let bases: Vec<Vec<f64>> = (0..len).map(|k| net.bf[t0 + k].clone()).collect();
    for (k, b) in bases.iter().enumerate() {
        if net.p.screen_endgame_lines {
            for &l in &net.candidate_lines[t0 + k] {
                if b[l].abs() > ch.network.flow_limits[l] - 1e-7 { return None; }
            }
        } else {
            for l in 0..lcount { if b[l].abs() > ch.network.flow_limits[l] - 1e-7 { return None; } }
        }
    }
    let deg_segments: usize = if net.p.deg_lp { 2 } else { 1 };
    let var = |k: usize, i: usize, dir: usize, seg: usize| (((k * m + i) * 2 + dir) * deg_segments) + seg;
    let n = len * m * 2 * deg_segments;
    let (mut c, mut ub) = (vec![0.0; n], vec![0.0; n]);
    for k in 0..len {
        for (i, b) in ch.batteries.iter().enumerate() {
            let p = if k == 0 { st.rt_prices[b.node] } else { ch.market.day_ahead_prices[t0 + k][b.node] * mean_mult + premium[(t0 + k) * ch.network.num_nodes + b.node] };
            let max_power = if k == 0 {
                [st.action_bounds[i].1.max(0.0), (-st.action_bounds[i].0).max(0.0)]
            } else { [b.power_discharge_mw, b.power_charge_mw] };
            for dir in 0..2 {
                let segment_width = max_power[dir] / deg_segments as f64;
                for seg in 0..deg_segments {
                    let j = var(k, i, dir, seg);
                    let degradation_slope = if net.p.deg_lp { (segment_width * (2 * seg + 1) as f64) * (DT / b.capacity_mwh).powi(2) } else { 0.0 };
                    c[j] = (if dir == 0 { p } else { -p }) * DT - TX * DT - degradation_slope;
                    ub[j] = segment_width;
                }
            }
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
                for seg in 0..deg_segments {
                    a[var(kk, i, 0, seg)] = -sg * DT / b.efficiency_discharge;
                    a[var(kk, i, 1, seg)] = sg * DT * b.efficiency_charge;
                }
            }
            rhs = if side == 0 { b.soc_max_mwh - st.socs[i] } else { st.socs[i] - b.soc_min_mwh };
        } else {
            let l = a_;
            let row = &net.pm[l * m..(l + 1) * m];
            for i in 0..m { for seg in 0..deg_segments {
                a[var(k, i, 0, seg)] = sg * row[i];
                a[var(k, i, 1, seg)] = -sg * row[i];
            } }
            rhs = ch.network.flow_limits[l] - 1e-7 - sg * bases[k][l];
        }
        (a, rhs.max(0.0))
    };
    // Seed with the rows the previous step's endgame added (absolute steps); they are
    // valid constraints of this problem too, so the optimum is unchanged.
    if ENDGAME_HINTS {
        let prev = net.eg_rows.borrow().clone();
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
                let (mut discharge, mut charge) = (0.0, 0.0);
                for seg in 0..deg_segments {
                    discharge += x[var(k, i, 0, seg)];
                    charge += x[var(k, i, 1, seg)];
                }
                s += (b.efficiency_charge * charge - discharge / b.efficiency_discharge) * DT;
                if s > b.soc_max_mwh + 1e-7 && !flag_soc[i * len + k][0] { over.push(((s - b.soc_max_mwh) / b.capacity_mwh, 0, i, k, 0)); }
                if s < b.soc_min_mwh - 1e-7 && !flag_soc[i * len + k][1] { over.push(((b.soc_min_mwh - s) / b.capacity_mwh, 0, i, k, 1)); }
            }
        }
        for k in 0..len {
            let node_action = if net.p.aggregate_endgame_flows && net.aggregate_flow_nodes {
                let mut actions = vec![0.0; net.flow_node_count];
                for i in 0..m {
                    let mut discharge = 0.0;
                    let mut charge = 0.0;
                    for seg in 0..deg_segments {
                        discharge += x[var(k, i, 0, seg)];
                        charge += x[var(k, i, 1, seg)];
                    }
                    actions[net.battery_flow_node[i]] += discharge - charge;
                }
                Some(actions)
            } else {
                None
            };
            let mut check_line = |l: usize| {
                let f = if let Some(actions) = &node_action {
                    let row = &net.pm_nodes[l * net.flow_node_count..(l + 1) * net.flow_node_count];
                    bases[k][l] + row.iter().zip(actions).map(|(r, a)| r * a).sum::<f64>()
                } else {
                    let row = &net.pm[l * m..(l + 1) * m];
                    let mut flow = bases[k][l];
                    for i in 0..m { for seg in 0..deg_segments {
                        flow += row[i] * (x[var(k, i, 0, seg)] - x[var(k, i, 1, seg)]);
                    } }
                    flow
                };
                let lim = ch.network.flow_limits[l] - 1e-7;
                for (side, sg) in [(0usize, 1.0_f64), (1, -1.0)] {
                    if sg * f > lim + 1e-9 && !flag_line[l * len + k][side] { over.push(((sg * f - lim) / lim, 1, l, k, side)); }
                }
            };
            if net.p.screen_endgame_lines {
                for &l in &net.candidate_lines[t0 + k] { check_line(l); }
            } else {
                for l in 0..lcount { check_line(l); }
            }
        }
        if over.is_empty() {
            if ENDGAME_HINTS {
                // Seed the next step with the rows binding here only (slack nonbasic or at zero).
                let keep: Vec<(u8, usize, usize, usize)> = added_list.iter().enumerate()
                    .filter(|&(r, _)| { let p = lp.pos[lp.n + r]; p == usize::MAX || lp.beta[p] <= 1e-7 })
                    .map(|(_, &(kind, a_, k, side))| (kind, a_, k + t0, side)).collect();
                *net.eg_rows.borrow_mut() = keep;
            }
            let mut u = vec![0.0; m];
            for i in 0..m {
                let (mut discharge, mut charge) = (0.0, 0.0);
                for seg in 0..deg_segments {
                    discharge += x[var(0, i, 0, seg)];
                    charge += x[var(0, i, 1, seg)];
                }
                u[i] = (discharge - charge).clamp(st.action_bounds[i].0, st.action_bounds[i].1);
            }
            return Some(u);
        }
        over.sort_by(|a, b| b.0.total_cmp(&a.0));
        for &(_, kind, a_, k, side) in over.iter().take(LP_ROWS_PER_ROUND) {
            insert(kind, a_, k, side, &mut flag_soc, &mut flag_line);
            let (a, r) = mk(kind, a_, k, side);
            lp.add_row(&a, r);
        }
        if !lp.dual() || !lp.primal() { return None; }
    }
    None
}


/// Line flows for the exogenous loading at step t plus the batteries' actions.
fn flows_of(ch: &Challenge, net: &Net, t: usize, u: &[f64]) -> Vec<f64> {
    let m = ch.batteries.len();
    let lcount = ch.network.flow_limits.len();
    let mut out = net.bf[t].clone();
    for l in 0..lcount {
        let row = &net.pm[l * m..(l + 1) * m];
        let mut acc = 0.0;
        for (r, a) in row.iter().zip(u.iter()) { acc += r * a; }
        out[l] += acc;
    }
    out
}
#[inline(always)]
fn flows_within(ch: &Challenge, net: &Net, t: usize, u: &[f64], tol: f64) -> bool {
    if net.p.fast_validate_lines && net.p.screen_lines && net.aggregate_flow_nodes {
        let mut node_act = vec![0.0; net.flow_node_count];
        for i in 0..u.len() { node_act[net.battery_flow_node[i]] += u[i]; }
        let base = &net.bf[t];
        for &l in &net.candidate_lines[t] {
            let row = &net.pm_nodes[l * net.flow_node_count..(l + 1) * net.flow_node_count];
            let flow = base[l] + row.iter().zip(&node_act).map(|(r, a)| r * a).sum::<f64>();
            if flow.abs() > ch.network.flow_limits[l] + tol { return false; }
        }
        return true;
    }
    let f = flows_of(ch, net, t, u);
    f.iter().zip(ch.network.flow_limits.iter()).all(|(&x, &lim)| x.abs() <= lim + tol)
}
fn flows_ok(ch: &Challenge, net: &Net, t: usize, u: &[f64], rel: f64) -> bool {
    if net.p.fast_roll_validate_lines {
        for &l in &net.candidate_lines[t] {
            let row = &net.pm[l * u.len()..(l + 1) * u.len()];
            let mut acc = 0.0;
            for (r, a) in row.iter().zip(u.iter()) { acc += r * a; }
            let flow = net.bf[t][l] + acc;
            let lim = ch.network.flow_limits[l];
            if flow.abs() - lim > rel * lim { return false; }
        }
        return true;
    }
    let f = flows_of(ch, net, t, u);
    f.iter().zip(ch.network.flow_limits.iter()).all(|(&x, &lim)| x.abs() - lim <= rel * lim)
}
fn step_state(ch: &Challenge, st: &State, u: &[f64], next: Vec<f64>) -> State {
    let t1 = st.time_step + 1;
    let socs: Vec<f64> = ch.batteries.iter().zip(u.iter()).zip(st.socs.iter()).map(|((b, &a), &s)| b.apply_action_to_soc(a, s)).collect();
    let action_bounds: Vec<(f64, f64)> = ch.batteries.iter().zip(socs.iter()).map(|(b, &soc)| {
        let headroom = (b.soc_max_mwh - soc).max(0.0);
        let available = (soc - b.soc_min_mwh).max(0.0);
        let mc = if b.efficiency_charge > 0.0 { headroom / (b.efficiency_charge * DT) } else { 0.0 };
        let md = if b.efficiency_discharge > 0.0 { available * b.efficiency_discharge / DT } else { 0.0 };
        (-(mc.min(b.power_charge_mw).max(0.0)), md.min(b.power_discharge_mw).max(0.0))
    }).collect();
    State { time_step: t1, socs, rt_prices: next, exogenous_injections: Vec::new(), action_bounds, total_profit: st.total_profit }
}
fn select_top(v: &mut Vec<(f64, usize, usize)>, k: usize) {
    let n = v.len();
    for i in 0..k.min(n) {
        let mut b = i;
        for j in i + 1..n { if v[j].0 > v[b].0 { b = j; } }
        v.swap(i, b);
    }
}

fn endgame_lp_recourse(ch: &Challenge, st: &State, net: &Net) -> Option<Vec<f64>> {
    let recourse = true;
    let m = ch.batteries.len();
    let t0 = st.time_step;
    let h = ch.num_steps;
    let remaining = h - t0;
    let branches = if recourse { 2 } else { 1 };
    let len = 1 + branches * (remaining - 1);
    let offset = |k: usize| if k < remaining { k } else { k - (remaining - 1) };
    let path_start = |k: usize| k - offset(k);
    let lcount = ch.network.flow_limits.len();
    let mean_mult: f64 = net.scen.iter().map(|&(x, w)| x * w).sum::<f64>()
        / net.scen.iter().map(|&(_, w)| w).sum::<f64>();
    let bases = &net.bf[t0..h];
    for b in bases { for l in 0..lcount { if b[l].abs() > ch.network.flow_limits[l] - 1e-7 { return None; } } }
    // var index: ((k * m) + i) * 2 + {0: discharge, 1: charge}
    let n = len * m * 2;
    let (mut c, mut ub) = (vec![0.0; n], vec![0.0; n]);
    for k in 0..len {
        for (i, b) in ch.batteries.iter().enumerate() {
            let step = t0 + offset(k);
            let p = if k == 0 {
                st.rt_prices[b.node]
            } else {
                let da = ch.market.day_ahead_prices[step][b.node];
                let mean = da * mean_mult + net.prem[step * ch.network.num_nodes + b.node];
                if recourse && offset(k) == 1 {
                    let shock = if k < remaining { -1.0 } else { 1.0 };
                    (mean + shock * da * ch.market.params.volatility * constants::RHO_SPATIAL.sqrt())
                        .clamp(constants::LAMBDA_MIN, constants::LAMBDA_MAX)
                } else { mean }
            };
            let weight = if k == 0 { 1.0 } else { 1.0 / branches as f64 };
            let j = (k * m + i) * 2;
            c[j] = weight * (p * DT - TX * DT);
            c[j + 1] = weight * (-p * DT - TX * DT);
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
            for delta in 0..=offset(k) {
                let block = if delta == 0 { 0 } else { path_start(k) + delta };
                let j = (block * m + i) * 2;
                a[j] = -sg * DT / b.efficiency_discharge;
                a[j + 1] = sg * DT * b.efficiency_charge;
            }
            rhs = if side == 0 { b.soc_max_mwh - st.socs[i] } else { st.socs[i] - b.soc_min_mwh };
        } else {
            let l = a_;
            let row = &net.pm[l * m..(l + 1) * m];
            for i in 0..m { let j = (k * m + i) * 2; a[j] = sg * row[i]; a[j + 1] = -sg * row[i]; }
            rhs = ch.network.flow_limits[l] - 1e-7 - sg * bases[offset(k)][l];
        }
        (a, rhs.max(0.0))
    };
    // Seed with the rows the previous step's endgame added (absolute steps); they are
    // valid constraints of this problem too, so the optimum is unchanged.
    
    for _round in 0..400 {
        let x = lp.x();
        let mut over: Vec<(f64, u8, usize, usize, usize)> = Vec::new();
        // SOC after step k (k = 0..len-1) for each battery.
        for (i, b) in ch.batteries.iter().enumerate() {
            let mut s = st.socs[i];
            let mut after_root = s;
            for k in 0..len {
                if offset(k) == 1 { s = after_root; }
                let j = (k * m + i) * 2;
                s += (b.efficiency_charge * x[j + 1] - x[j] / b.efficiency_discharge) * DT;
                if k == 0 { after_root = s; }
                if s > b.soc_max_mwh + 1e-7 && !flag_soc[i * len + k][0] { over.push(((s - b.soc_max_mwh) / b.capacity_mwh, 0, i, k, 0)); }
                if s < b.soc_min_mwh - 1e-7 && !flag_soc[i * len + k][1] { over.push(((b.soc_min_mwh - s) / b.capacity_mwh, 0, i, k, 1)); }
            }
        }
        for k in 0..len {
            for l in 0..lcount {
                let row = &net.pm[l * m..(l + 1) * m];
                let mut f = bases[offset(k)][l];
                for i in 0..m { let j = (k * m + i) * 2; f += row[i] * (x[j] - x[j + 1]); }
                let lim = ch.network.flow_limits[l] - 1e-7;
                for (side, sg) in [(0usize, 1.0_f64), (1, -1.0)] {
                    if sg * f > lim + 1e-9 && !flag_line[l * len + k][side] { over.push(((sg * f - lim) / lim, 1, l, k, side)); }
                }
            }
        }
        if over.is_empty() {
            
            let mut u = vec![0.0; m];
            for i in 0..m { u[i] = (x[2 * i] - x[2 * i + 1]).clamp(st.action_bounds[i].0, st.action_bounds[i].1); }
            return Some(u);
        }
        over.sort_by(|a, b| b.0.total_cmp(&a.0));
        for &(_, kind, a_, k, side) in over.iter().take(LP_ROWS_PER_ROUND) {
            insert(kind, a_, k, side, &mut flag_soc, &mut flag_line);
            let (a, r) = mk(kind, a_, k, side);
            lp.add_row(&a, r);
        }
        if !lp.dual() || !lp.primal() { return None; }
    }
    None
}



fn decide(ch: &Challenge, state: &State, values: &[f64], net: &Net) -> Result<Vec<f64>> {
    // Exact step LP, or the multi-step endgame LP over the last steps. The merit
    // allocator below is the fallback when no LP answer exists (base flows already
    // at a limit) or the LP action stays infeasible after scaling back.
    let m0 = ch.batteries.len();
    let egs = net.p.eg_steps;
    let eg = if egs > 0 && state.time_step + egs >= ch.num_steps {
        let mut r: Option<Vec<f64>> = None;
        if net.p.eg_recourse && state.time_step + 1 < ch.num_steps {
            if let Some(action) = endgame_lp_recourse(ch, state, net) {
                if flows_within(ch, net, state.time_step, &action, 1e-9) { r = Some(action); }
            }
        }
        if r.is_some() { r } else { endgame_lp(ch, state, net) }
    } else { None };
    let lp = if eg.is_some() { eg } else { lp_step(ch, state, values, net) };
    let limits = &ch.network.flow_limits;
    let within = |act: &[f64]| -> bool {
        flows_within(ch, net, state.time_step, act, 1e-9)
    };
    if let Some(u) = &lp {
        let mut action = u.clone();
        if net.p.skip_step_lp_flow_check { return Ok(action); }
        for _ in 0..4 {
            if within(&action) { return Ok(action); }
            for v in &mut action { *v *= 0.999; }
        }
    }
    // Merit allocator: each battery requests its one-step Bellman action; requests are
    // granted in order of value per MW until a line binds.
    let (target, benefit) = choose_requests(ch, state, values, net);
    let m = target.len();
    let lcount = limits.len();
    let base = net.bf[state.time_step].clone();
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


