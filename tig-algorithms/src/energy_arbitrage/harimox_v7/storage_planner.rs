// The three state-of-charge grids share one implementation. Each caller defines S.
macro_rules! storage_planner_items {
    () => {
use super::super::node_fleet::category as track_size;
// Copyright 2026 Iain Jackson. See README.md for attribution and licenses.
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

const KNOT_ACTIONS: usize = 1 << 11;
const REFIT: usize = 1 << 12;
const SPOT_RESPONSE: usize = 1 << 21;
const STRONG_RESPONSE: usize = 1 << 22;
const INVENTORY_RESERVE: usize = 1 << 23;
const NODE_RELATIVE: usize = 1 << 24;
const ROLLING: usize = 1 << 17;
const SHORT_WINDOW: usize = 1 << 18;
const OFTEN: usize = 1 << 19;
const STRONG_UPDATE: usize = 1 << 20;
const FINE_ROWS: usize = 1 << 13;
const BLEND_DUALS: usize = 1 << 14;
const EARLY_REFIT: usize = 1 << 15;
const NORMAL_BELLMAN: usize = 1 << 29;
const FINE_ROLLING_ROWS: usize = 1 << 30;
const ADAPTIVE_ROLLING: usize = 1 << 31;
const SPARSE_REFIT: usize = 1 << 40;
const FILTER_SMALL_REFITS: usize = 1 << 41;
const COARSE_PILOT_ACTIONS: usize = 1 << 42;
const LOCAL_MARKET_SHADOW: usize = 1 << 32;
const CONDITIONAL_LINE_SHADOW: usize = 1 << 43;
const JUMP_LINE_SHADOW: usize = 1 << 44;
const CAPPED_RELIEF_CREDIT: usize = 1 << 45;
const OBSERVED_SHADOW_BIAS: usize = 1 << 46;
const COARSE_PILOT_SOC: usize = 1 << 49;
const COARSE_FAR_ROLLING_SOC: usize = 1 << 50;
const ORDERED_PRICE_MAXIMA: usize = 1 << 51;
const LINEAR_PILOT_VALUE: usize = 1 << 47;
const AFFINE_ROLLING_TAIL: usize = 1 << 33;
const COMPRESSED_PILOT_LAW: usize = 1 << 52;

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
thread_local! {
    static K_COARSE: std::cell::Cell<Option<usize>> = std::cell::Cell::new(None);
}
// 5-point Gauss-Hermite rule for N(0,1): nodes 0, +-sqrt(5 -+ sqrt(10)).
const GH_Z: [f64; 5] = [0.0, 1.355626, -1.355626, 2.856970, -2.856970];
const GH_W: [f64; 5] = [0.533333, 0.222076, 0.222076, 0.011257, 0.011257];

const HINGE_Z: [f64; 5] = [0.0, 0.7937, -0.7937, 1.8744, -1.8744];
const HINGE_W: [f64; 5] = [
    0.3027219670060352,
    0.2514031319303788,
    0.2514031319303788,
    0.09723588456660362,
    0.09723588456660362,
];

fn normal_scenarios(
    scenarios: &mut [(f64, f64)],
    variant: u8,
    volatility: f64,
    jump_probability: f64,
) -> &'static [f64; 5] {
    if !matches!(variant, 5 | 7) || scenarios.len() != 8 {
        return &GH_Z;
    }
    for (index, row) in scenarios[..5].iter_mut().enumerate() {
        *row = (
            1.0 + volatility * HINGE_Z[index],
            (1.0 - jump_probability) * HINGE_W[index],
        );
    }
    &HINGE_Z
}

// Pareto jump discretised by conditional means over these U-quantile bins.
const JUMP_BINS: [f64; 4] = [0.0, 0.9, 0.99, 1.0];

#[derive(Serialize, Deserialize)]
pub struct Hyperparameters {
    // No hyperparameters: the operating point is fixed by the constants above.
}

pub fn help() {
    println!("linepulse: per-battery stochastic DP value tables over the public RT price model,");
    println!("re-priced for network congestion by a damped fixed point of step-LP rollouts,");
    println!("with a fleet-aggregate value correction. Each step solves an exact LP over all");
    println!("line limits (a multi-step LP over the last steps). No hyperparameters.");
    println!("Fuel: at most 16.8 Gfuel per instance in testing (budget 500 Gfuel); no tuning is needed.");
}

pub fn solve_challenge(
    challenge: &Challenge,
    save_solution: &dyn Fn(&Solution) -> Result<()>,
    hyperparameters: &Option<Map<String, Value>>,
) -> Result<()> {
    let _ = hyperparameters;
    solve_mode(challenge, save_solution, 0)
}

thread_local! { static MODE: std::cell::Cell<usize> = const { std::cell::Cell::new(0) }; }

pub fn solve_mode(challenge: &Challenge, save_solution: &dyn Fn(&Solution) -> Result<()>, mode: usize) -> Result<()> {
    MODE.with(|m| m.set(mode));
    // Per-instance caches start empty, so results do not depend on run order.
    reset_caches();
    if super::super::expert_value::blend() > 1.0 {
        let network = Net::new(challenge);
        let values = vec![0.0; (challenge.num_steps + 1) * challenge.num_batteries * S];
        let solution = challenge.grid_optimize(&|ch, st| decide(ch, st, &values, &network, None))?;
        return save_solution(&solution);
    }
    let area=super::super::AREA.with(|v|v.get());
    if area!=0{return save_solution(&area_control(challenge,area)?);}
    let group = super::super::NODE_FLEET.with(|v| v.get());
    if let Some(fleet) = super::super::node_fleet::NodeFleet::new(challenge,group) {
        let planner = Planner::new(&fleet.compact);
        let solution = fleet.run(challenge, &|c,s| planner.act(c,s))?;
        return save_solution(&solution);
    }
    let planner = Planner::new(challenge);
    let solution = super::super::independent_battery::planner::dispatch_independent(challenge, &|ch, state| planner.act(ch, state))?;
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
    shadow: std::cell::RefCell<Vec<f64>>,
    rolling_soc: std::cell::RefCell<Option<RollingSoc>>,
    observed_shadow_bias: std::cell::RefCell<Vec<f64>>,
}

struct RollingSoc {
    start: usize,
    forecast: Vec<f64>,
}

fn reliable_steps(age: usize, cell_width: f64, error: f64, minimum: usize, limit: usize) -> usize {
    if age == 0 || error <= 0.0 || cell_width <= 0.0 || limit <= minimum {
        return limit;
    }
    // Stop before the previous rate of drift would displace the fleet by two grid cells.
    let steps = 2.0 * age as f64 * cell_width / error;
    (steps as usize).clamp(minimum, limit)
}

impl RollingSoc {
    fn dense_window(&self, ch: &Challenge, state: &State, interval: usize, limit: usize) -> usize {
        let age = state.time_step - self.start;
        let m = ch.batteries.len();
        let Some(expected) = self.forecast.get(age * m..(age + 1) * m) else {
            return limit;
        };
        let error = state.socs.iter().zip(expected).map(|(a, b)| (a - b).abs()).sum();
        let span: f64 = ch.batteries.iter().map(|b| b.soc_max_mwh - b.soc_min_mwh).sum();
        reliable_steps(age, span / (S - 1) as f64, error, interval + CONGESTION_SMOOTH, limit)
    }

    fn needs_refit(&self, ch: &Challenge, state: &State, net: &Net, interval: usize) -> bool {
        let age = state.time_step - self.start;
        if age >= interval { return true; }
        if age < interval / 2 { return false; }

        let m = ch.batteries.len();
        let Some(expected) = self.forecast.get(age * m..(age + 1) * m) else { return true; };
        let mut net_error = 0.0;
        let mut absolute_error = 0.0;
        let mut one_step_energy = 0.0;
        for ((&observed, &forecast), battery) in state.socs.iter().zip(expected).zip(&ch.batteries) {
            let error = observed - forecast;
            net_error += error;
            absolute_error += error.abs();
            one_step_energy += 0.5 * DT * (battery.power_charge_mw + battery.power_discharge_mw);
        }
        // A system-wide energy shift or opposite local errors can invalidate the projected duals.
        if net_error.abs() > 0.5 * one_step_energy || absolute_error > one_step_energy {
            return true;
        }
        if absolute_error < 0.25 * one_step_energy { return false; }

        // A smaller error can still change which corridor is scarce. Project the amount of
        // inventory discrepancy that could reach each line in one physically bounded step.
        let t = state.time_step;
        net.possible_lines[t].iter().any(|&line| {
            let row = &net.pm[line * m..(line + 1) * m];
            let flow_error = row.iter().zip(state.socs.iter().zip(expected).zip(&state.action_bounds))
                .map(|(&ptdf, ((&observed, &forecast), &(lo, hi)))| {
                    ptdf * ((observed - forecast) / DT).clamp(lo, hi)
                }).sum::<f64>();
            (net.base_flow[t][line] + flow_error).abs() > 1.02 * ch.network.flow_limits[line]
        })
    }
}

impl Planner {
    pub(super) fn configured(ch: &Challenge, mode: usize) -> Self {
        MODE.with(|m| m.set(mode));
        reset_caches();
        Self::new(ch)
    }

    pub(super) fn install(&self, values: Vec<f64>) {
        *self.refined.borrow_mut() = Some(values);
    }

    pub(super) fn mean_price(&self, ch: &Challenge, t: usize, b: usize) -> f64 {
        let node=ch.batteries[b].node;
        let shadow=self.shadow.borrow();
        let deduction=shadow[b*ch.num_steps+t]/DT;
        ch.market.day_ahead_prices[t][node] + self.net.premium[t][node] - deduction
    }
    pub fn new(ch: &Challenge) -> Self {
        K_COARSE.with(|c| c.set(Some(INTERMEDIATE_K)));
        let net = Net::new(ch);
        let values = compile_tables_shift(ch, &[], &net);
        K_COARSE.with(|c| c.set(None));
        Planner {
            values,
            net,
            shadow: std::cell::RefCell::new(Vec::new()),
            refined: std::cell::RefCell::new(None),
            rolling_soc: std::cell::RefCell::new(None),
            observed_shadow_bias: std::cell::RefCell::new(Vec::new()),
        }
    }

    /// E4: roll the fleet forward on DA prices with the step LP from `state`, then
    /// rebuild the tables on congestion-adjusted prices (and the F1 aggregate).
    pub fn prepare(&self, ch: &Challenge, state: &State) {
        if !CONGESTION_TABLES || self.refined.borrow().is_some() { return; }
        // Damped fixed point: pi <- (pi + rollout prices on tables(pi)) / 2.
        let mut hints = vec![Vec::new(); ch.num_steps];
        let active_profile = if track_size(ch) == 40 { super::super::active_pilot_mode() } else { 0 };
        let physics=super::super::physics_mode();
        let student=if physics == 0 {super::super::student_mode()} else {0};
        let cheap=(physics != 0).then(||PhysicsPath::new(ch,&self.net,&self.values,state));
        let mut pi = if (3..=4).contains(&student) || physics != 0 {vec![0.;ch.num_steps*ch.batteries.len()]}
            else {congestion_prices(ch, state, &self.values, &self.net, &mut hints, active_profile)};

        // Dense-size fleets (60 <= m < 100) dominate seconds: one round fewer there.
        let m = ch.batteries.len();
        let mode = MODE.with(|m| m.get());
        let rounds = if mode & 128 != 0 { 3 } else if mode & 16 != 0 { 2 } else if (60..END_DRAIN_MIN_FLEET).contains(&track_size(ch)) { DENSE_ROUNDS } else if track_size(ch) >= END_DRAIN_MIN_FLEET { CAP_ROUNDS } else { CONGESTION_ROUNDS };
        if (1..=4).contains(&student) {
            let model=usize::from(student>=3);
            pi=distilled_shadow(ch,&self.net,&pi,model,usize::from(student==2 || student==4));
        }
        if let Some(model)=cheap {pi=model.shadow(ch,&self.net,physics==2);}
        for r in 1..rounds {
            if physics != 0 && (physics == 2 || r + 1 < rounds){continue;}
            if (1..=5).contains(&student) && (r+1<rounds || student==2 || student==4) {continue}

            let tk = if mode & LINEAR_PILOT_VALUE != 0 || (active_profile == 2 && r == 1 && r + 1 < rounds) {
                linear_pilot_values(ch, &self.net, &pi, &self.values)
            } else {
                K_COARSE.with(|c| c.set(Some(INTERMEDIATE_K)));
                let values = compile_tables_shift(ch, &pi, &self.net);
                K_COARSE.with(|c| c.set(None));
                values
            };
            let pk = if r + 1 == rounds && mode & CONDITIONAL_SHADOW != 0 {
                // Sample both network clearing prices from the same SOC and line headroom.
                self.net.shadow_response.replace(vec![0.0; m * ch.num_steps]);
                congestion_prices_seeded(ch, state, &tk, &self.net, &mut hints, 7, 0, None, None, if active_profile >= 3 { active_profile } else { 0 }, None)
            } else if r + 1 == rounds && (track_size(ch) <= 40 || mode & 64 != 0) {
                // G6: two sigma-perturbed full-horizon rollouts (small fleets).
                let phases=super::super::PILOT_PHASE.with(|v|v.get());
                if phases>0 {
                    staggered_prices94(ch,state,&tk,&self.net,&mut hints,&pi,active_profile,phases)
                }else{
                let second_prefix = super::super::SECOND_PILOT_SPAN.with(|v| v.get());
                let mut acc = vec![0.0; pi.len()];
                for sd in 1..=2u64 {
                    let prefix = if sd == 2 && second_prefix != 0 {
                        Some(second_prefix)
                    } else {
                        None
                    };
                    let q = congestion_prices_seeded(ch, state, &tk, &self.net, &mut hints, sd, 0, None, None, if active_profile >= 3 { active_profile } else { 0 }, prefix);
                    for (i, (average, &sample)) in acc.iter_mut().zip(&q).enumerate() {
                        // One complete path provides the prior after the second path ends.
                        if prefix.is_some_and(|n| i % ch.num_steps >= n) {
                            *average *= 2.0;
                        } else {
                            *average += 0.5 * sample;
                        }
                    }
                }
                acc
                }
            } else if r + 1 == rounds && track_size(ch) >= END_DRAIN_MIN_FLEET {
                // G19 run 8: RT sampled over the last 48 steps (multiday/capstone).
                congestion_prices_seeded(ch, state, &tk, &self.net, &mut hints, 1, 48, None, None, if active_profile >= 3 { active_profile } else { 0 }, None)
            } else {
                let proxy = if active_profile >= 3 || (active_profile == 2 && r == 1 && r + 1 < rounds) { active_profile } else { 0 };
                congestion_prices(ch, state, &tk, &self.net, &mut hints, proxy)
            };
            for (a, b) in pi.iter_mut().zip(pk.iter()) { let d = if (60..END_DRAIN_MIN_FLEET).contains(&track_size(ch)) { 0.8 } else { 0.5 }; *a = (1.0 - d) * *a + d * b; }
        }
        if mode & CUT_INVENTORY != 0 {
            let projection = self.net.cut_projection.borrow();
            let cuts = CutInventory::new(ch, &self.net, &hints, &projection);
            self.net.cut_inventory.replace(cuts);
        }
        if DECISION_HINTS_ON { DECISION_HINTS.with(|d| *d.borrow_mut() = hints.clone()); }
        if FLEET_CORRECTION > 0.0 { AGG.with(|a| *a.borrow_mut() = Some(aggregate_table(ch, &pi, &self.net.base_flow))); }
        let refined = compile_tables_shift(ch, &pi, &self.net);
        let pair_profile = super::super::pair_inventory_mode();
        if pair_profile > 0 && (31..=80).contains(&track_size(ch)) {
            let sensitivities = self.net.pm.chunks_exact(m).map(|row| row.to_vec()).collect::<Vec<_>>();
            let marginal = |i: usize, t: usize, soc: f64| {
                let b = &ch.batteries[i];
                let width = 0.02 * b.capacity_mwh;
                let lo = (soc - width).max(b.soc_min_mwh);
                let hi = (soc + width).min(b.soc_max_mwh);
                let value = |s| interpolate(&refined, i, t, s, b.capacity_mwh, ch.num_steps);
                (value(hi) - value(lo)) / (hi - lo).max(1e-8)
            };
            self.net.pair_inventory.replace(PairInventory::build(
                ch, &sensitivities, &self.net.base_flow, &self.net.premium, pair_profile, marginal,
            ));
        }
        *self.refined.borrow_mut() = Some(refined);
        if mode & (REFIT | (1 << 16)) != 0 { *self.shadow.borrow_mut() = pi; }
    }

    fn refresh(&self, ch: &Challenge, state: &State) -> bool {
        let initial=self.refined.borrow().is_none();
        self.prepare(ch, state);
        let mode = MODE.with(|m| m.get());
        let h = ch.num_steps;
        let t = state.time_step;
        let refit_step = if mode & EARLY_REFIT != 0 { h / 3 } else { h / 2 };
        let rolling = mode & ROLLING != 0;
        let interval = if mode & OFTEN != 0 { 12 } else { 24 };
        let adaptive = rolling && mode & ADAPTIVE_ROLLING != 0;
        let due = if !rolling {
            t == refit_step
        } else if t == 0 || t + 6 >= h {
            false
        } else if adaptive {
            self.rolling_soc.borrow().as_ref().map_or(t >= interval / 2, |roll| {
                roll.needs_refit(ch, state, &self.net, interval)
            })
        } else { t % interval == 0 };
        let cadence = super::super::REPLAN_CADENCE.with(|v| v.get());
        let (due, short_replan) = if cadence != 0 && rolling && t >= 6 && t + 6 < h {
            let due = t % interval.div_ceil(2) == 0;
            let full_interval = if cadence == 27 { interval * 2 } else { interval };
            (due, due && t % full_interval != 0)
        } else {
            (due, false)
        };
        if mode & REFIT != 0 && due {
            // Re-anchor the remaining dual-price trajectory at observed inventory.
            // Keep the first full-horizon prior and blend only future prices.
            let mut hints = DECISION_HINTS.with(|c| c.borrow().clone());
            let mut forecast = Vec::new();
            let mut line_response = Vec::new();
            let conditional_lines = rolling && mode & CONDITIONAL_LINE_SHADOW != 0;
            let full_end = if short_replan { (t + 14).min(h) } else { forecast_end(mode,t,h) };
            let truncated = if !short_replan && rolling && (31..=80).contains(&track_size(ch)) {
                roll_cap(super::super::rolling_student_mode(), track_size(ch))
                    .filter(|&(k, _)| t + k < full_end && (!adaptive || k >= interval))
            } else { None };
            let dense = track_size(ch) == 60 && adaptive && truncated.is_none() && mode & CUT_INVENTORY == 0;
            let variant = forecast_variant(ch);
            let dense_replan = dense && variant < 3;
            let truncated = if dense && variant == 3 {
                self.rolling_soc.borrow().as_ref()
                    .map(|roll| roll.dense_window(ch, state, interval, full_end - t))
                    .filter(|&steps| steps < full_end - t)
                    .map(|steps| (steps, RollTail::Omit))
            } else { truncated };
            // The next inventory check forces a refit by interval. Keep all three
            // inventory paths until then. Further duals and continuation values
            // come from the prior, with a full smoothing stencil at the join.
            let truncated = if dense_replan && t + interval < full_end {
                Some((interval, RollTail::Omit))
            } else { truncated };
            let cleared = truncated.map_or(full_end, |(k, _)| t + k);
            let collect_soc = adaptive || truncated.is_some();
            let mut next = congestion_prices_seeded(
                ch,
                state,
                self.refined.borrow().as_ref().unwrap(),
                &self.net,
                &mut hints,
                0,
                0,
                collect_soc.then_some(&mut forecast),
                conditional_lines.then_some(&mut line_response),
                0,
                Some(cleared),
            );
            if dense_replan || (short_replan && track_size(ch) == 40 && mode & CUT_INVENTORY != 0) {
                let sample_end = if dense_replan { cleared } else { full_end };
                let simulate = |seed| {
                    let mut sample_hints = hints.clone();
                    let mut response = Vec::new();
                    let mut inventory = Vec::new();
                    let sample = congestion_prices_seeded(
                        ch, state, self.refined.borrow().as_ref().unwrap(), &self.net,
                        &mut sample_hints, seed, 0, dense_replan.then_some(&mut inventory),
                        conditional_lines.then_some(&mut response), 0, Some(sample_end),
                    );
                    (sample, response, inventory)
                };
                let (up, up_response, up_soc) = simulate(SHORT_FORECAST_PLUS);
                let (down, down_response, down_soc) = simulate(SHORT_FORECAST_MINUS);
                let blend = |central: f64, a: f64, b: f64| 0.5 * central + 0.25 * ((0.0 + a) + b);
                let central_rows = next.chunks_exact_mut(h).chain(line_response.chunks_exact_mut(h));
                let up_rows = up.chunks_exact(h).chain(up_response.chunks_exact(h));
                let down_rows = down.chunks_exact(h).chain(down_response.chunks_exact(h));
                for ((central, a), b) in central_rows.zip(up_rows).zip(down_rows) {
                    for k in t..sample_end { central[k] = blend(central[k], a[k], b[k]); }
                }
                for ((central, a), b) in forecast.iter_mut().zip(up_soc).zip(down_soc) {
                    *central = blend(*central, a, b);
                }
            }
            let mut shadow_end = full_end;
            let mut response_end = full_end;
            if let Some((k, tail)) = truncated {
                let shadow_safe = cleared - CONGESTION_SMOOTH;
                shadow_end = match tail {
                    RollTail::Both | RollTail::ShadowOnly => full_end,
                    _ => shadow_safe,
                };
                response_end = match tail {
                    RollTail::Both | RollTail::ResponseOnly => full_end,
                    RollTail::KeepExactResponse | RollTail::ShadowOnly => cleared - 1,
                    RollTail::Omit => shadow_safe,
                };
                if shadow_end == full_end || response_end == full_end {
                    let prior = self.shadow.borrow();
                    let prior_response = self.net.conditional_line_shadow.borrow();
                    let input = RollInputs::new(ch, &self.net, state, &prior, &prior_response,
                                                &next, &line_response, &forecast, k);
                    (next, line_response) = predict_rolling(&input, shadow_end, response_end);
                }
            }
            if rolling && super::super::rolling_bellman_mode() == 1 {
                shadow_end = shadow_end.min(t + 12);
                response_end = response_end.min(t + 12);
            }
            let end = shadow_end.max(response_end);
            if adaptive {
                self.rolling_soc.replace(Some(RollingSoc { start: t, forecast }));
            }
            let mut prior = self.shadow.borrow_mut();
            if mode & CUT_INVENTORY != 0 {
                if let Some(cuts) = self.net.cut_inventory.borrow_mut().as_mut() {
                    cuts.refresh(ch, &self.net, &self.net.cut_projection.borrow(), t, end);
                }
            }
            let exact_end = if rolling && mode & AFFINE_ROLLING_TAIL != 0 { (t + 8).min(end) } else { end };
            let approximate_tail = exact_end < end;
            let tail_len = end - exact_end;
            let mut tail_price_delta = if approximate_tail { vec![0.0; ch.batteries.len() * tail_len] } else { Vec::new() };
            let weight = if mode & STRONG_UPDATE != 0 { 0.8 } else if mode & BLEND_DUALS == 0 { 0.5 } else { 0.25 };
            let sparse = rolling && mode & SPARSE_REFIT != 0;
            let min_shift = if mode & FILTER_SMALL_REFITS != 0 { DT * 1.5 } else { 0.0 };
            let mut changed_ends = Vec::with_capacity(ch.batteries.len());
            let observed_bias = self.observed_shadow_bias.borrow();
            for (battery, (old, new)) in prior.chunks_exact_mut(h).zip(next.chunks_exact(h)).enumerate() {
                let bias = observed_bias.get(battery).copied().unwrap_or(0.0);
                let mut last = t;
                for i in t..shadow_end {
                    let forecast = if bias == 0.0 { new[i] } else {
                        // The correction is local to the inventory and bottlenecks just observed.
                        let decay = (1.0 - (i - t) as f64 / 16.0).max(0.0);
                        new[i] + 0.75 * decay * bias
                    };
                    let delta = weight * (forecast - old[i]);
                    if !sparse || delta.abs() > min_shift {
                        old[i] += delta;
                        last = i + 1;
                        if approximate_tail && i >= exact_end {
                            tail_price_delta[battery * tail_len + i - exact_end] = delta;
                        }
                    }
                }
                changed_ends.push(last);
            }
            if conditional_lines {
                let mut response = self.net.conditional_line_shadow.borrow_mut();
                response.resize(ch.batteries.len() * h, 0.0);
                let future_only = matches!(forecast_variant(ch), 1 | 2 | 11);
                for (battery, new) in line_response.chunks_exact(h).enumerate() {
                    let row = &mut response[battery * h..(battery + 1) * h];
                    for i in t..response_end {
                        let left = i.saturating_sub(1).max(t + usize::from(future_only && i > t));
                        let right = (i + 1).min(response_end.max(cleared) - 1);
                        let local = 0.50 * new[i] + 0.25 * (new[left] + new[right]);
                        let delta = weight * (local - row[i]);
                        row[i] += delta;
                        if approximate_tail && i >= exact_end {
                            // A marginal sale tends to occur on a modest positive common shock.
                            tail_price_delta[battery * tail_len + i - exact_end] += 0.2 * delta;
                        }
                    }
                    // Refresh even where the average shadow is unchanged, if sparse mode is used.
                    changed_ends[battery] = changed_ends[battery].max(response_end);
                }
            }
            let values = if rolling {
                let mut previous = self.refined.borrow_mut().take().unwrap();
                if approximate_tail {
                    correct_rolling_tail(ch, &self.net, &tail_price_delta, exact_end, end, &mut previous);
                    // Rebuild the near window exactly, using the corrected terminal row.
                    compile_window(ch, &prior, &self.net, t, exact_end, previous, None)
                } else {
                    compile_window(ch, &prior, &self.net, t, end, previous, sparse.then_some(&changed_ends))
                }
            } else { compile_remaining(ch, &prior, &self.net, t) };
            *self.refined.borrow_mut() = Some(values);
            DECISION_HINTS.with(|c| *c.borrow_mut() = hints);
        }
        initial || (mode & REFIT != 0 && due)
    }
    pub fn act(&self, ch:&Challenge,state:&State)->Result<Vec<f64>> {
        self.refresh(ch,state);
        let mode=MODE.with(|v|v.get());let rolling=mode & ROLLING!=0;
        let mut live_shadow = Vec::new();
        let observe = mode & OBSERVED_SHADOW_BIAS != 0 && rolling;
        let action = match self.refined.borrow().as_ref() {
            Some(v) => decide(ch, state, v, &self.net, observe.then_some(&mut live_shadow)),
            None => decide(ch, state, &self.values, &self.net, None),
        };
        if action.is_ok() && !live_shadow.is_empty() {
            self.observe_live_shadow(ch, state, &live_shadow);
        }
        action
    }

    fn observe_live_shadow(&self, ch: &Challenge, state: &State, actual: &[f64]) {
        let t = state.time_step;
        let h = ch.num_steps;
        let prior = self.shadow.borrow();
        if prior.is_empty() { return; }
        let mut bias = self.observed_shadow_bias.borrow_mut();
        bias.resize(actual.len(), 0.0);
        for (i, (&actual, bias)) in actual.iter().zip(bias.iter_mut()).enumerate() {
            let node = ch.batteries[i].node;
            let day_ahead = ch.market.day_ahead_prices[t][node];
            let spread = (day_ahead * ch.market.params.volatility).max(3.0);
            let surprise = (state.rt_prices[node] - day_ahead - self.net.premium[t][node]).abs();
            let confidence = (1.0 - surprise / (1.75 * spread)).max(0.0);
            let residual = (actual - prior[i * h + t]).clamp(-DT * 8.0, DT * 8.0);
            *bias = 0.87 * *bias + 0.13 * confidence * residual;
        }
    }

    /// The tables the decisions use (for diagnostics).
    pub fn tables(&self) -> Vec<f64> { self.refined.borrow().clone().unwrap_or_else(|| self.values.clone()) }
}

fn value_idx(bi: usize, t: usize, si: usize, horizon: usize) -> usize {
    (bi * (horizon + 1) + t) * S + si
}

fn stock_coordinate(soc: f64, capacity: f64) -> (usize, f64) {
    let low = capacity * 0.10;
    let high = capacity * 0.90;
    let w = ((soc.clamp(low, high) - low) / (high - low) * (S - 1) as f64)
        .clamp(0.0, (S - 1) as f64);
    let j = (w.floor() as usize).min(S - 2);
    let z = w - j as f64;
    (j, z)
}

// Arithmetic location supplies the initial cell. The stored knots decide exact
// endpoint inclusion even when reconstructing a grid point rounded by one ULP.
fn stock_boundary(knots: &[f64], endpoint: f64, mut cell: usize, inclusive: bool) -> usize {
    let before = |k: usize| knots[k] < endpoint || (inclusive && knots[k] == endpoint);
    while cell > 0 && !before(cell - 1) { cell -= 1; }
    while cell < knots.len() && before(cell) { cell += 1; }
    cell
}

fn interpolate(values: &[f64], bi: usize, t: usize, soc: f64, capacity: f64, horizon: usize) -> f64 {
    let (j, z) = stock_coordinate(soc, capacity);
    let start = value_idx(bi, t, 0, horizon);
    values[start + j] * (1.0 - z) + values[start + j + 1] * z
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

/// E[(Z - z)+] for Z ~ N(0,1), tabulated at z = 0, 1/8, ..., 8.
const NORMAL_HINGE: [f64; 65] = [
    3.9894228040143e-01, 3.3955496504851e-01, 2.8634469822358e-01, 2.3916875637204e-01,
    1.9779655740131e-01, 1.6192001289494e-01, 1.3116691787215e-01, 1.0511641463260e-01,
    8.3315470587686e-02, 6.5295313996790e-02, 5.0586868305453e-02, 3.8734397225207e-02,
    2.9306793762605e-02, 2.1906189080853e-02, 1.6173794314832e-02, 1.1793097516827e-02,
    8.4907026168296e-03, 6.0352090533849e-03, 4.2345883618168e-03, 2.9325224775352e-03,
    2.0041371791282e-03, 1.3515046439235e-03, 8.9921360519102e-04, 5.9022502712880e-04,
    3.8215431704772e-04, 2.4405397548490e-04, 1.5371666952977e-04, 9.5479090312024e-05,
    5.8480918421423e-05, 3.5318890912685e-05, 2.1030862864430e-05, 1.2346282479114e-05,
    7.1452584324055e-06, 4.0764049400109e-06, 2.2924019977336e-06, 1.2706796171435e-06,
    6.9421204562020e-07, 3.7379986335158e-07, 1.9836188639109e-07, 1.0373650412225e-07,
    5.3461655338325e-08, 2.7150298982097e-08, 1.3586671747342e-08, 6.6995156268402e-09,
    3.2550068630502e-09, 1.5582086237868e-09, 7.3494042577146e-10, 3.4152284169644e-10,
    1.5635697959708e-10, 7.0523528195946e-11, 3.1337177394039e-11, 1.3717820688383e-11,
    5.9156235254421e-12, 2.5130276734288e-12, 1.0516395868163e-12, 4.3351231385867e-13,
    1.7603260116375e-13, 7.0410035438377e-14, 2.7740785524019e-14, 1.0765617044458e-14,
    4.1151778345820e-15, 1.5493930088836e-15, 5.7458188384100e-16, 2.0987171316113e-16,
    7.5502624119436e-17,
];

#[inline]
fn normal_hinge(z: f64) -> f64 {
    // Symmetry gives E[(Z+a)+] = a + E[(Z-a)+] for a >= 0.
    let offset = (-z).max(0.0);
    let scaled = z.abs() * 8.0;
    if scaled >= 64.0 { return offset; }
    let i = scaled as usize;
    let left = NORMAL_HINGE[i];
    offset + (left + (scaled - i as f64) * (NORMAL_HINGE[i + 1] - left))
}

#[inline]
fn push_price_line(hull: &mut [(f64, f64, f64)], count: &mut usize, slope: f64, intercept: f64) {
    let mut start = f64::NEG_INFINITY;
    while *count > 0 {
        let (previous_slope, previous_intercept, previous_start) = hull[*count - 1];
        // Distinct actions can have identical slopes when the DA price is zero.
        if slope == previous_slope {
            if intercept <= previous_intercept { return; }
        } else {
            start = (previous_intercept - intercept) / (slope - previous_slope);
            if start > previous_start { break; }
        }
        *count -= 1;
        start = f64::NEG_INFINITY;
    }
    hull[*count] = (slope, intercept, start);
    *count += 1;
}

/// Per battery and step: (charge, discharge) deliverability in [0,1].
/// F1: value table [t][S grid over lo..hi] of the fleet as one aggregate battery.
/// Capacity and power are summed; power is scaled by the fleet-wide corridor room
/// (the share of a full simultaneous fleet move the lines carry). Price is the
/// capacity-weighted DA minus congestion shift; the same RT scenarios as the tables.
/// Returns (table, lo, hi).
fn aggregate_table(ch: &Challenge, pi: &[f64], base_flows: &[Vec<f64>]) -> (Vec<f64>, f64, f64) {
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
    if SALVAGE > 0.0 && track_size(ch) >= SALVAGE_MIN_FLEET {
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
    // Largest fleet net discharge / charge the lines carry, every MOVE_EVERY steps
    // (exogenous flows change slowly), held in between.
    let mut moves = vec![(0.0, 0.0); h];
    for t in 0..h {
        moves[t] = if t % MOVE_EVERY == 0 {
            let base = &base_flows[t];
            (fleet_max_move(ch, base, 1.0), fleet_max_move(ch, base, -1.0))
        } else { moves[t - 1] };
    }
    for t in (0..h).rev() {
        let (pd, pc) = moves[t];
        let mut da = 0.0;
        for (i, b) in bats.iter().enumerate() {
            let shift = if pi.is_empty() { 0.0 } else { pi[i * h + t] / DT };
            da += (ch.market.day_ahead_prices[t][b.node] - shift) * b.capacity_mwh;
        }
        da /= cap;
        let _ = m;
        for si in 0..S {
            let soc = grid(si);
            let mut cand: Vec<(f64, f64)> = Vec::with_capacity(K);
            let kk = k_eff(track_size(ch));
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
    let mut lp = Tableau::<false, false>::new(&vec![1.0; m], &ub, 2 * limits.len(), &[], m, 0, false, false);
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
                    let coefficients = (0..m).map(|i| sg * coef(l, i));
                    lp.add_row(coefficients, limits[l] - 1e-7 - sg * base[l], &x);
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

fn deliverability(ch: &Challenge, base_flows: &[Vec<f64>]) -> std::rc::Rc<Vec<(f64, f64)>> {
    let (h, m) = (ch.num_steps, ch.batteries.len());
    // Only the whole-horizon floor or the capstone-size end drain read it.
    let key = (h, m, ch.batteries.iter().map(|b| b.capacity_mwh).sum::<f64>().to_bits());
    if let Some(v) = DELIVER_CACHE.with(|c| c.borrow().as_ref().filter(|(k, _)| *k == key).map(|(_, v)| v.clone())) { return v; }
    let v = std::rc::Rc::new(
        if DELIVER_FLOOR >= 1.0 && track_size(ch) > 40 && (END_DRAIN_FLOOR >= 1.0 || track_size(ch) < END_DRAIN_MIN_FLEET) {
            vec![(1.0, 1.0); m * h]
        } else {
            deliverability_compute(ch, base_flows)
        }
    );
    DELIVER_CACHE.with(|c| *c.borrow_mut() = Some((key, v.clone())));
    v
}

fn deliverability_compute(ch: &Challenge, base_flows: &[Vec<f64>]) -> Vec<(f64, f64)> {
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
    let supports:Vec<Vec<usize>>=if super::super::tile_mode()!=0{
        ch.batteries.iter().zip(&reaches).map(|(b,reach)|(0..lcount).filter(|&l|ptdf[l][b.node].abs()>=0.1*reach).collect()).collect()
    }else{Vec::new()};
    for t in 0..h {
        let base = &base_flows[t];
        let th_dis: Vec<f64> = (0..lcount).map(|l| room(base[l], d_dis[l], limits[l])).collect();
        let th_chg: Vec<f64> = (0..lcount).map(|l| room(base[l], d_chg[l], limits[l])).collect();
        for (bi, b) in ch.batteries.iter().enumerate() {
            let reach = reaches[bi];
            let (mut tc, mut td) = (1.0_f64, 1.0_f64);
            if let Some(lines)=supports.get(bi){
                for &l in lines{tc=tc.min(th_chg[l]);td=td.min(th_dis[l]);}
            }else{            for l in 0..lcount {
                if ptdf[l][b.node].abs() < 0.1 * reach { continue; }
                tc = tc.min(th_chg[l]);
                td = td.min(th_dis[l]);
            }}
            out[bi * h + t] = (tc, td);
        }
    }
    out
}



/// Congestion price ($ per MW of injection, per step) for each battery and step
/// along a rollout that uses DA prices as the RT forecast.
/// `hints[t]` carries each step's positive-dual line sides from one rollout round to the next.
fn congestion_prices(ch: &Challenge, st0: &State, values: &[f64], net: &Net, hints: &mut [Vec<(usize, usize)>], proxy: u8) -> Vec<f64> {
    congestion_prices_seeded(ch, st0, values, net, hints, 0, 0, None, None, proxy, None)
}

fn forecast_variant(ch: &Challenge) -> u8 {
    if !matches!(track_size(ch), 40 | 60) || ch.num_steps != 192 {
        return 0;
    }
    let variant = super::super::effort::VARIANT.with(|v| v.get());
    if multiday_response(ch, variant) { 1 } else { variant }
}

fn multiday_response(ch: &Challenge, variant: u8) -> bool {
    matches!(variant, 3 | 4)
        && (ch.network.num_nodes, ch.num_steps) == (80, 192)
        && ch.batteries.len() <= 40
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
fn shock_uniform(t: usize, node: usize, salt: u64) -> f64 {
    let mut z = (t as u64).wrapping_mul(0x9E3779B97F4A7C15) ^ (node as u64).wrapping_mul(0xD1B54A32D192ED03) ^ salt;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
    (((z ^ (z >> 31)) >> 12) as f64 + 0.5) / 4503599627370496.0
}
fn hash_uniform(seed: u64, t: usize, k: usize) -> f64 { 1.0 / (1.0 + (-1.702 * hash_normal(seed, t, k)).exp()) }

/// seed 0: rollout on DA. seed > 0 with tail 0: iid sigma noise over the whole horizon (G6).
/// seed > 0 with tail L: RT-model sample (common factor, noise, jumps) over the last L steps only.
fn forecast_end(mode: usize, start: usize, h: usize) -> usize {
    if start == 0 || mode & ROLLING == 0 { h }
    else {
        let window = match super::super::rolling_forecast_window() {
            0 if mode & SHORT_WINDOW != 0 => 24,
            0 => 48,
            value => value,
        };
        (start + window).min(h)
    }
}

const SHORT_FORECAST_PLUS: u64 = 101;
const SHORT_FORECAST_MINUS: u64 = 102;

struct ForecastPath {
    seed: u64,
    rows: Vec<Option<Vec<f64>>>,
}

fn pilot_price94(ch:&Challenge,net:&Net,time:usize,seed:u64,tail:usize)->Vec<f64>{
        let h=ch.num_steps;
        let mut next = ch.market.day_ahead_prices[time].clone();
        if matches!(seed, SHORT_FORECAST_PLUS | SHORT_FORECAST_MINUS) {
            use tig_challenges::energy_arbitrage::constants::{LAMBDA_MIN, LAMBDA_MAX, RHO_SPATIAL};
            let direction = if seed == SHORT_FORECAST_PLUS { 1.0 } else { -1.0 };
            let scale = direction * std::f64::consts::SQRT_2 * ch.market.params.volatility;
            let common = RHO_SPATIAL.sqrt() * normal_scenario95(time, 0x82a8);
            let local_scale = (1.0 - RHO_SPATIAL).sqrt();
            for &node in &net.modeled_nodes {
                let local = local_scale * normal_scenario95(time, node as u64 + 1);
                let spot = next[node] * (1.0 + scale * (common + local));
                next[node] = (spot + net.premium[time][node]).clamp(LAMBDA_MIN, LAMBDA_MAX);
            }
            return next;
        }
        let mode=MODE.with(|m|m.get());
        let design=super::super::PRICE_SCENARIOS.with(|m|m.get());
        if design>0 && tail==0 && (seed==1 || seed==2){
            let params=&ch.market.params;
            let t=time;
            if design==1 && mode & 64 == 0 {
                // Values at nodes without storage never enter a storage bid.
                for &node in &net.modeled_nodes {
                    next[node]*=(1.+params.volatility*hash_normal(seed,t,node)).max(0.05);
                }
            }else{
                let mirror=if seed==2{-1.}else{1.};
                let common=mirror*normal_scenario95(t,0x82a8);
                let rho:f64=match design{2=>0.,3|5=>0.35,_=>0.70};
                let root_rho=rho.sqrt();let independent=(1.-rho).sqrt();
                for &node in &net.modeled_nodes {
                    let noise=mirror*normal_scenario95(t,node as u64+1);
                    let mut relative=1.+params.volatility*(root_rho*common+independent*noise);
                    if design>=5 {
                        let jump=scenario_bits95(t as u64 ^ (node as u64+1).wrapping_mul(0xd1b54a32d192ed03) ^ 0xd4af073a);
                        let u=(((jump>>12) as f64)+0.5)/4503599627370496.;
                        let u=if seed==2{1.-u}else{u};
                        if u<params.jump_probability{relative+=(u/params.jump_probability).max(1e-10).powf(-1./params.tail_index);}
                    }
                    next[node]=(relative*next[node]).clamp(-200.,5000.);
                }
            }
        }else if seed > 0 && seed != 7 {
            let p = &ch.market.params;
            if tail == 0 && MODE.with(|v| v.get() & 64 != 0) {
                // The second trajectory mirrors the common and the local shock.
                // Both scenarios use only the public price law and DA forecasts.
                let sign = if seed == 1 { 1.0 } else { -1.0 };
                let rho = tig_challenges::energy_arbitrage::constants::RHO_SPATIAL;
                let common = rho.sqrt() * hash_normal(0x71c5, time, usize::MAX >> 1);
                for (k, x) in next.iter_mut().enumerate() {
                    let da = *x;
                    let shock = common + (1.0 - rho).sqrt() * hash_normal(0x71c5, time, k);
                    *x = da * (1.0 + sign * p.volatility * shock);
                    let u = shock_uniform(time, k, 0x83de);
                    let u = if seed == 1 { u } else { 1.0-u };
                    if u < p.jump_probability {
                        let tail = (u / p.jump_probability).max(1e-10);
                        *x += da * tail.powf(-1.0/p.tail_index);
                    }
                }
            } else if tail == 0 {
                for (k, x) in next.iter_mut().enumerate() { *x *= (1.0 + p.volatility * hash_normal(seed, time, k)).max(0.05); }
            } else if time + tail >= h {
                let zc = hash_normal(seed, time, usize::MAX >> 1);
                for (k, x) in next.iter_mut().enumerate() {
                    let da = *x;
                    *x = da * (1.0 + p.volatility * (0.836660 * zc + 0.547723 * hash_normal(seed, time, k))).max(0.05);
                    if hash_uniform(seed ^ 0xA5A5, time, k) < p.jump_probability {
                        *x += da * (1.0 - hash_uniform(seed ^ 0x5A5A, time, k).min(0.999)).powf(-1.0 / p.tail_index);
                    }
                }
            }
        }
        for (price, add) in next.iter_mut().zip(&net.premium[time]) { *price += add; }
        next
}
fn congestion_prices_seeded(ch: &Challenge, st0: &State, values: &[f64], net: &Net, hints: &mut [Vec<(usize, usize)>], seed: u64, tail: usize, mut forecast_soc: Option<&mut Vec<f64>>, mut forecast_lines: Option<&mut Vec<f64>>, proxy: u8, horizon: Option<usize>) -> Vec<f64> {
    let h = ch.num_steps;
    let m = ch.batteries.len();
    let mut pi = vec![0.0; m * h];
    let mut st = st0.clone();
    let mut market_row = if let Some(forecast) = forecast_lines.as_deref_mut() {
        forecast.resize(m * h, 0.0);
        vec![0.0; m]
    } else { Vec::new() };
    let mode = MODE.with(|m| m.get());
    let mut cut_projection = (mode & CUT_INVENTORY != 0).then(|| net.cut_projection.borrow_mut());
    if let Some(projection) = &mut cut_projection { projection.resize(h * m, 0.0); }
    let end = forecast_end(mode, st0.time_step, h).min(horizon.unwrap_or(h));
    let local_market = st0.time_step > 0 && mode & ROLLING != 0 && mode & LOCAL_MARKET_SHADOW != 0;
    let market_radius = if local_market {
        ch.market.params.volatility
            * (3.0 * tig_challenges::energy_arbitrage::constants::RHO_SPATIAL).sqrt()
    } else { 0.0 };
    let stride = if st0.time_step > 0 && mode & FINE_ROLLING_ROWS != 0 {
        // Refits start at observed inventory and use the same continuation as live dispatch.
        if track_size(ch) >= 60 { 4 } else { 2 }
    } else if track_size(ch) >= 60 {
        DENSE_ROLLOUT_STRIDE
    } else {
        ROLLOUT_GRID_STRIDE
    };
    let mut holes = Vec::new();
    // Short replans overlap in time. Each quoted public price row is fixed by
    // this instance, scenario and time, independent of the simulated inventory.
    let mut paths = net.forecast_paths.borrow_mut();
    let mut cached = if tail == 0 && matches!(track_size(ch), 40 | 60) &&
        matches!(seed, 0 | SHORT_FORECAST_PLUS | SHORT_FORECAST_MINUS) {
        let index = paths.iter().position(|path| path.seed == seed).unwrap_or_else(|| {
            paths.push(ForecastPath { seed, rows: vec![None; h] });
            paths.len() - 1
        });
        Some(&mut paths[index].rows)
    } else { None };
    for t in st0.time_step..end {
        if let Some(forecast) = forecast_soc.as_deref_mut() {
            forecast.extend_from_slice(&st.socs);
        }
        let hint: &[(usize, usize)] = if ROLLOUT_HINTS { &hints[t] } else { &[] };
        market_row.fill(0.0);
        let calculate_response = !market_row.is_empty();
        let approximate = if (1..=2).contains(&proxy) && t > 1 && t % 2 == 1 && t + 1 < end {
            approximate_pilot_step(ch, &st, values, net, &pi, proxy == 1)
        } else { None };
        let central = if let Some(action) = approximate {
            holes.push(t);
            Some((action, vec![0.0; m], hints[t - 1].clone()))
        } else {
            if proxy >= 3 { ACTIVE_PILOT_CERTIFICATE.with(|mode| mode.set(proxy)); }
            let exact = lp_step_duals(ch, &st, values, net, stride, hint, false, calculate_response.then_some(market_row.as_mut_slice()));
            if proxy >= 3 { ACTIVE_PILOT_CERTIFICATE.with(|mode| mode.set(0)); }
            exact
        };
        if let Some(forecast) = forecast_lines.as_deref_mut() {
            for (i, &coefficient) in market_row.iter().enumerate() {
                forecast[i * h + t] = coefficient;
            }
        }
        let probe_market = local_market && t > st0.time_step && central.is_some() && !net.possible_lines[t].is_empty();
        let (mut u, mut p, tight) = central.unwrap_or_else(|| (vec![0.0; m], vec![0.0; m], Vec::new()));
        if probe_market {
            use tig_challenges::energy_arbitrage::constants::{LAMBDA_MAX, LAMBDA_MIN};
            // The central path already includes the mean premium from the prior exogenous flow.
            // Clear three common-price outcomes from the same projected inventory.
            let mut probe = st.clone();
            let mut solve = |sign: f64| {
                for (node, price) in probe.rt_prices.iter_mut().enumerate() {
                    let radius = market_radius * ch.market.day_ahead_prices[t][node];
                    *price = (st.rt_prices[node] + sign * radius).clamp(LAMBDA_MIN, LAMBDA_MAX);
                }
                lp_step_duals(ch, &probe, values, net, stride, &tight, false, None)
            };
            if let (Some((low_u, low_p, _)), Some((high_u, high_p, _))) = (solve(-1.0), solve(1.0)) {
                for i in 0..m {
                    u[i] = (4.0 * u[i] + low_u[i] + high_u[i]) / 6.0;
                    p[i] = (4.0 * p[i] + low_p[i] + high_p[i]) / 6.0;
                }
            }
        }
        if seed == 7 {
            let mut probe = st.clone();
            let common_sigma = ch.market.params.volatility
                * tig_challenges::energy_arbitrage::constants::RHO_SPATIAL.sqrt();
            let shocks = ch.market.day_ahead_prices[t].iter()
                .map(|price| price.abs() * common_sigma).collect::<Vec<_>>();
            let mut duals = Vec::with_capacity(2);
            for sign in [-1.0, 1.0] {
                for (node, price) in probe.rt_prices.iter_mut().enumerate() {
                    *price = st.rt_prices[node] + sign * shocks[node];
                }
                if let Some((_, dual, _)) = lp_step_duals(ch, &probe, values, net, stride, &tight, false, None) {
                    duals.push(dual);
                }
            }
            if duals.len() == 2 {
                let mut response = net.shadow_response.borrow_mut();
                for (i, battery) in ch.batteries.iter().enumerate() {
                    let spread = 2.0 * DT * shocks[battery.node];
                    if spread > 1e-8 {
                        response[i*h+t] = ((duals[1][i] - duals[0][i]) / spread).clamp(-0.9, 0.9);
                    }
                }
            }
        }
        if let Some(projection) = &mut cut_projection {
            let row = &mut projection[t * m..(t + 1) * m];
            if seed == 2 {
                for (previous, &action) in row.iter_mut().zip(&u) { *previous = 0.5 * (*previous + action); }
            } else { row.copy_from_slice(&u); }
        }
        hints[t] = tight;
        for i in 0..m { pi[i * h + t] = p[i]; }
        if t + 1 >= end { break; }
        if let Some(rows) = cached.as_deref_mut() {
            let next = rows[t+1].get_or_insert_with(|| pilot_price94(ch, net, t+1, seed, tail));
            st.rt_prices.clone_from(next);
        } else {
            st.rt_prices = pilot_price94(ch,net,t+1,seed,tail);
        }
        // The forecast needs only SOC and the future action bounds. LP actions
        // have already been constrained, and the zero fallback leaves SOC fixed.
        for (i, battery) in ch.batteries.iter().enumerate() {
            st.socs[i] = battery.apply_action_to_soc(u[i], st.socs[i]);
            let room = (battery.soc_max_mwh - st.socs[i]).max(0.0);
            let stored = (st.socs[i] - battery.soc_min_mwh).max(0.0);
            st.action_bounds[i] = (
                -battery.power_charge_mw.min(room / (battery.efficiency_charge * DT)),
                battery.power_discharge_mw.min(stored * battery.efficiency_discharge / DT),
            );
        }
        st.time_step = t + 1;
    }
    fill_active_holes(&mut pi, hints, &holes, h);
    // Single-step duals jump between LP vertices; smooth each battery's series.
    let w = CONGESTION_SMOOTH as isize;
    let first = if mode & ROLLING != 0 { st0.time_step as isize } else { 0 };
    let future_only = first > 0 && matches!(forecast_variant(ch), 1 | 2 | 11);
    let preserve_sign = mode & 1 != 0;
    let mut out = vec![0.0; m * h];
    for i in 0..m {
        for t in st0.time_step as isize..end as isize {
            let earliest = if future_only && t > first { first + 1 } else { first };
            let (a, b) = ((t - w).max(earliest), (t + w).min(end as isize - 1));
            let at = |k: isize| pi[i * h + k as usize];
            let center = at(t);
            let avg = (a..=b).map(at).sum::<f64>() / (b - a + 1) as f64;
            out[i * h + t as usize] = if preserve_sign {
                // Preserve the current nodal shadow when the neighboring duals change sign.
                // During a quiet step keep some forecast weight on nearby congestion.
                if center.abs() < 1e-9 { 0.5 * avg } else {
                    let mut sum = center;
                    let mut weight = 1.0;
                    for dir in [-1isize, 1] {
                        for step in 1..=w {
                            let k = t + dir * step;
                            if k < a || k > b || at(k)*center <= 0.0 { break; }
                            let wgt = 1.0 / (step + 1) as f64;
                            sum += at(k) * wgt;
                            weight += wgt;
                        }
                    }
                    0.5 * avg + 0.5 * sum / weight
                }
            } else { avg };
        }
    }
    out
}

/// First-order response of the inventory value to the nodal shadow-price trajectory.
/// The shadow is charged at the likely marginal discharge time rather than at purchase.
/// The rollout still clears every step against all physical network rows.
fn linear_pilot_values(ch: &Challenge, net: &Net, pi: &[f64], original: &[f64]) -> Vec<f64> {
    let h = ch.num_steps;
    let mut values = original.to_vec();
    for (i, battery) in ch.batteries.iter().enumerate() {
        let shadows = &pi[i * h..(i + 1) * h];
        if shadows.iter().all(|&x| x == 0.0) { continue; }
        let capacity = battery.soc_max_mwh - battery.soc_min_mwh;
        let step = capacity / (S - 1) as f64;
        let efficiency = battery.efficiency_discharge;
        let node = battery.node;
        let mut sale_shadow = 0.0;
        for t in (0..h).rev() {
            let next = value_idx(i, t + 1, S / 2, h);
            let marginal = (original[next + 2] - original[next - 2]) / (4.0 * step);
            let hazard = marginal_sale_hazard(ch, net, t, node, marginal, efficiency);
            sale_shadow += hazard * (shadows[t] - sale_shadow);
            let shift_per_grid_step = -sale_shadow * efficiency * step / DT;
            let row = value_idx(i, t, 0, h);
            for (soc, value) in values[row..row + S].iter_mut().enumerate() {
                *value += shift_per_grid_step * soc as f64;
            }
        }
    }
    values
}

#[inline]
fn marginal_sale_hazard(ch: &Challenge, net: &Net, t: usize, node: usize, marginal: f64, efficiency: f64) -> f64 {
    let threshold = marginal / efficiency + TX;
    let da = ch.market.day_ahead_prices[t][node];
    let scale = (da * ch.market.params.volatility).max(3.0);
    let standardized = (da + net.premium[t][node] - threshold) / scale;
    let discharge_signal = (0.5 + 0.25 * standardized).clamp(0.0, 1.0);
    // A distributed sale time avoids treating the next high price as certain.
    0.08 + 0.36 * discharge_signal
}

fn correct_rolling_tail(ch: &Challenge, net: &Net, change: &[f64], start: usize, end: usize, values: &mut [f64]) {
    let horizon = ch.num_steps;
    for (i, (battery, shifts)) in ch.batteries.iter().zip(change.chunks_exact(end - start)).enumerate() {
        if shifts.iter().all(|&x| x == 0.0) { continue; }
        let step = (battery.soc_max_mwh - battery.soc_min_mwh) / (S - 1) as f64;
        let efficiency = battery.efficiency_discharge;
        let mut marginal_shift = 0.0;
        for t in (start..end).rev() {
            let after = value_idx(i, t + 1, S / 2, horizon);
            let marginal = (values[after + 2] - values[after - 2]) / (4.0 * step);
            let hazard = marginal_sale_hazard(ch, net, t, battery.node, marginal, efficiency);
            marginal_shift += hazard * (shifts[t - start] - marginal_shift);
            let slope = -marginal_shift * efficiency * step / DT;
            let row = value_idx(i, t, 0, horizon);
            for (soc, value) in values[row..row + S].iter_mut().enumerate() { *value += slope * soc as f64; }
        }
    }
}

fn compressed_pilot_scenarios(ch: &Challenge) -> Vec<(f64, f64)> {
    let p = &ch.market.params;
    let normal = 1.0 - p.jump_probability;
    // Three centered Gaussian points preserve mean, variance and fourth moment.
    // The jump node preserves the conditional Pareto mean.
    let spread = 3.0_f64.sqrt() * p.volatility;
    vec![
        (1.0, normal * (2.0 / 3.0)),
        (1.0 + spread, normal / 6.0),
        (1.0 - spread, normal / 6.0),
        (1.0 + p.tail_index / (p.tail_index - 1.0).max(1e-3), p.jump_probability),
    ]
}

fn compile_tables_shift(ch: &Challenge, pi: &[f64], net: &Net) -> Vec<f64> {
    compile_remaining(ch, pi, net, 0)
}

fn compile_remaining(ch: &Challenge, pi: &[f64], net: &Net, start: usize) -> Vec<f64> {
    let h=ch.num_steps;
    let values=vec![0.0; ch.batteries.len()*(h+1)*S];
    compile_window(ch,pi,net,start,h,values,None)
}
#[inline(always)]
fn best_price_range(price: f64, actions: &[f64], carries: &[f64], first: usize, last: usize) -> (usize, f64) {
    let mut winner = first;
    let mut best = f64::NEG_INFINITY;
    for (offset, (&action, &carry)) in actions[first..=last].iter().zip(&carries[first..=last]).enumerate() {
        let candidate = action * price + carry;
        if candidate > best {
            best = candidate;
            winner = first + offset;
        }
    }
    (winner, best)
}

/// A maximum over a family of affine functions has a nondecreasing winning slope.
/// Compare at interior prices first, then use their winners to narrow adjacent ranges.
#[inline]
fn ordered_price_maxima(prices: &[f64; 8], order: &[usize; 8], actions: &[f64], carries: &[f64]) -> [f64; 8] {
    let mut best = [f64::NEG_INFINITY; 8];
    let Some(last) = actions.len().checked_sub(1) else { return best; };
    let evaluate = |k: usize, lo: usize, hi: usize| best_price_range(prices[order[k]], actions, carries, lo, hi);
    let (mid, v3) = evaluate(3, 0, last);
    let (low, v1) = evaluate(1, 0, mid);
    let (high, v5) = evaluate(5, mid, last);
    let (upper, v6) = evaluate(6, high, last);
    best[order[0]] = evaluate(0, 0, low).1;
    best[order[1]] = v1;
    best[order[2]] = evaluate(2, low, mid).1;
    best[order[3]] = v3;
    best[order[4]] = evaluate(4, mid, high).1;
    best[order[5]] = v5;
    best[order[6]] = v6;
    best[order[7]] = evaluate(7, upper, last).1;
    best
}

#[inline]
fn pilot_transition(b: &Battery, soc: f64, a: f64, low: f64, spacing: f64) -> (f64, f64, usize, f64) {
    let ns = next_soc(soc, a, b.efficiency_charge, b.efficiency_discharge);
    let at = ((ns - low) / spacing).clamp(0.0, (S - 1) as f64);
    let j = (at.floor() as usize).min(S - 2);
    (a, pnl(a, 0.0, b.capacity_mwh), j, at - j as f64)
}

fn fixed_pilot_knots(
    b: &Battery, low: f64, spacing: f64, width: usize,
    bounds: &mut [(f64, f64, f64); S],
    transitions: &mut [(f64, f64, usize, f64)], counts: &mut [usize; S],
) -> bool {
    let (ec, ed) = (b.efficiency_charge, b.efficiency_discharge);
    for si in (0..S).step_by(2) {
        let soc = b.soc_min_mwh + (b.soc_max_mwh - b.soc_min_mwh) * si as f64 / (S - 1) as f64;
        let room = (b.soc_max_mwh - soc).max(0.0) / (DT * ec);
        let stock = (soc - b.soc_min_mwh).max(0.0) * ed / DT;
        let available = |scale: f64| {
            let lower = -(b.power_charge_mw * scale).min(room);
            let upper = (b.power_discharge_mw * scale).min(stock);
            let first = ((next_soc(soc, upper, ec, ed) - low) / spacing).ceil().max(0.0) as usize;
            let last = (((next_soc(soc, lower, ec, ed) - low) / spacing).floor() as usize).min(S - 1);
            ((first.div_ceil(2) * 2, last), lower, upper)
        };
        let (range, lower, upper) = available(0.5);
        let widest = available(1.0).0;
        if range.0 != widest.0 || range.1 / 2 != widest.1 / 2 { return false; }
        bounds[si] = (soc, room, stock);
        let row = &mut transitions[si * width..(si + 1) * width];
        row[2] = pilot_transition(b, soc, 0.0, low, spacing);
        let mut n = 3;
        for j in (range.0..=range.1).step_by(2) {
            let ds = soc - (low + spacing * j as f64);
            let a = if ds >= 0.0 { ds * ed / DT } else { ds / (ec * DT) };
            if a < lower || a > upper { return false; }
            if a != 0.0 {
                row[n] = pilot_transition(b, soc, a, low, spacing);
                n += 1;
            }
        }
        counts[si] = n;
    }
    true
}

fn compile_window(ch: &Challenge, pi: &[f64], net: &Net, start: usize, end: usize, mut values: Vec<f64>, changed_ends: Option<&[usize]>) -> Vec<f64> {
    let h = ch.num_steps;
    let m = ch.batteries.len();
    let mode = MODE.with(|m| m.get());
    let compressed_law = mode & COMPRESSED_PILOT_LAW != 0 && K_COARSE.with(|k| k.get().is_some());
    let mut scen = if compressed_law { compressed_pilot_scenarios(ch) } else { price_scenarios(ch) };
    let deliver = deliverability(ch, &net.base_flow);

    let response = net.shadow_response.borrow();
    let conditional_lines = net.conditional_line_shadow.borrow();
    const WIDTH: usize = S + 4;
    let coarse_pilot = mode & COARSE_PILOT_ACTIONS != 0 && K_COARSE.with(|k| k.get().is_some());
    let coarse_pilot_soc = mode & COARSE_PILOT_SOC != 0 && K_COARSE.with(|k| k.get().is_some());
    let coarse_far_soc = mode & COARSE_FAR_ROLLING_SOC != 0 && mode & ROLLING != 0 && start > 0;
    let snap = mode & 8 != 0 || coarse_pilot;
    let shadow_model = mode & (CONDITIONAL_LINE_SHADOW | JUMP_LINE_SHADOW | CAPPED_RELIEF_CREDIT);
    let bellman = if mode & ROLLING != 0 && start > 0 && (31..=80).contains(&track_size(ch)) {
        super::super::rolling_bellman_mode()
    } else { 0 };
    let rolling_sweep = bellman == 2;
    let law_scope = super::super::continuous_market_stage();
    let market_table = net.pareto_gaussian.as_ref().filter(|_| {
        net.law_mode != 0 && !K_COARSE.with(|k| k.get().is_some()) && mode & CAPPED_RELIEF_CREDIT == 0
            && match law_scope { 1 => start > 0, 2 => start == 0, _ => true }
    });
    let premium_mode=super::super::offer_distribution::mode();
    let capacity_policy=if K_COARSE.with(|v|v.get().is_none()) {super::super::power_available::policy()}else{0};
    let own_policy=if K_COARSE.with(|v|v.get().is_none()){super::super::self_availability::policy()}else{0};
    let weights113=super::super::offer_power::get();
    let cont113=(K_COARSE.with(|v|v.get().is_none()) && weights113.iter().any(|x|*x!=0.)).then(||super::super::offer_power::Context::new(ch));
    let own_offer=(own_policy>0).then(||super::super::self_availability::load(ch,&net.base_flow,false));
    let capacity_offer=(capacity_policy>1).then(||super::super::power_available::load(ch,&net.base_flow));
    let ordered_prices = mode & ORDERED_PRICE_MAXIMA != 0 && scen.len() == 8;
    let batched = (mode & 512 != 0 || shadow_model != 0 || ordered_prices) && scen.len() == 8;
    let water_policy = super::super::marginal_value::enabled(K_COARSE.with(|k| k.get().is_some()))
        && batched && mode & CAPPED_RELIEF_CREDIT == 0;
    let dense_prices = water_policy && track_size(ch) == 60 && net.law_mode == 0
        && premium_mode == 0 && K_COARSE.with(|k| k.get().is_none())
        && scen.len() == 8;
    let separate_spread = dense_prices && forecast_variant(ch) == 12;
    let normal_nodes = if dense_prices {
        normal_scenarios(&mut scen, forecast_variant(ch), ch.market.params.volatility,
            ch.market.params.jump_probability)
    } else {
        &GH_Z
    };
    let center: f64 = scen.iter().map(|(mult, weight)| mult * weight).sum();
    let near_market = net.pareto_gaussian.as_ref().filter(|_| {
        water_policy && start > 0 && net.law_mode == 0 && forecast_variant(ch) == 1
    });
    let mut price_order: [usize; 8] = [0, 1, 2, 3, 4, 5, 6, 7];
    if ordered_prices {
        price_order.sort_unstable_by(|&a, &b| scen[a].0.total_cmp(&scen[b].0));
    }
    let integrate_normal = mode & NORMAL_BELLMAN != 0 && mode & CONDITIONAL_LINE_SHADOW == 0 && scen.len() == 8;
    let reuse_pilot = track_size(ch) == 40 && coarse_pilot_soc && !coarse_pilot
        && mode & KNOT_ACTIONS != 0 && mode & CAPPED_RELIEF_CREDIT == 0
        && batched && !ordered_prices && !rolling_sweep && !integrate_normal && market_table.is_none();
    let normal_mass = 1.0 - ch.market.params.jump_probability;
    let mut envelope = [(0.0, 0.0, 0.0); WIDTH];
    let mut price8 = [0.0; 8];
    let mut price4 = [0.0; 4];
    let mut acts = [0.0_f64; WIDTH];
    let mut cont = [0.0_f64; WIDTH];
    // Per (SOC, candidate) transition: action, friction, V-grid cell and weight.
    // They depend on t only through (pc, pd), so they are rebuilt only when those change.
    let mut tr = vec![(0.0_f64, 0.0_f64, 0usize, 0.0_f64); S * WIDTH];
    let mut tr_n = [0usize; S];
    // Batteries at one node with the same power/capacity ratios and efficiencies see the
    // same prices, deliverability and congestion shift: reuse the first one's table scaled
    // by capacity (exact except the small quadratic friction term).
    let q = |x: f64| (x * 1e6).round() as i64;
    let class = |b: &Battery| (b.node, q(b.power_charge_mw / b.capacity_mwh), q(b.power_discharge_mw / b.capacity_mwh), q(b.efficiency_charge), q(b.efficiency_discharge), q(b.soc_min_mwh / b.capacity_mwh), q(b.soc_max_mwh / b.capacity_mwh));
    let reps: Vec<usize> = (0..m).map(|i| if TABLE_REUSE { (0..i).find(|&j| class(&ch.batteries[j]) == class(&ch.batteries[i])).unwrap_or(i) } else { i }).collect();
    let equivalents=if net.pool_pilot_values && K_COARSE.with(|v|v.get().is_some()){
        match_value_curves(ch,net,&deliver,pi,&conditional_lines,start,end,changed_ends)
    }else{Vec::new()};
    for (bi, battery) in ch.batteries.iter().enumerate() {
        // The continuation beyond the last changed shadow price is already in values.
        let end = changed_ends.map_or(end, |ends| ends[bi]);
        if end == start { continue; }
        if let Some(&(j,shift,offset))=equivalents.get(bi){
            if j!=bi{
                let b=&ch.batteries[bi];let ref_b=&ch.batteries[j];let ratio=b.capacity_mwh/ref_b.capacity_mwh;
                let anchor=value_idx(bi,end,0,h);let other=value_idx(j,end,0,h);let mut tail=[0.;S];
                for k in 0..S{tail[k]=values[anchor+k]-ratio*values[other+k];}
                let grid=(0.8*b.capacity_mwh)/(S-1) as f64;
                for t in start..end {
                    let phase=(t-start) as f64/(end-start).max(1)as f64;
                    let local=b.efficiency_discharge*(shift+(offset-shift)*phase);
                    let fade=((end-t)as f64/10.).min(1.);
                    let to=value_idx(bi,t,0,h);let from=value_idx(j,t,0,h);
                    for k in 0..S {values[to+k]=ratio*values[from+k]+fade*(k as f64)*grid*local+(1.-fade)*tail[k];}
                }
                continue;
            }
        }


        if response.is_empty() && reps[bi] != bi && (pi.is_empty() || (0..h).all(|t| pi[bi * h + t] == pi[reps[bi] * h + t]))
            && (conditional_lines.is_empty() || conditional_lines[bi * h..(bi + 1) * h] == conditional_lines[reps[bi] * h..(reps[bi] + 1) * h])
        {
            let r = reps[bi];
            let ratio = battery.capacity_mwh / ch.batteries[r].capacity_mwh;
            for t in 0..=h { for si in 0..S { values[value_idx(bi, t, si, h)] = ratio * values[value_idx(r, t, si, h)]; } }
            continue;
        }
        let cap = battery.capacity_mwh;
        let lo = battery.soc_min_mwh;
        let hi = battery.soc_max_mwh;
        let (glo, ghi) = (cap * 0.10, cap * 0.90);
        let water_active = water_policy && (lo - glo).abs() < 1e-8 && (hi - ghi).abs() < 1e-8;
        let mut key = (f64::NAN, f64::NAN, 0i8, 0usize);
        let spacing = (ghi - glo) / (S - 1) as f64;
        let mut pilot_bounds = [(0.0, 0.0, 0.0); S];
        let mut fixed = reuse_pilot && !water_active &&
            fixed_pilot_knots(battery, glo, spacing, WIDTH, &mut pilot_bounds, &mut tr, &mut tr_n);
        if SALVAGE > 0.0 && track_size(ch) >= SALVAGE_MIN_FLEET {
            let w0 = h.saturating_sub(SALVAGE_STEPS);
            let tail = (w0..h).map(|t| ch.market.day_ahead_prices[t][battery.node]).sum::<f64>() / (h - w0).max(1) as f64;
            for si in 0..S {
                let soc = glo + (ghi - glo) * si as f64 / (S - 1) as f64;
                values[value_idx(bi, h, si, h)] = SALVAGE * tail * (soc - lo).max(0.0);
            }
        }
        for t in (start..end).rev() {
            // Live dispatch can consume the next row. Keep the whole next 12-step
            // decision prefix and its continuation on the original fine lattice.
            let state_stride = if coarse_pilot_soc || (coarse_far_soc && t > start + 12) { 2 } else { 1 };
            let da = ch.market.day_ahead_prices[t][battery.node];
            let shift = if pi.is_empty(){0.}else{
                let row=&pi[bi*h..(bi+1)*h];let value=row[t]/DT;
                if net.shrink[0]==0. || value.abs()<1e-7{value*net.shadow_scale}else{
                    let lo=row[t.saturating_sub(2)]/DT;let hi=row[(t+2).min(h-1)]/DT;
                    let magn=value.abs();let (charge,discharge)=deliver[bi*h+t];
                    let f=[1.,((magn-9.)/(magn+9.)).clamp(-1.,1.),((lo+hi)*value.signum()/(2.*magn+4.)-0.65).clamp(-1.,1.),
                      ((hi-lo).abs()/(magn+5.)-0.6).clamp(-1.,1.),
                      (charge-discharge)*value.signum(),((t-start)as f64/24.-0.75).clamp(-1.,1.),
                      ((h-t)as f64/32.-1.).clamp(-1.,1.)];
                    value*(net.shadow_scale+net.shrink.iter().zip(f).map(|(beta,x)|beta*x).sum::<f64>()).clamp(0.55,1.35)
                }
            };
            let (tc, td) = deliver[bi * h + t];
            // Only the end-of-horizon drain is scaled by deliverability: there the whole
            // fleet sells at once through the binding lines and energy is stranded.
            let floor = if MODE.with(|mode| mode.get() & 256 != 0) && track_size(ch) < END_DRAIN_MIN_FLEET { if track_size(ch) >= 60 { 0.84 } else { 0.93 } } else if track_size(ch) >= END_DRAIN_MIN_FLEET && t + END_DRAIN_STEPS >= h { END_DRAIN_FLOOR } else if track_size(ch) >= END_DRAIN_MIN_FLEET { DELIVER_FLOOR_CAP } else if track_size(ch) <= 40 { if MODE.with(|m| m.get()) & 2 != 0 { 0.50 } else { DELIVER_FLOOR_MID } } else { DELIVER_FLOOR };
            let mut power=[floor+(1.-floor)*tc,floor+(1.-floor)*td];
            if capacity_policy!=0 {
                let available=capacity_offer.as_ref().map(|r|r[bi*h+t]).unwrap_or([1.;2]);
                for side in 0..2{power[side]=super::super::power_available::factor(capacity_policy,power[side],available[side],side);}
            }
            if let Some(c)=&own_offer{
                for side in 0..2{power[side]=super::super::self_availability::adjust(own_policy,0,side,power[side],c[bi*h+t][side]);}
            }
            if let Some(context)=&cont113{
                for side in 0..2{power[side]=context.value(t,battery.node,power[side],side,&weights113);}
            }
            let pc=battery.power_charge_mw*power[0];let pd=battery.power_discharge_mw*power[1];
            let mut exposure = 1.0;
            if !response.is_empty() {
                let left = t.saturating_sub(1);
                let right = (t + 2).min(h);
                let avg = response[bi*h+left..bi*h+right].iter().sum::<f64>() / (right-left) as f64;
                exposure -= 0.7 * avg;
            }
            if mode & DISCOUNT_UNDELIVERABLE != 0 {
                exposure *= 0.60 + 0.20 * (tc + td).clamp(0.0, 2.0);
            }
            let marginal_price = |mult: f64| {
                let adjusted = if exposure == 1.0 { mult } else { center + exposure * (mult-center) };
                da * adjusted - shift + net.premium[t][battery.node]
            };
            let relief_direction = if mode & CAPPED_RELIEF_CREDIT == 0 || shift == 0.0 { 0 }
                else if shift > 0.0 { -1 } else { 1 };
            if fixed && (pc != key.0 || pd != key.1) {
                if (0.5..=1.0).contains(&power[0]) && (0.5..=1.0).contains(&power[1]) {
                    for si in (0..S).step_by(2) {
                        let (soc, room, stock) = pilot_bounds[si];
                        if pc != key.0 {
                            tr[si * WIDTH] = pilot_transition(battery, soc, -pc.min(room), glo, spacing);
                        }
                        if pd != key.1 {
                            tr[si * WIDTH + 1] = pilot_transition(battery, soc, pd.min(stock), glo, spacing);
                        }
                    }
                    key = (pc, pd, relief_direction, state_stride);
                } else {
                    fixed = false;
                }
            }
            if !water_active && (pc, pd, relief_direction, state_stride) != key {
                key = (pc, pd, relief_direction, state_stride);
                for si in (0..S).step_by(state_stride) {
                    let soc = lo + (hi - lo) * si as f64 / (S - 1) as f64;
                    let mut n = 0;
                    let kk = K_COARSE.with(|c| c.get()).map(|k| if mode & 1024 != 0 { 3 } else { k }).unwrap_or_else(|| k_eff(track_size(ch)));
                    let lower = -pc.min((hi - soc).max(0.0) / (DT * battery.efficiency_charge));
                    let upper = pd.min((soc - lo).max(0.0) * battery.efficiency_discharge / DT);
                    let relief_knot = match relief_direction {
                        -1 if -0.45 * pc > lower => Some(-0.45 * pc),
                        1 if 0.45 * pd < upper => Some(0.45 * pd),
                        _ => None,
                    };
                    if mode & KNOT_ACTIONS != 0 && !coarse_pilot {
                        // Along each charging direction the interpolated continuation
                        // is linear between SOC knots. Enumerate its breakpoints
                        // and the two physical bounds instead of a power mesh.
                        let spacing = (ghi - glo) / (S - 1) as f64;
                        let low_soc = next_soc(soc, upper, battery.efficiency_charge, battery.efficiency_discharge);
                        let high_soc = next_soc(soc, lower, battery.efficiency_charge, battery.efficiency_discharge);
                        let first = ((low_soc - glo) / spacing).ceil().max(0.0) as usize;
                        let last = (((high_soc - glo) / spacing).floor() as usize).min(S-1);
                        let first = first.div_ceil(state_stride) * state_stride;
                        let interior = (first..=last).step_by(state_stride).map(|j| {
                            let ds = soc - (glo + spacing * j as f64);
                            if ds >= 0.0 { ds * battery.efficiency_discharge / DT }
                            else { ds / (battery.efficiency_charge * DT) }
                        });
                        for action in [lower, upper, 0.0].into_iter().chain(interior).chain(relief_knot) {
                            let a = action.clamp(lower, upper);
                            let ns = next_soc(soc, a, battery.efficiency_charge, battery.efficiency_discharge);
                            let at = ((ns - glo) / spacing).clamp(0.0, (S-1) as f64);
                            let j=(at.floor() as usize).min(S-2);
                            tr[si * WIDTH + n]=(a,pnl(a, 0.0, cap),j,at-j as f64);
                            n+=1;
                        }
                        tr_n[si]=n;
                        if integrate_normal || ordered_prices || rolling_sweep || market_table.is_some() {
                            tr[si * WIDTH..si * WIDTH + n].sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
                        }
                        continue;
                    }
                    let mesh = (0..(kk + if snap { 3 } else { 0 })).map(|k| match k.checked_sub(kk) {
                        Some(0) => lower,
                        Some(1) => 0.0,
                        Some(_) => upper,
                        None => action_at(k, pc, pd, kk),
                    });
                    for a in mesh.chain(relief_knot) {
                        let s2 = next_soc(soc, a, battery.efficiency_charge, battery.efficiency_discharge);
                        if s2 < lo - 1e-9 || s2 > hi + 1e-9 { continue; }
                        // Same arithmetic as interpolate().
                        let w = ((s2.clamp(glo, ghi) - glo) / (ghi - glo) * (S - 1) as f64).clamp(0.0, (S - 1) as f64);
                        let j = (w.floor() as usize).min(S - 2);
                        let c = si * WIDTH + n;
                        tr[c] = (a, pnl(a, 0.0, cap), j, w - j as f64);
                        n += 1;
                    }
                    tr_n[si] = n;
                    if integrate_normal || ordered_prices || rolling_sweep || market_table.is_some() {
                        tr[si * WIDTH..si * WIDTH + n].sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
                    }
                }
            }
            let next = value_idx(bi, t + 1, 0, h);
            let mut vn = [0.0; S];
            vn.copy_from_slice(&values[next..next + S]);
            if let Some(table) = near_market.filter(|_| water_active && t > start && t <= start + 8) {
                let law = MarketLaw::new(
                    table, ROLLING_PRICE_LAW, da, ch.market.params.jump_probability,
                    net.premium[t][battery.node], exposure,
                    conditional_lines.get(bi*h+t).copied().unwrap_or(0.0), shift,
                    mode & JUMP_LINE_SHADOW != 0,
                );
                let row = value_idx(bi, t, 0, h);
                let ec = battery.efficiency_charge;
                let ed = battery.efficiency_discharge;
                water_distribution(&vn, &mut values[row..row+S], state_stride, hi-lo,
                    pc*DT*ec, pd*DT/ed, ec, ed, &law);
                continue;
            }
            if market_table.is_none() && (batched || integrate_normal) {
                let premium_adjust=if premium_mode!=0 {
                    super::super::offer_distribution::adjust(net.premium[t][battery.node],da,exposure,ch.market.params.volatility,premium_mode)
                }else{[0.;5]};
                let common_response = conditional_lines.get(bi * h + t).copied().unwrap_or(0.0);
                let spread_change = if separate_spread && common_response != 0.0 {
                    let base = da * exposure * ch.market.params.volatility * DT;
                    rolling_spread(base, 0.38 * common_response) - base
                } else {
                    0.0
                };
                for j in 0..8 {
                    let mut price = marginal_price(scen[j].0) * DT;
                    if j<5 && premium_mode!=0{price+=premium_adjust[j]*DT;}
                    if j < GH_Z.len() && common_response != 0.0 {
                        // A common move tightens some corridors and releases others. The
                        // coefficients are signed LP duals weighted by feasible fleet flow.
                        if separate_spread {
                            price += spread_change * normal_nodes[j];
                        } else {
                            price -= common_response * (0.38 * normal_nodes[j]).clamp(-0.65, 0.65);
                        }
                    } else if j >= GH_Z.len() && mode & JUMP_LINE_SHADOW != 0 {
                        // The Pareto jump at this node is independent of the fleet shock.
                        price += 0.65 * shift * DT;
                    }
                    price8[j] = price;
                }
                // The usual positive affine price transform preserves scenario order.
                // The optional regime and jump modifiers can reorder individual prices.
                if (rolling_sweep && !water_active)
                    || (ordered_prices && (premium_mode!=0 || shadow_model & (CONDITIONAL_LINE_SHADOW | JUMP_LINE_SHADOW) != 0))
                {
                    price_order.sort_unstable_by(|&a, &b| price8[a].total_cmp(&price8[b]));
                }
            }
            if compressed_law {
                for j in 0..4 { price4[j] = marginal_price(scen[j].0) * DT; }
                if mode & JUMP_LINE_SHADOW != 0 { price4[3] += 0.65 * shift * DT; }
            }
            let law = market_table.map(|table| MarketLaw::new(
                table, net.law_mode, da, ch.market.params.jump_probability,
                net.premium[t][battery.node], exposure,
                conditional_lines.get(bi*h+t).copied().unwrap_or(0.0), shift,
                mode & JUMP_LINE_SHADOW != 0,
            ));
            if water_active {
                let row = value_idx(bi, t, 0, h);
                let ec = battery.efficiency_charge;
                let ed = battery.efficiency_discharge;
                if let Some(law) = &law {
                    water_distribution(&vn, &mut values[row..row+S], state_stride, hi-lo,
                        pc*DT*ec, pd*DT/ed, ec, ed, law);
                    continue;
                }
                let stage = match bellman {
                    2 => super::super::marginal_value::stage_sweep::<S>,
                    3 => super::super::marginal_value::stage_partition::<S>,
                    _ => super::super::marginal_value::stage::<S>,
                };
                stage(&vn, &mut values[row..row+S], state_stride, hi-lo,
                    pc*DT*ec, pd*DT/ed, ec, ed, &price8, &scen, DT, TX);
                continue;
            }
            let relief_cost = |action: f64| {
                if mode & CAPPED_RELIEF_CREDIT == 0 || action * shift >= 0.0 { return 0.0; }
                let headroom = if action < 0.0 { pc } else { pd };
                (action.abs() - 0.45 * headroom).max(0.0) * shift.abs() * DT
            };
            let (normal_mean, normal_sigma) = if integrate_normal {
                (marginal_price(1.0) * DT, da.abs() * exposure.abs() * ch.market.params.volatility * DT)
            } else { (0.0, 0.0) };
            for si in (0..S).step_by(state_stride) {
                if let Some(law) = &law {
                    let mut count = 0;
                    for &(a, friction, j, z) in &tr[si*WIDTH..si*WIDTH+tr_n[si]] {
                        let carry = friction + (vn[j] * (1.0-z) + vn[j+1] * z);
                        push_price_line(&mut envelope, &mut count, a*DT, carry);
                    }
                    values[value_idx(bi,t,si,h)] = law.expected_envelope(&envelope[..count]);
                    continue;
                }
                if compressed_law {
                    let mut best = [f64::NEG_INFINITY; 4];
                    for &(action, cost, j, z) in &tr[si * WIDTH..si * WIDTH + tr_n[si]] {
                        let carry = cost + (vn[j] * (1.0 - z) + vn[j + 1] * z);
                        let carry = if shadow_model & CAPPED_RELIEF_CREDIT != 0 { carry - relief_cost(action) } else { carry };
                        for k in 0..4 {
                            let candidate = action * price4[k] + carry;
                            if candidate > best[k] { best[k] = candidate; }
                        }
                    }
                    let mut expected = 0.0;
                    for k in 0..4 {
                        if best[k].is_finite() { expected += scen[k].1 * best[k]; }
                    }
                    values[value_idx(bi, t, si, h)] = expected;
                    continue;
                }
                if integrate_normal {
                    let mut count = 0;
                    let mut jump_best = [f64::NEG_INFINITY; 3];
                    for &(a, cost, j, z) in &tr[si * WIDTH..si * WIDTH + tr_n[si]] {
                        let carry = cost + (vn[j] * (1.0 - z) + vn[j + 1] * z);
                        let carry = if shadow_model & CAPPED_RELIEF_CREDIT != 0 { carry - relief_cost(a) } else { carry };
                        push_price_line(&mut envelope, &mut count, a * normal_sigma, a * normal_mean + carry);
                        for k in 0..3 {
                            jump_best[k] = jump_best[k].max(a * price8[5 + k] + carry);
                        }
                    }
                    let mut expected = 0.0;
                    if count > 0 {
                        // The upper envelope is its first line plus a hinge at each slope change.
                        let mut value = envelope[0].1;
                        for pair in envelope[..count].windows(2) {
                            let slope_change = pair[1].0 - pair[0].0;
                            value += slope_change * normal_hinge(pair[1].2);
                        }
                        expected = normal_mass * value;
                    }
                    for k in 0..3 {
                        if jump_best[k].is_finite() { expected += scen[5 + k].1 * jump_best[k]; }
                    }
                    values[value_idx(bi, t, si, h)] = expected;
                    continue;
                }
                // Run the same Bellman maximization for the eight price outcomes
                // together. Each feasible move and continuation is loaded once.
                if batched {
                    let n = tr_n[si];
                    let transitions = &tr[si * WIDTH..si * WIDTH + n];
                    let best = if ordered_prices || rolling_sweep {
                        for ((action, carry), &(a, cost, j, z)) in acts.iter_mut().zip(cont.iter_mut()).zip(transitions) {
                            *action = a;
                            let baseline = cost + (vn[j] * (1.0 - z) + vn[j + 1] * z);
                            *carry = if shadow_model & CAPPED_RELIEF_CREDIT != 0 { baseline - relief_cost(a) } else { baseline };
                        }
                        if rolling_sweep {
                            hull_price_maxima(&price8, &price_order, &acts[..n], &cont[..n])
                                .unwrap_or_else(|| exhaustive_price_maxima(&price8, &acts[..n], &cont[..n]))
                        } else {
                            ordered_price_maxima(&price8, &price_order, &acts[..n], &cont[..n])
                        }
                    } else {
                        let mut best = [f64::NEG_INFINITY; 8];
                        for &(a, cost, j, z) in transitions {
                            let carry = cost + (vn[j] * (1.0 - z) + vn[j + 1] * z);
                            let carry = if shadow_model & CAPPED_RELIEF_CREDIT != 0 { carry - relief_cost(a) } else { carry };
                            for k in 0..8 {
                                let candidate = a * price8[k] + carry;
                                if candidate > best[k] { best[k] = candidate; }
                            }
                        }
                        best
                    };
                    let mut expected = 0.0;
                    for k in 0..8 {
                        if best[k].is_finite() { expected += scen[k].1 * best[k]; }
                    }
                    values[value_idx(bi, t, si, h)] = expected;
                    continue;
                }
                // Price-independent part of each candidate: friction + continuation.
                let n = tr_n[si];
                for ((ak, ck), &(a, p, j, z)) in acts.iter_mut().zip(cont.iter_mut()).zip(&tr[si * WIDTH..si * WIDTH + n]) {
                    *ak = a;
                    *ck = p + (vn[j] * (1.0 - z) + vn[j + 1] * z);
                }
                // RT is observed before acting, so the max sits inside the expectation.
                let mut expected = 0.0;
                for &(mult, w) in &scen {
                    let price = marginal_price(mult);
                    let mut best = f64::NEG_INFINITY;
                    for (&a, &c) in acts[..n].iter().zip(&cont[..n]) {
                        best = best.max(a * price * DT + c);
                    }
                    expected += w * if best.is_finite() { best } else { 0.0 };
                }
                values[value_idx(bi, t, si, h)] = expected;
            }
            if state_stride == 2 {
                let base = value_idx(bi, t, 0, h);
                for si in (1..S - 1).step_by(2) {
                    values[base + si] = 0.5 * (values[base + si - 1] + values[base + si + 1]);
                }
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
        let kk = k_eff(track_size(ch));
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
const LEARNED_RESERVATION: usize = 1 << 27;
const HEAVY_RESERVATION: usize = 1 << 28;
const CONDITIONAL_SHADOW: usize = 1 << 25;
const DISCOUNT_UNDELIVERABLE: usize = 1 << 26;


// Close a box-constrained dispatch directly when one line is enough to certify its optimum.
const BOX_CLEAR: usize = 1 << 48;

fn clear_one_corridor(
    ch: &Challenge,
    state: &State,
    net: &Net,
    profit: &[f64],
    upper: &[f64],
    owners: &[(usize, f64)],
    need_duals: bool,
    certificate: u8,
) -> Option<(Vec<f64>, Vec<f64>, Vec<(usize, usize)>)> {
    let count = ch.batteries.len();
    let t = state.time_step;
    let mut action = vec![0.0; count];
    for ((&(battery, direction), &p), &bound) in owners.iter().zip(profit).zip(upper) {
        if p > 0.0 { action[battery] += direction * bound; }
    }

    let lines = &net.possible_lines[t];
    let overload = |line: usize, action: &[f64]| {
        let row = &net.pm[line * count..(line + 1) * count];
        let flow = net.base_flow[t][line] + super::super::kernels::dot_seq(row, action);
        (flow.abs() - (ch.network.flow_limits[line] - 1e-7), flow.signum())
    };
    let mut selected = None;
    let mut severity = 0.0;
    for &line in lines {
        let (excess, sign) = overload(line, &action);
        if excess <= 1e-9 { continue; }
        let relative = excess / ch.network.flow_limits[line];
        if relative > severity {
            severity = relative;
            selected = Some((line, sign, excess));
        }
    }

    let mut premium = if need_duals { vec![0.0; count] } else { Vec::new() };
    let mut tight = Vec::new();
    if let Some((line, sign, mut excess)) = selected {
        if certificate == 4 { return None; }
        let row = &net.pm[line * count..(line + 1) * count];
        let mut bids = Vec::with_capacity(profit.len());
        for (j, &(battery, direction)) in owners.iter().enumerate() {
            let step = if profit[j] > 0.0 { -1.0 } else { 1.0 };
            let relief = -step * sign * direction * row[battery];
            if relief > 1e-12 && upper[j] > 0.0 {
                bids.push((profit[j].abs() / relief, j, relief, step));
            }
        }
        bids.sort_unstable_by(|a,b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        let mut price = 0.0;
        let mut interior = None;
        for (cost, j, relief, step) in bids {
            let movement = (excess / relief).min(upper[j]);
            let (battery, direction) = owners[j];
            action[battery] += movement * step * direction;
            excess -= movement * relief;
            price = cost;
            if excess <= 1e-10 {
                if movement > 1e-7 && upper[j] - movement > 1e-7 { interior = Some(j); }
                break;
            }
        }
        if excess > 1e-9 { return None; }
        if certificate == 5 {
            let pivot = interior?;
            // A unique marginal box column and one strictly binding line
            // give the same primal quantities and nodal duals as simplex.
            for (j, (&offer, &(battery, direction))) in profit.iter().zip(owners).enumerate() {
                if j == pivot || upper[j] <= 1e-9 { continue; }
                let reduced = offer - price * sign * direction * row[battery];
                if reduced.abs() <= 1e-8 { return None; }
            }
            if lines.iter().any(|&other| other != line && overload(other, &action).0 > -1e-7) {
                return None;
            }
        }
        if need_duals && price > 0.0 {
            for (p, &sensitivity) in premium.iter_mut().zip(row) { *p = price * sign * sensitivity; }
            tight.push((line, if sign > 0.0 { 0 } else { 1 }));
        }
    }

    for (u, &(lo, hi)) in action.iter_mut().zip(&state.action_bounds) { *u = u.clamp(lo, hi); }
    // A feasible optimum of the one-line relaxation also solves the full LP.
    if lines.iter().any(|&line| overload(line, &action).0 > 1e-9) { return None; }
    Some((action, premium, tight))
}


const CUT_INVENTORY: usize = 1 << 34;
const CUT_AFTERSTATE_CURVE: usize = 1 << 35;
const CUT_LOCAL_COMPARATOR: usize = 1 << 36;
const CUT_MEASURE_ONLY: usize = 1 << 37;
const CUT_VALUE_BOUND: f64 = 4.0;
const CUT_VALUE_MIX: f64 = 0.35;
const CUT_GRID: usize = 17;
const MAX_CUTS: usize = 5;

struct CutMember {
    battery: usize,
    loading: f64,
}

struct CutGroup {
    members: Vec<CutMember>,
    energy_max: f64,
    weighted_charge: f64,
    weighted_discharge: f64,
    charge_efficiency: f64,
    discharge_efficiency: f64,
    constrained: Vec<[f64; CUT_GRID]>,
    free: Vec<[f64; CUT_GRID]>,
    scarcity: Vec<f64>,
}

struct CutInventory {
    groups: Vec<CutGroup>,
    membership: Vec<Option<(usize, f64)>>,
}

struct CutDecision<'a> {
    inventory: &'a CutInventory,
    time: usize,
    realized_energy: Vec<f64>,
    projected_energy: Vec<f64>,
    individual_step: Vec<f64>,
    correction: Vec<f64>,
    curved: bool,
}

fn cut_fraction(base: f64, movement: f64, limit: f64) -> f64 {
    if movement > 1e-10 { ((limit - base) / movement).clamp(0.0, 1.0) }
    else if movement < -1e-10 { ((limit + base) / -movement).clamp(0.0, 1.0) }
    else { 1.0 }
}

fn cut_interpolate(row: &[f64; CUT_GRID], energy: f64, capacity: f64) -> f64 {
    let at = (energy / capacity * (CUT_GRID - 1) as f64).clamp(0.0, (CUT_GRID - 1) as f64);
    let j = (at as usize).min(CUT_GRID - 2);
    let frac = at - j as f64;
    row[j] * (1.0 - frac) + row[j + 1] * frac
}

impl CutInventory {
    fn new(ch: &Challenge, net: &Net, hints: &[Vec<(usize, usize)>], projection: &[f64]) -> Option<Self> {
        let lines = ch.network.flow_limits.len();
        let m = ch.batteries.len();
        let mut binding = vec![[0usize; 2]; lines];
        for sides in hints {
            for &(line, side) in sides { binding[line][side] += 1; }
        }
        let mut present = vec![0usize; lines];
        for lines in &net.possible_lines {
            for &line in lines { present[line] += 1; }
        }
        // Use predicted tight sides, with a weak prior for physically reachable bottlenecks.
        let risk: Vec<f64> = binding.iter().zip(&present).map(|(row, &reachable)| {
            (row[0] + row[1]) as f64 + 0.06 * reachable as f64
        }).collect();
        let peak: Vec<f64> = net.pm.chunks_exact(m).map(|row| {
            row.iter().map(|x| x.abs()).fold(0.0, f64::max)
        }).collect();
        let pressure = |line: usize, battery: usize| {
            risk[line] * net.pm[line * m + battery].abs() / ch.network.flow_limits[line].max(1e-6)
        };
        let best_individual: Vec<f64> = (0..m).map(|i| {
            (0..lines).map(|line| pressure(line, i)).fold(0.0, f64::max)
        }).collect();
        let mut sides = Vec::new();
        for line in 0..lines {
            if risk[line] == 0.0 || peak[line] <= 1e-8 { continue; }
            for direction in [-1.0, 1.0] {
                let mut score = 0.0;
                for (i, battery) in ch.batteries.iter().enumerate() {
                    let coeff = direction * net.pm[line * m + i];
                    if coeff >= 0.28 * peak[line] {
                        score += pressure(line, i) * battery.power_discharge_mw;
                    }
                }
                if score > 0.0 { sides.push((score, line, direction)); }
            }
        }
        sides.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut membership = vec![None; m];
        let mut groups = Vec::new();
        for (_, line, sign) in sides {
            let candidates: Vec<usize> = (0..m).filter(|&i| {
                membership[i].is_none() && sign * net.pm[line * m + i] >= 0.28 * peak[line]
                    && pressure(line, i) >= 0.35 * best_individual[i]
            }).collect();
            if candidates.len() < 3 { continue; }
            let scale = candidates.iter().map(|&i| net.pm[line * m + i].abs()).fold(0.0, f64::max);
            let mut members = Vec::with_capacity(candidates.len());
            for i in candidates {
                let loading = net.pm[line * m + i].abs() / scale;
                membership[i] = Some((groups.len(), loading));
                members.push(CutMember { battery: i, loading });
            }
            members.sort_by(|a, b| b.loading.total_cmp(&a.loading));
            groups.push(CutGroup::new(ch, members));
            if groups.len() == MAX_CUTS { break; }
        }
        if groups.is_empty() { return None; }
        let mut result = Self { groups, membership };
        result.refresh(ch, net, projection, 0, ch.num_steps);
        Some(result)
    }

    fn refresh(&mut self, ch: &Challenge, net: &Net, projection: &[f64], start: usize, end: usize) {
        let m = ch.batteries.len();
        let limits = &ch.network.flow_limits;
        if projection.len() != ch.num_steps * m { return; }
        let mut total_flow = vec![0.0; limits.len()];
        let mut work = vec![0.0; limits.len()];
        for t in (start..end).rev() {
            let frame = &projection[t * m..(t + 1) * m];
            let active = &net.possible_lines[t];
            for &line in active {
                let row = &net.pm[line * m..(line + 1) * m];
                total_flow[line] = net.base_flow[t][line]
                    + row.iter().zip(frame).map(|(&p, &action)| p * action).sum::<f64>();
            }
            let usable = active.iter().all(|&line| total_flow[line].abs() <= limits[line] + 1e-7);
            for group in &mut self.groups {
                let (charge_ratio, discharge_ratio) = if usable {
                    let charge = group.allocate_headroom(ch, net, frame, active, &total_flow, &mut work, -1.0);
                    let discharge = group.allocate_headroom(ch, net, frame, active, &total_flow, &mut work, 1.0);
                    ((charge / group.weighted_charge).clamp(0.0, 1.0),
                     (discharge / group.weighted_discharge).clamp(0.0, 1.0))
                } else { (1.0, 1.0) };
                group.solve_step(ch, net, t, charge_ratio, discharge_ratio);
            }
        }
    }

    fn decision<'a>(&'a self, ch: &Challenge, state: &State, projection: &[f64], values: &[f64], mode: usize) -> CutDecision<'a> {
        let t = state.time_step;
        let h = ch.num_steps;
        let curved = mode & CUT_AFTERSTATE_CURVE != 0;
        let local_comparator = mode & CUT_LOCAL_COMPARATOR != 0;
        let mut realized_energy = vec![0.0; self.groups.len()];
        let mut projected_energy = vec![0.0; self.groups.len()];
        let mut individual_step = vec![0.0; self.membership.len()];
        let mut correction = vec![0.0; self.groups.len()];
        for (gi, group) in self.groups.iter().enumerate() {
            let mut realized = 0.0;
            let mut movement = 0.0;
            let mut separable_value = 0.0;
            let mut cut_step = 0.0;
            for member in &group.members {
                let i = member.battery;
                let battery = &ch.batteries[i];
                let soc = state.socs[i];
                realized += member.loading * (soc - battery.soc_min_mwh);
                if curved {
                    let (lo, hi) = state.action_bounds[i];
                    let approximate = projection.get(t * self.membership.len() + i).copied().unwrap_or(0.0).clamp(lo, hi);
                    let after = battery.apply_action_to_soc(approximate, soc);
                    individual_step[i] = member.loading * (after - soc);
                    movement += individual_step[i];
                }
                if local_comparator {
                    let ds = 0.035 * (battery.soc_max_mwh - battery.soc_min_mwh);
                    let lo = (soc - ds).max(battery.soc_min_mwh);
                    let hi = (soc + ds).min(battery.soc_max_mwh);
                    separable_value += interpolate(values, i, t + 1, hi, battery.capacity_mwh, h)
                        - interpolate(values, i, t + 1, lo, battery.capacity_mwh, h);
                    cut_step += member.loading * (hi - lo);
                }
            }
            realized_energy[gi] = realized;
            projected_energy[gi] = (realized + movement).clamp(0.0, group.energy_max);
            let step = group.energy_max / (CUT_GRID - 1) as f64;
            let low = (realized - 0.5 * step).max(0.0);
            let high = (realized + 0.5 * step).min(group.energy_max);
            let constrained = cut_interpolate(&group.constrained[t + 1], high, group.energy_max)
                - cut_interpolate(&group.constrained[t + 1], low, group.energy_max);
            let marginal = constrained / (high - low).max(1e-9);
            if local_comparator {
                let scarcity = group.scarcity[t + 1..(t + 9).min(h)].iter().sum::<f64>() * 0.125;
                correction[gi] = 0.45 * scarcity * (marginal - separable_value / cut_step.max(1e-9));
            } else {
                let free = cut_interpolate(&group.free[t + 1], high, group.energy_max)
                    - cut_interpolate(&group.free[t + 1], low, group.energy_max);
                correction[gi] = CUT_VALUE_MIX * (marginal - free / (high - low).max(1e-9));
            }
        }
        CutDecision { inventory: self, time: t + 1, realized_energy, projected_energy, individual_step, correction, curved }
    }
}

impl CutGroup {
    fn new(ch: &Challenge, members: Vec<CutMember>) -> Self {
        let mut energy_max = 0.0;
        let mut weighted_charge = 0.0;
        let mut weighted_discharge = 0.0;
        let mut charge_efficiency = 0.0;
        let mut discharge_efficiency = 0.0;
        for member in &members {
            let battery = &ch.batteries[member.battery];
            let width = member.loading * (battery.soc_max_mwh - battery.soc_min_mwh);
            energy_max += width;
            weighted_charge += member.loading * battery.power_charge_mw;
            weighted_discharge += member.loading * battery.power_discharge_mw;
            charge_efficiency += width * battery.efficiency_charge;
            discharge_efficiency += width * battery.efficiency_discharge;
        }
        Self {
            members, energy_max, weighted_charge, weighted_discharge,
            charge_efficiency: charge_efficiency / energy_max,
            discharge_efficiency: discharge_efficiency / energy_max,
            constrained: vec![[0.0; CUT_GRID]; ch.num_steps + 1],
            free: vec![[0.0; CUT_GRID]; ch.num_steps + 1],
            scarcity: vec![0.0; ch.num_steps],
        }
    }

    /// Feasible directional group move from the full predicted action. A member
    /// blocked by a second corridor does not have to move with the group.
    fn allocate_headroom(&self, ch: &Challenge, net: &Net, frame: &[f64], lines: &[usize], original: &[f64], flow: &mut [f64], direction: f64) -> f64 {
        for &line in lines { flow[line] = original[line]; }
        let mut result = 0.0;
        for member in &self.members {
            let i = member.battery;
            let battery = &ch.batteries[i];
            let previous = frame[i];
            let desired = if direction > 0.0 { battery.power_discharge_mw } else { -battery.power_charge_mw };
            let request = desired - previous;
            let mut fraction = 1.0_f64;
            for &line in lines {
                let change = net.pm[line * frame.len() + i] * request;
                fraction = fraction.min(cut_fraction(flow[line], change, ch.network.flow_limits[line]));
                if fraction == 0.0 { break; }
            }
            let accepted = request * fraction;
            if accepted != 0.0 {
                for &line in lines { flow[line] += net.pm[line * frame.len() + i] * accepted; }
            }
            result += direction * member.loading * (previous + accepted);
        }
        result.max(0.0)
    }

    fn solve_step(&mut self, ch: &Challenge, net: &Net, t: usize, charge_ratio: f64, discharge_ratio: f64) {
        use tig_challenges::energy_arbitrage::constants::RHO_SPATIAL;
        let mut day = 0.0;
        let mut premium = 0.0;
        let mut physical = 0.0;
        for member in &self.members {
            let battery = &ch.batteries[member.battery];
            let power = 0.5 * (battery.power_charge_mw + battery.power_discharge_mw);
            day += power * ch.market.day_ahead_prices[t][battery.node];
            premium += power * net.premium[t][battery.node];
            physical += power;
        }
        let virtual_power = 0.5 * (self.weighted_charge + self.weighted_discharge);
        let p = &ch.market.params;
        let jump_mean = p.jump_probability * p.tail_index / (p.tail_index - 1.0).max(1e-3);
        let center = (day * (1.0 + jump_mean) + premium) / virtual_power * DT;
        let spread = (3.0 * RHO_SPATIAL).sqrt() * day / virtual_power * p.volatility * DT;
        let prices = [center - spread, center, center + spread];
        let friction = TX * physical / virtual_power * DT;
        self.scarcity[t] = 1.0 - charge_ratio.min(discharge_ratio);
        let free_next = self.free[t + 1];
        self.free[t] = self.backward(&free_next, self.weighted_charge, self.weighted_discharge, prices, friction);
        let constrained_next = self.constrained[t + 1];
        self.constrained[t] = self.backward(&constrained_next, charge_ratio * self.weighted_charge, discharge_ratio * self.weighted_discharge, prices, friction);
    }

    fn backward(&self, next: &[f64; CUT_GRID], pc: f64, pd: f64, prices: [f64; 3], friction: f64) -> [f64; CUT_GRID] {
        let step = self.energy_max / (CUT_GRID - 1) as f64;
        std::array::from_fn(|k| {
            let soc = k as f64 * step;
            let low = (soc - pd * DT / self.discharge_efficiency).max(0.0);
            let high = (soc + pc * DT * self.charge_efficiency).min(self.energy_max);
            let mut best = [next[k]; 3];
            let first = (low / step).ceil() as usize;
            let last = ((high / step).floor() as usize).min(CUT_GRID - 1);
            let interior = (first..=last).map(|j| j as f64 * step);
            for target in [low, high].into_iter().chain(interior) {
                let ds = soc - target;
                let action = if ds >= 0.0 { ds * self.discharge_efficiency / DT } else { ds / (self.charge_efficiency * DT) };
                let carry = cut_interpolate(next, target, self.energy_max) - friction * action.abs();
                for z in 0..3 { best[z] = best[z].max(carry + action * prices[z]); }
            }
            (best[0] + 4.0 * best[1] + best[2]) / 6.0
        })
    }
}

impl CutDecision<'_> {
    fn extra_value(&self, battery: usize, soc: f64, from: f64, to: f64) -> f64 {
        let Some((index, loading)) = self.inventory.membership[battery] else { return 0.0; };
        if !self.curved {
            return (self.correction[index] * loading).clamp(-CUT_VALUE_BOUND, CUT_VALUE_BOUND) * (to - from);
        }
        let group = &self.inventory.groups[index];
        let projected = self.projected_energy[index] - self.individual_step[battery];
        let anchor = 0.5 * (projected + self.realized_energy[index]);
        let get = |position: f64| {
            let energy = anchor + loading * (position - soc);
            cut_interpolate(&group.constrained[self.time], energy, group.energy_max)
                - cut_interpolate(&group.free[self.time], energy, group.energy_max)
        };
        let bound = CUT_VALUE_BOUND * (to - from).abs();
        (CUT_VALUE_MIX * (get(to) - get(from))).clamp(-bound, bound)
    }
}


const SCENARIO_CONSENSUS: usize = 1 << 38;
const LONG_SCENARIO_CONSENSUS: usize = 1 << 39;
const SCENARIO_BRANCHES: usize = 3;
const RECOURSE_STRIDE: usize = 4;

#[derive(Clone, Copy)]
enum InventoryEdge {
    Interior,
    Empty(f64),
    Full(f64),
}

struct ScenarioEvaluation {
    returns: [f64; SCENARIO_BRANCHES],
    marginal: Vec<f64>,
}

struct ScenarioWindow<'a> {
    ch: &'a Challenge,
    start: &'a State,
    tables: &'a [f64],
    net: &'a Net,
    hints: &'a [Vec<(usize, usize)>],
    paths: [Vec<Vec<f64>>; SCENARIO_BRANCHES],
}

fn recourse_marginal(ch: &Challenge, values: &[f64], battery: usize, t: usize, soc: f64) -> f64 {
    let b = &ch.batteries[battery];
    let step = 0.025 * b.capacity_mwh;
    let lo = (soc - step).max(b.soc_min_mwh);
    let hi = (soc + step).min(b.soc_max_mwh);
    let lower = interpolate(values, battery, t, lo, b.capacity_mwh, ch.num_steps);
    let upper = interpolate(values, battery, t, hi, b.capacity_mwh, ch.num_steps);
    (upper - lower) / (hi - lo).max(1e-9)
}

fn advance_recourse(ch: &Challenge, state: &mut State, action: &[f64]) {
    for (i, battery) in ch.batteries.iter().enumerate() {
        let after = battery.apply_action_to_soc(action[i], state.socs[i]);
        state.socs[i] = after;
        let room = (battery.soc_max_mwh - after).max(0.0);
        let stored = (after - battery.soc_min_mwh).max(0.0);
        state.action_bounds[i] = (
            -battery.power_charge_mw.min(room / (battery.efficiency_charge * DT)),
            battery.power_discharge_mw.min(stored * battery.efficiency_discharge / DT),
        );
    }
    state.time_step += 1;
    if state.time_step < ch.num_steps {
        state.exogenous_injections.clone_from(&ch.exogenous_injections[state.time_step]);
    }
}

fn synthetic_paths(ch: &Challenge, net: &Net, anchor: usize, forward: usize) -> [Vec<Vec<f64>>; SCENARIO_BRANCHES] {
    use tig_challenges::energy_arbitrage::constants::{LAMBDA_MAX, LAMBDA_MIN, RHO_SPATIAL};
    // Equal-weight normal strata with unit variance. Shuffle independently at each
    // synthetic time, without using the challenge seed or any future real-time price.
    const SHOCK: [f64; SCENARIO_BRANCHES] = [-1.224744871391589, 0.0, 1.224744871391589];
    const PERM: [[usize; SCENARIO_BRANCHES]; 6] = [
        [0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0],
    ];
    let p = &ch.market.params;
    let spread = RHO_SPATIAL.sqrt() * p.volatility;
    let mean_jump = p.jump_probability * p.tail_index / (p.tail_index - 1.0).max(1e-3);
    std::array::from_fn(|scenario| {
        (anchor + 1..=anchor + forward).map(|t| {
            let permutation = (shock_uniform(anchor, t, 0xf01d) * 6.0).floor() as usize;
            let shock = SHOCK[PERM[permutation][scenario]];
            ch.market.day_ahead_prices[t].iter().zip(&net.premium[t]).map(|(&da, &premium)| {
                (da * (1.0 + mean_jump + spread * shock) + premium).clamp(LAMBDA_MIN, LAMBDA_MAX)
            }).collect()
        }).collect()
    })
}

impl ScenarioWindow<'_> {
    fn evaluate(&self, first: &[f64]) -> Option<ScenarioEvaluation> {
        let mut returns = [0.0; SCENARIO_BRANCHES];
        let m = self.ch.batteries.len();
        let h = self.ch.num_steps;
        let first_profit = self.ch.compute_profit(self.start, first);
        let mut marginal = vec![0.0; m];
        let mut edges = vec![InventoryEdge::Interior; self.paths[0].len() * m];
        let mut next = self.start.clone();
        advance_recourse(self.ch, &mut next, first);
        for (world, prices) in self.paths.iter().enumerate() {
            let mut sim = next.clone();
            let mut profit = first_profit;
            for (offset, artificial) in prices.iter().enumerate() {
                sim.rt_prices.clone_from(artificial);
                let (action, dual, _) = lp_step_duals(
                    self.ch, &sim, self.tables, self.net, RECOURSE_STRIDE, &self.hints[offset + 1], false, None,
                )?;
                profit += self.ch.compute_profit(&sim, &action);
                advance_recourse(self.ch, &mut sim, &action);
                for (i, b) in self.ch.batteries.iter().enumerate() {
                    // Envelope derivative of the SOC-dependent directional power bound.
                    // The line dual is $/MW per step, and storage values are $/MWh.
                    let net_price = artificial[b.node] - dual[i] / DT;
                    let wear_slope = 2.0 * action[i].abs() * DT / (b.capacity_mwh * b.capacity_mwh);
                    let tolerance = 1e-7 * b.capacity_mwh;
                    // At exactly empty/full, zero dispatched power can still have an active
                    // inventory bound and a nonzero marginal opportunity on the blocked side.
                    let value = if action[i] >= -1e-8 && sim.socs[i] <= b.soc_min_mwh + tolerance {
                        InventoryEdge::Empty((net_price - TX - wear_slope) * b.efficiency_discharge)
                    } else if action[i] <= 1e-8 && sim.socs[i] >= b.soc_max_mwh - tolerance {
                        InventoryEdge::Full((net_price + TX + wear_slope) / b.efficiency_charge)
                    } else { InventoryEdge::Interior };
                    edges[offset * m + i] = value;
                }
            }
            for (i, b) in self.ch.batteries.iter().enumerate() {
                profit += interpolate(self.tables, i, sim.time_step, sim.socs[i], b.capacity_mwh, h);
                let mut slope = recourse_marginal(self.ch, self.tables, i, sim.time_step, sim.socs[i]);
                for offset in (0..prices.len()).rev() {
                    slope = match edges[offset * m + i] {
                        InventoryEdge::Interior => slope,
                        InventoryEdge::Empty(clearing) => slope.max(clearing),
                        InventoryEdge::Full(clearing) => slope.min(clearing),
                    };
                }
                marginal[i] += slope / SCENARIO_BRANCHES as f64;
            }
            if !profit.is_finite() { return None; }
            returns[world] = profit;
        }
        Some(ScenarioEvaluation { returns, marginal })
    }
}

fn scenario_consensus(ch: &Challenge, state: &State, values: &[f64], net: &Net, base: &[f64], live_stride: usize, mode: usize, within: &dyn Fn(&[f64]) -> bool) -> Option<Vec<f64>> {
    if mode & SCENARIO_CONSENSUS == 0 { return None; }
    let long = mode & LONG_SCENARIO_CONSENSUS != 0;
    let (forward, cadence, rounds) = if long { (4, 10, 2) } else { (2, 6, 1) };
    let t = state.time_step;
    let m = ch.batteries.len();
    if t < cadence || t % cadence != 0 || t + forward >= ch.num_steps { return None; }
    let hints = DECISION_HINTS.with(|d| d.borrow().get(t..=t + forward).map(|window| window.to_vec()))?;
    let storage_edges = ch.batteries.iter().zip(&state.socs).filter(|(b, soc)| {
        let soc = **soc;
        let window_energy = (forward + 1) as f64 * DT * b.power_discharge_mw;
        soc - b.soc_min_mwh < window_energy || b.soc_max_mwh - soc < window_energy
    }).count();
    if storage_edges * 6 < m && hints[1..].iter().all(|h| h.len() < 2) { return None; }
    if !within(base) { return None; }
    let window = ScenarioWindow {
        ch, start: state, tables: values, net, hints: &hints,
        paths: synthetic_paths(ch, net, t, forward),
    };
    let mut incumbent = base.to_vec();
    let mut evaluation = window.evaluate(&incumbent)?;
    let mut picked = None;
    let mut correction = vec![0.0; m];
    for _ in 0..rounds {
        for (i, b) in ch.batteries.iter().enumerate() {
            let anchor = b.apply_action_to_soc(incumbent[i], state.socs[i]);
            let local = recourse_marginal(ch, values, i, t + 1, anchor);
            correction[i] = 0.72 * (evaluation.marginal[i] - local).clamp(-30.0, 30.0);
        }
        if correction.iter().all(|x| x.abs() < 0.75) { break; }
        let Some((candidate, _, _)) = lp_step_shifted(ch, state, values, net, live_stride, &hints[0], true, None, Some(&correction)) else { break; };
        if candidate.iter().zip(&incumbent).map(|(a, b)| (a - b).abs()).sum::<f64>() < 0.10 * m as f64 { break; }
        if !within(&candidate) { break; }
        let Some(after) = window.evaluate(&candidate) else { break; };
        let mut improvement: [f64; SCENARIO_BRANCHES] = std::array::from_fn(|i| after.returns[i] - evaluation.returns[i]);
        let mean = improvement.iter().sum::<f64>() / SCENARIO_BRANCHES as f64;
        improvement.sort_unstable_by(f64::total_cmp);
        if mean <= 0.12 * m as f64 || improvement[1] < -0.35 * mean { break; }
        incumbent = candidate.clone();
        picked = Some(candidate);
        evaluation = after;
    }
    picked
}


const TEMPORAL_ROW_LIMIT: usize = 64;
const TEMPORAL_PIVOT_LIMIT: usize = 192;
const TEMPORAL_MARGIN: f64 = 1e-7;
const TEMPORAL_TOL: f64 = 3e-8;

#[derive(Clone, Copy)]
struct TemporalStorage {
    lo: f64,
    hi: f64,
    initial: f64,
    charge: f64,
    discharge: f64,
    dc: f64,
    dd: f64,
    knot: f64,
    slope_low: f64,
    slope_high: f64,
}

struct TemporalLine {
    base: f64,
    limit: f64,
    ptdf: Vec<f64>,
}

struct TemporalStep {
    prices: Vec<f64>,
    lines: Vec<TemporalLine>,
}

struct TemporalBlock {
    storage: Vec<TemporalStorage>,
    steps: Vec<TemporalStep>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum TemporalRow {
    Upper(usize, usize),
    Lower(usize, usize),
    Terminal(usize),
    Line(usize, usize, bool),
}

impl RevLP {
    // Same bounded dual ratio test as the endgame with a budget shared across
    // all row-generation rounds. The starting reduced costs are dual feasible.
    fn temporal_dual(&mut self, remaining: &mut usize) -> bool {
        loop {
            let (mut leave, mut worst, mut to_up) = (usize::MAX, 1e-9, false);
            for (i, (&value, &variable)) in self.beta.iter().zip(&self.basis).enumerate() {
                if -value > worst {
                    (leave, worst, to_up) = (i, -value, false);
                }
                let over = value - self.ubt[variable];
                if over > worst {
                    (leave, worst, to_up) = (i, over, true);
                }
            }
            if leave == usize::MAX { return true; }
            if *remaining == 0 { return false; }
            *remaining -= 1;
            let row = self.row_alpha(leave);
            let mut candidates = Vec::new();
            for (j, &coeff) in row.iter().enumerate() {
                if self.pos[j] != usize::MAX { continue; }
                let direction = if self.at_up[j] { -1.0 } else { 1.0 };
                let alpha = coeff * direction;
                let improves = if to_up { alpha > Self::EPS } else { alpha < -Self::EPS };
                if improves {
                    let ratio = (-direction * self.d[j]).max(0.0) / alpha.abs();
                    candidates.push((ratio, alpha.abs(), j));
                }
            }
            candidates.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(b.1.total_cmp(&a.1)).then(a.2.cmp(&b.2)));
            let Some(&(_, _, last)) = candidates.last() else { return false; };
            let mut enter = last;
            for &(_, alpha, j) in &candidates[..candidates.len() - 1] {
                let width = self.ubt[j];
                if !width.is_finite() || worst - alpha * width <= 1e-9 {
                    enter = j;
                    break;
                }
                let direction = if self.at_up[j] { -1.0 } else { 1.0 };
                let column = self.column(j);
                for (value, &a) in self.beta.iter_mut().zip(&column) {
                    *value -= a * direction * width;
                }
                self.at_up[j] = !self.at_up[j];
                worst -= alpha * width;
            }
            let direction = if self.at_up[enter] { -1.0 } else { 1.0 };
            let target = if to_up { self.ubt[self.basis[leave]] } else { 0.0 };
            let column = self.column(enter);
            let theta = (self.beta[leave] - target) / (column[leave] * direction);
            if !theta.is_finite() || theta < -TEMPORAL_TOL { return false; }
            self.pivot(enter, leave, direction, theta, to_up, &column, &row);
        }
    }
}

impl TemporalBlock {
    fn add_row(&self, lp: &mut RevLP, row: TemporalRow) {
        let n = self.storage.len();
        let mut a = vec![0.0; lp.n];
        let rhs = match row {
            TemporalRow::Upper(i, last) | TemporalRow::Lower(i, last) => {
                let b = self.storage[i];
                let sign = if matches!(row, TemporalRow::Upper(..)) { 1.0 } else { -1.0 };
                for k in 0..=last {
                    let j = 2 * (k * n + i);
                    a[j] = -sign * b.dd;
                    a[j + 1] = sign * b.dc;
                }
                if sign > 0.0 { b.hi - b.initial } else { b.initial - b.lo }
            }
            TemporalRow::Terminal(i) => {
                let b = self.storage[i];
                for k in 0..self.steps.len() {
                    let j = 2 * (k * n + i);
                    a[j] = b.dd;
                    a[j + 1] = -b.dc;
                }
                a[2 * n * self.steps.len() + i] = 1.0;
                b.initial - b.lo
            }
            TemporalRow::Line(k, line, lower) => {
                let line = &self.steps[k].lines[line];
                let sign = if lower { -1.0 } else { 1.0 };
                for (i, &p) in line.ptdf.iter().enumerate() {
                    let j = 2 * (k * n + i);
                    a[j] = sign * p;
                    a[j + 1] = -sign * p;
                }
                line.limit - sign * line.base
            }
        };
        lp.add_row(&a, rhs);
    }

    fn violations(&self, x: &[f64], out: &mut Vec<(f64, TemporalRow)>) {
        out.clear();
        let n = self.storage.len();
        let mut push = |v, norm: f64, row| {
            if v > TEMPORAL_TOL { out.push((v / norm.max(1.0), row)); }
        };
        for (i, &b) in self.storage.iter().enumerate() {
            let mut soc = b.initial;
            let span = b.hi - b.lo;
            for k in 0..self.steps.len() {
                let j = 2 * (k * n + i);
                soc += b.dc * x[j + 1] - b.dd * x[j];
                push(soc - b.hi, span, TemporalRow::Upper(i, k));
                push(b.lo - soc, span, TemporalRow::Lower(i, k));
            }
            push(x[2 * n * self.steps.len() + i] - (soc - b.lo), span, TemporalRow::Terminal(i));
        }
        for (k, step) in self.steps.iter().enumerate() {
            for (j, line) in step.lines.iter().enumerate() {
                let flow = line.base + line.ptdf.iter().enumerate().map(|(i, &sens)| {
                    let col = 2 * (k * n + i);
                    sens * (x[col] - x[col + 1])
                }).sum::<f64>();
                push(flow - line.limit, line.limit, TemporalRow::Line(k, j, false));
                push(-flow - line.limit, line.limit, TemporalRow::Line(k, j, true));
            }
        }
    }

    fn solve(&self) -> Option<(Vec<f64>, Vec<f64>)> {
        let n = self.storage.len();
        let mut profit = Vec::with_capacity((2 * self.steps.len() + 1) * n);
        let mut bounds = Vec::with_capacity(profit.capacity());
        for step in &self.steps {
            for (&price, &b) in step.prices.iter().zip(&self.storage) {
                profit.push((price - TX) * DT - b.slope_high * b.dd);
                profit.push((-price - TX) * DT + b.slope_high * b.dc);
                bounds.push(b.discharge);
                bounds.push(b.charge);
            }
        }
        for b in &self.storage {
            // Base affine salvage plus a bounded fill variable for the first segment.
            profit.push(b.slope_low - b.slope_high);
            bounds.push(b.knot - b.lo);
        }
        let mut lp = RevLP::new(&profit, &bounds, TEMPORAL_ROW_LIMIT);
        let mut rows = Vec::with_capacity(TEMPORAL_ROW_LIMIT);
        let mut violations = Vec::new();
        let mut pivots = TEMPORAL_PIVOT_LIMIT;
        loop {
            let x = lp.x();
            self.violations(&x, &mut violations);
            if violations.is_empty() {
                let invalid_bounds = x.iter().zip(&bounds).any(|(&value, &cap)| {
                    !value.is_finite() || value < -TEMPORAL_TOL || value > cap + TEMPORAL_TOL
                });
                let two_way = x[..2 * n * self.steps.len()].chunks_exact(2).any(|movement| {
                    movement[0] > TEMPORAL_TOL && movement[1] > TEMPORAL_TOL
                });
                let invalid_dual = (0..lp.nt).any(|j| {
                    let gain = if lp.at_up[j] { -lp.d[j] } else { lp.d[j] };
                    !gain.is_finite() || (lp.pos[j] == usize::MAX && gain > 1e-7)
                });
                // The physical model takes one signed action. Discard a relaxed
                // world if it tries to dissipate inventory through simultaneous trades.
                if invalid_bounds || two_way || invalid_dual { return None; }
                break;
            }
            if rows.len() == TEMPORAL_ROW_LIMIT || violations.iter().any(|(_, row)| rows.contains(row)) {
                return None;
            }
            violations.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
            for &(_, row) in violations.iter().take((TEMPORAL_ROW_LIMIT - rows.len()).min(6)) {
                self.add_row(&mut lp, row);
                rows.push(row);
            }
            if !lp.temporal_dual(&mut pivots) { return None; }
        }
        let mut water: Vec<_> = self.storage.iter().map(|b| b.slope_high).collect();
        let mut exposure = vec![0.0; n];
        for (r, &row) in rows.iter().enumerate() {
            let dual = (-lp.d[lp.n + r]).max(0.0);
            match row {
                TemporalRow::Upper(i, _) => water[i] -= dual,
                TemporalRow::Lower(i, _) | TemporalRow::Terminal(i) => water[i] += dual,
                TemporalRow::Line(k, j, _) => {
                    for (e, &p) in exposure.iter_mut().zip(&self.steps[k].lines[j].ptdf) {
                        *e += dual * p.abs() / DT;
                    }
                }
            }
        }
        Some((water, exposure))
    }

    // Exact one-sided marginal of the corresponding independent continuous
    // battery problem. This comparison removes deterministic lookahead bias.
    fn independent_water(&self, i: usize, t: usize, soc: f64) -> f64 {
        let b = self.storage[i];
        if t == self.steps.len() {
            return if soc < b.knot { b.slope_low } else { b.slope_high };
        }
        let price = self.steps[t].prices[i];
        let buy = (price + TX) * DT / b.dc;
        let sell = (price - TX) * DT / b.dd;
        let m = self.independent_water(i, t + 1, soc);
        let up = soc + b.charge * b.dc;
        let dn = soc - b.discharge * b.dd;
        let buy_shift = if up < b.hi { (self.independent_water(i, t + 1, up) - buy).max(0.0) } else { 0.0 };
        let sell_shift = if dn > b.lo { (sell - self.independent_water(i, t + 1, dn)).max(0.0) } else { 0.0 };
        m - (m - buy).max(0.0) + buy_shift + (sell - m).max(0.0) - sell_shift
    }

    fn signal(&self) -> Option<Vec<f64>> {
        let (inventory, exposure) = self.solve()?;
        let mut correction = vec![0.0; inventory.len()];
        for (i, &b) in self.storage.iter().enumerate() {
            if exposure[i] < 0.2 { continue; }
            let eps = 1e-5 * (b.hi - b.lo);
            let inner = |e: f64| e.clamp(b.lo + 0.05 * eps, b.hi - 0.05 * eps);
            let free_left = self.independent_water(i, 0, inner(b.initial - eps));
            let free_right = self.independent_water(i, 0, inner(b.initial + eps));
            let corridor = (inventory[i] - free_left.max(free_right)).max(0.0)
                + (inventory[i] - free_left.min(free_right)).min(0.0);
            let bound = (2.0 + 0.5 * exposure[i]).min(16.0);
            correction[i] = corridor.clamp(-bound, bound);
        }
        Some(correction)
    }
}

fn temporal_members(
    ch: &Challenge,
    net: &Net,
    hints: &[Vec<(usize, usize)>],
    from: usize,
    forward: usize,
    max_members: usize,
) -> Vec<usize> {
    let m = ch.batteries.len();
    let mut score = vec![0.0; m];
    for t in from..from + forward {
        for &line in &net.possible_lines[t] {
            let limit = ch.network.flow_limits[line].max(1e-6);
            let binding = hints[t].iter().any(|&(l, _)| l == line);
            let pressure = if binding { 1.0 } else {
                0.25 * (4.0 * net.base_flow[t][line].abs() / limit - 3.0).clamp(0.0, 1.0)
            };
            if pressure <= 0.0 { continue; }
            for (i, b) in ch.batteries.iter().enumerate() {
                let loading = net.pm[line * m + i] * b.power_charge_mw.max(b.power_discharge_mw) / limit;
                score[i] += pressure * loading * loading;
            }
        }
    }
    let mut order: Vec<_> = (0..m).filter(|&i| score[i] >= 1e-5).collect();
    order.sort_unstable_by(|&a, &b| score[b].total_cmp(&score[a]).then(a.cmp(&b)));
    order.truncate(max_members);
    order
}

fn temporal_world(
    ch: &Challenge,
    net: &Net,
    values: &[f64],
    start: &State,
    hints: &[Vec<(usize, usize)>],
    members: &[usize],
    prices: &[Vec<f64>],
) -> Option<TemporalBlock> {
    let mut pilot = start.clone();
    let m = ch.batteries.len();
    let h = ch.num_steps;
    let mut steps = Vec::with_capacity(prices.len());
    for row in prices {
        let t = pilot.time_step;
        pilot.rt_prices.clone_from(row);
        let mut outside = lp_step_duals(ch, &pilot, values, net, RECOURSE_STRIDE, &hints[t], false, None)?.0;
        advance_recourse(ch, &mut pilot, &outside);
        for &i in members { outside[i] = 0.0; }
        let mut lines = Vec::new();
        for &l in &net.possible_lines[t] {
            let ptdf = &net.pm[l * m..(l + 1) * m];
            let base = net.base_flow[t][l] + super::super::kernels::dot_seq(ptdf, &outside);
            let limit = ch.network.flow_limits[l] - TEMPORAL_MARGIN;
            let movement = members.iter().map(|&i| {
                let b = &ch.batteries[i];
                ptdf[i].abs() * b.power_charge_mw.max(b.power_discharge_mw)
            }).sum::<f64>();
            if base.abs() + movement >= limit - TEMPORAL_TOL {
                lines.push(TemporalLine { base, limit, ptdf: members.iter().map(|&i| ptdf[i]).collect() });
            }
        }
        steps.push(TemporalStep {
            prices: members.iter().map(|&i| row[ch.batteries[i].node]).collect(),
            lines,
        });
    }
    let storage = members.iter().map(|&i| {
        let b = &ch.batteries[i];
        let lo = b.soc_min_mwh;
        let hi = b.soc_max_mwh;
        let radius = 0.16 * (hi - lo);
        let knot = pilot.socs[i].clamp(lo + 0.5 * radius, hi - 0.5 * radius);
        let left = (knot - radius).max(lo);
        let right = (knot + radius).min(hi);
        let v = |e| interpolate(values, i, pilot.time_step, e, b.capacity_mwh, h);
        let left_slope = (v(knot) - v(left)) / (knot - left);
        let right_slope = (v(right) - v(knot)) / (right - knot);
        TemporalStorage {
            lo, hi, initial: start.socs[i], charge: b.power_charge_mw, discharge: b.power_discharge_mw,
            dc: DT * b.efficiency_charge, dd: DT / b.efficiency_discharge, knot,
            slope_low: left_slope.max(right_slope), slope_high: left_slope.min(right_slope),
        }
    }).collect();
    Some(TemporalBlock { storage, steps })
}

fn temporal_inventory_action(
    ch: &Challenge,
    state: &State,
    values: &[f64],
    net: &Net,
    baseline: &[f64],
    stride: usize,
    profile: u8,
    within: &dyn Fn(&[f64]) -> bool,
) -> Option<Vec<f64>> {
    let (forward, cadence, count, strength) = match profile {
        1 => (3, 8, 12, 0.55),
        2 => (5, 12, 16, 0.65),
        3 => (3, 6, 16, 0.82),
        _ => return None,
    };
    let t = state.time_step;
    let m = ch.batteries.len();
    if !(31..=80).contains(&m) || t % cadence != 0 || t + forward >= ch.num_steps || !within(baseline) {
        return None;
    }
    let hints = DECISION_HINTS.with(|store| {
        let hints = store.borrow();
        (hints.len() == ch.num_steps).then(|| hints.clone())
    })?;
    let members = temporal_members(ch, net, &hints, t + 1, forward, count);
    if members.len() < 2 { return None; }
    let mut after = state.clone();
    advance_recourse(ch, &mut after, baseline);
    let mut signal = vec![[0.0; SCENARIO_BRANCHES]; members.len()];
    let mut solved = 0;
    for (world, prices) in synthetic_paths(ch, net, t, forward).iter().enumerate() {
        let correction = temporal_world(ch, net, values, &after, &hints, &members, prices)
            .and_then(|model| model.signal());
        if let Some(correction) = correction {
            solved += 1;
            for (dest, src) in signal.iter_mut().zip(correction) { dest[world] = src; }
        }
    }
    if solved < 2 { return None; }
    let mut shift = vec![0.0; m];
    for (&i, row) in members.iter().zip(&mut signal) {
        row.sort_unstable_by(f64::total_cmp);
        // Shrink isolated extreme derivatives; in the stronger profile a lone
        // risk scenario retains half of its sample-average influence.
        let median = row[1];
        let mean = row.iter().sum::<f64>() / SCENARIO_BRANCHES as f64;
        let consensus = if profile == 3 { 0.5 * (median + mean) } else { 0.65 * median + 0.35 * mean };
        shift[i] = strength * consensus;
    }
    if shift.iter().all(|v| v.abs() < 0.25) { return None; }
    let (action, _, _) = lp_step_shifted(ch, state, values, net, stride, &hints[t], true, None, Some(&shift))?;
    within(&action).then_some(action)
}


thread_local! {
    // The exact certificate is an initialization strategy. Keep this false
    // during real dispatch, recourse, and the rolling observed-SOC refits.
    static ACTIVE_PILOT_CERTIFICATE: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
}

// Early DA-only rollout approximation. Retain exact LP at both neighbors
// and when a projected request would materially change the constraint set.
fn approximate_pilot_step(
    ch: &Challenge,
    st: &State,
    values: &[f64],
    net: &Net,
    previous: &[f64],
    conservative: bool,
) -> Option<Vec<f64>> {
    let t = st.time_step;
    let m = ch.batteries.len();
    let h = ch.num_steps;
    let mut change = 0.0;
    let mut request = Vec::with_capacity(m);
    for (i, b) in ch.batteries.iter().enumerate() {
        let node = b.node;
        let price_move = ch.market.day_ahead_prices[t][node] - ch.market.day_ahead_prices[t - 1][node]
            + net.premium[t][node] - net.premium[t - 1][node];
        change += price_move.abs();
        let price = st.rt_prices[node] - previous[i * h + t - 1] / DT;
        let (lo, hi) = st.action_bounds[i];
        let value = |action| {
            let after = next_soc(st.socs[i], action, b.efficiency_charge, b.efficiency_discharge);
            pnl(action, price, b.capacity_mwh) + interpolate(values, i, t + 1, after, b.capacity_mwh, h)
        };
        let mut action = 0.0;
        let mut best = value(0.0);
        for candidate in [lo, lo * 0.5, hi * 0.5, hi] {
            let score = value(candidate);
            if score > best { best = score; action = candidate; }
        }
        request.push(action);
    }
    let shock_limit = if conservative { 4.0 } else { 7.0 };
    if change > shock_limit * m as f64 { return None; }
    let mut scale = 1.0f64;
    for &line in &net.possible_lines[t] {
        let limit = ch.network.flow_limits[line] - 1e-7;
        let flow = net.base_flow[t][line];
        if flow.abs() > limit { return None; }
        let move_flow = super::super::kernels::dot_seq(
            &net.pm[line * m..(line + 1) * m], &request,
        );
        if move_flow > 0.0 {
            scale = scale.min((limit - flow) / move_flow);
        } else if move_flow < 0.0 {
            scale = scale.min((limit + flow) / -move_flow);
        }
    }
    let safety = if conservative { 0.92 } else { 0.82 };
    if scale < safety { return None; }
    if scale < 1.0 {
        for action in &mut request { *action *= scale; }
    }
    Some(request)
}

fn fill_active_holes(
    pi: &mut [f64],
    hints: &mut [Vec<(usize, usize)>],
    holes: &[usize],
    steps: usize,
) {
    for &t in holes {
        // The two bordering samples are exact and use the same pilot law.
        for battery in pi.chunks_exact_mut(steps) {
            battery[t] = 0.5 * (battery[t - 1] + battery[t + 1]);
        }
        let mut nearby = hints[t - 1].clone();
        for &side in &hints[t + 1] {
            if !nearby.contains(&side) { nearby.push(side); }
        }
        hints[t] = nearby;
    }
}

use super::super::pair_inventory::PairInventory;


const SHADOW_FEATURES:usize=28;

const STUDENT_WEIGHTS:[[[[f64;28];2];2];2]=[[[[-0.0430122314112174, 0.38745865102504634, 0.3578342456278152, 0.47319590990561194, 0.02635718543111868, 0.030220565849762033, -0.2653318409054259, 0.35801484797329225, -0.26948894338527746, 0.06808482849712902, 0.21173446057424813, -0.1909421913434825, -0.0639389955529451, 0.26064825272547215, 0.028440402978493914, 0.04622919795017548, -0.024870010284901625, 0.004235417729974271, -0.09668996318051926, 0.020433153022466545, 0.027792632796979407, 0.04572810541788162, -0.018084797733047293, 0.003134703527123572, 0.0182575357684335, -0.0017145623312389247, -0.13763914051589535, -0.02064016588987958], [-0.0436185027022414, 0.05397315161588605, 0.18016235404615494, 0.5416220251926236, 0.06815025602158793, 0.15026777627453117, -0.42152133430594935, 0.4464236895712465, -0.3413259579883436, 0.1426279084638153, 0.37666019036024007, -0.4471563628068881, -0.017918427454242877, 0.6232476934059517, 0.06223306042288672, 0.08921502894849662, 0.013640030243660391, -0.038268596724615994, -0.1575384770037783, 0.02392929865172327, -0.012487054185645647, 0.05085770771912162, -0.014104843234550789, 0.0067264111853641145, 0.012362542054171421, -0.0015933568754947119, -0.13957920864716156, -0.05070842404177829]], [[0.10934133791708561, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.1611523006879154, 0.2961076141509652, 0.19672749856907246, -0.10513196249833405, -0.6317014647684445, -0.044954209376948585, -0.37238525885756224, -0.05538826931436659, -0.06733863318198875, 0.016271630336629025, 0.06957747426692482, 2.4387550275831112e-05, 0.349892281334723, -0.030472325063821564], [0.06382969838754539, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.19896169265389563, 0.3562523078135835, 0.2943492925356957, -0.23341693118441612, -0.7064746513892821, -0.02517624544296313, -0.33309781126668775, -0.04548455663757919, -0.05025163813287044, 0.018656459390950043, 0.049426263934152156, -0.0016187312947791785, 0.20425503484019986, -0.05295320427434391]]], [[[-0.007881609583238148, 0.38467622912394844, 0.35956151342884457, 0.44692828007671964, 0.011890393297989408, -0.11478160524821832, -0.1519667289435752, 0.23494263644593943, -0.17875083637197298, -0.04231021765564288, 0.08538197128135011, -0.04936340917701536, -0.04779910661960712, 0.39931381450637976, 0.013858203369270792, 0.022526158889948866, -0.036871929112713864, 0.027240286750866847, -0.07015709089573804, 0.010989558115319471, -0.014583015751069036, 0.017312366956737848, -0.0035307803964228822, 0.0010404952027688998, 0.00436198474197422, -0.0011728292807746872, -0.025221150666371484, -0.006735575550967888], [0.005632241226976307, 0.11054524657138552, 0.24372606617050552, 0.6176229631592555, 0.04635792393118891, 0.04580180964233022, -0.39271596217896626, 0.5489821075285962, -0.35645093566347824, 0.0458126293347127, 0.3665229975185714, -0.38373287644011456, -0.07591449089213628, 0.6708933881635059, 0.04759573516558599, 0.07821575827672841, -0.011892189282864472, 0.014410438269316971, -0.19789930675710696, 0.021268175458856085, -0.07546461397599478, 0.014159656207772561, 0.03718385809080783, 0.008639550471903004, -0.034686916961637386, -0.002367771210784177, 0.018023171926298397, -0.02436811712157508]], [[0.14299032759851074, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.10235676581358541, 0.20789333549759798, 0.04253917557473514, 0.0821544244216228, -0.5519733529791159, -0.014742831423103066, -0.3822535468161453, -0.06346767918182424, 0.0004837539830732913, 0.022029839386064082, 0.009587872368912167, -0.0014408731575452241, 0.4575690483152138, -0.0035866122906106274], [0.15167089096199393, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.2024436302763721, 0.3454917760795305, 0.2591625000702258, -0.10079432250189373, -0.7879383641461828, -0.014676509655382005, -0.4921540390079521, -0.0712021892657743, 0.03886776509826626, 0.02765669945391297, -0.02494907954085287, -0.003746505122007686, 0.4853468510783645, -0.05853602607340929]]]];

struct ShadowFeatures<'a>{
    ch:&'a Challenge, net:&'a Net, first:&'a [f64], mean:Vec<f64>, line:Vec<(usize,f64)>,
}
impl<'a> ShadowFeatures<'a>{
    fn new(ch:&'a Challenge,net:&'a Net,first:&'a[f64])->Self{
        let h=ch.num_steps;let m=ch.batteries.len();let mut mean=vec![0.0;h];
        for row in first.chunks_exact(h){for (v,&x) in mean.iter_mut().zip(row){*v+=x/m as f64;}}
        let mut line=vec![(0,0.0);m];let mut best=vec![0.0;m];
        for (l,row) in net.pm.chunks_exact(m).enumerate(){
            let lim=ch.network.flow_limits[l].max(1e-5);
            let reach:f64=row.iter().zip(&ch.batteries).map(|(&x,b)|x.abs()*b.power_discharge_mw).sum();
            for (i,&x) in row.iter().enumerate(){
                let stress=x.abs()*reach/lim;
                if stress>best[i] {best[i]=stress;line[i]=(l,x);}
            }
        }
        Self{ch,net,first,mean,line}
    }
    fn features(&self,i:usize,t:usize)->[f64;SHADOW_FEATURES] {
        let ch=self.ch;let h=ch.num_steps;let bat=&ch.batteries[i];let node=bat.node;
        let f=self.first;let offset=i*h;
        let time=|k:isize|(t as isize+k).clamp(0,h as isize-1) as usize;
        let p=|k:isize|f[offset+time(k)]/12.5;
        let da=|k:isize|ch.market.day_ahead_prices[time(k)][node]/50.0;
        let a=p(0);let wide=(p(-8)+p(8))*0.5;
        let close=(p(-2)+p(2))*0.5;let market=self.mean[t]/12.5;
        let (l,s)=self.line[i];let lim=ch.network.flow_limits[l].max(1e-6);
        let flow=|k:isize|self.net.base_flow[time(k)][l]/lim;
        let da0=da(0);let end=(h-t)as f64/48.0;
        [1.0,a,close,wide,p(-1)-p(1),p(-4)-p(4),p(-16),p(16),market,
         0.5*(self.mean[time(-4)]+self.mean[time(4)])/12.5,
         a.abs(),wide.abs(),a*da0.clamp(0.0,3.0),a*end.min(1.0),
         da0,da(4)-da0,da(12)-da0,da(-8)-da0,(da(24)-da0).clamp(-3.0,3.0),
         self.net.premium[t][node]/25.0,end.min(1.0),t as f64/h as f64,
         s, s*flow(0),s*(1.0-flow(0).abs()),s*(flow(4)-flow(-4)),
         bat.power_discharge_mw/(bat.soc_max_mwh-bat.soc_min_mwh).max(1.0),
         (da0-1.0).max(0.0)]
    }
}
fn distilled_shadow(ch:&Challenge,net:&Net,initial:&[f64],model:usize,target:usize)->Vec<f64>{
    let h=ch.num_steps;let m=ch.batteries.len();let source=ShadowFeatures::new(ch,net,initial);
    let weights=&STUDENT_WEIGHTS[usize::from(track_size(ch)>50)][model][target];
    let mut out=vec![0.0;initial.len()];
    for (i,row) in out.chunks_exact_mut(h).enumerate(){
        for (t,y) in row.iter_mut().enumerate(){
            let x=source.features(i,t);let pred:f64=x.into_iter().zip(weights).map(|(a,z)|a*z).sum();
            *y=(12.5*pred).clamp(-140.0,140.0);
        }
    }
    out
}


const ROLL_FEATURES: usize = 26;

// Deterministic ridge fit from fit.py on synthetic rolling pilots.
const ROLL_WEIGHTS: [[[f64; ROLL_FEATURES]; 2]; 2] = [
    [
        [
            4.0943555260136e-03, -3.9207222806622e-01, 1.8124429899364e-01, 2.4713316125354e-01,
            2.3724208439690e-01, -2.8047953243902e-01, 3.7431250408612e-01, -2.4525933359584e-02,
            5.9085203173361e-02, -5.4034027307212e-02, -2.8235354970211e-02, 1.9143210144445e-03,
            -4.3163926788296e-03, -2.8930209556831e-02, 2.6751881770378e-02, 1.9491682997177e-01,
            9.7948109583377e-02, -1.0535116999986e-02, -8.3093637329762e-03, 3.1099520710172e-03,
            -7.0709413172164e-04, 8.7070370856745e-03, -6.6078049401457e-03, -1.9435924580869e-02,
            6.8960543933301e-01, -5.0707437768881e-04,
        ],
        [
            -8.3643151882614e-02, 1.8744373480558e-01, -3.9188836330782e-01, 1.5212899178734e-01,
            1.3729423608257e-01, -3.6822045646898e-02, -1.6052053112299e-01, -5.5961462428672e-01,
            1.0222891425565e-01, 3.9999221813770e-01, -1.1585202030836e-01, -3.0496086830067e-02,
            -3.7715616157514e-02, -2.3898307621919e-02, 8.2365888732495e-02, 2.1748778670585e-01,
            5.0767835649450e-02, -2.2037415289445e-03, -1.6767689267801e-02, 2.9251503039281e-02,
            1.9462272926940e-03, -4.8412640095287e-02, 8.3288409744692e-03, 1.3138572863274e-01,
            3.9871894949157e-01, 5.4839020502754e-02,
        ],
    ],
    [
        [
            1.2703431923875e-02, -3.6889677077685e-01, 6.1122848592530e-02, 1.2679208283361e-01,
            1.1868826716548e-01, -1.9979482984652e-02, -1.0017559739794e-01, -1.4098461558353e-03,
            5.3576853585899e-02, -5.4882790134527e-02, 6.0299024422928e-02, -5.3564251643648e-03,
            -1.3077842901559e-02, -1.6007567791172e-02, 8.7548554819366e-03, 2.3726031199743e-01,
            9.8272627142874e-02, 5.3661935905212e-04, 7.2438594663030e-04, 1.3107129760776e-03,
            1.8103286170938e-03, 4.1014600598087e-03, -3.0647398676301e-03, -1.8572514256827e-02,
            2.0769857691032e+00, -2.4655094935229e-08,
        ],
        [
            -3.1543926255900e-01, 5.2262146823460e-02, -1.5582741203352e-01, 1.6639764494399e-01,
            1.5633490573366e-01, -1.6788359388873e-01, -6.0433687609716e-02, -2.8005091448977e-01,
            4.6725502412204e-01, -1.5114787403824e-01, -8.9409189884020e-02, -4.9370381963075e-03,
            -6.4631981792825e-03, -2.0733727969198e-03, 5.4275455110086e-02, 8.3557648110909e-02,
            -8.2906588637686e-02, 7.9783208940490e-03, -1.2973400736131e-02, 1.7700430419129e-02,
            1.6824116352035e-02, -5.4972332995849e-02, -4.4989501673309e-04, 5.2025878340389e-01,
            2.1261897824790e-01, -5.1763132151256e-08,
        ],
    ],
];


struct RollInputs<'a> {
    ch: &'a Challenge,
    net: &'a Net,
    state: &'a State,
    prior: &'a [f64],
    prior_response: &'a [f64],
    first: &'a [f64],
    response: &'a [f64],
    stock: &'a [f64],
    cut: usize,
    line: Vec<(usize, f64)>,
    mean_prior: Vec<f64>,
}

impl<'a> RollInputs<'a> {
    fn new(
        ch: &'a Challenge, net: &'a Net, state: &'a State,
        prior: &'a [f64], prior_response: &'a [f64], first: &'a [f64],
        response: &'a [f64], stock: &'a [f64], prefix: usize,
    ) -> Self {
        let h = ch.num_steps;
        let m = ch.batteries.len();
        let mut line = vec![(0, 0.0); m];
        let mut strength = vec![0.0; m];
        for (l, row) in net.pm.chunks_exact(m).enumerate() {
            let limit = ch.network.flow_limits[l].max(1e-7);
            let reach = row.iter().zip(&ch.batteries).map(|(u,b)| u.abs()*b.power_discharge_mw).sum::<f64>();
            for (i, &p) in row.iter().enumerate() {
                let score = p.abs() * reach / limit;
                if score > strength[i] { strength[i] = score; line[i] = (l, p); }
            }
        }
        let mut mean_prior = vec![0.0; h];
        for row in prior.chunks_exact(h) {
            for (d, &v) in mean_prior.iter_mut().zip(row) { *d += v / m as f64; }
        }
        // The four future samples needed by the existing smoother all lie
        // inside the exact prefix for these predictors.
        let cut = state.time_step + prefix - CONGESTION_SMOOTH - 1;
        Self { ch, net, state, prior, prior_response, first, response, stock, cut, line, mean_prior }
    }

    fn at(slice: &[f64], at: usize) -> f64 {
        slice.get(at).copied().unwrap_or(0.0) / 12.5
    }

    fn features(&self, i: usize, tau: usize) -> [f64; ROLL_FEATURES] {
        let ch = self.ch;
        let st = self.state;
        let t = st.time_step;
        let m = ch.batteries.len();
        let h = ch.num_steps;
        let b = &ch.batteries[i];
        let q = (b.soc_max_mwh - b.soc_min_mwh).max(1.0);
        let stock = |x: f64| ((x - b.soc_min_mwh) / q).clamp(0.0, 1.0) - 0.5;
        let p = |x: usize| ch.market.day_ahead_prices[x][b.node] / 50.0;
        let idx = |time| i * h + time;
        let prior = Self::at(self.prior, idx(tau));
        let prior_at_cut = Self::at(self.prior, idx(self.cut));
        let prev = Self::at(self.first, idx(self.cut));
        let back = Self::at(self.first, idx(self.cut.saturating_sub(3).max(t)));
        let head = self.cut - t;
        let visible_stock = self.stock.get(head * m + i).copied().unwrap_or(st.socs[i]);
        let (line,power) = self.line[i];
        let flow = |ti: usize| {
            if power == 0.0 { 0.0 }
            else { self.net.base_flow[ti][line] / ch.network.flow_limits[line].max(1e-7) }
        };
        let delta = prev - prior_at_cut;
        let length = (tau - t) as f64 / 24.0;
        let spot = (st.rt_prices[b.node] / 50.0 - p(t)).clamp(-3.0, 3.0);
        let local_response = Self::at(self.response, idx(self.cut));
        let old_response = Self::at(self.prior_response, idx(tau));
        [
            1.0, prior, Self::at(self.prior, idx((tau+2).min(h-1))), prior_at_cut,
            prev, back, delta, old_response, local_response,
            Self::at(self.prior_response,idx(self.cut)),
            self.mean_prior[tau]/12.5, stock(st.socs[i]), stock(visible_stock),
            (visible_stock-st.socs[i])/q, p(tau), p(tau)-p(self.cut),
            p((tau+4).min(h-1))-p(tau), spot,
            power, power*flow(tau), power*(flow(tau)-flow(self.cut)),
            self.net.premium[tau][b.node]/25.0, (h-tau) as f64/24.0,
            length, delta*length, (self.cut-t) as f64/24.0,
        ]
    }
}

#[derive(Clone, Copy)]
enum RollTail {
    Omit,
    Both,
    KeepExactResponse,
    ShadowOnly,
    ResponseOnly,
}

fn roll_cap(profile: u8, m: usize) -> Option<(usize, RollTail)> {
    match profile {
        1 => Some((12, RollTail::Omit)),
        2 => Some((12, RollTail::Both)),
        3 if m <= 50 => Some((8, RollTail::Omit)),
        4 if m <= 50 => Some((8, RollTail::Both)),
        5 => Some((12, RollTail::KeepExactResponse)),
        6 => Some((12, RollTail::ShadowOnly)),
        7 => Some((12, RollTail::ResponseOnly)),
        _ => None,
    }
}

fn predict_rolling(
    input: &RollInputs<'_>,
    shadow_end: usize,
    response_end: usize,
) -> (Vec<f64>, Vec<f64>) {
    let mut shadow = input.first.to_vec();
    let mut response = input.response.to_vec();
    let h = input.ch.num_steps;
    let m = input.ch.batteries.len();
    let model = &ROLL_WEIGHTS[usize::from(track_size(input.ch) > 50)];
    let boundary = input.cut + 1;
    let exact_end = boundary + CONGESTION_SMOOTH;
    for i in 0..m {
        for t in boundary..shadow_end.max(response_end) {
            let at = i * h + t;
            let features = input.features(i, t);
            if t < shadow_end {
                let adjustment = features.iter().zip(model[0]).map(|(x,w)| x*w).sum::<f64>();
                shadow[at] = (input.prior[at] + 12.5 * adjustment).clamp(-100.0, 100.0);
            }
            if t >= exact_end && t < response_end && !response.is_empty() {
                let adjustment = features.iter().zip(model[1]).map(|(x,w)| x*w).sum::<f64>();
                let previous = input.prior_response.get(at).copied().unwrap_or(0.0);
                response[at] = (previous + 12.5 * adjustment).clamp(-100.0, 100.0);
            }
        }
    }
    (shadow, response)
}


// Net and gross dispatch corrections fitted on public T4 trajectories.
const DEMO_WEIGHTS: [[f64; 16]; 2] = [[0.07698755648759548, 0.12763463060837146, -0.023353978573094757, -0.11211300107589386, -0.04133197745924714, 0.10706136407700174, -0.0802258240870212, -0.08998372629557318, 0.08205853579184445, 0.08846730710642219, 0.06300136066670106, -0.13719806097150403, -0.02577060212910133, 0.05665163565612616, 0.04579023397973566, -0.03428017357518135], [0.13343752475959264, -0.12935156606926643, 0.005418089710562497, -0.1024167085322774, -0.06424705120718008, -0.02737937826499922, 0.026130931133787647, 0.03925410652522096, 0.015193268639315196, -0.11974476062533077, -0.02016216806558231, 0.0510791538875409, -0.06262555190299465, 0.0656968955151291, 0.07936523458051563, -0.059415595440265354]];
const N_OFFER:usize=16;
struct OfferState{
    weights: &'static [[f64;16];2],
    common:f64,
    stock:f64,
}
impl OfferState {
    pub fn new(c:&Challenge,s:&State)->Self {
        let mut residuals=[0.0;80];let n=c.batteries.len();let mut energy=0.0;let mut cap=0.0;
        let da=&c.market.day_ahead_prices[s.time_step];
        for (i,b) in c.batteries.iter().enumerate(){
            residuals[i]=s.rt_prices[b.node]-da[b.node];
            energy+=s.socs[i]-b.soc_min_mwh;cap+=b.soc_max_mwh-b.soc_min_mwh;
        }
        let (_,center,_)=residuals[..n].select_nth_unstable_by(n/2,f64::total_cmp);
        Self{common:*center,stock:energy/cap.max(1e-8),weights:if super::super::demo_offer_mode()==2 {&CREDIT_WEIGHTS}else{&DEMO_WEIGHTS}}
    }
    pub fn x(&self,c:&Challenge,s:&State,i:usize)->[f64;N_OFFER] {
        let t=s.time_step;let h=c.num_steps;let b=&c.batteries[i];let n=b.node;
        let da=|k:usize|c.market.day_ahead_prices[(t+k).min(h-1)][n];
        let price=da(0);let scale=(0.20*price.abs()).clamp(3.0,25.0);
        let e=(s.socs[i]-b.soc_min_mwh)/(b.soc_max_mwh-b.soc_min_mwh).max(1e-8)-0.5;
        let local=((s.rt_prices[n]-price-self.common)/scale).clamp(-2.5,3.0);
        let common=(self.common/scale).clamp(-2.5,3.0);
        let short=(da(4)-price)/scale;let long=(da(16)-price)/scale;
        let tail=(1.0-(h-t)as f64/48.0).max(0.0);
        [1.0,e*2.0,e*e*e*8.0,(self.stock-0.4)*2.0,(price/50.0-1.0).clamp(-2.0,3.0),
         short.clamp(-2.0,2.0),long.clamp(-2.0,2.0),local,common,(local-1.0).max(0.0),
         2.0*e*local,2.0*e*long.clamp(-2.0,2.0),tail,tail*e*2.0,
         (b.efficiency_discharge*b.efficiency_charge-0.85)*5.0,
         (b.power_discharge_mw/(b.soc_max_mwh-b.soc_min_mwh).max(1.0)-0.5).clamp(-0.5,2.0)]
    }
    fn rewards(&self,c:&Challenge,s:&State,i:usize)->[f64;2] {
        let x=self.x(c,s,i);
        self.weights.map(|row|row.iter().zip(x).map(|(v,q)|v*q).sum::<f64>().clamp(-10.0,10.0))
    }
}

const CREDIT_WEIGHTS:[[f64;16];2]=[[-0.12422344705537482, 0.3118695912127023, 0.0005266208807321235, -0.07669467598373775, 0.5975106972382865, 0.10093721881158431, -0.4049122695971712, -0.025867253221633073, 0.8680594423846091, 0.27648781567025305, 0.06159275064918723, -0.1883682308326748, 0.3795853730721699, -0.2304234003729153, -0.07388493629293727, 0.0553128521211314], [0.17106610482626597, -0.22074063444217593, -0.060615357286549945, -0.054105836570978484, -0.1295455683381059, -0.009052048103866252, 0.019719568061969128, -0.09101613884117057, 0.0010886297519203257, 0.1590404051163845, -0.0672345830965386, 0.02094482252331192, -0.18415576855771185, 0.16006061648264328, 0.10174575377332266, -0.07617043628627734]];




const STOCK_WEIGHTS: [f64; 22] = [0.22340598029862985, -0.07009702200738353, -0.2930106428641217, 0.029644458535010767, 0.013100090025231017, 0.002156564376087405, -0.0012907653072592644, 0.030944993695725124, 0.054629881377794016, 0.01903297158370437, 0.1128998491751024, 0.019433954141192797, -0.16953837490538035, 0.08812853515735637, -0.13335392087519193, -0.1490284250767781, 0.16581373609903524, -0.15957318249014316, 0.7148991369632579, -0.00646036685785777, -0.006486297339160032, -0.09506399770851494];

struct StockPlan{groups:Vec<usize>,targets:Vec<f64>,spans:[f64;4]}
impl StockPlan{
    fn make(c:&Challenge)->Self{
        let m=c.batteries.len();let h=c.num_steps;
        let mut stress=vec![0.0f64;m];
        for (row,&lim) in c.network.ptdf.iter().zip(&c.network.flow_limits) {
            let slack=row[c.network.slack_bus];let reach:f64=c.batteries.iter().map(|b|(row[b.node]-slack).abs()*b.power_discharge_mw).sum();
            for(i,b)in c.batteries.iter().enumerate(){stress[i]=stress[i].max((row[b.node]-slack).abs()*reach/lim.max(1e-5));}
        }
        let mut idx:Vec<usize>=(0..m).collect();idx.sort_by(|&a,&b|stress[a].total_cmp(&stress[b]).then(a.cmp(&b)));
        let mut groups=vec![0;m];for (rank,i) in idx.into_iter().enumerate(){groups[i]=1+3*rank/m;}
        let mut da=vec![[0.;4];h];let mut spans=[0.;4];let mut power=[0.;4];let mut pressure=[0.;4];
        for (i,b)in c.batteries.iter().enumerate(){
            for g in [0,groups[i]]{let span=b.soc_max_mwh-b.soc_min_mwh;spans[g]+=span;power[g]+=b.power_discharge_mw;pressure[g]+=span*stress[i].min(10.0);
            for t in 0..h{da[t][g]+=span*c.market.day_ahead_prices[t][b.node]/50.0;}}
        }
        for row in &mut da {for g in 0..4{row[g]/=spans[g].max(1e-8);}}
        let mut targets=vec![0.;4*h];
        for g in 0..4 {for t in 0..h{
            let at=|k:isize|da[(t as isize+k).clamp(0,h as isize-1)as usize][g];
            let avg=|offset:isize,step:isize|(0..4).map(|k|at(offset+step*k)).sum::<f64>()*0.25;
            let day=at(0);let f=t as f64/h as f64;let tau=std::f64::consts::TAU*t as f64/96.0;
            let left=(h-t)as f64/48.0;let future=avg(4,8);
            let x=[1.0,f,f*f,tau.sin(),tau.cos(),(2.0*tau).sin(),(2.0*tau).cos(),day,
                avg(1,2)-day,avg(4,4)-day,future-day,avg(12,12)-day,
                avg(-1,-2)-day,avg(-4,-6)-day,avg(-8,-12)-day,(day-da[t][0]),
                (1.0-left).max(0.0),(1.0-left).max(0.0).powi(2),
                power[g]/spans[g].max(1e-8),pressure[g]/spans[g].max(1e-8),
                if g==0 {0.0}else{g as f64-2.0},(future-day)*f];
            targets[4*t+g]=x.iter().zip(&STOCK_WEIGHTS).map(|(x,w)|x*w).sum::<f64>().clamp(0.0,1.0);
        }}
        Self{groups,spans,targets}
    }
    fn levels(&self,c:&Challenge,st:&State)->[f64;4] {
        let mut e=[0.;4];
        for (i,b)in c.batteries.iter().enumerate(){let v=st.socs[i]-b.soc_min_mwh;e[0]+=v;e[self.groups[i]]+=v;}
        for i in 0..4{e[i]/=self.spans[i].max(1e-8);} e
    }
    fn pressure(&self,c:&Challenge,st:&State,mode:u8)->[f64;4]{
        let mut e=self.levels(c,st);let t=st.time_step;
        for i in 0..4{e[i]-=self.targets[4*t+i];}
        let global=e[0];let gap=|v:f64|v.signum()*(v.abs()-0.015).max(0.0);
        let ramp=((t as f64)/12.0).min(1.0)*(((c.num_steps-t)as f64)/8.0).min(1.0);
        for i in 0..4{
            let (g,l)=match mode {1=>(18.,0.),2=>(42.,0.),3=>(18.,24.),4=>(35.,40.),_=>(0.,0.)};
            e[i]=ramp*(g*gap(global)+l*gap(e[i]-global)).clamp(-8.0,8.0);
        }e
    }
}


// Affine Bellman action returns by scenario price. The slopes are sorted once
// with the feasible transition rows, independently of continuation values.
fn hull_price_maxima(prices: &[f64; 8], order: &[usize; 8], actions: &[f64], carries: &[f64]) -> Option<[f64; 8]> {
    let mut hull = [(0.0_f64, 0.0_f64); S + 4];
    let mut count = 0;
    for (&action, &carry) in actions.iter().zip(carries) {
        if count != 0 && action == hull[count - 1].0 {
            if carry <= hull[count - 1].1 { continue; }
            count -= 1;
        }
        while count >= 2 {
            let (left_action, left_carry) = hull[count - 2];
            let (last_action, last_carry) = hull[count - 1];
            let left = (left_carry - last_carry) * (action - last_action);
            let right = (last_carry - carry) * (last_action - left_action);
            let turn = left - right;
            // Borderline intersections use the original maximization. This
            // avoids deleting a potentially optimal line on roundoff alone.
            let tolerance = 16.0 * f64::EPSILON * (left.abs() + right.abs() + 1.0);
            if turn.abs() <= tolerance { return None; }
            if turn < 0.0 { break; }
            count -= 1;
        }
        hull[count] = (action, carry);
        count += 1;
    }
    let mut best = [f64::NEG_INFINITY; 8];
    if count == 0 { return Some(best); }
    let mut active = 0;
    for &j in order {
        let price = prices[j];
        while active + 1 < count {
            let (a, c) = hull[active];
            let (b, d) = hull[active + 1];
            // The difference avoids cancellation when two actions meet near a
            // lattice point and their absolute returns round to the same value.
            if (b - a) * price < c - d { break; }
            active += 1;
        }
        let (a, c) = hull[active];
        best[j] = a * price + c;
    }
    Some(best)
}

fn exhaustive_price_maxima(prices: &[f64; 8], actions: &[f64], carries: &[f64]) -> [f64; 8] {
    std::array::from_fn(|i| actions.iter().zip(carries)
        .map(|(&a, &c)| a * prices[i] + c)
        .fold(f64::NEG_INFINITY, f64::max))
}



// Gaussian positive-part expectations at z = 0, 1/16, ..., 8.
const GAUSSIAN_CALLS: [f64; 129] = [
    3.9894228040143270e-01, 3.6847121100121460e-01, 3.3955496504851362e-01, 3.1218446478180267e-01, 2.8634469822358022e-01,
    2.6201489322055188e-01, 2.3916875637204038e-01, 2.1777477227256065e-01, 1.9779655740130606e-01, 1.7919326204812527e-01,
    1.6192001289493724e-01, 1.4592838829016361e-01, 1.3116691787215329e-01, 1.1758159801982593e-01, 1.0511641463259672e-01,
    9.3713864958726245e-02, 8.3315470587686291e-02, 7.3862274279218487e-02, 6.5295313996789506e-02, 5.7556068320395476e-02,
    5.0586868305452809e-02, 4.4331271802209235e-02, 3.8734397225206607e-02, 3.3743214737356905e-02, 2.9306793762604616e-02,
    2.5376506642026966e-02, 2.1906189080853303e-02, 1.8852258782175196e-02, 1.6173794314831624e-02, 1.3832576809785252e-02,
    1.1793097516826792e-02, 1.0022534580854767e-02, 8.4907026168296318e-03, 7.1699787802361331e-03, 6.0352090533848726e-03,
    5.0635984069385062e-03, 4.2345883618168344e-03, 3.5297252811453267e-03, 2.9325224775351814e-03, 2.4283189400096938e-03,
    2.0041371791281928e-03, 1.6485423693053357e-03, 1.3515046439234596e-03, 1.1042660802941077e-03, 8.9921360519101996e-04,
    7.2975876350571400e-04, 5.9022502712880245e-04, 4.7574308166551098e-04, 3.8215431704772054e-04, 3.0592256539076126e-04,
    2.4405397548490134e-04, 1.9402478722411369e-04, 1.5371666952977421e-04, 1.2135920990650508e-04, 9.5479090312023795e-05,
    7.4855449967249632e-05, 5.8480918421422541e-05, 4.5527798976334162e-05, 3.5318890912684774e-05, 2.7302456454814583e-05,
    2.1030862864430304e-05, 1.6142459507630861e-05, 1.2346282479113661e-05, 9.4092139315508775e-06, 7.1452584324054806e-06,
    5.4066334748852546e-06, 4.0764049400109320e-06, 3.0624302728426633e-06, 2.2924019977336218e-06, 1.7098117005686503e-06,
    1.2706796171434523e-06, 9.4091745122332749e-07, 6.9421204562019882e-07, 5.1033514514406243e-07, 3.7379986335157771e-07,
    2.7279776484563629e-07, 1.9836188639109173e-07, 1.4371073446368508e-07, 1.0373650412225250e-07, 7.4607647762772219e-08,
    5.3461655338325207e-08, 3.8168649885222275e-08, 2.7150298982096954e-08, 1.9241724207443463e-08, 1.3586671747341721e-08,
    9.5582884571032601e-09, 6.6995156268401562e-09, 4.6784415837360070e-09, 3.2550068630502016e-09, 2.2562846759392684e-09,
    1.5582086237867532e-09, 1.0721252232309024e-09, 7.3494042577146429e-10, 5.0193100367862568e-10, 3.4152284169644167e-10,
    2.3151437110803778e-10, 1.5635697959707769e-10, 1.0520500292281121e-10, 7.0523528195946059e-11, 4.7098701510666689e-11,
    3.1337177394038895e-11, 2.0772351429209741e-11, 1.3717820688383364e-11, 9.0252058338583492e-12, 5.9156235254420604e-12,
    3.8629071341311148e-12, 2.5130276734288255e-12, 1.6287277520722191e-12, 1.0516395868162875e-12, 6.7647470845098295e-13,
    4.3351231385866512e-13, 2.7676782180785731e-13, 1.7603260116374972e-13, 1.1154062126848981e-13, 7.0410035438377452e-14,
    4.4278892094944332e-14, 2.7740785524019291e-14, 1.7314093329409955e-14, 1.0765617044457640e-14, 6.6686123547954386e-15,
    4.1151778345819861e-15, 2.5298662692891954e-15, 1.5493930088835890e-15, 9.4532241065784660e-16, 5.7458188384100124e-16,
    3.4791793009765538e-16, 2.0987171316112587e-16, 1.2611958728787554e-16, 7.5502624119436445e-17,
];


use tig_challenges::energy_arbitrage::constants::{GAMMA_PRICE, LAMBDA_MIN, LAMBDA_MAX, MU_BIAS, RHO_SPATIAL};

const PHI_ZERO: f64 = 0.398_942_280_401_432_7;
const PARETO_LEFT: f64 = -2.0;
const PARETO_RIGHT: f64 = 16.0;
const PARETO_STEPS: usize = 1152;

#[inline]
fn standard_call(k: f64) -> f64 {
    let exact_linear = (-k).max(0.0);
    let x = k.abs() * 16.0;
    if x >= 128.0 { return exact_linear; }
    let i = x as usize;
    let x = x - i as f64;
    let y = GAUSSIAN_CALLS[i];
    exact_linear + y + x * (GAUSSIAN_CALLS[i+1] - y)
}

#[inline]
fn normal_call(mean: f64, sigma: f64, threshold: f64) -> f64 {
    if sigma <= 1e-12 { (mean - threshold).max(0.0) }
    else { sigma * standard_call((threshold - mean) / sigma) }
}

#[inline]
fn pareto_call(threshold: f64, alpha: f64) -> f64 {
    if threshold <= 1.0 { alpha / (alpha - 1.0) - threshold }
    else { threshold.powf(1.0 - alpha) / (alpha - 1.0) }
}

struct ParetoGaussian {
    sigma: f64,
    alpha: f64,
    tab: Vec<f64>,
}

impl ParetoGaussian {
    fn new(sigma: f64, alpha: f64) -> Self {
        let samples = (0..=72).map(|i| {
            let z = -9.0 + 0.25 * i as f64;
            let weight = if i == 0 || i == 72 { 1.0 } else if i % 2 == 0 { 2.0 } else { 4.0 };
            (sigma * z, PHI_ZERO * (-0.5*z*z).exp() * weight / 12.0)
        }).collect::<Vec<_>>();
        let tab = (0..=PARETO_STEPS).map(|i| {
            let threshold = PARETO_LEFT + (PARETO_RIGHT - PARETO_LEFT) * i as f64 / PARETO_STEPS as f64;
            samples.iter().map(|&(noise,w)| w * pareto_call(threshold - 1.0 - MU_BIAS - noise,alpha)).sum()
        }).collect();
        Self { sigma, alpha, tab }
    }

    #[inline]
    fn call_normalized(&self, k: f64) -> f64 {
        if k <= PARETO_LEFT { return 1.0 + MU_BIAS + self.alpha / (self.alpha - 1.0) - k; }
        if k >= PARETO_RIGHT {
            let x = k - 1.0 - MU_BIAS;
            return pareto_call(x, self.alpha) * (1.0 + 0.5 * self.alpha * (self.alpha - 1.0) * (self.sigma / x).powi(2));
        }
        let x = (k - PARETO_LEFT) * (PARETO_STEPS as f64 / (PARETO_RIGHT - PARETO_LEFT));
        let i = (x as usize).min(PARETO_STEPS - 1);
        let y = self.tab[i];
        y + (x - i as f64) * (self.tab[i+1] - y)
    }
}

// Positive half of a normal distribution, with each interval replaced by its
// conditional mean. The atom at zero and all interval masses are kept.
const POSITIVE_PREMIUM: [(f64, f64); 5] = [
    (2.4483626359552979e-01, 1.9146246127401306e-01),
    (7.3454045884129859e-01, 1.4988228479452986e-01),
    (1.2618427196993049e+00, 1.0385596223189908e-01),
    (1.8996345290530010e+00, 4.6601755774961860e-02),
    (2.7318611959539778e+00, 8.1975359245961364e-03),
];

const ROLLING_PRICE_LAW: u8 = 4;

fn rolling_spread(base: f64, sensitivity: f64) -> f64 {
    const CLIPPED_COVARIANCE: f64 = 0.912_831_408_567_725_6;
    const RESIDUAL_VARIANCE: f64 = 0.018_593_864_808_037_708;
    let common = RHO_SPATIAL.sqrt() * base - CLIPPED_COVARIANCE * sensitivity;
    let local_variance = (1.0 - RHO_SPATIAL) * base.powi(2);
    (common.powi(2) + local_variance + RESIDUAL_VARIANCE * sensitivity.powi(2)).sqrt()
}

struct MarketLaw<'a> {
    table: &'a ParetoGaussian,
    da: f64,
    sigma: f64,
    p_jump: f64,
    p_premium: f64,
    premium_mean: f64,
    distributed_premium: bool,
    rolling_premium: bool,
    deductions: [f64; 2],
    caps: [f64; 2],
    cash_means: [f64; 2],
    mean: f64,
}

impl<'a> MarketLaw<'a> {
    fn new(table: &'a ParetoGaussian, mode: u8, da: f64, p_jump: f64, premium: f64,
           exposure: f64, response: f64, shift: f64, release_jump: bool) -> Self {
        let base_sigma = da * table.sigma * exposure;
        let sensitivity = 0.38 * response / DT;
        // Two alternatives preserve the parent's local innovation scale or
        // apply the conditional line response to the physical common factor.
        let sigma = if da == 0.0 { 0.0 }
            else if mode == ROLLING_PRICE_LAW { rolling_spread(base_sigma, sensitivity) }
            else if mode == 3 {
                ((RHO_SPATIAL.sqrt() * base_sigma - sensitivity).powi(2)
                    + (1.0 - RHO_SPATIAL) * base_sigma.powi(2)).sqrt()
            } else { (base_sigma - sensitivity).abs() };
        let p_premium = (premium / (GAMMA_PRICE * PHI_ZERO)).clamp(0.0, 1.0);
        let mut law = Self {
            table, da, sigma, p_jump, p_premium, premium_mean: premium,
            distributed_premium: mode != 1,
            rolling_premium: mode == ROLLING_PRICE_LAW,
            deductions: [shift, if release_jump { 0.35 * shift } else { shift }],
            caps: [0.0; 2], cash_means: [0.0; 2], mean: 0.0,
        };
        for branch in 0..2 {
            let cap = law.raw_call(LAMBDA_MAX, branch);
            law.caps[branch] = cap;
            law.cash_means[branch] = LAMBDA_MIN + law.raw_call(LAMBDA_MIN, branch) - cap;
            let weight = if branch == 0 { 1.0-p_jump } else { p_jump };
            law.mean += weight * (law.cash_means[branch] - law.deductions[branch]);
        }
        law
    }

    #[inline]
    fn raw_call(&self, threshold: f64, branch: usize) -> f64 {
        if self.da == 0.0 && self.distributed_premium {
            let with_premium = if threshold >= 0.0 { GAMMA_PRICE * standard_call(threshold / GAMMA_PRICE) }
                else { GAMMA_PRICE * PHI_ZERO - threshold };
            return (1.0 - self.p_premium) * (-threshold).max(0.0) + self.p_premium * with_premium;
        }
        let at = |p: f64| {
            if branch == 0 || self.da == 0.0 {
                normal_call(self.da * (1.0 + MU_BIAS) + p, self.sigma, threshold)
            } else {
                self.da * self.table.call_normalized((threshold - p) / self.da)
            }
        };
        if !self.distributed_premium { return at(self.premium_mean); }
        let p = self.p_premium;
        if self.rolling_premium {
            let low = at(0.0);
            if p <= 1e-12 { return low; }
            let high = at(GAMMA_PRICE / (2.0 * PHI_ZERO));
            return low + p * std::f64::consts::FRAC_1_PI * (high - low);
        }
        let mut value = (1.0 - 0.5 * p) * at(0.0);
        if p > 1e-12 {
            for (z, weight) in POSITIVE_PREMIUM { value += p * weight * at(GAMMA_PRICE * z); }
        }
        value
    }

    #[inline]
    fn call(&self, strike: f64) -> f64 {
        let at = |branch: usize| {
            let k = strike + self.deductions[branch];
            if k <= LAMBDA_MIN { self.cash_means[branch] - k }
            else if k >= LAMBDA_MAX { 0.0 }
            else { (self.raw_call(k, branch) - self.caps[branch]).max(0.0) }
        };
        (1.0-self.p_jump) * at(0) + self.p_jump * at(1)
    }

    #[inline]
    fn put(&self, strike: f64) -> f64 { (self.call(strike) + strike - self.mean).max(0.0) }

    fn expected_envelope(&self, hull: &[(f64, f64, f64)]) -> f64 {
        let Some(&(slope, carry, _)) = hull.first() else { return 0.0; };
        let mut expected = slope * self.mean + carry;
        for pair in hull.windows(2) {
            expected += (pair[1].0 - pair[0].0) * self.call(pair[1].2);
        }
        expected
    }
}

fn water_distribution(next: &[f64; S], out: &mut [f64], stride: usize, span: f64,
                      charge: f64, discharge: f64, ec: f64, ed: f64, law: &MarketLaw<'_>) {
    let n = (S - 1) / stride;
    let dx = span / n as f64;
    let charge = (charge / dx).min(n as f64);
    let discharge = (discharge / dx).min(n as f64);
    let slopes = super::super::marginal_value::concave_slopes(next, stride, dx);
    let buy: [f64; S] = std::array::from_fn(|j| if j < n { law.put(ec * slopes[j] - TX) / ec } else { 0.0 });
    let sell: [f64; S] = std::array::from_fn(|j| if j < n { ed * law.call(slopes[j] / ed + TX) } else { 0.0 });
    let shift = |terms: &[f64; S], j: f64| {
        let k = j.floor() as isize;
        let frac = j - k as f64;
        let at = |i: isize| if (0..n as isize).contains(&i) { terms[i as usize] } else { 0.0 };
        (1.0-frac) * at(k) + frac * at(k+1)
    };
    let mut knots = [0.0; S];
    knots[0] = next[0];
    out[0] = next[0] + (0..n).map(|j| dx * (charge-j as f64).clamp(0.0,1.0) * buy[j]).sum::<f64>();
    for j in 0..n {
        knots[j+1] = knots[j] + dx * slopes[j];
        out[(j+1)*stride] = out[j*stride] + dx * (slopes[j] - buy[j] + shift(&buy,j as f64+charge)
            + sell[j] - shift(&sell,j as f64-discharge));
    }
    if charge > 0.0 && discharge > 0.0 {
        for j in 1..n {
            // Both directions can have positive value under negative prices.
            // The envelope exactly compares the mutually exclusive moves.
            let bid = slopes[j-1] / ed + TX;
            let ask = slopes[j] * ec - TX;
            if bid >= ask || ask <= LAMBDA_MIN-law.deductions[0].max(law.deductions[1]) { continue; }
            let origin = j as f64;
            let low = (origin - discharge).max(0.0);
            let high = (origin + charge).min(n as f64);
            let mut hull = [(0.0,0.0,0.0); S+2];
            let mut count = 0;
            for stock in std::iter::once(high).chain(((low.ceil() as usize)..=(high.floor() as usize)).rev().map(|i| i as f64)).chain(std::iter::once(low)) {
                let k = (stock as usize).min(n-1);
                let value = knots[k] + (stock-k as f64) * (knots[k+1]-knots[k]);
                let energy = (origin-stock)*dx;
                let action = if energy >= 0.0 { energy*ed } else { energy/ec };
                push_price_line(&mut hull, &mut count, action, value-TX*action.abs());
            }
            out[j*stride] = law.expected_envelope(&hull[..count]);
        }
    }
    if stride == 2 {
        for i in (1..S-1).step_by(2) { out[i] = 0.5 * (out[i-1]+out[i+1]); }
    }
}


const GROUP_DIM:usize=24;
fn grid_groups(c:&Challenge,pm:&[f64])->Vec<usize>{
    let n=c.num_batteries;let mut risk=vec![0.0f64;n];
    for (row,limit) in pm.chunks_exact(n).zip(&c.network.flow_limits){
        let reach=row.iter().zip(&c.batteries).map(|(a,b)|a.abs()*b.power_discharge_mw).sum::<f64>()/limit.max(1.);
        for (r,v)in risk.iter_mut().zip(row){*r=r.max(v.abs()*reach);}
    }
    let mut ids:Vec<usize>=(0..n).collect();ids.sort_by(|&i,&j|risk[i].total_cmp(&risk[j]).then(i.cmp(&j)));
    let mut group=vec![0;n];for(rank,i)in ids.into_iter().enumerate(){group[i]=rank*3/n;}group
}
struct GroupData{x:[[f64;GROUP_DIM];3]}
impl GroupData{
 fn new(c:&Challenge,s:&State,net:&Net,values:&[f64])->Self{
    let t=s.time_step;let h=c.num_steps;let mut fields=[[0.;13];3];let mut weights=[0.0f64;3];let mut inventory=0.;let mut total=0.;
    for(i,b)in c.batteries.iter().enumerate(){
        let g=net.groups[i];let span=b.soc_max_mwh-b.soc_min_mwh;let e=s.socs[i];let f=(e-b.soc_min_mwh)/span;
        let da=|k:usize|c.market.day_ahead_prices[(t+k).min(h-1)][b.node];let p=da(0);
        let hi=(e+0.04*span).min(b.soc_max_mwh);let lo=(e-0.04*span).max(b.soc_min_mwh);
        let v=|q:f64|interpolate(values,i,t+1,q,b.capacity_mwh,h);
        let slope=(v(hi)-v(lo))/(hi-lo).max(1e-6);
        let a=[f,f*f,if f<0.15{1.}else{0.},if f>0.85{1.}else{0.},p/50.,(da(4)-p)/25.,(da(12)-p)/25.,(da(28)-p)/25.,(s.rt_prices[b.node]-p).clamp(-40.,70.)/25.,slope/50.,b.power_discharge_mw/span,b.efficiency_charge*b.efficiency_discharge,net.premium[t][b.node]/20.];
        for(k,y)in a.into_iter().enumerate(){fields[g][k]+=span*y;}weights[g]+=span;inventory+=e-b.soc_min_mwh;total+=span;
    }
    let x=std::array::from_fn(|g|{let a=fields[g].map(|x|x/weights[g].max(1.));let f=inventory/total.max(1.);let frac=t as f64/h as f64;let end=(1.-(h-t)as f64/48.).max(0.);let tau=std::f64::consts::TAU*t as f64/96.;[1.,a[0],a[1],a[2],a[3],a[4],a[5],a[6],a[7],a[8],a[9],a[10],a[11],a[12],f,a[0]-f,g as f64-1.,frac,end,tau.sin(),tau.cos(),a[6]*(a[0]-0.5),a[7]*(f-0.5),a[9]-a[4]]});
    Self{x}
 }
 fn predict(&self)->[f64;3]{
    std::array::from_fn(|g| self.x[g].iter().zip(&GROUP_WEIGHTS).map(|(x,y)|x*y).sum::<f64>().clamp(-12.,12.))
 }
}
const GROUP_WEIGHTS: [f64;24] = [0.09779521260946152, 0.023734157349075344, -0.2655053947637035, 0.7333630164709443, -0.34643333601318016, -0.06749262142828676, -0.07700663606971926, -0.33862839633343456, -0.14211667787634685, -0.011466804493383961, -0.08315272080242349, 0.3129446803502729, 0.10836034638158357, -0.8929262269350394, -0.006250630244689027, 0.7590202187817698, 0.0030534981854557853, -0.1770790503924828, -2.3184917440671824, -0.269412366011836, 0.09009167622828558, 0.9892718103962976, 1.2943007803262339, -0.054431623999422314];


// Approximate a forward public day-ahead dispatch and measure its line stress.
struct PhysicsPath{timed:Vec<[f64;7]>,aligned:Vec<[f64;3]>}
struct Oblivious{feature:[usize;3],cut:[f64;3],value:[[f64;2];8]}

const PHYS_BIAS:[[f64;2];2]=[[0.040021751300904435,0.021323655668461717],[0.02860587517532476,0.03605682695238214]];
const PHYS_TREES:[&[Oblivious];2]=[
&[
Oblivious{feature:[20,20,11],cut:[0.0,-0.16174064544531022,5.327192783355713],value:[[-0.07240409722177693,-0.07567970078990774],[0.0,0.0],[-0.024671511531370274,-0.020850774591413573],[0.02168003866248583,0.02813263104058766],[-0.026349829248236818,-0.044559391828910375],[0.0,0.0],[-0.00038273871817009895,-0.012736215995757614],[0.0583431050771121,0.05438543865684109]]},
Oblivious{feature:[20,12,20],cut:[-0.0306214547716082,2.059042386641869,0.2741299735812041],value:[[-0.05459174361636703,-0.056367467577432696],[-0.005959284938884685,0.0007425430493554914],[-0.017145240253891424,-0.03076679965419273],[0.016963349774568145,0.013185023381912445],[0.0,0.0],[0.013073716402667896,0.020803179797096557],[0.0,0.0],[0.0509278495127955,0.05008205729508439]]},
Oblivious{feature:[20,19,3],cut:[0.008505824846573758,-1.0,0.39837032532462713],value:[[-0.049581974711918574,-0.050578063751651484],[-0.006604916659501108,-0.0056432278739564955],[-0.012914315522724727,-0.01290840325254932],[0.017903120576861446,0.02067176447144827],[0.0,0.0],[0.0,0.0],[0.009546198073516317,0.0015427981234126184],[0.04758107185175349,0.04338929872462965]]},
Oblivious{feature:[8,5,20],cut:[-2.8885588907278517,0.5086174607276917,0.191983218983962],value:[[-0.04876386158893164,-0.05347515575451339],[-0.004172604355851938,-0.010154104987020076],[-0.03020968093292502,-0.026926958124692892],[0.005070167548680337,0.009173358598350936],[0.0,0.0],[0.02327480348901759,0.013988405939959701],[-0.005152320765038823,-0.0004631786842156367],[0.033096363591738155,0.03864962425942155]]},
Oblivious{feature:[20,3,20],cut:[-0.0306214547716082,0.3100376738264012,-0.3954182751247516],value:[[-0.046985020836585796,-0.050988229280519964],[0.0,0.0],[0.0,0.0],[0.0,0.0],[-0.018899522053514185,-0.019256201542278736],[0.003994062537472541,0.006771856102491949],[0.0006120737183609391,-0.006403998148914152],[0.030067482035515788,0.027103506950220253]]},
Oblivious{feature:[20,20,8],cut:[0.10526580689331659,-0.27712083938030097,8.864977276141829],value:[[-0.03153059917273562,-0.03380488424354928],[0.0,0.0],[-0.007543326575381894,-0.00613979508299027],[0.009972210228839904,0.012157047483007897],[-0.0007207640118414098,-0.0017667892629196096],[0.0,0.0],[-0.0002610909744951978,-0.008650241707547413],[0.03214559543589384,0.029043985357388242]]},
Oblivious{feature:[9,20,21],cut:[-0.956052925540851,0.3582630611841495,0.8225803354611764],value:[[-0.028572873767168168,-0.029553883537776462],[-0.0050522705615461735,-0.009651104948094335],[-0.0015467925354104382,-0.0014080121950249193],[0.0012537039398468229,-0.008597171323337014],[-0.016754879310093465,-0.01270160533105491],[0.0032304471005990135,0.0044326107033277684],[0.0,0.0],[0.026217473688175605,0.02817839023928023]]},
Oblivious{feature:[14,5,20],cut:[-0.9213013440829062,0.48346407963679333,0.45407618778256276],value:[[-0.029975508482102387,-0.0327333253906706],[-0.0018963081249624464,-0.005866810812456041],[-0.01710128192075316,-0.01541432979114322],[0.004551941201602072,0.007112522905031927],[0.0,0.0],[0.010418045035381993,-0.002754109685844016],[0.0,0.0],[0.02667771701938243,0.03179810385223961]]},
Oblivious{feature:[13,5,24],cut:[2.166426683389223,0.5747571587562561,0.5455025772406504],value:[[-0.008636518018418743,-0.01088996067565538],[0.007173486665679254,0.0036176839954655837],[-0.0020562591445896002,0.00231559922763495],[0.017640478373116983,0.022149326903555987],[-0.030398018427296974,-0.03161726535210896],[0.0,0.0],[-0.011669119767604682,-0.007641569631153618],[0.0,0.0]]},
Oblivious{feature:[11,21,13],cut:[-0.3450178610590791,0.7411985148145602,7.941072412087367],value:[[-0.014595567004214145,-0.01687645536933536],[-0.009502099867960766,-0.012027591495266467],[-0.006405228790918711,-0.0037855223420659614],[0.0038011087093414286,0.004708034872596363],[0.0,0.0],[0.00420574040198434,-0.0017474791235281163],[0.0,0.0],[0.01988717843616645,0.01782255799675195]]},
Oblivious{feature:[11,3,21],cut:[-5.509196519484888,0.5065535093500063,0.6463897736943685],value:[[-0.016846693504161462,-0.01924245008243707],[-0.005407498140477515,-0.007793882784329933],[0.0,0.0],[0.0007356623588031149,-0.006105639201115629],[-0.007851915342794112,-0.005535523885037514],[0.0020556793764519143,0.002973655497148984],[0.0,0.0],[0.021405392929473337,0.01731316635433782]]},
Oblivious{feature:[11,21,20],cut:[6.8529483804336015,1.1925974142092926,0.5889153678371356],value:[[-0.005723489750346839,-0.006055673940366577],[0.0012740327799944447,0.00020734913174562126],[0.0020672372697139287,0.004447416258390245],[0.0093234196441122,0.011891578507005653],[-0.015911366725069345,-0.015224485440598866],[0.023996343910250822,0.008383770614292472],[0.015698269868068646,0.01951604614749603],[0.030439305361822107,0.03497100457022242]]},
Oblivious{feature:[20,11,21],cut:[-0.3954182751247516,8.788627723913926,1.2767842358809252],value:[[-0.012610777941911408,-0.014567851101514182],[-0.0026879783283461616,-0.0025331652137402048],[0.0,0.0],[0.008816984324339708,0.005286611401288946],[-0.014544487203564488,-0.01609194735293315],[0.004199240190533838,0.006359336907907804],[0.0,0.0],[0.014704123671489289,0.018405814995321915]]},
Oblivious{feature:[20,3,5],cut:[-0.5634161013364792,0.7168474745750426,0.5519637350394175],value:[[-0.022264264240795258,-0.025166864288698285],[-0.0022384844841966244,-0.003829589274305933],[0.0,0.0],[0.027266437668150924,0.008311371747476808],[-0.014371450841079231,-0.014418462191650966],[0.002052026972045479,0.004775731869240071],[0.0,0.0],[0.021399249963292667,0.022993458705650064]]},
Oblivious{feature:[11,5,20],cut:[-7.5889597348066475,0.4082319438457489,0.5889153678371356],value:[[-0.014783568601231782,-0.01656123045230871],[-0.004101872850618088,-0.006167685912821536],[-0.0074840226704625135,-0.006913016960370351],[0.0017372574603647982,0.0025436706363303665],[0.0,0.0],[-0.0029800335827878457,-0.008709502257390636],[0.0,0.0],[0.018050178741849256,0.0192119809804442]]},
Oblivious{feature:[27,17,5],cut:[0.6770833134651184,0.3243456482887268,0.5987520217895508],value:[[-0.00427704363169657,-0.009737754462118688],[-0.005290148145768978,-0.005334842407498628],[-0.004393275189812143,-0.0059758415032558285],[0.00920913106561202,0.009275077616520393],[0.0,0.0],[0.0,0.0],[0.0013082691754383313,0.0035453682474428706],[0.006187990117726034,0.008996301625522977]]},
Oblivious{feature:[13,20,24],cut:[10.772389682623055,1.1202101707458496,0.7006807669997215],value:[[-0.0004950241339546993,-0.0003074756471383546],[0.005662151253536344,0.007942432283290992],[-0.0025744629392602586,-0.0074450196272568174],[0.0461389397403564,0.018870749386061432],[-0.01710734957437243,-0.015909527043714837],[0.0,0.0],[0.0,0.0],[0.0,0.0]]},
Oblivious{feature:[20,24,11],cut:[-0.5634161013364792,-0.6951631647348404,3.5572236564526194],value:[[0.0,0.0],[-0.029517465507341818,-0.028647579900779565],[-0.013662770145337413,-0.015600319012825221],[-0.0014188492303737006,-0.0008358813711791931],[0.0,0.0],[0.014760813590563632,0.018101861224832354],[0.0,0.0],[0.0023233865454631297,0.001253678336602101]]},
Oblivious{feature:[21,3,5],cut:[0.5358622105763509,0.7168474745750426,0.2496889978647232],value:[[-0.016258473541068928,-0.012452636048217926],[-0.010287872254904136,-0.0065580004575182885],[-0.02016429903468178,-0.011653048345875772],[-0.013986748462817203,-0.0058001654450571165],[-0.005576194093572283,-0.007899272749576162],[0.0004464343243811474,0.0008667259654023725],[-0.0027594255154961595,-0.006592481961500771],[0.024998567029815618,0.012311327926471874]]},
Oblivious{feature:[21,27,15],cut:[0.9673967769512763,0.6770833134651184,3.7467218394462884],value:[[-0.0012270266997483391,-0.002114559637057641],[-0.0008220292218297876,-0.00037993909180735066],[-0.008852954223762142,-0.005956073435323695],[0.0020548422351209868,0.0033239706904675927],[-0.0078506125693047,-0.012294969914490814],[-0.00045073617828297993,-0.00034795697702550587],[0.0054546523348186346,0.0020364118560620955],[0.012113042619842446,0.013053244734525177]]},
Oblivious{feature:[24,5,14],cut:[0.7006807669997215,0.5519637350394175,1.7100350456971385],value:[[-0.0014410160026323802,-0.002821712692192519],[-0.017576063849180958,-0.016868251144150474],[0.001058410678430465,0.0023754331173020376],[-0.006409072805481668,-0.004985693290375562],[0.005150270461103013,0.004013294747149342],[0.0,0.0],[0.007294648470556044,0.01100108800344986],[0.0,0.0]]},
Oblivious{feature:[27,5,10],cut:[0.6770833134651184,0.4492100477218628,5.199520462292892],value:[[-0.0027920863936532034,-0.005623996863820397],[-0.004320711613189069,-0.0030434244237115124],[-0.0005133378832830128,-0.00023224615797923047],[0.0024647336179488295,0.0035704086396131252],[-0.010861524357601236,-0.0154721109545716],[0.007609497437306975,0.0010950365114020671],[-0.0019540635940196505,-0.0018513562435790332],[0.008584313446117566,0.012941517432219513]]},
Oblivious{feature:[14,24,5],cut:[-1.6137149593004814,-0.6951631647348404,0.5987520217895508],value:[[0.0,0.0],[0.005348453105247383,0.008408376647108882],[-0.006833975146411243,-0.00628213963550707],[-0.00019110961982414775,-0.0010812818964523504],[0.0,0.0],[0.011780691611838718,0.014520278309728879],[-0.000583908689530835,0.0018357877560452995],[0.0012620504427355113,0.0023971543242448704]]},
Oblivious{feature:[3,10,19],cut:[-0.5706215792894364,-0.0023228279455529167,-1.0],value:[[-0.011701939049461896,-0.00820304401802741],[0.001165610645389935,0.0009727466224828162],[0.03671072239347461,0.04200083627898913],[0.027082681253011227,0.027545823532176557],[-0.007739959224534694,-0.005189467567726341],[-0.0020046912395412764,-0.0018554507414706698],[0.0010771932526367754,0.0008708243155821824],[0.0004924038853474755,0.0003398929787364936]]},
Oblivious{feature:[24,12,3],cut:[-0.6951631647348404,0.3482377774096492,0.3100376738264012],value:[[0.0,0.0],[-0.0008498273175009454,-0.000649000379621375],[0.008470777318170033,0.0119544123851619],[0.0006810238684125793,0.0006677482261950606],[-0.03259684926302633,-0.031032711864405038],[-0.036275714280380726,-0.03390729794393056],[0.0070918164371658295,0.009507686996580635],[0.000580631418821916,-0.0003569387162512567]]},
Oblivious{feature:[5,20,15],cut:[0.3493939936161041,1.1202101707458496,3.7467218394462884],value:[[-0.0032511606011325724,-0.0032899130168635147],[-7.969556024075788e-05,4.2315843068113465e-06],[-0.013249922374780105,-0.007110199968862505],[0.005251531830919069,-0.004758407573955417],[-0.008198362335327987,-0.00781877260988704],[0.0002229576262726933,0.00152848988872022],[0.014742357557371771,0.00039601726568007465],[0.033624684142508264,0.014476986681596034]]},
Oblivious{feature:[5,27,11],cut:[0.6261164546012878,0.53125,1.3288307954714837],value:[[-0.0006045956969583809,-0.002035023543566721],[0.000556625518300952,0.0020918230765677834],[-0.0022341878739236642,-0.00011463789493631899],[-0.00126949500743293,-0.0011345299720099632],[-0.0033114486596092976,-0.0056358993229540235],[0.006254106412104767,0.007497653673349859],[0.002006768885157364,0.002541869194102555],[0.004871698467303457,0.00691024199419613]]},
Oblivious{feature:[20,11,24],cut:[-0.5634161013364792,-0.3450178610590791,0.4357167590237581],value:[[0.003365754136367188,-0.0003368492353073517],[0.0011946091874282525,0.001075703228167736],[0.015598451245406956,0.018408347837418633],[0.00015626754683500303,1.236773830287422e-05],[-0.008487009138013712,-0.009471346698979023],[-0.001825570328426491,-0.0007863371026580373],[0.041855577160902026,0.049125039129688325],[0.029036252288255918,0.032207640817326404]]},
Oblivious{feature:[21,27,11],cut:[0.5358622105763509,0.6770833134651184,11.864721298217773],value:[[-0.0007145444861487729,-0.003115174872888789],[-0.0003198666604805014,-0.0003964609412726237],[-0.010873120067873275,-0.006142407391820182],[0.00027348068162083306,0.0008076949137399312],[-0.005029314232308683,-0.007269397365800952],[-0.0028483413991833065,-0.0027054340658589325],[-0.010050225893244625,-0.00631826902680448],[0.009988493501117777,0.009727297759858245]]},
Oblivious{feature:[21,13,19],cut:[1.4675047334340903,0.37952028001730287,0.9234981037103216],value:[[-0.00024941041749094995,-9.474308911800174e-05],[-0.003915348745591274,-0.0026898217921743905],[8.03315653600164e-05,-0.0007454747464310273],[0.004580476438790288,0.005132034655551506],[-0.024801105432228132,-0.022767878755739268],[-0.031721413156294224,-0.03228291867036882],[-0.0003851144470029031,-0.00052064755658433],[0.005088037855318121,0.006752691020680245]]},
Oblivious{feature:[27,24,9],cut:[0.3177083432674408,0.5455025772406504,-0.40357172552209697],value:[[0.0027111508063137526,0.003640389590003477],[0.0014865135254129558,0.001248472143449739],[-0.002552796626644136,-0.0018887450485577503],[-0.006465705417498491,-0.005679287947480739],[0.001281417567668537,0.002346344760823965],[-0.0005404121907773673,-0.0012258604643149438],[0.0309974749019093,0.034325088327826186],[0.03349967272082614,0.03783125651839009]]},
Oblivious{feature:[5,27,20],cut:[0.3493939936161041,0.6770833134651184,0.0],value:[[-0.0010941018887913876,-0.0038844490205018657],[0.00102577751754582,0.0006531903178455187],[0.014144297631814122,0.016085285266397933],[0.009301901719235716,0.01079326374650882],[-0.010265067373915294,-0.014722051534817352],[-0.0022176594908243064,-0.0021921116917748406],[-0.005470830590837791,-0.004989187518119216],[0.002192557795784222,0.002880706266328654]]},
Oblivious{feature:[3,17,26],cut:[0.7168474745750426,0.21443428203463555,0.1458333283662796],value:[[-0.011138676475736305,-0.004144647622119003],[-0.017224539964556678,-0.005662887077924564],[-0.008054484164051785,-0.009378481056739952],[0.02065364588240866,0.0033882656323957123],[-0.0022413885253677788,-0.0005176634218021655],[0.0,0.0],[-6.981906778125515e-05,4.780995673268898e-05],[0.0019875138670478265,0.004552137012506671]]},
Oblivious{feature:[20,5,26],cut:[1.1202101707458496,0.2496889978647232,0.1458333283662796],value:[[-0.013381585553274953,-0.006984886508492796],[-0.008981072751335873,-0.0026441795170707954],[-0.008926310280676256,-0.00773955053320696],[0.0263656137675284,0.0075444390606222425],[-0.00022468753742113437,-0.0003626559255225344],[-0.0158315596223421,-0.010996489226749988],[-7.769755052361812e-05,8.918532333723396e-05],[0.008185878474117314,0.002591051708618291]]},
Oblivious{feature:[13,4,27],cut:[18.039370393752975,0.7563654823257373,0.75],value:[[-0.00045589711268641904,-0.003308171618080882],[-0.001381548291011306,-0.002370473709427303],[-0.00026462157296128734,0.00012154363847451655],[0.00021445357242828503,0.0010800569302895863],[-0.002022776321637955,-0.002485408759596065],[0.005794584619764678,0.011195348023304281],[0.002748734364642025,0.0029054762068375555],[0.007573420133522689,0.01065874283436752]]},
Oblivious{feature:[13,19,14],cut:[-9.340655951866736,-1.0,-0.07009777498073304],value:[[-0.004105498594743585,-0.0036498739990944357],[0.0027367791241739844,0.002911181581679013],[2.1242506866019226e-05,0.0008892061082250325],[-0.002115693736585499,-0.002142750476481686],[0.0,0.0],[0.023941100691268914,0.02593600362444637],[0.002398287938972659,0.004177402480704291],[-4.1410936931301576e-06,-0.00016984922642868577]]}
],
&[
Oblivious{feature:[20,14,20],cut:[0.0,-0.5465474349948077,0.3168112337589264],value:[[-0.06557918045104998,-0.07747956757360759],[-0.0165989479801957,-0.0024686867404764435],[-0.012008366481110092,-0.02145379318471981],[0.02704832554237781,0.03565967223197005],[0.0,0.0],[0.0,0.0],[0.0,0.0],[0.06284791529629773,0.075038883221565]]},
Oblivious{feature:[20,12,20],cut:[-0.04826044036218753,1.9965920975575078,0.15203493470182788],value:[[-0.053919120544847425,-0.06805999811948953],[-0.010559002672710037,-0.0014237740258969977],[-0.006412993548912076,-0.03231835269801175],[0.019083146213121807,0.013091046400274878],[0.0,0.0],[0.005328765539000286,0.021398546660528206],[0.0,0.0],[0.04734059032726895,0.05580719413781964]]},
Oblivious{feature:[11,3,20],cut:[-0.9918859584973407,0.2691963066389929,-0.15980111062526703],value:[[-0.05013267588469639,-0.06382474594138664],[-0.009242713835538333,-0.027623870486096238],[0.0,0.0],[0.001917869028697124,-0.0027901187883217302],[-0.02052540826952709,-0.015762337926744276],[0.011022520770488816,0.01673856376719497],[0.0,0.0],[0.04539404981393731,0.04837565478147146]]},
Oblivious{feature:[20,14,3],cut:[0.0,-0.926651625610315,0.3600664222584321],value:[[-0.040371495190799155,-0.0462793486981689],[-0.008105376328497128,-0.003104539857713658],[-0.008788979844960665,-0.015432542801954023],[0.013567096492719014,0.021247943832346426],[0.0,0.0],[0.0,0.0],[0.0163544671401317,0.00250808077126642],[0.0422137694688972,0.044630485306188274]]},
Oblivious{feature:[19,21,20],cut:[0.0,0.9129598681743328,-0.3723755724498859],value:[[-0.04408981612807123,-0.059949744182553534],[-0.0016280312037330628,-0.0044778229088589805],[-0.0394143810700894,-0.04241714641263099],[0.0,0.0],[-0.01931881799360425,-0.027497272809272662],[0.01376755417645571,0.006348410445045563],[-0.010032402531066874,-0.004383716513070242],[0.02332726527431666,0.030244634333390703]]},
Oblivious{feature:[20,20,11],cut:[-0.04826044036218753,0.23249502583191944,6.30991022678522],value:[[-0.023057947669808607,-0.03001946552179584],[-0.0032873702557755322,0.001089348870545],[0.0,0.0],[0.005444730007471259,0.01595252355990977],[0.003369601602726757,-0.014004296442033297],[0.01127645295133945,0.005026171445325446],[0.0,0.0],[0.02933450875500218,0.032386247935456185]]},
Oblivious{feature:[20,20,3],cut:[0.06884144217349016,-0.26414787769317627,0.4723577466263221],value:[[-0.025656577300072987,-0.034536162606552005],[0.0,0.0],[-0.00533614218101701,-0.0058809507661415975],[0.009095458457206383,0.014140287780381844],[0.0,0.0],[0.0,0.0],[0.009379072392590336,0.0013138194365537887],[0.030760163996312307,0.030311424982899984]]},
Oblivious{feature:[19,20,21],cut:[-0.370208203792572,0.41549605981661725,0.7580850854974527],value:[[-0.01859302776208389,-0.028110230532661887],[-0.0014947940346338262,-0.011084627554840971],[0.0,0.0],[0.004397722816184903,-0.004874080660912401],[-0.014040523531805037,-0.011374468142808757],[0.003881455815602375,0.005857694973482299],[0.0,0.0],[0.024423088778904183,0.03136050346498751]]},
Oblivious{feature:[24,8,5],cut:[0.4379499700780099,6.3656491976517895,0.5623775720596313],value:[[-0.004194900460790243,-0.01146238962808662],[-0.02456540443700228,-0.030725700059254152],[0.011591730054211607,0.007346055293455368],[0.0,0.0],[-0.00021040574241044043,0.006817466469683595],[-0.014926079575572723,-0.009117934460975044],[0.020007636651356752,0.026293473621826702],[0.0,0.0]]},
Oblivious{feature:[13,24,5],cut:[2.252580849574161,0.5499256860063626,0.525955080986023],value:[[-0.0049807478335426245,-0.015125948085546351],[0.005415137529716513,0.0012442761038477792],[-0.027598802030951615,-0.03454395683635838],[0.0,0.0],[-0.00329417995283555,0.001092899618791246],[0.011743621651036667,0.016667710601220607],[-0.019239454911474135,-0.017631840731240352],[0.0,0.0]]},
Oblivious{feature:[15,20,21],cut:[7.933201903127079e-07,0.41549605981661725,0.6677833810677896],value:[[-0.009185782639252578,-0.016837918258287666],[-0.004428662667021982,-0.011023962932390316],[-0.0176893302042124,-0.019852212641549766],[-0.00513367025650679,-0.011803149942276665],[-0.006092510987852169,-0.0041770792150055925],[0.0035543938981459538,0.0034398161966585636],[-0.03633359660105699,-0.046142736949924094],[0.01595314223244252,0.020071903223195686]]},
Oblivious{feature:[14,21,20],cut:[1.0560836709921178,1.1340446472167969,0.9199012660980224],value:[[-0.006048615064131852,-0.008492753567931804],[0.003617881220985326,0.00028020067143920657],[0.0005231481164819344,0.005187484661551925],[0.012824664530545883,0.01628756273495762],[-0.0055330634325695014,-0.005703700529733973],[0.029259500723332395,0.022838079114511488],[0.01566801020916368,0.020097580341113627],[0.050431916564545744,0.04915587616020023]]},
Oblivious{feature:[11,5,14],cut:[-7.337747750649086,0.5083286166191101,1.2876263856887817],value:[[-0.012196243667516017,-0.019142349550268445],[-0.00211043862605942,-0.007386201011371215],[-0.0077826779734165435,-0.005661946750456449],[0.0017335295741880948,0.004568800964159461],[0.0,0.0],[0.007616867372002154,0.00530560199989472],[0.0,0.0],[0.012119121418330318,0.013011730810281567]]},
Oblivious{feature:[24,3,5],cut:[0.5499256860063626,0.6651169297099105,0.5814828872680664],value:[[-4.788857290643266e-05,-0.002466184955171059],[-0.015483667481193423,-0.017799718738165857],[0.0209016533820377,0.013848892381376527],[0.0,0.0],[0.0017137077103511747,0.005627163626668229],[-0.006338133685368872,-0.0008381052236501437],[0.020851906697795478,0.024658635104955536],[0.0,0.0]]},
Oblivious{feature:[24,20,21],cut:[0.6945825514197347,0.5429911296184247,0.8381954904932242],value:[[-0.0017169370091637067,-0.004904970792935965],[-0.020044766804494817,-0.022698418413972462],[0.0002413525893974997,-0.0027032968512698415],[0.0,0.0],[0.00022811176383961713,0.001343335693281272],[-0.018683934643988456,-0.013749929797954986],[0.014802223270917007,0.019394395373500524],[0.0,0.0]]},
Oblivious{feature:[27,27,8],cut:[0.6770833134651184,0.3177083432674408,8.254156663968015],value:[[-0.00019657163575855364,0.0023620451362250227],[0.0,0.0],[-0.004032392819972904,-0.008160166520597449],[-0.0014976803611868388,0.0023626656999360535],[0.0056365435993117104,0.008087135462716754],[0.0,0.0],[0.0007498787570005454,-0.009507577102229797],[0.008222395042101746,0.010840394533725255]]},
Oblivious{feature:[3,21,13],cut:[-0.386055430150949,1.3815464907884598,8.852392745018006],value:[[-0.011040702558037407,-0.006997072405066951],[-0.00036689115310214586,-0.0024108471611564526],[-0.0011090089648377163,-0.0018468373862102082],[0.002370497982692602,0.006828694320045229],[0.0,0.0],[0.005160968702622666,0.004706524185721029],[0.0,0.0],[0.009868547960179786,0.014628655350890763]]},
Oblivious{feature:[20,3,5],cut:[-0.5168342390656471,0.6651169297099105,0.3455330431461334],value:[[-0.008837978530815272,-0.007237070521807962],[-0.01155847406243369,-0.010217457504607813],[0.0,0.0],[-0.0013598568147450963,-0.002992991194552523],[-0.012581608524665703,-0.01782925629486248],[0.0002981908682023675,0.0006248718764882565],[0.0,0.0],[0.017830741664368096,0.013243589118505067]]},
Oblivious{feature:[24,14,27],cut:[-0.7149768459796906,-1.2280040503006715,0.3177083432674408],value:[[0.0,0.0],[-0.0032955341230262586,-0.001144604756541055],[0.009368057217976159,0.012946678172718855],[0.0016587782687705367,0.0037788221333374195],[0.0,0.0],[-0.008587135811499237,-0.007905092016308157],[0.010761223859169078,0.01704471346072686],[0.0006061114927096507,-0.0010460142987451743]]},
Oblivious{feature:[27,27,11],cut:[0.6041666865348816,0.3177083432674408,9.960935239791871],value:[[0.00010801048894039974,0.001759862224466972],[0.0,0.0],[-0.0018459949179838214,-0.007561667774967658],[-0.0012462837753596109,0.002135889009027924],[0.004294291150817454,0.00597350588579915],[0.0,0.0],[0.00042036127998258053,-0.0074677806983724756],[0.006496706352714269,0.008667199677492]]},
Oblivious{feature:[24,11,21],cut:[0.6945825514197347,-4.461581018337837,0.5555133120371746],value:[[0.0016672096127109068,-0.003862134257998118],[-0.009660826694503764,-0.016453807304169222],[-0.00526475108418873,-0.009253739592312293],[0.018146332638797693,0.0283521290166643],[-0.0015969386663966846,0.00039112012108174544],[-0.011843058840925264,-0.009439452055511792],[0.0014573815848643867,0.0014566865935460348],[0.027280462467206987,0.03552798928893352]]},
Oblivious{feature:[3,8,5],cut:[-0.386055430150949,-4.3728723544340875,0.5439926385879517],value:[[-0.010318208640404114,-0.0076786474787903305],[0.0008577547234543085,-0.00383909570012347],[0.028231991682274096,0.042212237883094285],[0.00016362322317512224,-0.0018135504035736564],[-0.005049810369333404,-0.0014601363697648155],[0.0010177831423232582,0.0027539485154469824],[0.023046098471321733,0.029132975064556168],[0.0010926901092730265,0.0023745445896409464]]},
Oblivious{feature:[24,20,11],cut:[-0.7149768459796906,0.9199012660980224,3.732352161499171],value:[[-0.023726315336960416,-0.026521402394257945],[-0.001076159130358199,-0.0009959067266339864],[0.0,0.0],[-0.02521044361227648,-0.021553274446742078],[0.007843455996945246,0.012590445951740015],[-4.580077875523827e-05,-0.0006263168488147329],[0.013669129629733294,0.025040348739916663],[0.01315941431239611,0.010056120557592628]]},
Oblivious{feature:[27,21,25],cut:[0.6041666865348816,0.5555133120371746,0.04108792946315736],value:[[-0.0006901874227093924,-0.003707665268523029],[-0.01541001686544155,-0.0161051967620449],[-0.0011270812426606258,0.000306400300377095],[-0.0006893363098883101,0.0016979280385572245],[0.0047835718498811025,-0.004451809212847913],[-0.008274999242706669,-0.007140867151903789],[0.000482917457260832,-0.005703362762377115],[0.003254215221758646,0.006389539243040404]]},
Oblivious{feature:[21,14,20],cut:[1.4818564477792153,1.8343946319818494,-0.5168342390656471],value:[[-0.006840451552496754,-0.00988800576045407],[0.0,0.0],[0.0,0.0],[0.0,0.0],[-0.00022677328997555346,-0.000686525152261403],[0.0023304948980195526,0.0059328070665233875],[0.004933008330200307,0.008922913742637843],[0.010486754888549589,0.022864240464824666]]},
Oblivious{feature:[3,5,27],cut:[0.6651169297099105,0.3455330431461334,0.6041666865348816],value:[[0.0013874005452520764,-0.0024920251478961174],[0.0,0.0],[-0.00012718262786456084,-0.0013359095320502564],[0.002094573282066805,0.0012660431871637436],[-0.011148637766560604,-0.007285791014440889],[-0.0026443731320295047,-0.004299313122579486],[0.0002294698388680439,0.0024894734796063653],[0.013505912219772967,0.008447981765598425]]},
Oblivious{feature:[21,14,20],cut:[1.4818564477792153,1.4991420211700293,0.9199012660980224],value:[[-0.0006024979466063823,-0.0010402432700007708],[0.0012981993012003467,0.0037538110997438925],[0.0005649066878248313,0.0017081399656793746],[0.006629985916333201,0.015135398728155927],[0.0014981672558935586,0.00011368998199062671],[0.010147557117120908,0.019935549583178877],[0.01708098076429112,0.012767728473384157],[0.004104815393307465,0.005262143721654465]]},
Oblivious{feature:[24,5,26],cut:[0.6945825514197347,0.4877975285053253,0.7291666865348816],value:[[-0.0015903111510468448,0.00011251104532248426],[0.0,0.0],[0.004245893477333676,0.0053077879267133116],[0.0,0.0],[-0.0003049653992360533,-0.004694376744997506],[-0.00969912045711064,-0.010710581491966005],[0.000266181368122544,0.0008030661941171125],[-0.006165117412002018,-0.006129673964357405]]},
Oblivious{feature:[3,11,24],cut:[-0.522636114358902,-4.461581018337837,0.4379499700780099],value:[[-0.0003449262210063101,0.0027586572044439217],[0.0013173231043879271,0.0019372531369013402],[0.001820460006514012,0.002132391319366216],[0.0002308060401501543,-0.0001419752357213193],[-0.0091275015551955,-0.004018926936455776],[-0.0007631425795893299,-0.0012012235402833824],[0.022492079128928248,0.030594139295652602],[0.021358009139851974,0.026743379959577193]]},
Oblivious{feature:[5,20,13],cut:[0.3455330431461334,0.9199012660980224,4.100201207857867],value:[[-0.00195785627929928,0.0010305430055127845],[-0.0002018608000267362,-0.0002590199144969979],[-0.013599636006396663,-0.007530687843245268],[-0.020709984294403537,-0.02408863847378937],[-0.010631398999364002,-0.012425979363471428],[0.0004547513714269614,0.0006859305035449778],[-0.0031787103572769888,-0.0012113888863293334],[0.010040543063766463,0.006762247015624602]]},
Oblivious{feature:[5,20,9],cut:[0.6009374856948853,-0.04826044036218753,0.0],value:[[0.00044801923012778875,-0.00011360698719938326],[0.005232360893657521,0.008794477575746678],[-0.005235496112373067,-0.006893065758129268],[-0.002033462537148292,-0.0010377735938797276],[0.004320567703924392,-0.0006986802260200481],[0.0,0.0],[-0.00041919647346201725,-0.000946198537929356],[0.002480289573520587,0.003781294806415774]]},
Oblivious{feature:[27,14,27],cut:[0.3177083432674408,-1.470078252691489,0.53125],value:[[-0.0015013349092742284,0.0003239541360727823],[-0.003399603158905195,-0.008616159186759054],[0.0013149441668258417,0.002262561825623085],[0.00035125900807356903,-0.004683194045594872],[0.0,0.0],[-0.00654483560527763,-0.0019281501066179913],[0.0,0.0],[9.336211879596393e-05,0.00146261768915347]]},
Oblivious{feature:[24,9,3],cut:[-0.7149768459796906,0.36825599961555955,0.3600664222584321],value:[[-0.002832990183336156,-0.0034823336373380823],[-0.00025777117514704846,-9.494875054649552e-05],[0.0025561387259163525,0.008766976873880006],[0.00021130330163456228,0.0003584300125090853],[-0.02312555375948697,-0.03014912261908617],[-0.03263787266727485,-0.04031762301816245],[0.004146622610356736,0.006728119826619404],[4.71408192526966e-06,-0.0014701761364525167]]},
Oblivious{feature:[20,27,12],cut:[0.0,0.75,0.0022503041805556553],value:[[0.0007525050638427023,0.000976647467174827],[-0.0066686534078997635,-0.007069288304176274],[0.004487975249774466,0.006134543822684961],[-0.02325006988498235,-0.031375228620968525],[0.001811293834102802,-0.002014751086007009],[-0.000970037808419253,-0.0012583352533350378],[0.011844660380013888,0.02278414725251192],[0.00026240721103292793,0.0013390869516238598]]},
Oblivious{feature:[9,24,20],cut:[1.8796303689479816,0.6945825514197347,-0.04826044036218753],value:[[0.0016706083240926543,0.0016925295479921446],[0.0021205839998272758,0.0055999251167109625],[-0.004615923445061233,-0.006065399664545758],[0.0,0.0],[-0.0006761556117373677,-0.0008445314292670526],[0.00334507721539422,0.006763294029350074],[0.0010320388293995357,0.0017605049700023384],[0.0,0.0]]},
Oblivious{feature:[5,20,24],cut:[0.6214702725410461,-0.04826044036218753,0.4379499700780099],value:[[0.0032234117700554545,0.0025317290747296907],[0.006220090549410643,0.0087369646768806],[-0.0008812681609284718,-0.0013278724137254939],[0.0007054905689685082,0.0020084544495360566],[-0.0019767895673765126,-0.0019894652788202474],[0.004774671171650139,0.007745621798247161],[-0.009351092730598014,-0.008938169156333138],[-0.002970603769682988,-0.0044895290650453475]]}
]
];

impl PhysicsPath {
 fn new(c:&Challenge,net:&Net,v:&[f64],st:&State)->Self{
  let m=c.num_batteries;let h=c.num_steps;
  let mut store=st.socs.clone();let mut action=vec![0.;m];let mut row=vec![[0.;7];m*h];let mut signals=vec![[0.;3];m*h];
  let mut reaches=Vec::new();
  for r in net.pm.chunks_exact(m){reaches.push(r.iter().zip(&c.batteries).map(|(k,b)|k.abs()*b.power_discharge_mw.max(b.power_charge_mw)).sum::<f64>().max(1.));}
  for t in 0..h{
   let mut total=0.;let mut cap=0.;
   for(i,b)in c.batteries.iter().enumerate(){
    let e=store[i];let span=b.soc_max_mwh-b.soc_min_mwh;
    let lo=(e-0.08*span).max(b.soc_min_mwh);let hi=(e+0.08*span).min(b.soc_max_mwh);
    let f=|x:f64|interpolate(v,i,t+1,x,b.capacity_mwh,h);
    let mc=(f(hi)-f(lo))/(hi-lo).max(1e-7);let p=c.market.day_ahead_prices[t][b.node]+net.premium[t][b.node];
    let room=(b.soc_max_mwh-e)/(DT*b.efficiency_charge);let avail=(e-b.soc_min_mwh)*b.efficiency_discharge/DT;
    let delta=(p-mc/b.efficiency_discharge-TX).max(0.)-(mc*b.efficiency_charge-p-TX).max(0.);
    let scale=(0.12*p.abs()).clamp(2.,20.);let frac=(delta/scale).clamp(-1.,1.);
    action[i]=if frac>0.{frac*b.power_discharge_mw.min(avail)}else{frac*b.power_charge_mw.min(room)};
    row[i*h+t]=[(e-b.soc_min_mwh)/span,frac,delta/25.,mc/50.,0.,0.,0.];total+=e-b.soc_min_mwh;cap+=span;
   }
   let mut shrink=1.0f64;
   for &l in &net.possible_lines[t]{
    let r=&net.pm[l*m..(l+1)*m];let base=net.base_flow[t][l];let lim=c.network.flow_limits[l].max(1e-6);
    let change:f64=r.iter().zip(&action).map(|(a,b)|a*b).sum();let f=base+change;let ratio=f/lim;
    if ratio.abs()>1. && change.abs()>1e-8{shrink=shrink.min(((f.signum()*lim-base)/change).clamp(0.,1.));}
    let hot=(ratio.abs()-0.7).max(0.);let overload=(ratio.abs()-1.).max(0.);if hot==0.{continue}
    let sev=overload*lim/reaches[l];let base_util=base/lim;
    for(i,k)in r.iter().enumerate(){let s=&mut signals[i*h+t];let signed=k*ratio.signum();
      s[0]+=signed*hot;s[1]+=signed*sev;
      let local=signed*(ratio.abs()-base_util.abs()).max(0.)*hot.min(2.);if local.abs()>s[2].abs(){s[2]=local;}
    }
   }
   for(i,b)in c.batteries.iter().enumerate(){let k=i*h+t;row[k][4]=total/cap.max(1.);row[k][5]=shrink;row[k][6]=net.premium[t][b.node]/20.;store[i]=b.apply_action_to_soc(action[i]*shrink,store[i]);}
  }
  Self{timed:row,aligned:signals}
 }
 fn features(&self,c:&Challenge,_net:&Net,i:usize,t:usize)->[f64;30]{
  let h=c.num_steps;let b=&c.batteries[i];let at=|q:isize|(t as isize+q).clamp(0,h as isize-1)as usize;
  let a=|q:isize|self.timed[i*h+at(q)];let z=|q:isize|self.aligned[i*h+at(q)];
  let da=|q:isize|c.market.day_ahead_prices[at(q)][b.node]/50.;let r=a(0);let s=z(0);let tau=(h-t)as f64/48.;
  [1.,r[0],r[1],r[2],r[3],r[4],r[5],r[6],s[0],s[1],s[2],
   (z(-2)[0]+z(2)[0])*0.5,(z(-5)[0]+z(5)[0])*0.5,(z(-8)[0]+z(8)[0])*0.5,
   (z(-3)[1]+z(3)[1])*0.5,(z(-2)[2]+z(2)[2])*0.5,
   a(-3)[0],a(5)[0],a(-3)[1],a(3)[1],a(8)[2],da(0),da(4)-da(0),da(12)-da(0),da(24)-da(0),
   da(-6)-da(0),tau.min(1.),t as f64/h as f64,b.power_discharge_mw/(b.soc_max_mwh-b.soc_min_mwh),b.efficiency_charge*b.efficiency_discharge]
 }
 fn shadow(&self,c:&Challenge,net:&Net,final_pass:bool)->Vec<f64>{
  let h=c.num_steps;let which=usize::from(c.num_batteries>50);let target=usize::from(final_pass);let mut y=vec![0.;c.num_batteries*h];
  for(i,line)in y.chunks_exact_mut(h).enumerate(){
    for t in (0..h).step_by(2){let x=self.features(c,net,i,t);let mut v=PHYS_BIAS[which][target];
       for tree in PHYS_TREES[which]{let mut k=0;for j in 0..3{k|=usize::from(x[tree.feature[j]]>tree.cut[j])<<j;}v+=tree.value[k][target];}
       line[t]=(12.5*v).clamp(-140.,140.);
    }
    for t in (1..h).step_by(2){line[t]=if t+1<h{0.5*(line[t-1]+line[t+1])}else{line[t-1]};}
  } y
 }
}


#[derive(Clone, Copy)]
struct FlowColumns<'a> {
    segments: &'a [(usize, f64)],
    count: usize,
    width: usize,
}

impl FlowColumns<'_> {
    #[inline]
    fn at<const PACKED: bool>(self, row: &[f64], column: usize) -> f64 {
        if !PACKED { return row[column]; }
        if column >= self.count { return row[self.width + column - self.count]; }
        let (battery, direction) = self.segments[column];
        direction * row[battery]
    }

    #[inline]
    fn width(self, active_columns: usize) -> usize {
        self.width + active_columns - self.count
    }
}

#[inline]
fn ratio_order(x: &(f64, f64, usize), y: &(f64, f64, usize)) -> std::cmp::Ordering {
    x.0.total_cmp(&y.0).then(y.1.total_cmp(&x.1)).then(x.2.cmp(&y.2))
}

// The long-step test usually crosses the inflow deficit well before the last
// breakpoint. Partition just enough to expose the first eight in exact order.
// If those all flip, finish the remaining ordered scan as in the parent solver.
fn first_entering<const PREFIX: bool>(
    candidates: &mut [(f64, f64, usize)], bounds: &[f64], worst: f64, flips: &mut Vec<usize>,
) -> usize {
    let mut slope = worst;
    let len = candidates.len();
    let split = if PREFIX && len > 16 {
        candidates.select_nth_unstable_by(8, ratio_order);
        8
    } else { len };
    let (front, back) = candidates.split_at_mut(split);
    flips.clear();
    for part in [front, back] {
        part.sort_unstable_by(ratio_order);
        for &(_, a, j) in part.iter() {
            let bound = bounds[j];
            if bound.is_finite() && slope - a * bound > 1e-9 {
                slope -= a * bound;
                flips.push(j);
            } else {
                return j;
            }
        }
    }
    flips.pop().unwrap()
}

#[derive(Clone, Copy, Default)]
struct FlowAnchor {
    pass: u64,
    expires: f64,
}

// A newly evaluated flow gives a margin. Future dispatch changes cannot consume
// that margin faster than the largest PTDF magnitude times total L1 movement.
struct FlowTracker {
    inverse: Vec<f64>,
    allowance: Vec<f64>,
    anchors: Vec<FlowAnchor>,
    previous: Vec<f64>,
    pass: u64,
    can_track: bool,
    started: bool,
    action_limit: f64,
    travel_limit: f64,
    movement: f64,
}

impl FlowTracker {
    fn new(ptdf: &[f64], batteries: usize, limits: &[f64], rated_power: f64) -> Self {
        let action_limit = rated_power + 1.0;
        let travel_limit = 400.0 * action_limit;
        let mut inverse = Vec::with_capacity(limits.len());
        let mut allowance = Vec::with_capacity(limits.len());
        for (row, &limit) in ptdf.chunks_exact(batteries).zip(limits) {
            let coefficient = row.iter().map(|x| x.abs()).fold(1e-15, f64::max);
            inverse.push(1.0 / coefficient);
            // Bound roundoff in every L1 movement, its cumulative sum over at
            // most 200 rounds, and both original battery-order projections.
            let scale = 1.0 + limit.abs() + coefficient * (action_limit + travel_limit);
            allowance.push(2048.0 * f64::EPSILON * scale + 1e-9);
        }
        Self {
            inverse, allowance, anchors: vec![FlowAnchor::default(); limits.len()],
            previous: vec![0.0; batteries], pass: 0, can_track: false, started: false,
            action_limit, travel_limit, movement: 0.0,
        }
    }

    fn start(&mut self) {
        self.pass += 1;
        self.started = false;
        self.can_track = false;
        self.movement = 0.0;
    }

    fn advance(&mut self, action: &[f64]) {
        if self.started {
            if !self.can_track { return; }
            self.movement += action.iter().zip(&self.previous).map(|(&a, &b)| (a - b).abs()).sum::<f64>();
            self.can_track = self.movement < self.travel_limit;
        } else {
            let initial = action.iter().map(|x| x.abs()).sum::<f64>();
            self.can_track = initial < self.action_limit;
            self.started = true;
        }
        self.previous.copy_from_slice(action);
    }

    fn excludes_violation(&self, line: usize) -> bool {
        let anchor = self.anchors[line];
        self.can_track && anchor.pass == self.pass && self.movement < anchor.expires
    }

    fn record(&mut self, line: usize, flow: f64, limit: f64) {
        if !self.can_track { return; }
        let distance = limit - flow.abs() - self.allowance[line];
        let extra = if distance > 0.0 { (distance * self.inverse[line]).min(self.travel_limit) } else { 0.0 };
        self.anchors[line] = FlowAnchor { pass: self.pass, expires: self.movement + extra };
    }
}


type EstateWeights=[f64;16];
struct Estate<'a>{
    weights:&'a EstateWeights,
    residual:f64,
    inventory:f64,
}
impl<'a> Estate<'a>{
    fn new(c:&Challenge,s:&State,weights:&'a EstateWeights)->Self{
        let t=s.time_step;
        let mut common=0.0;let mut cap=0.0;let mut soc=0.0;
        for (i,b) in c.batteries.iter().enumerate(){
            // Winsorize node jumps to estimate the common component using only current quotes.
            common+=(s.rt_prices[b.node]-c.market.day_ahead_prices[t][b.node]).clamp(-25.0,25.0)*b.capacity_mwh;
            cap+=b.capacity_mwh;soc+=s.socs[i]-b.soc_min_mwh;
        }
        Self{weights,residual:common/cap,inventory:(soc/(0.8*cap)-0.5)*2.0}
    }
    fn bid(&self,c:&Challenge,s:&State,i:usize,net:&Net)->[f64;2]{
        let b=&c.batteries[i];let t=s.time_step;let nod=b.node;let h=c.num_steps;
        let da=|lead:usize|c.market.day_ahead_prices[(t+lead).min(h-1)][nod];
        let price=da(0);let scale=(price.abs()*0.22).clamp(4.0,23.0);
        let local=((s.rt_prices[nod]-price-self.residual)/scale).clamp(-2.5,3.0);
        let common=(self.residual/scale).clamp(-2.5,2.5);
        let e=((s.socs[i]-b.soc_min_mwh)/(b.soc_max_mwh-b.soc_min_mwh)-0.5)*2.0;
        let short=((da(6)-price)/scale).clamp(-2.0,2.0);
        let long=((da(24)-price)/scale).clamp(-2.0,2.0);
        let tail=(1.0-(h-t)as f64/48.0).max(0.0);let premium=net.premium[t][nod]/8.0;
        let w=self.weights;
        // The first coefficient moves charging and selling thresholds together.
        // A separate spread adjustment controls turnover at high/low inventory and local jumps.
        let shift=w[0]+w[1]*e+w[2]*self.inventory+w[3]*short+w[4]*long+w[5]*local+w[6]*common+
            w[7]*tail+w[8]*tail*e+w[9]*premium+w[10]*local.max(0.0)*e+w[11]*long*e;
        let spread=w[12]+w[13]*e.abs()+w[14]*local.abs()+w[15]*premium;
        [shift.clamp(-22.0,22.0),spread.clamp(-10.0,10.0)]
    }
}


// All adjacent columns of one battery and direction have identical tableau coefficients.
// Keep each original reduced cost and subtraction, including its floating-point order.
fn gain_group_ends(owners: &[(usize, f64)]) -> Vec<usize> {
    let mut ends = Vec::with_capacity(owners.last().map_or(0, |&(i, _)| 2 * (i + 1)));
    for (i, pair) in owners.windows(2).enumerate() {
        if pair[0] != pair[1] { ends.push(i + 1); }
    }
    if !owners.is_empty() { ends.push(owners.len()); }
    ends
}

fn update_grouped_gains(
    gains: &mut [f64], row: &[f64], columns: FlowColumns<'_>, ends: &[usize], pivot_gain: f64,
) {
    let mut start = 0;
    for &end in ends {
        let (battery, direction) = columns.segments[start];
        let offset = pivot_gain * (direction * row[battery]);
        for gain in &mut gains[start..end] { *gain -= offset; }
        start = end;
    }
    for (gain, &coefficient) in gains[columns.count..].iter_mut().zip(&row[columns.width..]) {
        *gain -= pivot_gain * coefficient;
    }
}

// Floyd heapification exposes the same total order as the bounded simplex's
// ratio sort, with work linear in the number of bids before the first pop.
type RatioBid = (f64, f64, usize);

fn sift_ratio_min(bids: &mut [RatioBid], mut root: usize) {
    let item = bids[root];
    loop {
        let left = root * 2 + 1;
        if left >= bids.len() { break; }
        let right = left + 1;
        let child = if right < bids.len() && ratio_order(&bids[right], &bids[left]).is_lt() { right } else { left };
        if !ratio_order(&bids[child], &item).is_lt() { break; }
        bids[root] = bids[child];
        root = child;
    }
    bids[root] = item;
}

fn heap_entering(mut bids: &mut [RatioBid], bounds: &[f64], mut slope: f64, flips: &mut Vec<usize>) -> usize {
    for i in (0..bids.len() / 2).rev() { sift_ratio_min(bids, i); }
    flips.clear();
    while !bids.is_empty() {
        let (_, coefficient, column) = bids[0];
        let bound = bounds[column];
        if !(bound.is_finite() && slope - coefficient * bound > 1e-9) { return column; }
        slope -= coefficient * bound;
        flips.push(column);
        let (last, tail) = bids.split_last_mut().unwrap();
        if tail.is_empty() { break; }
        tail[0] = *last;
        sift_ratio_min(tail, 0);
        bids = tail;
    }
    flips.pop().unwrap()
}


// Incremental projections only screen clear sides. Every side that can still
// enter the LP is evaluated with the original battery-order dot product.
struct SparseProjection<'a> {
    envelope: &'a [f64],
    estimated: Vec<f64>,
    previous: Vec<f64>,
    changes: Vec<(usize, f64)>,
    passes: usize,
    sparse: bool,
    finite_bounds: bool,
    max_power: f64,
    tolerance_factor: f64,
}

impl<'a> SparseProjection<'a> {
    fn new(envelope: &'a [f64], previous: usize, max_power: f64) -> Self {
        Self { envelope, estimated: vec![0.0; envelope.len()], previous: vec![0.0; previous],
               changes: Vec::with_capacity(previous), passes: 0, sparse: false,
               finite_bounds: true, max_power,
               tolerance_factor: 128.0 * f64::EPSILON * (previous + 4) as f64 }
    }

    fn update(&mut self, action: &[f64]) {
        self.changes.clear();
        self.finite_bounds &= action.iter().all(|&value| value.abs() <= self.max_power);
        for (i, (&a, b)) in action.iter().zip(&mut self.previous).enumerate() {
            if a != *b { self.changes.push((i, a - *b)); }
            *b = a;
        }
        self.sparse = self.finite_bounds && self.passes > 0 && self.changes.len() <= action.len() / 3;
        self.passes += 1;
    }

    fn excludes(&mut self, line: usize, row: &[f64], base: f64, limit: f64, added: [bool; 2]) -> bool {
        if !self.sparse { return false; }
        let mut flow = self.estimated[line];
        for &(i, movement) in &self.changes { flow += row[i] * movement; }
        self.estimated[line] = flow;
        // A_i and actions remain bounded. The absolute terms in each change
        // projection sum to at most 2 * envelope. Cover the initial dot,
        // subtraction of actions, and all subsequent multiply/add roundoff.
        let roundoff = self.passes as f64 * self.tolerance_factor;
        let error = roundoff * (1.0 + base.abs() + 4.0 * self.envelope[line]);
        let peak = limit + 1e-9;
        error.is_finite() && (added[0] || flow < peak - error) && (added[1] || -flow < peak - error)
    }

    fn record(&mut self, line: usize, flow: f64) { self.estimated[line] = flow; }
}

#[derive(Default)]
struct Bids {
    objective: Vec<f64>,
    capacities: Vec<f64>,
    owners: Vec<(usize, f64)>,
}

struct Net {
    bids: Option<std::cell::RefCell<Bids>>,
    modeled_nodes: Vec<usize>,
    forecast_paths: std::cell::RefCell<Vec<ForecastPath>>,
    shadow_scale:f64,
    shrink:[f64;7],
    pool_pilot_values:bool,
    soc_grid: Vec<[f64; S]>,
    soc_grid_coordinates: Vec<[(usize, f64); S]>,
    law_mode: u8,
    pareto_gaussian: Option<ParetoGaussian>,
    groups: Vec<usize>,
    flow_profile: u8,
    exact_lp: u8,
    projection_envelope: Vec<f64>,
    projection_max_power: f64,
    flow_tracker: Option<std::cell::RefCell<FlowTracker>>,
    stock_plan: Option<StockPlan>,
    reservation_inputs: Vec<[f64; 7]>,
    shadow_response: std::cell::RefCell<Vec<f64>>,
    conditional_line_shadow: std::cell::RefCell<Vec<f64>>,
    cut_projection: std::cell::RefCell<Vec<f64>>,
    cut_inventory: std::cell::RefCell<Option<CutInventory>>,
    pair_inventory: std::cell::RefCell<Option<PairInventory>>,
    pm: Vec<f64>,
    base_flow: Vec<Vec<f64>>,
    possible_lines: Vec<Vec<usize>>,
    can_screen_exact_check: bool,
    coupled_strict_screen: Vec<bool>,
    premium: Vec<Vec<f64>>,

}

impl Net {
    fn new(ch: &Challenge) -> Self {
        let m = ch.batteries.len();
        let lcount = ch.network.flow_limits.len();
        let mut pm = vec![0.0; lcount * m];
        for l in 0..lcount {
            for (i, b) in ch.batteries.iter().enumerate() { pm[l * m + i] = ch.network.ptdf[l][b.node]; }
        }
        // Each exogenous injection is public and independent of the forecast policy.
        let base_flow: Vec<_> = if super::super::tile_mode()==0{
            ch.exogenous_injections.iter().map(|x|ch.network.compute_flows(x)).collect()
        }else{(*super::super::grid_inputs::all(ch)).clone()};
        let span: Vec<f64> = pm.chunks_exact(m).map(|row| {
            row.iter().zip(&ch.batteries).map(|(coeff, b)| {
                coeff.abs() * b.power_charge_mw.max(b.power_discharge_mw)
            }).sum()
        }).collect();
        let possible_lines = base_flow.iter().map(|base| {
            (0..lcount).filter(|&l| base[l].abs() + span[l] >= ch.network.flow_limits[l] - 1e-6).collect()
        }).collect();
        // Fixed check uses the original node-order dot product. A screened line
        // must clear the nameplate envelope by more than its roundoff budget.
        let nodes = ch.network.num_nodes;
        let slack = ch.network.slack_bus;
        let peak_ptdf = ch.network.ptdf.iter().flatten().try_fold(0.0f64, |peak, &value| {
            value.is_finite().then_some(peak.max(value.abs()))
        });
        let peak_base = ch.exogenous_injections.iter()
            .map(|row| row.iter().map(|x| x.abs()).sum::<f64>())
            .try_fold(0.0f64, |peak, value| value.is_finite().then_some(peak.max(value)));
        let total_power: f64 = ch.batteries.iter().map(|b| b.power_charge_mw.max(b.power_discharge_mw)).sum();
        let can_screen_exact_check = peak_ptdf.zip(peak_base).is_some_and(|(coefficient, injections)| {
            let operation_budget = 16.0 * f64::EPSILON * (nodes + m + 4) as f64;
            operation_budget * (1.0 + coefficient) * (1.0 + injections + total_power) < 1e-6
        }) && ch.network.ptdf.iter().all(|row| row[slack] == 0.0);
        let coupled_strict_screen = if (m, ch.num_steps) == (40, 192) && can_screen_exact_check {
            base_flow.iter().map(|base| {
                base.iter().zip(&span).zip(&ch.network.flow_limits).all(|((&flow, &span), &limit)| {
                    let bound = flow.abs() + span;
                    bound.is_finite() && limit.is_finite()
                        && (bound >= limit - 1e-6 || bound <= limit - 2e-6)
                })
            }).collect()
        } else {
            Vec::new()
        };
        // The public market adds a half-normal premium at nodes incident to
        // at least one congested line. Its indicator uses the previous step.
        let mut premium = vec![vec![0.0; ch.network.num_nodes]; ch.num_steps];
        if MODE.with(|mode| mode.get() & 32 != 0) {
            for t in 1..ch.num_steps {
                let row = &mut premium[t];
                row.fill(1.0);
                for (l, &(a,b)) in ch.network.lines.iter().enumerate() {
                    let ratio = base_flow[t-1][l].abs() /
                        (ch.network.congestion_threshold * ch.network.flow_limits[l]);
                    let clear = 1.0 - ratio.powi(10).min(1.0);
                    row[a] *= clear;
                    row[b] *= clear;
                }
                for p in row {
                    *p = (1.0 - *p) * (0.5 * std::f64::consts::FRAC_2_PI.sqrt())
                        * tig_challenges::energy_arbitrage::constants::GAMMA_PRICE;
                }
            }
        }
        let reservation_inputs = if MODE.with(|m| m.get()) & LEARNED_RESERVATION != 0 {
            (0..ch.num_steps).flat_map(|t| ch.batteries.iter().map(move |b| super::super::cycle_price::forecast(ch, t, b.node))).collect()
        } else { Vec::new() };
        let soc_grid: Vec<[f64; S]> = if super::super::tile_mode() >= 2 || matches!(track_size(ch), 40 | 60) {
            ch.batteries.iter().map(|battery| {
                let low = battery.capacity_mwh * 0.10;
                let high = battery.capacity_mwh * 0.90;
                std::array::from_fn(|k| low + (high - low) * k as f64 / (S - 1) as f64)
            }).collect()
        } else {
            Vec::new()
        };
        let soc_grid_coordinates = soc_grid.iter().zip(&ch.batteries).map(|(knots, battery)| {
            knots.map(|soc| stock_coordinate(soc, battery.capacity_mwh))
        }).collect();
        let flow_profile = if (31..=80).contains(&track_size(ch)) { super::super::flow_tableau_mode() } else { 0 };
        let flow_tracker = (flow_profile & 16 != 0).then(|| std::cell::RefCell::new(FlowTracker::new(&pm, m, &ch.network.flow_limits, total_power)));
        let law_mode = if (31..=80).contains(&track_size(ch)) { super::super::continuous_market_mode() } else { 0 };
        let p = &ch.market.params;
        let pareto_gaussian = ((law_mode != 0 || forecast_variant(ch) == 1) && p.tail_index > 1.0)
            .then(|| ParetoGaussian::new(p.volatility, p.tail_index));
        let (projection_envelope, projection_max_power) = if flow_tracker.is_none()
            && (31..=80).contains(&track_size(ch)) && super::super::sparse_projection_on() {
            let bound = ch.batteries.iter().map(|battery| {
                battery.power_charge_mw.max(battery.power_discharge_mw)
            }).fold(0.0f64, f64::max) + 1e-6;
            let envelope = pm.chunks_exact(m).map(|row| row.iter().map(|v| v.abs() * bound).sum()).collect();
            (envelope, bound)
        } else { (Vec::new(), 0.0) };
        Net {
            forecast_paths: Default::default(),
            bids: super::super::effort::REUSE.with(|v| v.get().then(std::cell::RefCell::default)),
            shadow_scale:super::super::SHADOW_SCALE.with(|v|v.get()),
            shrink:super::super::SHADOW_PROFILE.with(|v|v.get()),
            pool_pilot_values:super::super::PILOT_VALUE_POOL.with(|v|v.get()),
            law_mode,
            pareto_gaussian,
            soc_grid, soc_grid_coordinates,
            groups: if track_size(ch) == 60 && super::super::group_model_mode() != 0 { grid_groups(ch,&pm) } else {Vec::new()},
            flow_profile,
            exact_lp: if (31..=80).contains(&track_size(ch)) { super::super::exact_lp_mode() } else { 0 },
            flow_tracker,
            projection_envelope, projection_max_power,
            stock_plan: (track_size(ch) == 60 && super::super::stock_policy_mode() > 0).then(|| StockPlan::make(ch)),
            reservation_inputs, pm, base_flow, possible_lines, can_screen_exact_check, coupled_strict_screen, premium,
            modeled_nodes: {
                let mut nodes=ch.batteries.iter().map(|b|b.node).collect::<Vec<_>>();
                nodes.sort_unstable();nodes.dedup();nodes
            },
            shadow_response: Default::default(),
            conditional_line_shadow: Default::default(),
            cut_projection: Default::default(),
            cut_inventory: Default::default(),
            pair_inventory: Default::default(),
        }
    }

    fn matches_exogenous(ch: &Challenge, state: &State) -> bool {
        let expected = &ch.exogenous_injections[state.time_step];
        expected.len() == state.exogenous_injections.len()
            && expected.iter().zip(&state.exogenous_injections)
                .all(|(a, b)| a.to_bits() == b.to_bits())
    }

    fn exogenous_flow<'a>(&'a self, ch: &Challenge, state: &State) -> std::borrow::Cow<'a, [f64]> {
        if Self::matches_exogenous(ch, state) {
            std::borrow::Cow::Borrowed(&self.base_flow[state.time_step])
        } else {
            std::borrow::Cow::Owned(ch.network.compute_flows(&state.exogenous_injections))
        }
    }
}

/// Exact step LP: per-battery segment variables over V's SOC grid (degradation,
/// <= ~$1, dropped), |line flow| <= limit. Returns the LP action, or None when
/// the zero action is already infeasible.
fn lp_step(ch: &Challenge, st: &State, values: &[f64], net: &Net, live_shadow: Option<&mut Vec<f64>>) -> Option<Vec<f64>> {
    let hint = DECISION_HINTS.with(|d| d.borrow().get(st.time_step).cloned().unwrap_or_default());
    let stride = live_grid_stride(ch, MODE.with(|m| m.get()));
    let (action, pi, _) = lp_step_duals(ch, st, values, net, stride, &hint, true, None)?;
    if let Some(shadow) = live_shadow { *shadow = pi; }
    Some(action)
}

fn live_grid_stride(ch: &Challenge, mode: usize) -> usize {
    if mode & FINE_ROWS != 0 { 1 }
    else if track_size(ch) >= 60 { CAP_MAIN_STRIDE }
    else if mode & 4 != 0 { 2 }
    else { MAIN_GRID_STRIDE }
}

thread_local! {
    // Positive-dual line sides per step from the last congestion rollout: seeds the
    // decision LP at the same step (valid rows, so the optimum is unchanged).
    static DECISION_HINTS: std::cell::RefCell<Vec<Vec<(usize, usize)>>> = std::cell::RefCell::new(Vec::new());
}

// Compare observed RT minus DA with the median battery-node residual. The median
// removes broad market movement and keeps a single local jump from moving the fleet.
fn battery_residual_center(ch: &Challenge, st: &State) -> f64 {
    let da = &ch.market.day_ahead_prices[st.time_step];
    let mut residuals = [0.0; 80];
    let values = &mut residuals[..ch.batteries.len()];
    for (value, battery) in values.iter_mut().zip(&ch.batteries) {
        *value = st.rt_prices[battery.node] - da[battery.node];
    }
    let mid = values.len() / 2;
    let (below, median, _) = values.select_nth_unstable_by(mid, f64::total_cmp);
    if ch.batteries.len() % 2 == 0 {
        let lower = below.iter().copied().max_by(f64::total_cmp).unwrap_or(*median);
        0.5 * (lower + *median)
    } else {
        *median
    }
}

fn spread_bid_adjustment(mode: u8, relative: f64, soc: f64, availability: f64, dir: f64) -> f64 {
    let spread = relative * dir;
    let inventory = 1.0 - soc.clamp(0.0, 1.0);
    let available = availability.clamp(0.0, 1.0);
    match mode {
        // Conservative premium-sale priority. Give less weight to a nearly empty
        // battery if it cannot deliver a material portion of one interval.
        1 if dir > 0.0 => (0.23 * (spread - 3.0).max(0.0)).min(4.0)
            * (0.35 + 0.65 * inventory) * (0.3 + 0.7 * available),
        // Match cheap-node purchases mainly while rebuilding low inventory.
        2 => {
            let strength = if dir > 0.0 { 0.31 } else { 0.13 };
            (strength * (spread - 3.0).max(0.0)).min(5.0)
                * (0.25 + 0.75 * inventory) * (0.3 + 0.7 * available)
        }
        // A signed adjustment changes the ranking without paying every
        // responsive dispatch a blanket subsidy.
        3 => 0.25 * spread.clamp(-14.0, 14.0)
            * (0.45 + 0.55 * inventory) * (0.4 + 0.6 * available),
        _ => 0.0,
    }
}

/// lp_step plus each battery's congestion price: sum over generated line sides of
/// dual x signed PTDF ($ per MW of injection this step).
/// `hint`: line sides (line, side 0 = +, 1 = -) to add before generation starts; valid
/// rows, so the optimum is unchanged. Also returns the sides with a positive dual.
fn lp_step_duals(ch: &Challenge, st: &State, values: &[f64], net: &Net, stride: usize, hint: &[(usize, usize)], live: bool, line_response: Option<&mut [f64]>)
    -> Option<(Vec<f64>, Vec<f64>, Vec<(usize, usize)>)> {
    lp_step_shifted(ch, st, values, net, stride, hint, live, line_response, None)
}

fn lp_step_shifted(ch: &Challenge, st: &State, values: &[f64], net: &Net, stride: usize, hint: &[(usize, usize)], live: bool, line_response: Option<&mut [f64]>, value_shift: Option<&[f64]>)
    -> Option<(Vec<f64>, Vec<f64>, Vec<(usize, usize)>)> {
    let m = ch.batteries.len();
    let t = st.time_step;
    let h = ch.num_steps;
    let lcount = ch.network.flow_limits.len();
    let base = &net.base_flow[t];
    let dense = track_size(ch) == 60;
    let direct_forecast = !live && value_shift.is_none() && (track_size(ch) == 40 || dense) && net.soc_grid.len() == m;
    let reserve = if direct_forecast { 3 * m } else if dense { 6 * m } else { 0 };
    let mut local = Bids::default();
    let mut cached = net.bids.as_ref().and_then(|v| v.try_borrow_mut().ok());
    let Bids { objective: c, capacities: ub, owners: owner } = cached.as_deref_mut().unwrap_or(&mut local);
    c.clear();
    ub.clear();
    owner.clear();
    c.reserve(reserve);
    ub.reserve(reserve);
    owner.reserve(reserve);
    // F1: common correction delta = aggregate marginal value at the fleet SOC minus
    // the capacity-weighted mean of the batteries' own marginal values.
    let delta = AGG.with(|a| a.borrow().as_ref().map(|(av, alo, ahi)| {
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
        FLEET_CORRECTION * (lam - num / capsum)
    })).unwrap_or(0.0);
    // Reused buffers: grid points ascending, then s0 -> grid points -> send with V cached.
    let dispatch_mode=MODE.with(|m| m.get());
    let report_duals = !live || dispatch_mode & OBSERVED_SHADOW_BIAS != 0;
    let cuts = net.cut_inventory.borrow();
    let cut_decision = if live && dispatch_mode & CUT_MEASURE_ONLY == 0 {
        cuts.as_ref().map(|model| model.decision(ch, st, &net.cut_projection.borrow(), values, dispatch_mode))
    } else { None };
    // A common price move shifts all batteries together. An optional nodal
    // response emphasizes relative opportunities when transfer is scarce.
    let learned = live && !net.reservation_inputs.is_empty();
    let expert_mix = if live { super::super::expert_value::blend() } else {0.0};
    let market_move = if learned || expert_mix>0.0 {
        ch.batteries.iter().map(|b| st.rt_prices[b.node]-ch.market.day_ahead_prices[t][b.node]).sum::<f64>()/m as f64
    } else { 0.0 };
    let common=if live && dispatch_mode & NODE_RELATIVE != 0 {
        ch.batteries.iter().map(|b| st.rt_prices[b.node]-ch.market.day_ahead_prices[t][b.node]-net.premium[t][b.node]).sum::<f64>()/m as f64
    } else {0.0};
    let spread_mode = if live && (31..=80).contains(&track_size(ch)) {
        super::super::spot_response_mode()
    } else {
        0
    };
    let spread_center = if spread_mode != 0 { battery_residual_center(ch, st) } else { 0.0 };
    let offer = (live && track_size(ch) == 60 && super::super::demo_offer_mode() > 0).then(|| OfferState::new(ch, st));
    let estate=(live && super::super::BID_SEARCH.with(|v|v.get())).then(||Estate::new(ch,st,&super::super::ECONOMIC_BIDS));
    let inventory = if live { net.stock_plan.as_ref().map(|plan| (plan, plan.pressure(ch, st, super::super::stock_policy_mode()))) } else { None };
    let reservation_curve=if live && t+1<h {super::super::BID_CURVE87.with(|v|v.get())}else{[0.;8]};
    let calibrate_curve=reservation_curve.iter().any(|&b|b!=0.);
    let fitted=if live && t+2<h {super::super::INVENTORY_VALUE83.with(|v| v.get())}else{[0.;18]};
    let nonlinear=if live && t+2<h{super::super::NONLINEAR_STOCK.with(|v|v.get())}else{0};
    let fitted_fleet=if fitted[16]!=0.||nonlinear!=0{fleet_stock(ch,st)}else{0.};
    let cash_mode = if live && t+6<h { super::super::CASH_POLICY.with(|v| v.get()) } else { 0 };
    if cash_mode != 0 { update_cash_window(ch, st, net, values, cash_mode); }
    let group_shift = if live && !net.groups.is_empty() { Some(GroupData::new(ch,st,net,values).predict()) } else {None};
    let individual_bias = |i: usize| {
        let b = &ch.batteries[i];
        let cap = b.capacity_mwh;
        let s0 = st.socs[i];
        let v = |x: f64| interpolate(values, i, t + 1, x, cap, h);
        let delta = if learned {
            let soc = ((s0-b.soc_min_mwh)/(b.soc_max_mwh-b.soc_min_mwh)).clamp(0.0,1.0);
            let threshold=super::super::cycle_price::threshold(&net.reservation_inputs[t*m+i],soc,market_move,ch.market.day_ahead_prices[t][b.node],m);
            let low=(s0-0.015*cap).max(b.soc_min_mwh);
            let high=(s0+0.015*cap).min(b.soc_max_mwh);
            let slope=(v(high)-v(low))/(high-low).max(1e-6);
            let mix=if dispatch_mode & HEAVY_RESERVATION != 0 { 0.75 } else { 0.35 };
            delta+mix*(threshold-slope-delta).clamp(-65.0,65.0)
        } else { delta };
        if expert_mix>0.0 && expert_mix<=1.0 {
            let low=(s0-0.02*cap).max(b.soc_min_mwh);
            let high=(s0+0.02*cap).min(b.soc_max_mwh);
            let marginal=(v(high)-v(low))/(high-low).max(1e-8);
            let predicted=super::super::expert_value::reservation(ch,st,i,market_move);
            delta+expert_mix*(predicted-marginal-delta).clamp(-20.0,20.0)
        } else {delta}
    };
    let pair_shift = if live && expert_mix <= 1.0 {
        net.pair_inventory.borrow().as_ref().map(|pairs| {
            pairs.shift(ch, st, |i| {
                let b = &ch.batteries[i];
                let s0 = st.socs[i];
                let width = 0.02 * b.capacity_mwh;
                let low = (s0 - width).max(b.soc_min_mwh);
                let high = (s0 + width).min(b.soc_max_mwh);
                let v = |x| interpolate(values, i, t + 1, x, b.capacity_mwh, h);
                let cut = cut_decision.as_ref().map_or(0.0, |cut| {
                    cut.extra_value(i, s0, low, high)
                });
                (v(high) - v(low) + cut) / (high - low).max(1e-8)
                    + individual_bias(i) + value_shift.map_or(0.0, |shift| shift[i])
            })
        })
    } else { None };
    let mut grid: Vec<f64> = Vec::with_capacity(if direct_forecast { 0 } else { S });
    let scratch = if direct_forecast { 0 } else { S + 2 };
    let mut pts: Vec<f64> = Vec::with_capacity(scratch);
    let mut vs: Vec<f64> = Vec::with_capacity(scratch);
    for (i, b) in ch.batteries.iter().enumerate() {
        let cap = b.capacity_mwh;
        let (lo, hi) = st.action_bounds[i];
        let s0 = st.socs[i];
        let observed=st.rt_prices[b.node];
        let p=if live && dispatch_mode & SPOT_RESPONSE != 0 {
            let da=ch.market.day_ahead_prices[t][b.node];
            let p=&ch.market.params;
            let jump=p.jump_probability*p.tail_index/(p.tail_index-1.0).max(0.01);
            let expected=da*(1.0+jump)+net.premium[t][b.node];
            let surprise=observed-expected-common;
            let strength=if dispatch_mode & STRONG_RESPONSE != 0 {0.7} else {0.25};
            let reserve=if dispatch_mode & INVENTORY_RESERVE != 0 {
                let inventory=(s0-b.soc_min_mwh)/(b.soc_max_mwh-b.soc_min_mwh);
                (2.0*inventory-1.0)*da*p.volatility*0.65
            } else {0.0};
            observed+strength*surprise+reserve
        } else {observed};
        let (gl, gh) = (cap * 0.10, cap * 0.90);
        if net.soc_grid.is_empty(){
            grid.clear();
            grid.extend((0..S).step_by(stride).map(|k| gl + (gh-gl)*k as f64/(S-1) as f64));
        }
        let start = value_idx(i, t + 1, 0, h);
        let continuation = &values[start..start + S];
        let evaluate = |(j, z): (usize, f64)| {
            continuation[j] * (1.0 - z) + continuation[j + 1] * z
        };
        let current_coord = stock_coordinate(s0, cap);
        let current_value = evaluate(current_coord);
        let knot_range = |knots: &[f64], send: f64, end_cell: usize| {
            let (low, high) = if s0 <= send {
                ((s0, current_coord.0), (send, end_cell))
            } else {
                ((send, end_cell), (s0, current_coord.0))
            };
            let first = stock_boundary(knots, low.0, low.1, true).div_ceil(stride) * stride;
            let last = stock_boundary(knots, high.0, high.1, false);
            (first..last).step_by(stride)
        };
        if direct_forecast {
            let knots = &net.soc_grid[i];
            let coordinates = &net.soc_grid_coordinates[i];
            let bias = 0.0 + delta + 0.0;
            for (dir, amax) in [(1.0_f64, hi.max(0.0)), (-1.0_f64, (-lo).max(0.0))] {
                if amax <= 1e-9 { continue; }
                let send = next_soc(s0, dir * amax, b.efficiency_charge, b.efficiency_discharge);
                let end = stock_coordinate(send, cap);
                let mut prev = (s0, current_value);
                let mut emit = |soc: f64, value: f64| {
                    let change = soc - prev.0;
                    let ds = change.abs();
                    if ds >= 1e-12 {
                        let mw = if dir > 0.0 { ds * b.efficiency_discharge / DT } else { ds / (DT * b.efficiency_charge) };
                        let carry = value - prev.1 + bias * change;
                        c.push(dir * observed * DT - TX * DT + carry / mw);
                        ub.push(mw);
                        owner.push((i, dir));
                    }
                    prev = (soc, value);
                };
                let steps = knot_range(knots, send, end.0);
                let mut emit_knot = |j: usize| emit(knots[j], evaluate(coordinates[j]));
                if dir < 0.0 { steps.for_each(&mut emit_knot); }
                else { steps.rev().for_each(&mut emit_knot); }
                emit(send, evaluate(end));
            }
            continue;
        }
        let correction=if fitted[16]!=0.||nonlinear!=0{
            let (feat,_)=inventory_features(ch,net,values,i,t+1,s0,fitted_fleet);
            let raw=fitted[..16].iter().zip(feat).map(|(b,x)|b*x).sum::<f64>();
            if nonlinear!=0{nonlinear_stock96(&feat,nonlinear)}else{fitted[16]*raw.clamp(-fitted[17],fitted[17])}
        }else{0.};
        let delta = correction + individual_bias(i) + group_shift.as_ref().map_or(0.0,|x|x[net.groups[i]]);
        let incentives = offer.as_ref().map(|p| p.rewards(ch, st, i));
        let (anchor,level,spread)=if calibrate_curve{
            let current=recourse_marginal(ch,values,i,t+1,s0);
            let neutral=recourse_marginal(ch,values,i,t+1,0.5*(b.soc_min_mwh+b.soc_max_mwh));
            super::super::economic_curve(ch,t,b.node,current,neutral,&reservation_curve)
        }else{(0.,0.,0.)};
        let cash_shift = if cash_mode == 0 { 0.0 } else { super::super::CASH_WINDOW.with(|v| v.borrow().1[i]) };
        let learned_bid=estate.as_ref().map(|v|v.bid(ch,st,i,net));
        let stock_price = inventory.as_ref().map_or(0.0, |(plan, v)| v[plan.groups[i]]);
        for (dir, amax) in [(1.0_f64, hi.max(0.0)), (-1.0_f64, (-lo).max(0.0))] {
            if amax <= 1e-9 { continue; }
            let spread_bonus = if spread_mode != 0 {
                let local = observed - ch.market.day_ahead_prices[t][b.node] - spread_center;
                let fraction = (s0 - b.soc_min_mwh) / (b.soc_max_mwh - b.soc_min_mwh).max(1e-9);
                let nameplate = if dir > 0.0 { b.power_discharge_mw } else { b.power_charge_mw };
                spread_bid_adjustment(spread_mode, local, fraction, amax / nameplate.max(1e-9), dir)
            } else {
                0.0
            };
            let send = next_soc(s0, dir * amax, b.efficiency_charge, b.efficiency_discharge);
            let end_coord = stock_coordinate(send, cap);
            pts.clear();
            vs.clear();
            pts.push(s0);
            vs.push(current_value);
            if let Some(knots) = net.soc_grid.get(i) {
                let coordinates = &net.soc_grid_coordinates[i];
                let mut push_knot = |j: usize| {
                    pts.push(knots[j]);
                    vs.push(evaluate(coordinates[j]));
                };
                let steps = knot_range(knots, send, end_coord.0);
                if dir < 0.0 {
                    steps.for_each(&mut push_knot);
                } else {
                    steps.rev().for_each(&mut push_knot);
                }
            } else {
                let keep = |g: f64| (g - s0) * (send - s0) > 0.0 && (g - send) * (s0 - send) > 0.0;
                let mut push_point = |g: f64| {
                    if keep(g) {
                        pts.push(g);
                        vs.push(evaluate(stock_coordinate(g, cap)));
                    }
                };
                if dir < 0.0 {
                    grid.iter().copied().for_each(&mut push_point);
                } else {
                    grid.iter().rev().copied().for_each(&mut push_point);
                }
            }
            pts.push(send);
            vs.push(evaluate(end_coord));
            for q in 0..pts.len() - 1 {
                let w = [pts[q], pts[q + 1]];
                let ds = (w[1] - w[0]).abs();
                if ds < 1e-12 { continue; }
                let mw = if dir > 0.0 { ds * b.efficiency_discharge / DT } else { ds / (DT * b.efficiency_charge) };
                let mut carry = vs[q + 1] - vs[q] + delta * (w[1] - w[0]);
                if expert_mix>1.0 {
                    let projected=0.5*(w[0]+w[1]);
                    let marginal=super::super::expert_value::reservation_at(ch,st,i,market_move,projected);
                    carry=marginal*(w[1]-w[0]);
                }
                if let Some(cut) = &cut_decision { carry += cut.extra_value(i, s0, w[0], w[1]); }
                if let Some(shift) = value_shift { carry += shift[i] * (w[1] - w[0]); }
                if let Some(shift) = &pair_shift { carry += shift[i] * (w[1] - w[0]); }
                if calibrate_curve{
                    let ds=w[1]-w[0];let local=(vs[q+1]-vs[q])/ds;
                    carry+=ds*(level+reservation_curve[2]*(local-anchor)+if dir<0.{spread}else{-spread});
                }
                let objective = dir * p * DT - TX * DT + carry / mw;
                let objective = if cash_shift == 0.0 { objective } else { objective + dir * DT * cash_shift };
                let objective = if spread_bonus != 0.0 { objective + spread_bonus * DT } else { objective };
                let objective = if stock_price != 0.0 { objective + dir * DT * stock_price } else { objective };
                let objective=learned_bid.map_or(objective,|w| objective+DT*(dir*w[0]+w[1]));
                c.push(incentives.map_or(objective, |v| objective + DT * (dir*v[0]+v[1])));
                ub.push(mw);
                owner.push((i, dir));
            }
        }
    }
    // Constraint generation: solve with the line sides added so far, then add the
    // LP_ROWS_PER_ROUND most overloaded (relative to limit), repeat. Only ~15% of
    // overloaded sides bind at the optimum, so the tableau stays small.
    for l in 0..lcount {
        if base[l].abs() > ch.network.flow_limits[l] - 1e-7 { return None; }
    }
    let certificate = ACTIVE_PILOT_CERTIFICATE.with(|mode| mode.get());
    let box_mode = MODE.with(|mode| mode.get() & BOX_CLEAR != 0);
    if line_response.is_none() && (box_mode || (!live && certificate != 0)) {
        if let Some(solution) = clear_one_corridor(ch, st, net, c, ub, owner, report_duals, if box_mode { 0 } else { certificate }) {
            return Some(solution);
        }
    }
    let coupled = super::super::track_t5::coupled_mode();
    if line_response.is_none() && coupled != 0 && (live || coupled & 16 == 0) {
        if let Some(result) = super::super::track_t5::dispatch_coupled(
            coupled, t, live, report_duals, &ch.network.flow_limits, base, &net.pm,
            &net.possible_lines[t], &st.action_bounds, c, ub, owner, hint,
            net.coupled_strict_screen.get(t).copied().unwrap_or(false),
        ) { return Some(result); }
    }
    match net.flow_profile & 3 {
        1 => solve_step_tableau::<true, false>(ch, st, net, hint, report_duals, line_response, c, ub, owner),
        2 => solve_step_tableau::<false, true>(ch, st, net, hint, report_duals, line_response, c, ub, owner),
        3 => solve_step_tableau::<true, true>(ch, st, net, hint, report_duals, line_response, c, ub, owner),
        _ => solve_step_tableau::<false, false>(ch, st, net, hint, report_duals, line_response, c, ub, owner),
    }
}

fn responsive_power(mw: f64, margin: f64, direction: f64, shadow: f64, spread: f64) -> f64 {
    if spread <= 0.0 {
        return 0.0;
    }
    // Relative density of a Gaussian price shock at the segment's break-even price.
    let distance = (margin - direction * shadow) / spread;
    mw * (-0.5 * distance * distance).exp()
}

fn corridor_response(
    row: &[f64],
    bounds: &[(f64, f64)],
    responsive: Option<&[f64]>,
    side: f64,
) -> f64 {
    let mut signed = 0.0;
    let mut gross = 0.0;
    for (i, (&ptdf, &(lo, hi))) in row.iter().zip(bounds).enumerate() {
        let available = hi - lo;
        signed += ptdf * responsive.map_or(available, |mw| mw[i].min(available));
        gross += (ptdf * available).abs();
    }
    if gross > 1e-9 {
        (side * signed / gross).clamp(-1.0, 1.0)
    } else {
        0.0
    }
}

fn solve_step_tableau<const PACKED: bool, const PREFIX: bool>(
    ch: &Challenge, st: &State, net: &Net, hint: &[(usize, usize)], report_duals: bool,
    line_response: Option<&mut [f64]>, c: &[f64], ub: &[f64], owner: &[(usize, f64)],
) -> Option<(Vec<f64>, Vec<f64>, Vec<(usize, usize)>)> {
    let m = ch.batteries.len();
    let base = &net.base_flow[st.time_step];
    let t = st.time_step;
    let n = c.len();
    let lcount = ch.network.flow_limits.len();
    // Rows are appended to the optimal tableau and repaired by dual simplex, so
    // no round re-solves from scratch.
    let kernel=super::super::TABLE_KERNEL.with(|v|v.get());
    let group_bids = track_size(ch) != 40 || n > 3 * m;
    let screen_ratio = (!PACKED && track_size(ch) == 60) || (PACKED && !group_bids);
    let make_tableau = || Tableau::<PACKED, PREFIX>::new(c, ub, 2 * lcount, owner, m, net.exact_lp, group_bids, screen_ratio);
    let mut lp = None;
    let mut added = vec![[false; 2]; lcount];
    let mut meta: Vec<(usize, f64)> = Vec::new();
    let mut x = Vec::new();
    if !hint.is_empty() {
        let mut tableau = make_tableau();
        x = tableau.x();
        for &(l, side) in hint {
            if l >= lcount || added[l][side] { continue; }
            let sg = if side == 0 { 1.0 } else { -1.0 };
            let row = &net.pm[l * m..(l + 1) * m];
            added[l][side] = true;
            if report_duals { meta.push((l, sg)); }
            tableau.add_network_row(row, sg, owner, ch.network.flow_limits[l] - 1e-7 - sg * base[l], &x);
        }
        if !tableau.dual() || !tableau.primal() { return None; }
        tableau.write_x(&mut x);
        lp = Some(tableau);
    }
    let mut converged = false;
    let mut over: Vec<(f64, usize, usize)> = Vec::new();
    let mut u = vec![0.0; m];
    let mut tracker = net.flow_tracker.as_ref().map(|tracker| tracker.borrow_mut());
    if let Some(tracker) = &mut tracker { tracker.start(); }
    let mut sparse = (!net.projection_envelope.is_empty()).then(|| {
        SparseProjection::new(&net.projection_envelope, m, net.projection_max_power)
    });
    for _round in 0..200 {
        over.clear();
        // Collapse segments to per-battery actions once; each line is then an m-term dot.
        u.fill(0.0);
        if lp.is_some() {
            for k in 0..n { u[owner[k].0] += owner[k].1 * x[k]; }
        } else {
            for ((&(battery, direction), &gain), &bound) in owner.iter().zip(c).zip(ub) {
                let amount = if gain > 0.0 { bound } else { 0.0 };
                u[battery] += direction * amount;
            }
        }
        if let Some(tracker) = &mut tracker { tracker.advance(&u); }
        if let Some(sparse) = &mut sparse { sparse.update(&u); }
        for &l in &net.possible_lines[t] {
            let lim = ch.network.flow_limits[l] - 1e-7;
            if let Some(tracker) = &tracker {
                if tracker.excludes_violation(l) { continue; }
            }
            let row = &net.pm[l * m..(l + 1) * m];
            if let Some(sparse) = &mut sparse {
                if sparse.excludes(l, row, base[l], lim, added[l]) { continue; }
            }
            let f = base[l] + super::super::kernels::dot_seq(row, &u);
            if let Some(sparse) = &mut sparse { sparse.record(l, f); }
            if let Some(tracker) = &mut tracker { tracker.record(l, f, lim); }
            for (side, sg) in [(0usize, 1.0_f64), (1, -1.0)] {
                if sg * f > lim + 1e-9 && !added[l][side] { over.push(((sg * f - lim) / lim, l, side)); }
            }
        }
        if over.is_empty() { converged = true; break; }
        if kernel&4!=0 && over.len()>LP_ROWS_PER_ROUND*2 {
            let order=|a:&(f64,usize,usize),b:&(f64,usize,usize)|b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2));
            over.select_nth_unstable_by(LP_ROWS_PER_ROUND,order);
            over[..LP_ROWS_PER_ROUND].sort_unstable_by(order);
        } else {over.sort_by(|a,b|b.0.total_cmp(&a.0));}
        let tableau = lp.get_or_insert_with(|| {
            let tableau = make_tableau();
            x = tableau.x();
            tableau
        });
        for &(_, l, side) in over.iter().take(LP_ROWS_PER_ROUND) {
            let sg = if side == 0 { 1.0 } else { -1.0 };
            let row = &net.pm[l * m..(l + 1) * m];
            added[l][side] = true;
            if report_duals { meta.push((l, sg)); }
            tableau.add_network_row(row, sg, owner, ch.network.flow_limits[l] - 1e-7 - sg * base[l], &x);
        }
        if !tableau.dual() || !tableau.primal() { return None; }
        tableau.write_x(&mut x);
    }
    if !converged { return None; }
    for i in 0..m { u[i] = u[i].clamp(st.action_bounds[i].0, st.action_bounds[i].1); }
    if !report_duals { return Some((u, Vec::new(), Vec::new())); }
    let mut pi = vec![0.0; m];
    let mut tight = Vec::new();
    for (r, &(l, sg)) in meta.iter().enumerate() {
        let y = lp.as_ref()?.row_dual(r);
        if y <= 0.0 { continue; }
        tight.push((l, if sg > 0.0 { 0 } else { 1 }));
        let row = &net.pm[l * m..(l + 1) * m];
        for i in 0..m { pi[i] += y * sg * row[i]; }
    }
    if let Some(response) = line_response.filter(|_| !tight.is_empty()) {
        let variant = super::super::effort::VARIANT.with(|v| v.get());
        let mut movable = [0.0; 40];
        let responsive = if multiday_response(ch, variant) {
            let prices = &ch.market.day_ahead_prices[t];
            let scale = DT * ch.market.params.volatility;
            for (j, &(i, direction)) in owner.iter().enumerate() {
                let spread = prices[ch.batteries[i].node] * scale;
                movable[i] += responsive_power(ub[j], c[j], direction, pi[i], spread);
            }
            Some(&movable[..m])
        } else {
            None
        };
        for (r, &(l, sg)) in meta.iter().enumerate() {
            let y = lp.as_ref()?.row_dual(r);
            if y <= 0.0 { continue; }
            let row = &net.pm[l * m..(l + 1) * m];
            let elasticity = corridor_response(row, &st.action_bounds, responsive, sg);
            for (value, &ptdf) in response.iter_mut().zip(row) {
                *value += y * sg * ptdf * elasticity;
            }
        }
    }
    Some((u, pi, tight))
}

/// Maximise c.x subject to appended rows a.x <= b (b >= 0, so x = 0 is feasible)
/// and 0 <= x <= ub: dense bounded-variable tableau with one slack per row.
/// Starts optimal with no rows; after add_row, dual() restores primal feasibility
/// and primal() cleans up.
#[derive(Default)]
struct WorkRows {
    rows: Vec<Vec<f64>>,
    dual_buffers: Option<(Vec<RatioBid>, Vec<usize>)>,
    transformed: Vec<(usize,f64,f64)>,
}
thread_local! {static WORK_ROWS:std::cell::RefCell<WorkRows>=std::cell::RefCell::new(WorkRows::default());}
struct Tableau<'a, const PACKED: bool, const PREFIX: bool> {
    kernel:usize,
    work: std::cell::RefCell<WorkRows>,
    columns: FlowColumns<'a>,
    gain_ends: Vec<usize>,
    heap_ratio: bool,
    screen_ratio: bool,
    n: usize,
    nt: usize,
    tab: Vec<Vec<f64>>,
    d: Vec<f64>,
    ubt: Vec<f64>,
    basis: Vec<usize>,
    pos: Vec<usize>,
    at_up: Vec<bool>,
    beta: Vec<f64>,
}

impl<'a, const PACKED: bool, const PREFIX: bool> Tableau<'a, PACKED, PREFIX> {
    const EPS: f64 = 1e-9;

    fn new(c: &[f64], ub: &[f64], max_rows: usize, owner: &'a [(usize, f64)], batteries: usize, exact_lp: u8, group_bids: bool, screen_ratio: bool) -> Self {
        let n = c.len();
        let cap = n + max_rows;
        let mut d = Vec::with_capacity(cap);
        d.extend_from_slice(c);
        let mut ubt = Vec::with_capacity(cap);
        ubt.extend_from_slice(ub);
        let mut at_up = Vec::with_capacity(cap);
        at_up.extend(c.iter().map(|&gain| gain > 0.0));
        let mut pos = Vec::with_capacity(cap);
        pos.resize(n, usize::MAX);
        let columns = FlowColumns { segments: owner, count: n, width: if PACKED { batteries } else { n } };
        let gain_ends = if PACKED && group_bids && exact_lp & 1 != 0 { gain_group_ends(owner) } else { Vec::new() };
        let heap_ratio = screen_ratio || exact_lp & 2 != 0;
        let kernel = super::super::TABLE_KERNEL.with(|v| v.get()) | 1;
        let work = if kernel & 1 != 0 { WORK_ROWS.with(|pool| pool.take()) } else { WorkRows::default() };
        Tableau { kernel, work: std::cell::RefCell::new(work), columns, gain_ends, heap_ratio, screen_ratio, n, nt: n, tab: Vec::new(), d, ubt,
                  basis: Vec::new(), pos, at_up, beta: Vec::new() }
    }

    fn value(&self, j: usize) -> f64 {
        if self.pos[j] != usize::MAX { self.beta[self.pos[j]] } else if self.at_up[j] { self.ubt[j] } else { 0.0 }
    }

    fn x(&self) -> Vec<f64> {
        let mut x = vec![0.0; self.n];
        self.write_x(&mut x);
        x
    }

    fn write_x(&self, x: &mut [f64]) {
        // Nonbasic at their bound in one pass; basic values written through the basis.
        for (value, (&up, &bound)) in x.iter_mut().zip(self.at_up.iter().zip(&self.ubt)) {
            *value = if up { bound } else { 0.0 };
        }
        for (&bv, &b) in self.basis.iter().zip(&self.beta) { if bv < self.n { x[bv] = b; } }
    }

    /// Row dual: minus the slack's reduced cost.
    fn row_dual(&self, row: usize) -> f64 { (-self.d[self.n + row]).max(0.0) }

    fn add_network_row(&mut self, network: &[f64], sign: f64, owner: &[(usize, f64)], b: f64, x: &[f64]) {
        if !PACKED {
            self.add_row(owner.iter().map(|&(i, direction)| sign * direction * network[i]), b, x);
            return;
        }
        let mut row=if self.kernel&1!=0{self.work.get_mut().rows.pop().unwrap_or_default()}else{Vec::new()};
        row.clear();row.reserve(self.columns.width(self.d.capacity()));
        row.extend(network.iter().map(|v| sign * v));
        row.resize(self.columns.width(self.nt) + 1, 0.0);
        // Keep the original segment order for the sum, even with packed coefficients.
        let slack = b - owner.iter().zip(x).map(|(&(i, direction), xj)| direction * row[i] * xj).sum::<f64>();
        self.insert_row(row, slack);
    }

    fn add_row(&mut self, coefficients: impl Iterator<Item = f64>, b: f64, x: &[f64]) {
        let mut row=if self.kernel&1!=0{self.work.get_mut().rows.pop().unwrap_or_default()}else{Vec::new()};
        row.clear();row.reserve(self.d.capacity());
        row.resize(self.nt + 1, 0.0);
        for (cell, coefficient) in row[..self.n].iter_mut().zip(coefficients) { *cell = coefficient; }
        let slack = b - row[..self.n].iter().zip(x).map(|(aj, xj)| aj * xj).sum::<f64>();
        self.insert_row(row, slack);
    }

    fn insert_row(&mut self, mut row: Vec<f64>, slack: f64) {
        let s = self.nt;
        let width = self.columns.width(s);
        row[width] = 1.0;
        // Appending a slack row leaves x unchanged until simplex repairs the basis.
        for (i, &bv) in self.basis.iter().enumerate() {
            let f = self.columns.at::<PACKED>(&row, bv);
            if f.abs() < 1e-15 { continue; }
            for (rj, sj) in row[..width].iter_mut().zip(&self.tab[i][..width]) { *rj -= f * sj; }
        }
        // The new slack column is exactly zero in older rows.
        for existing in &mut self.tab { existing.push(0.0); }
        self.tab.push(row);
        self.basis.push(s);
        self.pos.push(self.basis.len() - 1);
        self.d.push(0.0);
        self.ubt.push(f64::INFINITY);
        self.at_up.push(false);
        self.beta.push(slack);
        self.nt += 1;
    }

    /// Basic `e` enters at row `leave`, moving by dir * theta; the leaving variable
    /// goes to its upper bound if `leave_up`.
    fn pivot(&mut self, e: usize, leave: usize, dir: f64, theta: f64, leave_up: bool) {
        let nt = self.nt;
        let columns = self.columns;
        let width = columns.width(nt);
        let entering_value = self.value(e) + dir * theta;
        for (b, r) in self.beta.iter_mut().zip(&self.tab) { *b -= columns.at::<PACKED>(r, e) * dir * theta; }
        let lv = self.basis[leave];
        self.pos[lv] = usize::MAX; self.at_up[lv] = leave_up;
        self.basis[leave] = e; self.pos[e] = leave; self.at_up[e] = false;
        self.beta[leave] = entering_value;
        let piv = columns.at::<PACKED>(&self.tab[leave], e);
        for v in self.tab[leave][..width].iter_mut() { *v /= piv; }
        let (before, pivot_and_after) = self.tab.split_at_mut(leave);
        let (pivot_row, after) = pivot_and_after.split_first_mut().unwrap();
        let pivot_row = &pivot_row[..width];
        for row in before.iter_mut().chain(after) {
            let f = columns.at::<PACKED>(row, e);
            if f.abs() < 1e-15 { continue; }
            for (rj, pj) in row[..width].iter_mut().zip(pivot_row) { *rj -= f * pj; }
        }
        let f = self.d[e];
        if !self.gain_ends.is_empty() {
            update_grouped_gains(&mut self.d[..nt], pivot_row, columns, &self.gain_ends, f);
        } else if PACKED {
            for (j, dj) in self.d[..nt].iter_mut().enumerate() { *dj -= f * columns.at::<PACKED>(pivot_row, j); }
        } else {
            for (dj, pj) in self.d[..nt].iter_mut().zip(pivot_row) { *dj -= f * pj; }
        }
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
                let a = self.columns.at::<PACKED>(&self.tab[i], e) * dir;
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
                for i in 0..self.beta.len() { self.beta[i] -= self.columns.at::<PACKED>(&self.tab[i], e) * dir * theta; }
                self.at_up[e] = !self.at_up[e];
                continue;
            }
            self.pivot(e, leave, dir, theta, leave_up);
        }
        false
    }

    fn append_grouped_bids(&self, row: &[f64], to_up: bool, bids: &mut Vec<RatioBid>) {
        let mut start = 0;
        for &end in &self.gain_ends {
            let (battery, direction) = self.columns.segments[start];
            let coefficient = direction * row[battery];
            let magnitude = coefficient.abs();
            if magnitude > Self::EPS {
                let up = (coefficient < 0.0) == to_up;
                for j in start..end {
                    if self.pos[j] != usize::MAX || self.at_up[j] != up { continue; }
                    let gain = if up { self.d[j] } else { -self.d[j] };
                    bids.push((gain.max(0.0) / magnitude, magnitude, j));
                }
            }
            start = end;
        }
    }

    fn bounded_candidates(&self, row: &[f64], to_up: bool, deficit: f64, bids: &mut Vec<RatioBid>) {
        let mut blocker: Option<RatioBid> = None;
        for j in 0..self.nt {
            let coefficient = self.columns.at::<PACKED>(row, j);
            let magnitude = coefficient.abs();
            if !(magnitude > Self::EPS) || self.pos[j] != usize::MAX { continue; }
            let up = (coefficient < 0.0) == to_up;
            if self.at_up[j] != up { continue; }
            let gain = if up { self.d[j] } else { -self.d[j] };
            let bid = (gain.max(0.0) / magnitude, magnitude, j);
            if let Some(limit) = blocker {
                if !ratio_order(&bid, &limit).is_lt() { continue; }
            }
            let bound = self.ubt[j];
            if bound.is_finite() && deficit - magnitude * bound > 1e-9 {
                bids.push(bid);
            } else {
                blocker = Some(bid);
            }
        }
        if let Some(bid) = blocker { bids.push(bid); }
    }

    /// Bounded dual simplex from a dual-feasible basis: drive every basic variable
    /// back inside its bounds.
    fn dual(&mut self) -> bool {
        let eps = Self::EPS;
        let (mut cands, mut flips) = self.work.get_mut().dual_buffers.take().unwrap_or_default();
        let result=(||{
        flips.clear();cands.clear();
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
            cands.clear();
            let start = if self.screen_ratio {
                self.bounded_candidates(lrow, to_up, worst, &mut cands);
                self.nt
            } else if self.gain_ends.is_empty() {
                0
            } else {
                self.append_grouped_bids(lrow, to_up, &mut cands);
                self.n
            };
            for j in start..self.nt {
                if self.pos[j] != usize::MAX { continue; }
                let dir = if self.at_up[j] { -1.0 } else { 1.0 };
                let a = self.columns.at::<PACKED>(lrow, j) * dir;
                // x_B moves by -a * theta: it must rise to 0 or fall to its upper bound.
                if (!to_up && a < -eps) || (to_up && a > eps) {
                    let g = (-dir * self.d[j]).max(0.0);
                    cands.push((g / a.abs(), a.abs(), j));
                }
            }
            if cands.is_empty() { return false; }
            let e = if self.heap_ratio && cands.len() > 16 {
                heap_entering(&mut cands, &self.ubt, worst, &mut flips)
            } else {
                first_entering::<PREFIX>(&mut cands, &self.ubt, worst, &mut flips)
            };
            if self.kernel&2!=0 && flips.len()>=2 && !self.tab.is_empty(){
                let v = &mut self.work.get_mut().transformed;
                v.clear();
                for &j in &flips{
                    let dj=if self.at_up[j]{-1.0}else{1.0};
                    let (column,direction)=if !PACKED{(j,1.0)}else if j>=self.n{(self.columns.width+j-self.n,1.0)}else{self.columns.segments[j]};
                    v.push((column,direction*dj,self.ubt[j]));
                    self.at_up[j]=!self.at_up[j];
                }
                for (b,row) in self.beta.iter_mut().zip(&self.tab){
                    let mut rhs=*b;
                    for &(column,sign,bound)in v.iter(){rhs-=row[column]*sign*bound;}
                    *b=rhs;
                }
            }else{
            for &j in &flips {
                let dj = if self.at_up[j] { -1.0 } else { 1.0 };
                let u = self.ubt[j];
                for (b, r) in self.beta.iter_mut().zip(&self.tab) { *b -= self.columns.at::<PACKED>(r, j) * dj * u; }
                self.at_up[j] = !self.at_up[j];
            }
            }
            let dir = if self.at_up[e] { -1.0 } else { 1.0 };
            let target = if to_up { self.ubt[self.basis[leave]] } else { 0.0 };
            let theta = (self.beta[leave] - target) / (self.columns.at::<PACKED>(&self.tab[leave], e) * dir);
            self.pivot(e, leave, dir, theta, to_up);
        }
        false
        })();
        self.work.get_mut().dual_buffers = Some((cands, flips));
        result
    }
}

impl<const P:bool,const Q:bool> Drop for Tableau<'_,P,Q>{
    fn drop(&mut self){
        if self.kernel&1==0{return;}
        self.work.get_mut().rows.append(&mut self.tab);
        WORK_ROWS.with(|pool| pool.swap(&self.work));
    }
}

const HORIZON_BLOCK: usize = 8;

struct HorizonSupport {
    blocks: u64,
    dense: Option<(usize, Vec<f64>)>,
}

impl HorizonSupport {
    fn new(a: &[f64], sparse: &[(usize, f64)]) -> Self {
        let mut blocks = 0;
        for &(j, _) in sparse { blocks |= 1u64 << (j / HORIZON_BLOCK); }
        let dense = match (sparse.first(), sparse.last()) {
            (Some(&(first, _)), Some(&(last, _))) if sparse.len() >= 16 && last - first < 2 * sparse.len() => {
                Some((first, a[first..=last].to_vec()))
            }
            _ => None,
        };
        Self { blocks, dense }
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
    sparse: bool,
    nt: usize,
    d: Vec<f64>,
    ubt: Vec<f64>,
    basis: Vec<usize>,
    pos: Vec<usize>,
    at_up: Vec<bool>,
    beta: Vec<f64>,
    support: Option<Vec<HorizonSupport>>,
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
        RevLP { n, support: None, sparse:super::super::HORIZON.with(|v|v.get())!=0, nt: n, d, ubt, basis: Vec::new(), pos: vec![usize::MAX; cap], at_up, beta: Vec::new(),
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
        let xv = (!self.sparse).then(||self.x());
        let mut sp = Vec::new();
        for j in 0..self.n { if a[j] != 0.0 { sp.push((j, a[j])); self.cols[j].push((r, a[j])); } }
        let slack=b-if let Some(x)=xv{a[..self.n].iter().zip(&x).map(|(a,v)|a*v).sum::<f64>()}else{sp.iter().map(|&(j,k)|k*self.value(j)).sum::<f64>()};
        if let Some(rows) = &mut self.support {
            rows.push(HorizonSupport::new(a, &sp));
        }
        self.rows.push(sp);
        // New row of B^-1: -(a_B B^-1); new column: e_r.
        let q: Vec<f64> = self.basis.iter().map(|&bv| if bv < self.n { a[bv] } else { 0.0 }).collect();
        let nz:Vec<(usize,f64)>=if self.sparse{q.iter().copied().enumerate().filter(|&(_,v)|v!=0.).collect()}else{Vec::new()};
        for col in self.bc.iter_mut(){
            let v=if self.sparse && nz.len()*2<q.len(){nz.iter().map(|&(j,a)|a*col[j]).sum::<f64>()}
                else{q.iter().zip(col.iter()).map(|(a,b)|a*b).sum::<f64>()};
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
    fn column(&self, j: usize) -> Vec<f64> {
        let rr = self.beta.len();
        if j >= self.n { return self.bc[j - self.n].clone(); }
        let mut w = vec![0.0; rr];
        for &(r, v) in &self.cols[j] { for (wi, ci) in w.iter_mut().zip(&self.bc[r]) { *wi += v * ci; } }
        w
    }

    /// Row `leave` of B^-1 [A I] over all nt columns.
    fn row_alpha(&self, leave: usize) -> Vec<f64> {
        let mut al = vec![0.0; self.nt];
        for (r, col) in self.bc.iter().enumerate() {
            let rho = col[leave];
            al[self.n + r] = rho;
            if rho == 0.0 { continue; }
            for &(j, v) in &self.rows[r] { al[j] += rho * v; }
        }
        al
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
        let support:Vec<usize>=if self.sparse && w.len()>=24{(0..w.len()).filter(|&j|w[j]!=0.).collect()}else{Vec::new()};
        let sparse=!support.is_empty() && support.len()*4 < w.len();
        for col in self.bc.iter_mut() {
            let xl=col[leave]/piv;
            if xl!=0.0 {
                if sparse{for &j in &support{col[j]-=w[j]*xl;}}
                else{for (v,a)in col.iter_mut().zip(w){*v-=a*xl;}}
            }
            col[leave]=xl;
        }
        let f = self.d[e] / al[e];
        for (dj, aj) in self.d[..nt].iter_mut().zip(al) { *dj -= f * aj; }
    }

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
            let w = self.column(e);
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
            let al = self.row_alpha(leave);
            self.pivot(e, leave, dir, theta, leave_up, &w, &al);
        }
        false
    }

    fn multiday_alpha(&self, leave: usize, rows: &[HorizonSupport], alpha: &mut [f64]) -> u64 {
        let mut blocks = 0;
        alpha[..self.n].fill(0.0);
        for (r, (col, row)) in self.bc.iter().zip(rows).enumerate() {
            let rho = col[leave];
            alpha[self.n + r] = rho;
            if rho == 0.0 { continue; }
            blocks |= row.blocks;
            if let Some((start, values)) = &row.dense {
                if rho.is_finite() {
                    for (cell, &v) in alpha[*start..*start + values.len()].iter_mut().zip(values) {
                        *cell += rho * v;
                    }
                    continue;
                }
            }
            for &(j, v) in &self.rows[r] { alpha[j] += rho * v; }
        }
        blocks
    }

    fn multiday_bids(&self, row: &[f64], to_up: bool, mut blocks: u64, bids: &mut Vec<RatioBid>) {
        let mut scan = |start: usize, end: usize| {
            for (offset, &coefficient) in row[start..end].iter().enumerate() {
                let j = start + offset;
                let magnitude = coefficient.abs();
                if magnitude > Self::EPS && self.pos[j] == usize::MAX {
                    let up = (coefficient < 0.0) == to_up;
                    if up == self.at_up[j] {
                        let gain = if up { self.d[j] } else { -self.d[j] };
                        bids.push((gain.max(0.0) / magnitude, magnitude, j));
                    }
                }
            }
        };
        while blocks != 0 {
            let start = blocks.trailing_zeros() as usize;
            let end = start + (blocks >> start).trailing_ones() as usize;
            scan(start * HORIZON_BLOCK, (end * HORIZON_BLOCK).min(self.n));
            if end == 64 { break; }
            blocks &= u64::MAX << end;
        }
        scan(self.n, self.nt);
    }

    fn dual(&mut self) -> bool {
        let eps = Self::EPS;
        let mut cands: Vec<(f64, f64, usize)> = Vec::new();
        let mut flips = Vec::new();
        let mut lrow = Vec::new();
        for _ in 0..20000 {
            let (mut leave, mut worst, mut to_up) = (usize::MAX, 1e-9, false);
            for i in 0..self.beta.len() {
                let (b, u) = (self.beta[i], self.ubt[self.basis[i]]);
                if -b > worst { worst = -b; leave = i; to_up = false; }
                if b - u > worst { worst = b - u; leave = i; to_up = true; }
            }
            if leave == usize::MAX { return true; }
            // Bound-flipping (long-step) ratio test: walk the breakpoints in ratio order,
            // flipping boxed candidates while the leaving row stays infeasible.
            cands.clear();
            if let Some(rows) = &self.support {
                lrow.resize(self.nt, 0.0);
                let blocks = self.multiday_alpha(leave, rows, &mut lrow);
                self.multiday_bids(&lrow, to_up, blocks, &mut cands);
            } else {
                lrow = self.row_alpha(leave);
                for j in 0..self.nt {
                    if self.pos[j] != usize::MAX { continue; }
                    let dir = if self.at_up[j] { -1.0 } else { 1.0 };
                    let a = lrow[j] * dir;
                    if (!to_up && a < -eps) || (to_up && a > eps) {
                        let g = (-dir * self.d[j]).max(0.0);
                        cands.push((g / a.abs(), a.abs(), j));
                    }
                }
            }
            if cands.is_empty() { return false; }
            let e=if self.sparse && EG_BFRT && cands.len()>16{heap_entering(&mut cands,&self.ubt,worst,&mut flips)}else{
            cands.sort_unstable_by(|x, y| x.0.total_cmp(&y.0).then(y.1.total_cmp(&x.1)).then(x.2.cmp(&y.2)));
            let mut slope = worst;
            let mut e = usize::MAX;
            flips.clear();
            for &(_, aa, j) in &cands {
                let u = self.ubt[j];
                if EG_BFRT && u.is_finite() && slope - aa * u > 1e-9 { slope -= aa * u; flips.push(j); } else { e = j; break; }
            }
            if e == usize::MAX { e = flips.pop().unwrap(); }
                e
            };
            for &j in &flips {
                let dj = if self.at_up[j] { -1.0 } else { 1.0 };
                let wj = self.column(j);
                let u = self.ubt[j];
                for (b, wi) in self.beta.iter_mut().zip(&wj) { *b -= wi * dj * u; }
                self.at_up[j] = !self.at_up[j];
            }
            let dir = if self.at_up[e] { -1.0 } else { 1.0 };
            let target = if to_up { self.ubt[self.basis[leave]] } else { 0.0 };
            let w = self.column(e);
            let theta = (self.beta[leave] - target) / (w[leave] * dir);
            self.pivot(e, leave, dir, theta, to_up, &w, &lrow);
        }
        false
    }
}

fn closing_split(variant: u8, remaining: usize, volatility: f64) -> bool {
    volatility > 0.0 && matches!((variant, remaining), (9 | 10, 3) | (10, 4))
}

fn common_price_move(day_ahead: f64, volatility: f64, path: usize) -> f64 {
    let conditional_mean = RHO_SPATIAL.sqrt() * (2.0 * PHI_ZERO);
    let move_size = day_ahead * volatility * conditional_mean;
    if path == 0 { move_size } else { -move_size }
}

fn endgame_lp(ch: &Challenge, st: &State, net: &Net) -> Option<Vec<f64>> {
    let variant = if track_size(ch) == 60 && super::super::HORIZON.with(|v| v.get()) == 0 {
        forecast_variant(ch)
    } else {
        0
    };
    let split = closing_split(variant, ch.num_steps - st.time_step, ch.market.params.volatility);
    let premium = matches!(variant, 8..=10);
    let action = closing_dispatch(ch, st, net, premium, split);
    if split && action.is_none() {
        return closing_dispatch(ch, st, net, premium, false);
    }
    action
}

fn closing_dispatch(ch: &Challenge, st: &State, net: &Net, premium: bool, split: bool) -> Option<Vec<f64>> {
    let m = ch.batteries.len();
    let t0 = st.time_step;
    let h = ch.num_steps;
    let physical=h-t0;let hp=super::super::HORIZON.with(|v|v.get());
    let stochastic=split || (physical>=2 && ((hp==3 && physical<=3)||(hp==4 && physical<=4)));
    let paths=if stochastic{2}else{1};
    let len=1+(physical-1)*paths;
    let time=|k:usize|if k==0{0}else{1+(k-1)%(physical-1)};
    let branch=|k:usize|if k==0{0}else{(k-1)/(physical-1)};
    let block=|scenario:usize,dt:usize|if dt==0{0}else{1+(physical-1)*scenario+dt-1};

    let lcount = ch.network.flow_limits.len();
    let scenarios = price_scenarios(ch);
    let mean_mult: f64 = scenarios.iter().map(|&(x, w)| x * w).sum::<f64>()
        / scenarios.iter().map(|&(_, w)| w).sum::<f64>();
    let current = net.exogenous_flow(ch, st);
    let bases:Vec<&[f64]>=(0..len).map(|k|if k==0{current.as_ref()}else{net.base_flow[t0+time(k)].as_slice()}).collect();
    for b in &bases { for l in 0..lcount { if b[l].abs() > ch.network.flow_limits[l] - 1e-7 { return None; } } }
    // var index: ((k * m) + i) * 2 + {0: discharge, 1: charge}
    let n = len * m * 2;
    let (mut c, mut ub) = (vec![0.0; n], vec![0.0; n]);
    for k in 0..len {
        for (i, b) in ch.batteries.iter().enumerate() {
            let dt=time(k);let da=ch.market.day_ahead_prices[t0+dt][b.node];
            let alter=if split && dt == 1 {
                common_price_move(da, ch.market.params.volatility, branch(k))
            } else if stochastic && dt==1{
                let sign=if branch(k)==0{1.}else{-1.};
                sign*da*ch.market.params.volatility*(0.8+0.30*hash_normal(0xb324, t0+dt,b.node).clamp(-2.,2.))
            }else{0.};
            let p = if k == 0 {
                st.rt_prices[b.node]
            } else if premium || (2..=4).contains(&hp) {
                da * mean_mult + (net.premium[t0+dt][b.node] + alter)
            } else {
                da * mean_mult
            };
            let weight=if k==0{1.}else{1./paths as f64};
            let j = (k * m + i) * 2;
            c[j] = (p * DT - TX * DT)*weight;
            c[j + 1] = (-p * DT - TX * DT)*weight;
            if k == 0 { ub[j] = st.action_bounds[i].1.max(0.0); ub[j + 1] = (-st.action_bounds[i].0).max(0.0); }
            else { ub[j] = b.power_discharge_mw; ub[j + 1] = b.power_charge_mw; }
        }
    }
    // Candidate rows: (kind, battery or line, step, side).
    let soc_rows = m * len * 2;
    let mut lp = RevLP::new(&c, &ub, soc_rows + 2 * lcount * len);
    if track_size(ch) == 40 && n <= u64::BITS as usize * HORIZON_BLOCK {
        lp.support = Some(Vec::new());
    }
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
            for off in 0..=time(k){
                let j=(block(branch(k),off)*m+i)*2;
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
    if ENDGAME_HINTS && !stochastic {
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
        for (i,b) in ch.batteries.iter().enumerate(){for path in 0..paths{
            let mut s=st.socs[i];
            for off in 0..physical { let k=block(path,off);
                let j = (k * m + i) * 2;
                s += (b.efficiency_charge * x[j + 1] - x[j] / b.efficiency_discharge) * DT;
                if path!=0 && off==0{continue;}
                if s > b.soc_max_mwh + 1e-7 && !flag_soc[i * len + k][0] { over.push(((s - b.soc_max_mwh) / b.capacity_mwh, 0, i, k, 0)); }
                if s < b.soc_min_mwh - 1e-7 && !flag_soc[i * len + k][1] { over.push(((b.soc_min_mwh - s) / b.capacity_mwh, 0, i, k, 1)); }
            }
        }
        }
        for k in 0..len {
            let ti=t0+time(k);
            let live=hp!=0 && net.can_screen_exact_check && Net::matches_exogenous(ch,st);
            for (idx,l) in (0..lcount).enumerate() {
                let l=if live{if let Some(&j)=net.possible_lines[ti].get(idx){j}else{break}}else{l};
                let row = &net.pm[l * m..(l + 1) * m];
                let mut f = bases[k][l];
                for i in 0..m { let j = (k * m + i) * 2; f += row[i] * (x[j] - x[j + 1]); }
                let lim = ch.network.flow_limits[l] - 1e-7;
                for (side, sg) in [(0usize, 1.0_f64), (1, -1.0)] {
                    if sg * f > lim + 1e-9 && !flag_line[l * len + k][side] { over.push(((sg * f - lim) / lim, 1, l, k, side)); }
                }
            }
        }
        if over.is_empty() {
            if ENDGAME_HINTS && !stochastic {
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

fn decide(ch: &Challenge, state: &State, values: &[f64], net: &Net, live_shadow: Option<&mut Vec<f64>>) -> Result<Vec<f64>> {
    // Exact step LP, or the multi-step endgame LP over the last steps. The merit
    // allocator below is the fallback when no LP answer exists (base flows already
    // at a limit) or the LP action stays infeasible after scaling back.
    let m0 = ch.batteries.len();
    let egs = if m0 <= 20 { 6 } else if m0 <= ENDGAME_MAX_M { ENDGAME_STEPS } else { ENDGAME_STEPS_LARGE };
    let hp=super::super::HORIZON.with(|v|v.get());
    let egs=match hp{5=>egs.min(3),6=>egs.min(2),7=>egs.min(4),8=>egs.min(1),_=>egs};
    let in_endgame = egs > 0 && state.time_step + egs >= ch.num_steps;
    let eg = if in_endgame { endgame_lp(ch, state, net) } else { None };
    let lp = if eg.is_some() { eg } else { lp_step(ch, state, values, net, live_shadow) };
    let limits = &ch.network.flow_limits;
    let can_screen = net.can_screen_exact_check && Net::matches_exogenous(ch, state);
    let within = |act: &[f64]| -> bool {
        let injections = ch.compute_total_injections(state, act);
        if can_screen && act.iter().zip(&ch.batteries).all(|(&action, battery)| {
            action >= -battery.power_charge_mw && action <= battery.power_discharge_mw
        }) {
            return net.possible_lines[state.time_step].iter().all(|&line| {
                let row = &ch.network.ptdf[line];
                let flow = (0..ch.network.num_nodes).map(|i| row[i] * injections[i]).sum::<f64>();
                flow.abs() <= limits[line] + 1e-9
            });
        }
        ch.network.compute_flows(&injections).iter().zip(limits)
            .all(|(&f, &lim)| f.abs() <= lim + 1e-9)
    };
    let mode = MODE.with(|m| m.get());
    let temporal_profile = super::super::dual_policy_mode();
    if !in_endgame && temporal_profile != 0 {
        if let Some(base) = lp.as_deref() {
            if let Some(candidate) = temporal_inventory_action(
                ch, state, values, net, base, live_grid_stride(ch, mode), temporal_profile, &within,
            ) {
                return Ok(candidate);
            }
        }
    }
    if !in_endgame && mode & SCENARIO_CONSENSUS != 0 {
        if let Some(base) = lp.as_deref() {
            if let Some(candidate) = scenario_consensus(ch, state, values, net, base, live_grid_stride(ch, mode), mode, &within) {
                return Ok(candidate);
            }
        }
    }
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
    let base = net.exogenous_flow(ch, state);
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
    ACTIVE_PILOT_CERTIFICATE.with(|mode| mode.set(0));
    AGG.with(|a| *a.borrow_mut() = None);
    DELIVER_CACHE.with(|c| *c.borrow_mut() = None);
    DECISION_HINTS.with(|d| d.borrow_mut().clear());
    EG_ROWS.with(|r| r.borrow_mut().clear());
    FALLBACK_STEPS.with(|c| c.set(0));
    K_COARSE.with(|c| c.set(None));
}


/// Cluster virtual stores by weighted electrical distance. The full network clears every real dispatch.
struct AreaForecast {
    model: Challenge,
    members: Vec<usize>,
    share: Vec<f64>,
}
impl AreaForecast {
    fn make(c:&Challenge, mode:u8)->Self {
        let n=c.network.num_nodes;
        let mut by_node=vec![Vec::<usize>::new();n];
        for (i,b) in c.batteries.iter().enumerate(){by_node[b.node].push(i);}
        let mut clusters:Vec<Vec<usize>>=by_node.into_iter().filter(|a|!a.is_empty()).collect();
        let mut cost=vec![vec![0.0;c.num_batteries];c.num_batteries];
        for i in 0..c.num_batteries {for j in 0..i {
            let a=c.batteries[i].node;let b=c.batteries[j].node;
            let distance=c.network.ptdf.iter().zip(&c.network.flow_limits).map(|(row,lim)| ((row[a]-row[b])/lim.max(1.0)).powi(2)).sum::<f64>();
            cost[i][j]=distance;cost[j][i]=distance;
        }}
        let fraction=match mode {1=>1.0,2|4=>0.6,_=>0.4};
        let target=((c.num_batteries as f64 * fraction).ceil() as usize).max(8);
        while clusters.len()>target {
            let mut next=(f64::INFINITY,0usize,0usize);
            for i in 0..clusters.len(){for j in 0..i{
                let a=&clusters[i];let b=&clusters[j];
                let ma=a.iter().map(|&k|c.batteries[k].capacity_mwh).sum::<f64>();
                let mb=b.iter().map(|&k|c.batteries[k].capacity_mwh).sum::<f64>();
                let d=a.iter().map(|&k| b.iter().map(|&l| cost[k][l]*c.batteries[k].capacity_mwh*c.batteries[l].capacity_mwh).sum::<f64>()).sum::<f64>()/(ma+mb);
                if d<next.0{next=(d,i,j);}
            }}
            let (_,i,j)=next;let group=clusters.swap_remove(i);clusters[j].extend(group);
        }
        let mut model=c.clone();model.batteries.clear();model.num_batteries=clusters.len();
        let mut share=vec![0.;c.num_batteries];let mut members=vec![0;c.num_batteries];
        for (g,rows) in clusters.iter().enumerate(){
            let medoid=*rows.iter().min_by(|&&i,&&j| {
                let distance=|k:usize|rows.iter().map(|&o|cost[k][o]*c.batteries[o].capacity_mwh).sum::<f64>();
                distance(i).total_cmp(&distance(j))
            }).unwrap();
            let mut bat=c.batteries[medoid].clone();
            bat.capacity_mwh=0.0;bat.soc_initial_mwh=0.0;bat.soc_max_mwh=0.0;bat.soc_min_mwh=0.0;bat.power_charge_mw=0.0;bat.power_discharge_mw=0.0;
            for &i in rows {let a=&c.batteries[i];bat.capacity_mwh+=a.capacity_mwh;bat.soc_initial_mwh+=a.soc_initial_mwh;bat.soc_min_mwh+=a.soc_min_mwh;bat.soc_max_mwh+=a.soc_max_mwh;bat.power_charge_mw+=a.power_charge_mw;bat.power_discharge_mw+=a.power_discharge_mw;}
            for &i in rows{share[i]=c.batteries[i].capacity_mwh/bat.capacity_mwh;members[i]=g;}
            for t in 0..c.num_steps {model.market.day_ahead_prices[t][bat.node]=rows.iter().map(|&i|share[i]*c.market.day_ahead_prices[t][c.batteries[i].node]).sum();}
            model.batteries.push(bat);
        }
        Self{model,members,share}
    }
    fn reduce(&self,c:&Challenge,s:&State)->State {
        let n=self.model.num_batteries;let mut socs=vec![0.;n];let mut price=vec![0.;n];let mut action_bounds=vec![(0.,0.);n];
        for (i,&g)in self.members.iter().enumerate(){socs[g]+=s.socs[i];action_bounds[g].0+=s.action_bounds[i].0;action_bounds[g].1+=s.action_bounds[i].1;price[g]+=self.share[i]*s.rt_prices[c.batteries[i].node];}
        let mut rt_prices=s.rt_prices.clone();for (b,v) in self.model.batteries.iter().zip(price){rt_prices[b.node]=v;}
        State{socs,rt_prices,action_bounds,time_step:s.time_step,exogenous_injections:s.exogenous_injections.clone(),total_profit:s.total_profit}
    }
    fn forecast(&self,c:&Challenge,t:usize,src:&[f64],dest:&mut[f64],correct:bool) {
        let h=c.num_steps;
        for (i,&g) in self.members.iter().enumerate(){
            let b=&c.batteries[i];let node=self.model.batteries[g].node;
            let begin=value_idx(i,t,0,h);let peer=value_idx(g,t,0,h);let len=(h+1-t)*S;
            let from=&src[peer..peer+len];let out=&mut dest[begin..begin+len];
            for (j,(from,to))in from.chunks_exact(S).zip(out.chunks_exact_mut(S)).enumerate(){
                let tau=t+j;let bias=if correct && tau<h{
                    let end=(tau+8).min(h);let sum=(tau..end).map(|s|c.market.day_ahead_prices[s][b.node]-self.model.market.day_ahead_prices[s][node]).sum::<f64>();
                    b.efficiency_discharge*sum/(end-tau) as f64
                }else{0.0};
                for k in 0..S {to[k]=from[k]*self.share[i]+bias*(b.soc_max_mwh-b.soc_min_mwh)*k as f64/(S-1) as f64;}
            }
        }
    }
}
fn area_control(c:&Challenge,mode:u8)->Result<Solution>{
    let areas=AreaForecast::make(c,mode);let controller=Planner::new(&areas.model);
    let net=Net::new(c);let h=c.num_steps;let mut tables=vec![0.0;c.num_batteries*(h+1)*S];
    let tables=std::cell::RefCell::new(&mut tables);
    let observe=MODE.with(|v|v.get() & OBSERVED_SHADOW_BIAS!=0);
    c.grid_optimize(&|real,s|{
        let compact=areas.reduce(real,s);let changed=controller.refresh(&areas.model,&compact);
        let mut v=tables.borrow_mut();
        if changed{
            let refined=controller.refined.borrow();let src=refined.as_deref().unwrap_or(&controller.values);
            areas.forecast(real,s.time_step,src,&mut v,mode>=4);
        }
        let mut dual=Vec::new();let action=decide(real,s,&v,&net,observe.then_some(&mut dual))?;
        if !dual.is_empty(){
            let mut grouped=vec![0.;areas.model.num_batteries];
            for (i,&g) in areas.members.iter().enumerate(){grouped[g]+=dual[i]*areas.share[i];}
            controller.observe_live_shadow(&areas.model,&compact,&grouped);
        }
        Ok(action)
    })
}



fn live_cash_features(ch:&Challenge,st:&State,net:&Net,values:&[f64])->[f64;16] {
    let t=st.time_step;let h=ch.num_steps;let mut energy=0.;let mut spot=0.;let mut now=0.;let mut near=0.;let mut later=0.;let mut mark=0.;let mut empty=0.;let mut full=0.;let mut capacity=0.;let mut spread=0.;
    for (i,b) in ch.batteries.iter().enumerate() {
        let w=b.power_discharge_mw;capacity+=w;
        let soc=(st.socs[i]-b.soc_min_mwh)/(b.soc_max_mwh-b.soc_min_mwh);
        energy+=soc*w;empty+=w*if soc<0.15{1.}else{0.};full+=w*if soc>0.85{1.}else{0.};
        let da=ch.market.day_ahead_prices[t][b.node];
        let m=recourse_marginal(ch,values,i,t+1,st.socs[i]);
        now+=w*da;spot+=w*st.rt_prices[b.node];mark+=w*m;
        spread+=w*(st.rt_prices[b.node]-da).abs();
        near+=w*(1..=4).map(|k|ch.market.day_ahead_prices[(t+k*2).min(h-1)][b.node]).sum::<f64>()/4.;
        later+=w*(1..=4).map(|k|ch.market.day_ahead_prices[(t+k*6).min(h-1)][b.node]).sum::<f64>()/4.;
    }
    let z=capacity.max(1.);let soc=energy/z-0.5;let p=spot/z;let da=now/z;let m=mark/z;let phase=(t%96)as f64/96.*std::f64::consts::TAU;
    let congestion=net.possible_lines[t].len()as f64/ch.network.num_lines.max(1)as f64;
    [1.,soc,(p-da)/30.,(p-m)/30.,(near/z-da)/20.,(later/z-da)/25.,empty/z,full/z,
        t as f64/h as f64-0.5,phase.sin(),phase.cos(),congestion,soc*(p-m)/30.,
        spread/z/30.,(da-50.)/30.,if t+40>=h{1.}else{0.}]
}

fn bid_directions(ch:&Challenge,st:&State,feat:&[f64;16],net:&Net,w:&[f64])->Vec<f64> {
    let t=st.time_step;let m=ch.batteries.len();let mut vals=vec![[0.;4];m];let mut mean=[0.;4];
    let mut sum=0.;
    for (i,b) in ch.batteries.iter().enumerate(){
        let cap=b.power_discharge_mw;sum+=cap;
        let soc=(st.socs[i]-b.soc_min_mwh)/(b.soc_max_mwh-b.soc_min_mwh).max(1e-8);
        let da=ch.market.day_ahead_prices[t][b.node];
        let ahead=(1..=3).map(|k|ch.market.day_ahead_prices[(t+4*k).min(ch.num_steps-1)][b.node]).sum::<f64>()/3.;
        vals[i]=[1.,(soc-0.5)*2.4,((ahead-da)/8.).clamp(-2.,2.),((st.rt_prices[b.node]-da-net.premium[t][b.node])/10.).clamp(-2.,2.)];
        for j in 1..4{mean[j]+=cap*vals[i][j];}
    }
    for v in &mut mean[1..]{*v/=sum.max(1.);}
    let mut weights=[0.;4];
    let gain = w[64];
    let threshold = w[65];
    for (group, coefficients) in w[..64].chunks_exact(16).enumerate() {
        let response = coefficients.iter().zip(feat).map(|(beta,x)|beta*x).sum::<f64>();
        if response.abs() > threshold { weights[group] = gain*(0.5*response).tanh(); }
    }
    vals.iter().map(|row|(0..4).map(|j|weights[j]*(row[j]-mean[j])).sum::<f64>().clamp(-6.,6.)).collect()
}

// Estimates the change in whole-episode reward from a six-step shift in the
// fleet quote. Each quote depends only on public day-ahead prices and the
// currently observed state. Network and battery feasibility use the original LP.
fn update_cash_window(ch:&Challenge, st:&State, net:&Net, values:&[f64], mode:usize) {
    let index=st.time_step/6;
    super::super::CASH_WINDOW.with(|window|{
        let mut cached=window.borrow_mut();
        if cached.0!=index {
            let features=live_cash_features(ch,st,net,values);
            let model=if mode==1 { &CASH_STOCK } else { &CASH_SPATIAL };
            cached.1=bid_directions(ch,st,&features,net,model);
            cached.0=index;
        }
    });
}
const CASH_STOCK: [f64; 66] = [4.641997539054899, 1.5475406786943018, -0.2932363529287813, -0.31608535541473987, 0.017895739230338607, -0.8712641957534552, -2.8313020213493902, 2.1865807149964236, 1.313220256733738, -1.0604330335272052, 0.1979638495165387, -3.0032510530032526, 0.9665634936058631, -1.596418136724649, 0.7131232966078607, -1.5042286791774095, 0.3432251779324148, 0.6950792085348213, 0.10514315702972596, 0.39721586121613733, -1.651672627688324, -0.30910023149177873, 1.1847460126678264, -0.9464478509562506, -0.782981843196224, -0.11761108029395219, -0.8097041483771826, -0.9229525368301387, 3.682697682672038, -0.8412378521772408, -0.7259461777892123, 1.8246506040468788, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.2, 0.65];
const CASH_SPATIAL: [f64; 66] = [4.641997539054899, 1.5475406786943018, -0.2932363529287813, -0.31608535541473987, 0.017895739230338607, -0.8712641957534552, -2.8313020213493902, 2.1865807149964236, 1.313220256733738, -1.0604330335272052, 0.1979638495165387, -3.0032510530032526, 0.9665634936058631, -1.596418136724649, 0.7131232966078607, -1.5042286791774095, 0.3432251779324148, 0.6950792085348213, 0.10514315702972596, 0.39721586121613733, -1.651672627688324, -0.30910023149177873, 1.1847460126678264, -0.9464478509562506, -0.782981843196224, -0.11761108029395219, -0.8097041483771826, -0.9229525368301387, 3.682697682672038, -0.8412378521772408, -0.7259461777892123, 1.8246506040468788, -1.468982491375688, 0.25504143094019505, 0.2133239414173383, -0.16589986581793761, -0.8723567918651399, -0.5758712629085289, -1.0121651748579388, 2.1977152847153096, 0.6531622642891207, -0.4640300858854174, 0.5177517373310553, 1.7994948837260258, -1.1407566161514726, -1.2170422204403182, 0.8532662361951234, -0.8573830230498942, -0.2728684641029509, -0.7368423638786208, 0.08526107785613765, -0.31403460486642865, -0.40895097617581505, -0.018080783584089547, -1.2586360097389084, 0.25167698690369106, 0.10268358527110238, -0.287528296239324, -0.39503335217241875, 1.0588158378911559, -0.3091550449283914, 0.027327427130671024, 0.294596996072239, -1.4133599719551302, 0.7, 0.4];



fn match_value_curves(ch:&Challenge,net:&Net,delivery:&[(f64,f64)],pi:&[f64],conditional:&[f64],start:usize,end:usize,ends:Option<&[usize]>)->Vec<(usize,f64,f64)>{
    let h=ch.num_steps;let m=ch.batteries.len();
    let threshold=1.8;
    let mut result=Vec::with_capacity(m);let mut data:Vec<([f64;12],[f64;12],[f64;12])>=Vec::with_capacity(m);let mut reps=Vec::<usize>::new();
    for (i,b) in ch.batteries.iter().enumerate(){
        let stop=ends.map_or(end,|e|e[i]);let mut price=[0.;12];let mut allowed=[0.;12];let mut load=[0.;12];
        if stop<=start{result.push((i,0.,0.));data.push((price,allowed,load));continue;}
        for j in 0..12 {
            let t=start+j*(stop-1-start)/11;let off=i*h+t;
            price[j]=ch.market.day_ahead_prices[t][b.node]+net.premium[t][b.node]-pi.get(off).copied().unwrap_or(0.)/DT;
            allowed[j]=delivery[off].0-delivery[off].1;load[j]=conditional.get(off).copied().unwrap_or(0.);
        }
        let mut best=(i,0.,0.);let mut limit=threshold;
        for &k in &reps {
           let other=&ch.batteries[k];if ends.map_or(end,|e|e[k])!=stop{continue;}
           let power=(b.power_charge_mw/b.capacity_mwh-other.power_charge_mw/other.capacity_mwh).abs()+
                     (b.power_discharge_mw/b.capacity_mwh-other.power_discharge_mw/other.capacity_mwh).abs();
           let efficiency=(b.efficiency_charge-other.efficiency_charge).abs()+(b.efficiency_discharge-other.efficiency_discharge).abs();
           if power>0.025*threshold || efficiency>0.015*threshold {continue;}
           let (p2,a2,l2)=&data[k];
           let first=(0..6).map(|j|price[j]-p2[j]).sum::<f64>()/6.;
           let last=(6..12).map(|j|price[j]-p2[j]).sum::<f64>()/6.;
           let mut shape=0.;for j in 0..12{let level=first+(last-first)*(j as f64/11.);shape+=(price[j]-p2[j]-level).abs()+1.3*(allowed[j]-a2[j]).abs()+0.25*(load[j]-l2[j]).abs();}
           let distance=shape/12.+0.10*(first.abs()+last.abs())+20.*power+35.*efficiency;
           if distance<limit{best=(k,first,last);limit=distance;}
        }
        if best.0==i{reps.push(i);}
        result.push(best);data.push((price,allowed,load));
    }
    result
}



// Marginal stored-energy value uses known day-ahead prices, current state and the causal value table.
fn inventory_features(c:&Challenge,net:&Net,values:&[f64],i:usize,t:usize,soc:f64,fleet:f64)->([f64;16],f64){
    let b=&c.batteries[i];let day=&c.market.day_ahead_prices;let n=c.num_steps;let p=day[t][b.node];let x=(soc-b.soc_min_mwh)/(b.soc_max_mwh-b.soc_min_mwh)-0.5;
    let slope=recourse_marginal(c,values,i,t,soc);let span=0.14*b.capacity_mwh;
    let left=recourse_marginal(c,values,i,t,(soc-span).max(b.soc_min_mwh));let right=recourse_marginal(c,values,i,t,(soc+span).min(b.soc_max_mwh));
    let dif=|k:usize|(day[(t+k).min(n-1)][b.node]-p)/25.;
    let near=(dif(2)+dif(5)+dif(9))/3.;let far=(dif(14)+dif(22)+dif(34))/3.;
    let premium=net.premium[t][b.node];let residual=(slope-p-premium)/30.;let tail=(1.-(n-t)as f64/36.).max(0.);
    ([1.,x,x*x*x*4.,(p-50.)/35.,residual,(left-right)/30.,near,far,fleet,x*fleet,premium/12.,
        tail,tail*x,near*x,far*x,((b.efficiency_charge*b.efficiency_discharge)-0.82)*6.],slope)
}
fn fleet_stock(c:&Challenge,s:&State)->f64 {
    let (mut e,mut cap)=(0.,0.);for (b,x) in c.batteries.iter().zip(&s.socs){e+=x-b.soc_min_mwh;cap+=b.soc_max_mwh-b.soc_min_mwh;} e/cap.max(1e-8)-0.5
}



// Spend the second trajectory's budget in disjoint economic periods. All
// snapshots below belong to the first synthetic pilot, not to future observations.
fn staggered_prices94(ch:&Challenge, start:&State, values:&[f64], net:&Net,
        hints:&mut [Vec<(usize,usize)>], prior:&[f64], profile:u8, mode:usize)->Vec<f64>{
    let h=ch.num_steps;
    let m=ch.batteries.len();
    let proxy=if profile>=3{profile}else{0};
    let mut inventories=Vec::with_capacity(h*m);
    let mut first=congestion_prices_seeded(ch,start,values,net,hints,1,0,Some(&mut inventories),None,proxy,None);
    if inventories.len()!=h*m{return first;}
    let width=12;
    let mut windows=Vec::new();
    for lo in (0..h).step_by(width){
        let hi=(lo+width).min(h);
        let mut risk=0.0;
        for (i,b) in ch.batteries.iter().enumerate(){
            for t in lo..hi{
                let x=first[i*h+t];
                let d=(x-prior[i*h+t]).abs();
                let span=b.soc_max_mwh-b.soc_min_mwh;
                let soc=((inventories[t*m+i]-b.soc_min_mwh)/span.max(1e-8)).clamp(0.,1.);
                let urgency=0.5+2.*soc.min(1.-soc);
                risk+=b.power_discharge_mw*(d+0.25*x.abs())*urgency;
            }
        }
        windows.push((lo,hi,risk));
    }
    let mut selected=Vec::new();
    if mode==1 || mode==2 || mode==6 {
        // Each quarter of the horizon gets one or two independent blocks.
        for area in windows.chunks(4) {
            let mut local=area.to_vec();
            local.sort_by(|x,y|y.2.total_cmp(&x.2).then(x.0.cmp(&y.0)));
            selected.extend(local.into_iter().take(if mode==2{2}else{1}));
        }
    }else if mode==3 || mode==4 {
        windows.sort_by(|x,y|y.2.total_cmp(&x.2).then(x.0.cmp(&y.0)));
        selected.extend(windows.into_iter().take(if mode==4{8}else{4}));
    }else{
        selected.extend(windows.into_iter().enumerate().filter_map(|(i,b)|(i%4==1).then_some(b)));
    }
    selected.sort_by_key(|x|x.0);
    let mut corrections=vec![0.;h*m];
    let mut measured=vec![false;h];
    for (lo,hi,_) in selected {
        let mut state=start.clone();
        if lo>0{
            state.time_step=lo;
            state.rt_prices=pilot_price94(ch,net,lo,2,0);
            state.exogenous_injections.clone_from(&ch.exogenous_injections[lo]);
            state.socs.copy_from_slice(&inventories[lo*m..(lo+1)*m]);
            for (i,b) in ch.batteries.iter().enumerate(){
                let level=state.socs[i];
                let charge=(b.soc_max_mwh-level).max(0.)/(b.efficiency_charge*DT);
                let sell=(level-b.soc_min_mwh).max(0.)*b.efficiency_discharge/DT;
                state.action_bounds[i]=(-charge.min(b.power_charge_mw),sell.min(b.power_discharge_mw));
            }
        }
        let second=congestion_prices_seeded(ch,&state,values,net,hints,2,0,None,None,proxy,Some(hi));
        measured[lo..hi].fill(true);
        for i in 0..m { for t in lo..hi{ corrections[i*h+t]=0.5*(second[i*h+t]-first[i*h+t]); } }
    }
    for i in 0..m{
        for t in 0..h{
            let idx=i*h+t;
            if measured[t]{first[idx]+=corrections[idx];}
            else if mode==6{
                let mut sum=0.;
                let mut weight=0.;
                for k in t.saturating_sub(10)..(t+11).min(h){
                    if measured[k]{
                        let w=(11-t.abs_diff(k)) as f64;
                        sum+=w*corrections[i*h+k];weight+=w;
                    }
                }
                if weight>0.{first[idx]+=0.35*sum/weight;}
            }
        }
    }
    first
}



const NORMAL_MEANS:[f64;128]=[-2.7501111994963452e+00,-2.2745048686414604e+00,-2.0676318472451345e+00,-1.9242151929199167e+00,-1.8121915334737448e+00,-1.7192058004102768e+00,-1.6390930342426981e+00,-1.5683056643062252e+00,-1.5046046481746962e+00,-1.4464814385014031e+00,-1.3928688083043221e+00,-1.3429825324720697e+00,-1.2962285496089927e+00,-1.2521454880719451e+00,-1.2103674847352466e+00,-1.1705992382830346e+00,-1.1325987486509628e+00,-1.0961650563578229e+00,-1.0611293329955838e+00,-1.0273482768657578e+00,-9.9469913072496075e-01,-9.6307586417554514e-01,-9.3238620735922051e-01,-9.0254931698380148e-01,-8.7349391888262529e-01,-8.4515681443624413e-01,-8.1748166816255219e-01,-7.9041801496166841e-01,-7.6392044068731857e-01,-7.3794790075663974e-01,-7.1246314963533786e-01,-6.8743226008695035e-01,-6.6282421562898974e-01,-6.3861056310191455e-01,-6.1476511491357089e-01,-5.9126369257888067e-01,-5.6808390477909165e-01,-5.4520495442690053e-01,-5.2260747022349996e-01,-5.0027335898976844e-01,-4.7818567569377324e-01,-4.5632850861220775e-01,-4.3468687748243245e-01,-4.1324664284356594e-01,-3.9199442504526821e-01,-3.7091753163361219e-01,-3.5000389201496301e-01,-3.2924199845693713e-01,-3.0862085261868860e-01,-2.8812991691302559e-01,-2.6775907009640387e-01,-2.4749856656110661e-01,-2.2733899887001807e-01,-2.0727126313066765e-01,-1.8728652685248076e-01,-1.6737619897133252e-01,-1.4753190175978431e-01,-1.2774544437012059e-01,-1.0800879778169525e-01,-8.8314070944386161e-02,-6.8653487927713502e-02,-4.9019365898070877e-02,-2.9404093759424814e-02,-9.8001113005336659e-03,9.8001113005336659e-03,2.9404093759424814e-02,4.9019365898070877e-02,6.8653487927713502e-02,8.8314070944386161e-02,1.0800879778169525e-01,1.2774544437012059e-01,1.4753190175978431e-01,1.6737619897133252e-01,1.8728652685248076e-01,2.0727126313066765e-01,2.2733899887001807e-01,2.4749856656110661e-01,2.6775907009640387e-01,2.8812991691302559e-01,3.0862085261868860e-01,3.2924199845693713e-01,3.5000389201496301e-01,3.7091753163361219e-01,3.9199442504526821e-01,4.1324664284356594e-01,4.3468687748243245e-01,4.5632850861220775e-01,4.7818567569377324e-01,5.0027335898976844e-01,5.2260747022349996e-01,5.4520495442690053e-01,5.6808390477909165e-01,5.9126369257888067e-01,6.1476511491357089e-01,6.3861056310191455e-01,6.6282421562898974e-01,6.8743226008695035e-01,7.1246314963533786e-01,7.3794790075663974e-01,7.6392044068731857e-01,7.9041801496166841e-01,8.1748166816255219e-01,8.4515681443624413e-01,8.7349391888262529e-01,9.0254931698380148e-01,9.3238620735922051e-01,9.6307586417554514e-01,9.9469913072496075e-01,1.0273482768657578e+00,1.0611293329955838e+00,1.0961650563578229e+00,1.1325987486509628e+00,1.1705992382830346e+00,1.2103674847352466e+00,1.2521454880719451e+00,1.2962285496089927e+00,1.3429825324720697e+00,1.3928688083043221e+00,1.4464814385014031e+00,1.5046046481746962e+00,1.5683056643062252e+00,1.6390930342426981e+00,1.7192058004102768e+00,1.8121915334737448e+00,1.9242151929199167e+00,2.0676318472451345e+00,2.2745048686414604e+00,2.7501111994963452e+00];

#[inline]
fn scenario_bits95(mut x:u64)->u64{
    x=(x^(x>>30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x=(x^(x>>27)).wrapping_mul(0x94d049bb133111eb);
    x^(x>>31)
}
#[inline]
fn normal_scenario95(time:usize,stream:u64)->f64{
    let key=scenario_bits95((time as u64/16)^stream.wrapping_mul(0x9e3779b97f4a7c15));
    let phase=time%16;
    let coarse=(((key>>12)as usize|1).wrapping_mul(phase).wrapping_add(key as usize))&15;
    let fine=((key>>(16+3*(phase%12))) as usize)&7;
    NORMAL_MEANS[8*coarse+fine]
}



fn nonlinear_stock96(x:&[f64;16],mode:usize)->f64{
 let raw=if mode<=3 {-1.007967563e+00*(x[0]) + 1.632825200e+00*(x[1]) + -7.172314480e-01*(x[2]) + 3.116307550e-01*(x[3]) + -1.553084446e+00*(x[4]) + -7.375965630e-01*(x[5]) + -1.214718920e-01*(x[6]) + 3.294603150e-01*(x[7]) + -3.073284731e+00*(x[8]) + 5.733132965e+00*(x[9]) + -1.557519016e+00*(x[10]) + -1.596662450e+00*(x[11]) + 6.477239660e-01*(x[12]) + 2.189690746e+00*(x[13]) + 1.902406079e+00*(x[14]) + -1.750237172e+00*(x[15]) + -4.499340301e+00*(x[4].max(0.).powi(2)) + -1.694646782e+00*(x[4]*x[4]*x[1]) + 1.217845366e+00*(x[1]*x[4])}else{-1.154556589e+00*(x[0]) + 2.392230681e+00*(x[1]) + -2.116527614e+00*(x[2]) + 4.417790890e-01*(x[3]) + -2.051226998e+00*(x[4]) + -7.011341420e-01*(x[5]) + -3.960206150e-01*(x[6]) + 9.326861220e-01*(x[7]) + -6.179483481e+00*(x[8]) + 1.270995171e+01*(x[9]) + -2.241466639e+00*(x[10]) + -3.655316737e+00*(x[11]) + 1.569089633e+00*(x[12]) + 2.563275862e+00*(x[13]) + 1.768505829e+00*(x[14]) + -2.004774691e+00*(x[15]) + -5.562197672e+00*(x[4].max(0.).powi(2)) + -3.103814231e+00*(x[4]*x[4]*x[1]) + 7.942723580e-01*(x[4]*x[6]) + 1.051332676e+00*(x[1]*x[4]) + 2.129612308e+00*(x[5]*x[7]) + -2.380395257e+00*(x[11]*x[5]) + -2.155714396e+00*(x[3]*x[6]) + 1.236896108e+00*(x[1]*x[5])};
 let gain=match mode%3 {1=>0.08,2=>0.16,_=>0.28};
 gain*raw.clamp(-14.,14.)
}


    };
}
