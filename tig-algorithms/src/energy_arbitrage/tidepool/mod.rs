// Tidepool. A marginal storage model with periodic, state-conditioned repricing.
// The only observations come from the State passed to the single policy callback.
use anyhow::Result;
use serde_json::{Map, Value};
use std::cell::{RefCell, RefMut};
use tig_challenges::energy_arbitrage::*;
use constants::*;

mod clearing;
mod horizon;
mod pilot;
mod pool;
mod value;

use clearing::{Bid, Clearing};
use pool::Pool;
use value::{Fit, Law};

const PILOT_CELLS: usize = 24;
const REFRESH_INTERVAL: usize = 6;

struct Config {
    cells: usize,
    rounds: usize,
    paths: usize,
    draws: usize,
    reach: usize,
    end: usize,
    power: f64,
    pool: f64,
    room: f64,
    beta: f64,
    level: f64,
    adapt: bool,
    lean: bool,
}

impl Config {
    fn new(m: usize, steps: usize) -> Self {
        let large = m >= 60;
        // The only 100-unit, 192-step track is Capstone.
        let lean = (m, steps) == (100, 192);
        Self {
            cells: if lean { 12 } else if m <= 10 { 48 } else { 24 },
            rounds: if lean { 0 } else if large { 3 } else { 4 },
            paths: if large { 4 } else { 8 },
            draws: if lean { 0 } else if large { 4 } else { 6 },
            reach: if large { 12 } else { 16 },
            end: if lean { 0 } else if large { 3 } else { 5 },
            power: if large { 0.75 } else if m >= 40 { 0.77 } else { 0.95 },
            pool: if lean { 0.30 } else if large { 0.25 } else { 0.18 },
            room: if lean { 0.75 } else if large { 1.10 } else { 0.95 },
            beta: if large { 0.60 } else { 0.45 },
            level: if large { 0.83 } else { 0.90 },
            adapt: large,
            lean,
        }
    }
}

#[derive(Default)]
struct Site {
    node: usize,
    members: Vec<usize>,
    cap: f64,
    span: f64,
    mw: f64,
    deg: f64,
}

impl Site {
    // e is the energy above the lower SOC limit, in MWh.
    fn bounds(&self, e: f64) -> (f64, f64) {
        let buy = (self.span - e).max(0.0) / (ETA_CHARGE * DELTA_T);
        let sell = e.max(0.0) * ETA_DISCHARGE / DELTA_T;
        (-self.mw.min(buy), self.mw.min(sell))
    }

    // A pilot uses the average marginal value on each side of zero.
    // Real dispatch retains every reachable SOC knot, plus the kink at zero.
    fn bid(&self, e: f64, price: f64, slopes: &[f64], coarse: bool, bid: &mut Bid) {
        let (lo, hi) = self.bounds(e);
        let step = self.span / slopes.len() as f64;
        bid.start(lo);
        let sides = [
            (lo, 0.0, ETA_CHARGE, price + KAPPA_TX),
            (0.0, hi, 1.0 / ETA_DISCHARGE, price - KAPPA_TX),
        ];
        for (a, b, factor, p) in sides {
            if a + 1e-10 >= b { continue; }
            let mut x = a;
            let start = ((e - a * DELTA_T * factor) / step).ceil() as usize;
            let mut area = 0.0;
            for k in (0..start.min(slopes.len())).rev() {
                let y = ((e - step * k as f64) / (DELTA_T * factor)).min(b);
                if y <= x { continue; }
                let slope = p - factor * slopes[k] - self.deg * DELTA_T * (x + y);
                if coarse {
                    area += (y - x) * slope;
                } else {
                    bid.push(y, slope);
                }
                x = y;
                if x >= b { break; }
            }
            if coarse { bid.push(b, area / (b - a)); }
        }
    }
}

struct Grid<'a> {
    ch: &'a Challenge,
    sites: Vec<Site>,
    rows: Vec<Vec<f64>>,
    candidates: Vec<Vec<usize>>,
    occupied: Vec<bool>,
    market: RefCell<clearing::Market>,
    base: Vec<Vec<f64>>,
    limits: Vec<f64>,
    prob: Vec<Vec<f64>>,
    line_p: Vec<Vec<f64>>,
    max_power: Vec<Vec<(f64, f64)>>,
    cfg: Config,
}

impl<'a> Grid<'a> {
    fn new(ch: &'a Challenge) -> Self {
        let net = &ch.network;
        let mut sites: Vec<Site> = Vec::new();
        // Proportional sharing preserves equal normalized SOC at a bus.
        // The sum of the individual quadratic penalties then has coefficient
        // KAPPA_DEG * number_of_members / sum(capacity)^2.
        for (i, b) in ch.batteries.iter().enumerate() {
            let j = sites.iter().position(|s| s.node == b.node).unwrap_or(sites.len());
            if j == sites.len() {
                sites.push(Site { node: b.node, ..Site::default() });
            }
            let s = &mut sites[j];
            s.members.push(i);
            s.cap += b.capacity_mwh;
            s.span += b.soc_max_mwh - b.soc_min_mwh;
            s.mw += b.power_discharge_mw;
            s.deg = KAPPA_DEG * s.members.len() as f64 / s.cap.powi(2);
        }
        let rows: Vec<Vec<f64>> = net.ptdf.iter()
            .map(|r| sites.iter().map(|s| r[s.node]).collect()).collect();
        let base: Vec<_> = ch.exogenous_injections.iter().map(|x| net.compute_flows(x)).collect();
        let limits: Vec<_> = net.flow_limits.iter().map(|x| x - 1e-6).collect();
        let mut prob = vec![vec![0.0; net.num_nodes]; ch.num_steps];
        let mut line_p = vec![vec![0.0; net.num_lines]; ch.num_steps];
        // Conditional flag probabilities. At t=0 all flags are off.
        for t in 1..ch.num_steps {
            for (l, &(a, b)) in net.lines.iter().enumerate() {
                let threshold = net.congestion_threshold * net.flow_limits[l];
                let p = (base[t-1][l].abs() / threshold).powi(10).min(1.0);
                line_p[t][l] = p;
                for node in [a, b] {
                    prob[t][node] += p * (1.0 - prob[t][node]);
                }
            }
        }

        // Even with all other sites counteracting this injection, a single
        // dominant PTDF can impose a hard, time-specific power bound.
        let unbounded = (f64::INFINITY, f64::INFINITY);
        let mut max_power = vec![vec![unbounded; sites.len()]; ch.num_steps];
        let mut candidates = vec![Vec::new(); ch.num_steps];
        for (l, row) in rows.iter().enumerate() {
            let radius: f64 = sites.iter().zip(row).map(|(s, x)| s.mw * x.abs()).sum();
            // Omit rows that cannot bind anywhere in the full nameplate box.
            for (list, flows) in candidates.iter_mut().zip(&base) {
                if radius + flows[l].abs() + 1e-5 >= limits[l] { list.push(l); }
            }
            for (i, s) in sites.iter().enumerate() {
                let reach = row[i].abs();
                if reach < 1e-8 || 2.0 * reach * s.mw <= radius { continue; }
                let room = radius - reach * s.mw + limits[l];
                for t in 0..ch.num_steps {
                    let f = base[t][l] * row[i].signum();
                    let b = &mut max_power[t][i];
                    b.0 = b.0.min((room + f) / reach);
                    b.1 = b.1.min((room - f) / reach);
                }
            }
        }
        let cfg = Config::new(ch.num_batteries, ch.num_steps);
        let mut occupied = vec![false; net.num_nodes];
        for s in &sites { occupied[s.node] = true; }
        let market = RefCell::new(clearing::Market::begin(vec![Bid::default(); sites.len()]));
        Self { ch, sites, rows, base, limits, prob, line_p, max_power, cfg,
               candidates, occupied, market }
    }

    fn compile(&self, fit: &[Vec<Fit>], cells: usize) -> Vec<Vec<f64>> {
        let mut out = vec![vec![0.0; self.sites.len() * cells]; self.ch.num_steps + 1];
        self.block(&mut out, fit, cells, 0, self.ch.num_steps);
        out
    }

    // The row at hi is the boundary condition for this subproblem.
    fn block(&self, out: &mut [Vec<f64>], fit: &[Vec<Fit>], cells: usize, lo: usize, hi: usize) {
        let mut law = Law::new(&self.ch.market.params);
        let mut gain = vec![0.0; cells + 1];
        for t in (lo..hi).rev() {
            let (left, right) = out.split_at_mut(t + 1);
            for (i, s) in self.sites.iter().enumerate() {
                let price = self.ch.market.day_ahead_prices[t][s.node];
                let section = i*cells..(i+1)*cells;
                let continuation = &right[0][section.clone()];
                let ceiling = continuation[0] / ETA_DISCHARGE + KAPPA_TX
                    + 2.0 * s.deg * DELTA_T * s.mw + 1e-7;
                let atoms = if self.cfg.lean {
                    law.compact(price, self.prob[t][s.node])
                } else {
                    law.prices(price, self.prob[t][s.node], fit[t - lo][i], ceiling)
                };
                let nominal = if s.node == self.ch.network.slack_bus {
                    s.mw
                } else {
                    s.mw * self.cfg.power
                };
                let p = fit[t - lo][i].capacity;
                let (a, b) = self.max_power[t][i];
                let buy = (nominal * (1.0 + p[0])).min(s.mw).min(a);
                let sell = (nominal * (1.0 + p[1])).min(s.mw).min(b);
                value::backward(s, continuation, &mut left[t][section],
                                atoms, (buy, sell), &mut gain);
            }
        }
    }

    fn clear(&self, t: usize, e: &[f64], prices: &[f64], v: &[f64], coarse: bool)
             -> RefMut<'_, Clearing> {
        let mut m = self.market.borrow_mut();
        let n = self.sites.len();
        for (i, (s, row)) in self.sites.iter().zip(v.chunks_exact(v.len() / n)).enumerate() {
            s.bid(e[i], prices[s.node], row, coarse, &mut m.bids[i]);
        }
        m.auction(&self.rows, &self.base[t], &self.limits, &self.candidates[t]);
        RefMut::map(m, |m| &mut m.result)
    }

    fn dispatch(&self, st: &State, active: &mut [Vec<f64>], fixed: &[Vec<f64>],
                fit: &[Vec<Fit>], pool: &Pool) -> Result<Vec<f64>> {
        let t = st.time_step;
        let e: Vec<f64> = self.sites.iter().map(|s| s.members.iter()
            .map(|&i| st.socs[i] - self.ch.batteries[i].soc_min_mwh).sum()).collect();
        let left = self.ch.num_steps - t;
        if self.cfg.draws != 0 && t % REFRESH_INTERVAL == 0 && left > self.cfg.end {
            self.refresh(t, &e, &st.rt_prices, active, fixed, fit);
        }
        let plan = if (2..=self.cfg.end).contains(&left) {
            self.endgame(st, &e, left)
        } else {
            None
        };
        let action = plan.unwrap_or_else(|| {
            let mut v = if self.cfg.lean { &fixed[t + 1] } else { &active[t + 1] }.clone();
            let delta = pool.correction(self, t + 1, &e, &v);
            for (s, row) in self.sites.iter().zip(v.chunks_exact_mut(self.cfg.cells)) {
                if s.node != self.ch.network.slack_bus {
                    for x in row { *x = (*x + delta).max(0.0); }
                }
            }
            self.clear(t, &e, &st.rt_prices, &v, false).action.clone()
        });
        self.guarded(st, action)
    }

    fn guarded(&self, st: &State, action: Vec<f64>) -> Result<Vec<f64>> {
        let mut u = vec![0.0; self.ch.num_batteries];
        for (s, x) in self.sites.iter().zip(action) {
            for &i in &s.members {
                let (lo, hi) = st.action_bounds[i];
                let mw = x * self.ch.batteries[i].capacity_mwh / s.cap;
                u[i] = if mw.is_finite() { mw.clamp(lo, hi) } else { 0.0 };
            }
        }
        // Zero lies in every action box. Its exogenous flow is within 85%
        // of every limit, so interpolation towards it preserves SOC bounds.
        let net = &self.ch.network;
        let flows = |a: &[f64]| net.compute_flows(&self.ch.compute_total_injections(st, a));
        let mut f = flows(&u);
        let mut scale = 1.0_f64;
        for (l, &x) in f.iter().enumerate() {
            if x.abs() > self.limits[l] {
                let zero = self.base[st.time_step][l];
                let cap = (self.limits[l] * x.signum() - zero) / (x - zero);
                scale = scale.min(cap.clamp(0.0, 1.0));
            }
        }
        // The solver already leaves a 1e-6 interior buffer. In lean mode
        // a sub-buffer overshoot needs only the official feasibility check.
        if scale < 1.0 && (!self.cfg.lean || net.verify_flows(&f).is_err()) {
            for a in &mut u { *a *= scale * (1.0 - 1e-10); }
            f = flows(&u);
        }
        if !f.iter().all(|x| x.is_finite()) || net.verify_flows(&f).is_err() {
            u.fill(0.0);
            net.verify_flows(&flows(&u))?;
        }
        Ok(u)
    }
}

pub fn solve_challenge(
    challenge: &Challenge,
    save_solution: &dyn Fn(&Solution) -> Result<()>,
    _hyperparameters: &Option<Map<String, Value>>,
) -> Result<()> {
    let grid = Grid::new(challenge);
    let (fit, loss) = grid.estimate();
    let pool = Pool::new(&grid, &loss);
    let fixed = grid.compile(&fit, grid.cfg.cells);
    let active = RefCell::new(if grid.cfg.lean { Vec::new() } else { fixed.clone() });
    let solution = challenge.grid_optimize(&|_, state| {
        grid.dispatch(state, &mut active.borrow_mut(), &fixed, &fit, &pool)
    })?;
    save_solution(&solution)
}

pub fn help() {
    println!("Tidepool uses marginal storage values and network bid clearing. No parameters.");
}
