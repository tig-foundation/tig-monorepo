// UCRH Stage 020 Clean-Room CPU Solver v6 for TIG c008 Energy Arbitrage
// Architecture:
//   1. Fast exact concave-early-exit 1D Bellman SDP over SOC grid with 5-node Gauss-Hermite +
//      4-bin stratified Pareto jump quadrature + exact 2-branch congestion premium split.
//   2. Damped congestion-pricing fixed point (supports plain DA, E[RT], or 3-scenario spatial-shock
//      rollouts via `rollout_mode`) using Bounded-Variable Dual Simplex with lazy line cuts.
//   3. Stochastic centered fleet-scarcity correction: (fleet_mu_constrained - fleet_mu_unconstrained)
//      computed under identical stochastic price quadrature (zero deterministic/stochastic bias).
//   4. Exact online Step LP (stride=1 + exact 1D interior optimum breakpoint) + Receding-Horizon
//      Multi-Step Endgame LP over the final `endgame_steps` steps (exact $0 terminal value, joint
//      multi-step SOC & line-flow coordination).
//   5. Strict inward Q_U=0.01 quantization + verify_flows feasibility guard + 100% determinism.
// TIG's UI uses the pattern `tig_challenges::<challenge_name>` to automatically detect your algorithm's challenge.
use anyhow::Result;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use tig_challenges::energy_arbitrage::*;

#[derive(Serialize, Deserialize)]
pub struct Hyperparameters {
    pub soc_bins: Option<usize>,
    pub cong_rounds: Option<usize>,
    pub cong_smooth: Option<usize>,
    pub rollout_mode: Option<usize>,
    pub deliver_floor: Option<f64>,
    pub salvage_frac: Option<f64>,
    pub fleet_weight: Option<f64>,
    pub endgame_steps: Option<usize>,
    pub shift_scale: Option<f64>,
}

pub fn help() {
    println!("ucrh_ea_s020_v6: Fast Exact SDP + Multi-Scenario Congestion Pricing + Multi-Step Endgame LP.");
}

#[inline]
fn quantize_inward(u: f64, lo: f64, hi: f64) -> f64 {
    let q = constants::Q_U;
    let clamped = u.clamp(lo, hi);
    let mut snapped = (clamped / q).trunc() * q;
    if snapped < lo {
        snapped = (lo / q).ceil() * q;
    }
    if snapped > hi {
        snapped = (hi / q).floor() * q;
    }
    if snapped < lo || snapped > hi || !snapped.is_finite() || snapped.abs() < 1e-12 {
        0.0
    } else {
        snapped
    }
}

/// Fast exact 1D Bellman step exploiting piecewise-linear V_next and quadratic degradation.
/// Uses precomputed marginal slopes `mu[k] = (v_next[k+1] - v_next[k]) / ds`.
#[inline]
fn solve_battery_1d_fast(
    bat: &Battery,
    soc: f64,
    lo: f64,
    hi: f64,
    eff_price: f64,
    v_next: &[f64],
    mu_next: &[f64],
    bins: usize,
    ds: f64,
    inv_ds: f64,
    a: f64,
) -> (f64, f64) {
    let dt = constants::DELTA_T;
    let kappa_tx = constants::KAPPA_TX;
    let s_min = bat.soc_min_mwh;
    let s_max = bat.soc_max_mwh;
    let eta_c = bat.efficiency_charge;
    let eta_d = bat.efficiency_discharge;
    let two_a = 2.0 * a;

    let pos0 = ((soc - s_min) * inv_ds).clamp(0.0, bins as f64);
    let idx0 = (pos0.floor() as usize).min(bins - 1);
    let w0 = pos0 - (idx0 as f64);
    let mut best_u = 0.0_f64;
    let mut best_val = v_next[idx0] * (1.0 - w0) + v_next[idx0 + 1] * w0;

    let eval_u = |u: f64| -> f64 {
        let abs_u = u.abs();
        let next_soc = bat.apply_action_to_soc(u, soc);
        let pos = ((next_soc - s_min) * inv_ds).clamp(0.0, bins as f64);
        let idx = (pos.floor() as usize).min(bins - 1);
        let w = pos - (idx as f64);
        let cont = v_next[idx] * (1.0 - w) + v_next[idx + 1] * w;
        u * eff_price * dt - kappa_tx * abs_u * dt - a * u * u + cont
    };

    // Discharge branch (u > 0): check slope at u = 0+ first
    let dis_net = eff_price - kappa_tx;
    if hi > 1e-9 {
        let k_end = if pos0 > 0.0 && pos0 < (bins as f64) - 1e-12 && (pos0 - pos0.floor()).abs() < 1e-12 && idx0 > 0 {
            idx0 - 1
        } else {
            idx0
        };
        if dis_net * eta_d > mu_next[k_end] - 1e-6 {
            let s_lo_reach = (soc - hi * dt / eta_d).max(s_min);
            let k_start = (((s_lo_reach - s_min) * inv_ds).floor() as usize).min(k_end);
            let mut k = k_end;
            loop {
                let seg_s_lo = s_min + (k as f64) * ds;
                let seg_s_hi = seg_s_lo + ds;
                let u_min_seg = ((soc - seg_s_hi) * eta_d / dt).max(0.0).min(hi);
                let u_max_seg = ((soc - seg_s_lo) * eta_d / dt).max(0.0).min(hi);
                if u_max_seg >= u_min_seg - 1e-12 {
                    let lin = (dis_net - mu_next[k] / eta_d) * dt;
                    let u_raw = lin / two_a;
                    let u_cand = u_raw.clamp(u_min_seg, u_max_seg);
                    let val = eval_u(u_cand);
                    if val > best_val {
                        best_val = val;
                        best_u = u_cand;
                    }
                    // Concavity early exit once derivative at segment lower edge is non-positive
                    if u_raw <= u_min_seg + 1e-9 && k < k_end {
                        break;
                    }
                }
                if k <= k_start {
                    break;
                }
                k -= 1;
            }
            return (best_u, best_val);
        }
    }

    // Charge branch (u < 0): only possible if discharge wasn't profitable
    if lo < -1e-9 {
        let max_c = -lo;
        let chg_cost = eff_price + kappa_tx;
        if mu_next[idx0] * eta_c > chg_cost - 1e-6 {
            let s_hi_reach = (soc + max_c * eta_c * dt).min(s_max);
            let k_end = (((s_hi_reach - s_min) * inv_ds).floor() as usize).min(bins - 1);
            for k in idx0..=k_end {
                let seg_s_lo = s_min + (k as f64) * ds;
                let seg_s_hi = seg_s_lo + ds;
                let c_min_seg = ((seg_s_lo - soc) / (eta_c * dt)).max(0.0).min(max_c);
                let c_max_seg = ((seg_s_hi - soc) / (eta_c * dt)).max(0.0).min(max_c);
                if c_max_seg < c_min_seg - 1e-12 {
                    continue;
                }
                let lin = (mu_next[k] * eta_c - chg_cost) * dt;
                let c_raw = lin / two_a;
                let c_cand = c_raw.clamp(c_min_seg, c_max_seg);
                let u_cand = -c_cand;
                let val = eval_u(u_cand);
                if val > best_val {
                    best_val = val;
                    best_u = u_cand;
                }
                if c_raw <= c_min_seg + 1e-9 && k > idx0 {
                    break;
                }
            }
        }
    }

    (best_u, best_val)
}

struct SegVar {
    bat: usize,
    sign: f64,
    ub: f64,
    obj: f64,
}

fn build_step_segments(
    ch: &Challenge,
    socs: &[f64],
    bounds: &[(f64, f64)],
    prices: &[f64],
    v_next_all: &[&[f64]],
    bins: usize,
    stride: usize,
    fleet_mu_shift: f64,
    include_opt_bp: bool,
) -> Vec<SegVar> {
    let dt = constants::DELTA_T;
    let kappa_tx = constants::KAPPA_TX;
    let kappa_deg = constants::KAPPA_DEG;
    let m = ch.num_batteries;
    let mut vars = Vec::with_capacity(m * 8);

    for b in 0..m {
        let bat = &ch.batteries[b];
        let soc = socs[b];
        let (lo, hi) = bounds[b];
        let price = prices[b];
        let v_next = v_next_all[b];
        let s_min = bat.soc_min_mwh;
        let s_max = bat.soc_max_mwh;
        let span = (s_max - s_min).max(1e-9);
        let ds = span / (bins as f64);
        let inv_ds = 1.0 / ds;
        let eta_c = bat.efficiency_charge;
        let eta_d = bat.efficiency_discharge;
        let a = kappa_deg * (dt * dt) / (bat.capacity_mwh * bat.capacity_mwh).max(1e-9);

        // Optional exact interior optimum breakpoint (captures exact concave peak even within 1 SOC bin)
        let mut opt_u = 0.0_f64;
        if include_opt_bp {
            let mut mu_loc = vec![0.0_f64; bins];
            for k in 0..bins {
                mu_loc[k] = (v_next[k + 1] - v_next[k]) * inv_ds;
            }
            let (u_star, _) = solve_battery_1d_fast(
                bat,
                soc,
                lo,
                hi,
                price - fleet_mu_shift / eta_d,
                v_next,
                &mu_loc,
                bins,
                ds,
                inv_ds,
                a,
            );
            opt_u = u_star;
        }

        if hi > 1e-6 {
            let s_lo_reach = (soc - hi * dt / eta_d).max(s_min);
            let mut u_pts: Vec<f64> = Vec::with_capacity(12);
            u_pts.push(0.0);
            let k_top = (((soc - s_min) * inv_ds).floor() as isize).clamp(0, bins as isize);
            let k_bot = (((s_lo_reach - s_min) * inv_ds).ceil() as isize).clamp(0, bins as isize);
            let mut k = (k_top / (stride as isize)) * (stride as isize);
            while k >= k_bot {
                let s_bp = s_min + (k as f64) * ds;
                let u_bp = ((soc - s_bp) * eta_d / dt).clamp(0.0, hi);
                if u_bp > 1e-5 && u_bp < hi - 1e-5 {
                    u_pts.push(u_bp);
                }
                k -= stride as isize;
            }
            if include_opt_bp && opt_u > 1e-5 && opt_u < hi - 1e-5 {
                u_pts.push(opt_u);
            }
            u_pts.push(hi);
            u_pts.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));

            let eval_cont = |u: f64| -> f64 {
                let ns = bat.apply_action_to_soc(u, soc);
                let pos = ((ns - s_min) * inv_ds).clamp(0.0, bins as f64);
                let idx = (pos.floor() as usize).min(bins - 1);
                let w = pos - (idx as f64);
                v_next[idx] * (1.0 - w) + v_next[idx + 1] * w
            };
            let mut prev_u = u_pts[0];
            let mut prev_val = eval_cont(prev_u);
            for &u_end in &u_pts[1..] {
                let du = u_end - prev_u;
                if du <= 1e-5 {
                    continue;
                }
                let val_end = u_end * (price - kappa_tx - fleet_mu_shift / eta_d) * dt
                    - a * u_end * u_end
                    + eval_cont(u_end);
                let slope = (val_end - prev_val) / du;
                vars.push(SegVar {
                    bat: b,
                    sign: 1.0,
                    ub: du,
                    obj: slope,
                });
                prev_u = u_end;
                prev_val = val_end;
            }
        }

        if lo < -1e-6 {
            let max_c = -lo;
            let s_hi_reach = (soc + max_c * eta_c * dt).min(s_max);
            let mut c_pts: Vec<f64> = Vec::with_capacity(12);
            c_pts.push(0.0);
            let k_bot = (((soc - s_min) * inv_ds).ceil() as usize).min(bins);
            let k_top = (((s_hi_reach - s_min) * inv_ds).floor() as usize).min(bins);
            let mut k = ((k_bot + stride - 1) / stride) * stride;
            while k <= k_top {
                let s_bp = s_min + (k as f64) * ds;
                let c_bp = ((s_bp - soc) / (eta_c * dt)).clamp(0.0, max_c);
                if c_bp > 1e-5 && c_bp < max_c - 1e-5 {
                    c_pts.push(c_bp);
                }
                k += stride;
            }
            if include_opt_bp && (-opt_u) > 1e-5 && (-opt_u) < max_c - 1e-5 {
                c_pts.push(-opt_u);
            }
            c_pts.push(max_c);
            c_pts.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));

            let eval_cont_c = |c: f64| -> f64 {
                let ns = bat.apply_action_to_soc(-c, soc);
                let pos = ((ns - s_min) * inv_ds).clamp(0.0, bins as f64);
                let idx = (pos.floor() as usize).min(bins - 1);
                let w = pos - (idx as f64);
                v_next[idx] * (1.0 - w) + v_next[idx + 1] * w
            };
            let mut prev_c = c_pts[0];
            let mut prev_val = eval_cont_c(prev_c);
            for &c_end in &c_pts[1..] {
                let dc = c_end - prev_c;
                if dc <= 1e-5 {
                    continue;
                }
                let val_end = c_end * (fleet_mu_shift * eta_c - price - kappa_tx) * dt
                    - a * c_end * c_end
                    + eval_cont_c(c_end);
                let slope = (val_end - prev_val) / dc;
                vars.push(SegVar {
                    bat: b,
                    sign: -1.0,
                    ub: dc,
                    obj: slope,
                });
                prev_c = c_end;
                prev_val = val_end;
            }
        }
    }
    vars
}

fn solve_step_lp(
    m: usize,
    l_cnt: usize,
    vars: &[SegVar],
    ptdf_bat: &[Vec<f64>],
    f_base: &[f64],
    safe_limits: &[f64],
) -> (Vec<f64>, Vec<f64>) {
    let n_orig = vars.len();
    if n_orig == 0 {
        return (vec![0.0; m], vec![0.0; l_cnt]);
    }

    let mut n_rows: usize = 0;
    let mut row_line: Vec<(usize, f64)> = Vec::new();
    let mut added_side = vec![0u8; l_cnt];

    let mut status: Vec<u8> = Vec::with_capacity(n_orig + 64);
    let mut ub: Vec<f64> = Vec::with_capacity(n_orig + 64);
    let mut rc: Vec<f64> = Vec::with_capacity(n_orig + 64);
    let mut val: Vec<f64> = Vec::with_capacity(n_orig + 64);

    for v in vars {
        ub.push(v.ub);
        rc.push(v.obj);
        if v.obj > 0.0 {
            status.push(2);
            val.push(v.ub);
        } else {
            status.push(1);
            val.push(0.0);
        }
    }

    let mut basis: Vec<usize> = Vec::new();
    let mut tab: Vec<Vec<f64>> = Vec::new();
    let mut rhs: Vec<f64> = Vec::new();

    let mut u_bat = vec![0.0_f64; m];
    let mut flows = vec![0.0_f64; l_cnt];

    for _round in 0..36 {
        u_bat.fill(0.0);
        for j in 0..n_orig {
            let xj = val[j];
            if xj != 0.0 {
                u_bat[vars[j].bat] += vars[j].sign * xj;
            }
        }
        flows.copy_from_slice(f_base);
        for b in 0..m {
            let ub_val = u_bat[b];
            if ub_val != 0.0 {
                let col = &ptdf_bat[b];
                for l in 0..l_cnt {
                    flows[l] += col[l] * ub_val;
                }
            }
        }

        let mut viols: Vec<(f64, usize, f64)> = Vec::new();
        for l in 0..l_cnt {
            let lim = safe_limits[l];
            let v_hi = flows[l] - lim;
            if v_hi > 1e-4 && (added_side[l] & 1) == 0 {
                viols.push((v_hi, l, 1.0));
            }
            let v_lo = -flows[l] - lim;
            if v_lo > 1e-4 && (added_side[l] & 2) == 0 {
                viols.push((v_lo, l, -1.0));
            }
        }
        if viols.is_empty() {
            break;
        }
        viols.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        viols.truncate(12);

        let old_n_tot = status.len();
        let new_n_tot = old_n_tot + viols.len();
        for r in 0..n_rows {
            tab[r].resize(new_n_tot, 0.0);
        }

        for &(viol, l, sgn) in &viols {
            if sgn > 0.0 {
                added_side[l] |= 1;
            } else {
                added_side[l] |= 2;
            }
            let slack_col = status.len();
            status.push(0);
            ub.push(f64::INFINITY);
            rc.push(0.0);
            let slack_val = -viol;
            val.push(slack_val);
            basis.push(slack_col);
            row_line.push((l, sgn));

            let mut row = vec![0.0_f64; new_n_tot];
            for j in 0..n_orig {
                row[j] = sgn * ptdf_bat[vars[j].bat][l] * vars[j].sign;
            }
            row[slack_col] = 1.0;

            for r_old in 0..n_rows {
                let b_col = basis[r_old];
                let factor = row[b_col];
                if factor.abs() > 1e-13 {
                    let old_row = &tab[r_old];
                    for c in 0..new_n_tot {
                        row[c] -= factor * old_row[c];
                    }
                }
            }
            rhs.push(slack_val);
            tab.push(row);
            n_rows += 1;
        }

        let n_tot = status.len();
        let max_pivots = 200 + 30 * n_rows;
        for _piv in 0..max_pivots {
            let mut leave_r: Option<usize> = None;
            let mut max_infeas = 1e-7_f64;
            let mut leave_hi = false;

            for r in 0..n_rows {
                let b_col = basis[r];
                let v_b = rhs[r];
                if v_b < -max_infeas {
                    max_infeas = -v_b;
                    leave_r = Some(r);
                    leave_hi = false;
                } else if v_b > ub[b_col] + max_infeas {
                    max_infeas = v_b - ub[b_col];
                    leave_r = Some(r);
                    leave_hi = true;
                }
            }
            let Some(p) = leave_r else {
                break;
            };

            let dir = if leave_hi { -1.0 } else { 1.0 };
            let mut enter_col: Option<usize> = None;
            let mut best_ratio = f64::INFINITY;
            let mut best_piv_mag = 0.0_f64;

            for j in 0..n_tot {
                let st = status[j];
                if st == 0 {
                    continue;
                }
                let a_pj = tab[p][j];
                if st == 1 {
                    let eff = dir * a_pj;
                    if eff < -1e-9 {
                        let ratio = (-rc[j]).max(0.0) / (-eff);
                        if ratio < best_ratio - 1e-11
                            || ((ratio - best_ratio).abs() <= 1e-11 && a_pj.abs() > best_piv_mag)
                        {
                            best_ratio = ratio;
                            best_piv_mag = a_pj.abs();
                            enter_col = Some(j);
                        }
                    }
                } else {
                    let eff = dir * a_pj;
                    if eff > 1e-9 {
                        let ratio = rc[j].max(0.0) / eff;
                        if ratio < best_ratio - 1e-11
                            || ((ratio - best_ratio).abs() <= 1e-11 && a_pj.abs() > best_piv_mag)
                        {
                            best_ratio = ratio;
                            best_piv_mag = a_pj.abs();
                            enter_col = Some(j);
                        }
                    }
                }
            }

            let Some(q) = enter_col else {
                break;
            };

            let b_old = basis[p];
            let piv = tab[p][q];
            let target_b = if leave_hi { ub[b_old] } else { 0.0 };
            let delta_b = target_b - rhs[p];
            let delta_q = -delta_b / piv;
            let q_new = val[q] + delta_q;

            let inv_piv = 1.0 / piv;
            for c in 0..n_tot {
                tab[p][c] *= inv_piv;
            }
            tab[p][q] = 1.0;

            for r in 0..n_rows {
                if r == p {
                    continue;
                }
                let factor = tab[r][q];
                if factor.abs() > 1e-13 {
                    for c in 0..n_tot {
                        let pv = tab[p][c];
                        if pv != 0.0 {
                            tab[r][c] -= factor * pv;
                        }
                    }
                    tab[r][q] = 0.0;
                    rhs[r] -= factor * delta_q;
                    val[basis[r]] = rhs[r];
                }
            }

            let rc_q = rc[q];
            if rc_q.abs() > 1e-14 {
                for c in 0..n_tot {
                    let pv = tab[p][c];
                    if pv != 0.0 {
                        rc[c] -= rc_q * pv;
                    }
                }
            }
            rc[q] = 0.0;

            status[b_old] = if leave_hi { 2 } else { 1 };
            val[b_old] = target_b;
            status[q] = 0;
            val[q] = q_new;
            rhs[p] = q_new;
            basis[p] = q;
        }
    }

    u_bat.fill(0.0);
    for j in 0..n_orig {
        let xj = val[j].clamp(0.0, ub[j]);
        if xj > 0.0 {
            u_bat[vars[j].bat] += vars[j].sign * xj;
        }
    }

    let mut y_line = vec![0.0_f64; l_cnt];
    for r in 0..n_rows {
        let slack_col = n_orig + r;
        let (l, sgn) = row_line[r];
        let dual_mag = (-rc[slack_col]).max(0.0);
        if dual_mag > 1e-9 {
            y_line[l] += sgn * dual_mag;
        }
    }

    (u_bat, y_line)
}

/// Exact Receding-Horizon Multi-Step Endgame LP over the remaining `rem` steps (`t .. H-1`).
/// Jointly optimizes discharge/charge across all batteries & remaining steps with exact $0 terminal
/// value, exact cumulative SOC bounds, and lazy DC-OPF line limits, returning action for step `t`.
fn solve_endgame_lp(
    ch: &Challenge,
    state: &State,
    ptdf_bat: &[Vec<f64>],
    f_base_t: &[f64],
    exog_flows: &[Vec<f64>],
    p_cong: &[Vec<f64>],
    safe_limits: &[f64],
) -> Vec<f64> {
    let m = ch.num_batteries;
    let h = ch.num_steps;
    let l_cnt = ch.network.num_lines;
    let t0 = state.time_step;
    let rem = h - t0;
    let dt = constants::DELTA_T;
    let kappa_tx = constants::KAPPA_TX;
    let kappa_deg = constants::KAPPA_DEG;

    let alpha = ch.market.params.tail_index.max(1.2);
    let jump_mean = ch.market.params.jump_probability * (alpha / (alpha - 1.0));
    let cong_exp = 0.5 * constants::GAMMA_PRICE * (2.0 / std::f64::consts::PI).sqrt();

    // 2 variables per (k, b): discharge d[k, b] (sign +1) and charge c[k, b] (sign -1)
    let n_orig = 2 * m * rem;
    let mut status: Vec<u8> = Vec::with_capacity(n_orig + 128);
    let mut ub: Vec<f64> = Vec::with_capacity(n_orig + 128);
    let mut rc: Vec<f64> = Vec::with_capacity(n_orig + 128);
    let mut val: Vec<f64> = Vec::with_capacity(n_orig + 128);

    for k in 0..rem {
        let tau = t0 + k;
        for b in 0..m {
            let bat = &ch.batteries[b];
            let node = bat.node;
            let p = if k == 0 {
                state.rt_prices[node]
            } else {
                ch.market.day_ahead_prices[tau][node] + 0.5 * p_cong[tau][node] * cong_exp
            };
            let a = kappa_deg * (dt * dt) / (bat.capacity_mwh * bat.capacity_mwh).max(1e-9);
            let p_dis_ub = if k == 0 {
                state.action_bounds[b].1.max(0.0)
            } else {
                bat.power_discharge_mw
            };
            let p_chg_ub = if k == 0 {
                (-state.action_bounds[b].0).max(0.0)
            } else {
                bat.power_charge_mw
            };
            // Discharge var j = 2*(k*m + b)
            let obj_d = (p - kappa_tx) * dt - a * p_dis_ub;
            ub.push(p_dis_ub);
            rc.push(obj_d);
            if obj_d > 0.0 && p_dis_ub > 0.0 {
                status.push(2);
                val.push(p_dis_ub);
            } else {
                status.push(1);
                val.push(0.0);
            }
            // Charge var j = 2*(k*m + b) + 1
            let obj_c = (-p - kappa_tx) * dt - a * p_chg_ub;
            ub.push(p_chg_ub);
            rc.push(obj_c);
            if obj_c > 0.0 && p_chg_ub > 0.0 {
                status.push(2);
                val.push(p_chg_ub);
            } else {
                status.push(1);
                val.push(0.0);
            }
        }
    }

    let mut n_rows: usize = 0;
    let mut basis: Vec<usize> = Vec::new();
    let mut tab: Vec<Vec<f64>> = Vec::new();
    let mut rhs: Vec<f64> = Vec::new();

    // Track added SOC constraints: [k * m + b] bit 1 = min-SOC, bit 2 = max-SOC
    let mut added_soc = vec![0u8; rem * m];
    // Track added line constraints: [k * l_cnt + l] bit 1 = hi, bit 2 = lo
    let mut added_line = vec![0u8; rem * l_cnt];

    for _round in 0..40 {
        // Compute SOC trajectory and line flows
        let mut soc_viols: Vec<(f64, usize, usize, f64)> = Vec::new(); // (viol, k, b, sgn: +1=min viol, -1=max viol)
        let mut line_viols: Vec<(f64, usize, usize, f64)> = Vec::new(); // (viol, k, l, sgn)

        for b in 0..m {
            let bat = &ch.batteries[b];
            let mut s = state.socs[b];
            for k in 0..rem {
                let jd = 2 * (k * m + b);
                let jc = jd + 1;
                let d_val = val[jd];
                let c_val = val[jc];
                s += (bat.efficiency_charge * c_val - d_val / bat.efficiency_discharge) * dt;
                let v_min = bat.soc_min_mwh - s;
                if v_min > 1e-4 && (added_soc[k * m + b] & 1) == 0 {
                    soc_viols.push((v_min, k, b, 1.0));
                }
                let v_max = s - bat.soc_max_mwh;
                if v_max > 1e-4 && (added_soc[k * m + b] & 2) == 0 {
                    soc_viols.push((v_max, k, b, -1.0));
                }
            }
        }

        for k in 0..rem {
            let fb = if k == 0 { f_base_t } else { &exog_flows[t0 + k] };
            let mut fl = fb.to_vec();
            for b in 0..m {
                let jd = 2 * (k * m + b);
                let u_bk = val[jd] - val[jd + 1];
                if u_bk != 0.0 {
                    let col = &ptdf_bat[b];
                    for l in 0..l_cnt {
                        fl[l] += col[l] * u_bk;
                    }
                }
            }
            for l in 0..l_cnt {
                let lim = safe_limits[l];
                let v_hi = fl[l] - lim;
                if v_hi > 1e-4 && (added_line[k * l_cnt + l] & 1) == 0 {
                    line_viols.push((v_hi, k, l, 1.0));
                }
                let v_lo = -fl[l] - lim;
                if v_lo > 1e-4 && (added_line[k * l_cnt + l] & 2) == 0 {
                    line_viols.push((v_lo, k, l, -1.0));
                }
            }
        }

        if soc_viols.is_empty() && line_viols.is_empty() {
            break;
        }

        soc_viols.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        soc_viols.truncate(24);
        line_viols.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        line_viols.truncate(12);

        let n_add = soc_viols.len() + line_viols.len();
        let new_n_tot = status.len() + n_add;
        for r in 0..n_rows {
            tab[r].resize(new_n_tot, 0.0);
        }

        for &(viol, k_end, b, sgn) in &soc_viols {
            if sgn > 0.0 {
                added_soc[k_end * m + b] |= 1;
            } else {
                added_soc[k_end * m + b] |= 2;
            }
            let slack_col = status.len();
            status.push(0);
            ub.push(f64::INFINITY);
            rc.push(0.0);
            let slack_val = -viol;
            val.push(slack_val);
            basis.push(slack_col);

            let bat = &ch.batteries[b];
            let mut row = vec![0.0_f64; new_n_tot];
            // If sgn > 0 (min-SOC: s >= s_min => sum (d/eta_d - eta_c*c)*dt <= soc0 - s_min)
            // If sgn < 0 (max-SOC: s <= s_max => sum (eta_c*c - d/eta_d)*dt <= s_max - soc0)
            let coef_d = sgn * (dt / bat.efficiency_discharge);
            let coef_c = -sgn * (dt * bat.efficiency_charge);
            for j_k in 0..=k_end {
                let jd = 2 * (j_k * m + b);
                row[jd] = coef_d;
                row[jd + 1] = coef_c;
            }
            row[slack_col] = 1.0;

            for r_old in 0..n_rows {
                let b_col = basis[r_old];
                let factor = row[b_col];
                if factor.abs() > 1e-13 {
                    let old_row = &tab[r_old];
                    for c in 0..new_n_tot {
                        row[c] -= factor * old_row[c];
                    }
                }
            }
            rhs.push(slack_val);
            tab.push(row);
            n_rows += 1;
        }

        for &(viol, k, l, sgn) in &line_viols {
            if sgn > 0.0 {
                added_line[k * l_cnt + l] |= 1;
            } else {
                added_line[k * l_cnt + l] |= 2;
            }
            let slack_col = status.len();
            status.push(0);
            ub.push(f64::INFINITY);
            rc.push(0.0);
            let slack_val = -viol;
            val.push(slack_val);
            basis.push(slack_col);

            let mut row = vec![0.0_f64; new_n_tot];
            for b in 0..m {
                let jd = 2 * (k * m + b);
                let p_bl = sgn * ptdf_bat[b][l];
                row[jd] = p_bl;
                row[jd + 1] = -p_bl;
            }
            row[slack_col] = 1.0;

            for r_old in 0..n_rows {
                let b_col = basis[r_old];
                let factor = row[b_col];
                if factor.abs() > 1e-13 {
                    let old_row = &tab[r_old];
                    for c in 0..new_n_tot {
                        row[c] -= factor * old_row[c];
                    }
                }
            }
            rhs.push(slack_val);
            tab.push(row);
            n_rows += 1;
        }

        let n_tot = status.len();
        let max_pivots = 300 + 30 * n_rows;
        for _piv in 0..max_pivots {
            let mut leave_r: Option<usize> = None;
            let mut max_infeas = 1e-7_f64;
            let mut leave_hi = false;

            for r in 0..n_rows {
                let b_col = basis[r];
                let v_b = rhs[r];
                if v_b < -max_infeas {
                    max_infeas = -v_b;
                    leave_r = Some(r);
                    leave_hi = false;
                } else if v_b > ub[b_col] + max_infeas {
                    max_infeas = v_b - ub[b_col];
                    leave_r = Some(r);
                    leave_hi = true;
                }
            }
            let Some(p) = leave_r else {
                break;
            };

            let dir = if leave_hi { -1.0 } else { 1.0 };
            let mut enter_col: Option<usize> = None;
            let mut best_ratio = f64::INFINITY;
            let mut best_piv_mag = 0.0_f64;

            for j in 0..n_tot {
                let st = status[j];
                if st == 0 {
                    continue;
                }
                let a_pj = tab[p][j];
                if st == 1 {
                    let eff = dir * a_pj;
                    if eff < -1e-9 {
                        let ratio = (-rc[j]).max(0.0) / (-eff);
                        if ratio < best_ratio - 1e-11
                            || ((ratio - best_ratio).abs() <= 1e-11 && a_pj.abs() > best_piv_mag)
                        {
                            best_ratio = ratio;
                            best_piv_mag = a_pj.abs();
                            enter_col = Some(j);
                        }
                    }
                } else {
                    let eff = dir * a_pj;
                    if eff > 1e-9 {
                        let ratio = rc[j].max(0.0) / eff;
                        if ratio < best_ratio - 1e-11
                            || ((ratio - best_ratio).abs() <= 1e-11 && a_pj.abs() > best_piv_mag)
                        {
                            best_ratio = ratio;
                            best_piv_mag = a_pj.abs();
                            enter_col = Some(j);
                        }
                    }
                }
            }

            let Some(q) = enter_col else {
                break;
            };

            let b_old = basis[p];
            let piv = tab[p][q];
            let target_b = if leave_hi { ub[b_old] } else { 0.0 };
            let delta_b = target_b - rhs[p];
            let delta_q = -delta_b / piv;
            let q_new = val[q] + delta_q;

            let inv_piv = 1.0 / piv;
            for c in 0..n_tot {
                tab[p][c] *= inv_piv;
            }
            tab[p][q] = 1.0;

            for r in 0..n_rows {
                if r == p {
                    continue;
                }
                let factor = tab[r][q];
                if factor.abs() > 1e-13 {
                    for c in 0..n_tot {
                        let pv = tab[p][c];
                        if pv != 0.0 {
                            tab[r][c] -= factor * pv;
                        }
                    }
                    tab[r][q] = 0.0;
                    rhs[r] -= factor * delta_q;
                    val[basis[r]] = rhs[r];
                }
            }

            let rc_q = rc[q];
            if rc_q.abs() > 1e-14 {
                for c in 0..n_tot {
                    let pv = tab[p][c];
                    if pv != 0.0 {
                        rc[c] -= rc_q * pv;
                    }
                }
            }
            rc[q] = 0.0;

            status[b_old] = if leave_hi { 2 } else { 1 };
            val[b_old] = target_b;
            status[q] = 0;
            val[q] = q_new;
            rhs[p] = q_new;
            basis[p] = q;
        }
    }

    let mut action = vec![0.0_f64; m];
    for b in 0..m {
        let jd = 2 * b;
        let jc = jd + 1;
        let d0 = val[jd].clamp(0.0, ub[jd]);
        let c0 = val[jc].clamp(0.0, ub[jc]);
        action[b] = d0 - c0;
    }
    action
}

fn build_sdp_tables(
    ch: &Challenge,
    p_cong: &[Vec<f64>],
    ptdf_bat: &[Vec<f64>],
    safe_limits: &[f64],
    price_shift: &[Vec<f64>],
    soc_bins: usize,
    deliver_floor: f64,
    salvage_frac: f64,
) -> Vec<Vec<Vec<f64>>> {
    let h = ch.num_steps;
    let m = ch.num_batteries;
    let l_cnt = ch.network.num_lines;
    let dt = constants::DELTA_T;
    let kappa_deg = constants::KAPPA_DEG;

    const GH_Z: [f64; 5] = [-2.8569700138728056, -1.3556261799742659, 0.0, 1.3556261799742659, 2.8569700138728056];
    const GH_W: [f64; 5] = [0.0112574113277207, 0.2220759220056126, 0.5333333333333333, 0.2220759220056126, 0.0112574113277207];

    let alpha = ch.market.params.tail_index.max(1.2);
    let inv_a = 1.0 / alpha;
    let p_jump = ch.market.params.jump_probability;
    let sigma = ch.market.params.volatility;
    let pareto_bucket_mean = |u0: f64, u1: f64| -> f64 {
        let p_exp = 1.0 - inv_a;
        ((1.0 - u0).powf(p_exp) - (1.0 - u1).powf(p_exp)) / (p_exp * (u1 - u0))
    };
    let pareto_vals = [
        pareto_bucket_mean(0.0, 0.45),
        pareto_bucket_mean(0.45, 0.78),
        pareto_bucket_mean(0.78, 0.94),
        pareto_bucket_mean(0.94, 1.0),
    ];
    let pareto_weights = [0.45, 0.33, 0.16, 0.06];
    let cong_pos_shift = constants::GAMMA_PRICE * (2.0 / std::f64::consts::PI).sqrt();

    let mut theta_bat = vec![1.0_f64; m];
    if deliver_floor < 0.999 {
        let mut line_demand = vec![0.0_f64; l_cnt];
        for b in 0..m {
            let p_mw = ch.batteries[b].power_discharge_mw;
            for l in 0..l_cnt {
                line_demand[l] += ptdf_bat[b][l].abs() * p_mw;
            }
        }
        for b in 0..m {
            let mut th = 1.0_f64;
            for l in 0..l_cnt {
                if ptdf_bat[b][l].abs() > 1e-4 && line_demand[l] > 1e-6 {
                    let ratio = (0.35 * safe_limits[l]) / line_demand[l];
                    if ratio < th {
                        th = ratio;
                    }
                }
            }
            theta_bat[b] = th.clamp(0.0, 1.0);
        }
    }

    let mut v_table = Vec::with_capacity(m);
    let mut mu_next = vec![0.0_f64; soc_bins];

    for b in 0..m {
        let bat = &ch.batteries[b];
        let node = bat.node;
        let s_min = bat.soc_min_mwh;
        let s_max = bat.soc_max_mwh;
        let span = (s_max - s_min).max(1e-9);
        let ds = span / (soc_bins as f64);
        let inv_ds = 1.0 / ds;
        let a = kappa_deg * (dt * dt) / (bat.capacity_mwh * bat.capacity_mwh).max(1e-9);

        let mut vb = vec![vec![0.0_f64; soc_bins + 1]; h + 1];

        if salvage_frac > 1e-6 {
            let s_steps = 24.min(h);
            let mut mean_da = 0.0_f64;
            for t in (h - s_steps)..h {
                mean_da += ch.market.day_ahead_prices[t][node];
            }
            mean_da /= s_steps as f64;
            let salvage_p = salvage_frac * mean_da;
            for k in 0..=soc_bins {
                vb[h][k] = salvage_p * (k as f64) * ds;
            }
        }

        let mut grid_socs = Vec::with_capacity(soc_bins + 1);
        for k in 0..=soc_bins {
            grid_socs.push(s_min + (k as f64) * ds);
        }

        let mut price_scen: Vec<(f64, f64)> = Vec::with_capacity(14);
        for t in (0..h).rev() {
            let floor_t = if m >= 80 && t + 48 >= h {
                0.60_f64.min(deliver_floor)
            } else {
                deliver_floor
            };
            let p_scale = floor_t + (1.0 - floor_t) * theta_bat[b];
            let da = ch.market.day_ahead_prices[t][node];
            let shift = price_shift[b][t];
            let pc = p_cong[t][node];
            let p_cong_pos = 0.5 * pc;

            price_scen.clear();
            let w_no_jump = 1.0 - p_jump;
            if p_cong_pos > 0.04 {
                for q in 0..5 {
                    let base = da * (1.0 + sigma * GH_Z[q]);
                    let wq = w_no_jump * GH_W[q];
                    if q >= 1 && q <= 3 {
                        price_scen.push((
                            base.clamp(constants::LAMBDA_MIN, constants::LAMBDA_MAX) - shift,
                            wq * (1.0 - p_cong_pos),
                        ));
                        price_scen.push((
                            (base + cong_pos_shift).clamp(constants::LAMBDA_MIN, constants::LAMBDA_MAX) - shift,
                            wq * p_cong_pos,
                        ));
                    } else {
                        price_scen.push((
                            (base + p_cong_pos * cong_pos_shift)
                                .clamp(constants::LAMBDA_MIN, constants::LAMBDA_MAX)
                                - shift,
                            wq,
                        ));
                    }
                }
            } else {
                let cong_mean = p_cong_pos * cong_pos_shift;
                for q in 0..5 {
                    let p_base = (da * (1.0 + sigma * GH_Z[q]) + cong_mean)
                        .clamp(constants::LAMBDA_MIN, constants::LAMBDA_MAX)
                        - shift;
                    price_scen.push((p_base, w_no_jump * GH_W[q]));
                }
            }
            if p_jump > 0.0 {
                let cong_mean = p_cong_pos * cong_pos_shift;
                for j in 0..4 {
                    let p_jmp = (da * (1.0 + pareto_vals[j]) + cong_mean)
                        .clamp(constants::LAMBDA_MIN, constants::LAMBDA_MAX)
                        - shift;
                    price_scen.push((p_jmp, p_jump * pareto_weights[j]));
                }
            }

            let (left, right) = vb.split_at_mut(t + 1);
            let v_curr = &mut left[t];
            let v_next = &right[0];
            for k in 0..soc_bins {
                mu_next[k] = (v_next[k + 1] - v_next[k]) * inv_ds;
            }

            for k in 0..=soc_bins {
                let soc = grid_socs[k];
                let max_chg = ((s_max - soc).max(0.0) / (bat.efficiency_charge * dt))
                    .min(bat.power_charge_mw * p_scale);
                let max_dis = ((soc - s_min).max(0.0) * bat.efficiency_discharge / dt)
                    .min(bat.power_discharge_mw * p_scale);
                let mut exp_v = 0.0_f64;
                for &(p_rt, w) in &price_scen {
                    let (_, val) = solve_battery_1d_fast(
                        bat, soc, -max_chg, max_dis, p_rt, v_next, &mu_next, soc_bins, ds, inv_ds, a,
                    );
                    exp_v += w * val;
                }
                v_curr[k] = exp_v;
            }
        }
        v_table.push(vb);
    }
    v_table
}

/// Stochastic centered fleet-scarcity wedge: difference between network-constrained fleet SDP
/// and unconstrained fleet SDP under identical stochastic price quadrature (zero bias).
fn build_fleet_scarcity_wedge(
    ch: &Challenge,
    ptdf_bat: &[Vec<f64>],
    safe_limits: &[f64],
) -> (Vec<Vec<f64>>, f64, f64) {
    let h = ch.num_steps;
    let m = ch.num_batteries;
    let l_cnt = ch.network.num_lines;
    let dt = constants::DELTA_T;
    let kappa_deg = constants::KAPPA_DEG;
    let bins = 16usize;

    let mut tot_cap = 0.0_f64;
    let mut tot_pow = 0.0_f64;
    for b in 0..m {
        tot_cap += ch.batteries[b].capacity_mwh;
        tot_pow += ch.batteries[b].power_discharge_mw;
    }
    let mut line_demand = vec![0.0_f64; l_cnt];
    for b in 0..m {
        let p_mw = ch.batteries[b].power_discharge_mw;
        for l in 0..l_cnt {
            line_demand[l] += ptdf_bat[b][l].abs() * p_mw;
        }
    }
    let mut scale = 1.0_f64;
    for l in 0..l_cnt {
        if line_demand[l] > 1e-6 {
            let r = (0.50 * safe_limits[l]) / line_demand[l];
            if r < scale {
                scale = r;
            }
        }
    }
    let scale = scale.clamp(0.15, 1.0);
    let s_min = constants::E_MIN_FRAC * tot_cap;
    let s_max = constants::E_MAX_FRAC * tot_cap;
    if scale >= 0.999 {
        return (vec![vec![0.0; bins]; h], s_min, s_max);
    }

    const GH_Z: [f64; 3] = [-1.7320508075688772, 0.0, 1.7320508075688772];
    const GH_W: [f64; 3] = [0.16666666666666666, 0.6666666666666666, 0.16666666666666666];
    let sigma = ch.market.params.volatility * constants::RHO_SPATIAL.sqrt();
    let p_jump = ch.market.params.jump_probability;
    let alpha = ch.market.params.tail_index.max(1.2);
    let pareto_mean = alpha / (alpha - 1.0);

    let run_dp = |eff_pow: f64| -> Vec<Vec<f64>> {
        let bat = Battery {
            node: 0,
            capacity_mwh: tot_cap,
            power_charge_mw: eff_pow,
            power_discharge_mw: eff_pow,
            efficiency_charge: constants::ETA_CHARGE,
            efficiency_discharge: constants::ETA_DISCHARGE,
            soc_min_mwh: s_min,
            soc_max_mwh: s_max,
            soc_initial_mwh: constants::E_INIT_FRAC * tot_cap,
        };
        let ds = (s_max - s_min) / (bins as f64);
        let inv_ds = 1.0 / ds;
        let a = kappa_deg * (dt * dt) / (tot_cap * tot_cap).max(1e-9);
        let mut v_next = vec![0.0_f64; bins + 1];
        let mut v_curr = vec![0.0_f64; bins + 1];
        let mut mu_next = vec![0.0_f64; bins];
        let mut mu_out = vec![vec![0.0_f64; bins]; h];

        for t in (0..h).rev() {
            for k in 0..bins {
                mu_next[k] = (v_next[k + 1] - v_next[k]) * inv_ds;
                mu_out[t][k] = mu_next[k];
            }
            let mut avg_da = 0.0_f64;
            for b in 0..m {
                avg_da += ch.market.day_ahead_prices[t][ch.batteries[b].node] * ch.batteries[b].capacity_mwh;
            }
            avg_da /= tot_cap.max(1e-6);
            let mut scens = [(0.0_f64, 0.0_f64); 4];
            for q in 0..3 {
                scens[q] = (avg_da * (1.0 + sigma * GH_Z[q]), (1.0 - p_jump) * GH_W[q]);
            }
            scens[3] = (avg_da * (1.0 + pareto_mean), p_jump);

            for k in 0..=bins {
                let soc = s_min + (k as f64) * ds;
                let max_chg = ((s_max - soc).max(0.0) / (bat.efficiency_charge * dt)).min(eff_pow);
                let max_dis = ((soc - s_min).max(0.0) * bat.efficiency_discharge / dt).min(eff_pow);
                let mut ev = 0.0_f64;
                for &(p_rt, w) in &scens {
                    if w > 0.0 {
                        let (_, val) = solve_battery_1d_fast(
                            &bat, soc, -max_chg, max_dis, p_rt, &v_next, &mu_next, bins, ds, inv_ds, a,
                        );
                        ev += w * val;
                    }
                }
                v_curr[k] = ev;
            }
            let tmp = v_next;
            v_next = v_curr;
            v_curr = tmp;
        }
        mu_out
    };

    let mu_con = run_dp((tot_pow * scale).max(1.0));
    let mu_unc = run_dp(tot_pow.max(1.0));
    let mut wedge = vec![vec![0.0_f64; bins]; h];
    for t in 0..h {
        for k in 0..bins {
            wedge[t][k] = mu_con[t][k] - mu_unc[t][k];
        }
    }
    (wedge, s_min, s_max)
}

pub fn solve_challenge(
    challenge: &Challenge,
    save_solution: &dyn Fn(&Solution) -> Result<()>,
    hyperparameters: &Option<Map<String, Value>>,
) -> Result<()> {
    let m = challenge.num_batteries;
    let h = challenge.num_steps;
    let n = challenge.network.num_nodes;
    let l_cnt = challenge.network.num_lines;
    let slack = challenge.network.slack_bus;
    let dt = constants::DELTA_T;

    // Track-aware principled defaults (validated on dev set n=10..15; zero peeking on n=20..39)
    let mut soc_bins: usize = 24;
    let mut cong_rounds: usize = 3;
    let mut cong_smooth: usize = 4;
    let mut rollout_mode: usize = 2; // E[RT] = DA*(1+jump_mean) + p_cong*cong_exp
    let mut deliver_floor: f64 = if m >= 80 {
        0.65
    } else if (25..=50).contains(&m) {
        0.80
    } else {
        1.0
    };
    let mut salvage_frac: f64 = if m >= 80 { 0.20 } else { 0.0 };
    let mut fleet_weight: f64 = 0.0;
    let mut endgame_steps: usize = if m <= 60 { 6 } else { 0 };
    let mut shift_scale: f64 = if (51..=79).contains(&m) { 1.20 } else { 1.0 };

    if let Some(hp) = hyperparameters {
        if let Some(v) = hp.get("soc_bins").and_then(|x| x.as_u64()) {
            soc_bins = (v as usize).clamp(8, 32);
        }
        if let Some(v) = hp.get("cong_rounds").and_then(|x| x.as_u64()) {
            cong_rounds = (v as usize).clamp(0, 6);
        }
        if let Some(v) = hp.get("cong_smooth").and_then(|x| x.as_u64()) {
            cong_smooth = (v as usize).clamp(0, 8);
        }
        if let Some(v) = hp.get("rollout_mode").and_then(|x| x.as_u64()) {
            rollout_mode = (v as usize).min(3);
        }
        if let Some(v) = hp.get("deliver_floor").and_then(|x| x.as_f64()) {
            deliver_floor = v.clamp(0.2, 1.0);
        }
        if let Some(v) = hp.get("salvage_frac").and_then(|x| x.as_f64()) {
            salvage_frac = v.clamp(0.0, 0.5);
        }
        if let Some(v) = hp.get("fleet_weight").and_then(|x| x.as_f64()) {
            fleet_weight = v.clamp(0.0, 0.5);
        }
        if let Some(v) = hp.get("endgame_steps").and_then(|x| x.as_u64()) {
            endgame_steps = (v as usize).min(12);
        }
        if let Some(v) = hp.get("shift_scale").and_then(|x| x.as_f64()) {
            shift_scale = v.clamp(0.0, 2.0);
        }
    }

    let mut ptdf_bat = Vec::with_capacity(m);
    for b in 0..m {
        let node = challenge.batteries[b].node;
        let mut col = Vec::with_capacity(l_cnt);
        for l in 0..l_cnt {
            col.push(challenge.network.ptdf[l][node] - challenge.network.ptdf[l][slack]);
        }
        ptdf_bat.push(col);
    }

    let safe_limits: Vec<f64> = challenge
        .network
        .flow_limits
        .iter()
        .map(|&lim| (lim * (1.0 - 1e-4) - 1e-4).max(0.0))
        .collect();

    let mut exog_flows = Vec::with_capacity(h);
    for t in 0..h {
        exog_flows.push(challenge.network.compute_flows(&challenge.exogenous_injections[t]));
    }

    let mut p_cong = vec![vec![0.0_f64; n]; h];
    let tau = challenge.network.congestion_threshold;
    for t in 1..h {
        let flows_prev = &exog_flows[t - 1];
        let mut no_cong = vec![1.0_f64; n];
        for l in 0..l_cnt {
            let denom = (tau * challenge.network.flow_limits[l]).max(1e-9);
            let ratio = (flows_prev[l].abs() / denom).min(1.0);
            let p_l = ratio.powi(10).clamp(0.0, 1.0);
            if p_l > 1e-6 {
                let (u_node, v_node) = challenge.network.lines[l];
                no_cong[u_node] *= 1.0 - p_l;
                no_cong[v_node] *= 1.0 - p_l;
            }
        }
        for i in 0..n {
            p_cong[t][i] = (1.0 - no_cong[i]).clamp(0.0, 1.0);
        }
    }

    let (fleet_wedge, fleet_s_min, fleet_s_max) = if fleet_weight > 1e-6 {
        build_fleet_scarcity_wedge(challenge, &ptdf_bat, &safe_limits)
    } else {
        (Vec::new(), 0.0, 1.0)
    };

    let mut price_shift = vec![vec![0.0_f64; h]; m];
    let mut v_table = build_sdp_tables(
        challenge,
        &p_cong,
        &ptdf_bat,
        &safe_limits,
        &price_shift,
        soc_bins,
        deliver_floor,
        salvage_frac,
    );

    let rollout_stride = if m >= 80 { 8 } else { 4 };
    let main_stride = if m >= 80 { 4 } else { 1 };
    let sigma_common = challenge.market.params.volatility * constants::RHO_SPATIAL.sqrt();
    let alpha = challenge.market.params.tail_index.max(1.2);
    let jump_mean = challenge.market.params.jump_probability * (alpha / (alpha - 1.0));
    let cong_exp = 0.5 * constants::GAMMA_PRICE * (2.0 / std::f64::consts::PI).sqrt();

    let scen_list: Vec<(f64, f64)> = if rollout_mode == 3 {
        vec![(-1.0, 0.25), (0.0, 0.50), (1.0, 0.25)]
    } else {
        vec![(0.0, 1.0)]
    };

    for round in 0..cong_rounds {
        let mut raw_shift = vec![vec![0.0_f64; h]; m];
        let mut exp_prices = vec![0.0_f64; m];
        let mut bounds = vec![(0.0_f64, 0.0_f64); m];

        for &(z_mult, w_scen) in &scen_list {
            let mut sim_socs: Vec<f64> = challenge.batteries.iter().map(|b| b.soc_initial_mwh).collect();
            for t in 0..h {
                for b in 0..m {
                    let bat = &challenge.batteries[b];
                    let s = sim_socs[b];
                    let max_chg = ((bat.soc_max_mwh - s).max(0.0) / (bat.efficiency_charge * dt))
                        .min(bat.power_charge_mw);
                    let max_dis = ((s - bat.soc_min_mwh).max(0.0) * bat.efficiency_discharge / dt)
                        .min(bat.power_discharge_mw);
                    bounds[b] = (-max_chg, max_dis);
                    let node = bat.node;
                    let da = challenge.market.day_ahead_prices[t][node];
                    exp_prices[b] = match rollout_mode {
                        0 => da,
                        1 => da + p_cong[t][node] * cong_exp,
                        2 => da * (1.0 + jump_mean) + p_cong[t][node] * cong_exp,
                        _ => (da * (1.0 + sigma_common * z_mult) + p_cong[t][node] * cong_exp)
                            .clamp(constants::LAMBDA_MIN, constants::LAMBDA_MAX),
                    };
                }
                let v_next_refs: Vec<&[f64]> = (0..m).map(|b| v_table[b][t + 1].as_slice()).collect();
                let segs = build_step_segments(
                    challenge,
                    &sim_socs,
                    &bounds,
                    &exp_prices,
                    &v_next_refs,
                    soc_bins,
                    rollout_stride,
                    0.0,
                    false,
                );
                let (u_sim, y_line) = solve_step_lp(m, l_cnt, &segs, &ptdf_bat, &exog_flows[t], &safe_limits);
                for b in 0..m {
                    sim_socs[b] = challenge.batteries[b].apply_action_to_soc(u_sim[b], sim_socs[b]);
                    let col = &ptdf_bat[b];
                    let mut sh = 0.0_f64;
                    for l in 0..l_cnt {
                        if y_line[l] != 0.0 {
                            sh += col[l] * y_line[l];
                        }
                    }
                    raw_shift[b][t] += w_scen * (sh / dt);
                }
            }
        }

        let damp = if round == 0 { 0.65 } else { 0.45 };
        for b in 0..m {
            for t in 0..h {
                let lo_t = t.saturating_sub(cong_smooth);
                let hi_t = (t + cong_smooth).min(h - 1);
                let mut s = 0.0_f64;
                for tau_t in lo_t..=hi_t {
                    s += raw_shift[b][tau_t];
                }
                let sm = shift_scale * (s / ((hi_t - lo_t + 1) as f64));
                price_shift[b][t] = (1.0 - damp) * price_shift[b][t] + damp * sm;
            }
        }

        v_table = build_sdp_tables(
            challenge,
            &p_cong,
            &ptdf_bat,
            &safe_limits,
            &price_shift,
            soc_bins,
            deliver_floor,
            salvage_frac,
        );
    }

    let policy = |ch: &Challenge, state: &State| -> Result<Vec<f64>> {
        let t = state.time_step;
        let zeros = vec![0.0_f64; m];
        let base_inj = ch.compute_total_injections(state, &zeros);
        let f_base = ch.network.compute_flows(&base_inj);

        let mut action = if endgame_steps > 0 && h - t <= endgame_steps {
            solve_endgame_lp(ch, state, &ptdf_bat, &f_base, &exog_flows, &p_cong, &safe_limits)
        } else {
            let f_shift = if fleet_weight > 1e-6 && !fleet_wedge.is_empty() {
                let tot_soc: f64 = state.socs.iter().sum();
                let pos = ((tot_soc - fleet_s_min) / (fleet_s_max - fleet_s_min).max(1e-6)) * 16.0;
                let k = (pos.floor() as usize).min(15);
                fleet_weight * fleet_wedge[t][k]
            } else {
                0.0
            };

            let rt_bat: Vec<f64> = (0..m).map(|b| state.rt_prices[ch.batteries[b].node]).collect();
            let v_next_refs: Vec<&[f64]> = (0..m).map(|b| v_table[b][t + 1].as_slice()).collect();
            let segs = build_step_segments(
                ch,
                &state.socs,
                &state.action_bounds,
                &rt_bat,
                &v_next_refs,
                soc_bins,
                main_stride,
                f_shift,
                m <= 60,
            );
            let (u_act, _) = solve_step_lp(m, l_cnt, &segs, &ptdf_bat, &f_base, &safe_limits);
            u_act
        };

        for b in 0..m {
            let (lo, hi) = state.action_bounds[b];
            action[b] = quantize_inward(action[b], lo, hi);
        }

        let mut inj = ch.compute_total_injections(state, &action);
        let mut fl = ch.network.compute_flows(&inj);
        if ch.network.verify_flows(&fl).is_err() {
            for _ in 0..10 {
                let mut worst_l = None;
                let mut worst_v = 0.0_f64;
                for l in 0..l_cnt {
                    let v = fl[l].abs() - safe_limits[l];
                    if v > worst_v {
                        worst_v = v;
                        worst_l = Some(l);
                    }
                }
                let Some(l_idx) = worst_l else {
                    break;
                };
                let sgn = if fl[l_idx] > 0.0 { 1.0 } else { -1.0 };
                let mut tot_off = 0.0_f64;
                for b in 0..m {
                    let c = sgn * ptdf_bat[b][l_idx] * action[b];
                    if c > 0.0 {
                        tot_off += c;
                    }
                }
                if tot_off > 1e-9 {
                    let trim = ((worst_v + 1e-3) / tot_off).clamp(0.0, 1.0);
                    for b in 0..m {
                        let c = sgn * ptdf_bat[b][l_idx] * action[b];
                        if c > 0.0 {
                            let (lo, hi) = state.action_bounds[b];
                            action[b] = quantize_inward(action[b] * (1.0 - trim), lo, hi);
                        }
                    }
                } else {
                    for b in 0..m {
                        let (lo, hi) = state.action_bounds[b];
                        action[b] = quantize_inward(action[b] * 0.5, lo, hi);
                    }
                }
                inj = ch.compute_total_injections(state, &action);
                fl = ch.network.compute_flows(&inj);
                if ch.network.verify_flows(&fl).is_ok() {
                    break;
                }
            }
            if ch.network.verify_flows(&fl).is_err() {
                for _ in 0..12 {
                    for b in 0..m {
                        let (lo, hi) = state.action_bounds[b];
                        action[b] = quantize_inward(action[b] * 0.5, lo, hi);
                    }
                    inj = ch.compute_total_injections(state, &action);
                    fl = ch.network.compute_flows(&inj);
                    if ch.network.verify_flows(&fl).is_ok() {
                        break;
                    }
                }
                if ch.network.verify_flows(&fl).is_err() {
                    action.fill(0.0);
                }
            }
        }

        Ok(action)
    };

    let solution = challenge.grid_optimize(&policy)?;
    save_solution(&solution)?;
    Ok(())
}
