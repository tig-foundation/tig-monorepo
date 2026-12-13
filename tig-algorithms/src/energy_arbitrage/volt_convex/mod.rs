use anyhow::Result;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::cell::RefCell;
use tig_challenges::energy_arbitrage::*;

const S_AGG: usize = 25;
const S_MAX: usize = 49;
const MAX_CANDS: usize = S_MAX + 2;

const DT: f64 = 0.25;
const TX: f64 = 0.25;
const EPS: f64 = 1e-12;
const LAMBDA_MIN: f64 = -200.0;
const LAMBDA_MAX: f64 = 5000.0;
const GAMMA_PRICE: f64 = 20.0;
const HALF_NORM_MEAN: f64 = 0.7978845608028654;
const INV_PI: f64 = 0.3183098861837907;

const HN6_Z: [f64; 6] = [
    0.1111581185534715,
    0.5469321191088982,
    1.2253163096925022,
    2.0728100601779404,
    3.0726728335048996,
    4.2947122699445561,
];
const HN6_W: [f64; 6] = [
    0.2221210728708462,
    0.3939783271051240,
    0.2902862835644400,
    0.0857716408753569,
    0.0077315622312372,
    0.0001111133529955,
];

const GH3_Z: [f64; 3] = [-1.7320508075688772, 0.0, 1.7320508075688772];
const GH3_W: [f64; 3] = [1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0];

const SALVAGE_STEPS: usize = 24;
const LP_ROWS_PER_ROUND: usize = 8;
const MOVE_EVERY: usize = 8;

#[derive(Clone, Copy)]
struct PhysicsProfile {
    s_coarse: usize,
    s_fine: usize,
    main_stride: usize,
    rollout_stride_coarse: usize,
    rollout_stride_fine: usize,
    rounds: usize,
    seeds_last: u64,
    rho_rollout: f64,
    corr_all_rounds: bool,
    rollout_jumps: bool,
    jump_mean_weight: f64,
    pi_scale: f64,
    pi_damp: f64,
    theta_dir: f64,
    smooth_w: usize,
    deliver_floor: f64,
    dp_power_level: f64,
    dp_power_gamma: f64,
    salvage_frac: f64,
    fleet_corr: f64,
    refresh_steps: [usize; 2],
    ref_seeds: u64,
    active_frac: f64,
    high_vol_tight: f64,
}

impl PhysicsProfile {
    fn from_challenge(ch: &Challenge, net: &Net, fmr: f64) -> Self {
        let m = ch.batteries.len();
        let h = ch.num_steps;
        let sigma = ch.market.params.volatility;
        let rho_j = ch.market.params.jump_probability;
        let alpha = ch.market.params.tail_index.max(1.05);
        let tail_mean = rho_j * alpha / (alpha - 1.0);
        let stoch_risk = sigma + 2.0 * tail_mean;
        let days = h as f64 / 96.0;
        let active_frac = net.active_idx.len() as f64 / (h * net.lcount).max(1) as f64;
        let work = (m as f64) * (h as f64);

        let scale = ((work.max(100.0).log10() - 3.25) / 1.0).clamp(0.0, 1.0);
        let mild_grid = ((fmr - 0.08) / 0.18).clamp(0.0, 1.0);
        let tight_corridor = ((0.28 - fmr) / 0.16).clamp(0.0, 1.0);
        let high_stoch = ((stoch_risk - 0.24) / 0.14).clamp(0.0, 1.0);
        let hvt_raw = high_stoch * tight_corridor;
        let high_vol_tight = hvt_raw * hvt_raw;
        let sev_stoch = ((stoch_risk - 0.30) / 0.16).clamp(0.0, 1.0);
        let sev_sat = ((active_frac - 0.78) / 0.18).clamp(0.0, 1.0);
        let sev_fmr = ((0.10 - fmr) / 0.055).clamp(0.0, 1.0);
        let bottleneck_sev = (sev_stoch * sev_sat * sev_fmr).max(sev_fmr * sev_fmr * sev_sat * sev_sat);

        let to_odd = |v: f64, lo: usize, hi: usize| -> usize {
            let k = ((v - 1.0) * 0.5).round().max(0.0) as usize;
            (2 * k + 1).clamp(lo, hi)
        };
        let s_coarse = to_odd(25.0 - 14.0 * scale, 13, 25);
        let s_fine = to_odd(37.0 - 17.0 * scale * scale + 6.0 * bottleneck_sev, 25, 37);
        let main_stride = 1;
        let stride_frac = (0.33 + 1.15 * scale).clamp(0.33, 1.0);
        let rollout_stride_coarse = (((s_coarse - 1) as f64 * stride_frac).round() as usize)
            .clamp(1, (s_coarse - 1).max(1));
        let rollout_stride_fine = (((s_fine - 1) as f64 * stride_frac).round() as usize)
            .clamp(1, (s_fine - 1).max(1));

        let rounds = (4.0 - (0.45 * scale + 0.55 * high_vol_tight))
            .round()
            .clamp(3.0, 4.0) as usize;
        let w_dual_price = mild_grid.max(high_vol_tight);
        let rho_rollout = 0.70 * w_dual_price;
        let corr_all_rounds = bottleneck_sev > 0.40;
        let rollout_jumps = mild_grid >= 0.5 && active_frac < 0.35;
        let jump_mean_weight = high_vol_tight;
        let seeds_last: u64 = 2 * ((1.0 + mild_grid).round().clamp(1.0, 2.0) as u64);

        let theta_dir = (0.15 * high_vol_tight + 0.15 * bottleneck_sev).clamp(0.0, 0.32);
        let pi_scale = (1.0 - 0.15 * high_vol_tight - 0.05 * bottleneck_sev).clamp(0.75, 1.0);
        let pi_damp = (0.50 + 0.30 * high_vol_tight - 0.05 * bottleneck_sev).clamp(0.50, 0.85);
        let smooth_w = (1.0 + ((days - 1.0) * (1.0 - bottleneck_sev)).clamp(0.0, 1.0)).round()
            as usize;

        let deliver_floor = (0.80 + 0.20 * w_dual_price).clamp(0.80, 1.0);
        let dp_power_level = 1.0 - 0.40 * bottleneck_sev;
        let dp_power_gamma = 0.60 * bottleneck_sev;
        let salvage_frac = 0.10 * high_vol_tight * (1.0 - bottleneck_sev);
        let fleet_corr = 0.05 * (1.0 - bottleneck_sev);

        let refresh_steps = if days > 1.25 && active_frac >= 0.35 && h >= 24 {
            let f1 = (1.0 / 3.0) + (1.0 / 6.0) * bottleneck_sev;
            let f2 = (2.0 / 3.0) + (1.0 / 12.0) * bottleneck_sev;
            [
                ((h as f64 * f1).round() as usize).clamp(1, h - 1),
                ((h as f64 * f2).round() as usize).clamp(1, h - 1),
            ]
        } else {
            [0, 0]
        };

        PhysicsProfile {
            s_coarse,
            s_fine,
            main_stride,
            rollout_stride_coarse,
            rollout_stride_fine,
            rounds,
            seeds_last,
            rho_rollout,
            corr_all_rounds,
            rollout_jumps,
            jump_mean_weight,
            pi_scale,
            pi_damp,
            theta_dir,
            smooth_w,
            deliver_floor,
            dp_power_level,
            dp_power_gamma,
            salvage_frac,
            fleet_corr,
            refresh_steps,
            ref_seeds: 2,
            active_frac,
            high_vol_tight,
        }
    }
}

thread_local! {
    static LP_SCRATCH: RefCell<LpScratch> = RefCell::new(LpScratch::new());
    static EG_SCRATCH: RefCell<EndgameScratch> = RefCell::new(EndgameScratch::new());
}

const PSI_N: usize = 512;
const PSI_ZMIN: f64 = -8.0;
const PSI_ZMAX: f64 = 8.0;
const PSI_DZ: f64 = (PSI_ZMAX - PSI_ZMIN) / PSI_N as f64;
const PSI_INV_DZ: f64 = 1.0 / PSI_DZ;

fn norm_cdf_exact(z: f64) -> f64 {
    if z < -8.5 {
        return 0.0;
    }
    if z > 8.5 {
        return 1.0;
    }
    let ax = z.abs();
    let inv_sqrt_2pi = 1.0 / (2.0 * std::f64::consts::PI).sqrt();
    let pdf = (-0.5 * ax * ax).exp() * inv_sqrt_2pi;
    if ax < 3.0 {
        let mut s = ax;
        let mut t = ax;
        let x2 = ax * ax;
        for k in 1..45 {
            t *= x2 / (2 * k + 1) as f64;
            s += t;
            if t < 1e-17 {
                break;
            }
        }
        let c = 0.5 + pdf * s;
        if z >= 0.0 { c } else { 1.0 - c }
    } else {
        let mut f = ax;
        for k in (1..=40).rev() {
            f = ax + (k as f64) / f;
        }
        let tail = pdf / f;
        if z >= 0.0 { 1.0 - tail } else { tail }
    }
}

fn build_psi_tab() -> [[f64; 4]; PSI_N] {
    let inv_sqrt_2pi = 1.0 / (2.0 * std::f64::consts::PI).sqrt();
    let mut tab = [[0.0_f64; 4]; PSI_N];
    for (k, slot) in tab.iter_mut().enumerate() {
        let zm = PSI_ZMIN + (k as f64 + 0.5) * PSI_DZ;
        let phi = (-0.5 * zm * zm).exp() * inv_sqrt_2pi;
        let cdf = norm_cdf_exact(zm);
        let psi0 = zm * cdf + phi;
        *slot = [psi0, cdf, 0.5 * phi, -zm * phi / 6.0];
    }
    tab
}

#[inline(always)]
fn psi_fast(tab: &[[f64; 4]; PSI_N], z: f64) -> f64 {
    if z <= PSI_ZMIN {
        return 0.0;
    }
    if z >= PSI_ZMAX {
        return z;
    }
    let u = (z - PSI_ZMIN) * PSI_INV_DZ;
    let idx = (u as usize).min(PSI_N - 1);
    let e = &tab[idx];
    let d = (u - (idx as f64 + 0.5)) * PSI_DZ;
    e[0] + d * (e[1] + d * (e[2] + d * e[3]))
}

#[inline(always)]
fn c_norm_fast(tab: &[[f64; 4]; PSI_N], tau: f64, mu: f64, s: f64, inv_s: f64) -> f64 {
    if s <= 1e-12 {
        (mu - tau).max(0.0)
    } else {
        s * psi_fast(tab, (mu - tau) * inv_s)
    }
}

#[inline(always)]
fn fast_pow_gt1(r: f64, p: f64) -> f64 {
    if !r.is_finite() {
        return 0.0;
    }
    if r <= 1.0 {
        return 1.0;
    }
    let bits = r.to_bits();
    let mut e = ((bits >> 52) as i64) - 1023;
    let mut m = f64::from_bits((bits & 0x000F_FFFF_FFFF_FFFF) | 0x3FF0_0000_0000_0000);
    if m > 1.4142135623730951 {
        m *= 0.5;
        e += 1;
    }
    let u = (m - 1.0) / (m + 1.0);
    let u2 = u * u;
    let poly_log = 1.0
        + u2 * (0.3333333333333333
            + u2 * (0.2 + u2 * (0.14285714285714285 + u2 * 0.1111111111111111)));
    let log2_r = e as f64 + 2.8853900817779268 * u * poly_log;

    let x = p * log2_r;
    if x <= -1022.0 {
        return 0.0;
    }
    if x >= 1023.0 {
        return if p < 0.0 { 0.0 } else { f64::INFINITY };
    }
    let k = if x >= 0.0 {
        (x + 0.5) as i64
    } else {
        (x - 0.5) as i64
    };
    let f = (x - k as f64) * 0.6931471805599453;
    let exp_f = 1.0
        + f * (1.0
            + f * (0.5
                + f * (0.16666666666666666
                    + f * (0.041666666666666664
                        + f * (0.008333333333333333
                            + f * (0.001388888888888889
                                + f * 0.0001984126984126984))))));
    let scale = f64::from_bits(((k + 1023) as u64) << 52);
    scale * exp_f
}

#[derive(Clone, Copy)]
enum AlphaMode {
    A25,
    A30,
    A35,
    A40,
    Gen(f64),
}

impl AlphaMode {
    fn from_alpha(alpha: f64) -> Self {
        if (alpha - 2.5).abs() < 1e-9 {
            AlphaMode::A25
        } else if (alpha - 3.0).abs() < 1e-9 {
            AlphaMode::A30
        } else if (alpha - 3.5).abs() < 1e-9 {
            AlphaMode::A35
        } else if (alpha - 4.0).abs() < 1e-9 {
            AlphaMode::A40
        } else {
            AlphaMode::Gen(1.0 - alpha)
        }
    }

    #[inline(always)]
    fn pow_1_minus_alpha(self, r: f64) -> f64 {
        match self {
            AlphaMode::A25 => 1.0 / (r * r.sqrt()),
            AlphaMode::A30 => 1.0 / (r * r),
            AlphaMode::A35 => {
                let r2 = r * r;
                1.0 / (r2 * r.sqrt())
            }
            AlphaMode::A40 => {
                let r2 = r * r;
                1.0 / (r2 * r)
            }
            AlphaMode::Gen(p) => fast_pow_gt1(r, p),
        }
    }
}

const CALL_LUT_M: usize = 32;
const CALL_LUT_STRIDE: usize = CALL_LUT_M - 1;

#[derive(Clone, Copy)]
struct NodeDist {
    da: f64,
    inv_da: f64,
    s0: f64,
    inv_s0: f64,
    q: f64,
    y_gh: [f64; 3],
    d_mean_jump: f64,
    d_tail_scale: f64,
    c_max: f64,
    mu_clamped: f64,
    tau_lo: f64,
    tau_mid: f64,
    inv_dtau: f64,
    lut_off: u32,
}

impl NodeDist {
    fn empty(da: f64) -> Self {
        NodeDist {
            da,
            inv_da: 0.0,
            s0: 0.0,
            inv_s0: 0.0,
            q: 0.0,
            y_gh: [da; 3],
            d_mean_jump: 0.0,
            d_tail_scale: 0.0,
            c_max: 0.0,
            mu_clamped: da,
            tau_lo: LAMBDA_MIN,
            tau_mid: LAMBDA_MIN,
            inv_dtau: 0.0,
            lut_off: u32::MAX,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn new(
        tab: &[[f64; 4]; PSI_N],
        da: f64,
        q: f64,
        sigma: f64,
        rho_j: f64,
        alpha: f64,
        amode: AlphaMode,
        lut_buf: Option<&mut Vec<[f64; 3]>>,
    ) -> Self {
        let alpha_eff = alpha.max(1.05);
        let s0 = (da * sigma).abs();
        let inv_s0 = if s0 > 1e-12 { 1.0 / s0 } else { 0.0 };
        let inv_da = if da > 1e-12 { 1.0 / da } else { 0.0 };
        let (prem_mean, y_mean, s_y, inv_sy) = if q <= 0.0 {
            (0.0, da, s0, inv_s0)
        } else {
            let pm = q * (0.5 * GAMMA_PRICE * HALF_NORM_MEAN);
            let sy = (s0 * s0 + 200.0 * q * (1.0 - q * INV_PI)).max(0.0).sqrt();
            let isy = if sy > 1e-12 { 1.0 / sy } else { 0.0 };
            (pm, da + pm, sy, isy)
        };
        let y_gh = [
            y_mean + s_y * GH3_Z[0],
            y_mean + s_y * GH3_Z[1],
            y_mean + s_y * GH3_Z[2],
        ];
        let d_mean_jump = da * alpha_eff / (alpha_eff - 1.0);
        let d_tail_scale = da / (alpha_eff - 1.0);
        let mut nd = NodeDist {
            da,
            inv_da,
            s0,
            inv_s0,
            q,
            y_gh,
            d_mean_jump,
            d_tail_scale,
            c_max: 0.0,
            mu_clamped: 0.0,
            tau_lo: LAMBDA_MIN,
            tau_mid: LAMBDA_MIN,
            inv_dtau: 0.0,
            lut_off: u32::MAX,
        };
        let w_nj = 1.0 - rho_j;
        let small_q = q <= 0.001;
        let da_pos = da > 1e-12;
        let y_thr0 = y_gh[0] + da;
        let y_thr1 = y_gh[1] + da;
        let y_thr2 = y_gh[2] + da;
        let y_lin_all = y_mean + d_mean_jump;
        let y_lin0 = y_gh[0] + d_mean_jump;
        let y_lin1 = y_gh[1] + d_mean_jump;
        let y_lin2 = y_gh[2] + d_mean_jump;
        let w_no_cong = 1.0 - 0.5 * q;
        let half_q = 0.5 * q;
        let mu_hn = [
            da + GAMMA_PRICE * HN6_Z[0],
            da + GAMMA_PRICE * HN6_Z[1],
            da + GAMMA_PRICE * HN6_Z[2],
            da + GAMMA_PRICE * HN6_Z[3],
            da + GAMMA_PRICE * HN6_Z[4],
            da + GAMMA_PRICE * HN6_Z[5],
        ];

        let eval_jump = |tau: f64| -> f64 {
            if rho_j <= 0.0 {
                return 0.0;
            }
            if !da_pos {
                return GH3_W[0] * (y_lin0 - tau).max(0.0)
                    + GH3_W[1] * (y_lin1 - tau).max(0.0)
                    + GH3_W[2] * (y_lin2 - tau).max(0.0);
            }
            if tau <= y_thr0 {
                return y_lin_all - tau;
            }
            let c0 = d_tail_scale * amode.pow_1_minus_alpha((tau - y_gh[0]) * inv_da);
            let c1 = if tau <= y_thr1 {
                y_lin1 - tau
            } else {
                d_tail_scale * amode.pow_1_minus_alpha((tau - y_gh[1]) * inv_da)
            };
            let c2 = if tau <= y_thr2 {
                y_lin2 - tau
            } else {
                d_tail_scale * amode.pow_1_minus_alpha((tau - y_gh[2]) * inv_da)
            };
            GH3_W[0] * c0 + GH3_W[1] * c1 + GH3_W[2] * c2
        };

        let eval_unclamped = |tau: f64| -> f64 {
            let no_jump = if small_q {
                c_norm_fast(tab, tau, y_mean, s_y, inv_sy)
            } else {
                let nj = w_no_cong * c_norm_fast(tab, tau, da, s0, inv_s0);
                let c1 = HN6_W[0] * c_norm_fast(tab, tau, mu_hn[0], s0, inv_s0)
                    + HN6_W[1] * c_norm_fast(tab, tau, mu_hn[1], s0, inv_s0)
                    + HN6_W[2] * c_norm_fast(tab, tau, mu_hn[2], s0, inv_s0)
                    + HN6_W[3] * c_norm_fast(tab, tau, mu_hn[3], s0, inv_s0)
                    + HN6_W[4] * c_norm_fast(tab, tau, mu_hn[4], s0, inv_s0)
                    + HN6_W[5] * c_norm_fast(tab, tau, mu_hn[5], s0, inv_s0);
                nj + half_q * c1
            };
            w_nj * no_jump + rho_j * eval_jump(tau)
        };

        let c_max = eval_unclamped(LAMBDA_MAX);
        let c_min = eval_unclamped(LAMBDA_MIN);
        nd.c_max = c_max;
        nd.mu_clamped = LAMBDA_MIN + c_min - c_max;

        if let Some(buf) = lut_buf {
            let tau_lo = (da - 4.8 * s0).clamp(LAMBDA_MIN, LAMBDA_MAX - 4.0);
            let cong_pad = if q > 0.005 { 90.0 } else { prem_mean + 4.8 * s_y };
            let tau_mid = (da + 4.8 * s0 + cong_pad)
                .max(y_gh[2] + da.max(0.0) + 0.5)
                .max(tau_lo + 4.0)
                .min(LAMBDA_MAX);
            let dtau = (tau_mid - tau_lo) / CALL_LUT_M as f64;
            nd.tau_lo = tau_lo;
            nd.tau_mid = tau_mid;
            nd.inv_dtau = 1.0 / dtau;
            let off = buf.len() as u32;
            nd.lut_off = off;
            let mut tmp = [0.0_f64; CALL_LUT_M + 1];
            if small_q {
                if s_y > 1e-12 {
                    let w_sy = w_nj * s_y;
                    let dz = -dtau * inv_sy;
                    let mut z = (y_mean - tau_lo) * inv_sy;
                    for (k, slot) in tmp.iter_mut().enumerate() {
                        let t_k = tau_lo + k as f64 * dtau;
                        *slot = (w_sy * psi_fast(tab, z) + rho_j * eval_jump(t_k) - c_max).max(0.0);
                        z += dz;
                    }
                } else {
                    for (k, slot) in tmp.iter_mut().enumerate() {
                        let t_k = tau_lo + k as f64 * dtau;
                        let nj = (y_mean - t_k).max(0.0);
                        *slot = (w_nj * nj + rho_j * eval_jump(t_k) - c_max).max(0.0);
                    }
                }
            } else if s0 > 1e-12 {
                let d0 = GAMMA_PRICE * HN6_Z[0] * inv_s0;
                let d1 = GAMMA_PRICE * HN6_Z[1] * inv_s0;
                let d2 = GAMMA_PRICE * HN6_Z[2] * inv_s0;
                let d3 = GAMMA_PRICE * HN6_Z[3] * inv_s0;
                let d4 = GAMMA_PRICE * HN6_Z[4] * inv_s0;
                let d5 = GAMMA_PRICE * HN6_Z[5] * inv_s0;
                let w_s0 = w_nj * s0;
                let dz = -dtau * inv_s0;
                let mut z0 = (da - tau_lo) * inv_s0;
                for (k, slot) in tmp.iter_mut().enumerate() {
                    let t_k = tau_lo + k as f64 * dtau;
                    let psi_sum = w_no_cong * psi_fast(tab, z0)
                        + half_q
                            * (HN6_W[0] * psi_fast(tab, z0 + d0)
                                + HN6_W[1] * psi_fast(tab, z0 + d1)
                                + HN6_W[2] * psi_fast(tab, z0 + d2)
                                + HN6_W[3] * psi_fast(tab, z0 + d3)
                                + HN6_W[4] * psi_fast(tab, z0 + d4)
                                + HN6_W[5] * psi_fast(tab, z0 + d5));
                    *slot = (w_s0 * psi_sum + rho_j * eval_jump(t_k) - c_max).max(0.0);
                    z0 += dz;
                }
            } else {
                for (k, slot) in tmp.iter_mut().enumerate() {
                    let t_k = tau_lo + k as f64 * dtau;
                    let nj = w_no_cong * (da - t_k).max(0.0)
                        + half_q
                            * (HN6_W[0] * (mu_hn[0] - t_k).max(0.0)
                                + HN6_W[1] * (mu_hn[1] - t_k).max(0.0)
                                + HN6_W[2] * (mu_hn[2] - t_k).max(0.0)
                                + HN6_W[3] * (mu_hn[3] - t_k).max(0.0)
                                + HN6_W[4] * (mu_hn[4] - t_k).max(0.0)
                                + HN6_W[5] * (mu_hn[5] - t_k).max(0.0));
                    *slot = (w_nj * nj + rho_j * eval_jump(t_k) - c_max).max(0.0);
                }
            }
            let mut coeffs = [[0.0_f64; 3]; CALL_LUT_STRIDE];
            for j in 0..CALL_LUT_STRIDE {
                let v0 = tmp[j];
                let d01 = tmp[j + 1] - v0;
                let d12 = tmp[j + 2] - tmp[j + 1];
                let c2 = 0.5 * (d12 - d01);
                let c1 = d01 - c2;
                coeffs[j] = [v0, c1, c2];
            }
            buf.extend_from_slice(&coeffs);
        }
        nd
    }

    #[inline(always)]
    fn call_unclamped_exact(
        &self,
        tab: &[[f64; 4]; PSI_N],
        tau: f64,
        rho_j: f64,
        amode: AlphaMode,
    ) -> f64 {
        let no_jump = if self.q <= 0.001 {
            let mu_eff = self.da + self.q * (0.5 * GAMMA_PRICE * HALF_NORM_MEAN);
            let s_eff = (self.s0 * self.s0 + 200.0 * self.q * (1.0 - self.q * INV_PI))
                .max(0.0)
                .sqrt();
            let inv_se = if s_eff > 1e-12 { 1.0 / s_eff } else { 0.0 };
            c_norm_fast(tab, tau, mu_eff, s_eff, inv_se)
        } else {
            let w_no_cong = 1.0 - 0.5 * self.q;
            let nj = w_no_cong * c_norm_fast(tab, tau, self.da, self.s0, self.inv_s0);
            let mut c1 = 0.0;
            for k in 0..6 {
                c1 += HN6_W[k]
                    * c_norm_fast(tab, tau, self.da + GAMMA_PRICE * HN6_Z[k], self.s0, self.inv_s0);
            }
            nj + 0.5 * self.q * c1
        };
        let mut jump = 0.0;
        if self.da <= 1e-12 {
            for m in 0..3 {
                jump += GH3_W[m] * (self.y_gh[m] + self.d_mean_jump - tau).max(0.0);
            }
        } else {
            for m in 0..3 {
                let ym = self.y_gh[m];
                let c_p = if tau <= ym + self.da {
                    ym + self.d_mean_jump - tau
                } else {
                    let r = (tau - ym) * self.inv_da;
                    self.d_tail_scale * amode.pow_1_minus_alpha(r)
                };
                jump += GH3_W[m] * c_p;
            }
        }
        (1.0 - rho_j) * no_jump + rho_j * jump
    }

    #[inline(always)]
    fn call_clamped(
        &self,
        tab: &[[f64; 4]; PSI_N],
        lut_data: &[[f64; 3]],
        tau: f64,
        rho_j: f64,
        amode: AlphaMode,
    ) -> f64 {
        if tau >= LAMBDA_MAX {
            return 0.0;
        }
        if self.lut_off != u32::MAX {
            if tau <= self.tau_lo {
                return self.mu_clamped - tau;
            }
            if tau < self.tau_mid {
                let base = self.lut_off as usize;
                let w = (tau - self.tau_lo) * self.inv_dtau;
                let j_u = (w as u8).min((CALL_LUT_M - 2) as u8);
                let z = w - f64::from(j_u);
                let j = j_u as usize;
                let [v0, c1, c2] = lut_data[base + j];
                return (v0 + z * (c1 + z * c2)).max(0.0);
            }
            if self.da <= 1e-12 {
                return 0.0;
            }
            let mut jump = 0.0;
            for m in 0..3 {
                let r = (tau - self.y_gh[m]) * self.inv_da;
                jump += GH3_W[m] * amode.pow_1_minus_alpha(r);
            }
            return (rho_j * self.d_tail_scale * jump - self.c_max).max(0.0);
        }
        if tau <= LAMBDA_MIN {
            return self.mu_clamped - tau;
        }
        (self.call_unclamped_exact(tab, tau, rho_j, amode) - self.c_max).max(0.0)
    }
}

#[derive(Serialize, Deserialize)]
pub struct Hyperparameters {}

pub fn help() {
    println!("volt_convex");
}

pub fn solve_challenge(
    challenge: &Challenge,
    save_solution: &dyn Fn(&Solution) -> Result<()>,
    hyperparameters: &Option<Map<String, Value>>,
) -> Result<()> {
    let _ = hyperparameters;
    let planner = Planner::new(challenge);
    let solution = challenge.grid_optimize(&|ch, state| planner.act(ch, state))?;
    save_solution(&solution)?;
    Ok(())
}

fn build_pi_and_spread(
    pi_pos: &[f64],
    pi_neg: &[f64],
    prof: &PhysicsProfile,
) -> (Vec<f64>, Vec<f64>) {
    let len = pi_pos.len();
    let sc = prof.pi_scale;
    let th = prof.theta_dir;
    if th > 1e-9 {
        let s_net = sc * (1.0 + 0.5 * th);
        let s_l1 = sc * 0.5 * th;
        let mut pi = Vec::with_capacity(len);
        let mut sp = Vec::with_capacity(len);
        for i in 0..len {
            pi.push(s_net * (pi_pos[i] - pi_neg[i]));
            sp.push(s_l1 * (pi_pos[i] + pi_neg[i]));
        }
        (pi, sp)
    } else {
        let mut pi = Vec::with_capacity(len);
        for i in 0..len {
            pi.push(sc * (pi_pos[i] - pi_neg[i]));
        }
        (pi, Vec::new())
    }
}

pub struct Planner {
    prof: PhysicsProfile,
    values_coarse: Vec<f64>,
    net: Net,
    refined: RefCell<Option<Vec<f64>>>,
    pi_pos_cur: RefCell<Vec<f64>>,
    pi_neg_cur: RefCell<Vec<f64>>,
    exec_cur: RefCell<Vec<(f64, f64)>>,
    planned_socs: RefCell<[Vec<f64>; 2]>,
    agg: RefCell<Option<(Vec<f64>, f64, f64)>>,
    hints: RefCell<Vec<Vec<(usize, usize)>>>,
    eg_rows: RefCell<Vec<(u8, usize, usize, usize)>>,
    egs_runtime: std::cell::Cell<usize>,
}

impl Planner {
    pub fn new(ch: &Challenge) -> Self {
        let mut net = Net::new(ch);
        let h = ch.num_steps;
        let m = ch.batteries.len();
        let fmr = if m == 0 || h == 0 || net.lcount == 0 {
            1.0
        } else {
            let tot_p: f64 = ch
                .batteries
                .iter()
                .map(|b| b.power_discharge_mw + b.power_charge_mw)
                .sum();
            if tot_p <= 1e-12 {
                1.0
            } else {
                let n_samp = 8usize.min(h).max(1);
                let mut sum_r = 0.0;
                for s in 0..n_samp {
                    let t = (s * h) / n_samp;
                    let md = fleet_max_move(ch, &net, t, 1.0);
                    let mc = fleet_max_move(ch, &net, t, -1.0);
                    sum_r += (md + mc) / tot_p;
                }
                (sum_r / n_samp as f64).clamp(0.0, 1.0)
            }
        };
        let prof = PhysicsProfile::from_challenge(ch, &net, fmr);
        if prof.deliver_floor < 0.99 && prof.dp_power_level > 0.99 {
            net.deliver = deliverability_compute(ch, &net.pm, &net.exo_flows);
        }
        let values_coarse =
            compile_tables_shift(ch, &net, &prof, prof.s_coarse, 0, &[], &[], &[], None);
        Planner {
            prof,
            values_coarse,
            net,
            refined: RefCell::new(None),
            pi_pos_cur: RefCell::new(Vec::new()),
            pi_neg_cur: RefCell::new(Vec::new()),
            exec_cur: RefCell::new(Vec::new()),
            planned_socs: RefCell::new([Vec::new(), Vec::new()]),
            agg: RefCell::new(None),
            hints: RefCell::new(Vec::new()),
            eg_rows: RefCell::new(Vec::new()),
            egs_runtime: std::cell::Cell::new(2),
        }
    }

    pub fn prepare(&self, ch: &Challenge, state: &State) {
        if self.refined.borrow().is_some() {
            return;
        }
        let prof = &self.prof;
        let m = ch.batteries.len();
        let h = ch.num_steps;
        if m == 0 || h == 0 {
            *self.refined.borrow_mut() = Some(Vec::new());
            return;
        }
        let sc = prof.s_coarse;
        let mut hints = vec![Vec::new(); h];
        let mut planned = [Vec::new(), Vec::new()];
        let (mut pi_pos, mut pi_neg, mut exec_r) = congestion_prices_bi(
            ch,
            state,
            &self.values_coarse,
            &self.net,
            prof,
            sc,
            prof.rollout_stride_coarse,
            &mut hints,
            0,
            None,
            Some(&mut planned),
        );
        for r in 1..prof.rounds {
            let (pi_tmp, sp_tmp) = build_pi_and_spread(&pi_pos, &pi_neg, prof);
            let tk = compile_tables_shift(ch, &self.net, prof, sc, 0, &pi_tmp, &sp_tmp, &exec_r, None);
            let (pk_pos, pk_neg, ex_k) = if r + 1 == prof.rounds || prof.corr_all_rounds {
                let ns = prof.seeds_last;
                let mut acc_p = vec![0.0; pi_pos.len()];
                let mut acc_n = vec![0.0; pi_neg.len()];
                let mut acc_e = vec![(0.0, 0.0); m];
                let w_s = 1.0 / ns as f64;
                let seed_base = if r + 1 == prof.rounds { 0 } else { 50 * r as u64 };
                for sd in 1..=ns {
                    let (qp, qn, qe) = congestion_prices_bi(
                        ch,
                        state,
                        &tk,
                        &self.net,
                        prof,
                        sc,
                        prof.rollout_stride_coarse,
                        &mut hints,
                        seed_base + sd,
                        None,
                        None,
                    );
                    for i in 0..acc_p.len() {
                        acc_p[i] += w_s * qp[i];
                        acc_n[i] += w_s * qn[i];
                    }
                    for i in 0..m {
                        acc_e[i].0 += w_s * qe[i].0;
                        acc_e[i].1 += w_s * qe[i].1;
                    }
                }
                (acc_p, acc_n, acc_e)
            } else {
                let want_plan = if r + 2 == prof.rounds { Some(&mut planned) } else { None };
                congestion_prices_bi(
                    ch,
                    state,
                    &tk,
                    &self.net,
                    prof,
                    sc,
                    prof.rollout_stride_coarse,
                    &mut hints,
                    0,
                    None,
                    want_plan,
                )
            };
            let d = prof.pi_damp;
            for i in 0..pi_pos.len() {
                pi_pos[i] = (1.0 - d) * pi_pos[i] + d * pk_pos[i];
                pi_neg[i] = (1.0 - d) * pi_neg[i] + d * pk_neg[i];
            }
            for i in 0..m {
                exec_r[i].0 = 0.5 * exec_r[i].0 + 0.5 * ex_k[i].0;
                exec_r[i].1 = 0.5 * exec_r[i].1 + 0.5 * ex_k[i].1;
            }
        }

        let tail_len = 12usize.min(h);
        let tail_start = h - tail_len;
        let tail_bound = hints[tail_start..h].iter().filter(|v| !v.is_empty()).count();
        let tail_bind_frac = tail_bound as f64 / tail_len.max(1) as f64;
        let cong_need = ((prof.active_frac - 0.30) / 0.20).clamp(0.0, 1.0)
            * ((tail_bind_frac - 0.15) / 0.25).clamp(0.0, 1.0);
        let calm = (1.0 - prof.high_vol_tight).clamp(0.0, 1.0);
        let egs = ((2.0 + 4.0 * cong_need * calm * calm).round() as usize).clamp(2, 6);
        self.egs_runtime.set(egs.min(h));

        let (pi_fin, sp_fin) = build_pi_and_spread(&pi_pos, &pi_neg, prof);
        *self.hints.borrow_mut() = hints;
        if prof.fleet_corr > 1e-9 {
            *self.agg.borrow_mut() = Some(aggregate_table(ch, &self.net, prof, &pi_fin));
        }
        *self.planned_socs.borrow_mut() = planned;
        *self.pi_pos_cur.borrow_mut() = pi_pos;
        *self.pi_neg_cur.borrow_mut() = pi_neg;
        *self.exec_cur.borrow_mut() = exec_r.clone();
        *self.refined.borrow_mut() = Some(compile_tables_shift(
            ch,
            &self.net,
            prof,
            prof.s_fine,
            0,
            &pi_fin,
            &sp_fin,
            &exec_r,
            None,
        ));
    }

    fn refresh(&self, ch: &Challenge, state: &State) {
        let prof = &self.prof;
        let t = state.time_step;
        let h = ch.num_steps;
        let m = ch.batteries.len();
        if t == 0 || t + 8 >= h || m == 0 {
            return;
        }
        let slot = if t == prof.refresh_steps[0] {
            0
        } else if t == prof.refresh_steps[1] {
            1
        } else {
            return;
        };

        {
            let pl = self.planned_socs.borrow();
            if pl[slot].len() == m {
                let mut diff = 0.0;
                let mut span = 0.0;
                for (i, b) in ch.batteries.iter().enumerate() {
                    diff += (state.socs[i] - pl[slot][i]).abs();
                    span += (b.soc_max_mwh - b.soc_min_mwh).max(1e-9);
                }
                if span > 0.0 && diff / span < 0.002 {
                    return;
                }
            }
        }

        let sf = prof.s_fine;
        let mut hints = self.hints.borrow().clone();
        if hints.len() < h {
            hints.resize(h, Vec::new());
        }
        let mut cur = match self.refined.borrow_mut().take() {
            Some(v) => v,
            None => return,
        };
        let mut pi_pos = self.pi_pos_cur.borrow().clone();
        let mut pi_neg = self.pi_neg_cur.borrow().clone();
        let mut exec_r = self.exec_cur.borrow().clone();

        let seeds = prof.ref_seeds;
        let w = 0.5;
        let mut new_p = vec![0.0; m * h];
        let mut new_n = vec![0.0; m * h];
        let mut new_e = vec![(0.0, 0.0); m];
        let w_s = 1.0 / seeds as f64;
        let agg_ref = self.agg.borrow();
        let agg_opt = agg_ref.as_ref().map(|(v, lo, hi)| (v.as_slice(), *lo, *hi));
        for sd in 1..=seeds {
            let seed_val = 100 + sd + 10 * slot as u64;
            let (qp, qn, qe) = congestion_prices_bi(
                ch,
                state,
                &cur,
                &self.net,
                prof,
                sf,
                prof.rollout_stride_fine,
                &mut hints,
                seed_val,
                agg_opt,
                None,
            );
            for idx in 0..new_p.len() {
                new_p[idx] += w_s * qp[idx];
                new_n[idx] += w_s * qn[idx];
            }
            for i in 0..m {
                new_e[i].0 += w_s * qe[i].0;
                new_e[i].1 += w_s * qe[i].1;
            }
        }
        drop(agg_ref);
        for i in 0..m {
            for k in t..h {
                let o = i * h + k;
                pi_pos[o] = (1.0 - w) * pi_pos[o] + w * new_p[o];
                pi_neg[o] = (1.0 - w) * pi_neg[o] + w * new_n[o];
            }
            exec_r[i].0 = 0.5 * exec_r[i].0 + 0.5 * new_e[i].0;
            exec_r[i].1 = 0.5 * exec_r[i].1 + 0.5 * new_e[i].1;
        }
        let (pi_fin, sp_fin) = build_pi_and_spread(&pi_pos, &pi_neg, prof);
        cur = compile_tables_shift(ch, &self.net, prof, sf, t, &pi_fin, &sp_fin, &exec_r, Some(cur));
        *self.hints.borrow_mut() = hints;
        *self.pi_pos_cur.borrow_mut() = pi_pos;
        *self.pi_neg_cur.borrow_mut() = pi_neg;
        *self.exec_cur.borrow_mut() = exec_r;
        *self.refined.borrow_mut() = Some(cur);
    }

    pub fn act(&self, ch: &Challenge, state: &State) -> Result<Vec<f64>> {
        if ch.batteries.is_empty() {
            return Ok(Vec::new());
        }
        self.prepare(ch, state);
        self.refresh(ch, state);
        let agg_b = self.agg.borrow();
        let agg_opt = agg_b.as_ref().map(|(v, lo, hi)| (v.as_slice(), *lo, *hi));
        let hints_b = self.hints.borrow();
        let hint_slice = hints_b.get(state.time_step).map(|v| v.as_slice()).unwrap_or(&[]);
        let mut eg_rows = self.eg_rows.borrow_mut();
        match self.refined.borrow().as_ref() {
            Some(v) => decide(
                ch,
                state,
                v,
                &self.net,
                &self.prof,
                self.prof.s_fine,
                self.egs_runtime.get(),
                agg_opt,
                hint_slice,
                &mut eg_rows,
            ),
            None => decide(
                ch,
                state,
                &self.values_coarse,
                &self.net,
                &self.prof,
                self.prof.s_coarse,
                self.egs_runtime.get(),
                agg_opt,
                hint_slice,
                &mut eg_rows,
            ),
        }
    }
}

#[inline(always)]
fn value_idx_s(bi: usize, t: usize, si: usize, horizon: usize, sg: usize) -> usize {
    (bi * (horizon + 1) + t) * sg + si
}

#[inline(always)]
fn interpolate_s(
    values: &[f64],
    bi: usize,
    t: usize,
    soc: f64,
    lo: f64,
    hi: f64,
    horizon: usize,
    sg: usize,
) -> f64 {
    let span = (hi - lo).max(1e-12);
    let w = ((soc.clamp(lo, hi) - lo) / span * (sg - 1) as f64).clamp(0.0, (sg - 1) as f64);
    let j = (w.floor() as usize).min(sg - 2);
    let z = w - j as f64;
    let base = value_idx_s(bi, t, j, horizon, sg);
    values[base] * (1.0 - z) + values[base + 1] * z
}

#[inline(always)]
fn next_soc(soc: f64, action: f64, eta_charge: f64, eta_discharge: f64) -> f64 {
    if action >= 0.0 {
        soc - DT * action / eta_discharge
    } else {
        soc - DT * action * eta_charge
    }
}

#[inline(always)]
fn compute_bounds_fast(b: &Battery, soc: f64) -> (f64, f64) {
    let headroom = (b.soc_max_mwh - soc).max(0.0);
    let available = (soc - b.soc_min_mwh).max(0.0);
    let max_c = (headroom / (b.efficiency_charge * DT)).min(b.power_charge_mw).max(0.0);
    let max_d = (available * b.efficiency_discharge / DT).min(b.power_discharge_mw).max(0.0);
    (-max_c, max_d)
}

#[inline(always)]
fn pnl(action: f64, price: f64, cap: f64) -> f64 {
    let amp = action.abs();
    let r = amp * DT / cap;
    action * price * DT - TX * amp * DT - r * r
}

#[inline(always)]
fn axpy4_exact(dst: &mut [f64], src: &[f64], alpha: f64) {
    let n = dst.len().min(src.len());
    for (d, &s) in dst[..n].iter_mut().zip(&src[..n]) {
        *d -= alpha * s;
    }
}

#[inline(always)]
fn axpy4(dst: &mut [f64], src: &[f64], alpha: f64) {
    let n = dst.len().min(src.len());
    for (d, &s) in dst[..n].iter_mut().zip(&src[..n]) {
        *d -= alpha * s;
    }
}

#[inline(always)]
fn dot4(a: &[f64], b: &[f64]) -> f64 {
    let mut s0 = 0.0;
    let mut s1 = 0.0;
    let mut s2 = 0.0;
    let mut s3 = 0.0;
    let ac = a.chunks_exact(4);
    let bc = b.chunks_exact(4);
    let ar = ac.remainder();
    let br = bc.remainder();
    for (x, y) in ac.zip(bc) {
        s0 += x[0] * y[0];
        s1 += x[1] * y[1];
        s2 += x[2] * y[2];
        s3 += x[3] * y[3];
    }
    let mut s = (s0 + s1) + (s2 + s3);
    for (&x, &y) in ar.iter().zip(br.iter()) {
        s += x * y;
    }
    s
}

#[derive(Clone, Copy)]
struct BatLpInfo {
    gl: f64,
    gh: f64,
    inv_span: f64,
    deg_k: f64,
    mw_per_ds_dis: f64,
    mw_per_ds_chg: f64,
    ds_per_mw_dis: f64,
    ds_per_mw_chg: f64,
    node: usize,
}

struct Net {
    m: usize,
    k_nodes: usize,
    num_nodes: usize,
    lcount: usize,
    rho_j: f64,
    alpha: f64,
    amode: AlphaMode,
    pm: Vec<f64>,
    pm_node: Vec<f64>,
    pm_node_t: Vec<f64>,
    bat_col: Vec<usize>,
    node_bats_off: Vec<usize>,
    node_bats: Vec<usize>,
    bat_lp: Vec<BatLpInfo>,
    exo_flows: Vec<f64>,
    deliver: Vec<(f64, f64)>,
    cong_prob: Vec<f64>,
    bat_nodes: Vec<usize>,
    dists: Vec<NodeDist>,
    lut_data: Vec<[f64; 3]>,
    active_off: Vec<usize>,
    active_idx: Vec<usize>,
    active_mask: Vec<u8>,
}

impl Net {
    fn new(ch: &Challenge) -> Self {
        let psi_tab = build_psi_tab();
    let tab = &psi_tab;
        let m = ch.batteries.len();
        let h = ch.num_steps;
        let num_nodes = ch.network.num_nodes;
        let lcount = ch.network.flow_limits.len();
        let ptdf = &ch.network.ptdf;

        let mut node_to_col = vec![usize::MAX; num_nodes];
        let mut unique_nodes = Vec::with_capacity(m);
        let mut bat_col = Vec::with_capacity(m);
        for b in &ch.batteries {
            let nc = if node_to_col[b.node] != usize::MAX {
                node_to_col[b.node]
            } else {
                let idx = unique_nodes.len();
                node_to_col[b.node] = idx;
                unique_nodes.push(b.node);
                idx
            };
            bat_col.push(nc);
        }
        let k_nodes = unique_nodes.len();
        let mut node_bats_off = vec![0usize; k_nodes + 1];
        for &nc in &bat_col {
            node_bats_off[nc + 1] += 1;
        }
        for nc in 0..k_nodes {
            node_bats_off[nc + 1] += node_bats_off[nc];
        }
        let mut cursor = node_bats_off[..k_nodes].to_vec();
        let mut node_bats = vec![0usize; m];
        for (bi, &nc) in bat_col.iter().enumerate() {
            node_bats[cursor[nc]] = bi;
            cursor[nc] += 1;
        }

        let mut pm = vec![0.0; lcount * m];
        let mut pm_node = vec![0.0; lcount * k_nodes];
        let mut pm_node_t = vec![0.0; k_nodes * lcount];
        for l in 0..lcount {
            let prow = &ptdf[l];
            let dst = &mut pm[l * m..(l + 1) * m];
            for (i, b) in ch.batteries.iter().enumerate() {
                dst[i] = prow[b.node];
            }
            let ndst = &mut pm_node[l * k_nodes..(l + 1) * k_nodes];
            for (nc, &node) in unique_nodes.iter().enumerate() {
                let v = prow[node];
                ndst[nc] = v;
                pm_node_t[nc * lcount + l] = v;
            }
        }
        let mut bat_lp = Vec::with_capacity(m);
        for b in &ch.batteries {
            let cap = b.capacity_mwh.max(1e-12);
            let gl = b.soc_min_mwh;
            let gh = b.soc_max_mwh;
            let span = gh - gl;
            let inv_span = if span > 1e-12 { 1.0 / span } else { 0.0 };
            let deg_k = (DT / cap) * (DT / cap);
            let ec = b.efficiency_charge;
            let ed = b.efficiency_discharge;
            bat_lp.push(BatLpInfo {
                gl,
                gh,
                inv_span,
                deg_k,
                mw_per_ds_dis: ed / DT,
                mw_per_ds_chg: 1.0 / (DT * ec),
                ds_per_mw_dis: DT / ed,
                ds_per_mw_chg: DT * ec,
                node: b.node,
            });
        }
        let mut exo_flows = vec![0.0; h * lcount];
        for t in 0..h {
            let inj = &ch.exogenous_injections[t];
            let dst = &mut exo_flows[t * lcount..(t + 1) * lcount];
            for l in 0..lcount {
                dst[l] = dot4(&ptdf[l][..num_nodes], &inj[..num_nodes]);
            }
        }

        let mut cong_prob = vec![0.0; h * num_nodes];
        let mut surv = vec![1.0_f64; num_nodes];
        let tau_c = ch.network.congestion_threshold;
        let inv_denom: Vec<f64> = ch
            .network
            .flow_limits
            .iter()
            .map(|&lim| {
                let d = tau_c * lim;
                if d > 1e-12 { 1.0 / d } else { 0.0 }
            })
            .collect();
        for t in 1..h {
            let f_prev = &exo_flows[(t - 1) * lcount..t * lcount];
            surv.fill(1.0);
            for (l, &(u, v)) in ch.network.lines.iter().enumerate() {
                let id = inv_denom[l];
                if id > 0.0 {
                    let r = (f_prev[l].abs() * id).min(1.0);
                    let r2 = r * r;
                    let r4 = r2 * r2;
                    let p = (r4 * r4 * r2).clamp(0.0, 1.0);
                    if p > 1e-15 {
                        surv[u] *= 1.0 - p;
                        surv[v] *= 1.0 - p;
                    }
                }
            }
            let row = &mut cong_prob[t * num_nodes..(t + 1) * num_nodes];
            for k in 0..num_nodes {
                row[k] = 1.0 - surv[k];
            }
        }

        let sigma = ch.market.params.volatility;
        let rho_j = ch.market.params.jump_probability;
        let alpha = ch.market.params.tail_index.max(1.05);
        let amode = AlphaMode::from_alpha(alpha);

        let mut lut_data = Vec::with_capacity(h * k_nodes * CALL_LUT_STRIDE);
        let mut dists = Vec::with_capacity(h * num_nodes);
        for t in 0..h {
            let da_row = &ch.market.day_ahead_prices[t];
            let q_row = &cong_prob[t * num_nodes..(t + 1) * num_nodes];
            for k in 0..num_nodes {
                if node_to_col[k] != usize::MAX {
                    dists.push(NodeDist::new(
                        tab,
                        da_row[k],
                        q_row[k],
                        sigma,
                        rho_j,
                        alpha,
                        amode,
                        Some(&mut lut_data),
                    ));
                } else {
                    dists.push(NodeDist::empty(da_row[k]));
                }
            }
        }

        let mut node_pd = vec![0.0_f64; k_nodes];
        let mut node_pc = vec![0.0_f64; k_nodes];
        for (i, b) in ch.batteries.iter().enumerate() {
            let nc = bat_col[i];
            node_pd[nc] += b.power_discharge_mw;
            node_pc[nc] += b.power_charge_mw;
        }
        let mut f_pos_max = vec![0.0_f64; lcount];
        let mut f_neg_max = vec![0.0_f64; lcount];
        for l in 0..lcount {
            let row = &pm_node[l * k_nodes..(l + 1) * k_nodes];
            let (mut sp, mut sn) = (0.0, 0.0);
            for nc in 0..k_nodes {
                let h_li = row[nc];
                if h_li > 0.0 {
                    sp += h_li * node_pd[nc];
                    sn += h_li * node_pc[nc];
                } else if h_li < 0.0 {
                    let a = -h_li;
                    sp += a * node_pc[nc];
                    sn += a * node_pd[nc];
                }
            }
            f_pos_max[l] = sp;
            f_neg_max[l] = sn;
        }
        let mut active_off = Vec::with_capacity(h + 1);
        let mut active_idx = Vec::with_capacity(h * (lcount / 2 + 1));
        let mut active_mask = Vec::with_capacity(h * (lcount / 2 + 1));
        active_off.push(0);
        for t in 0..h {
            let base = &exo_flows[t * lcount..(t + 1) * lcount];
            for l in 0..lcount {
                let lim = ch.network.flow_limits[l] - 1e-6;
                let mut mask = 0u8;
                if base[l] + f_pos_max[l] > lim {
                    mask |= 1;
                }
                if -base[l] + f_neg_max[l] > lim {
                    mask |= 2;
                }
                if mask != 0 {
                    active_idx.push(l);
                    active_mask.push(mask);
                }
            }
            active_off.push(active_idx.len());
        }

        let deliver = Vec::new();
        Net {
            m,
            k_nodes,
            num_nodes,
            lcount,
            rho_j,
            alpha,
            amode,
            pm,
            pm_node,
            pm_node_t,
            bat_col,
            node_bats_off,
            node_bats,
            bat_lp,
            exo_flows,
            deliver,
            cong_prob,
            bat_nodes: unique_nodes,
            dists,
            lut_data,
            active_off,
            active_idx,
            active_mask,
        }
    }

    #[inline(always)]
    fn node_bats(&self, nc: usize) -> &[usize] {
        &self.node_bats[self.node_bats_off[nc]..self.node_bats_off[nc + 1]]
    }

    #[inline(always)]
    fn active_lines(&self, t: usize) -> &[usize] {
        &self.active_idx[self.active_off[t]..self.active_off[t + 1]]
    }

    #[inline(always)]
    fn active_lines_masked(&self, t: usize) -> (&[usize], &[u8]) {
        let s = self.active_off[t];
        let e = self.active_off[t + 1];
        (&self.active_idx[s..e], &self.active_mask[s..e])
    }

    #[inline(always)]
    fn base_flows(&self, t: usize) -> &[f64] {
        &self.exo_flows[t * self.lcount..(t + 1) * self.lcount]
    }

    #[inline(always)]
    fn node_dist(&self, t: usize, node: usize) -> &NodeDist {
        &self.dists[t * self.num_nodes + node]
    }

    #[inline(always)]
    fn prem_mean(&self, t: usize, node: usize) -> f64 {
        self.cong_prob[t * self.num_nodes + node] * (0.5 * GAMMA_PRICE * HALF_NORM_MEAN)
    }

    #[inline(always)]
    fn within_flows(&self, t: usize, act: &[f64], limits: &[f64]) -> bool {
        let base = self.base_flows(t);
        let kn = self.k_nodes;
        let (a_idx, a_mask) = self.active_lines_masked(t);
        if kn <= 128 {
            let mut u_buf = [0.0_f64; 128];
            let u_node = &mut u_buf[..kn];
            for (i, &u) in act.iter().enumerate() {
                u_node[self.bat_col[i]] += u;
            }
            for (&l, &mask) in a_idx.iter().zip(a_mask.iter()) {
                let row = &self.pm_node[l * kn..(l + 1) * kn];
                let f = base[l] + dot4(row, u_node);
                let lim = limits[l] + 1e-9;
                if !f.is_finite() || ((mask & 1) != 0 && f > lim) || ((mask & 2) != 0 && -f > lim) {
                    return false;
                }
            }
        } else {
            let m = self.m;
            for (&l, &mask) in a_idx.iter().zip(a_mask.iter()) {
                let row = &self.pm[l * m..(l + 1) * m];
                let f = base[l] + dot4(row, act);
                let lim = limits[l] + 1e-9;
                if !f.is_finite() || ((mask & 1) != 0 && f > lim) || ((mask & 2) != 0 && -f > lim) {
                    return false;
                }
            }
        }
        true
    }
}

fn deliverability_compute(ch: &Challenge, pm: &[f64], exo_flows: &[f64]) -> Vec<(f64, f64)> {
    let h = ch.num_steps;
    let m = ch.batteries.len();
    let limits = &ch.network.flow_limits;
    let lcount = limits.len();
    let mut d_dis = vec![0.0; lcount];
    let mut d_chg = vec![0.0; lcount];
    for l in 0..lcount {
        let row = &pm[l * m..(l + 1) * m];
        for (i, b) in ch.batteries.iter().enumerate() {
            d_dis[l] += row[i] * b.power_discharge_mw;
            d_chg[l] -= row[i] * b.power_charge_mw;
        }
    }
    let mut inv_d_dis = vec![0.0; lcount];
    let mut inv_d_chg = vec![0.0; lcount];
    for l in 0..lcount {
        if d_dis[l].abs() >= 1e-9 {
            inv_d_dis[l] = 1.0 / d_dis[l];
        }
        if d_chg[l].abs() >= 1e-9 {
            inv_d_chg[l] = 1.0 / d_chg[l];
        }
    }
    let mut bat_off = Vec::with_capacity(m + 1);
    let mut bat_lines = Vec::new();
    bat_off.push(0);
    for bi in 0..m {
        let mut reach = 0.0_f64;
        for l in 0..lcount {
            reach = reach.max(pm[l * m + bi].abs());
        }
        if reach > 1e-12 {
            let thr = 0.1 * reach;
            for l in 0..lcount {
                if pm[l * m + bi].abs() >= thr {
                    bat_lines.push(l);
                }
            }
        }
        bat_off.push(bat_lines.len());
    }
    let mut out = vec![(1.0, 1.0); m * h];
    let mut th_dis = vec![0.0; lcount];
    let mut th_chg = vec![0.0; lcount];
    for t in 0..h {
        let base = &exo_flows[t * lcount..(t + 1) * lcount];
        for l in 0..lcount {
            let f = base[l];
            let lim = limits[l];
            let id = inv_d_dis[l];
            th_dis[l] = if id == 0.0 {
                1.0
            } else if id > 0.0 {
                ((lim - f) * id).clamp(0.0, 1.0)
            } else {
                ((lim + f) * (-id)).clamp(0.0, 1.0)
            };
            let ic = inv_d_chg[l];
            th_chg[l] = if ic == 0.0 {
                1.0
            } else if ic > 0.0 {
                ((lim - f) * ic).clamp(0.0, 1.0)
            } else {
                ((lim + f) * (-ic)).clamp(0.0, 1.0)
            };
        }
        for bi in 0..m {
            let (mut tc, mut td) = (1.0_f64, 1.0_f64);
            for &l in &bat_lines[bat_off[bi]..bat_off[bi + 1]] {
                tc = tc.min(th_chg[l]);
                td = td.min(th_dis[l]);
            }
            out[bi * h + t] = (tc, td);
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn bellman_expectation_analytical(
    tab: &[[f64; 4]; PSI_N],
    lut_data: &[[f64; 3]],
    nd: &NodeDist,
    rho_j: f64,
    amode: AlphaMode,
    acts_dt: &[f64],
    intercepts: &[f64],
    n: usize,
    h_m: &mut [f64; MAX_CANDS],
    h_b: &mut [f64; MAX_CANDS],
) -> f64 {
    if n == 0 {
        return 0.0;
    }
    let mut hlen = 0usize;
    for i in 0..n {
        let m2 = acts_dt[i];
        let b2 = intercepts[i];
        while hlen >= 2 {
            let m0 = h_m[hlen - 2];
            let b0 = h_b[hlen - 2];
            let m1 = h_m[hlen - 1];
            let b1 = h_b[hlen - 1];
            if (b0 - b1) * (m2 - m1) >= (b1 - b2) * (m1 - m0) {
                hlen -= 1;
            } else {
                break;
            }
        }
        h_m[hlen] = m2;
        h_b[hlen] = b2;
        hlen += 1;
    }
    let mut val = h_m[0] * nd.mu_clamped + h_b[0];
    for g in 0..hlen - 1 {
        let dm = h_m[g + 1] - h_m[g];
        let tau = (h_b[g] - h_b[g + 1]) / dm;
        val += dm * nd.call_clamped(tab, lut_data, tau, rho_j, amode);
    }
    val
}

fn aggregate_table(
    ch: &Challenge,
    net: &Net,
    prof: &PhysicsProfile,
    pi: &[f64],
) -> (Vec<f64>, f64, f64) {
    let psi_tab = build_psi_tab();
    let tab = &psi_tab;
    let h = ch.num_steps;
    let m = ch.batteries.len();
    let bats = &ch.batteries;
    let cap: f64 = bats.iter().map(|b| b.capacity_mwh).sum();
    let lo: f64 = bats.iter().map(|b| b.soc_min_mwh).sum();
    let hi: f64 = bats.iter().map(|b| b.soc_max_mwh).sum();
    let sg = S_AGG;
    if m == 0 || cap <= 1e-12 || hi <= lo + 1e-12 {
        return (vec![0.0; (h + 1) * sg], lo, (lo + 1.0).max(hi));
    }
    let ec = bats.iter().map(|b| b.efficiency_charge * b.capacity_mwh).sum::<f64>() / cap;
    let ed = bats.iter().map(|b| b.efficiency_discharge * b.capacity_mwh).sum::<f64>() / cap;
    let gstep = (hi - lo) / (sg - 1) as f64;
    let mut v = vec![0.0; (h + 1) * sg];
    let grid = |si: usize| lo + gstep * si as f64;
    if prof.salvage_frac > 1e-9 {
        let w0 = h.saturating_sub(SALVAGE_STEPS);
        let tail = (w0..h)
            .map(|t| {
                bats.iter()
                    .map(|b| ch.market.day_ahead_prices[t][b.node] * b.capacity_mwh)
                    .sum::<f64>()
                    / cap
            })
            .sum::<f64>()
            / (h - w0).max(1) as f64;
        for si in 0..sg {
            v[h * sg + si] = prof.salvage_frac * tail * (grid(si) - lo);
        }
    }
    let mut moves = vec![(0.0, 0.0); h];
    for t in 0..h {
        moves[t] = if t % MOVE_EVERY == 0 {
            (fleet_max_move(ch, net, t, 1.0), fleet_max_move(ch, net, t, -1.0))
        } else {
            moves[t - 1]
        };
    }

    let mut land_c = [0.0_f64; S_AGG];
    let mut land_cp = [0.0_f64; S_AGG];
    let mut land_d = [0.0_f64; S_AGG];
    let mut land_dp = [0.0_f64; S_AGG];
    for d in 1..sg {
        land_c[d] = -(d as f64 * gstep) / (DT * ec);
        land_cp[d] = pnl(land_c[d], 0.0, cap);
        land_d[d] = (d as f64 * gstep) * ed / DT;
        land_dp[d] = pnl(land_d[d], 0.0, cap);
    }

    let sigma = ch.market.params.volatility;
    let mut acts_dt = [0.0_f64; MAX_CANDS];
    let mut cont = [0.0_f64; MAX_CANDS];
    let mut h_m = [0.0_f64; MAX_CANDS];
    let mut h_b = [0.0_f64; MAX_CANDS];
    let mut agg_lut = Vec::with_capacity(CALL_LUT_STRIDE);

    for t in (0..h).rev() {
        let (pd, pc) = moves[t];
        let mut da_eff = 0.0;
        let mut q_eff = 0.0;
        let mut shift_eff = 0.0;
        for (i, b) in bats.iter().enumerate() {
            let w_b = b.capacity_mwh / cap;
            da_eff += ch.market.day_ahead_prices[t][b.node] * w_b;
            q_eff += net.cong_prob[t * net.num_nodes + b.node] * w_b;
            if !pi.is_empty() {
                shift_eff += (pi[i * h + t] / DT) * w_b;
            }
        }
        agg_lut.clear();
        let nd = NodeDist::new(
            tab,
            da_eff.max(0.0),
            q_eff,
            sigma,
            net.rho_j,
            net.alpha,
            net.amode,
            Some(&mut agg_lut),
        );
        let vn_start = (t + 1) * sg;
        let interp_next = |v_slice: &[f64], x: f64| -> f64 {
            let w = ((x.clamp(lo, hi) - lo) / gstep).clamp(0.0, (sg - 1) as f64);
            let j = (w.floor() as usize).min(sg - 2);
            let z = w - j as f64;
            v_slice[j] * (1.0 - z) + v_slice[j + 1] * z
        };

        let mut vn = [0.0_f64; S_AGG];
        vn.copy_from_slice(&v[vn_start..vn_start + sg]);

        for si in 0..sg {
            let soc = grid(si);
            let smax = (soc + pc * DT * ec).min(hi);
            let smin = (soc - pd * DT / ed).max(lo);
            let mut n = 0usize;
            if smax > soc + 1e-12 {
                let a = -(smax - soc) / (DT * ec);
                let adt = a * DT;
                acts_dt[n] = adt;
                cont[n] = pnl(a, 0.0, cap) + interp_next(&vn, smax) - adt * shift_eff;
                n += 1;
            }
            let up = (((smax - lo) / gstep).floor() as usize).min(sg - 1);
            for g in (si + 1..=up).rev() {
                if lo + gstep * (g as f64) < smax - 1e-11 && n < MAX_CANDS - 2 {
                    let adt = land_c[g - si] * DT;
                    acts_dt[n] = adt;
                    cont[n] = land_cp[g - si] + vn[g] - adt * shift_eff;
                    n += 1;
                }
            }
            acts_dt[n] = 0.0;
            cont[n] = vn[si];
            n += 1;
            let dn = (((smin - lo) / gstep).ceil().max(0.0) as usize).min(si);
            for g in (dn..si).rev() {
                if lo + gstep * g as f64 > smin + 1e-11 && n < MAX_CANDS - 1 {
                    let adt = land_d[si - g] * DT;
                    acts_dt[n] = adt;
                    cont[n] = land_dp[si - g] + vn[g] - adt * shift_eff;
                    n += 1;
                }
            }
            if smin < soc - 1e-12 && n < MAX_CANDS {
                let a = (soc - smin) * ed / DT;
                let adt = a * DT;
                acts_dt[n] = adt;
                cont[n] = pnl(a, 0.0, cap) + interp_next(&vn, smin) - adt * shift_eff;
                n += 1;
            }
            v[t * sg + si] = bellman_expectation_analytical(
                tab,
                &agg_lut,
                &nd,
                net.rho_j,
                net.amode,
                &acts_dt,
                &cont,
                n,
                &mut h_m,
                &mut h_b,
            );
        }
    }
    (v, lo, hi)
}

fn fleet_max_move(ch: &Challenge, net: &Net, t: usize, dir: f64) -> f64 {
    let kn = net.k_nodes;
    let limits = &ch.network.flow_limits;
    let lcount = net.lcount;
    let base = net.base_flows(t);
    let (active_idx, active_mask) = net.active_lines_masked(t);
    for &l in active_idx {
        if base[l].abs() > limits[l] - 1e-7 {
            return 0.0;
        }
    }
    LP_SCRATCH.with(|sc| {
        let sc = &mut *sc.borrow_mut();
        sc.c_buf.clear();
        sc.c_buf.resize(kn, 1.0);
        sc.ub_buf.clear();
        sc.ub_buf.resize(kn, 0.0);
        for (i, b) in ch.batteries.iter().enumerate() {
            sc.ub_buf[net.bat_col[i]] += if dir > 0.0 {
                b.power_discharge_mw
            } else {
                b.power_charge_mw
            };
        }
        sc.owner_col.clear();
        sc.owner_dir.clear();
        sc.node_seg_groups.clear();
        sc.node_c_bounds.clear();
        sc.fleet_group_off.clear();
        sc.u_node.clear();
        sc.fleet_group_off.push(0);
        for nc in 0..kn {
            sc.u_node.push(dir * sc.ub_buf[nc]);
            sc.owner_col.push(nc);
            sc.owner_dir.push(dir);
            if dir > 0.0 {
                sc.node_seg_groups.push((nc as u32, (nc + 1) as u32, (nc + 1) as u32, 3));
                sc.node_c_bounds.push([1.0, 1.0, f64::INFINITY, f64::NEG_INFINITY]);
            } else {
                sc.node_seg_groups.push((nc as u32, nc as u32, (nc + 1) as u32, 3));
                sc.node_c_bounds.push([f64::INFINITY, f64::NEG_INFINITY, 1.0, 1.0]);
            }
            sc.fleet_group_off.push(nc + 1);
        }
        sc.added_mask.clear();
        sc.added_mask.resize(lcount, 0u8);

        let mut any_over = false;
        for (&l, &mask) in active_idx.iter().zip(active_mask.iter()) {
            let row = &net.pm_node[l * kn..(l + 1) * kn];
            let f = base[l] + dot4(row, &sc.u_node);
            let lim = limits[l] - 1e-7 + 1e-9;
            if ((mask & 1) != 0 && f > lim) || ((mask & 2) != 0 && -f > lim) {
                any_over = true;
                break;
            }
        }
        if !any_over {
            return sc.ub_buf.iter().sum();
        }

        sc.comp.init(kn, &sc.c_buf, 0, 2 * lcount);
        for _ in 0..200 {
            sc.comp.write_u_node(
                &sc.ub_buf,
                &sc.fleet_group_off,
                &sc.node_seg_groups,
                &mut sc.u_node,
            );
            sc.over.clear();
            for (&l, &mask) in active_idx.iter().zip(active_mask.iter()) {
                let rem = mask & !sc.added_mask[l];
                if rem == 0 {
                    continue;
                }
                let row = &net.pm_node[l * kn..(l + 1) * kn];
                let f = base[l] + dot4(row, &sc.u_node);
                let lim = limits[l] - 1e-7;
                if (rem & 1) != 0 && f > lim + 1e-9 {
                    sc.over.push(((f - lim) / lim, l, 0, lim - f));
                }
                if (rem & 2) != 0 && -f > lim + 1e-9 {
                    sc.over.push(((-f - lim) / lim, l, 1, lim + f));
                }
            }
            if sc.over.is_empty() {
                return dir * sc.u_node.iter().sum::<f64>();
            }
            if sc.over.len() > LP_ROWS_PER_ROUND {
                sc.over.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
            }
            let take_n = sc.over.len().min(LP_ROWS_PER_ROUND);
            for idx in 0..take_n {
                let (_, l, side, slack) = sc.over[idx];
                let sg = if side == 0 { 1.0 } else { -1.0 };
                sc.added_mask[l] |= 1u8 << side;
                let row = &net.pm_node[l * kn..(l + 1) * kn];
                sc.comp.add_line_row_slack(row, sg, slack, &sc.owner_col, &sc.owner_dir);
            }
            if !sc.comp.dual(
                &sc.c_buf,
                &sc.ub_buf,
                &sc.owner_col,
                &sc.owner_dir,
                &sc.fleet_group_off,
                &sc.node_seg_groups,
                &sc.node_c_bounds,
                1,
                &mut sc.cands,
                &mut sc.flips,
                &mut sc.flip_bats,
            ) || (sc.comp.needs_primal_check
                && !sc.comp.primal(&sc.c_buf, &sc.ub_buf, &sc.owner_col, &sc.owner_dir))
            {
                return 0.0;
            }
        }
        0.0
    })
}

#[inline(always)]
fn splitmix64(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E3779B97F4A7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
    z ^ (z >> 31)
}

#[inline(always)]
fn hash_normal(seed: u64, t: usize, k: u64) -> f64 {
    let a = splitmix64(seed.wrapping_mul(0x100000001B3) ^ ((t as u64) << 20) ^ k);
    let b = splitmix64(a);
    let u1 = ((a >> 11) as f64 + 0.5) * (1.0 / (1u64 << 53) as f64);
    let u2 = ((b >> 11) as f64) * (1.0 / (1u64 << 53) as f64);
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}

#[inline(always)]
fn fast_uniform(seed: u64, t: usize, k: usize) -> f64 {
    let a = splitmix64(seed.wrapping_mul(0x100000001B3) ^ ((t as u64) << 20) ^ k as u64);
    ((a >> 11) as f64 + 0.5) * (1.0 / (1u64 << 53) as f64)
}

#[allow(clippy::too_many_arguments)]
fn congestion_prices_bi(
    ch: &Challenge,
    st0: &State,
    values: &[f64],
    net: &Net,
    prof: &PhysicsProfile,
    sg: usize,
    stride: usize,
    hints: &mut [Vec<(usize, usize)>],
    seed: u64,
    agg: Option<(&[f64], f64, f64)>,
    mut planned_out: Option<&mut [Vec<f64>; 2]>,
) -> (Vec<f64>, Vec<f64>, Vec<(f64, f64)>) {
    let h = ch.num_steps;
    let m = ch.batteries.len();
    let num_nodes = ch.network.num_nodes;
    let mut pi_pos = vec![0.0; m * h];
    let mut pi_neg = vec![0.0; m * h];
    let mut des_chg = vec![0.0; m];
    let mut exe_chg = vec![0.0; m];
    let mut des_dis = vec![0.0; m];
    let mut exe_dis = vec![0.0; m];

    let mut socs = st0.socs.clone();
    let mut bounds = st0.action_bounds.clone();
    let mut rt_prices = st0.rt_prices.clone();
    let mut u_out = vec![0.0; m];
    let mut u_des = vec![0.0; m];
    let mut p_out = vec![0.0; m];
    let limits = &ch.network.flow_limits;

    let mut tight = Vec::new();
    for t in st0.time_step..h {
        if let Some(pl) = planned_out.as_deref_mut() {
            if t > 0 && t == prof.refresh_steps[0] {
                pl[0].clear();
                pl[0].extend_from_slice(&socs);
            } else if t > 0 && t == prof.refresh_steps[1] {
                pl[1].clear();
                pl[1].extend_from_slice(&socs);
            }
        }
        tight.clear();
        let ok_lp = lp_step_duals_raw(
            ch,
            t,
            &socs,
            &bounds,
            &rt_prices,
            values,
            net,
            sg,
            stride,
            prof.fleet_corr,
            agg,
            &hints[t],
            &mut u_out,
            &mut p_out,
            Some(&mut u_des),
            Some(&mut tight),
        );
        if !ok_lp {
            u_out.fill(0.0);
            u_des.fill(0.0);
            p_out.fill(0.0);
        }
        hints[t].clear();
        hints[t].extend_from_slice(&tight);
        for i in 0..m {
            let v = p_out[i];
            if v >= 0.0 {
                pi_pos[i * h + t] = v;
            } else {
                pi_neg[i * h + t] = -v;
            }
            let d = u_des[i];
            let e = u_out[i];
            if d > 1e-6 {
                des_dis[i] += d;
                exe_dis[i] += e.max(0.0).min(d);
            } else if d < -1e-6 {
                des_chg[i] += -d;
                exe_chg[i] += (-e).max(0.0).min(-d);
            }
        }
        if t + 1 >= h {
            break;
        }

        let mut ok_flow = false;
        for _ in 0..4 {
            if net.within_flows(t, &u_out, limits) {
                ok_flow = true;
                break;
            }
            for x in &mut u_out {
                *x *= 0.999;
            }
        }
        if !ok_flow {
            u_out.fill(0.0);
        }

        for i in 0..m {
            let b = &ch.batteries[i];
            let ns = b.apply_action_to_soc(u_out[i], socs[i]);
            socs[i] = ns;
            bounds[i] = compute_bounds_fast(b, ns);
        }

        let t_next = t + 1;
        let da_next = &ch.market.day_ahead_prices[t_next];
        if seed > 0 {
            let p = &ch.market.params;
            let alpha_eff = p.tail_index.max(1.05);
            let base_sd = (seed + 1) >> 1;
            let sgn = if (seed & 1) == 1 { 1.0 } else { -1.0 };
            let c_common = prof.rho_rollout.sqrt();
            let c_idio = (1.0 - prof.rho_rollout).max(0.0).sqrt();
            let zc = if c_common > 1e-9 {
                sgn * hash_normal(base_sd, t_next, 0x7fff_ffff_ffff_ffff_u64)
            } else {
                0.0
            };
            if prof.rollout_jumps {
                let zeta = hash_normal(base_sd ^ 0xC096, t_next, seed & 1).abs();
                let q_row = &net.cong_prob[t_next * num_nodes..(t_next + 1) * num_nodes];
                for &k in &net.bat_nodes {
                    let da = da_next[k];
                    let eps_k = sgn * hash_normal(base_sd, t_next, k as u64);
                    let xi = c_common * zc + c_idio * eps_k;
                    let mut price = da * (1.0 + p.volatility * xi);
                    let qk = q_row[k];
                    if qk > 1e-12 && fast_uniform(seed ^ 0x7711, t_next, k) < 0.5 * qk {
                        price += GAMMA_PRICE * zeta;
                    }
                    if fast_uniform(seed ^ 0xA5A5, t_next, k) < p.jump_probability {
                        let up = fast_uniform(seed ^ 0x5A5A, t_next, k).min(0.9995);
                        price += da * (1.0 - up).powf(-1.0 / alpha_eff);
                    }
                    rt_prices[k] = price.clamp(LAMBDA_MIN, LAMBDA_MAX);
                }
            } else {
                let jump_mean_mult =
                    prof.jump_mean_weight * p.jump_probability * alpha_eff / (alpha_eff - 1.0);
                let base_mult = 1.0 + jump_mean_mult;
                for &k in &net.bat_nodes {
                    let da = da_next[k];
                    let eps_k = sgn * hash_normal(base_sd, t_next, k as u64);
                    let xi = c_common * zc + c_idio * eps_k;
                    let price = da * (base_mult + p.volatility * xi) + net.prem_mean(t_next, k);
                    rt_prices[k] = price.clamp(LAMBDA_MIN, LAMBDA_MAX);
                }
            }
        } else {
            for &k in &net.bat_nodes {
                rt_prices[k] = (da_next[k] + net.prem_mean(t_next, k)).clamp(LAMBDA_MIN, LAMBDA_MAX);
            }
        }
    }

    let w = prof.smooth_w;
    let mut out_pos = vec![0.0; m * h];
    let mut out_neg = vec![0.0; m * h];
    if h > 0 {
        for i in 0..m {
            let rp = &pi_pos[i * h..(i + 1) * h];
            let rn = &pi_neg[i * h..(i + 1) * h];
            let dp = &mut out_pos[i * h..(i + 1) * h];
            let dn = &mut out_neg[i * h..(i + 1) * h];
            let mut sp = 0.0;
            let mut sn = 0.0;
            let init_hi = w.min(h - 1);
            for k in 0..=init_hi {
                sp += rp[k];
                sn += rn[k];
            }
            for t in 0..h {
                let a = t.saturating_sub(w);
                let b = (t + w).min(h - 1);
                let inv = 1.0 / (b - a + 1) as f64;
                dp[t] = sp * inv;
                dn[t] = sn * inv;
                if t + w + 1 < h {
                    sp += rp[t + w + 1];
                    sn += rn[t + w + 1];
                }
                if t >= w {
                    sp -= rp[t - w];
                    sn -= rn[t - w];
                }
            }
        }
    }
    let mut exec_ratios = Vec::with_capacity(m);
    for i in 0..m {
        let rc = if des_chg[i] > 1e-3 {
            (exe_chg[i] / des_chg[i]).clamp(0.20, 1.0)
        } else {
            1.0
        };
        let rd = if des_dis[i] > 1e-3 {
            (exe_dis[i] / des_dis[i]).clamp(0.20, 1.0)
        } else {
            1.0
        };
        exec_ratios.push((rc, rd));
    }
    (out_pos, out_neg, exec_ratios)
}

#[derive(Clone, Copy, Default)]
struct SocTransC {
    has_hi: bool,
    hi_j: u8,
    c_lo: u8,
    c_hi: u8,
    hi_adt: f64,
    hi_fric: f64,
    hi_z: f64,
}

#[derive(Clone, Copy, Default)]
struct SocTransD {
    has_lo: bool,
    lo_j: u8,
    d_lo: u8,
    d_hi: u8,
    lo_adt: f64,
    lo_fric: f64,
    lo_z: f64,
}

const DELIVER_Q: usize = 64;

#[inline(always)]
fn push_hull(
    h_m: &mut [f64; MAX_CANDS],
    h_b: &mut [f64; MAX_CANDS],
    hlen: &mut usize,
    m2: f64,
    b2: f64,
) {
    let mut len = *hlen;
    while len >= 2 {
        let m0 = h_m[len - 2];
        let b0 = h_b[len - 2];
        let m1 = h_m[len - 1];
        let b1 = h_b[len - 1];
        if (b0 - b1) * (m2 - m1) >= (b1 - b2) * (m1 - m0) {
            len -= 1;
        } else {
            break;
        }
    }
    h_m[len] = m2;
    h_b[len] = b2;
    *hlen = len + 1;
}

#[allow(clippy::too_many_arguments)]
fn compile_tables_shift(
    ch: &Challenge,
    net: &Net,
    prof: &PhysicsProfile,
    sg: usize,
    t_min: usize,
    pi: &[f64],
    pi_spread: &[f64],
    exec_scale: &[(f64, f64)],
    prev_values: Option<Vec<f64>>,
) -> Vec<f64> {
    let lut_data = &net.lut_data;
    let rho_j = net.rho_j;
    let amode = net.amode;
    let h = ch.num_steps;
    let m = ch.batteries.len();
    let deliver = &net.deliver;
    let mut values = match prev_values {
        Some(pv) if pv.len() == m * (h + 1) * sg => pv,
        _ => vec![0.0; m * (h + 1) * sg],
    };

    let q = |x: f64| (x * 1e6).round() as i64;
    let class = |b: &Battery| {
        let cap = b.capacity_mwh.max(1e-12);
        (
            b.node,
            q(b.power_charge_mw / cap),
            q(b.power_discharge_mw / cap),
            q(b.efficiency_charge),
            q(b.efficiency_discharge),
            q(b.soc_min_mwh / cap),
            q(b.soc_max_mwh / cap),
        )
    };
    let reps: Vec<usize> = (0..m)
        .map(|i| (0..i).find(|&j| class(&ch.batteries[j]) == class(&ch.batteries[i])).unwrap_or(i))
        .collect();

    let mut land_c_dt = [0.0_f64; S_MAX];
    let mut land_cp = [0.0_f64; S_MAX];
    let mut land_d_dt = [0.0_f64; S_MAX];
    let mut land_dp = [0.0_f64; S_MAX];
    let mut c_fric_t = [0.0_f64; S_MAX];
    let mut d_fric_t = [0.0_f64; S_MAX];
    let mut h_m = [0.0_f64; MAX_CANDS];
    let mut h_b = [0.0_f64; MAX_CANDS];
    let use_deliver =
        prof.dp_power_level > 0.99 && prof.deliver_floor < 0.99 && !deliver.is_empty();
    let mut tr_c_single = [SocTransC::default(); S_MAX];
    let mut tr_d_single = [SocTransD::default(); S_MAX];
    let mut cache_c: Vec<[SocTransC; S_MAX]> = if use_deliver {
        vec![[SocTransC::default(); S_MAX]; DELIVER_Q + 1]
    } else {
        Vec::new()
    };
    let mut cache_d: Vec<[SocTransD; S_MAX]> = if use_deliver {
        vec![[SocTransD::default(); S_MAX]; DELIVER_Q + 1]
    } else {
        Vec::new()
    };
    let mut cache_c_max = [0usize; DELIVER_Q + 1];
    let mut cache_d_max = [0usize; DELIVER_Q + 1];
    let mut cache_c_stamp = [0u32; DELIVER_Q + 1];
    let mut cache_d_stamp = [0u32; DELIVER_Q + 1];
    let mut bat_stamp = 0u32;

    let (mean_ec, mean_ed) = if !exec_scale.is_empty() {
        let mut sc = 0.0;
        let mut sd = 0.0;
        for &(c, d) in exec_scale {
            sc += c;
            sd += d;
        }
        let inv_m = 1.0 / exec_scale.len().max(1) as f64;
        ((sc * inv_m).max(1e-6), (sd * inv_m).max(1e-6))
    } else {
        (1.0, 1.0)
    };

    for (bi, battery) in ch.batteries.iter().enumerate() {
        if reps[bi] != bi
            && (pi.is_empty() || (t_min..h).all(|t| pi[bi * h + t] == pi[reps[bi] * h + t]))
            && (pi_spread.is_empty()
                || (t_min..h).all(|t| pi_spread[bi * h + t] == pi_spread[reps[bi] * h + t]))
            && (exec_scale.is_empty() || exec_scale[bi] == exec_scale[reps[bi]])
            && (deliver.is_empty() || (t_min..h).all(|t| deliver[bi * h + t] == deliver[reps[bi] * h + t]))
        {
            let r = reps[bi];
            let ratio = battery.capacity_mwh / ch.batteries[r].capacity_mwh.max(1e-12);
            let src_start = value_idx_s(r, t_min, 0, h, sg);
            let dst_start = value_idx_s(bi, t_min, 0, h, sg);
            let len = (h + 1 - t_min) * sg;
            for idx in 0..len {
                values[dst_start + idx] = ratio * values[src_start + idx];
            }
            continue;
        }

        let cap = battery.capacity_mwh.max(1e-12);
        let lo = battery.soc_min_mwh;
        let hi = battery.soc_max_mwh;
        if hi <= lo + 1e-12 {
            continue;
        }
        let ec = battery.efficiency_charge.max(1e-6);
        let ed = battery.efficiency_discharge.max(1e-6);
        let inv_dt_ec = 1.0 / (DT * ec);
        let ed_inv_dt = ed / DT;
        let gstep = (hi - lo) / (sg - 1) as f64;
        let inv_gstep = 1.0 / gstep;

        for d in 1..sg {
            let ac = -(d as f64 * gstep) * inv_dt_ec;
            land_c_dt[d] = ac * DT;
            land_cp[d] = pnl(ac, 0.0, cap);
            let ad = (d as f64 * gstep) * ed_inv_dt;
            land_d_dt[d] = ad * DT;
            land_dp[d] = pnl(ad, 0.0, cap);
        }

        if prof.salvage_frac > 1e-9 {
            let w0 = h.saturating_sub(SALVAGE_STEPS);
            let tail = (w0..h)
                .map(|t| ch.market.day_ahead_prices[t][battery.node])
                .sum::<f64>()
                / (h - w0).max(1) as f64;
            for si in 0..sg {
                let soc = lo + gstep * si as f64;
                values[value_idx_s(bi, h, si, h, sg)] =
                    prof.salvage_frac * tail * (soc - lo).max(0.0);
            }
        } else {
            let term_base = value_idx_s(bi, h, 0, h, sg);
            values[term_base..term_base + sg].fill(0.0);
        }

        let const_scales: (f64, f64) = if prof.dp_power_level < 1.0 - 1e-6 {
            if !exec_scale.is_empty() {
                let (ec_r, ed_r) = exec_scale[bi];
                let g = prof.dp_power_gamma;
                let c_s = (prof.dp_power_level * (ec_r / mean_ec).powf(g)).clamp(0.15, 1.0);
                let d_s = (prof.dp_power_level * (ed_r / mean_ed).powf(g)).clamp(0.15, 1.0);
                (c_s, d_s)
            } else {
                (prof.dp_power_level.clamp(0.15, 1.0), prof.dp_power_level.clamp(0.15, 1.0))
            }
        } else {
            (1.0, 1.0)
        };

        let quant = DELIVER_Q as f64;
        let inv_quant = 1.0 / quant;
        let sg_m1_f = (sg - 1) as f64;
        let sg_m2 = sg - 2;

        let build_tr_c = |pc: f64, tr_c: &mut [SocTransC; S_MAX]| -> usize {
            let dc_max = pc * DT * ec;
            let a_c_full = -dc_max * inv_dt_ec;
            let adt_c_full = a_c_full * DT;
            let fric_c_full = pnl(a_c_full, 0.0, cap);
            let mut max_dc = 0usize;
            for si in 0..sg {
                let soc = lo + gstep * si as f64;
                let smax_raw = soc + dc_max;
                let smax = smax_raw.min(hi);
                let mut desc = SocTransC {
                    c_lo: 1,
                    c_hi: 0,
                    ..SocTransC::default()
                };
                if smax > soc + 1e-12 {
                    desc.has_hi = true;
                    if smax_raw <= hi {
                        desc.hi_adt = adt_c_full;
                        desc.hi_fric = fric_c_full;
                    } else {
                        let a = -(smax - soc) * inv_dt_ec;
                        desc.hi_adt = a * DT;
                        desc.hi_fric = pnl(a, 0.0, cap);
                    }
                    let w = ((smax - lo) * inv_gstep).clamp(0.0, sg_m1_f);
                    let j = (w.floor() as usize).min(sg_m2);
                    desc.hi_j = j as u8;
                    desc.hi_z = w - j as f64;
                }
                let mut c_hi_u = (((smax - lo) * inv_gstep).floor() as usize).min(sg - 1);
                while c_hi_u > si && lo + gstep * (c_hi_u as f64) >= smax - 1e-11 {
                    c_hi_u -= 1;
                }
                if c_hi_u > si {
                    desc.c_hi = c_hi_u as u8;
                    desc.c_lo = (si + 1) as u8;
                    max_dc = max_dc.max(c_hi_u - si);
                }
                tr_c[si] = desc;
            }
            max_dc
        };

        let build_tr_d = |pd: f64, tr_d: &mut [SocTransD; S_MAX]| -> usize {
            let dd_max = pd * DT / ed;
            let a_d_full = dd_max * ed_inv_dt;
            let adt_d_full = a_d_full * DT;
            let fric_d_full = pnl(a_d_full, 0.0, cap);
            let mut max_dd = 0usize;
            for si in 0..sg {
                let soc = lo + gstep * si as f64;
                let smin_raw = soc - dd_max;
                let smin = smin_raw.max(lo);
                let mut desc = SocTransD {
                    d_lo: 1,
                    d_hi: 0,
                    ..SocTransD::default()
                };
                let mut d_lo_u = (((smin - lo) * inv_gstep).ceil().max(0.0) as usize).min(si);
                while d_lo_u < si && lo + gstep * (d_lo_u as f64) <= smin + 1e-11 {
                    d_lo_u += 1;
                }
                if d_lo_u < si {
                    desc.d_hi = (si - 1) as u8;
                    desc.d_lo = d_lo_u as u8;
                    max_dd = max_dd.max(si - d_lo_u);
                }
                if smin < soc - 1e-12 {
                    desc.has_lo = true;
                    if smin_raw >= lo {
                        desc.lo_adt = adt_d_full;
                        desc.lo_fric = fric_d_full;
                    } else {
                        let a = (soc - smin) * ed_inv_dt;
                        desc.lo_adt = a * DT;
                        desc.lo_fric = pnl(a, 0.0, cap);
                    }
                    let w = ((smin - lo) * inv_gstep).clamp(0.0, sg_m1_f);
                    let j = (w.floor() as usize).min(sg_m2);
                    desc.lo_j = j as u8;
                    desc.lo_z = w - j as f64;
                }
                tr_d[si] = desc;
            }
            max_dd
        };

        let mut max_dc_single = 0usize;
        let mut max_dd_single = 0usize;
        if use_deliver {
            bat_stamp = bat_stamp.wrapping_add(1);
            if bat_stamp == 0 {
                cache_c_stamp.fill(0);
                cache_d_stamp.fill(0);
                bat_stamp = 1;
            }
        } else {
            max_dc_single = build_tr_c(battery.power_charge_mw * const_scales.0, &mut tr_c_single);
            max_dd_single =
                build_tr_d(battery.power_discharge_mw * const_scales.1, &mut tr_d_single);
        }

        for t in (t_min..h).rev() {
            let nd = net.node_dist(t, battery.node);
            let shift = if pi.is_empty() { 0.0 } else { pi[bi * h + t] / DT };
            let kappa = if pi_spread.is_empty() { 0.0 } else { pi_spread[bi * h + t] / DT };

            let (tr_c, max_dc_grid, tr_d, max_dd_grid): (
                &[SocTransC; S_MAX],
                usize,
                &[SocTransD; S_MAX],
                usize,
            ) = if use_deliver {
                let (tc, td) = deliver[bi * h + t];
                let fl = prof.deliver_floor;
                let sc_c = fl + (1.0 - fl) * tc;
                let sc_d = fl + (1.0 - fl) * td;
                let qc = ((sc_c.clamp(0.15, 1.0) * quant).round() as usize).min(DELIVER_Q);
                let qd = ((sc_d.clamp(0.15, 1.0) * quant).round() as usize).min(DELIVER_Q);
                if cache_c_stamp[qc] != bat_stamp {
                    cache_c_stamp[qc] = bat_stamp;
                    cache_c_max[qc] =
                        build_tr_c(battery.power_charge_mw * (qc as f64 * inv_quant), &mut cache_c[qc]);
                }
                if cache_d_stamp[qd] != bat_stamp {
                    cache_d_stamp[qd] = bat_stamp;
                    cache_d_max[qd] = build_tr_d(
                        battery.power_discharge_mw * (qd as f64 * inv_quant),
                        &mut cache_d[qd],
                    );
                }
                (&cache_c[qc], cache_c_max[qc], &cache_d[qd], cache_d_max[qd])
            } else {
                (&tr_c_single, max_dc_single, &tr_d_single, max_dd_single)
            };

            let shift_c = shift - kappa;
            let shift_d = shift + kappa;
            for d in 1..=max_dc_grid {
                c_fric_t[d] = land_cp[d] - land_c_dt[d] * shift_c;
            }
            for d in 1..=max_dd_grid {
                d_fric_t[d] = land_dp[d] - land_d_dt[d] * shift_d;
            }

            let cur_base = value_idx_s(bi, t, 0, h, sg);
            let (cur_row, vn) = values[cur_base..cur_base + 2 * sg].split_at_mut(sg);

            let lut_base = nd.lut_off as usize;
            let lut: &[[f64; 3]; CALL_LUT_STRIDE] = lut_data[lut_base..lut_base + CALL_LUT_STRIDE]
                .try_into()
                .unwrap();
            let tau_lo = nd.tau_lo;
            let tau_mid = nd.tau_mid;
            let inv_dtau = nd.inv_dtau;
            let mu_clamped = nd.mu_clamped;
            let da_pos = nd.da > 1e-12;
            let y_gh = nd.y_gh;
            let inv_da = nd.inv_da;
            let rho_d_tail = rho_j * nd.d_tail_scale;
            let c_max = nd.c_max;

            for si in 0..sg {
                let dc = &tr_c[si];
                let dd = &tr_d[si];
                let mut hlen = 0usize;

                if dc.has_hi {
                    let ju = dc.hi_j as usize;
                    let v_interp = vn[ju] + dc.hi_z * (vn[ju + 1] - vn[ju]);
                    let adt = dc.hi_adt;
                    push_hull(&mut h_m, &mut h_b, &mut hlen, adt, dc.hi_fric + v_interp - adt * shift_c);
                }
                if dc.c_lo <= dc.c_hi {
                    for g in (dc.c_lo as usize..=dc.c_hi as usize).rev() {
                        let dist = g - si;
                        push_hull(&mut h_m, &mut h_b, &mut hlen, land_c_dt[dist], c_fric_t[dist] + vn[g]);
                    }
                }
                push_hull(&mut h_m, &mut h_b, &mut hlen, 0.0, vn[si]);
                if dd.d_lo <= dd.d_hi {
                    for g in (dd.d_lo as usize..=dd.d_hi as usize).rev() {
                        let dist = si - g;
                        push_hull(&mut h_m, &mut h_b, &mut hlen, land_d_dt[dist], d_fric_t[dist] + vn[g]);
                    }
                }
                if dd.has_lo {
                    let ju = dd.lo_j as usize;
                    let v_interp = vn[ju] + dd.lo_z * (vn[ju + 1] - vn[ju]);
                    let adt = dd.lo_adt;
                    push_hull(&mut h_m, &mut h_b, &mut hlen, adt, dd.lo_fric + v_interp - adt * shift_d);
                }

                let hm = &h_m[..hlen];
                let hb = &h_b[..hlen];
                let mut g = 0usize;
                while g + 1 < hlen {
                    let dm = hm[g + 1] - hm[g];
                    let db = hb[g] - hb[g + 1];
                    if db <= tau_lo * dm {
                        g += 1;
                    } else {
                        break;
                    }
                }
                let mut val = hm[g] * mu_clamped + hb[g];
                let tau_lo_inv = tau_lo * inv_dtau;
                while g + 1 < hlen {
                    let dm = hm[g + 1] - hm[g];
                    let db = hb[g] - hb[g + 1];
                    if db >= tau_mid * dm {
                        break;
                    }
                    let w = (db * inv_dtau) / dm - tau_lo_inv;
                    let j_u = (w as u8).min((CALL_LUT_M - 2) as u8);
                    let z = w - f64::from(j_u);
                    let j = j_u as usize;
                    let [v0, c1, c2] = lut[j];
                    let c_val = (v0 + z * (c1 + z * c2)).max(0.0);
                    val += dm * c_val;
                    g += 1;
                }
                if da_pos {
                    while g + 1 < hlen {
                        let dm = hm[g + 1] - hm[g];
                        let db = hb[g] - hb[g + 1];
                        if db >= LAMBDA_MAX * dm {
                            break;
                        }
                        let tau = db / dm;
                        let jump = GH3_W[0] * amode.pow_1_minus_alpha((tau - y_gh[0]) * inv_da)
                            + GH3_W[1] * amode.pow_1_minus_alpha((tau - y_gh[1]) * inv_da)
                            + GH3_W[2] * amode.pow_1_minus_alpha((tau - y_gh[2]) * inv_da);
                        val += dm * (rho_d_tail * jump - c_max).max(0.0);
                        g += 1;
                    }
                }
                cur_row[si] = val;
            }
        }
    }
    values
}

fn choose_requests(ch: &Challenge, state: &State, values: &[f64], sg: usize) -> (Vec<f64>, Vec<f64>) {
    let m = ch.batteries.len();
    let t = state.time_step;
    let h = ch.num_steps;
    let mut target = vec![0.0; m];
    let mut benefit = vec![0.0; m];
    let kk = 17usize;
    for (bi, battery) in ch.batteries.iter().enumerate() {
        let cap = battery.capacity_mwh.max(1e-12);
        let lo = battery.soc_min_mwh;
        let hi = battery.soc_max_mwh;
        let soc = state.socs[bi];
        let price = state.rt_prices[battery.node];
        let (alo, ahi) = state.action_bounds[bi];
        let baseline = interpolate_s(values, bi, t + 1, soc, lo, hi, h, sg);
        let mut best = f64::NEG_INFINITY;
        let mut best_action = 0.0;
        for k in 0..kk {
            let a = alo + k as f64 * (ahi - alo) / (kk - 1) as f64;
            let s2 = next_soc(soc, a, battery.efficiency_charge, battery.efficiency_discharge);
            let q = pnl(a, price, cap) + interpolate_s(values, bi, t + 1, s2, lo, hi, h, sg);
            if q > best {
                best = q;
                best_action = a;
            }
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
        if b[i] <= 0.0 {
            continue;
        }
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
            for l in 0..lcount {
                flow[l] += a[l * m + i] * frac;
            }
        }
    }
    x
}

fn merit(a: &[f64], b: &[f64], base: &[f64], limits: &[f64], amps: &[f64]) -> Vec<f64> {
    let score: Vec<f64> = b.iter().zip(amps.iter()).map(|(&v, &amp)| v / amp.max(1e-9)).collect();
    greedy(a, b, base, limits, &descending_order(&score))
}

#[allow(clippy::too_many_arguments)]
fn lp_step(
    ch: &Challenge,
    st: &State,
    values: &[f64],
    net: &Net,
    prof: &PhysicsProfile,
    sg: usize,
    agg: Option<(&[f64], f64, f64)>,
    hint: &[(usize, usize)],
) -> Option<Vec<f64>> {
    let m = ch.batteries.len();
    let mut u_out = vec![0.0; m];
    let mut p_out = vec![0.0; m];
    let ok = lp_step_duals_raw(
        ch,
        st.time_step,
        &st.socs,
        &st.action_bounds,
        &st.rt_prices,
        values,
        net,
        sg,
        prof.main_stride,
        prof.fleet_corr,
        agg,
        hint,
        &mut u_out,
        &mut p_out,
        None,
        None,
    );
    if ok { Some(u_out) } else { None }
}

struct LpScratch {
    comp: CompressedSimplex,
    c_buf: Vec<f64>,
    ub_buf: Vec<f64>,
    owner_col: Vec<usize>,
    owner_dir: Vec<f64>,
    bat_splits: Vec<(u32, u32, u32, u8)>,
    node_seg_groups: Vec<(u32, u32, u32, u8)>,
    node_c_bounds: Vec<[f64; 4]>,
    fleet_group_off: Vec<usize>,
    added_mask: Vec<u8>,
    meta: Vec<(usize, f64)>,
    ub_act: Vec<f64>,
    u_node: Vec<f64>,
    prev_u_node: Vec<f64>,
    changed_nodes: Vec<(usize, f64)>,
    pi_node: Vec<f64>,
    flows: Vec<f64>,
    over: Vec<(f64, usize, usize, f64)>,
    cands: Vec<(f64, f64, usize)>,
    flips: Vec<usize>,
    flip_bats: Vec<(usize, f64)>,
}

impl LpScratch {
    fn new() -> Self {
        LpScratch {
            comp: CompressedSimplex::new(),
            c_buf: Vec::with_capacity(2048),
            ub_buf: Vec::with_capacity(2048),
            owner_col: Vec::with_capacity(2048),
            owner_dir: Vec::with_capacity(2048),
            bat_splits: Vec::with_capacity(128),
            node_seg_groups: Vec::with_capacity(128),
            node_c_bounds: Vec::with_capacity(128),
            fleet_group_off: Vec::with_capacity(128),
            added_mask: Vec::with_capacity(512),
            meta: Vec::with_capacity(128),
            ub_act: Vec::with_capacity(128),
            u_node: Vec::with_capacity(128),
            prev_u_node: Vec::with_capacity(128),
            changed_nodes: Vec::with_capacity(128),
            pi_node: Vec::with_capacity(128),
            flows: Vec::with_capacity(512),
            over: Vec::with_capacity(128),
            cands: Vec::with_capacity(2048),
            flips: Vec::with_capacity(64),
            flip_bats: Vec::with_capacity(32),
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn lp_step_duals_raw(
    ch: &Challenge,
    t: usize,
    socs: &[f64],
    action_bounds: &[(f64, f64)],
    rt_prices: &[f64],
    values: &[f64],
    net: &Net,
    sg: usize,
    stride: usize,
    fleet_corr: f64,
    agg: Option<(&[f64], f64, f64)>,
    hint: &[(usize, usize)],
    u_out: &mut [f64],
    pi_out: &mut [f64],
    u_des_out: Option<&mut [f64]>,
    tight_out: Option<&mut Vec<(usize, usize)>>,
) -> bool {
    let m = net.m;
    let kn = net.k_nodes;
    let h = ch.num_steps;
    let lcount = net.lcount;
    let limits = &ch.network.flow_limits;
    let base = net.base_flows(t);
    let (active_idx, active_mask) = net.active_lines_masked(t);
    for &l in active_idx {
        if base[l].abs() > limits[l] - 1e-7 {
            return false;
        }
    }

    let delta = if fleet_corr > 1e-9 {
        agg.map(|(av, alo, ahi)| {
            let tot: f64 = socs.iter().sum();
            let span = ((ahi - alo) / (S_AGG - 1) as f64).max(1e-12);
            let ai = |x: f64| -> f64 {
                let w = ((x.clamp(alo, ahi) - alo) / (ahi - alo).max(1e-12) * (S_AGG - 1) as f64)
                    .clamp(0.0, (S_AGG - 1) as f64);
                let j = (w.floor() as usize).min(S_AGG - 2);
                let z = w - j as f64;
                av[(t + 1) * S_AGG + j] * (1.0 - z) + av[(t + 1) * S_AGG + j + 1] * z
            };
            let lam = (ai(tot + span) - ai(tot - span)) / (2.0 * span);
            let (mut num, mut capsum) = (0.0, 0.0);
            let sg_m1_f = (sg - 1) as f64;
            for (i, b) in ch.batteries.iter().enumerate() {
                let bi = &net.bat_lp[i];
                let e = (0.02 * b.capacity_mwh).max(1e-9);
                let sl = if bi.inv_span > 0.0 {
                    let inv_fs = sg_m1_f * bi.inv_span;
                    let vb = value_idx_s(i, t + 1, 0, h, sg);
                    let vn = &values[vb..vb + sg];
                    let wp = ((socs[i] + e - bi.gl) * inv_fs).clamp(0.0, sg_m1_f);
                    let jp = (wp as usize).min(sg - 2);
                    let vp = vn[jp] + (wp - jp as f64) * (vn[jp + 1] - vn[jp]);
                    let wm = ((socs[i] - e - bi.gl) * inv_fs).clamp(0.0, sg_m1_f);
                    let jm = (wm as usize).min(sg - 2);
                    let vm = vn[jm] + (wm - jm as f64) * (vn[jm + 1] - vn[jm]);
                    (vp - vm) / (2.0 * e)
                } else {
                    0.0
                };
                num += sl * b.capacity_mwh;
                capsum += b.capacity_mwh;
            }
            if capsum > 1e-12 {
                fleet_corr * (lam - num / capsum)
            } else {
                0.0
            }
        })
        .unwrap_or(0.0)
    } else {
        0.0
    };

    LP_SCRATCH.with(|sc| {
        let sc = &mut *sc.borrow_mut();
        sc.c_buf.clear();
        sc.ub_buf.clear();
        sc.owner_col.clear();
        sc.owner_dir.clear();
        if sc.bat_splits.len() != m {
            sc.bat_splits.resize(m, (0, 0, 0, 3));
        }
        sc.node_seg_groups.clear();
        sc.node_c_bounds.clear();
        if sc.ub_act.len() != m {
            sc.ub_act.resize(m, 0.0);
        }
        if sc.u_node.len() != kn {
            sc.u_node.resize(kn, 0.0);
        }

        let sg_m1_f = (sg - 1) as f64;
        let tx_dt = TX * DT;
        let has_delta = delta != 0.0;
        let mut max_seg_side = 0usize;

        if stride == sg - 1 {
            for nc in 0..kn {
                let mut u_node_sum = 0.0;
                for &i in net.node_bats(nc) {
                    let dis_start = sc.c_buf.len();
                    let bi = &net.bat_lp[i];
                    if bi.inv_span == 0.0 {
                        let ds = dis_start as u32;
                        let grp = (ds, ds, ds, 3u8);
                        sc.bat_splits[i] = grp;
                        sc.node_seg_groups.push(grp);
                        sc.ub_act[i] = 0.0;
                        continue;
                    }
                    let (lo, hi) = action_bounds[i];
                    let amax_dis = hi.max(0.0);
                    let amax_chg = (-lo).max(0.0);
                    if amax_dis <= 1e-9 && amax_chg <= 1e-9 {
                        let ds = dis_start as u32;
                        let grp = (ds, ds, ds, 3u8);
                        sc.bat_splits[i] = grp;
                        sc.node_seg_groups.push(grp);
                        sc.ub_act[i] = 0.0;
                        continue;
                    }
                    let s0 = socs[i];
                    let p_dt = rt_prices[bi.node] * DT;
                    let gl = bi.gl;
                    let inv_fine_step = sg_m1_f * bi.inv_span;
                    let deg_k = bi.deg_k;
                    let v_base = value_idx_s(i, t + 1, 0, h, sg);
                    let vn_slice = &values[v_base..v_base + sg];
                    let interp_local = |x: f64| -> f64 {
                        let w = ((x - gl) * inv_fine_step).clamp(0.0, sg_m1_f);
                        let j = (w as usize).min(sg - 2);
                        let z = w - j as f64;
                        vn_slice[j] + z * (vn_slice[j + 1] - vn_slice[j])
                    };
                    let v_s0 = interp_local(s0);
                    let mut u_unconst = 0.0;

                    if amax_dis > 1e-9 {
                        let send = s0 - amax_dis * bi.ds_per_mw_dis;
                        let ds = (s0 - send).abs();
                        if ds >= 1e-12 {
                            let v_end = interp_local(send);
                            let mw = ds * bi.mw_per_ds_dis;
                            let deg_slope = deg_k * mw;
                            let dv = if has_delta {
                                v_end - v_s0 + delta * (send - s0)
                            } else {
                                v_end - v_s0
                            };
                            let cj = (p_dt - tx_dt) - deg_slope + dv / mw;
                            sc.c_buf.push(cj);
                            sc.ub_buf.push(mw);
                            sc.owner_col.push(nc);
                            sc.owner_dir.push(1.0);
                            if cj > 0.0 {
                                u_unconst += mw;
                            }
                        }
                    }

                    let chg_start = sc.c_buf.len();

                    if amax_chg > 1e-9 {
                        let send = s0 + amax_chg * bi.ds_per_mw_chg;
                        let ds = (send - s0).abs();
                        if ds >= 1e-12 {
                            let v_end = interp_local(send);
                            let mw = ds * bi.mw_per_ds_chg;
                            let deg_slope = deg_k * mw;
                            let dv = if has_delta {
                                v_end - v_s0 + delta * (send - s0)
                            } else {
                                v_end - v_s0
                            };
                            let cj = (-p_dt - tx_dt) - deg_slope + dv / mw;
                            sc.c_buf.push(cj);
                            sc.ub_buf.push(mw);
                            sc.owner_col.push(nc);
                            sc.owner_dir.push(-1.0);
                            if cj > 0.0 {
                                u_unconst -= mw;
                            }
                        }
                    }

                    let bat_end = sc.c_buf.len();
                    if bat_end > dis_start {
                        max_seg_side = 1;
                    }
                    let grp = (dis_start as u32, chg_start as u32, bat_end as u32, 3u8);
                    sc.bat_splits[i] = grp;
                    sc.node_seg_groups.push(grp);
                    sc.ub_act[i] = u_unconst;
                    u_node_sum += u_unconst;
                }
                sc.u_node[nc] = u_node_sum;
            }
        } else {
        let num_coarse = (sg - 1) / stride;
        let inv_sg_m1 = 1.0 / sg_m1_f;
        let stride_f = stride as f64;
        let inv_stride = 1.0 / stride_f;

        for nc in 0..kn {
            let mut u_node_sum = 0.0;
            let mut dis_min_c = f64::INFINITY;
            let mut dis_max_c = f64::NEG_INFINITY;
            let mut chg_min_c = f64::INFINITY;
            let mut chg_max_c = f64::NEG_INFINITY;
            for &i in net.node_bats(nc) {
                let dis_start = sc.c_buf.len();
                let bi = &net.bat_lp[i];
                if bi.inv_span == 0.0 {
                    let ds = dis_start as u32;
                    let grp = (ds, ds, ds, 3u8);
                    sc.bat_splits[i] = grp;
                    sc.node_seg_groups.push(grp);
                    sc.ub_act[i] = 0.0;
                    continue;
                }
                let (lo, hi) = action_bounds[i];
                let s0 = socs[i];
                let p_dt = rt_prices[bi.node] * DT;
                let gl = bi.gl;
                let gh = bi.gh;
                let inv_fine_step = sg_m1_f * bi.inv_span;
                let fine_step = (gh - gl) * inv_sg_m1;
                let step_e = fine_step * stride_f;
                let inv_step_e = inv_fine_step * inv_stride;
                let deg_k = bi.deg_k;
                let v_base = value_idx_s(i, t + 1, 0, h, sg);
                let vn_slice = &values[v_base..v_base + sg];

                let interp_local = |x: f64| -> f64 {
                    let w = ((x - gl) * inv_fine_step).clamp(0.0, sg_m1_f);
                    let j = (w as usize).min(sg - 2);
                    let z = w - j as f64;
                    vn_slice[j] + z * (vn_slice[j + 1] - vn_slice[j])
                };
                let v_s0 = interp_local(s0);
                let mut u_unconst = 0.0;

                let mut mono_dis = true;
                let mut prev_c = f64::INFINITY;
                let amax_dis = hi.max(0.0);
                if amax_dis > 1e-9 {
                    let send = s0 - amax_dis * bi.ds_per_mw_dis;
                    let v_end = interp_local(send);
                    let mw_per_ds = bi.mw_per_ds_dis;
                    let grid_mw = step_e * mw_per_ds;
                    let inv_grid_mw = 1.0 / grid_mw;
                    let p_term = p_dt - tx_dt;
                    let k_end = (((s0 - gl) * inv_step_e).ceil() as isize - 1)
                        .min(num_coarse as isize);
                    let k_start = (((send - gl) * inv_step_e).floor() as isize + 1).max(0);

                    let mut w_prev = s0;
                    let mut v_prev = v_s0;
                    let mut cum_mw = 0.0;
                    let mut first_int = true;

                    if k_end >= k_start {
                        for k in (k_start as usize..=k_end as usize).rev() {
                            let idx = k * stride;
                            let g = gl + fine_step * idx as f64;
                            if g < s0 - 1e-11 && g > send + 1e-11 {
                                let v_g = vn_slice[idx];
                                let (mw, inv_mw) = if first_int {
                                    first_int = false;
                                    let ds = w_prev - g;
                                    if ds < 1e-12 {
                                        continue;
                                    }
                                    let mw_ = ds * mw_per_ds;
                                    (mw_, 1.0 / mw_)
                                } else {
                                    (grid_mw, inv_grid_mw)
                                };
                                let deg_slope = deg_k * (2.0 * cum_mw + mw);
                                cum_mw += mw;
                                let dv = if has_delta {
                                    v_g - v_prev + delta * (g - w_prev)
                                } else {
                                    v_g - v_prev
                                };
                                let cj = p_term - deg_slope + dv * inv_mw;
                                if cj > prev_c {
                                    mono_dis = false;
                                }
                                prev_c = cj;
                                dis_min_c = dis_min_c.min(cj);
                                dis_max_c = dis_max_c.max(cj);
                                sc.c_buf.push(cj);
                                sc.ub_buf.push(mw);
                                sc.owner_col.push(nc);
                                sc.owner_dir.push(1.0);
                                if cj > 0.0 {
                                    u_unconst += mw;
                                }
                                w_prev = g;
                                v_prev = v_g;
                            }
                        }
                    }
                    let ds = (w_prev - send).abs();
                    if ds >= 1e-12 {
                        let mw = ds * mw_per_ds;
                        let deg_slope = deg_k * (2.0 * cum_mw + mw);
                        let dv = if has_delta {
                            v_end - v_prev + delta * (send - w_prev)
                        } else {
                            v_end - v_prev
                        };
                        let cj = p_term - deg_slope + dv / mw;
                        if cj > prev_c {
                            mono_dis = false;
                        }
                        dis_min_c = dis_min_c.min(cj);
                        dis_max_c = dis_max_c.max(cj);
                        sc.c_buf.push(cj);
                        sc.ub_buf.push(mw);
                        sc.owner_col.push(nc);
                        sc.owner_dir.push(1.0);
                        if cj > 0.0 {
                            u_unconst += mw;
                        }
                    }
                }

                let chg_start = sc.c_buf.len();

                let mut mono_chg = true;
                prev_c = f64::INFINITY;
                let amax_chg = (-lo).max(0.0);
                if amax_chg > 1e-9 {
                    let send = s0 + amax_chg * bi.ds_per_mw_chg;
                    let v_end = interp_local(send);
                    let mw_per_ds = bi.mw_per_ds_chg;
                    let grid_mw = step_e * mw_per_ds;
                    let inv_grid_mw = 1.0 / grid_mw;
                    let p_term = -p_dt - tx_dt;
                    let k_start = (((s0 - gl) * inv_step_e).floor() as isize + 1).max(0) as usize;
                    let k_end = (((send - gl) * inv_step_e).ceil() as isize - 1)
                        .min(num_coarse as isize)
                        .max(-1);

                    let mut w_prev = s0;
                    let mut v_prev = v_s0;
                    let mut cum_mw = 0.0;
                    let mut first_int = true;

                    if k_end >= k_start as isize {
                        for k in k_start..=k_end as usize {
                            let idx = k * stride;
                            let g = gl + fine_step * idx as f64;
                            if g > s0 + 1e-11 && g < send - 1e-11 {
                                let v_g = vn_slice[idx];
                                let (mw, inv_mw) = if first_int {
                                    first_int = false;
                                    let ds = g - w_prev;
                                    if ds < 1e-12 {
                                        continue;
                                    }
                                    let mw_ = ds * mw_per_ds;
                                    (mw_, 1.0 / mw_)
                                } else {
                                    (grid_mw, inv_grid_mw)
                                };
                                let deg_slope = deg_k * (2.0 * cum_mw + mw);
                                cum_mw += mw;
                                let dv = if has_delta {
                                    v_g - v_prev + delta * (g - w_prev)
                                } else {
                                    v_g - v_prev
                                };
                                let cj = p_term - deg_slope + dv * inv_mw;
                                if cj > prev_c {
                                    mono_chg = false;
                                }
                                prev_c = cj;
                                chg_min_c = chg_min_c.min(cj);
                                chg_max_c = chg_max_c.max(cj);
                                sc.c_buf.push(cj);
                                sc.ub_buf.push(mw);
                                sc.owner_col.push(nc);
                                sc.owner_dir.push(-1.0);
                                if cj > 0.0 {
                                    u_unconst -= mw;
                                }
                                w_prev = g;
                                v_prev = v_g;
                            }
                        }
                    }
                    let ds = (send - w_prev).abs();
                    if ds >= 1e-12 {
                        let mw = ds * mw_per_ds;
                        let deg_slope = deg_k * (2.0 * cum_mw + mw);
                        let dv = if has_delta {
                            v_end - v_prev + delta * (send - w_prev)
                        } else {
                            v_end - v_prev
                        };
                        let cj = p_term - deg_slope + dv / mw;
                        if cj > prev_c {
                            mono_chg = false;
                        }
                        chg_min_c = chg_min_c.min(cj);
                        chg_max_c = chg_max_c.max(cj);
                        sc.c_buf.push(cj);
                        sc.ub_buf.push(mw);
                        sc.owner_col.push(nc);
                        sc.owner_dir.push(-1.0);
                        if cj > 0.0 {
                            u_unconst -= mw;
                        }
                    }
                }

                let bat_end = sc.c_buf.len();
                max_seg_side = max_seg_side.max(chg_start - dis_start).max(bat_end - chg_start);
                let mono = (if mono_dis { 1u8 } else { 0 }) | (if mono_chg { 2u8 } else { 0 });
                let grp = (dis_start as u32, chg_start as u32, bat_end as u32, mono);
                sc.bat_splits[i] = grp;
                sc.node_seg_groups.push(grp);
                sc.ub_act[i] = u_unconst;
                u_node_sum += u_unconst;
            }
            sc.u_node[nc] = u_node_sum;
            sc.node_c_bounds.push([dis_min_c, dis_max_c, chg_min_c, chg_max_c]);
        }
        }

        if let Some(ud) = u_des_out {
            for i in 0..m {
                ud[i] = sc.ub_act[i].clamp(action_bounds[i].0, action_bounds[i].1);
            }
        }
        let mut unconstrained_ok = true;
        for (&l, &mask) in active_idx.iter().zip(active_mask.iter()) {
            let lim = limits[l] - 1e-7 + 1e-9;
            let row = &net.pm_node[l * kn..(l + 1) * kn];
            let f = base[l] + dot4(row, &sc.u_node);
            if ((mask & 1) != 0 && f > lim) || ((mask & 2) != 0 && -f > lim) {
                unconstrained_ok = false;
                break;
            }
        }
        if unconstrained_ok {
            for i in 0..m {
                u_out[i] = sc.ub_act[i].clamp(action_bounds[i].0, action_bounds[i].1);
                pi_out[i] = 0.0;
            }
            if let Some(to) = tight_out {
                to.clear();
            }
            return true;
        }

        sc.comp.init(kn, &sc.c_buf, hint.len(), 2 * lcount);
        sc.added_mask.clear();
        sc.added_mask.resize(lcount, 0u8);
        sc.meta.clear();

        let mut any_hint = false;
        for &(l, side) in hint {
            let bit = 1u8 << side;
            if l >= lcount || (sc.added_mask[l] & bit) != 0 {
                continue;
            }
            let sg_line = if side == 0 { 1.0 } else { -1.0 };
            let row = &net.pm_node[l * kn..(l + 1) * kn];
            sc.added_mask[l] |= bit;
            sc.meta.push((l, sg_line));
            let rhs = limits[l] - 1e-7 - sg_line * base[l];
            let slack = rhs - sg_line * dot4(row, &sc.u_node[..kn]);
            sc.comp.add_line_row_slack(row, sg_line, slack, &sc.owner_col, &sc.owner_dir);
            any_hint = true;
        }
        if any_hint
            && (!sc.comp.dual(
                &sc.c_buf,
                &sc.ub_buf,
                &sc.owner_col,
                &sc.owner_dir,
                &net.node_bats_off,
                &sc.node_seg_groups,
                &sc.node_c_bounds,
                max_seg_side,
                &mut sc.cands,
                &mut sc.flips,
                &mut sc.flip_bats,
            ) || (sc.comp.needs_primal_check
                && !sc.comp.primal(&sc.c_buf, &sc.ub_buf, &sc.owner_col, &sc.owner_dir)))
        {
            return false;
        }
        if any_hint {
            sc.comp.write_u_node(
                &sc.ub_buf,
                &net.node_bats_off,
                &sc.node_seg_groups,
                &mut sc.u_node,
            );
        }

        if sc.flows.len() < lcount {
            sc.flows.resize(lcount, 0.0);
        }
        sc.prev_u_node.clear();
        sc.prev_u_node.extend_from_slice(&sc.u_node[..kn]);

        let mut converged = false;
        let mut flows_ready = false;
        let mut rem_cnt = active_idx.len();
        for _round in 0..200 {
            sc.over.clear();
            let mut used_inc = false;
            if flows_ready {
                sc.changed_nodes.clear();
                for nc in 0..kn {
                    let u = sc.u_node[nc];
                    let du = u - sc.prev_u_node[nc];
                    if du != 0.0 {
                        sc.changed_nodes.push((nc, du));
                    }
                }
                if sc.changed_nodes.len() * lcount < rem_cnt * kn {
                    for &(nc, du) in &sc.changed_nodes {
                        sc.prev_u_node[nc] = sc.u_node[nc];
                        let col = &net.pm_node_t[nc * lcount..(nc + 1) * lcount];
                        axpy4(&mut sc.flows[..lcount], col, -du);
                    }
                    used_inc = true;
                } else {
                    sc.prev_u_node.copy_from_slice(&sc.u_node[..kn]);
                }
            }

            rem_cnt = 0;
            if used_inc {
                for (&l, &mask) in active_idx.iter().zip(active_mask.iter()) {
                    let rem = mask & !sc.added_mask[l];
                    if rem == 0 {
                        continue;
                    }
                    rem_cnt += 1;
                    let f = sc.flows[l];
                    let lim = limits[l] - 1e-7;
                    if (rem & 1) != 0 && f > lim + 1e-9 {
                        sc.over.push(((f - lim) / lim, l, 0, lim - f));
                    }
                    if (rem & 2) != 0 && -f > lim + 1e-9 {
                        sc.over.push(((-f - lim) / lim, l, 1, lim + f));
                    }
                }
            } else if active_idx.len() * 2 >= lcount {
                sc.flows[..lcount].copy_from_slice(base);
                for nc in 0..kn {
                    let u = sc.u_node[nc];
                    if u != 0.0 {
                        let col = &net.pm_node_t[nc * lcount..(nc + 1) * lcount];
                        axpy4(&mut sc.flows[..lcount], col, -u);
                    }
                }
                for (&l, &mask) in active_idx.iter().zip(active_mask.iter()) {
                    let rem = mask & !sc.added_mask[l];
                    if rem == 0 {
                        continue;
                    }
                    rem_cnt += 1;
                    let f = sc.flows[l];
                    let lim = limits[l] - 1e-7;
                    if (rem & 1) != 0 && f > lim + 1e-9 {
                        sc.over.push(((f - lim) / lim, l, 0, lim - f));
                    }
                    if (rem & 2) != 0 && -f > lim + 1e-9 {
                        sc.over.push(((-f - lim) / lim, l, 1, lim + f));
                    }
                }
                flows_ready = true;
            } else {
                for (&l, &mask) in active_idx.iter().zip(active_mask.iter()) {
                    let rem = mask & !sc.added_mask[l];
                    if rem == 0 {
                        continue;
                    }
                    rem_cnt += 1;
                    let lim = limits[l] - 1e-7;
                    let row = &net.pm_node[l * kn..(l + 1) * kn];
                    let f = base[l] + dot4(row, &sc.u_node);
                    sc.flows[l] = f;
                    if (rem & 1) != 0 && f > lim + 1e-9 {
                        sc.over.push(((f - lim) / lim, l, 0, lim - f));
                    }
                    if (rem & 2) != 0 && -f > lim + 1e-9 {
                        sc.over.push(((-f - lim) / lim, l, 1, lim + f));
                    }
                }
                flows_ready = true;
            }
            if sc.over.is_empty() {
                converged = true;
                break;
            }
            if sc.over.len() > LP_ROWS_PER_ROUND {
                sc.over.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
            }
            let take_n = sc.over.len().min(LP_ROWS_PER_ROUND);
            for idx in 0..take_n {
                let (_, l, side, slack) = sc.over[idx];
                let sg_line = if side == 0 { 1.0 } else { -1.0 };
                let row = &net.pm_node[l * kn..(l + 1) * kn];
                sc.added_mask[l] |= 1u8 << side;
                sc.meta.push((l, sg_line));
                sc.comp.add_line_row_slack(row, sg_line, slack, &sc.owner_col, &sc.owner_dir);
            }
            if !sc.comp.dual(
                &sc.c_buf,
                &sc.ub_buf,
                &sc.owner_col,
                &sc.owner_dir,
                &net.node_bats_off,
                &sc.node_seg_groups,
                &sc.node_c_bounds,
                max_seg_side,
                &mut sc.cands,
                &mut sc.flips,
                &mut sc.flip_bats,
            ) || (sc.comp.needs_primal_check
                && !sc.comp.primal(&sc.c_buf, &sc.ub_buf, &sc.owner_col, &sc.owner_dir))
            {
                return false;
            }
            sc.comp.write_u_node(
                &sc.ub_buf,
                &net.node_bats_off,
                &sc.node_seg_groups,
                &mut sc.u_node,
            );
        }
        if !converged {
            return false;
        }

        sc.comp.write_u_bat(&sc.ub_buf, &sc.bat_splits, &mut sc.ub_act);
        for i in 0..m {
            u_out[i] = sc.ub_act[i].clamp(action_bounds[i].0, action_bounds[i].1);
        }
        sc.pi_node.clear();
        sc.pi_node.resize(kn, 0.0);
        if let Some(to) = tight_out {
            to.clear();
            for (r, &(l, sg_line)) in sc.meta.iter().enumerate() {
                let yr = sc.comp.row_dual(r);
                if yr <= 0.0 {
                    continue;
                }
                to.push((l, if sg_line > 0.0 { 0 } else { 1 }));
                let row = &net.pm_node[l * kn..(l + 1) * kn];
                axpy4(&mut sc.pi_node[..kn], row, -(yr * sg_line));
            }
        } else {
            for (r, &(l, sg_line)) in sc.meta.iter().enumerate() {
                let yr = sc.comp.row_dual(r);
                if yr <= 0.0 {
                    continue;
                }
                let row = &net.pm_node[l * kn..(l + 1) * kn];
                axpy4(&mut sc.pi_node[..kn], row, -(yr * sg_line));
            }
        }
        for i in 0..m {
            pi_out[i] = sc.pi_node[net.bat_col[i]];
        }
        true
    })
}

#[inline(always)]
fn cand_lt(a: (f64, f64, usize), b: (f64, f64, usize)) -> bool {
    a.0 < b.0 || (a.0 == b.0 && (a.1 > b.1 || (a.1 == b.1 && a.2 < b.2)))
}

struct RatioState {
    worst: f64,
    need_au: f64,
    ratio_cap: f64,
    best_stopper: (f64, f64, usize),
    best_cand: (f64, f64, usize),
    best_stops: bool,
    cap_tightened: bool,
    cum_au: f64,
    cum_max_r: f64,
    half_cap: f64,
    low_au: f64,
    low_max_r: f64,
}

impl RatioState {
    #[inline(always)]
    fn new(worst: f64, best_slack: (f64, f64, usize)) -> Self {
        let has_slack = best_slack.2 != usize::MAX;
        let ratio_cap = best_slack.0;
        RatioState {
            worst,
            need_au: worst + 1e-7,
            ratio_cap,
            best_stopper: best_slack,
            best_cand: best_slack,
            best_stops: has_slack,
            cap_tightened: false,
            cum_au: if has_slack { f64::INFINITY } else { 0.0 },
            cum_max_r: 0.0,
            half_cap: if ratio_cap.is_finite() {
                0.5 * ratio_cap
            } else {
                f64::INFINITY
            },
            low_au: 0.0,
            low_max_r: 0.0,
        }
    }

    #[inline(always)]
    fn accept(&mut self, r: f64, aa: f64, j: usize, ub_j: f64, cands: &mut Vec<(f64, f64, usize)>) {
        let cand = (r, aa, j);
        if self.best_stopper.2 != usize::MAX && cand_lt(self.best_stopper, cand) {
            return;
        }
        cands.push(cand);
        let au = aa * ub_j;
        let stops = self.worst - au <= 1e-9;
        if stops && cand_lt(cand, self.best_stopper) {
            if r < self.ratio_cap && cands.len() > 2 {
                self.cap_tightened = true;
            }
            self.best_stopper = cand;
            self.ratio_cap = r;
            self.half_cap = 0.5 * r;
            self.low_au = 0.0;
            self.low_max_r = 0.0;
            self.cum_au = f64::INFINITY;
        } else if self.cum_au < self.need_au {
            self.cum_au += au;
            if r > self.cum_max_r {
                self.cum_max_r = r;
            }
            if self.cum_au >= self.need_au && self.cum_max_r < self.ratio_cap {
                if cands.len() > 2 {
                    self.cap_tightened = true;
                }
                self.ratio_cap = self.cum_max_r;
                self.half_cap = 0.5 * self.ratio_cap;
                self.low_au = 0.0;
                self.low_max_r = 0.0;
            }
        } else if r <= self.half_cap {
            self.low_au += au;
            if r > self.low_max_r {
                self.low_max_r = r;
            }
            if self.low_au >= self.need_au && self.low_max_r < self.ratio_cap {
                self.cap_tightened = true;
                self.ratio_cap = self.low_max_r;
                self.half_cap = 0.5 * self.ratio_cap;
                self.low_au = 0.0;
                self.low_max_r = 0.0;
            }
        }
        if cand_lt(cand, self.best_cand) {
            self.best_cand = cand;
            self.best_stops = stops;
        }
    }
}

struct CompressedSimplex {
    m: usize,
    n: usize,
    nrows: usize,
    pivoted_rows: usize,
    row_cap: usize,
    stride: usize,
    needs_primal_check: bool,
    mat: Vec<f64>,
    pi_dual: Vec<f64>,
    d_slack: Vec<f64>,
    basis: Vec<usize>,
    pos: Vec<usize>,
    var_state: Vec<u8>,
    beta: Vec<f64>,
}

impl CompressedSimplex {
    const EPS: f64 = 1e-9;

    fn new() -> Self {
        CompressedSimplex {
            m: 0,
            n: 0,
            nrows: 0,
            pivoted_rows: 0,
            row_cap: 0,
            stride: 0,
            needs_primal_check: false,
            mat: Vec::new(),
            pi_dual: Vec::new(),
            d_slack: Vec::new(),
            basis: Vec::new(),
            pos: Vec::new(),
            var_state: Vec::new(),
            beta: Vec::new(),
        }
    }

    fn init(&mut self, m: usize, c: &[f64], hint_len: usize, max_rows: usize) {
        let n = c.len();
        self.m = m;
        self.n = n;
        self.nrows = 0;
        self.pivoted_rows = 0;
        self.needs_primal_check = false;

        let need_rows = (((hint_len + 16) + 7) & !7).max(24).min(max_rows.max(16));
        self.row_cap = need_rows;
        self.stride = (m + need_rows + 3) & !3;
        let req = self.row_cap * self.stride;
        if self.mat.len() < req {
            self.mat.resize(req, 0.0);
        }

        self.pi_dual.clear();
        self.pi_dual.resize(m, 0.0);
        self.d_slack.clear();
        self.basis.clear();
        self.beta.clear();

        self.pos.truncate(n);
        if self.pos.len() < n {
            self.pos.resize(n, usize::MAX);
        }
        self.var_state.clear();
        self.var_state.reserve(n + need_rows);
        for &cj in c {
            self.var_state.push(if cj > 0.0 { 1 } else { 0 });
        }
    }

    fn grow(&mut self) {
        let old_stride = self.stride;
        let new_rc = (self.row_cap + 24).max(self.nrows + 16);
        let new_stride = (self.m + new_rc + 3) & !3;
        let req = new_rc * new_stride;
        if self.mat.len() < req {
            self.mat.resize(req, 0.0);
        }
        let cols = self.m + self.nrows;
        for r in (1..self.nrows).rev() {
            self.mat
                .copy_within(r * old_stride..r * old_stride + cols, r * new_stride);
        }
        self.row_cap = new_rc;
        self.stride = new_stride;
    }

    #[inline(always)]
    fn var_ub(&self, var: usize, ub: &[f64]) -> f64 {
        if var < self.n {
            ub[var]
        } else {
            f64::INFINITY
        }
    }

    #[inline(always)]
    fn value(&self, var: usize, ub: &[f64]) -> f64 {
        match self.var_state[var] {
            2 => self.beta[self.pos[var]],
            1 => self.var_ub(var, ub),
            _ => 0.0,
        }
    }

    #[inline(always)]
    fn reduced_cost(&self, var: usize, c: &[f64], owner_bi: &[usize], owner_dir: &[f64]) -> f64 {
        if var < self.n {
            c[var] - owner_dir[var] * self.pi_dual[owner_bi[var]]
        } else {
            self.d_slack[var - self.n]
        }
    }

    #[inline(always)]
    fn tab_entry(&self, row: usize, var: usize, owner_bi: &[usize], owner_dir: &[f64]) -> f64 {
        let base = row * self.stride;
        if var < self.n {
            owner_dir[var] * self.mat[base + owner_bi[var]]
        } else {
            self.mat[base + self.m + (var - self.n)]
        }
    }

    #[inline(always)]
    fn row_dual(&self, r: usize) -> f64 {
        (-self.d_slack[r]).max(0.0)
    }

    #[inline(always)]
    fn write_u_node(
        &self,
        ub: &[f64],
        group_off: &[usize],
        node_seg_groups: &[(u32, u32, u32, u8)],
        u_node: &mut Vec<f64>,
    ) {
        if u_node.len() != self.m {
            u_node.resize(self.m, 0.0);
        }
        let states = &self.var_state[..self.n];
        let pos = &self.pos[..self.n];
        let beta = &self.beta;
        for nc in 0..self.m {
            let mut u = 0.0;
            for &(dis_s, chg_s, bat_e, _) in
                &node_seg_groups[group_off[nc]..group_off[nc + 1]]
            {
                let (dis_start, chg_start, bat_end) =
                    (dis_s as usize, chg_s as usize, bat_e as usize);
                for j in dis_start..chg_start {
                    let st = states[j];
                    if st == 1 {
                        u += ub[j];
                    } else if st == 2 {
                        u += beta[pos[j]];
                    }
                }
                for j in chg_start..bat_end {
                    let st = states[j];
                    if st == 1 {
                        u -= ub[j];
                    } else if st == 2 {
                        u -= beta[pos[j]];
                    }
                }
            }
            u_node[nc] = u;
        }
    }

    #[inline(always)]
    fn write_u_bat(
        &self,
        ub: &[f64],
        bat_splits: &[(u32, u32, u32, u8)],
        u_bat: &mut Vec<f64>,
    ) {
        if u_bat.len() != bat_splits.len() {
            u_bat.resize(bat_splits.len(), 0.0);
        }
        let states = &self.var_state[..self.n];
        let pos = &self.pos[..self.n];
        let beta = &self.beta;
        for (bi, &(dis_s, chg_s, bat_e, _)) in bat_splits.iter().enumerate() {
            let (dis_start, chg_start, bat_end) =
                (dis_s as usize, chg_s as usize, bat_e as usize);
            let mut u = 0.0;
            for j in dis_start..chg_start {
                let st = states[j];
                if st == 1 {
                    u += ub[j];
                } else if st == 2 {
                    u += beta[pos[j]];
                }
            }
            for j in chg_start..bat_end {
                let st = states[j];
                if st == 1 {
                    u -= ub[j];
                } else if st == 2 {
                    u -= beta[pos[j]];
                }
            }
            u_bat[bi] = u;
        }
    }

    fn add_line_row_slack(
        &mut self,
        pm_row: &[f64],
        sg: f64,
        slack: f64,
        owner_bi: &[usize],
        owner_dir: &[f64],
    ) {
        let r_idx = self.nrows;
        let m = self.m;
        if r_idx >= self.row_cap || m + r_idx >= self.stride {
            self.grow();
        }
        let s_var = self.n + r_idx;

        let stride = self.stride;
        let slack_col = m + r_idx;
        let (prev_rows, tail) = self.mat.split_at_mut(r_idx * stride);
        for i in 0..r_idx {
            prev_rows[i * stride + slack_col] = 0.0;
        }
        let new_row = &mut tail[..slack_col + 1];
        if sg > 0.0 {
            new_row[..m].copy_from_slice(&pm_row[..m]);
        } else {
            for (d, &s) in new_row[..m].iter_mut().zip(&pm_row[..m]) {
                *d = -s;
            }
        }
        new_row[m..slack_col].fill(0.0);
        new_row[slack_col] = 1.0;

        for (i, &bv) in self.basis[..self.pivoted_rows].iter().enumerate() {
            let f = if bv < self.n {
                owner_dir[bv] * new_row[owner_bi[bv]]
            } else {
                new_row[m + (bv - self.n)]
            };
            if f.abs() < 1e-15 {
                continue;
            }
            let brow = &prev_rows[i * stride..i * stride + slack_col];
            let mut ec = slack_col;
            while ec > m && brow[ec - 1] == 0.0 {
                ec -= 1;
            }
            axpy4(&mut new_row[..ec], &brow[..ec], f);
        }

        self.basis.push(s_var);
        self.pos.push(r_idx);
        self.var_state.push(2);
        self.beta.push(slack);
        self.d_slack.push(0.0);
        self.nrows += 1;
    }

    #[allow(clippy::too_many_arguments)]
    fn pivot(
        &mut self,
        e: usize,
        leave: usize,
        dir: f64,
        theta: f64,
        leave_up: bool,
        c: &[f64],
        ub: &[f64],
        owner_bi: &[usize],
        owner_dir: &[f64],
    ) {
        let m = self.m;
        let nrows = self.nrows;
        let cols = m + nrows;
        let stride = self.stride;

        let de_old = self.reduced_cost(e, c, owner_bi, owner_dir);
        let entering_value = self.value(e, ub) + dir * theta;
        let step = dir * theta;

        if (dir > 0.0 && de_old > 1e-9) || (dir < 0.0 && de_old < -1e-9) {
            self.needs_primal_check = true;
        }

        let lv = self.basis[leave];
        self.pos[lv] = usize::MAX;
        self.var_state[lv] = if leave_up { 1 } else { 0 };
        self.basis[leave] = e;
        self.pos[e] = leave;
        self.var_state[e] = 2;
        self.beta[leave] = entering_value;

        let piv = self.tab_entry(leave, e, owner_bi, owner_dir);
        if piv.abs() < 1e-5 {
            self.needs_primal_check = true;
        }
        let inv_piv = 1.0 / piv;

        let active_mat = &mut self.mat[..nrows * stride];
        let (before, rest) = active_mat.split_at_mut(leave * stride);
        let (prow_full, after) = rest.split_at_mut(stride);
        let mut eff_cols = cols;
        while eff_cols > m && prow_full[eff_cols - 1] == 0.0 {
            eff_cols -= 1;
        }
        for v in &mut prow_full[..eff_cols] {
            *v *= inv_piv;
        }
        let eff_cols_4 = (eff_cols + 3) & !3;
        for v in &mut prow_full[eff_cols..eff_cols_4] {
            *v = 0.0;
        }
        let prow_pad: &[f64] = &prow_full[..eff_cols_4];

        let (e_col, e_sign) = if e < self.n {
            (owner_bi[e], owner_dir[e])
        } else {
            (m + (e - self.n), 1.0)
        };

        let beta = &mut self.beta[..nrows];
        let (beta_before, beta_rest) = beta.split_at_mut(leave);
        let beta_after = &mut beta_rest[1..];

        #[inline(never)]
        fn elim_rows(
            block: &mut [f64],
            beta_blk: &mut [f64],
            prow_pad: &[f64],
            stride: usize,
            e_col: usize,
            e_sign: f64,
            step: f64,
        ) {
            let ec4 = prow_pad.len();
            for (row_chunk, b_val) in block.chunks_exact_mut(stride).zip(beta_blk.iter_mut()) {
                let f = e_sign * row_chunk[e_col];
                *b_val -= f * step;
                if f.abs() < 1e-15 {
                    continue;
                }
                axpy4_exact(&mut row_chunk[..ec4], prow_pad, f);
            }
        }

        elim_rows(before, beta_before, prow_pad, stride, e_col, e_sign, step);
        elim_rows(after, beta_after, prow_pad, stride, e_col, e_sign, step);

        if de_old.abs() >= 1e-15 {
            axpy4(&mut self.pi_dual[..m], &prow_pad[..m], -de_old);
            if eff_cols > m {
                axpy4(&mut self.d_slack[..eff_cols - m], &prow_pad[m..eff_cols], de_old);
            }
        }
        if e >= self.n {
            self.d_slack[e - self.n] = 0.0;
        }
        self.pivoted_rows = nrows;
    }

    #[allow(clippy::too_many_arguments)]
    fn dual(
        &mut self,
        c: &[f64],
        ub: &[f64],
        owner_col: &[usize],
        owner_dir: &[f64],
        group_off: &[usize],
        node_seg_groups: &[(u32, u32, u32, u8)],
        node_c_bounds: &[[f64; 4]],
        max_seg_side: usize,
        cands: &mut Vec<(f64, f64, usize)>,
        flips: &mut Vec<usize>,
        flip_bats: &mut Vec<(usize, f64)>,
    ) -> bool {
        let eps = Self::EPS;
        let m = self.m;
        let n = self.n;
        let nrows = self.nrows;
        let stride = self.stride;
        for _ in 0..20000 {
            let (mut leave, mut worst, mut to_up) = (usize::MAX, 1e-9, false);
            for i in 0..nrows {
                let b = self.beta[i];
                let bv = self.basis[i];
                if -b > worst {
                    worst = -b;
                    leave = i;
                    to_up = false;
                }
                if bv < n {
                    let u = ub[bv];
                    if b - u > worst {
                        worst = b - u;
                        leave = i;
                        to_up = true;
                    }
                }
            }
            if leave == usize::MAX {
                return true;
            }

            let lbase = leave * stride;
            let lrow = &self.mat[lbase..lbase + m + nrows];
            let states = &self.var_state;
            cands.clear();

            let mut best_stopper = (f64::INFINITY, 0.0_f64, usize::MAX);
            for r in 0..nrows {
                let var = n + r;
                if states[var] != 0 {
                    continue;
                }
                let a = lrow[m + r];
                if (!to_up && a < -eps) || (to_up && a > eps) {
                    let g = (-self.d_slack[r]).max(0.0);
                    let aa = a.abs();
                    let cand = (g / aa, aa, var);
                    if cand_lt(cand, best_stopper) {
                        best_stopper = cand;
                    }
                }
            }

            let mut rs = RatioState::new(worst, best_stopper);
            if rs.best_stops {
                cands.push(best_stopper);
            }

            let pi_dual = &self.pi_dual[..m];
            if max_seg_side <= 1 {
                for nc in 0..m {
                    let m_val = lrow[nc];
                    let aa = m_val.abs();
                    if aa <= eps {
                        continue;
                    }
                    let want_dis_up = (m_val > 0.0) != to_up;
                    let g_start = group_off[nc];
                    let g_end = group_off[nc + 1];
                    if g_start + 1 == g_end {
                        let (dis_s, chg_s, bat_e, _) = node_seg_groups[g_start];
                        let (dis_start, chg_start, bat_end) =
                            (dis_s as usize, chg_s as usize, bat_e as usize);
                        if want_dis_up {
                            let ok_d = dis_start < chg_start && states[dis_start] == 1;
                            let ok_c = chg_start < bat_end && states[chg_start] == 0;
                            if !ok_d && !ok_c {
                                continue;
                            }
                            let inv_aa = 1.0 / aa;
                            let pi_b = pi_dual[nc];
                            if ok_d {
                                let r = (c[dis_start] - pi_b).max(0.0) * inv_aa;
                                if r <= rs.ratio_cap {
                                    rs.accept(r, aa, dis_start, ub[dis_start], cands);
                                }
                            }
                            if ok_c {
                                let r = (-pi_b - c[chg_start]).max(0.0) * inv_aa;
                                if r <= rs.ratio_cap {
                                    rs.accept(r, aa, chg_start, ub[chg_start], cands);
                                }
                            }
                        } else {
                            let ok_d = dis_start < chg_start && states[dis_start] == 0;
                            let ok_c = chg_start < bat_end && states[chg_start] == 1;
                            if !ok_d && !ok_c {
                                continue;
                            }
                            let inv_aa = 1.0 / aa;
                            let pi_b = pi_dual[nc];
                            if ok_d {
                                let r = (pi_b - c[dis_start]).max(0.0) * inv_aa;
                                if r <= rs.ratio_cap {
                                    rs.accept(r, aa, dis_start, ub[dis_start], cands);
                                }
                            }
                            if ok_c {
                                let r = (c[chg_start] + pi_b).max(0.0) * inv_aa;
                                if r <= rs.ratio_cap {
                                    rs.accept(r, aa, chg_start, ub[chg_start], cands);
                                }
                            }
                        }
                    } else {
                        let inv_aa = 1.0 / aa;
                        let pi_b = pi_dual[nc];
                        if want_dis_up {
                            let neg_pi = -pi_b;
                            for &(dis_s, chg_s, bat_e, _) in &node_seg_groups[g_start..g_end] {
                                let (dis_start, chg_start, bat_end) =
                                    (dis_s as usize, chg_s as usize, bat_e as usize);
                                if dis_start < chg_start && states[dis_start] == 1 {
                                    let r = (c[dis_start] - pi_b).max(0.0) * inv_aa;
                                    if r <= rs.ratio_cap {
                                        rs.accept(r, aa, dis_start, ub[dis_start], cands);
                                    }
                                }
                                if chg_start < bat_end && states[chg_start] == 0 {
                                    let r = (neg_pi - c[chg_start]).max(0.0) * inv_aa;
                                    if r <= rs.ratio_cap {
                                        rs.accept(r, aa, chg_start, ub[chg_start], cands);
                                    }
                                }
                            }
                        } else {
                            for &(dis_s, chg_s, bat_e, _) in &node_seg_groups[g_start..g_end] {
                                let (dis_start, chg_start, bat_end) =
                                    (dis_s as usize, chg_s as usize, bat_e as usize);
                                if dis_start < chg_start && states[dis_start] == 0 {
                                    let r = (pi_b - c[dis_start]).max(0.0) * inv_aa;
                                    if r <= rs.ratio_cap {
                                        rs.accept(r, aa, dis_start, ub[dis_start], cands);
                                    }
                                }
                                if chg_start < bat_end && states[chg_start] == 1 {
                                    let r = (c[chg_start] + pi_b).max(0.0) * inv_aa;
                                    if r <= rs.ratio_cap {
                                        rs.accept(r, aa, chg_start, ub[chg_start], cands);
                                    }
                                }
                            }
                        }
                    }
                }
            } else {
                const CAP_PAD: f64 = 1.0 + 1e-12;
                let mut cap_pad = rs.ratio_cap * CAP_PAD;
                for nc in 0..m {
                    let m_val = lrow[nc];
                    let aa = m_val.abs();
                    if aa <= eps {
                        continue;
                    }
                    let pi_b = pi_dual[nc];
                    let want_dis_up = (m_val > 0.0) != to_up;
                    let cb = node_c_bounds[nc];
                    let cap_aa = cap_pad * aa;
                    let g_start = group_off[nc];
                    let g_end = group_off[nc + 1];
                    if want_dis_up {
                        let check_dis = cb[0] != f64::INFINITY && (cb[0] - pi_b) <= cap_aa;
                        let check_chg = cb[3] != f64::NEG_INFINITY && (-pi_b - cb[3]) <= cap_aa;
                        if !(check_dis || check_chg) {
                            continue;
                        }
                        let inv_aa = 1.0 / aa;
                        let neg_pi = -pi_b;
                        for &(dis_s, chg_s, bat_e, mono) in &node_seg_groups[g_start..g_end] {
                            let (dis_start, chg_start, bat_end) =
                                (dis_s as usize, chg_s as usize, bat_e as usize);
                            if check_dis && dis_start < chg_start {
                                if (mono & 1) != 0 {
                                    for j in (dis_start..chg_start).rev() {
                                        if states[j] == 1 {
                                            let r = (c[j] - pi_b).max(0.0) * inv_aa;
                                            if r > rs.ratio_cap {
                                                break;
                                            }
                                            rs.accept(r, aa, j, ub[j], cands);
                                            cap_pad = rs.ratio_cap * CAP_PAD;
                                        }
                                    }
                                } else {
                                    for j in dis_start..chg_start {
                                        if states[j] == 1 {
                                            let r = (c[j] - pi_b).max(0.0) * inv_aa;
                                            if r <= rs.ratio_cap {
                                                rs.accept(r, aa, j, ub[j], cands);
                                                cap_pad = rs.ratio_cap * CAP_PAD;
                                            }
                                        }
                                    }
                                }
                            }
                            if check_chg && chg_start < bat_end {
                                if (mono & 2) != 0 {
                                    for j in chg_start..bat_end {
                                        if states[j] == 0 {
                                            let r = (neg_pi - c[j]).max(0.0) * inv_aa;
                                            if r > rs.ratio_cap {
                                                break;
                                            }
                                            rs.accept(r, aa, j, ub[j], cands);
                                            cap_pad = rs.ratio_cap * CAP_PAD;
                                        }
                                    }
                                } else {
                                    for j in chg_start..bat_end {
                                        if states[j] == 0 {
                                            let r = (neg_pi - c[j]).max(0.0) * inv_aa;
                                            if r <= rs.ratio_cap {
                                                rs.accept(r, aa, j, ub[j], cands);
                                                cap_pad = rs.ratio_cap * CAP_PAD;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    } else {
                        let check_dis = cb[1] != f64::NEG_INFINITY && (pi_b - cb[1]) <= cap_aa;
                        let check_chg = cb[2] != f64::INFINITY && (cb[2] + pi_b) <= cap_aa;
                        if !(check_dis || check_chg) {
                            continue;
                        }
                        let inv_aa = 1.0 / aa;
                        for &(dis_s, chg_s, bat_e, mono) in &node_seg_groups[g_start..g_end] {
                            let (dis_start, chg_start, bat_end) =
                                (dis_s as usize, chg_s as usize, bat_e as usize);
                            if check_dis && dis_start < chg_start {
                                if (mono & 1) != 0 {
                                    for j in dis_start..chg_start {
                                        if states[j] == 0 {
                                            let r = (pi_b - c[j]).max(0.0) * inv_aa;
                                            if r > rs.ratio_cap {
                                                break;
                                            }
                                            rs.accept(r, aa, j, ub[j], cands);
                                            cap_pad = rs.ratio_cap * CAP_PAD;
                                        }
                                    }
                                } else {
                                    for j in dis_start..chg_start {
                                        if states[j] == 0 {
                                            let r = (pi_b - c[j]).max(0.0) * inv_aa;
                                            if r <= rs.ratio_cap {
                                                rs.accept(r, aa, j, ub[j], cands);
                                                cap_pad = rs.ratio_cap * CAP_PAD;
                                            }
                                        }
                                    }
                                }
                            }
                            if check_chg && chg_start < bat_end {
                                if (mono & 2) != 0 {
                                    for j in (chg_start..bat_end).rev() {
                                        if states[j] == 1 {
                                            let r = (c[j] + pi_b).max(0.0) * inv_aa;
                                            if r > rs.ratio_cap {
                                                break;
                                            }
                                            rs.accept(r, aa, j, ub[j], cands);
                                            cap_pad = rs.ratio_cap * CAP_PAD;
                                        }
                                    }
                                } else {
                                    for j in chg_start..bat_end {
                                        if states[j] == 1 {
                                            let r = (c[j] + pi_b).max(0.0) * inv_aa;
                                            if r <= rs.ratio_cap {
                                                rs.accept(r, aa, j, ub[j], cands);
                                                cap_pad = rs.ratio_cap * CAP_PAD;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            if rs.best_cand.2 == usize::MAX {
                return false;
            }

            let e: usize;
            if rs.best_stops {
                e = rs.best_cand.2;
            } else {
                if rs.cap_tightened && cands.len() > 8 {
                    let cap = rs.ratio_cap;
                    cands.retain(|&x| x.0 <= cap);
                }
                let cmp = |x: &(f64, f64, usize), y: &(f64, f64, usize)| {
                    if x.0 < y.0 {
                        std::cmp::Ordering::Less
                    } else if x.0 > y.0 {
                        std::cmp::Ordering::Greater
                    } else if x.1 > y.1 {
                        std::cmp::Ordering::Less
                    } else if x.1 < y.1 {
                        std::cmp::Ordering::Greater
                    } else {
                        x.2.cmp(&y.2)
                    }
                };
                let mut slope = worst;
                let mut chosen = usize::MAX;
                flips.clear();
                const K_PARTIAL: usize = 8;
                if cands.len() > K_PARTIAL {
                    cands.select_nth_unstable_by(K_PARTIAL - 1, cmp);
                    cands[..K_PARTIAL].sort_unstable_by(cmp);
                    for &(_, aa, j) in cands[..K_PARTIAL].iter() {
                        let u = self.var_ub(j, ub);
                        if u.is_finite() && slope - aa * u > 1e-9 {
                            slope -= aa * u;
                            flips.push(j);
                        } else {
                            chosen = j;
                            break;
                        }
                    }
                    if chosen == usize::MAX {
                        cands[K_PARTIAL..].sort_unstable_by(cmp);
                        for &(_, aa, j) in cands[K_PARTIAL..].iter() {
                            let u = self.var_ub(j, ub);
                            if u.is_finite() && slope - aa * u > 1e-9 {
                                slope -= aa * u;
                                flips.push(j);
                            } else {
                                chosen = j;
                                break;
                            }
                        }
                    }
                } else {
                    if cands.len() > 1 {
                        cands.sort_unstable_by(cmp);
                    }
                    for &(_, aa, j) in cands.iter() {
                        let u = self.var_ub(j, ub);
                        if u.is_finite() && slope - aa * u > 1e-9 {
                            slope -= aa * u;
                            flips.push(j);
                        } else {
                            chosen = j;
                            break;
                        }
                    }
                }
                if chosen == usize::MAX {
                    chosen = flips.pop().unwrap();
                }
                e = chosen;

                if !flips.is_empty() {
                    flip_bats.clear();
                    for &j in flips.iter() {
                        let step = (if self.var_state[j] == 1 { -1.0 } else { 1.0 })
                            * ub[j]
                            * owner_dir[j];
                        self.var_state[j] ^= 1;
                        let nc = owner_col[j];
                        if let Some(entry) = flip_bats.iter_mut().find(|x| x.0 == nc) {
                            entry.1 += step;
                        } else {
                            flip_bats.push((nc, step));
                        }
                    }
                    if flip_bats.len() == 1 {
                        let (nc, step) = flip_bats[0];
                        for i in 0..nrows {
                            self.beta[i] -= self.mat[i * stride + nc] * step;
                        }
                    } else {
                        for i in 0..nrows {
                            let row = &self.mat[i * stride..i * stride + m];
                            let mut acc = 0.0;
                            for &(nc, step) in flip_bats.iter() {
                                acc += row[nc] * step;
                            }
                            self.beta[i] -= acc;
                        }
                    }
                }
            }

            let dir = if self.var_state[e] == 1 { -1.0 } else { 1.0 };
            let target = if to_up {
                self.var_ub(self.basis[leave], ub)
            } else {
                0.0
            };
            let a_le = self.tab_entry(leave, e, owner_col, owner_dir) * dir;
            let theta = (self.beta[leave] - target) / a_le;
            self.pivot(e, leave, dir, theta, to_up, c, ub, owner_col, owner_dir);
        }
        false
    }

    fn primal(
        &mut self,
        c: &[f64],
        ub: &[f64],
        owner_bi: &[usize],
        owner_dir: &[f64],
    ) -> bool {
        self.needs_primal_check = false;
        let eps = Self::EPS;
        let m = self.m;
        let n = self.n;
        let stride = self.stride;
        for _ in 0..20000 {
            let (mut e, mut best) = (usize::MAX, eps);
            for j in 0..n {
                let st = self.var_state[j];
                if st == 2 {
                    continue;
                }
                let dj = c[j] - owner_dir[j] * self.pi_dual[owner_bi[j]];
                let gain = if st == 1 { -dj } else { dj };
                if gain > best {
                    best = gain;
                    e = j;
                }
            }
            for r in 0..self.nrows {
                let var = n + r;
                if self.var_state[var] == 2 {
                    continue;
                }
                let dj = self.d_slack[r];
                if dj > best {
                    best = dj;
                    e = var;
                }
            }
            if e == usize::MAX {
                self.needs_primal_check = false;
                return true;
            }

            let dir = if self.var_state[e] == 1 { -1.0 } else { 1.0 };
            let mut theta = self.var_ub(e, ub);
            let (mut leave, mut leave_up) = (usize::MAX, false);
            for i in 0..self.nrows {
                let a = self.tab_entry(i, e, owner_bi, owner_dir) * dir;
                let bv = self.basis[i];
                if a > eps {
                    let lim = self.beta[i] / a;
                    if lim < theta {
                        theta = lim;
                        leave = i;
                        leave_up = false;
                    }
                } else if a < -eps {
                    let u_bv = self.var_ub(bv, ub);
                    if u_bv.is_finite() {
                        let lim = (u_bv - self.beta[i]) / (-a);
                        if lim < theta {
                            theta = lim;
                            leave = i;
                            leave_up = true;
                        }
                    }
                }
            }
            if !theta.is_finite() {
                return false;
            }
            if leave == usize::MAX {
                let step = dir * theta;
                if e < n {
                    let bi = owner_bi[e];
                    let s_e = owner_dir[e] * step;
                    for i in 0..self.nrows {
                        self.beta[i] -= self.mat[i * stride + bi] * s_e;
                    }
                } else {
                    let sc_e = m + (e - n);
                    for i in 0..self.nrows {
                        self.beta[i] -= self.mat[i * stride + sc_e] * step;
                    }
                }
                self.var_state[e] ^= 1;
                continue;
            }
            self.pivot(e, leave, dir, theta, leave_up, c, ub, owner_bi, owner_dir);
        }
        false
    }
}

struct EndgameScratch {
    lp: RevLP,
    c: Vec<f64>,
    ub: Vec<f64>,
    flag_soc: Vec<u8>,
    flag_line: Vec<u8>,
    added_list: Vec<(u8, usize, usize, usize)>,
    sp_buf: Vec<(usize, f64)>,
    x_buf: Vec<f64>,
    u_step: Vec<f64>,
    over: Vec<(f64, u8, usize, usize, usize)>,
}

impl EndgameScratch {
    fn new() -> Self {
        EndgameScratch {
            lp: RevLP::new(),
            c: Vec::with_capacity(1024),
            ub: Vec::with_capacity(1024),
            flag_soc: Vec::with_capacity(512),
            flag_line: Vec::with_capacity(2048),
            added_list: Vec::with_capacity(256),
            sp_buf: Vec::with_capacity(256),
            x_buf: Vec::with_capacity(1024),
            u_step: Vec::with_capacity(128),
            over: Vec::with_capacity(256),
        }
    }
}

struct RevLP {
    n: usize,
    nt: usize,
    nrows: usize,
    bc_cap: usize,
    needs_primal_check: bool,
    d: Vec<f64>,
    ubt: Vec<f64>,
    basis: Vec<usize>,
    pos: Vec<usize>,
    var_state: Vec<u8>,
    beta: Vec<f64>,
    row_off: Vec<usize>,
    row_j: Vec<usize>,
    row_v: Vec<f64>,
    cols: Vec<Vec<(usize, f64)>>,
    bc: Vec<f64>,
    q_nz: Vec<(usize, f64)>,
    lrow: Option<Vec<f64>>,
    w: Option<Vec<f64>>,
    cands: Option<Vec<(f64, f64, usize)>>,
    flips: Option<Vec<usize>>,
}

impl RevLP {
    const EPS: f64 = 1e-9;

    fn new() -> Self {
        RevLP {
            n: 0,
            nt: 0,
            nrows: 0,
            bc_cap: 0,
            needs_primal_check: false,
            d: Vec::with_capacity(1536),
            ubt: Vec::with_capacity(1536),
            basis: Vec::with_capacity(256),
            pos: Vec::with_capacity(1536),
            var_state: Vec::with_capacity(1536),
            beta: Vec::with_capacity(256),
            row_off: Vec::with_capacity(256),
            row_j: Vec::with_capacity(8192),
            row_v: Vec::with_capacity(8192),
            cols: Vec::new(),
            bc: Vec::new(),
            q_nz: Vec::with_capacity(128),
            lrow: Some(Vec::with_capacity(1536)),
            w: Some(Vec::with_capacity(256)),
            cands: Some(Vec::with_capacity(1536)),
            flips: Some(Vec::with_capacity(64)),
        }
    }

    fn init(&mut self, c: &[f64], ub: &[f64], hint_rows: usize) {
        let n = c.len();
        self.n = n;
        self.nt = n;
        self.nrows = 0;
        self.needs_primal_check = false;

        let cap = ((hint_rows + 32 + 15) & !15).max(64);
        self.bc_cap = cap;
        let req = cap * cap;
        if self.bc.len() < req {
            self.bc.resize(req, 0.0);
        }

        self.d.clear();
        self.d.extend_from_slice(c);
        self.ubt.clear();
        self.ubt.extend_from_slice(ub);
        self.basis.clear();
        self.pos.clear();
        self.pos.resize(n, usize::MAX);
        self.var_state.clear();
        self.var_state.reserve(n + cap);
        for &cj in c {
            self.var_state.push(if cj > 0.0 { 1 } else { 0 });
        }
        self.beta.clear();
        self.row_off.clear();
        self.row_off.push(0);
        self.row_j.clear();
        self.row_v.clear();

        if self.cols.len() < n {
            self.cols.resize_with(n, Vec::new);
        }
        for col in &mut self.cols[..n] {
            col.clear();
        }
    }

    fn grow_bc(&mut self) {
        let old_cap = self.bc_cap;
        let new_cap = (old_cap + 64).max(self.nrows + 32);
        let req = new_cap * new_cap;
        if self.bc.len() < req {
            self.bc.resize(req, 0.0);
        }
        let rr = self.nrows;
        for r in (1..rr).rev() {
            self.bc
                .copy_within(r * old_cap..r * old_cap + rr, r * new_cap);
        }
        self.bc_cap = new_cap;
    }

    #[inline(always)]
    fn value(&self, j: usize) -> f64 {
        match self.var_state[j] {
            2 => self.beta[self.pos[j]],
            1 => self.ubt[j],
            _ => 0.0,
        }
    }

    fn write_x(&self, x: &mut Vec<f64>) {
        x.clear();
        x.reserve(self.n);
        let states = &self.var_state[..self.n];
        let ubt = &self.ubt[..self.n];
        for j in 0..self.n {
            x.push(if states[j] == 1 { ubt[j] } else { 0.0 });
        }
        for (&bv, &b) in self.basis.iter().zip(&self.beta) {
            if bv < self.n {
                x[bv] = b;
            }
        }
    }

    fn add_row_sparse(&mut self, sp: &[(usize, f64)], b: f64, xv: &[f64]) {
        let r = self.nrows;
        if r >= self.bc_cap {
            self.grow_bc();
        }
        let s = self.nt;
        let mut dot = 0.0;
        self.q_nz.clear();
        for &(j, v) in sp {
            dot += v * xv[j];
            self.row_j.push(j);
            self.row_v.push(v);
            self.cols[j].push((r, v));
            let p = self.pos[j];
            if p != usize::MAX {
                self.q_nz.push((p, v));
            }
        }
        self.row_off.push(self.row_j.len());
        let slack = b - dot;

        let cap = self.bc_cap;
        if self.q_nz.is_empty() {
            for col_idx in 0..r {
                self.bc[col_idx * cap + r] = 0.0;
            }
        } else {
            for col_idx in 0..r {
                let cbase = col_idx * cap;
                let mut v = 0.0;
                for &(p, qp) in &self.q_nz {
                    v += qp * self.bc[cbase + p];
                }
                self.bc[cbase + r] = -v;
            }
        }
        let new_base = r * cap;
        self.bc[new_base..new_base + r].fill(0.0);
        self.bc[new_base + r] = 1.0;

        self.d.push(0.0);
        self.ubt.push(f64::INFINITY);
        self.basis.push(s);
        self.pos.push(r);
        self.var_state.push(2);
        self.beta.push(slack);
        self.nrows += 1;
        self.nt += 1;
    }

    fn fill_column(&self, j: usize, out: &mut Vec<f64>) {
        let rr = self.nrows;
        let cap = self.bc_cap;
        if j >= self.n {
            let base = (j - self.n) * cap;
            out.clear();
            out.extend_from_slice(&self.bc[base..base + rr]);
            return;
        }
        out.clear();
        out.resize(rr, 0.0);
        for &(r, v) in &self.cols[j] {
            let col = &self.bc[r * cap..r * cap + rr];
            axpy4(out, col, -v);
        }
    }

    fn fill_row_alpha(&self, leave: usize, out: &mut Vec<f64>) {
        let nt = self.nt;
        let rr = self.nrows;
        let cap = self.bc_cap;
        out.clear();
        out.resize(nt, 0.0);
        let row_j = &self.row_j;
        let row_v = &self.row_v;
        for r in 0..rr {
            let rho = self.bc[r * cap + leave];
            out[self.n + r] = rho;
            if rho == 0.0 {
                continue;
            }
            let s = self.row_off[r];
            let e = self.row_off[r + 1];
            for k in s..e {
                out[row_j[k]] += rho * row_v[k];
            }
        }
    }

    fn pivot_with_bufs(
        &mut self,
        e: usize,
        leave: usize,
        dir: f64,
        theta: f64,
        leave_up: bool,
        w_buf: &[f64],
        lrow_buf: &[f64],
    ) {
        let nt = self.nt;
        let rr = self.nrows;
        let cap = self.bc_cap;
        let de = self.d[e];
        if (dir > 0.0 && de > 1e-9) || (dir < 0.0 && de < -1e-9) || w_buf[leave].abs() < 1e-5 {
            self.needs_primal_check = true;
        }
        let entering_value = self.value(e) + dir * theta;
        let step = dir * theta;
        axpy4(&mut self.beta[..rr], &w_buf[..rr], step);

        let lv = self.basis[leave];
        self.pos[lv] = usize::MAX;
        self.var_state[lv] = if leave_up { 1 } else { 0 };
        self.basis[leave] = e;
        self.pos[e] = leave;
        self.var_state[e] = 2;
        self.beta[leave] = entering_value;

        let inv_piv = 1.0 / w_buf[leave];
        let w = &w_buf[..rr];
        for r in 0..rr {
            let col = &mut self.bc[r * cap..r * cap + rr];
            let xl = col[leave] * inv_piv;
            if xl != 0.0 {
                axpy4(col, w, xl);
            }
            col[leave] = xl;
        }
        let f = de / lrow_buf[e];
        if f.abs() >= 1e-15 {
            axpy4(&mut self.d[..nt], &lrow_buf[..nt], f);
        }
    }

    fn primal(&mut self) -> bool {
        self.needs_primal_check = false;
        let eps = Self::EPS;
        let mut w = self.w.take().unwrap_or_default();
        let mut lrow = self.lrow.take().unwrap_or_default();
        let mut ok = false;
        for _ in 0..20000 {
            let (mut e, mut best) = (usize::MAX, eps);
            for j in 0..self.nt {
                let st = self.var_state[j];
                if st == 2 {
                    continue;
                }
                let gain = if st == 1 { -self.d[j] } else { self.d[j] };
                if gain > best {
                    best = gain;
                    e = j;
                }
            }
            if e == usize::MAX {
                self.needs_primal_check = false;
                ok = true;
                break;
            }
            let dir = if self.var_state[e] == 1 { -1.0 } else { 1.0 };
            self.fill_column(e, &mut w);
            let mut theta = self.ubt[e];
            let (mut leave, mut leave_up) = (usize::MAX, false);
            for i in 0..self.nrows {
                let a = w[i] * dir;
                let bv = self.basis[i];
                if a > eps {
                    let lim = self.beta[i] / a;
                    if lim < theta {
                        theta = lim;
                        leave = i;
                        leave_up = false;
                    }
                } else if a < -eps && self.ubt[bv].is_finite() {
                    let lim = (self.ubt[bv] - self.beta[i]) / (-a);
                    if lim < theta {
                        theta = lim;
                        leave = i;
                        leave_up = true;
                    }
                }
            }
            if !theta.is_finite() {
                break;
            }
            if leave == usize::MAX {
                let step = dir * theta;
                axpy4(&mut self.beta[..self.nrows], &w[..self.nrows], step);
                self.var_state[e] ^= 1;
                continue;
            }
            self.fill_row_alpha(leave, &mut lrow);
            self.pivot_with_bufs(e, leave, dir, theta, leave_up, &w, &lrow);
        }
        self.w = Some(w);
        self.lrow = Some(lrow);
        ok
    }

    fn dual(&mut self) -> bool {
        let eps = Self::EPS;
        let mut lrow = self.lrow.take().unwrap_or_default();
        let mut w = self.w.take().unwrap_or_default();
        let mut cands = self.cands.take().unwrap_or_default();
        let mut flips = self.flips.take().unwrap_or_default();

        let mut ok = false;
        for _ in 0..20000 {
            let rr = self.nrows;
            let n = self.n;
            let nt = self.nt;
            let (mut leave, mut worst, mut to_up) = (usize::MAX, 1e-9, false);
            for i in 0..rr {
                let b = self.beta[i];
                let bv = self.basis[i];
                if -b > worst {
                    worst = -b;
                    leave = i;
                    to_up = false;
                }
                if bv < n {
                    let u = self.ubt[bv];
                    if b - u > worst {
                        worst = b - u;
                        leave = i;
                        to_up = true;
                    }
                }
            }
            if leave == usize::MAX {
                ok = true;
                break;
            }
            self.fill_row_alpha(leave, &mut lrow);
            cands.clear();

            let states = &self.var_state[..nt];
            let d = &self.d[..nt];
            let ubt = &self.ubt[..n];
            let mut best_stopper = (f64::INFINITY, 0.0_f64, usize::MAX);
            for j in n..nt {
                if states[j] != 0 {
                    continue;
                }
                let a = lrow[j];
                if (!to_up && a < -eps) || (to_up && a > eps) {
                    let g = (-d[j]).max(0.0);
                    let aa = a.abs();
                    let cand = (g / aa, aa, j);
                    if cand_lt(cand, best_stopper) {
                        best_stopper = cand;
                    }
                }
            }
            let mut rs = RatioState::new(worst, best_stopper);
            if rs.best_stops {
                cands.push(best_stopper);
            }

            for j in 0..n {
                let st = states[j];
                if st == 2 {
                    continue;
                }
                let lv = lrow[j];
                let aa = lv.abs();
                if aa <= eps {
                    continue;
                }
                let dir = if st == 1 { -1.0 } else { 1.0 };
                let a = lv * dir;
                if (!to_up && a < -eps) || (to_up && a > eps) {
                    let g = (-dir * d[j]).max(0.0);
                    let r = g / aa;
                    if r <= rs.ratio_cap {
                        rs.accept(r, aa, j, ubt[j], &mut cands);
                    }
                }
            }

            if rs.best_cand.2 == usize::MAX {
                break;
            }

            let e: usize;
            if rs.best_stops {
                e = rs.best_cand.2;
            } else {
                if rs.cap_tightened && cands.len() > 8 {
                    let cap = rs.ratio_cap;
                    cands.retain(|&x| x.0 <= cap);
                }
                let cmp = |x: &(f64, f64, usize), y: &(f64, f64, usize)| {
                    if x.0 < y.0 {
                        std::cmp::Ordering::Less
                    } else if x.0 > y.0 {
                        std::cmp::Ordering::Greater
                    } else if x.1 > y.1 {
                        std::cmp::Ordering::Less
                    } else if x.1 < y.1 {
                        std::cmp::Ordering::Greater
                    } else {
                        x.2.cmp(&y.2)
                    }
                };
                let mut slope = worst;
                let mut chosen = usize::MAX;
                flips.clear();
                const K_PARTIAL: usize = 8;
                if cands.len() > K_PARTIAL {
                    cands.select_nth_unstable_by(K_PARTIAL - 1, cmp);
                    cands[..K_PARTIAL].sort_unstable_by(cmp);
                    for &(_, aa, j) in cands[..K_PARTIAL].iter() {
                        let u = self.ubt[j];
                        if u.is_finite() && slope - aa * u > 1e-9 {
                            slope -= aa * u;
                            flips.push(j);
                        } else {
                            chosen = j;
                            break;
                        }
                    }
                    if chosen == usize::MAX {
                        cands[K_PARTIAL..].sort_unstable_by(cmp);
                        for &(_, aa, j) in cands[K_PARTIAL..].iter() {
                            let u = self.ubt[j];
                            if u.is_finite() && slope - aa * u > 1e-9 {
                                slope -= aa * u;
                                flips.push(j);
                            } else {
                                chosen = j;
                                break;
                            }
                        }
                    }
                } else {
                    if cands.len() > 1 {
                        cands.sort_unstable_by(cmp);
                    }
                    for &(_, aa, j) in cands.iter() {
                        let u = self.ubt[j];
                        if u.is_finite() && slope - aa * u > 1e-9 {
                            slope -= aa * u;
                            flips.push(j);
                        } else {
                            chosen = j;
                            break;
                        }
                    }
                }
                if chosen == usize::MAX {
                    chosen = flips.pop().unwrap();
                }
                e = chosen;

                for &j in &flips {
                    let dj = if self.var_state[j] == 1 { -1.0 } else { 1.0 };
                    self.fill_column(j, &mut w);
                    let step = dj * self.ubt[j];
                    axpy4(&mut self.beta[..rr], &w[..rr], step);
                    self.var_state[j] ^= 1;
                }
            }

            let dir = if self.var_state[e] == 1 { -1.0 } else { 1.0 };
            let target = if to_up { self.ubt[self.basis[leave]] } else { 0.0 };
            self.fill_column(e, &mut w);
            let theta = (self.beta[leave] - target) / (w[leave] * dir);
            self.pivot_with_bufs(e, leave, dir, theta, to_up, &w, &lrow);
        }

        self.lrow = Some(lrow);
        self.w = Some(w);
        self.cands = Some(cands);
        self.flips = Some(flips);
        ok
    }
}

fn endgame_lp(
    ch: &Challenge,
    st: &State,
    net: &Net,
    eg_rows: &mut Vec<(u8, usize, usize, usize)>,
) -> Option<Vec<f64>> {
    let m = ch.batteries.len();
    let t0 = st.time_step;
    let h = ch.num_steps;
    let len = h - t0;
    let lcount = net.lcount;
    let limits = &ch.network.flow_limits;
    for k in 0..len {
        let b = net.base_flows(t0 + k);
        for &l in net.active_lines(t0 + k) {
            if b[l].abs() > limits[l] - 1e-7 {
                return None;
            }
        }
    }
    let n = len * m * 2;
    EG_SCRATCH.with(|sc| {
        let sc = &mut *sc.borrow_mut();
        sc.c.clear();
        sc.c.resize(n, 0.0);
        sc.ub.clear();
        sc.ub.resize(n, 0.0);
        let tx_dt = TX * DT;
        for k in 0..len {
            let base_k = k * m;
            for (i, b) in ch.batteries.iter().enumerate() {
                let p = if k == 0 {
                    st.rt_prices[b.node]
                } else {
                    net.node_dist(t0 + k, b.node).mu_clamped
                };
                let j = (base_k + i) * 2;
                let p_dt = p * DT;
                sc.c[j] = p_dt - tx_dt;
                sc.c[j + 1] = -p_dt - tx_dt;
                if k == 0 {
                    sc.ub[j] = st.action_bounds[i].1.max(0.0);
                    sc.ub[j + 1] = (-st.action_bounds[i].0).max(0.0);
                } else {
                    sc.ub[j] = b.power_discharge_mw;
                    sc.ub[j + 1] = b.power_charge_mw;
                }
            }
        }

        sc.lp.init(&sc.c, &sc.ub, eg_rows.len());
        sc.flag_soc.clear();
        sc.flag_soc.resize(m * len, 0u8);
        sc.flag_line.clear();
        sc.flag_line.resize(lcount * len, 0u8);
        sc.added_list.clear();
        sc.u_step.clear();
        sc.u_step.resize(m, 0.0);

        let fill_sparse = |sp: &mut Vec<(usize, f64)>, kind: u8, a_: usize, k: usize, side: usize| -> f64 {
            sp.clear();
            let sg = if side == 0 { 1.0 } else { -1.0 };
            let rhs = if kind == 0 {
                let i = a_;
                let bi = &net.bat_lp[i];
                let cd = -sg * bi.ds_per_mw_dis;
                let cc = sg * bi.ds_per_mw_chg;
                for kk in 0..=k {
                    let j = (kk * m + i) * 2;
                    sp.push((j, cd));
                    sp.push((j + 1, cc));
                }
                if side == 0 {
                    bi.gh - st.socs[i]
                } else {
                    st.socs[i] - bi.gl
                }
            } else {
                let l = a_;
                let row = &net.pm[l * m..(l + 1) * m];
                let base_k = k * m;
                for i in 0..m {
                    let v = sg * row[i];
                    if v != 0.0 {
                        let j = (base_k + i) * 2;
                        sp.push((j, v));
                        sp.push((j + 1, -v));
                    }
                }
                limits[l] - 1e-7 - sg * net.base_flows(t0 + k)[l]
            };
            rhs.max(0.0)
        };

        {
            sc.lp.write_x(&mut sc.x_buf);
            let mut any = false;
            for &(kind, a_, abs, side) in eg_rows.iter() {
                if abs < t0 || abs >= h {
                    continue;
                }
                let k = abs - t0;
                let bit = 1u8 << side;
                let f = if kind == 0 {
                    &mut sc.flag_soc[a_ * len + k]
                } else {
                    &mut sc.flag_line[a_ * len + k]
                };
                if (*f & bit) == 0 {
                    *f |= bit;
                    sc.added_list.push((kind, a_, k, side));
                    let r = fill_sparse(&mut sc.sp_buf, kind, a_, k, side);
                    sc.lp.add_row_sparse(&sc.sp_buf, r, &sc.x_buf);
                    any = true;
                }
            }
            if any && (!sc.lp.dual() || (sc.lp.needs_primal_check && !sc.lp.primal())) {
                return None;
            }
        }

        for _round in 0..400 {
            sc.lp.write_x(&mut sc.x_buf);
            sc.over.clear();
            let x = &sc.x_buf;
            for (i, b) in ch.batteries.iter().enumerate() {
                let bi = &net.bat_lp[i];
                let inv_cap = 1.0 / b.capacity_mwh;
                let mut s = st.socs[i];
                for k in 0..len {
                    let j = (k * m + i) * 2;
                    s += bi.ds_per_mw_chg * x[j + 1] - bi.ds_per_mw_dis * x[j];
                    let fl = sc.flag_soc[i * len + k];
                    if (fl & 1) == 0 && s > bi.gh + 1e-7 {
                        sc.over.push(((s - bi.gh) * inv_cap, 0, i, k, 0));
                    }
                    if (fl & 2) == 0 && s < bi.gl - 1e-7 {
                        sc.over.push(((bi.gl - s) * inv_cap, 0, i, k, 1));
                    }
                }
            }
            let kn = net.k_nodes;
            sc.u_step.clear();
            sc.u_step.resize(kn, 0.0);
            for k in 0..len {
                let base = net.base_flows(t0 + k);
                let base_k = k * m;
                sc.u_step.fill(0.0);
                for i in 0..m {
                    let j = (base_k + i) * 2;
                    sc.u_step[net.bat_col[i]] += x[j] - x[j + 1];
                }
                let (a_idx, a_mask) = net.active_lines_masked(t0 + k);
                for (&l, &mask) in a_idx.iter().zip(a_mask.iter()) {
                    let rem = mask & !sc.flag_line[l * len + k];
                    if rem == 0 {
                        continue;
                    }
                    let row = &net.pm_node[l * kn..(l + 1) * kn];
                    let f = base[l] + dot4(row, &sc.u_step);
                    let lim = limits[l] - 1e-7;
                    if (rem & 1) != 0 && f > lim + 1e-9 {
                        sc.over.push(((f - lim) / lim, 1, l, k, 0));
                    }
                    if (rem & 2) != 0 && -f > lim + 1e-9 {
                        sc.over.push(((-f - lim) / lim, 1, l, k, 1));
                    }
                }
            }
            if sc.over.is_empty() {
                eg_rows.clear();
                for (r, &(kind, a_, k, side)) in sc.added_list.iter().enumerate() {
                    let p = sc.lp.pos[sc.lp.n + r];
                    if p == usize::MAX || sc.lp.beta[p] <= 1e-7 {
                        eg_rows.push((kind, a_, k + t0, side));
                    }
                }
                let mut u = vec![0.0; m];
                for i in 0..m {
                    u[i] = (x[2 * i] - x[2 * i + 1])
                        .clamp(st.action_bounds[i].0, st.action_bounds[i].1);
                }
                return Some(u);
            }
            if sc.over.len() > LP_ROWS_PER_ROUND {
                sc.over.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
            }
            let take_n = sc.over.len().min(LP_ROWS_PER_ROUND);
            for idx in 0..take_n {
                let (_, kind, a_, k, side) = sc.over[idx];
                let bit = 1u8 << side;
                if kind == 0 {
                    sc.flag_soc[a_ * len + k] |= bit;
                } else {
                    sc.flag_line[a_ * len + k] |= bit;
                }
                sc.added_list.push((kind, a_, k, side));
                let r = fill_sparse(&mut sc.sp_buf, kind, a_, k, side);
                sc.lp.add_row_sparse(&sc.sp_buf, r, &sc.x_buf);
            }
            if !sc.lp.dual() || (sc.lp.needs_primal_check && !sc.lp.primal()) {
                return None;
            }
        }
        None
    })
}

#[allow(clippy::too_many_arguments)]
fn decide(
    ch: &Challenge,
    state: &State,
    values: &[f64],
    net: &Net,
    prof: &PhysicsProfile,
    sg: usize,
    egs: usize,
    agg: Option<(&[f64], f64, f64)>,
    hint: &[(usize, usize)],
    eg_rows: &mut Vec<(u8, usize, usize, usize)>,
) -> Result<Vec<f64>> {
    let eg = if egs > 0 && state.time_step + egs >= ch.num_steps {
        endgame_lp(ch, state, net, eg_rows)
    } else {
        None
    };
    let lp = if eg.is_some() {
        eg
    } else {
        lp_step(ch, state, values, net, prof, sg, agg, hint)
    };
    let limits = &ch.network.flow_limits;
    let t = state.time_step;
    if let Some(u) = &lp {
        let mut action = u.clone();
        for _ in 0..4 {
            if net.within_flows(t, &action, limits) {
                return Ok(action);
            }
            for v in &mut action {
                *v *= 0.999;
            }
        }
    }
    let (target, benefit) = choose_requests(ch, state, values, sg);
    let m = target.len();
    let lcount = limits.len();
    let base = net.base_flows(t);
    let amps: Vec<f64> = target.iter().map(|u| u.abs()).collect();
    let mut a = vec![0.0; lcount * m];
    for l in 0..lcount {
        let row = &net.pm[l * m..(l + 1) * m];
        for i in 0..m {
            a[l * m + i] = row[i] * target[i];
        }
    }
    let x = merit(&a, &benefit, base, limits, &amps);
    let mut action: Vec<f64> = target.iter().zip(x.iter()).map(|(&u, &f)| u * f).collect();
    for _ in 0..4 {
        if net.within_flows(t, &action, limits) {
            return Ok(action);
        }
        for u in &mut action {
            *u *= 0.999;
        }
    }
    Ok(vec![0.0; m])
}
