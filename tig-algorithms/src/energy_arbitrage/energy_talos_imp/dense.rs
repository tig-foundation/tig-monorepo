// c008 dense track (60 batteries): congestion-priced DP engine, three rounds, coarse strides, rolling refit every 8 steps over a 24-step window.
// Engine (common.rs) descends from linepulse (Iain Jackson); the rolling refit, windowed table
// recompilation and per-track tuning are new in ea_hybrid.
use super::common::{run, Params};
use anyhow::Result;
use tig_challenges::energy_arbitrage::*;

pub const P: Params = Params { rounds: 3, damp: 0.8, k_eff: 5, k_coarse: 5, roll_stride: 16, main_stride: 8, adaptive_soc_knots: true, solo_power_floor: 1.0, solo_charge_floor: None, solo_discharge_floor: Some(0.5), solo_discharge_floor_window: Some((56, 92, 0.75)), solo_reciprocal: true, solo_slack_prune: true, precompute_deliverability_lines: true, spike_min: 0.05, smooth: 4, landing_actions: false, spike_fine: false, eg_recourse: false, eg_steps: 3, refit_every: 8, refit_window: 24, refit_w: 0.8, refit_skip_threshold: 0.35, screen_lines: true, screen_endgame_lines: true, aggregate_endgame_flows: true, aggregate_flow_nodes: true, fast_validate_lines: true, fast_roll_validate_lines: true, skip_validated_rollout_flow_check: true, coarse_half: true, far_after: 12, rt_pilots: true, pilot_uniform_exact: true, deg_lp: false, skip_step_lp_primal_cleanup: true, reuse_step_lp_solution_for_rows: true, direct_step_row_coefficients: true, aggregate_terminal_salvage: 0.0, aggregate_fixed_kernel: true, dense_rt_pilot_count: 1, capstone_rt_pilot_count: 0, dual_headroom_scale: 0.0, skip_decision_lp_duals: true, skip_step_lp_flow_check: true, table_terminal_salvage_scale: 1.0, multiday_rt_pilots: false, conditional_headroom_weight: 0.0, pilot_price_hedge: 0.0, reuse_normalized_tables: true, pilot_battery_nodes_only: true, endpoint_feasible_fastpath: true, zero_anchored_actions: false, table_salvage_min_fleet: 60, spread_water_bias: 0.0, dense_spread_water_bias: true, multiday_price_aware_dual_smoothing: false, dense_price_aware_dual_smoothing: true, dense_regime_crossday_smoothing: true , multiday_duration_matched_water: false, dense_duration_matched_water: true, capstone_duration_matched_water: false, multiday_crossday_dual_smoothing: false, capstone_smooth_conditional_headroom: false, capstone_crossday_dual_smoothing: false , capstone_terminal_conditional_salvage: false };

pub fn solve(ch: &Challenge, save: &dyn Fn(&Solution) -> Result<()>) -> Result<()> {
    run(ch, save, P)
}
