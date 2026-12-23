// c008 multiday track (40 batteries): congestion-priced DP engine with rolling refit every 8 steps over a 24-step window and a 6-step exact endgame LP.
// Engine (common.rs) descends from linepulse (Iain Jackson); the rolling refit, windowed table
// recompilation and per-track tuning are new in ea_hybrid.
use super::common::{run, Params};
use anyhow::Result;
use tig_challenges::energy_arbitrage::*;

pub const P: Params = Params { rounds: 4, damp: 0.5, k_eff: 9, k_coarse: 5, roll_stride: 8, main_stride: 4, adaptive_soc_knots: true, solo_power_floor: 0.75, solo_charge_floor: None, solo_discharge_floor: Some(0.5), solo_discharge_floor_window: None, solo_reciprocal: true, solo_slack_prune: true, precompute_deliverability_lines: true, spike_min: 0.05, smooth: 4, landing_actions: false, spike_fine: false, eg_recourse: false, eg_steps: 6, refit_every: 8, refit_window: 16, refit_w: 0.8, refit_skip_threshold: 0.5, screen_lines: true, screen_endgame_lines: true, aggregate_endgame_flows: true, aggregate_flow_nodes: true, fast_validate_lines: true, fast_roll_validate_lines: true, skip_validated_rollout_flow_check: true, coarse_half: true, far_after: 9999, rt_pilots: false, pilot_uniform_exact: false, deg_lp: false, skip_step_lp_primal_cleanup: true, reuse_step_lp_solution_for_rows: true, direct_step_row_coefficients: true, aggregate_terminal_salvage: 0.2, aggregate_fixed_kernel: true, dense_rt_pilot_count: 0, capstone_rt_pilot_count: 0, dual_headroom_scale: 0.0, skip_decision_lp_duals: true, skip_step_lp_flow_check: false, table_terminal_salvage_scale: 1.0, multiday_rt_pilots: true, conditional_headroom_weight: 1.0, pilot_price_hedge: 1.0, reuse_normalized_tables: true, pilot_battery_nodes_only: true, endpoint_feasible_fastpath: true, zero_anchored_actions: true, table_salvage_min_fleet: 40, spread_water_bias: 0.2, dense_spread_water_bias: false, multiday_price_aware_dual_smoothing: true, dense_price_aware_dual_smoothing: false, dense_regime_crossday_smoothing: false , multiday_duration_matched_water: true, dense_duration_matched_water: false, capstone_duration_matched_water: false, multiday_crossday_dual_smoothing: true, capstone_smooth_conditional_headroom: false, capstone_crossday_dual_smoothing: false , capstone_terminal_conditional_salvage: false };

pub fn solve(ch: &Challenge, save: &dyn Fn(&Solution) -> Result<()>) -> Result<()> {
    run(ch, save, P)
}
