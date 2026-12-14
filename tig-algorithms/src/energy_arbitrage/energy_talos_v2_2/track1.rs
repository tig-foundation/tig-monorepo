use anyhow::Result;
use serde_json::{Map, Value};
use tig_challenges::energy_arbitrage::*;

mod helpers {
use super::super::SliceOrder;
    use anyhow::Result;
    use rand::{
        rngs::{SmallRng, StdRng},
        Rng, SeedableRng,
    };
    use serde_json::{Map, Value};
    use std::cell::RefCell;
    use tig_challenges::energy_arbitrage::*;

    #[derive(Clone, Debug)]
    pub struct TrackHp {
        pub soc_levels: usize,
        pub action_grid: usize,
        pub asca_iters: usize,
        pub ternary_iters: usize,
        pub convergence_tol: f64,
        pub anticipate_lmp: bool,
        pub lmp_threshold: f64,
        pub lmp_premium_scale: f64,
        pub jump_premium: f64,
        pub prune_ratio: f64,
        pub deflator_iters: usize,
        pub flow_margin: f64,
        pub network_derating: f64,
        pub use_sdp: bool,
        pub use_lp: bool,
        pub lp_refine_sweeps: usize,
        pub use_cg: bool,
        pub cg_iters: usize,
        pub sdp_sigma_het_alpha: f64,
        pub sdp_sigma_scale: f64,
        pub lambda_track: f64,
        pub use_analytical_pricing: bool,
        pub use_morales_vi: bool,
        pub use_lp_dual_warmstart: bool,
        pub het_lmp_alpha: f64,
        pub use_lp_basis_warmstart: bool,
        pub het_crate_alpha: f64,
        pub use_cg_lp_combine: bool,
        pub k_clusters: usize,
        pub use_tree_search: bool,
        pub ts_depth: usize,
        pub ts_iters_per_step: usize,
        pub ts_ucb_c: f64,
        pub use_dfl_select: bool,
        pub use_soc_ref_track: bool,
        pub soc_ref_rho: f64,
        pub soc_ref_mu_cap: f64,
        pub soc_ref_gh_extreme: bool,
        pub use_rcb_full_horizon: bool,
        pub rcb_gh_mode: u8,
        pub use_pce_affine_recourse: bool,
        pub cong_iters: usize,
        pub cong_alpha: f64,
        pub cong_decay: f64,
        pub cong_scale: f64,
        pub soc_levels_override: usize,
        pub plaw: u8,
        pub plaw_sigma: f64,
        pub plaw_cong: f64,
        pub plaw_jump: f64,
        pub plaw_jk: usize,
        pub plaw_ck: usize,
        pub lmp_exact: u8,
        pub vdisc: f64,
        pub replan: usize,
        pub cong_avg: u8,
        pub cong_avg_frac: f64,
        pub net_dr: u8,
        pub net_dr_scale: f64,
        pub cong_fc: u8,
        pub cg_iters_override: usize,
        pub public_price_atoms: u8,
        pub recourse_paths: usize,
        pub recourse_weight: f64,
        pub recourse_choices: u8,
        pub recourse_midpoint: bool,
        pub rough_window: usize,
        pub rough_stride: usize,
        pub rough_paths: usize,
        pub rough_segments: usize,
        pub rough_strength: f64,
        pub pilot_feedback: u8,
        pub pilot_pairs: usize,
        pub pilot_power: f64,
        pub pilot_blend: f64,
        pub pilot_width: usize,
        pub pilot_joint: bool,
        pub fleet_feedback: f64,
        pub partial_levels: usize,
        pub pilot_dual_price: f64,
        pub next_price_rule: u8,
        pub next_redispatch: u8,
        pub live_soc_knots: bool,
        pub rough_line_segments: usize,
    }

    impl TrackHp {
        pub fn override_from_map(&mut self, h: &Option<Map<String, Value>>) {
            let Some(m) = h else { return };
            if let Some(v) = m.get("soc_levels").and_then(|v| v.as_u64()) { self.soc_levels = (v as usize).max(3); }
            if let Some(v) = m.get("action_grid").and_then(|v| v.as_u64()) { self.action_grid = (v as usize).max(4); }
            if let Some(v) = m.get("asca_iters").and_then(|v| v.as_u64()) { self.asca_iters = v as usize; }
            if let Some(v) = m.get("ternary_iters").and_then(|v| v.as_u64()) { self.ternary_iters = v as usize; }
            if let Some(v) = m.get("convergence_tol").and_then(|v| v.as_f64()) { self.convergence_tol = v; }
            if let Some(v) = m.get("anticipate_lmp").and_then(|v| v.as_bool()) { self.anticipate_lmp = v; }
            if let Some(v) = m.get("lmp_threshold").and_then(|v| v.as_f64()) { self.lmp_threshold = v; }
            if let Some(v) = m.get("lmp_premium_scale").and_then(|v| v.as_f64()) { self.lmp_premium_scale = v; }
            if let Some(v) = m.get("jump_premium").and_then(|v| v.as_f64()) { self.jump_premium = v; }
            if let Some(v) = m.get("prune_ratio").and_then(|v| v.as_f64()) { self.prune_ratio = v.clamp(0.0, 0.9); }
            if let Some(v) = m.get("deflator_iters").and_then(|v| v.as_u64()) { self.deflator_iters = v as usize; }
            if let Some(v) = m.get("flow_margin").and_then(|v| v.as_f64()) { self.flow_margin = v.max(0.0); }
            if let Some(v) = m.get("network_derating").and_then(|v| v.as_f64()) { self.network_derating = v.clamp(0.01, 1.0); }
            if let Some(v) = m.get("use_sdp").and_then(|v| v.as_bool()) { self.use_sdp = v; }
            if let Some(v) = m.get("use_lp").and_then(|v| v.as_bool()) { self.use_lp = v; }
            if let Some(v) = m.get("lp_refine_sweeps").and_then(|v| v.as_u64()) { self.lp_refine_sweeps = v as usize; }
            if let Some(v) = m.get("use_cg").and_then(|v| v.as_bool()) { self.use_cg = v; }
            if let Some(v) = m.get("cg_iters").and_then(|v| v.as_u64()) { self.cg_iters = v as usize; }
            if let Some(v) = m.get("sdp_sigma_het_alpha").and_then(|v| v.as_f64()) { self.sdp_sigma_het_alpha = v.clamp(-2.0, 3.0); }
            if let Some(v) = m.get("sdp_sigma_scale").and_then(|v| v.as_f64()) { self.sdp_sigma_scale = v.clamp(0.01, 5.0); }
            if let Some(v) = m.get("lambda_track").and_then(|v| v.as_f64()) { self.lambda_track = v.clamp(0.0, 10.0); }
            if let Some(v) = m.get("use_analytical_pricing").and_then(|v| v.as_bool()) { self.use_analytical_pricing = v; }
            if let Some(v) = m.get("use_morales_vi").and_then(|v| v.as_bool()) { self.use_morales_vi = v; }
            if let Some(v) = m.get("use_lp_dual_warmstart").and_then(|v| v.as_bool()) { self.use_lp_dual_warmstart = v; }
            if let Some(v) = m.get("het_lmp_alpha").and_then(|v| v.as_f64()) { self.het_lmp_alpha = v.clamp(-2.0, 2.0); }
            if let Some(v) = m.get("use_lp_basis_warmstart").and_then(|v| v.as_bool()) { self.use_lp_basis_warmstart = v; }
            if let Some(v) = m.get("het_crate_alpha").and_then(|v| v.as_f64()) { self.het_crate_alpha = v.clamp(-2.0, 3.0); }
            if let Some(v) = m.get("use_cg_lp_combine").and_then(|v| v.as_bool()) { self.use_cg_lp_combine = v; }
            if let Some(v) = m.get("k_clusters").and_then(|v| v.as_u64()) { self.k_clusters = v as usize; }
            if let Some(v) = m.get("use_tree_search").and_then(|v| v.as_bool()) { self.use_tree_search = v; }
            if let Some(v) = m.get("ts_depth").and_then(|v| v.as_u64()) { self.ts_depth = (v as usize).max(1); }
            if let Some(v) = m.get("ts_iters_per_step").and_then(|v| v.as_u64()) { self.ts_iters_per_step = (v as usize).max(7); }
            if let Some(v) = m.get("ts_ucb_c").and_then(|v| v.as_f64()) { self.ts_ucb_c = v.max(0.0); }
            if let Some(v) = m.get("use_dfl_select").and_then(|v| v.as_bool()) { self.use_dfl_select = v; }
            if let Some(v) = m.get("use_soc_ref_track").and_then(|v| v.as_bool()) { self.use_soc_ref_track = v; }
            if let Some(v) = m.get("soc_ref_rho").and_then(|v| v.as_f64()) { self.soc_ref_rho = v.clamp(0.0, 1.0); }
            if let Some(v) = m.get("soc_ref_mu_cap").and_then(|v| v.as_f64()) { self.soc_ref_mu_cap = v.max(0.0); }
            if let Some(v) = m.get("soc_ref_gh_extreme").and_then(|v| v.as_bool()) { self.soc_ref_gh_extreme = v; }
            if let Some(v) = m.get("use_rcb_full_horizon").and_then(|v| v.as_bool()) { self.use_rcb_full_horizon = v; }
            if let Some(v) = m.get("rcb_gh_mode").and_then(|v| v.as_u64()) { self.rcb_gh_mode = v as u8; }
            if let Some(v) = m.get("use_pce_affine_recourse").and_then(|v| v.as_bool()) { self.use_pce_affine_recourse = v; }
            if let Some(v) = m.get("cong_iters").and_then(|v| v.as_u64()) { self.cong_iters = v as usize; }
            if let Some(v) = m.get("cong_alpha").and_then(|v| v.as_f64()) { self.cong_alpha = v.max(0.0); }
            if let Some(v) = m.get("cong_decay").and_then(|v| v.as_f64()) { self.cong_decay = v.max(0.0); }
            if let Some(v) = m.get("cong_scale").and_then(|v| v.as_f64()) { self.cong_scale = v.clamp(0.0, 5.0); }
            if let Some(v) = m.get("soc_levels_override").and_then(|v| v.as_u64()) { self.soc_levels_override = v as usize; }
            if let Some(v) = m.get("lmp_exact").and_then(|v| v.as_u64()) { self.lmp_exact = v as u8; }
            if let Some(v) = m.get("vdisc").and_then(|v| v.as_f64()) { self.vdisc = v.clamp(0.5, 1.5); }
            if let Some(v) = m.get("replan").and_then(|v| v.as_u64()) { self.replan = v as usize; }
            if let Some(v) = m.get("cong_avg").and_then(|v| v.as_u64()) { self.cong_avg = v as u8; }
            if let Some(v) = m.get("cong_avg_frac").and_then(|v| v.as_f64()) { self.cong_avg_frac = v.clamp(0.01, 1.0); }
            if let Some(v) = m.get("net_dr").and_then(|v| v.as_u64()) { self.net_dr = v as u8; }
            if let Some(v) = m.get("net_dr_scale").and_then(|v| v.as_f64()) { self.net_dr_scale = v.clamp(0.0, 10.0); }
            if let Some(v) = m.get("cong_fc").and_then(|v| v.as_u64()) { self.cong_fc = v as u8; }
            if let Some(v) = m.get("plaw").and_then(|v| v.as_u64()) { self.plaw = v as u8; }
            if let Some(v) = m.get("plaw_sigma").and_then(|v| v.as_f64()) { self.plaw_sigma = v.clamp(0.0, 5.0); }
            if let Some(v) = m.get("plaw_cong").and_then(|v| v.as_f64()) { self.plaw_cong = v.clamp(0.0, 5.0); }
            if let Some(v) = m.get("plaw_jump").and_then(|v| v.as_f64()) { self.plaw_jump = v.clamp(0.0, 5.0); }
            if let Some(v) = m.get("plaw_jk").and_then(|v| v.as_u64()) { self.plaw_jk = (v as usize).clamp(1, 4); }
            if let Some(v) = m.get("plaw_ck").and_then(|v| v.as_u64()) { self.plaw_ck = (v as usize).clamp(1, 4); }
            if let Some(v) = m.get("cg_iters_override").and_then(|v| v.as_u64()) { self.cg_iters_override = v as usize; }
            if let Some(v) = m.get("public_price_atoms").and_then(Value::as_u64) {
                self.public_price_atoms = v.min(2) as u8;
            }
            if let Some(v) = m.get("recourse_paths").and_then(Value::as_u64) {
                self.recourse_paths = match v { 1 => 1, 2.. => 3, _ => 0 };
            }
            if let Some(v) = m.get("recourse_weight").and_then(Value::as_f64) {
                self.recourse_weight = v.clamp(0.0, 2.0);
            }
            if let Some(v) = m.get("recourse_choices").and_then(Value::as_u64) {
                self.recourse_choices = v.clamp(1, 3) as u8;
            }
            if let Some(v) = m.get("recourse_midpoint").and_then(Value::as_bool) {
                self.recourse_midpoint = v;
            }
            if let Some(v) = m.get("rough_window").and_then(Value::as_u64) {
                self.rough_window = if v == 0 { 0 } else { v.clamp(2, 4) as usize };
            }
            if let Some(v) = m.get("rough_stride").and_then(Value::as_u64) {
                self.rough_stride = v.clamp(1, 8) as usize;
            }
            if let Some(v) = m.get("rough_paths").and_then(Value::as_u64) {
                self.rough_paths = if v <= 1 { 1 } else { 4 };
            }
            if let Some(v) = m.get("rough_segments").and_then(Value::as_u64) {
                self.rough_segments = v.clamp(1, 3) as usize;
            }
            if let Some(v) = m.get("rough_line_segments").and_then(Value::as_u64) {
                self.rough_line_segments = v.clamp(1, 6) as usize;
            }
            if let Some(v) = m.get("rough_strength").and_then(Value::as_f64) {
                self.rough_strength = v.clamp(0.0, 1.0);
            }
            if let Some(v) = m.get("pilot_feedback").and_then(Value::as_u64) {
                self.pilot_feedback = v.min(5) as u8;
            }
            if let Some(v) = m.get("pilot_pairs").and_then(Value::as_u64) {
                self.pilot_pairs = v.clamp(1, 4) as usize;
            }
            if let Some(v) = m.get("pilot_power").and_then(Value::as_f64) {
                self.pilot_power = v.clamp(0.0, 1.0);
            }
            if let Some(v) = m.get("pilot_blend").and_then(Value::as_f64) {
                self.pilot_blend = v.clamp(0.0, 1.0);
            }
            if let Some(v) = m.get("pilot_width").and_then(Value::as_u64) {
                self.pilot_width = v.min(8) as usize;
            }
            if let Some(v) = m.get("pilot_joint").and_then(Value::as_bool) {
                self.pilot_joint = v;
            }
            if let Some(v) = m.get("fleet_feedback").and_then(Value::as_f64) {
                self.fleet_feedback = v.clamp(0.0, 1.0);
            }
            if let Some(v) = m.get("partial_levels").and_then(Value::as_u64) {
                self.partial_levels = v.clamp(1, 4) as usize;
            }
            if let Some(v) = m.get("pilot_dual_price").and_then(Value::as_f64) {
                self.pilot_dual_price = v.clamp(0.0, 1.0);
            }
            if let Some(v) = m.get("next_price_rule").and_then(Value::as_u64) {
                self.next_price_rule = v.min(3) as u8;
            }
            if let Some(v) = m.get("next_redispatch").and_then(Value::as_u64) {
                self.next_redispatch = v.min(2) as u8;
            }
            if let Some(v) = m.get("live_soc_knots").and_then(Value::as_bool) {
                self.live_soc_knots = v;
            }
        }
    }

    pub struct VoltCache {
        pub dp: Vec<Vec<Vec<f64>>>,
        pub ptdf_sparse: Vec<Vec<(usize, f64)>>,
        pub b_to_lines: Vec<Vec<(usize, f64)>>,
        pub batt_nodes: Vec<usize>,
        pub soc_balance_groups: Vec<Vec<usize>>,
        pub soc_ref: Vec<Vec<f64>>,
        pub cluster_map: Vec<usize>,
        pub soc_ref_traj: Vec<Vec<f64>>,
        pub mean_da_price: Vec<f64>,
        pub pce_x_bar: Vec<Vec<f64>>,
        pub pce_k: Vec<Vec<f64>>,
        recourse: Option<NextStepRecourse>,
        fleet: Option<FleetValue>,
    }

    struct NextStepRecourse {
        flows: Vec<Vec<f64>>,
        possible_lines: Vec<Vec<usize>>,
        prices: Vec<Vec<(f64, f64)>>,
    }

    struct Inner {
        hp: TrackHp,
        cache: Option<VoltCache>,
    }

    thread_local! {
        static STATE: RefCell<Option<Inner>> = RefCell::new(None);
        static CG_PREV_DUALS: RefCell<Option<Vec<f64>>> = RefCell::new(None);
        static CG_PREV_COLS: RefCell<Vec<Vec<Vec<f64>>>> = RefCell::new(Vec::new());
        static MU_TRACK: RefCell<Vec<f64>> = RefCell::new(Vec::new());
        static RCB_PLAN: RefCell<Vec<f64>> = RefCell::new(Vec::new());
        static RCB_BOUND: RefCell<f64> = RefCell::new(0.0);
    }

    pub fn solve_with_hp(
        challenge: &Challenge,
        save_solution: &dyn Fn(&Solution) -> Result<()>,
        hp: TrackHp,
    ) -> Result<()> {
        STATE.with(|s| *s.borrow_mut() = Some(Inner { hp, cache: None }));
        CG_PREV_DUALS.with(|pd| *pd.borrow_mut() = None);
        RCB_PLAN.with(|p| p.borrow_mut().clear());
        MU_TRACK.with(|mu| *mu.borrow_mut() = Vec::new());
        let out = challenge.grid_optimize(&policy_entry);
        STATE.with(|s| *s.borrow_mut() = None);
        let solution = out?;
        save_solution(&solution)?;
        Ok(())
    }

    fn policy_entry(challenge: &Challenge, state: &State) -> Result<Vec<f64>> {
        STATE.with(|s| -> Result<Vec<f64>> {
            let mut guard = s.borrow_mut();
            let inner = guard.as_mut().expect("STATE not initialised");
            if inner.hp.replan > 0 && state.time_step > 0 && state.time_step % inner.hp.replan == 0 {
                inner.cache = None;
            }
            if inner.cache.is_none() {
                inner.cache = Some(build_cache(challenge, state, &inner.hp));
            }

            if inner.hp.use_dfl_select && state.time_step == 0 {
                let selected_hp = {
                    let cache_ref = inner.cache.as_ref().unwrap();
                    dfl_select_hp(challenge, state, cache_ref, &inner.hp)
                };
                inner.hp = selected_hp;
            }

            let hp = &inner.hp;
            let cache = inner.cache.as_mut().unwrap();
            apply_fleet_value(challenge, state, cache, hp);

            if hp.use_soc_ref_track && !cache.soc_ref_traj.is_empty() {
                let t = state.time_step;
                let rho = hp.soc_ref_rho;
                let num_b = challenge.num_batteries;
                MU_TRACK.with(|mu_cell| {
                    let mut mu = mu_cell.borrow_mut();
                    if mu.len() < num_b { mu.resize(num_b, 0.0); }
                    for b in 0..num_b {
                        let mean_p = cache.mean_da_price.get(b).copied().unwrap_or(1.0);
                        let mu_cap = hp.soc_ref_mu_cap * mean_p;
                        let r_bt = cache.soc_ref_traj[b].get(t).copied()
                            .unwrap_or_else(|| if b < state.socs.len() { state.socs[b] } else { 0.0 });
                        let soc_cur = if b < state.socs.len() { state.socs[b] } else { 0.0 };
                        let dev = soc_cur - r_bt;
                        mu[b] = (mu[b] + rho * dev).clamp(-mu_cap, mu_cap);
                    }
                });
            }

            if hp.use_tree_search {
                let zero_action = vec![0.0_f64; challenge.num_batteries];
                let inj_base_cur = challenge.compute_total_injections(state, &zero_action);
                let flows_base = challenge.network.compute_flows(&inj_base_cur);
                let mut ts_acts = ts_dispatch(challenge, state, cache, hp);
                run_deflator(challenge, state, cache, hp, &flows_base, &mut ts_acts);
                return Ok(ts_acts);
            }

            let zero_action = vec![0.0_f64; challenge.num_batteries];
            let inj_base_cur = challenge.compute_total_injections(state, &zero_action);
            let flows_base = challenge.network.compute_flows(&inj_base_cur);

            if hp.use_rcb_full_horizon {
                return Ok(rcb_dispatch(challenge, state, cache, hp, &flows_base));
            }

            let mut actions = if hp.use_cg {
                let cg_actions = run_column_generation(challenge, state, cache, hp, &flows_base);
                if hp.use_cg_lp_combine {
                    if let Some(lp_act) = joint_lp_dispatch(challenge, state, cache, &flows_base) {
                        let profit_cg: f64 = (0..challenge.num_batteries)
                            .map(|b| eval_profit(challenge, state, cache, b, cg_actions[b]))
                            .sum();
                        let profit_lp: f64 = (0..challenge.num_batteries)
                            .map(|b| eval_profit(challenge, state, cache, b, lp_act[b]))
                            .sum();
                        if profit_lp > profit_cg { lp_act } else { cg_actions }
                    } else {
                        cg_actions
                    }
                } else {
                    cg_actions
                }
            } else {
                let mut actions_asca = vec![0.0; challenge.num_batteries];
                run_asca(challenge, state, cache, hp, &flows_base, &mut actions_asca);
                run_deflator(challenge, state, cache, hp, &flows_base, &mut actions_asca);

                let mut actions = actions_asca.clone();

                if hp.use_lp {
                    if let Some(lp_act) = joint_lp_dispatch(challenge, state, cache, &flows_base) {
                        let mut actions_lp_warm = lp_act.clone();
                        if hp.lp_refine_sweeps > 0 {
                            let mut hp_warm = hp.clone();
                            hp_warm.asca_iters = hp.lp_refine_sweeps;
                            run_asca(challenge, state, cache, &hp_warm, &flows_base, &mut actions_lp_warm);
                        }

                        let profit_asca: f64 = (0..challenge.num_batteries)
                            .map(|b| eval_profit(challenge, state, cache, b, actions_asca[b]))
                            .sum();
                        let profit_lp: f64 = (0..challenge.num_batteries)
                            .map(|b| eval_profit(challenge, state, cache, b, lp_act[b]))
                            .sum();
                        let profit_lp_warm: f64 = (0..challenge.num_batteries)
                            .map(|b| eval_profit(challenge, state, cache, b, actions_lp_warm[b]))
                            .sum();

                        if profit_lp_warm >= profit_asca && profit_lp_warm >= profit_lp {
                            actions = actions_lp_warm;
                        } else if profit_lp >= profit_asca {
                            actions = lp_act;
                        }
                    }
                }
                actions
            };

            if hp.use_pce_affine_recourse && !cache.pce_x_bar.is_empty() {
                let t = state.time_step;
                let num_b = challenge.num_batteries;
                let mut pce_acts = vec![0.0_f64; num_b];
                for b in 0..num_b {
                    let node = cache.batt_nodes.get(b).copied().unwrap_or(0);
                    let rt = if node < state.rt_prices.len() { state.rt_prices[node] } else { 0.0 };
                    let da = challenge.market.day_ahead_prices.get(t)
                        .and_then(|row| row.get(node).or_else(|| row.last()))
                        .copied().unwrap_or(0.0);
                    let xi = rt - da;
                    let x_bar = cache.pce_x_bar.get(b).and_then(|v| v.get(t)).copied().unwrap_or(0.0);
                    let k = cache.pce_k.get(b).and_then(|v| v.get(t)).copied().unwrap_or(0.0);
                    let (u_lo, u_hi) = state.action_bounds.get(b).copied()
                        .unwrap_or((f64::NEG_INFINITY, f64::INFINITY));
                    pce_acts[b] = (x_bar + k * xi).clamp(u_lo, u_hi);
                }
                run_deflator(challenge, state, cache, hp, &flows_base, &mut pce_acts);
                let p_pce: f64 = (0..num_b).map(|b| eval_profit(challenge, state, cache, b, pce_acts[b])).sum();
                let p_cg: f64 = (0..num_b).map(|b| eval_profit(challenge, state, cache, b, actions[b])).sum();
                if p_pce > p_cg { actions = pce_acts; }
            }

            for group in &cache.soc_balance_groups {
                if let Some(balanced) = balanced_node_actions(challenge, state, group, &actions) {
                    for (&b, &u) in group.iter().zip(balanced.iter()) {
                        actions[b] = u;
                    }
                }
            }

            run_deflator(challenge, state, cache, hp, &flows_base, &mut actions);
            post_deflator_refine(challenge, state, cache, hp, &flows_base, &mut actions);
            improve_next_step(challenge, state, cache, hp, &flows_base, &mut actions);
            if hp.rough_window > 0 && hp.rough_strength > 0.0 {
                improve_short_window(challenge, state, cache, hp, &flows_base, &mut actions);
            }
            Ok(actions)
        })
    }

    fn soc_water_level(terms: &[(f64, f64, f64)], target: f64) -> Option<f64> {
        if !target.is_finite() || target <= 0.0 {
            return None;
        }
        let mut events: Vec<(f64, f64)> = Vec::with_capacity(2 * terms.len());
        let mut capacity = 0.0_f64;
        for &(start, rate, limit) in terms {
            if !start.is_finite() || !rate.is_finite() || rate <= 0.0
                || !limit.is_finite() || limit < 0.0
            {
                return None;
            }
            let end = start + limit / rate;
            if !end.is_finite() || end < start {
                return None;
            }
            if limit > 0.0 {
                events.push((start, rate));
                events.push((end, -rate));
            }
            capacity += limit;
        }
        if !capacity.is_finite() || target > capacity {
            return None;
        }
        events.stable_order_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        let mut level = events.first()?.0;
        let mut quantity = 0.0_f64;
        let mut slope = 0.0_f64;
        for &(boundary, change) in &events {
            let next = quantity + slope * (boundary - level);
            if !next.is_finite() {
                return None;
            }
            if slope > 0.0 && target <= next {
                return Some((level + (target - quantity) / slope).clamp(level, boundary));
            }
            quantity = next;
            level = boundary;
            slope = (slope + change).max(0.0);
        }
        let tolerance = 64.0 * f64::EPSILON * (1.0 + target);
        if (target - quantity).abs() <= tolerance { Some(level) } else { None }
    }

    #[inline]
    fn seg_slope(segs: &[(f64, f64)], x: f64) -> f64 {
        let mut acc = 0.0_f64;
        let mut it = segs.chunks_exact(4);
        for c in &mut it {
            let a0 = acc + c[0].1;
            let a1 = a0 + c[1].1;
            let a2 = a1 + c[2].1;
            let a3 = a2 + c[3].1;
            if (x <= a0) | (x <= a1) | (x <= a2) | (x <= a3) {
                let s = super::super::wide::sel(x <= a2, c[2].0, c[3].0);
                let s = super::super::wide::sel(x <= a1, c[1].0, s);
                return super::super::wide::sel(x <= a0, c[0].0, s);
            }
            acc = a3;
        }
        for &(s, l) in it.remainder() {
            acc += l;
            if x <= acc {
                return s;
            }
        }
        segs.last().map(|z| z.0).unwrap_or(0.0)
    }

    fn pwl_plan(bat: &Battery, ptilde: &[f64], soc0: f64, out: &mut [f64]) {
        let dt = 0.25_f64;
        let ktx = 0.25_f64;
        let num_t = ptilde.len();
        if num_t == 0 {
            return;
        }
        let e_min = bat.soc_min_mwh;
        let e_max = bat.soc_max_mwh;
        let span = (e_max - e_min).max(1e-12);
        let etac = bat.efficiency_charge.max(1e-9);
        let etad = bat.efficiency_discharge.max(1e-9);
        let add_max = etac * bat.power_charge_mw * dt;
        let rem_max = bat.power_discharge_mw * dt / etad;

        let mut buf: Vec<(f64, f64)> = Vec::with_capacity((num_t + 1) * 32);
        let mut range: Vec<(usize, usize)> = vec![(0, 0); num_t + 1];
        buf.push((0.0, span));
        range[num_t] = (0, 1);

        let mut cur: Vec<(f64, f64)> = vec![(0.0, span)];
        let mut cur_lo = 0usize;
        let mut cur_hi = 1usize;
        let mut merged: Vec<(f64, f64)> = Vec::with_capacity(2 * num_t + 8);
        for t in (0..num_t).rev() {
            let lam = ptilde[t];
            let p_sell = (lam - ktx) * etad;
            let p_buy = (lam + ktx) / etac;
            let (hi_s, hi_l, lo_s, lo_l) = if p_buy >= p_sell {
                (p_buy, add_max, p_sell, rem_max)
            } else {
                (p_sell, rem_max, p_buy, add_max)
            };
            merged.clear();
            let src = &cur[cur_lo..cur_hi];
            let p_hi = src.partition_point(|&(sl, _)| sl >= hi_s);
            let p_lo = p_hi + src[p_hi..].partition_point(|&(sl, _)| sl >= lo_s);
            merged.extend_from_slice(&src[..p_hi]);
            merged.push((hi_s, hi_l));
            merged.extend_from_slice(&src[p_hi..p_lo]);
            merged.push((lo_s, lo_l));
            merged.extend_from_slice(&src[p_lo..]);
            let mut left = add_max;
            let mut i0 = 0usize;
            while left > 1e-15 && i0 < merged.len() {
                let l = merged[i0].1;
                if l <= left + 1e-15 {
                    left -= l;
                    i0 += 1;
                } else {
                    merged[i0].1 = l - left;
                    left = 0.0;
                }
            }
            let mut right = rem_max;
            let mut i1 = merged.len();
            while right > 1e-15 && i1 > i0 {
                let l = merged[i1 - 1].1;
                if l <= right + 1e-15 {
                    right -= l;
                    i1 -= 1;
                } else {
                    merged[i1 - 1].1 = l - right;
                    right = 0.0;
                }
            }
            let st = buf.len();
            buf.extend_from_slice(&merged[i0..i1]);
            range[t] = (st, buf.len());
            let swap_tmp = cur;
            cur = merged;
            merged = swap_tmp;
            cur_lo = i0;
            cur_hi = i1;
        }

        let mut soc = soc0.clamp(e_min, e_max);
        for t in 0..num_t {
            let (a, b) = range[t + 1];
            let w = seg_slope(&buf[a..b], soc - e_min);
            let lam = ptilde[t];
            let p_sell = (lam - ktx) * etad;
            let p_buy = (lam + ktx) / etac;
            let head = (e_max - soc).max(0.0);
            let avail = (soc - e_min).max(0.0);
            let u = if p_sell > w {
                bat.power_discharge_mw.min(avail * etad / dt).max(0.0)
            } else if p_buy < w {
                -(bat.power_charge_mw.min(head / (etac * dt)).max(0.0))
            } else {
                0.0
            };
            out[t] = u;
            soc = if u < 0.0 {
                (soc + etac * (-u) * dt).clamp(e_min, e_max)
            } else {
                (soc - u * dt / etad).clamp(e_min, e_max)
            };
        }
    }

    fn scaled_pwl_plan(
        bat: &Battery,
        representative: &[f64],
        capacity_ratio: f64,
        soc0: f64,
        out: &mut [f64],
    ) -> bool {
        if !capacity_ratio.is_finite() || capacity_ratio <= 0.0
            || !soc0.is_finite() || representative.len() != out.len()
        {
            return false;
        }
        let dt = 0.25_f64;
        let etac = bat.efficiency_charge.max(1e-9);
        let etad = bat.efficiency_discharge.max(1e-9);
        let mut soc = soc0.clamp(bat.soc_min_mwh, bat.soc_max_mwh);
        for (&source, action) in representative.iter().zip(out.iter_mut()) {
            let scaled = source * capacity_ratio;
            let head = (bat.soc_max_mwh - soc).max(0.0);
            let avail = (soc - bat.soc_min_mwh).max(0.0);
            let charge_limit = head / (etac * dt);
            let discharge_limit = avail * etad / dt;
            if !source.is_finite() || !scaled.is_finite()
                || !charge_limit.is_finite() || !discharge_limit.is_finite()
            {
                return false;
            }
            let u_min = -bat.power_charge_mw.min(charge_limit).max(0.0);
            let u_max = bat.power_discharge_mw.min(discharge_limit).max(0.0);
            let u = scaled.clamp(u_min, u_max);
            let next_soc = if u < 0.0 {
                soc + etac * (-u) * dt
            } else {
                soc - u * dt / etad
            };
            if !next_soc.is_finite() {
                return false;
            }
            *action = u;
            soc = next_soc.clamp(bat.soc_min_mwh, bat.soc_max_mwh);
        }
        true
    }

    #[inline(always)]
    fn sparse_acc_bt(mut acc: f64, ents: &[(usize, f64)], x: &[f64], stride: usize, off: usize) -> f64 {
        let mut it = ents.chunks_exact(4);
        for c in &mut it {
            for &(b, a) in c {
                debug_assert!(b * stride + off < x.len());
                let v = unsafe { *x.get_unchecked(b * stride + off) };
                let n = acc + a * v;
                acc = super::super::wide::sel(v != 0.0, n, acc);
            }
        }
        for &(b, a) in it.remainder() {
            debug_assert!(b * stride + off < x.len());
            let v = unsafe { *x.get_unchecked(b * stride + off) };
            let n = acc + a * v;
            acc = super::super::wide::sel(v != 0.0, n, acc);
        }
        acc
    }

    #[inline(always)]
    fn scatter_add_bt(x: &mut [f64], ents: &[(usize, f64)], stride: usize, off: usize, d: f64) {
        let mut it = ents.chunks_exact(4);
        for c in &mut it {
            for &(b, a) in c {
                debug_assert!(b * stride + off < x.len());
                unsafe { *x.get_unchecked_mut(b * stride + off) += a * d };
            }
        }
        for &(b, a) in it.remainder() {
            debug_assert!(b * stride + off < x.len());
            unsafe { *x.get_unchecked_mut(b * stride + off) += a * d };
        }
    }

    fn congestion_offsets(
        challenge: &Challenge,
        price_table: &[Vec<f64>],
        b_to_lines: &[Vec<(usize, f64)>],
        socs0: &[f64],
        hp: &TrackHp,
        t0: usize,
    ) -> Vec<Vec<f64>> {
        let num_t = challenge.num_steps;
        let num_b = challenge.num_batteries;
        let num_l = challenge.network.flow_limits.len();
        let mut offs = vec![vec![0.0_f64; num_b]; num_t];
        if hp.cong_iters == 0 || num_l == 0 || num_b == 0 || price_table.len() != num_t {
            return offs;
        }
        let batt_nodes: Vec<usize> = challenge.batteries.iter().map(|b| b.node).collect();
        let nodal: Vec<Vec<f64>> = (0..num_t)
            .map(|t| {
                (0..num_b)
                    .map(|b| {
                        let row = &price_table[t];
                        let node = batt_nodes[b];
                        if node < row.len() { row[node] } else { row[0] }
                    })
                    .collect()
            })
            .collect();
        let mut fexo = vec![0.0_f64; num_l * num_t];
        for t in 0..num_t {
            let f = challenge
                .network
                .compute_flows(&challenge.exogenous_injections[t]);
            fexo[t * num_l..(t + 1) * num_l].copy_from_slice(&f[..num_l]);
        }
        let lim = &challenge.network.flow_limits;
        let mut l_to_b: Vec<Vec<(usize, f64)>> = vec![Vec::new(); num_l];
        for b in 0..num_b {
            for &(l, a) in &b_to_lines[b] {
                if l < num_l {
                    l_to_b[l].push((b, a));
                }
            }
        }
        let mut swing = vec![0.0_f64; num_l];
        for b in 0..num_b {
            let bat = &challenge.batteries[b];
            let umax = bat.power_discharge_mw.max(bat.power_charge_mw).abs();
            for &(l, a) in &b_to_lines[b] {
                if l < num_l {
                    swing[l] += a.abs() * umax;
                }
            }
        }
        let mut act_off: Vec<usize> = Vec::with_capacity(num_t + 1);
        let mut act_lines: Vec<u32> = Vec::new();
        for t in 0..num_t {
            act_off.push(act_lines.len());
            for l in 0..num_l {
                if fexo[t * num_l + l].abs() + swing[l] > lim[l] {
                    act_lines.push(l as u32);
                }
            }
        }
        act_off.push(act_lines.len());

        let mut mup = vec![0.0_f64; num_l * num_t];
        let mut mun = vec![0.0_f64; num_l * num_t];
        let mut net = vec![0.0_f64; num_l * num_t];
        let avg_on = hp.cong_avg > 0;
        let it_first = if avg_on {
            (((1.0 - hp.cong_avg_frac) * hp.cong_iters as f64) as usize).min(hp.cong_iters.saturating_sub(1))
        } else { usize::MAX };
        let mut net_acc: Vec<f64> = if avg_on { vec![0.0_f64; num_l * num_t] } else { Vec::new() };
        let mut n_acc: usize = 0;
        let mut plan = vec![0.0_f64; num_b * num_t];
        let mut corr = vec![0.0_f64; num_b * num_t];
        let mut ptilde = vec![0.0_f64; num_t];
        let mut u = vec![0.0_f64; num_t];
        let mut flow = vec![0.0_f64; num_l];
        let mut pwl_representative: Vec<usize> = (0..num_b).collect();
        if num_b == 10 && num_t == 96 && t0 == 0
            && hp.plaw > 0 && hp.soc_levels == 71 && hp.cong_fc > 0
        {
            let mut representatives: Vec<usize> = Vec::new();
            for b in 0..num_b {
                let bat = &challenge.batteries[b];
                let cap = bat.capacity_mwh;
                let Some(&soc0) = socs0.get(b) else { continue; };
                if !cap.is_finite() || cap <= 0.0
                    || bat.power_charge_mw.to_bits() != (cap / 4.0).to_bits()
                    || bat.power_discharge_mw.to_bits() != (cap / 4.0).to_bits()
                    || bat.soc_min_mwh.to_bits() != (cap * 0.1).to_bits()
                    || bat.soc_max_mwh.to_bits() != (cap * 0.9).to_bits()
                    || bat.soc_initial_mwh.to_bits() != (cap * 0.5).to_bits()
                    || soc0.to_bits() != bat.soc_initial_mwh.to_bits()
                    || bat.soc_min_mwh >= bat.soc_max_mwh
                    || !bat.efficiency_charge.is_finite() || bat.efficiency_charge <= 0.0
                    || !bat.efficiency_discharge.is_finite() || bat.efficiency_discharge <= 0.0
                    || b_to_lines[b].iter().any(|&(l, a)| l >= num_l || !a.is_finite())
                {
                    continue;
                }
                for &r in &representatives {
                    let rep = &challenge.batteries[r];
                    if bat.node == rep.node
                        && bat.efficiency_charge.to_bits() == rep.efficiency_charge.to_bits()
                        && bat.efficiency_discharge.to_bits() == rep.efficiency_discharge.to_bits()
                        && b_to_lines[b].len() == b_to_lines[r].len()
                        && b_to_lines[b].iter().zip(b_to_lines[r].iter())
                            .all(|(&(l, a), &(rl, ra))| l == rl && a.to_bits() == ra.to_bits())
                    {
                        pwl_representative[b] = r;
                        break;
                    }
                }
                if pwl_representative[b] == b {
                    representatives.push(b);
                }
            }
        }
        for it in 0..hp.cong_iters {
            for v in corr.iter_mut() {
                *v = 0.0;
            }
            for t in t0..num_t {
                for &lu in &act_lines[act_off[t]..act_off[t + 1]] {
                    let l = lu as usize;
                    let d = net[t * num_l + l];
                    if d == 0.0 {
                        continue;
                    }
                    scatter_add_bt(&mut corr, &l_to_b[l], num_t, t, d);
                }
            }
            for b in 0..num_b {
                let representative = pwl_representative[b];
                let mut reuse = representative != b;
                for t in t0..num_t {
                    let correction = corr[b * num_t + t];
                    ptilde[t] = nodal[t][b] - correction;
                    if reuse {
                        reuse = ptilde[t].is_finite() && correction.is_finite()
                            && nodal[t][b].to_bits() == nodal[t][representative].to_bits()
                            && correction.to_bits() == corr[representative * num_t + t].to_bits();
                    }
                }
                let s0 = socs0.get(b).copied().unwrap_or(challenge.batteries[b].soc_initial_mwh);
                if reuse {
                    let ratio = challenge.batteries[b].capacity_mwh
                        / challenge.batteries[representative].capacity_mwh;
                    reuse = scaled_pwl_plan(
                        &challenge.batteries[b],
                        &plan[representative * num_t + t0..(representative + 1) * num_t],
                        ratio, s0, &mut u[t0..],
                    );
                }
                if !reuse {
                    pwl_plan(&challenge.batteries[b], &ptilde[t0..], s0, &mut u[t0..]);
                }
                plan[b * num_t + t0..(b + 1) * num_t].copy_from_slice(&u[t0..]);
            }
            let step = hp.cong_alpha / (1.0 + hp.cong_decay * it as f64);
            for t in t0..num_t {
                let a0 = act_off[t];
                let a1 = act_off[t + 1];
                if a0 == a1 {
                    continue;
                }
                for &lu in &act_lines[a0..a1] {
                    let l = lu as usize;
                    flow[l] = sparse_acc_bt(fexo[t * num_l + l], &l_to_b[l], &plan, num_t, t);
                }
                for &lu in &act_lines[a0..a1] {
                    let l = lu as usize;
                    let k = t * num_l + l;
                    let up = flow[l] - lim[l];
                    let dn = -flow[l] - lim[l];
                    mup[k] = (mup[k] + step * up).max(0.0);
                    mun[k] = (mun[k] + step * dn).max(0.0);
                    net[k] = mup[k] - mun[k];
                }
            }
            if avg_on && it >= it_first {
                for t in t0..num_t {
                    for &lu in &act_lines[act_off[t]..act_off[t + 1]] {
                        let k = t * num_l + lu as usize;
                        net_acc[k] += net[k];
                    }
                }
                n_acc += 1;
            }
        }
        if avg_on && n_acc > 0 {
            let inv = 1.0 / n_acc as f64;
            for t in t0..num_t {
                for &lu in &act_lines[act_off[t]..act_off[t + 1]] {
                    let k = t * num_l + lu as usize;
                    net[k] = net_acc[k] * inv;
                }
            }
        }
        for v in corr.iter_mut() {
            *v = 0.0;
        }
        for t in t0..num_t {
            for &lu in &act_lines[act_off[t]..act_off[t + 1]] {
                let l = lu as usize;
                let d = net[t * num_l + l];
                if d == 0.0 {
                    continue;
                }
                scatter_add_bt(&mut corr, &l_to_b[l], num_t, t, d);
            }
        }
        for b in 0..num_b {
            for t in t0..num_t {
                offs[t][b] = corr[b * num_t + t] * hp.cong_scale;
            }
        }
        offs
    }

    fn build_soc_balance_groups(challenge: &Challenge, hp: &TrackHp) -> Vec<Vec<usize>> {
        if challenge.num_batteries != 10 || challenge.num_steps != 96
            || challenge.batteries.len() != challenge.num_batteries
            || hp.plaw == 0 || hp.soc_levels != 71
            || !hp.use_cg || hp.cg_iters != 1
            || hp.use_lp_dual_warmstart || hp.use_lp_basis_warmstart
            || hp.use_soc_ref_track
        {
            return Vec::new();
        }
        let mut groups: Vec<Vec<usize>> = Vec::new();
        for (b, bat) in challenge.batteries.iter().enumerate() {
            let cap = bat.capacity_mwh;
            if !cap.is_finite() || cap <= 0.0
                || bat.node >= challenge.network.num_nodes
                || bat.power_charge_mw.to_bits() != (cap / 4.0).to_bits()
                || bat.power_discharge_mw.to_bits() != (cap / 4.0).to_bits()
                || bat.soc_min_mwh.to_bits() != (cap * 0.1).to_bits()
                || bat.soc_max_mwh.to_bits() != (cap * 0.9).to_bits()
                || bat.soc_initial_mwh.to_bits() != (cap * 0.5).to_bits()
                || bat.soc_min_mwh >= bat.soc_max_mwh
                || !bat.efficiency_charge.is_finite() || bat.efficiency_charge <= 0.0
                || !bat.efficiency_discharge.is_finite() || bat.efficiency_discharge <= 0.0
            {
                continue;
            }
            let existing = groups.iter().position(|group| {
                let rep = &challenge.batteries[group[0]];
                bat.node == rep.node
                    && bat.efficiency_charge.to_bits() == rep.efficiency_charge.to_bits()
                    && bat.efficiency_discharge.to_bits() == rep.efficiency_discharge.to_bits()
            });
            if let Some(i) = existing {
                groups[i].push(b);
            } else {
                groups.push(vec![b]);
            }
        }
        groups.retain(|group| group.len() > 1);
        groups
    }

    fn build_cache(challenge: &Challenge, state: &State, hp: &TrackHp) -> VoltCache {
        let num_b = challenge.num_batteries;
        let num_l = challenge.network.flow_limits.len();
        let num_t = challenge.num_steps;

        let price_table: Option<Vec<Vec<f64>>> = None;
        let use_expanded = price_table
            .as_ref()
            .map(|p| p.len() == num_t)
            .unwrap_or(false);

        let zero_action = vec![0.0_f64; num_b];
        let inj_base = challenge.compute_total_injections(state, &zero_action);
        let flows0 = challenge.network.compute_flows(&inj_base);

        let batt_nodes: Vec<usize> = challenge.batteries.iter().map(|b| b.node).collect();
        let soc_balance_groups = build_soc_balance_groups(challenge, hp);
        let mut ptdf_sparse: Vec<Vec<(usize, f64)>> = vec![Vec::new(); num_l];
        let mut b_to_lines: Vec<Vec<(usize, f64)>> = vec![Vec::new(); num_b];
        let mut dummy = zero_action.clone();
        for b in 0..num_b {
            dummy[b] = 1.0;
            let inj1 = challenge.compute_total_injections(state, &dummy);
            let flows1 = challenge.network.compute_flows(&inj1);
            for l in 0..num_l {
                let impact = flows1[l] - flows0[l];
                if impact.abs() > 1e-8 {
                    ptdf_sparse[l].push((b, impact));
                    b_to_lines[b].push((l, impact));
                }
            }
            dummy[b] = 0.0;
        }

        let plaw_on = hp.plaw > 0;
        let need_q = plaw_on || hp.cong_fc > 0 || hp.recourse_paths > 0 || hp.rough_window > 0;
        let mut q_node: Vec<Vec<f64>> = Vec::new();
        let mut p_line_t: Vec<Vec<f64>> = Vec::new();
        let mut q_bt: Vec<Vec<f64>> = Vec::new();
        if need_q {
            let tau = challenge.network.congestion_threshold.max(1e-9);
            let num_n = challenge.network.num_nodes;
            q_node = vec![vec![0.0_f64; num_n]; num_t];
            q_bt = vec![vec![0.0_f64; num_b]; num_t];
            let mut p_line = vec![0.0_f64; num_l];
            p_line_t = vec![Vec::new(); num_t];
            for t in 1..num_t {
                let f = challenge.network.compute_flows(&challenge.exogenous_injections[t - 1]);
                for l in 0..num_l {
                    let lim = challenge.network.flow_limits[l];
                    p_line[l] = if lim > 1e-9 {
                        let r = f[l].abs() / (tau * lim);
                        let r2 = r * r;
                        let r4 = r2 * r2;
                        (r4 * r4 * r2).min(1.0)
                    } else { 0.0 };
                }
                if hp.lmp_exact > 0 { p_line_t[t] = p_line.clone(); }
                for i in 0..num_n {
                    let mut keep = 1.0_f64;
                    if i < challenge.network.node_incident_lines.len() {
                        for &l in &challenge.network.node_incident_lines[i] {
                            if l < num_l { keep *= 1.0 - p_line[l]; }
                        }
                    }
                    q_node[t][i] = 1.0 - keep;
                }
                for b in 0..num_b {
                    let node = batt_nodes[b];
                    q_bt[t][b] = q_node[t].get(node).copied().unwrap_or(0.0);
                }
            }
        }

        let fc_table: Vec<Vec<f64>> = if hp.cong_fc > 0 && !q_node.is_empty() {
            let rho = challenge.market.params.jump_probability.clamp(0.0, 1.0);
            let alpha = challenge.market.params.tail_index.max(1.05);
            let mj = 1.0 + rho * alpha / (alpha - 1.0);
            (0..num_t)
                .map(|t| {
                    let row = &challenge.market.day_ahead_prices[t];
                    (0..row.len())
                        .map(|i| row[i] * mj + 20.0 * 0.398942280401 * q_node[t].get(i).copied().unwrap_or(0.0))
                        .collect()
                })
                .collect()
        } else { Vec::new() };

        let mut avail_bt: Vec<Vec<f64>> = Vec::new();
        if hp.net_dr > 0 && num_l > 0 {
            let umax_b: Vec<f64> = (0..num_b)
                .map(|b| challenge.batteries[b].power_discharge_mw.max(challenge.batteries[b].power_charge_mw).abs())
                .collect();
            let mut load = vec![0.0_f64; num_l];
            if hp.net_dr >= 2 {
                for b in 0..num_b {
                    for &(l, a) in &b_to_lines[b] {
                        if l < num_l { load[l] += a.abs() * umax_b[b]; }
                    }
                }
            }
            avail_bt = vec![vec![0.0_f64; num_b]; num_t];
            for t in 0..num_t {
                let f = challenge.network.compute_flows(&challenge.exogenous_injections[t]);
                for b in 0..num_b {
                    let mut cap = umax_b[b];
                    for &(l, a) in &b_to_lines[b] {
                        if l >= num_l { continue; }
                        let aa = a.abs();
                        if aa < 1e-9 { continue; }
                        let head = (challenge.network.flow_limits[l] - f[l].abs()).max(0.0);
                        let share = if hp.net_dr >= 2 && load[l] > 1e-9 {
                            (aa * umax_b[b]) / load[l]
                        } else { 1.0 };
                        let lim_b = head * share / aa;
                        if lim_b < cap { cap = lim_b; }
                    }
                    avail_bt[t][b] = (cap * hp.net_dr_scale).max(0.0);
                }
            }
        }

        let cong_off: Vec<Vec<f64>> = match price_table.as_ref() {
            Some(pt) if use_expanded => {
                congestion_offsets(challenge, pt, &b_to_lines, &state.socs, hp, state.time_step)
            }
            _ if fc_table.len() == num_t => {
                congestion_offsets(challenge, &fc_table, &b_to_lines, &state.socs, hp, state.time_step)
            }
            _ => vec![vec![0.0_f64; num_b]; num_t],
        };

        let mut expected_premiums = vec![vec![0.0_f64; num_b]; num_t];
        if !use_expanded && hp.anticipate_lmp && num_l > 0 {
            let base_premium = 20.0 * hp.lmp_premium_scale;
            let cap_scale: Vec<f64> = if hp.het_lmp_alpha != 0.0 && num_b > 1 {
                let caps: Vec<f64> = (0..num_b).map(|b| challenge.batteries[b].capacity_mwh.max(1e-9)).collect();
                let mean_cap = caps.iter().sum::<f64>() / num_b as f64;
                caps.iter().map(|&c| 1.0 + hp.het_lmp_alpha * (c / mean_cap - 1.0)).collect()
            } else {
                vec![1.0_f64; num_b]
            };
            for t in 0..num_t {
                let f_exo = challenge.network.compute_flows(&challenge.exogenous_injections[t]);
                let pl_exact: &[f64] = if hp.lmp_exact > 0 && t < p_line_t.len() { &p_line_t[t] } else { &[] };
                for l in 0..num_l {
                    let limit = challenge.network.flow_limits[l];
                    if limit <= 1e-6 { continue; }
                    let ratio = f_exo[l].abs() / limit;
                    let exact_p = if l < pl_exact.len() { pl_exact[l] } else { 0.0 };
                    if (hp.lmp_exact > 0 && exact_p > 1e-9) || (hp.lmp_exact == 0 && ratio > hp.lmp_threshold) {
                        let proba = if hp.lmp_exact > 0 {
                            exact_p
                        } else {
                            ((ratio - hp.lmp_threshold) / (1.0 - hp.lmp_threshold).max(1e-6)).clamp(0.0, 1.0)
                        };
                        let premium = base_premium * proba;
                        let sign_f = f_exo[l].signum();
                        for &(b, impact) in &ptdf_sparse[l] {
                            if impact.abs() > 1e-6 {
                                let nodal_shift = -impact * sign_f * premium * cap_scale[b];
                                expected_premiums[t][b] += nodal_shift;
                            }
                        }
                    }
                }
            }
        }

        let k_eff = if use_expanded {
            num_t
        } else if hp.k_clusters == 0 || hp.k_clusters >= num_t {
            num_t
        } else {
            hp.k_clusters
        };
        let cluster_map: Vec<usize> = {
            let mut map = vec![0usize; num_t + 1];
            if k_eff == num_t {
                for t in 0..=num_t { map[t] = t; }
            } else {
                for t in 0..num_t { map[t] = (t * k_eff / num_t).min(k_eff - 1); }
                map[num_t] = k_eff;
            }
            map
        };
        let k_actual = if k_eff == num_t { num_t } else { k_eff };

        let mut cluster_offset = if hp.public_price_atoms > 0 {
            vec![vec![0.0; num_b]; k_actual]
        } else {
            Vec::new()
        };
        let mut cluster_cong = vec![vec![0.0_f64; num_b]; k_actual];
        let mut cluster_avail = vec![vec![0.0_f64; num_b]; k_actual];
        let (cluster_da_prices, cluster_premiums): (Vec<Vec<f64>>, Vec<Vec<f64>>) = {
            let mut cda = vec![vec![0.0_f64; k_actual]; num_b];
            let mut cprem = vec![vec![0.0_f64; num_b]; k_actual];
            let mut counts = vec![0usize; k_actual];
            for t in 0..num_t {
                let ck = cluster_map[t].min(k_actual.saturating_sub(1));
                counts[ck] += 1;
                for b in 0..num_b {
                    let node = batt_nodes[b];
                    let p = if use_expanded {
                        let row = &price_table.as_ref().unwrap()[t];
                        if node < row.len() { row[node] } else { row[0] }
                    } else if node < challenge.market.day_ahead_prices[t].len() {
                        challenge.market.day_ahead_prices[t][node]
                    } else {
                        challenge.market.day_ahead_prices[t][0]
                    };
                    let p = p - cong_off[t][b];
                    cda[b][ck] += p;
                    if !cluster_offset.is_empty() {
                        cluster_offset[ck][b] += cong_off[t][b];
                    }
                    cprem[ck][b] += expected_premiums[t][b];
                    if plaw_on { cluster_cong[ck][b] += q_bt[t][b]; }
                    if !avail_bt.is_empty() { cluster_avail[ck][b] += avail_bt[t][b]; }
                }
            }
            for ck in 0..k_actual {
                let n = counts[ck].max(1) as f64;
                for b in 0..num_b {
                    cda[b][ck] /= n; cprem[ck][b] /= n; cluster_cong[ck][b] /= n;
                    cluster_avail[ck][b] /= n;
                    if !cluster_offset.is_empty() {
                        cluster_offset[ck][b] /= n;
                    }
                }
            }
            (cda, cprem)
        };

        const HN3_V: [f64; 3] = [0.212220, 0.684060, 1.497360];
        const HN3_W: [f64; 3] = [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0];
        const HN4_V: [f64; 4] = [0.324660, 0.895976, 1.322400, 1.970080];
        const HN4_W: [f64; 4] = [0.500, 0.250, 0.125, 0.125];
        let jstr: Vec<(f64, f64)> = if plaw_on {
            let alpha = challenge.market.params.tail_index.max(1.05);
            let e = 1.0 - 1.0 / alpha;
            let c = alpha / (alpha - 1.0);
            let edges: &[f64] = if hp.plaw_jk >= 4 {
                &[0.0, 0.015625, 0.0625, 0.25, 1.0]
            } else if hp.plaw_jk == 3 {
                &[0.0, 0.0625, 0.25, 1.0]
            } else if hp.plaw_jk == 2 {
                &[0.0, 0.25, 1.0]
            } else {
                &[0.0, 1.0]
            };
            (1..edges.len())
                .map(|k| {
                    let (v1, v2) = (edges[k - 1], edges[k]);
                    let w = v2 - v1;
                    (c * (v2.powf(e) - v1.powf(e)) / w, w)
                })
                .collect()
        } else { Vec::new() };
        let gamma_price = 20.0_f64;

        let soc_levels = hp.soc_levels;
        let strided_bellman = num_b == 10
            && num_t == 96
            && plaw_on
            && !use_expanded
            && soc_levels == 71;
        let capture_pilot = hp.pilot_feedback > 0 && hp.pilot_blend > 0.0
            && hp.pilot_power > 0.0 && strided_bellman && k_actual == num_t
            && state.time_step == 0 && hp.vdisc == 1.0 && !hp.use_dfl_select
            && !hp.use_soc_ref_track && !hp.use_lp_dual_warmstart && !hp.use_lp_basis_warmstart;
        let mut pilot_atoms = if capture_pilot {
            vec![vec![Vec::new(); k_actual]; num_b]
        } else {
            Vec::new()
        };
        let dt = 0.25_f64;
        let mut dp = vec![vec![vec![0.0_f64; soc_levels]; k_actual + 1]; num_b];

        const GH5_Z: [f64; 5] = [0.0, 0.9586, -0.9586, 2.0202, -2.0202];
        const GH5_W: [f64; 5] = [0.5333, 0.2221, 0.2221, 0.0113, 0.0113];
        let use_sdp_eff = hp.use_sdp && !use_expanded;
        let sdp_sigma_eff = if use_sdp_eff {
            let sigma = challenge.market.params.volatility;
            let rho_j = challenge.market.params.jump_probability;
            let alpha_j = challenge.market.params.tail_index;
            let jump_var = if alpha_j > 2.0 { rho_j * alpha_j / (alpha_j - 2.0) } else { rho_j * 4.0 };
            (sigma * sigma + jump_var).sqrt() * hp.sdp_sigma_scale
        } else { 0.0 };

        let c_rate_scale: Vec<f64> = if use_sdp_eff && hp.het_crate_alpha != 0.0 && num_b > 1 {
            let crates: Vec<f64> = (0..num_b).map(|b| {
                let bat = &challenge.batteries[b];
                let mean_pwr = ((bat.power_charge_mw + bat.power_discharge_mw) / 2.0).max(1e-9);
                bat.capacity_mwh.max(1e-9) / mean_pwr
            }).collect();
            let mean_cr = crates.iter().sum::<f64>() / num_b as f64;
            crates.iter().map(|&cr| (cr / mean_cr).powf(hp.het_crate_alpha)).collect()
        } else {
            vec![1.0_f64; num_b]
        };

        let mean_da_price: Vec<f64> = if (use_sdp_eff && hp.sdp_sigma_het_alpha != 0.0) || hp.use_soc_ref_track {
            (0..num_b).map(|b| {
                let node = batt_nodes[b];
                let sum: f64 = (0..num_t).map(|t| {
                    if use_expanded {
                        let row = &price_table.as_ref().unwrap()[t];
                        if node < row.len() { row[node] } else { row[0] }
                    } else if node < challenge.market.day_ahead_prices[t].len() {
                        challenge.market.day_ahead_prices[t][node]
                    } else {
                        challenge.market.day_ahead_prices[t][0]
                    }
                }).sum();
                (sum / num_t as f64).max(1e-9)
            }).collect()
        } else {
            vec![1.0; num_b]
        };

        let mut lvl: Vec<DpLevel> = Vec::with_capacity(soc_levels);
        for b in 0..num_b {
            let bat = &challenge.batteries[b];
            let soc_span = (bat.soc_max_mwh - bat.soc_min_mwh).max(1e-9);
            let deg_coeff = (dt / bat.capacity_mwh.max(1e-9)).powi(2);
            let mean_p = mean_da_price[b];

            if use_expanded && !use_sdp_eff {
                lvl.clear();
                for i in 0..soc_levels {
                    let soc = bat.soc_min_mwh + soc_span * (i as f64) / ((soc_levels - 1) as f64);
                    let charge_soc_limit = if bat.efficiency_charge > 0.0 {
                        (bat.soc_max_mwh - soc) / (bat.efficiency_charge * dt)
                    } else { 0.0 };
                    let discharge_soc_limit = if bat.efficiency_discharge > 0.0 {
                        (soc - bat.soc_min_mwh) * bat.efficiency_discharge / dt
                    } else { 0.0 };
                    let max_pwr_c = bat.power_charge_mw * hp.network_derating;
                    let max_pwr_d = bat.power_discharge_mw * hp.network_derating;
                    let u_min = -(max_pwr_c.min(charge_soc_limit.max(0.0)));
                    let u_max = (max_pwr_d.min(discharge_soc_limit.max(0.0))).max(u_min);
                    lvl.push(dp_level(bat, soc, u_min, u_max, soc_levels, soc_span));
                }
                for ck in (0..k_actual).rev() {
                    let p_da = cluster_da_prices[b][ck];
                    let extra = cluster_premiums[ck][b];
                    let p = (p_da + extra).max(1e-6);
                    let (v_next_slice, dp_row) = {
                        let (lo, hi) = dp[b].split_at_mut(ck + 1);
                        (&hi[0], &mut lo[ck])
                    };
                    for i in 0..soc_levels {
                        dp_row[i] = dp_analytic_max_pre(
                            bat, p, &lvl[i], v_next_slice, soc_levels, soc_span, deg_coeff,
                        );
                    }
                }
                continue;
            }

            for ck in (0..k_actual).rev() {
                let p_da = cluster_da_prices[b][ck];
                let extra = cluster_premiums[ck][b];

                let mut atoms: Vec<(f64, f64)> = Vec::new();
                if plaw_on && hp.public_price_atoms > 0 {
                    let shadow = cluster_offset[ck][b];
                    atoms = market_price_atoms(
                        challenge, hp, p_da + shadow, shadow, cluster_cong[ck][b], &jstr,
                    );
                } else if plaw_on {
                    let rho = challenge.market.params.jump_probability.clamp(0.0, 1.0);
                    let sigma = challenge.market.params.volatility * hp.plaw_sigma;
                    let pc = (cluster_cong[ck][b] * hp.plaw_cong).clamp(0.0, 1.0);
                    let (hn_v, hn_w): (&[f64], &[f64]) = if hp.plaw_ck >= 4 {
                        (&HN4_V, &HN4_W)
                    } else { (&HN3_V, &HN3_W) };
                    let w_main = (1.0 - rho) * (1.0 - 0.5 * pc);
                    const GH3_Z: [f64; 3] = [0.0, 1.7320508075688772, -1.7320508075688772];
                    const GH3_W: [f64; 3] = [2.0 / 3.0, 1.0 / 6.0, 1.0 / 6.0];
                    let (main_z, main_w): (&[f64], &[f64]) = if num_b == 10 && num_t == 96 {
                        (&GH3_Z, &GH3_W)
                    } else {
                        (&GH5_Z, &GH5_W)
                    };
                    for k in 0..main_z.len() {
                        atoms.push((
                            (p_da * (1.0 + sigma * main_z[k]) + extra).max(1e-6),
                            w_main * main_w[k],
                        ));
                    }
                    let w_cong = (1.0 - rho) * 0.5 * pc;
                    if w_cong > 0.0 {
                        for j in 0..hn_v.len() {
                            atoms.push((
                                (p_da + gamma_price * hn_v[j] + extra).max(1e-6),
                                w_cong * hn_w[j],
                            ));
                        }
                    }
                    let w_jump = rho * (1.0 - 0.5 * pc);
                    if w_jump > 0.0 {
                        for &(xv, xw) in jstr.iter() {
                            atoms.push((
                                (p_da * (1.0 + hp.plaw_jump * xv) + extra).max(1e-6),
                                w_jump * xw,
                            ));
                        }
                    }
                    let w_both = rho * 0.5 * pc;
                    if w_both > 0.0 {
                        let ex: f64 = jstr.iter().map(|&(v, w)| v * w).sum();
                        let em: f64 = hn_v.iter().zip(hn_w.iter()).map(|(v, w)| v * w).sum();
                        atoms.push((
                            (p_da * (1.0 + hp.plaw_jump * ex) + gamma_price * em + extra).max(1e-6),
                            w_both,
                        ));
                    }
                }

                let (dp_rows, future_rows) = dp[b].split_at_mut(ck + 1);
                let dp_row = &mut dp_rows[ck];
                let v_next_slice_raw = &future_rows[0];
                let backup = |i: usize| -> f64 {
                    let soc = bat.soc_min_mwh + soc_span * (i as f64) / ((soc_levels - 1) as f64);

                    let charge_soc_limit = if bat.efficiency_charge > 0.0 {
                        (bat.soc_max_mwh - soc) / (bat.efficiency_charge * dt)
                    } else { 0.0 };
                    let discharge_soc_limit = if bat.efficiency_discharge > 0.0 {
                        (soc - bat.soc_min_mwh) * bat.efficiency_discharge / dt
                    } else { 0.0 };

                    let mut max_pwr_c = bat.power_charge_mw * hp.network_derating;
                    let mut max_pwr_d = bat.power_discharge_mw * hp.network_derating;
                    if !avail_bt.is_empty() {
                        let av = cluster_avail[ck][b];
                        if av < max_pwr_c { max_pwr_c = av; }
                        if av < max_pwr_d { max_pwr_d = av; }
                    }

                    let u_min = -(max_pwr_c.min(charge_soc_limit.max(0.0)));
                    let u_max = (max_pwr_d.min(discharge_soc_limit.max(0.0))).max(u_min);

                    let v_disc_buf: Vec<f64> = if hp.vdisc != 1.0 {
                        v_next_slice_raw.iter().map(|x| x * hp.vdisc).collect()
                    } else { Vec::new() };
                    let v_next_slice: &[f64] = if hp.vdisc != 1.0 { &v_disc_buf } else { v_next_slice_raw };

                    let max_val = if plaw_on {
                        let mut val_sum = 0.0_f64;
                        if (soc_levels >= 2) & (v_next_slice.len() >= soc_levels) & (bat.soc_min_mwh <= bat.soc_max_mwh) {
                            val_sum = if num_b == 10 && num_t == 96 {
                                if hp.partial_levels > 1 {
                                    dp_atoms_partial(
                                        bat, &atoms, soc, u_min, u_max, v_next_slice, soc_span,
                                        deg_coeff, hp.partial_levels,
                                    )
                                } else {
                                    dp_atoms_three_actions(bat, &atoms, soc, u_min, u_max, &v_next_slice[..soc_levels], soc_span, deg_coeff)
                                }
                            } else {
                                dp_atoms_fast(bat, &atoms, soc, u_min, u_max, &v_next_slice[..soc_levels], soc_span, deg_coeff)
                            };
                        } else {
                            for &(p, w) in atoms.iter() {
                                val_sum += w * dp_analytic_max(bat, p, p, soc, u_min, u_max, v_next_slice, soc_levels, soc_span, deg_coeff);
                            }
                        }
                        val_sum
                    } else if use_sdp_eff {
                        let sigma_t = if hp.sdp_sigma_het_alpha != 0.0 {
                            sdp_sigma_eff * (p_da / mean_p.max(1e-9)).powf(hp.sdp_sigma_het_alpha) * c_rate_scale[b]
                        } else {
                            sdp_sigma_eff * c_rate_scale[b]
                        };
                        let mut val_sum = 0.0_f64;
                        for k in 0..5 {
                            let p = (p_da * (1.0 + sigma_t * GH5_Z[k]) + extra).max(1e-6);
                            val_sum += GH5_W[k] * dp_analytic_max(bat, p, p, soc, u_min, u_max, v_next_slice, soc_levels, soc_span, deg_coeff);
                        }
                        val_sum
                    } else if use_expanded {
                        let p = (p_da + extra).max(1e-6);
                        dp_analytic_max(bat, p, p, soc, u_min, u_max, v_next_slice, soc_levels, soc_span, deg_coeff)
                    } else {
                        let p_sell = p_da * (1.0 + hp.jump_premium) + extra;
                        let p_buy = p_da + extra;
                        dp_analytic_max(bat, p_buy, p_sell, soc, u_min, u_max, v_next_slice, soc_levels, soc_span, deg_coeff)
                    };
                    max_val
                };

                for i in 0..soc_levels {
                    if strided_bellman && i % 2 == 1 && i != 35 {
                        continue;
                    }
                    dp_row[i] = backup(i);
                }

                if strided_bellman {
                    let mut row_finite = dp_row.iter().enumerate()
                        .all(|(i, &v)| (i % 2 == 1 && i != 35) || v.is_finite());
                    if row_finite {
                        for i in (1..(soc_levels - 1)).step_by(2) {
                            if i == 35 {
                                continue;
                            }
                            let value = 0.5 * dp_row[i - 1] + 0.5 * dp_row[i + 1];
                            dp_row[i] = value;
                            row_finite &= value.is_finite();
                        }
                    }
                    if !row_finite {
                        for i in (1..(soc_levels - 1)).step_by(2) {
                            if i != 35 {
                                dp_row[i] = backup(i);
                            }
                        }
                    }
                }
                if capture_pilot {
                    pilot_atoms[b][ck] = atoms;
                }
            }
        }

        let mut soc_ref = vec![vec![0.0_f64; k_actual + 1]; num_b];
        for b in 0..num_b {
            let bat = &challenge.batteries[b];
            let soc_span = (bat.soc_max_mwh - bat.soc_min_mwh).max(1e-9);
            for ck in 0..=k_actual {
                let best_k = dp[b][ck].iter().enumerate()
                    .max_by(|(_, a), (_, bb)| a.partial_cmp(bb).unwrap_or(std::cmp::Ordering::Equal))
                    .map(|(i, _)| i)
                    .unwrap_or(soc_levels / 2);
                soc_ref[b][ck] = bat.soc_min_mwh + soc_span * (best_k as f64) / ((soc_levels - 1) as f64);
            }
        }

        let soc_ref_traj: Vec<Vec<f64>> = if hp.use_soc_ref_track {
            let mut traj = vec![vec![0.0_f64; num_t + 1]; num_b];
            for b in 0..num_b {
                let bat = &challenge.batteries[b];
                let soc_span_b = (bat.soc_max_mwh - bat.soc_min_mwh).max(1e-9);
                let deg_coeff_b = (dt / bat.capacity_mwh.max(1e-9)).powi(2);
                let node = batt_nodes[b];
                let soc_init_b = if b < state.socs.len() { state.socs[b] } else { bat.soc_min_mwh };
                let gh_k_start = if hp.soc_ref_gh_extreme { 3 } else { 0 };
                let gh_k_end   = if hp.soc_ref_gh_extreme { 4 } else { 5 };
                for k in gh_k_start..gh_k_end {
                    let z_k = GH5_Z[k];
                    let w_k = if hp.soc_ref_gh_extreme { 1.0 } else { GH5_W[k] };
                    let mut soc = soc_init_b;
                    for t in 0..num_t {
                        traj[b][t] += w_k * soc;
                        let p_da_raw = if use_expanded {
                            let row = &price_table.as_ref().unwrap()[t];
                            if node < row.len() { row[node] } else { row[0] }
                        } else if node < challenge.market.day_ahead_prices[t].len() {
                            challenge.market.day_ahead_prices[t][node]
                        } else {
                            challenge.market.day_ahead_prices[t][0]
                        };
                        let sigma_t = if use_sdp_eff && hp.sdp_sigma_het_alpha != 0.0 {
                            sdp_sigma_eff * (p_da_raw / mean_da_price[b].max(1e-9)).powf(hp.sdp_sigma_het_alpha) * c_rate_scale[b]
                        } else if use_sdp_eff {
                            sdp_sigma_eff * c_rate_scale[b]
                        } else { 0.0 };
                        let p_gh = (p_da_raw * (1.0 + sigma_t * z_k) + expected_premiums[t][b]).max(1e-6);
                        let t_next = cluster_map[t + 1].min(k_actual);
                        let v_next = &dp[b][t_next];
                        let charge_limit = if bat.efficiency_charge > 0.0 {
                            (bat.soc_max_mwh - soc) / (bat.efficiency_charge * dt)
                        } else { 0.0 };
                        let discharge_limit = if bat.efficiency_discharge > 0.0 {
                            (soc - bat.soc_min_mwh) * bat.efficiency_discharge / dt
                        } else { 0.0 };
                        let u_min_fwd = -(bat.power_charge_mw.min(charge_limit.max(0.0)));
                        let u_max_fwd = bat.power_discharge_mw.min(discharge_limit.max(0.0)).max(u_min_fwd);
                        let u_opt = dp_analytic_argmax(bat, p_gh, soc, u_min_fwd, u_max_fwd, v_next, soc_levels, soc_span_b, deg_coeff_b);
                        soc = if u_opt < 0.0 {
                            (soc + bat.efficiency_charge * (-u_opt) * dt).clamp(bat.soc_min_mwh, bat.soc_max_mwh)
                        } else {
                            (soc - u_opt / bat.efficiency_discharge.max(1e-9) * dt).clamp(bat.soc_min_mwh, bat.soc_max_mwh)
                        };
                    }
                    traj[b][num_t] += w_k * soc;
                }
            }
            traj
        } else {
            vec![vec![]; num_b]
        };

        let (pce_x_bar, pce_k) = if hp.use_pce_affine_recourse {
            let dt = 0.25_f64;
            let mut x_bar = vec![vec![0.0_f64; num_t]; num_b];
            let mut k_gain = vec![vec![0.0_f64; num_t]; num_b];
            for b in 0..num_b {
                let bat = &challenge.batteries[b];
                let node = batt_nodes[b];
                let deg_coeff = (dt / bat.capacity_mwh.max(1e-9)).powi(2);
                let soc_span_b = (bat.soc_max_mwh - bat.soc_min_mwh).max(1e-9);
                let soc_levels_b = dp[b][0].len();
                let mut soc = if b < state.socs.len() { state.socs[b] } else { bat.soc_min_mwh };
                for t in 0..num_t {
                    let t_next = cluster_map.get(t + 1).copied().unwrap_or(k_actual).min(k_actual);
                    let lambda = asca_lambda(&dp[b][t_next], soc, bat.soc_min_mwh, soc_span_b, soc_levels_b);
                    let da_raw = if node < challenge.market.day_ahead_prices.get(t).map(|r| r.len()).unwrap_or(0) {
                        challenge.market.day_ahead_prices[t][node]
                    } else {
                        challenge.market.day_ahead_prices.get(t).and_then(|r| r.last()).copied().unwrap_or(0.0)
                    };
                    let extra = expected_premiums.get(t).and_then(|r| r.get(b)).copied().unwrap_or(0.0);
                    let p_eff = (da_raw + extra).max(1e-6);
                    let charge_lim = if bat.efficiency_charge > 0.0 {
                        (bat.soc_max_mwh - soc) / (bat.efficiency_charge * dt)
                    } else { 0.0 };
                    let discharge_lim = if bat.efficiency_discharge > 0.0 {
                        (soc - bat.soc_min_mwh) * bat.efficiency_discharge / dt
                    } else { 0.0 };
                    let u_min_da = -(bat.power_charge_mw.min(charge_lim.max(0.0)));
                    let u_max_da = bat.power_discharge_mw.min(discharge_lim.max(0.0)).max(u_min_da);
                    let u_da = cg_analytic_seed(bat, p_eff, lambda, u_min_da, u_max_da, deg_coeff);
                    x_bar[b][t] = u_da;
                    let is_interior = u_da < u_max_da - 1e-6 && u_da > u_min_da + 1e-6;
                    k_gain[b][t] = if is_interior && deg_coeff > 1e-30 { dt / (2.0 * deg_coeff) } else { 0.0 };
                    soc = if u_da < 0.0 {
                        (soc + bat.efficiency_charge * (-u_da) * dt).clamp(bat.soc_min_mwh, bat.soc_max_mwh)
                    } else {
                        (soc - u_da / bat.efficiency_discharge.max(1e-9) * dt).clamp(bat.soc_min_mwh, bat.soc_max_mwh)
                    };
                }
            }
            (x_bar, k_gain)
        } else {
            (vec![], vec![])
        };

        let recourse_enabled = (hp.recourse_paths > 0 && hp.recourse_weight > 0.0)
            || (hp.rough_window > 0 && hp.rough_strength > 0.0) || capture_pilot;
        let recourse = if recourse_enabled && num_b == 10 && num_t == 96 {
            Some(build_recourse(challenge, &ptdf_sparse, &q_bt))
        } else {
            None
        };
        let mut cache = VoltCache { dp, ptdf_sparse, b_to_lines, batt_nodes, soc_balance_groups, soc_ref, cluster_map, soc_ref_traj, mean_da_price, pce_x_bar, pce_k, recourse, fleet: None };
        if capture_pilot {
            update_pilot_continuation(
                challenge, state, &mut cache, hp, &pilot_atoms, &cluster_da_prices,
                &cluster_premiums, if avail_bt.is_empty() { &[] } else { &cluster_avail },
            );
        }
        if hp.fleet_feedback > 0.0 && strided_bellman && k_actual == num_t
            && !hp.use_dfl_select && !hp.use_soc_ref_track
        {
            cache.fleet = build_fleet_value(
                challenge, &cache, hp, &cluster_da_prices, &cluster_premiums, &cluster_cong, &jstr,
            );
        }
        cache
    }

    fn market_price_atoms(
        challenge: &Challenge, hp: &TrackHp, da: f64, shadow: f64, congestion: f64,
        jump_magnitudes: &[(f64, f64)],
    ) -> Vec<(f64, f64)> {
        use tig_challenges::energy_arbitrage::constants as market;
        const NORMAL: [(f64, f64); 3] = [
            (-1.7320508075688772, 1.0 / 6.0), (0.0, 2.0 / 3.0), (1.7320508075688772, 1.0 / 6.0),
        ];
        const HALF_NORMAL_MEAN: f64 = 0.7978845608028654;
        const HALF_NORMAL_SD: f64 = 0.6028102749890869;
        let base = da * (1.0 + market::MU_BIAS);
        let volatility = da.abs() * challenge.market.params.volatility * hp.plaw_sigma;
        let nonzero_congestion = 0.5 * (congestion * hp.plaw_cong).clamp(0.0, 1.0);
        let jump = challenge.market.params.jump_probability.clamp(0.0, 1.0);
        let mut atoms = Vec::with_capacity(9 + jump_magnitudes.len());
        let effective = |price: f64| price.clamp(market::LAMBDA_MIN, market::LAMBDA_MAX) - shadow;
        for (z, weight) in NORMAL {
            atoms.push((effective(base + volatility * z), (1.0 - jump) * (1.0 - nonzero_congestion) * weight));
        }
        if nonzero_congestion > 0.0 {
            let premium = market::GAMMA_PRICE;
            if hp.public_price_atoms == 1 {
                let mean = premium * HALF_NORMAL_MEAN;
                let sd = volatility.hypot(premium * HALF_NORMAL_SD);
                for (z, weight) in NORMAL {
                    atoms.push((effective(base + mean + sd * z), (1.0 - jump) * nonzero_congestion * weight));
                }
            } else {
                // Two equal-mass bins of a positive standard-normal premium.
                for premium_z in [0.324662830869303, 1.271106290736428] {
                    for (z, weight) in NORMAL {
                        atoms.push((effective(base + premium * premium_z + volatility * z),
                            (1.0 - jump) * nonzero_congestion * 0.5 * weight));
                    }
                }
            }
        }
        let mean_premium = nonzero_congestion * market::GAMMA_PRICE * HALF_NORMAL_MEAN;
        for &(magnitude, weight) in jump_magnitudes {
            atoms.push((effective(base + da * hp.plaw_jump * magnitude + mean_premium), jump * weight));
        }
        atoms
    }

    fn build_recourse(
        challenge: &Challenge, line_batteries: &[Vec<(usize, f64)>],
        node_congestion: &[Vec<f64>],
    ) -> NextStepRecourse {
        use tig_challenges::energy_arbitrage::constants as market;
        let net = &challenge.network;
        let swing: Vec<f64> = line_batteries.iter().map(|row| row.iter().map(|&(i, ptdf)| {
            let b = &challenge.batteries[i];
            ptdf.abs() * b.power_charge_mw.max(b.power_discharge_mw)
        }).sum()).collect();
        let flows: Vec<Vec<f64>> = challenge.exogenous_injections.iter().map(|input| {
            let mut injection = input.clone();
            injection[net.slack_bus] = -injection.iter().enumerate()
                .filter(|&(node, _)| node != net.slack_bus).map(|(_, &power)| power).sum::<f64>();
            net.compute_flows(&injection)
        }).collect();
        let possible_lines = flows.iter().map(|flow| flow.iter().enumerate()
            .filter_map(|(line, &f)| (f.abs() + swing[line] > net.flow_limits[line]).then_some(line))
            .collect()).collect();
        let p = &challenge.market.params;
        let jump_mean = p.jump_probability * p.tail_index / (p.tail_index - 1.0).max(0.01);
        let prices = challenge.market.day_ahead_prices.iter().enumerate().map(|(t, row)| {
            challenge.batteries.iter().enumerate().map(|(i, b)| {
                let da = row[b.node];
                let center = da * (1.0 + market::MU_BIAS + jump_mean)
                    + market::GAMMA_PRICE * 0.3989422804014327 * node_congestion[t][i];
                (center, da.abs() * p.volatility * market::RHO_SPATIAL.sqrt())
            }).collect()
        }).collect();
        NextStepRecourse { flows, possible_lines, prices }
    }

    fn pilot_quoted_paths(
        challenge: &Challenge,
        scenario_seed: [u8; 32],
        pairs: usize,
    ) -> Vec<Vec<Vec<f64>>> {
        use tig_challenges::energy_arbitrage::constants as C;
        let (h, n) = (challenge.num_steps, challenge.network.num_nodes);
        let net = &challenge.network;
        let mp = &challenge.market.params;
        let common_scale = C::RHO_SPATIAL.sqrt();
        let node_scale = (1.0 - C::RHO_SPATIAL).sqrt();
        // Midpoint uniforms keep both U and 1-U strictly inside (0, 1).
        let uniform = |rng: &mut SmallRng| {
            ((rng.r#gen::<u64>() >> 12) as f64 + 0.5)
                * (1.0 / 4_503_599_627_370_496.0)
        };
        let normal_pair = |rng: &mut SmallRng| {
            let radius = (-2.0 * uniform(rng).ln()).sqrt();
            let (s, c) = (2.0 * std::f64::consts::PI * uniform(rng)).sin_cos();
            (radius * c, radius * s)
        };
        let probabilities: Vec<Vec<f64>> = (0..h).map(|t| {
            if t == 0 {
                vec![0.0; net.num_lines]
            } else {
                net.compute_flows(&challenge.exogenous_injections[t - 1])
                    .iter().enumerate().map(|(ln, &flow)| {
                        (flow.abs() / (net.congestion_threshold * net.flow_limits[ln])).powf(10.0)
                    }).collect()
            }
        }).collect();
        let mut rng = SmallRng::from_seed(scenario_seed);
        let mut paths = Vec::with_capacity(2 * pairs);
        for _ in 0..pairs {
            let mut pair_paths = [Vec::with_capacity(h), Vec::with_capacity(h)];
            let mut eps = vec![0.0; n];
            for t in 0..h {
                let mut congested = vec![[false; 2]; n];
                if t > 0 {
                    for ln in 0..net.num_lines {
                        let u = uniform(&mut rng);
                        let (from, to) = net.lines[ln];
                        for (side, draw) in [(0usize, u), (1usize, 1.0 - u)] {
                            if probabilities[t][ln] > draw {
                                congested[from][side] = true;
                                congested[to][side] = true;
                            }
                        }
                    }
                }
                let (z_common, z_premium) = normal_pair(&mut rng);
                for shocks in eps.chunks_mut(2) {
                    let (x, y) = normal_pair(&mut rng);
                    shocks[0] = x;
                    if shocks.len() > 1 { shocks[1] = y; }
                }
                let mut prices = [vec![0.0; n], vec![0.0; n]];
                for i in 0..n {
                    let da = challenge.market.day_ahead_prices[t][i];
                    let xi = common_scale * z_common + node_scale * eps[i];
                    let trigger = uniform(&mut rng);
                    let pareto = uniform(&mut rng);
                    for (side, sign, uj, up) in [
                        (0usize, 1.0, trigger, pareto),
                        (1usize, -1.0, 1.0 - trigger, 1.0 - pareto),
                    ] {
                        let mut price = da * (1.0 + C::MU_BIAS + mp.volatility * sign * xi);
                        if congested[i][side] {
                            price += C::GAMMA_PRICE * (sign * z_premium).max(0.0);
                        }
                        if uj < mp.jump_probability {
                            let u = up.max(1e-10);
                            price += da * (1.0 - u).powf(-1.0 / mp.tail_index);
                        }
                        prices[side][i] = price.clamp(C::LAMBDA_MIN, C::LAMBDA_MAX);
                    }
                }
                let [p0, p1] = prices;
                pair_paths[0].push(p0);
                pair_paths[1].push(p1);
            }
            let [p0, p1] = pair_paths;
            paths.push(p0);
            paths.push(p1);
        }
        paths
    }

    struct PilotVisit {
        price: f64,
        soc: f64,
        charge: f64,
        discharge: f64,
        forgone_price: f64,
        dual_price: f64,
    }

    fn pilot_action_bounds(b: &Battery, soc: f64) -> (f64, f64) {
        let charge = b.power_charge_mw.min((b.soc_max_mwh - soc).max(0.0) / (0.25 * b.efficiency_charge));
        let discharge = b.power_discharge_mw.min((soc - b.soc_min_mwh).max(0.0) * b.efficiency_discharge / 0.25);
        (-charge, discharge)
    }

    fn pilot_visit(
        challenge: &Challenge, initial: &State, cache: &VoltCache, hp: &TrackHp,
        public_prices: &[Vec<f64>],
    ) -> Option<Vec<Vec<PilotVisit>>> {
        let forecast = cache.recourse.as_ref()?;
        let mut simulated = initial.clone();
        let mut observations = Vec::with_capacity(challenge.num_steps);
        let m = challenge.num_batteries;
        let net = &challenge.network;
        let mut independent = vec![0.0; m];
        let mut dispatch = vec![0.0; m];
        let mut line_values = vec![0.0; m];
        for (t, price_row) in public_prices.iter().enumerate() {
            simulated.time_step = t;
            simulated.exogenous_injections.clone_from(&challenge.exogenous_injections[t]);
            simulated.rt_prices.clone_from(price_row);
            for (i, battery) in challenge.batteries.iter().enumerate() {
                let soc = simulated.socs[i];
                let (lo, hi) = pilot_action_bounds(battery, soc);
                simulated.action_bounds[i] = (lo, hi);
                let row = &cache.dp[i][cache.cluster_map[t+1]];
                independent[i] = dp_analytic_argmax(
                    battery, price_row[battery.node], soc, lo, hi, row, row.len(),
                    (battery.soc_max_mwh-battery.soc_min_mwh).max(1e-9),
                    (0.25/battery.capacity_mwh).powi(2),
                );
            }
            dispatch.copy_from_slice(&independent);
            run_deflator(challenge, &simulated, cache, hp, &forecast.flows[t], &mut dispatch);
            line_values.fill(0.0);
            if hp.pilot_joint && independent != dispatch {
                let requested = (hp.pilot_dual_price > 0.0).then_some(line_values.as_mut_slice());
                let mut joint = run_column_generation_with_line_values(
                    challenge, &simulated, cache, hp, &forecast.flows[t], requested,
                );
                run_deflator(challenge, &simulated, cache, hp, &forecast.flows[t], &mut joint);
                let advantage: f64 = joint.iter().zip(&dispatch).enumerate().map(|(i,(&a,&b))| {
                    eval_profit(challenge, &simulated, cache, i, a)
                        - eval_profit(challenge, &simulated, cache, i, b)
                }).sum();
                if advantage > 0.0 {
                    dispatch.copy_from_slice(&joint);
                }
            }
            for (u, &(lo,hi)) in dispatch.iter_mut().zip(&simulated.action_bounds) {
                *u = u.clamp(lo,hi);
            }
            let injection = challenge.compute_total_injections(&simulated,&dispatch);
            let flows = net.compute_flows(&injection);
            if net.verify_flows(&flows).is_err() {
                return None;
            }

            let mut sample = Vec::with_capacity(m);
            for (i, battery) in challenge.batteries.iter().enumerate() {
                let mut charge = battery.power_charge_mw;
                let mut discharge = battery.power_discharge_mw;
                for &(line, impact) in &cache.b_to_lines[i] {
                    let preceding = (flows[line] - impact*dispatch[i])*impact.signum();
                    let cap = net.flow_limits[line];
                    charge = charge.min(((cap+preceding)/impact.abs()).max(0.0));
                    discharge = discharge.min(((cap-preceding)/impact.abs()).max(0.0));
                }
                let curtailed = independent[i]-dispatch[i];
                let forgone_price = if curtailed.abs() > 1e-6 {
                    let loss = eval_profit(challenge,&simulated,cache,i,independent[i])
                        - eval_profit(challenge,&simulated,cache,i,dispatch[i]);
                    // A local secant of the foregone value per unit moved,
                    // with the sign of the direction that lost capacity.
                    (loss.max(0.0)/(0.25*curtailed)).clamp(-16.0,16.0)
                } else {
                    0.0
                };
                sample.push(PilotVisit {
                    price: price_row[battery.node], soc: simulated.socs[i], charge,
                    discharge, forgone_price,
                    dual_price: (line_values[i] / 0.25).clamp(-16.0, 16.0),
                });
                simulated.socs[i] = battery.apply_action_to_soc(dispatch[i],simulated.socs[i]);
            }
            observations.push(sample);
        }
        Some(observations)
    }

    struct PilotAtom {
        price: f64,
        weight: f64,
        charge: f64,
        discharge: f64,
        scarcity: f64,
        dual_price: f64,
    }

    fn pilot_atoms_at(
        challenge: &Challenge, raw: &[(f64,f64)], traces: &[Vec<Vec<PilotVisit>>],
        cfg: &TrackHp, t: usize, i: usize, effective_center: f64,
    ) -> Vec<PilotAtom> {
        let b = &challenge.batteries[i];
        let spread = challenge.market.params.volatility;
        let da = &challenge.market.day_ahead_prices;
        let unit = (da[t][b.node].abs()*spread).max(1e-6);
        let from = t.saturating_sub(cfg.pilot_width);
        let through = (t+cfg.pilot_width+1).min(challenge.num_steps);
        raw.iter().map(|&(price,weight)| {
            let regime = ((price-effective_center)/unit).clamp(-1.0,1.0);
            let mut mass = 0.0;
            let mut c = 0.0;
            let mut d = 0.0;
            let mut rent = 0.0;
            let mut dual = 0.0;
            for path in traces {
                for step in from..through {
                    let row = &path[step][i];
                    let w = if cfg.pilot_feedback == 1 {
                        1.0
                    } else {
                        let open = da[step][b.node];
                        let observed = ((row.price-open)/(open.abs()*spread).max(1e-6)).clamp(-1.0,1.0);
                        let gap = 0.5*(regime-observed).abs();
                        0.1 + 0.9*(1.0-gap).powi(2)
                    } / (1 + t.abs_diff(step)) as f64;
                    c += w*row.charge;
                    d += w*row.discharge;
                    rent += w*row.forgone_price;
                    dual += w * row.dual_price;
                    mass += w;
                }
            }
            PilotAtom {
                price, weight, charge: c / mass, discharge: d / mass,
                scarcity: rent / mass, dual_price: dual / mass,
            }
        }).collect()
    }

    fn update_pilot_continuation(
        challenge: &Challenge, initial: &State, cache: &mut VoltCache, hp: &TrackHp,
        atoms: &[Vec<Vec<(f64,f64)>>], center_by_battery: &[Vec<f64>], premiums_by_time: &[Vec<f64>],
        old_network_cap: &[Vec<f64>],
    ) {
        // The antithetic generator has its own fixed stream. Its draws are
        // conditional on public inputs and independent of the runtime episode.
        let traces = pilot_quoted_paths(challenge,[0xB6;32],hp.pilot_pairs).iter()
            .filter_map(|path| pilot_visit(challenge,initial,cache,hp,path)).collect::<Vec<_>>();
        if traces.len() < 2 { return; }
        let use_capacity = hp.pilot_feedback != 4;
        let use_cost = hp.pilot_feedback >= 4;
        let steps = challenge.num_steps;
        for (i, battery) in challenge.batteries.iter().enumerate() {
            let g = cache.dp[i][0].len();
            let span = (battery.soc_max_mwh-battery.soc_min_mwh).max(1e-9);
            let dsoc = span/(g-1) as f64;
            let mut fit = vec![vec![0.0;g];steps+1];
            let degradation = (0.25/battery.capacity_mwh).powi(2);
            for t in (0..steps).rev() {
                let center = center_by_battery[i][t] + premiums_by_time[t][i];
                let candidates = pilot_atoms_at(challenge,&atoms[i][t],&traces,hp,t,i,center);
                let c0 = old_network_cap.get(t).map_or(f64::INFINITY,|row| row[i])
                    .min(battery.power_charge_mw*hp.network_derating);
                let d0 = old_network_cap.get(t).map_or(f64::INFINITY,|row| row[i])
                    .min(battery.power_discharge_mw*hp.network_derating);
                let stock_lo = traces.iter().map(|p| p[t][i].soc).fold(f64::INFINITY,f64::min);
                let stock_hi = traces.iter().map(|p| p[t][i].soc).fold(f64::NEG_INFINITY,f64::max);
                let (prefix,continuation) = fit.split_at_mut(t+1);
                let next = &continuation[0];
                let row = &mut prefix[t];
                for cell in (0..g).step_by(2).chain(std::iter::once(35)) {
                    let soc = battery.soc_min_mwh + cell as f64*dsoc;
                    let trust = if hp.pilot_feedback == 3 {
                        let distance = (stock_lo-soc).max(soc-stock_hi).max(0.0);
                        (1.0-distance/(0.25*span)).clamp(0.0,1.0)
                    } else {
                        1.0
                    };
                    let alpha = trust*hp.pilot_power;
                    let charge_soc = (battery.soc_max_mwh-soc).max(0.0)/(0.25*battery.efficiency_charge);
                    let discharge_soc = (soc-battery.soc_min_mwh).max(0.0)*battery.efficiency_discharge/0.25;
                    let lookup = |u: f64| {
                        let (lo,hi,f) = dp_interp_idx(battery,soc,u,g,span);
                        (1.0-f)*next[lo]+f*next[hi]
                    };
                    let hold = lookup(0.0);
                    row[cell] = candidates.iter().map(|a| {
                        let price = if use_cost { a.price-alpha*a.scarcity } else { a.price };
                        let price = price - trust * hp.pilot_dual_price * a.dual_price;
                        let charge = if use_capacity { (1.0-alpha)*c0+alpha*a.charge } else { c0 };
                        let discharge = if use_capacity { (1.0-alpha)*d0+alpha*a.discharge } else { d0 };
                        let value = |u: f64| {
                            u*price*0.25 - 0.25*u.abs()*0.25 - degradation*u*u + lookup(u)
                        };
                        let full_charge = -charge.min(charge_soc);
                        let full_discharge = discharge.min(discharge_soc);
                        let mut best = hold.max(value(full_charge)).max(value(full_discharge));
                        for part in 1..hp.partial_levels {
                            let fraction = part as f64 / hp.partial_levels as f64;
                            best = best.max(value(fraction * full_charge))
                                .max(value(fraction * full_discharge));
                        }
                        best * a.weight
                    }).sum();
                }
                for cell in (1..g-1).step_by(2).filter(|&idx| idx != 35) {
                    row[cell] = 0.5*row[cell-1]+0.5*row[cell+1];
                }
            }
            for (original,revised) in cache.dp[i].iter_mut().zip(&fit) {
                for (a,&b) in original.iter_mut().zip(revised) {
                    *a = (1.0-hp.pilot_blend)* *a+hp.pilot_blend*b;
                }
            }
        }
    }

    // Fleet inventory feedback is an independent implementation of the aggregate
    // marginal-value idea in linepulse (Iain Jackson, 2026, TIG Outbound Licenses).
    // Its deliverability LP, price atoms and dispatch are the native a060 routines.
    struct FleetValue {
        stock_min: f64,
        stock_step: f64,
        values: Vec<[f64; 33]>,
        prior_rows: Vec<(usize, Vec<Vec<f64>>)>,
    }

    fn fleet_deliverability(
        challenge: &Challenge, cache: &VoltCache, hp: &TrackHp, flows: &[f64],
        bounds: &[f64], sign: f64,
    ) -> Option<f64> {
        let mut limits = BlockBounds { rows: Vec::new(), upper: Vec::new(), slack_bound: Vec::new() };
        for (line, impacts) in cache.ptdf_sparse.iter().enumerate() {
            let flow = flows[line];
            let cap = challenge.network.flow_limits[line] - hp.flow_margin;
            if flow.abs() > cap {
                return None;
            }
            let mut low_move = 0.0;
            let mut high_move = 0.0;
            for &(i, impact) in impacts {
                let delta = sign * impact * bounds[i];
                low_move += delta.min(0.0);
                high_move += delta.max(0.0);
            }
            if flow + low_move >= -cap && flow + high_move <= cap {
                continue;
            }
            let mut row = vec![0.0; bounds.len()];
            for &(i, impact) in impacts {
                row[i] = sign * impact;
            }
            limits.add(row, -cap - flow, cap - flow);
        }
        let objective = vec![1.0; bounds.len()];
        let (move_by_battery, _) = solve_bounded_lp(
            &limits.rows, &limits.upper, &limits.slack_bound, &objective, bounds,
        )?;
        Some(move_by_battery.iter().sum())
    }

    fn build_fleet_value(
        challenge: &Challenge, cache: &VoltCache, hp: &TrackHp,
        prices: &[Vec<f64>], premium: &[Vec<f64>], congestion: &[Vec<f64>],
        jump_magnitudes: &[(f64, f64)],
    ) -> Option<FleetValue> {
        use tig_challenges::energy_arbitrage::constants as market;
        const DT: f64 = market::DELTA_T;
        const GRID: usize = 33;
        let batteries = &challenge.batteries;
        let capacity: f64 = batteries.iter().map(|b| b.capacity_mwh).sum();
        let stock_min: f64 = batteries.iter().map(|b| b.soc_min_mwh).sum();
        let stock_max: f64 = batteries.iter().map(|b| b.soc_max_mwh).sum();
        if capacity <= 1e-9 || stock_max - stock_min <= 1e-9 {
            return None;
        }
        let stock_step = (stock_max - stock_min) / (GRID - 1) as f64;
        let efficiency_charge = batteries.iter().map(|b| b.efficiency_charge * b.capacity_mwh).sum::<f64>() / capacity;
        let efficiency_discharge = batteries.iter().map(|b| b.efficiency_discharge * b.capacity_mwh).sum::<f64>() / capacity;
        let all_charge: Vec<f64> = batteries.iter().map(|b| b.power_charge_mw).collect();
        let all_discharge: Vec<f64> = batteries.iter().map(|b| b.power_discharge_mw).collect();
        let mut node_weights = vec![0.0; challenge.network.num_nodes];
        for b in batteries {
            node_weights[b.node] += b.capacity_mwh / capacity;
        }
        let concentration = node_weights.iter().map(|w| w * w).sum::<f64>();
        let mut price_model = hp.clone();
        price_model.plaw_sigma *= (market::RHO_SPATIAL + (1.0 - market::RHO_SPATIAL) * concentration).sqrt();

        // Estimate both power directions every four steps using the public grid.
        // If a window has no numerical LP, zero move gives a valid conservative backup.
        let steps = challenge.num_steps;
        let mut limits = Vec::with_capacity(steps.div_ceil(4));
        for t in (0..steps).step_by(4) {
            let flows = cache.recourse.as_ref()
                .map(|f| f.flows[t].clone())
                .unwrap_or_else(|| challenge.network.compute_flows(&challenge.exogenous_injections[t]));
            let charge = fleet_deliverability(challenge, cache, hp, &flows, &all_charge, -1.0).unwrap_or(0.0);
            let discharge = fleet_deliverability(challenge, cache, hp, &flows, &all_discharge, 1.0).unwrap_or(0.0);
            limits.push((charge, discharge));
        }
        let degradation = market::KAPPA_DEG * (DT / capacity).powi(2) * batteries.len() as f64;
        let mut values = vec![[0.0; GRID]; steps + 1];
        for t in (0..steps).rev() {
            let (charge, discharge) = limits[t / 4];
            let da = batteries.iter().enumerate().map(|(i, b)| prices[i][t] * b.capacity_mwh).sum::<f64>() / capacity;
            let shift = batteries.iter().enumerate().map(|(i, b)| premium[t][i] * b.capacity_mwh).sum::<f64>() / capacity;
            let q = batteries.iter().enumerate().map(|(i, b)| congestion[t][i] * b.capacity_mwh).sum::<f64>() / capacity;
            let atoms = market_price_atoms(challenge, &price_model, da, -shift, q, jump_magnitudes);
            let (prefix, future) = values.split_at_mut(t + 1);
            let continuation = &future[0];
            for (i, entry) in prefix[t].iter_mut().enumerate() {
                let stock = i as f64 * stock_step;
                let charge = charge.min((stock_max - stock_min - stock).max(0.0) / (DT * efficiency_charge));
                let discharge = discharge.min(stock * efficiency_discharge / DT);
                let at = |power: f64| {
                    let delta = if power < 0.0 { -power * DT * efficiency_charge }
                                else { -power * DT / efficiency_discharge };
                    let position = ((stock + delta) / stock_step).clamp(0.0, (GRID - 1) as f64);
                    let lower = (position as usize).min(GRID - 2);
                    let fraction = position - lower as f64;
                    let after = (1.0 - fraction) * continuation[lower] + fraction * continuation[lower + 1];
                    (power * DT, after - market::KAPPA_TX * DT * power.abs() - degradation * power * power)
                };
                let moves = [at(0.0), at(-0.5 * charge), at(-charge), at(0.5 * discharge), at(discharge)];
                *entry = atoms.iter().map(|&(price, weight)| {
                    weight * moves.iter().map(|&(energy, intercept)| energy * price + intercept)
                        .fold(f64::NEG_INFINITY, f64::max)
                }).sum();
            }
        }
        Some(FleetValue { stock_min, stock_step, values, prior_rows: Vec::new() })
    }

    fn apply_fleet_value(challenge: &Challenge, state: &State, cache: &mut VoltCache, hp: &TrackHp) {
        let Some(fleet) = cache.fleet.as_mut() else { return };
        // Restore the untouched rows before computing the next local correction.
        // Planning, recourse and actual dispatch then consult the same tilted rows.
        for (t, rows) in fleet.prior_rows.drain(..) {
            for (table, row) in cache.dp.iter_mut().zip(rows) {
                table[t] = row;
            }
        }
        let capacity: f64 = challenge.batteries.iter().map(|b| b.capacity_mwh).sum();
        let total: f64 = state.socs.iter().sum::<f64>() - fleet.stock_min;
        let start = state.time_step + 1;
        let end = (state.time_step + hp.rough_window.max(2)).min(challenge.num_steps);
        for t in start..=end {
            let grid = &fleet.values[t];
            let position = (total / fleet.stock_step).clamp(0.0, (grid.len() - 1) as f64);
            let center = (position.round() as usize).min(grid.len() - 1);
            let lo = center.saturating_sub(1);
            let hi = (center + 1).min(grid.len() - 1);
            let marginal = (grid[hi] - grid[lo]) / ((hi - lo) as f64 * fleet.stock_step);
            let standalone: f64 = challenge.batteries.iter().zip(&cache.dp).zip(&state.socs)
                .map(|((b, table), &soc)| {
                    let row = &table[t];
                    let span = b.soc_max_mwh - b.soc_min_mwh;
                    asca_lambda(row, soc, b.soc_min_mwh, span, row.len()) * b.capacity_mwh
                }).sum::<f64>() / capacity;
            let correction = hp.fleet_feedback * (marginal - standalone).clamp(-16.0, 16.0);
            if correction.abs() <= 1e-9 {
                continue;
            }
            let mut saved = Vec::with_capacity(challenge.num_batteries);
            for ((b, table), &soc) in challenge.batteries.iter().zip(&mut cache.dp).zip(&state.socs) {
                let row = &mut table[t];
                saved.push(row.clone());
                let step_size = (b.soc_max_mwh - b.soc_min_mwh) / (row.len() - 1) as f64;
                for (i, entry) in row.iter_mut().enumerate() {
                    *entry += correction * (b.soc_min_mwh + i as f64 * step_size - soc);
                }
            }
            fleet.prior_rows.push((t, saved));
        }
    }

    struct FutureAction {
        power: f64,
        gain: f64,
    }

    fn expected_line_opportunity_loss(
        challenge: &Challenge, state: &State, cache: &VoltCache,
        recourse: &NextStepRecourse, hp: &TrackHp, action: &[f64],
    ) -> (f64, Option<usize>) {
        use tig_challenges::energy_arbitrage::constants as market;
        let t = state.time_step + 1;
        let continuation = cache.cluster_map[t + 1];
        let scenarios: &[(f64, f64)] = if hp.recourse_paths == 1 {
            &[(0.0, 1.0)]
        } else {
            &[(-1.7320508075688772, 1.0 / 6.0), (0.0, 2.0 / 3.0),
              (1.7320508075688772, 1.0 / 6.0)]
        };
        let mut unconstrained = Vec::with_capacity(challenge.num_batteries);
        let mut relief: Vec<(f64, f64)> = Vec::with_capacity(challenge.num_batteries);
        let mut expected_loss = 0.0;
        let mut dominant_line = None;
        let mut dominant_loss = 0.0;
        for &(shock, weight) in scenarios {
            unconstrained.clear();
            for (i, battery) in challenge.batteries.iter().enumerate() {
                let soc = battery.apply_action_to_soc(action[i], state.socs[i]);
                let (base_price, spread) = recourse.prices[t][i];
                let price = (base_price + shock * spread).clamp(market::LAMBDA_MIN, market::LAMBDA_MAX);
                let row = &cache.dp[i][continuation];
                let span = (battery.soc_max_mwh - battery.soc_min_mwh).max(1e-9);
                let continuation_value = |u: f64| {
                    let (left, right, fraction) = dp_interp_idx(battery, soc, u, row.len(), span);
                    row[left] * (1.0 - fraction) + row[right] * fraction
                };
                let dt = market::DELTA_T;
                let hold = continuation_value(0.0);
                let charge = -battery.power_charge_mw.min((battery.soc_max_mwh - soc).max(0.0) / (battery.efficiency_charge * dt));
                let discharge = battery.power_discharge_mw.min((soc - battery.soc_min_mwh).max(0.0) * battery.efficiency_discharge / dt);
                let value = |u: f64| {
                    let e = u * dt;
                    e * price - market::KAPPA_TX * e.abs()
                        - market::KAPPA_DEG * (e / battery.capacity_mwh).powi(2)
                        + continuation_value(u) - hold
                };
                let mut best = FutureAction { power: 0.0, gain: 0.0 };
                let candidates = [charge, discharge, 0.5 * charge, 0.5 * discharge];
                let count = if hp.recourse_midpoint { 4 } else { 2 };
                for &u in &candidates[..count] {
                    let gain = value(u);
                    if gain > best.gain {
                        best = FutureAction { power: u, gain };
                    }
                }
                unconstrained.push(best);
            }
            let mut scenario_loss = 0.0;
            let mut binding = None;
            for &line in &recourse.possible_lines[t] {
                let impacts = &cache.ptdf_sparse[line];
                let flow = impacts.iter().fold(recourse.flows[t][line],
                    |pun, &(i, delta)| pun + delta * unconstrained[i].power);
                let mut breach = flow.abs() - challenge.network.flow_limits[line];
                if breach <= 1e-8 {
                    continue;
                }
                relief.clear();
                for &(i, delta) in impacts {
                    let impact = flow.signum() * delta * unconstrained[i].power;
                    if impact > 1e-9 {
                        relief.push((unconstrained[i].gain / impact, impact));
                    }
                }
                relief.unstable_order_by(|a, b| a.0.total_cmp(&b.0));
                let mut cost = 0.0;
                for &(marginal, cap) in &relief {
                    let amount = breach.min(cap);
                    cost += marginal * amount;
                    breach -= amount;
                    if breach <= 1e-8 {
                        break;
                    }
                }
                // Take the largest individual bottleneck loss to avoid charging
                // the same action more than once when several lines bind.
                if cost > scenario_loss {
                    scenario_loss = cost;
                    binding = Some(line);
                }
            }
            expected_loss += weight * scenario_loss;
            if weight * scenario_loss > dominant_loss {
                dominant_loss = weight * scenario_loss;
                dominant_line = binding;
            }
        }
        (expected_loss, dominant_line)
    }

    fn improve_next_step(
        challenge: &Challenge, state: &State, cache: &VoltCache, hp: &TrackHp,
        flows: &[f64], action: &mut [f64],
    ) {
        if hp.recourse_paths == 0 || hp.recourse_weight == 0.0 { return; }
        let Some(recourse) = cache.recourse.as_ref() else { return; };
        let t = state.time_step + 1;
        if t >= challenge.num_steps || recourse.possible_lines[t].is_empty() {
            return;
        }
        let (baseline_loss, line) = expected_line_opportunity_loss(challenge, state, cache, recourse, hp, action);
        if baseline_loss <= 1e-8 {
            return;
        }
        let mut candidate = action.to_vec();
        let mut selected = None;
        let mut best_gain = 1e-9;
        let mut participation = vec![0.0_f64; action.len()];
        if let Some(line) = line {
            for &(i, impact) in &cache.ptdf_sparse[line] {
                let battery = &challenge.batteries[i];
                participation[i] = impact.abs() * battery.power_charge_mw.max(battery.power_discharge_mw);
            }
        }
        let greatest = participation.iter().copied().fold(0.0_f64, f64::max);
        for alternative in 0..hp.recourse_choices {
            for (i, u) in candidate.iter_mut().enumerate() {
                let scale = match alternative {
                    0 => 0.5,
                    1 if participation[i] >= 0.5 * greatest => 0.25,
                    2 if participation[i] >= 0.25 * greatest => 0.75,
                    _ => 1.0,
                };
                *u = scale * action[i];
            }
            if alternative > 0 && cache.ptdf_sparse.iter().enumerate().any(|(line, row)| {
                let f = row.iter().fold(flows[line], |value, &(i, p)| value + p * candidate[i]);
                f.abs() > challenge.network.flow_limits[line] - hp.flow_margin
            }) {
                continue;
            }
            let margin: f64 = action.iter().zip(&candidate).enumerate().map(|(i, (&old, &new))| {
                eval_profit(challenge, state, cache, i, new) - eval_profit(challenge, state, cache, i, old)
            }).sum();
            if margin + hp.recourse_weight * baseline_loss <= best_gain {
                continue;
            }
            let (loss, _) = expected_line_opportunity_loss(challenge, state, cache, recourse, hp, &candidate);
            let gain = margin + hp.recourse_weight * (baseline_loss - loss);
            if gain > best_gain {
                best_gain = gain;
                selected = Some(candidate.clone());
            }
        }
        if let Some(selected) = selected {
            // Only replace the incumbent with a candidate that passes the
            // public feasibility check using the verifier's flow convention.
            let injections = challenge.compute_total_injections(state, &selected);
            let actual = challenge.network.compute_flows(&injections);
            if challenge.network.verify_flows(&actual).is_ok() {
                action.copy_from_slice(&selected);
            }
        }
    }

    fn block_inventory_value(cache: &VoltCache, i: usize, t: usize, b: &Battery, soc: f64) -> f64 {
        let row = &cache.dp[i][cache.cluster_map[t]];
        let span = (b.soc_max_mwh - b.soc_min_mwh).max(1e-9);
        let (a, z, f) = dp_interp_idx(b, soc, 0.0, row.len(), span);
        row[a] * (1.0 - f) + f * row[z]
    }

    struct BlockBounds {
        rows: Vec<Vec<f64>>,
        upper: Vec<f64>,
        slack_bound: Vec<f64>,
    }

    impl BlockBounds {
        fn add(&mut self, row: Vec<f64>, lower: f64, upper: f64) {
            // Positive initial slack allows the native primal simplex to start
            // at the feasible no-action schedule.
            let lower = lower.min(0.0);
            let upper = upper.max(0.0);
            self.rows.push(row);
            self.upper.push(upper);
            self.slack_bound.push(upper - lower);
        }
    }

    fn short_window_candidate(
        challenge: &Challenge, state: &State, cache: &VoltCache, forecast: &NextStepRecourse,
        hp: &TrackHp, now_flows: &[f64], horizon: usize,
    ) -> Option<Vec<f64>> {
        use tig_challenges::energy_arbitrage::constants as market;
        let m = challenge.num_batteries;
        let t0 = state.time_step;
        let settlement = t0 + horizon;
        let power_columns = 2 * m * horizon;
        let n = power_columns + m;
        let col = |t: usize, i: usize, dir: usize| (t * m + i) * 2 + dir;
        let dt = market::DELTA_T;
        let mut objective = vec![0.0; n];
        let mut max_column = vec![0.0; n];
        let mut constraints = BlockBounds { rows: Vec::new(), upper: Vec::new(), slack_bound: Vec::new() };
        for stage in 0..horizon {
            let t = t0 + stage;
            for (i, b) in challenge.batteries.iter().enumerate() {
                let price = if stage == 0 { state.rt_prices[b.node] } else { forecast.prices[t][i].0 };
                let (charge, discharge) = if stage == 0 {
                    let (lo, hi) = state.action_bounds[i];
                    (-lo, hi)
                } else {
                    (b.power_charge_mw, b.power_discharge_mw)
                };
                for (dir, quantity, sign) in [(0, discharge, 1.0), (1, charge, -1.0)] {
                    let j = col(stage, i, dir);
                    max_column[j] = quantity;
                    let degradation = market::KAPPA_DEG * (dt / b.capacity_mwh).powi(2) * quantity;
                    objective[j] = dt * (sign * price - market::KAPPA_TX) - degradation;
                }
            }
            let exo = if stage == 0 { now_flows } else { &forecast.flows[t] };
            for (line, impacts) in cache.ptdf_sparse.iter().enumerate() {
                let mut up: f64 = 0.0;
                let mut down: f64 = 0.0;
                for &(i, p) in impacts {
                    let discharge = p * max_column[col(stage, i, 0)];
                    let charge = -p * max_column[col(stage, i, 1)];
                    up += discharge.max(charge).max(0.0);
                    down += discharge.min(charge).min(0.0);
                }
                let advertised = challenge.network.flow_limits[line];
                let limit = (advertised - hp.flow_margin).max(exo[line].abs());
                if exo[line] + down >= -limit && exo[line] + up <= limit {
                    continue;
                }
                let mut row = vec![0.0; n];
                for &(i, p) in impacts {
                    row[col(stage, i, 0)] = p;
                    row[col(stage, i, 1)] = -p;
                }
                constraints.add(row, -limit - exo[line], limit - exo[line]);
            }
        }
        for (i, b) in challenge.batteries.iter().enumerate() {
            let soc = state.socs[i];
            let gain = dt * b.efficiency_charge;
            let loss = dt / b.efficiency_discharge.max(1e-9);
            let mut stock_row = vec![0.0; n];
            let mut lowest_delta = 0.0;
            let mut highest_delta = 0.0;
            for stage in 0..horizon {
                stock_row[col(stage, i, 0)] = -loss;
                stock_row[col(stage, i, 1)] = gain;
                lowest_delta -= loss * max_column[col(stage, i, 0)];
                highest_delta += gain * max_column[col(stage, i, 1)];
                let low = b.soc_min_mwh - soc;
                let high = b.soc_max_mwh - soc;
                if lowest_delta < low - 1e-9 || highest_delta > high + 1e-9 {
                    constraints.add(stock_row.clone(), low, high);
                }
            }
            let min_soc = (soc + lowest_delta).max(b.soc_min_mwh);
            let max_soc = (soc + highest_delta).min(b.soc_max_mwh);
            let available = max_soc - min_soc;
            if available <= 1e-8 {
                continue;
            }
            // A concave piecewise-linear over-estimate of the few sampled
            // Bellman knots is represented by its supporting upper planes.
            let mut hull: Vec<(f64, f64)> = Vec::with_capacity(hp.rough_segments + 1);
            let mut min_value = f64::INFINITY;
            let mut max_value = f64::NEG_INFINITY;
            for k in 0..=hp.rough_segments {
                let at = min_soc + k as f64 * available / hp.rough_segments as f64;
                let value = block_inventory_value(cache, i, settlement, b, at);
                min_value = min_value.min(value);
                max_value = max_value.max(value);
                while hull.len() > 1 {
                    let (x1, y1) = hull[hull.len() - 1];
                    let (x0, y0) = hull[hull.len() - 2];
                    if (y1 - y0) * (at - x1) >= (value - y1) * (x1 - x0) {
                        break;
                    }
                    hull.pop();
                }
                hull.push((at, value));
            }
            let final_col = power_columns + i;
            max_column[final_col] = (max_value - min_value).max(0.0);
            objective[final_col] = 1.0;
            for pair in hull.windows(2) {
                let (anchor, value) = pair[0];
                let slope = (pair[1].1 - value) / (pair[1].0 - anchor);
                let mut face: Vec<f64> = stock_row.iter().map(|&delta| -slope * delta).collect();
                face[final_col] = 1.0;
                let min_box_value = face.iter().zip(&max_column)
                    .map(|(&a, &upper)| (a * upper).min(0.0)).sum::<f64>();
                constraints.add(face, min_box_value, value - min_value + slope * (soc - anchor));
            }
        }
        let (solution, _) = solve_bounded_lp(
            &constraints.rows, &constraints.upper, &constraints.slack_bound, &objective, &max_column,
        )?;
        let action = (0..m).map(|i| {
            let (lo, hi) = state.action_bounds[i];
            (solution[col(0, i, 0)] - solution[col(0, i, 1)]).clamp(lo, hi)
        }).collect();
        Some(action)
    }

    #[derive(Clone, Copy)]
    struct RolloutBattery {
        soc_bits: u64,
        bounds: (f64, f64),
        actions: [f64; 2],
    }

    struct TwoStepRollout {
        next: State,
        nodal_prices: [Vec<f64>; 2],
        battery_prices: Vec<[f64; 2]>,
        last: Vec<Option<RolloutBattery>>,
        actions: [Vec<f64>; 2],
    }

    impl TwoStepRollout {
        fn new(challenge: &Challenge, state: &State, forecast: &NextStepRecourse) -> Self {
            use tig_challenges::energy_arbitrage::constants as market;
            let t = state.time_step + 1;
            let mut next = state.clone();
            next.time_step = t;
            next.exogenous_injections.clone_from(&challenge.exogenous_injections[t]);
            let mut nodal_prices = std::array::from_fn(|_| challenge.market.day_ahead_prices[t].clone());
            let battery_prices = challenge.batteries.iter().enumerate().map(|(i,battery)| {
                let (center,spread) = forecast.prices[t][i];
                let prices = [-1.0,1.0].map(|shock| {
                    (center + shock * spread).clamp(market::LAMBDA_MIN, market::LAMBDA_MAX)
                });
                for (side, nodes) in nodal_prices.iter_mut().enumerate() {
                    nodes[battery.node] = prices[side];
                }
                prices
            }).collect();
            let m = challenge.num_batteries;
            Self {
                next, nodal_prices, battery_prices, last: vec![None; m],
                actions: std::array::from_fn(|_| vec![0.0; m]),
            }
        }

        fn score(
            &mut self, challenge: &Challenge, state: &State, cache: &VoltCache,
            forecast: &NextStepRecourse, hp: &TrackHp, first: &[f64],
        ) -> f64 {
            use tig_challenges::energy_arbitrage::constants as market;
            let t = self.next.time_step;
            let dt = market::DELTA_T;
            for (i, b) in challenge.batteries.iter().enumerate() {
                let soc = b.apply_action_to_soc(first[i], state.socs[i]);
                let soc_bits = soc.to_bits();
                let plan = match self.last[i] {
                    Some(previous) if previous.soc_bits == soc_bits => previous,
                    _ => {
                        let charge = b.power_charge_mw.min((b.soc_max_mwh - soc).max(0.0) / (dt * b.efficiency_charge));
                        let discharge = b.power_discharge_mw.min((soc - b.soc_min_mwh).max(0.0) * b.efficiency_discharge / dt);
                        let row = &cache.dp[i][cache.cluster_map[t + 1]];
                        let span = (b.soc_max_mwh - b.soc_min_mwh).max(1e-9);
                        let actions = self.battery_prices[i].map(|price| {
                            dp_analytic_argmax(
                                b, price, soc, -charge, discharge, row, row.len(), span, (dt / b.capacity_mwh).powi(2),
                            )
                        });
                        let value = RolloutBattery { soc_bits, bounds: (-charge, discharge), actions };
                        self.last[i] = Some(value);
                        value
                    }
                };
                self.next.socs[i] = soc;
                self.next.action_bounds[i] = plan.bounds;
                for (side, actions) in self.actions.iter_mut().enumerate() {
                    actions[i] = plan.actions[side];
                }
            }

            let first_value = challenge.compute_profit(state, first);
            let scenarios: [f64; 2] = std::array::from_fn(|side| {
                self.next.rt_prices.clone_from(&self.nodal_prices[side]);
                let action = &mut self.actions[side];
                run_deflator(challenge, &self.next, cache, hp, &forecast.flows[t], action);
                let mut value = first_value;
                value += challenge.compute_profit(&self.next, action);
                value += challenge.batteries.iter().enumerate().map(|(i, b)| {
                    let after = b.apply_action_to_soc(action[i], self.next.socs[i]);
                    block_inventory_value(cache, i, t + 1, b, after)
                }).sum::<f64>();
                value / 4.0
            });
            // The original two-step Walsh sequence is low, high, low, high.
            // Keep all four additions in the same order.
            0.0 + scenarios[0] + scenarios[1] + scenarios[0] + scenarios[1]
        }
    }

    // Optimal action on each reachable segment of the native interpolated SOC
    // value. The cash term is a quadratic and the continuation is affine on a
    // segment, including segments only partly reachable from the current SOC.
    fn best_soc_interval(
        b: &Battery, price: f64, soc: f64, lo: f64, hi: f64, row: &[f64], sign: f64,
    ) -> Option<(f64, f64)> {
        use tig_challenges::energy_arbitrage::constants as market;
        if hi <= lo + 1e-10 || row.len() < 2 {
            return None;
        }
        let dt = market::DELTA_T;
        let step = (b.soc_max_mwh - b.soc_min_mwh) / (row.len() - 1) as f64;
        let conversion = if sign < 0.0 { -dt * b.efficiency_charge }
                         else { -dt / b.efficiency_discharge };
        let degradation = market::KAPPA_DEG * (dt / b.capacity_mwh).powi(2);
        if step <= 1e-10 || !degradation.is_finite() || degradation <= 0.0 {
            return None;
        }
        let location = |u: f64| ((soc + conversion * u - b.soc_min_mwh) / step)
            .clamp(0.0, (row.len() - 1) as f64);
        let start = (location(hi) as usize).min(row.len() - 2);
        let end = (location(lo) as usize).min(row.len() - 2);
        let cash_linear = (price - sign * market::KAPPA_TX) * dt;
        let mut best = None;
        for k in start..=end {
            let bottom = b.soc_min_mwh + k as f64 * step;
            let u0 = lo.max((bottom + step - soc) / conversion);
            let u1 = hi.min((bottom - soc) / conversion);
            if u0 > u1 {
                continue;
            }
            let stock_slope = (row[k + 1] - row[k]) / step;
            let power = ((cash_linear + stock_slope * conversion) / (2.0 * degradation)).clamp(u0, u1);
            let value = row[k] + stock_slope * (soc + conversion * power - bottom)
                + cash_linear * power - degradation * power * power;
            if best.is_none_or(|(_, previous)| value > previous) {
                best = Some((power, value));
            }
        }
        best
    }

    struct ConditionalRollout {
        next: State,
        scenarios: Vec<(f64, Vec<f64>)>,
        prior_stock: Vec<Option<u64>>,
        proposals: Vec<Vec<f64>>,
        action: Vec<f64>,
    }

    impl ConditionalRollout {
        fn new(
            challenge: &Challenge, state: &State, forecast: &NextStepRecourse, hp: &TrackHp,
        ) -> Self {
            use tig_challenges::energy_arbitrage::constants as market;
            let t = state.time_step + 1;
            let mut next = state.clone();
            next.time_step = t;
            next.exogenous_injections.clone_from(&challenge.exogenous_injections[t]);
            let da = &challenge.market.day_ahead_prices[t];
            let probability = challenge.market.params.jump_probability.clamp(0.0, 0.49);
            let jump_mean = challenge.market.params.tail_index
                / (challenge.market.params.tail_index - 1.0).max(0.01);
            let gaussian_paths: usize = match hp.next_price_rule {
                0 if hp.rough_paths == 1 => 1,
                0 => 2,
                2 => 8,
                _ => 4,
            };
            let jump_paths = if hp.next_price_rule == 3 && probability > 0.0 { 2 } else { 0 };
            let residual_scale = ((1.0 - market::RHO_SPATIAL) / market::RHO_SPATIAL).sqrt();
            let scenarios: Vec<_> = (0..gaussian_paths + jump_paths).map(|path| {
                let mut prices = da.clone();
                let is_jump = path >= gaussian_paths;
                let weight = if is_jump {
                    probability
                } else {
                    (1.0 - jump_paths as f64 * probability) / gaussian_paths as f64
                };
                let sign = |mask: usize| if (path & mask).count_ones() % 2 == 0 { -1.0 } else { 1.0 };
                for (i, b) in challenge.batteries.iter().enumerate() {
                    let (center, spread) = forecast.prices[t][i];
                    // Only public node/time define factor membership. All
                    // batteries at the same node see an identical scenario.
                    let node_key = (b.node as u32).wrapping_mul(0x9e37_79b9)
                        .rotate_left((t % 31) as u32).wrapping_add(t as u32);
                    let mut price = center;
                    if jump_paths > 0 {
                        price -= da[b.node] * probability * jump_mean;
                    }
                    if is_jump {
                        let affected_group = ((node_key >> 8) & 1) as usize;
                        if affected_group == path - gaussian_paths {
                            price += da[b.node] * jump_mean;
                        }
                    } else if gaussian_paths > 1 {
                        price += sign(1) * spread;
                        if hp.next_price_rule > 0 {
                            let local = 2 + ((node_key >> 11) as usize % (gaussian_paths - 2));
                            price += sign(local) * spread * residual_scale;
                        }
                    }
                    prices[b.node] = price.clamp(market::LAMBDA_MIN, market::LAMBDA_MAX);
                }
                (weight, prices)
            }).collect();
            let m = challenge.num_batteries;
            Self {
                next, proposals: vec![vec![0.0; m]; scenarios.len()], scenarios,
                prior_stock: vec![None; m], action: vec![0.0; m],
            }
        }

        fn score(
            &mut self, challenge: &Challenge, state: &State, cache: &VoltCache,
            forecast: &NextStepRecourse, hp: &TrackHp, first: &[f64],
        ) -> f64 {
            use tig_challenges::energy_arbitrage::constants as market;
            let t = self.next.time_step;
            for (i, b) in challenge.batteries.iter().enumerate() {
                let soc = b.apply_action_to_soc(first[i], state.socs[i]);
                if self.prior_stock[i] == Some(soc.to_bits()) {
                    continue;
                }
                self.prior_stock[i] = Some(soc.to_bits());
                let (lo, hi) = pilot_action_bounds(b, soc);
                self.next.socs[i] = soc;
                self.next.action_bounds[i] = (lo, hi);
                let row = &cache.dp[i][cache.cluster_map[t + 1]];
                let span = (b.soc_max_mwh - b.soc_min_mwh).max(1e-9);
                let degradation = (market::DELTA_T / b.capacity_mwh).powi(2);
                for ((_, prices), actions) in self.scenarios.iter().zip(&mut self.proposals) {
                    let price = prices[b.node];
                    actions[i] = if hp.next_redispatch == 0 {
                        dp_analytic_argmax(b, price, soc, lo, hi, row, row.len(), span, degradation)
                    } else {
                        let (left, right, fraction) = dp_interp_idx(b, soc, 0.0, row.len(), span);
                        let mut best_value = (1.0 - fraction) * row[left] + fraction * row[right];
                        let mut result = 0.0;
                        for (low, high, sign) in [(lo, 0.0, -1.0), (0.0, hi, 1.0)] {
                            if let Some((u, value)) = best_soc_interval(b, price, soc, low, high, row, sign) {
                                if value > best_value + 1e-10 {
                                    best_value = value;
                                    result = u;
                                }
                            }
                        }
                        result
                    };
                }
            }

            let mut score = challenge.compute_profit(state, first);
            for ((weight, prices), proposal) in self.scenarios.iter().zip(&self.proposals) {
                self.next.rt_prices.clone_from(prices);
                self.action.copy_from_slice(proposal);
                run_deflator(challenge, &self.next, cache, hp, &forecast.flows[t], &mut self.action);
                if hp.next_redispatch == 2 && self.action != *proposal {
                    rebalance_projected(challenge, &self.next, cache, hp, &forecast.flows[t], &mut self.action);
                }
                let value: f64 = self.action.iter().enumerate()
                    .map(|(i, &u)| eval_profit(challenge, &self.next, cache, i, u)).sum();
                score += weight * value;
            }
            score
        }
    }

    fn rebalance_projected(
        challenge: &Challenge, state: &State, cache: &VoltCache, hp: &TrackHp,
        flows_base: &[f64], actions: &mut [f64],
    ) {
        let mut flows = flows_base.to_vec();
        for (i, &u) in actions.iter().enumerate() {
            for &(line, pt) in &cache.b_to_lines[i] {
                flows[line] += pt * u;
            }
        }
        let next = cache.cluster_map[state.time_step + 1];
        for (i, b) in challenge.batteries.iter().enumerate() {
            let (mut lo, mut hi) = state.action_bounds[i];
            let original = actions[i];
            for &(line, pt) in &cache.b_to_lines[i] {
                let limit = challenge.network.flow_limits[line] - hp.flow_margin;
                let others = flows[line] - pt * original;
                let a = (-limit - others) / pt;
                let b = (limit - others) / pt;
                lo = lo.max(a.min(b));
                hi = hi.min(a.max(b));
            }
            if lo > hi {
                continue;
            }
            let mut chosen = original;
            let mut value = eval_profit(challenge, state, cache, i, original);
            let row = &cache.dp[i][next];
            let price = state.rt_prices[b.node];
            let soc = state.socs[i];
            for (low, high, sign) in [(lo, hi.min(0.0), -1.0), (lo.max(0.0), hi, 1.0)] {
                if let Some((u, candidate)) = best_soc_interval(b, price, soc, low, high, row, sign) {
                    if candidate > value + 1e-8 {
                        chosen = u;
                        value = candidate;
                    }
                }
            }
            let change = chosen - original;
            if change.abs() > 1e-9 {
                actions[i] = chosen;
                for &(line, pt) in &cache.b_to_lines[i] {
                    flows[line] += pt * change;
                }
            }
        }
    }

    fn short_window_rollout(
        challenge: &Challenge, state: &State, cache: &VoltCache, forecast: &NextStepRecourse,
        hp: &TrackHp, first: &[f64], horizon: usize,
    ) -> f64 {
        use tig_challenges::energy_arbitrage::constants as market;
        let t0 = state.time_step;
        let mut average = 0.0;
        for scenario in 0..hp.rough_paths {
            let mut projected = state.clone();
            let mut value = challenge.compute_profit(state, first);
            for (i, b) in challenge.batteries.iter().enumerate() {
                projected.socs[i] = b.apply_action_to_soc(first[i], state.socs[i]);
            }
            let mut action = vec![0.0; challenge.num_batteries];
            for ahead in 1..horizon {
                let t = t0 + ahead;
                projected.time_step = t;
                projected.exogenous_injections.clone_from(&challenge.exogenous_injections[t]);
                projected.rt_prices.clone_from(&challenge.market.day_ahead_prices[t]);
                // The three nonzero Walsh patterns give independent pairs of
                // future +/- common shocks for a four-point window.
                let shock = if hp.rough_paths == 1 {
                    0.0
                } else if (scenario & ahead).count_ones() % 2 == 0 {
                    -1.0
                } else {
                    1.0
                };
                for (i, b) in challenge.batteries.iter().enumerate() {
                    let dt = market::DELTA_T;
                    let (center, spread) = forecast.prices[t][i];
                    let price = (center + shock * spread).clamp(market::LAMBDA_MIN, market::LAMBDA_MAX);
                    projected.rt_prices[b.node] = price;
                    let soc = projected.socs[i];
                    let charge = b.power_charge_mw.min((b.soc_max_mwh - soc).max(0.0) / (dt * b.efficiency_charge));
                    let discharge = b.power_discharge_mw.min((soc - b.soc_min_mwh).max(0.0) * b.efficiency_discharge / dt);
                    projected.action_bounds[i] = (-charge, discharge);
                    let row = &cache.dp[i][cache.cluster_map[t + 1]];
                    let span = (b.soc_max_mwh - b.soc_min_mwh).max(1e-9);
                    action[i] = dp_analytic_argmax(
                        b, price, soc, -charge, discharge, row, row.len(), span, (dt / b.capacity_mwh).powi(2),
                    );
                }
                run_deflator(challenge, &projected, cache, hp, &forecast.flows[t], &mut action);
                value += challenge.compute_profit(&projected, &action);
                for (i, b) in challenge.batteries.iter().enumerate() {
                    projected.socs[i] = b.apply_action_to_soc(action[i], projected.socs[i]);
                }
            }
            value += challenge.batteries.iter().enumerate().map(|(i, b)| {
                block_inventory_value(cache, i, t0 + horizon, b, projected.socs[i])
            }).sum::<f64>();
            average += value / hp.rough_paths as f64;
        }
        average
    }

    fn improve_short_window(
        challenge: &Challenge, state: &State, cache: &VoltCache, hp: &TrackHp,
        flows: &[f64], action: &mut [f64],
    ) {
        let Some(forecast) = cache.recourse.as_ref() else { return; };
        let t = state.time_step;
        let horizon = (challenge.num_steps - t).min(hp.rough_window);
        if horizon < 2 || t % hp.rough_stride != 0
            || (t + 1..t + horizon).all(|next| forecast.possible_lines[next].is_empty())
        {
            return;
        }
        let Some(candidate) = short_window_candidate(challenge, state, cache, forecast, hp, flows, horizon) else {
            return;
        };
        if action.iter().zip(&candidate).all(|(&a, &b)| (a - b).abs() <= 1e-8) {
            return;
        }
        let injection = challenge.compute_total_injections(state, &candidate);
        let flows = challenge.network.compute_flows(&injection);
        if challenge.network.verify_flows(&flows).is_err() {
            return;
        }
        let mut conditional = (horizon == 2 && (hp.next_price_rule > 0 || hp.next_redispatch > 0))
            .then(|| ConditionalRollout::new(challenge, state, forecast, hp));
        let mut two_step = if conditional.is_none() && horizon == 2 && hp.rough_paths == 4 {
            Some(TwoStepRollout::new(challenge, state, forecast))
        } else {
            None
        };
        let mut score = |a: &[f64]| {
            if let Some(sweep) = conditional.as_mut() {
                sweep.score(challenge, state, cache, forecast, hp, a)
            } else if let Some(sweep) = two_step.as_mut() {
                sweep.score(challenge, state, cache, forecast, hp, a)
            } else {
                short_window_rollout(challenge, state, cache, forecast, hp, a, horizon)
            }
        };
        let reference_window = score(action);
        let reference_now: Vec<f64> = action.iter().enumerate()
            .map(|(i, &u)| eval_profit(challenge, state, cache, i, u)).collect();
        let mut best_value = 1e-8;
        let mut best_fraction = 0.0;
        let mut trial = vec![0.0; action.len()];
        for part in 1..=hp.rough_line_segments {
            let fraction = part as f64 / hp.rough_line_segments as f64;
            for i in 0..trial.len() {
                trial[i] = if part == hp.rough_line_segments { candidate[i] } else {
                    action[i] + fraction * (candidate[i] - action[i])
                };
            }
            let immediate_delta: f64 = trial.iter().zip(&reference_now).enumerate().map(|(i, (&u, &old))|
                eval_profit(challenge, state, cache, i, u) - old
            ).sum();
            let window_delta = score(&trial) - reference_window;
            let value = (1.0 - hp.rough_strength) * immediate_delta + hp.rough_strength * window_delta;
            if value > best_value {
                best_value = value;
                best_fraction = fraction;
            }
        }
        if best_fraction == 1.0 {
            action.copy_from_slice(&candidate);
        } else if best_fraction > 0.0 {
            // Convex interpolation preserves the current network and power constraints.
            for (a, b) in action.iter_mut().zip(&candidate) { *a += best_fraction * (b - *a); }
        }
    }

    #[inline(always)]
    fn row_sub(row: &mut [f64], prow: &[f64], f: f64) {
        let n = row.len().min(prow.len());
        let m = n - n % 8;
        let (r8, rr) = row[..n].split_at_mut(m);
        let (p8, pr) = prow[..n].split_at(m);
        for (rc, pc) in r8.chunks_exact_mut(8).zip(p8.chunks_exact(8)) {
            let rc: &mut [f64; 8] = rc.try_into().unwrap();
            let pc: &[f64; 8] = pc.try_into().unwrap();
            for j in 0..8 { rc[j] -= f * pc[j]; }
        }
        for (r, &pv) in rr.iter_mut().zip(pr) { *r -= f * pv; }
    }

    fn solve_bounded_lp(a: &[Vec<f64>], b: &[f64], sb: &[f64], c: &[f64], ub: &[f64]) -> Option<(Vec<f64>, Vec<f64>)> {
        const TOL: f64 = 1e-9;
        const PIV: f64 = 1e-10;
        let r = a.len();
        let n = c.len();
        if r == 0 {
            let x = (0..n).map(|j| if ub[j] > 0.0 && c[j] > TOL { ub[j] } else { 0.0 }).collect();
            return Some((x, Vec::new()));
        }
        let nc = n + r;
        let mut t = vec![0.0f64; r * nc];
        for i in 0..r {
            t[i * nc..i * nc + n].copy_from_slice(&a[i][..n]);
            t[i * nc + n + i] = 1.0;
        }
        let mut d: Vec<f64> = (0..nc).map(|j| if j < n { c[j] } else { 0.0 }).collect();
        let ubx: Vec<f64> = (0..nc).map(|j| if j < n { ub[j] } else { sb[j - n] }).collect();
        let mut xb: Vec<f64> = b.to_vec();
        for i in 0..r {
            if xb[i] < -TOL || xb[i] > sb[i] + TOL {
                return None;
            }
        }
        let mut basis: Vec<usize> = (0..r).map(|i| n + i).collect();
        let mut is_basic = vec![false; nc];
        for i in 0..r {
            is_basic[n + i] = true;
        }
        let mut at_upper = vec![false; nc];
        let max_iter = 60 * (nc + 1) + 200;
        let mut prow_buf: Vec<f64> = Vec::with_capacity(nc);
        let mut col_buf: Vec<f64> = Vec::with_capacity(r);
        let mut nz_i: Vec<usize> = Vec::new();
        let mut nz_f: Vec<f64> = Vec::new();
        let mut degenerate = 0usize;
        let mut bland = false;
        let mut converged = false;
        for _ in 0..max_iter {
            let mut enter: Option<usize> = None;
            if bland {
                for j in 0..nc {
                    if is_basic[j] || ubx[j] <= 0.0 {
                        continue;
                    }
                    let gain = if at_upper[j] { -d[j] } else { d[j] };
                    if gain > TOL {
                        enter = Some(j);
                        break;
                    }
                }
            } else {
                let mut best = TOL;
                let mut ent = usize::MAX;
                let (ib, ub_, au, dd) = (&is_basic[..nc], &ubx[..nc], &at_upper[..nc], &d[..nc]);
                let m8 = nc - nc % 8;
                let mut j0 = 0;
                unsafe {
                    while j0 < m8 {
                        for q in 0..8 {
                            let j = j0 + q;
                            let dj = *dd.get_unchecked(j);
                            let nd = -dj;
                            let gain = if *au.get_unchecked(j) { nd } else { dj };
                            let take = !(*ib.get_unchecked(j) | (*ub_.get_unchecked(j) <= 0.0)) & (gain > best);
                            ent = if take { j } else { ent };
                            best = if take { gain } else { best };
                        }
                        j0 += 8;
                    }
                }
                for j in m8..nc {
                    let nd = -dd[j];
                    let gain = if au[j] { nd } else { dd[j] };
                    let take = !(ib[j] | (ub_[j] <= 0.0)) & (gain > best);
                    ent = if take { j } else { ent };
                    best = if take { gain } else { best };
                }
                if ent != usize::MAX { enter = Some(ent); }
            }
            let Some(j) = enter else {
                converged = true;
                break;
            };
            let dir = if at_upper[j] { -1.0 } else { 1.0 };
            let mut theta = ubx[j];
            let mut leave: Option<(usize, bool)> = None;
            if !bland {
                let (xs, bs) = (&xb[..r], &basis[..r]);
                let mut li = usize::MAX;
                let mut lup = false;
                for i in 0..r {
                    let (tij, ubb) = unsafe { (*t.get_unchecked(i * nc + j), *ubx.get_unchecked(bs[i])) };
                    let alpha = tij * dir;
                    let x = xs[i];
                    let thp = (x / alpha).max(0.0);
                    let thn = ((ubb - x) / (-alpha)).max(0.0);
                    let pos = alpha > PIV;
                    let neg = alpha < -PIV;
                    let th = super::super::wide::sel(pos, thp, thn);
                    let take = (pos | neg) & (th < theta);
                    theta = super::super::wide::sel(take, th, theta);
                    li = if take { i } else { li };
                    lup = if take { neg } else { lup };
                }
                if li != usize::MAX {
                    leave = Some((li, lup));
                }
            } else {
            for i in 0..r {
                let alpha = t[i * nc + j] * dir;
                if alpha > PIV {
                    let th = (xb[i] / alpha).max(0.0);
                    if th < theta || (bland && th == theta && leave.map_or(false, |(li, _)| basis[i] < basis[li])) {
                        theta = th;
                        leave = Some((i, false));
                    }
                } else if alpha < -PIV {
                    let th = ((ubx[basis[i]] - xb[i]) / (-alpha)).max(0.0);
                    if th < theta || (bland && th == theta && leave.map_or(false, |(li, _)| basis[i] < basis[li])) {
                        theta = th;
                        leave = Some((i, true));
                    }
                }
            }
            }
            if theta <= 1e-13 {
                degenerate += 1;
                if degenerate > 30 {
                    bland = true;
                }
            } else {
                degenerate = 0;
            }
            for (i, x) in xb[..r].iter_mut().enumerate() {
                *x -= unsafe { *t.get_unchecked(i * nc + j) } * dir * theta;
            }
            match leave {
                None => {
                    at_upper[j] = !at_upper[j];
                }
                Some((rr, up)) => {
                    let p = t[rr * nc + j];
                    let inv = 1.0 / p;
                    super::super::wide::scale(&mut t[rr * nc..rr * nc + nc], inv);
                    prow_buf.clear();
                    prow_buf.extend_from_slice(&t[rr * nc..rr * nc + nc]);
                    col_buf.clear();
                    col_buf.resize(r, 0.0);
                    for (i, cv) in col_buf.iter_mut().enumerate() {
                        let v = unsafe { *t.get_unchecked(i * nc + j) };
                        *cv = if i == rr { 0.0 } else { v };
                    }
                    super::super::wide::nonzeros(&col_buf, &mut nz_i, &mut nz_f);
                    super::super::wide::rows_sub(&mut t, nc, &nz_i, &nz_f, &prow_buf);
                    let f = d[j];
                    if f != 0.0 { row_sub(&mut d, &prow_buf, f); }
                    let old = basis[rr];
                    xb[rr] = (if at_upper[j] { ubx[j] } else { 0.0 }) + dir * theta;
                    is_basic[old] = false;
                    at_upper[old] = up;
                    is_basic[j] = true;
                    at_upper[j] = false;
                    basis[rr] = j;
                }
            }
        }
        if !converged {
            return None;
        }
        let mut x = vec![0.0f64; nc];
        for j in 0..nc {
            if !is_basic[j] && at_upper[j] {
                x[j] = ubx[j];
            }
        }
        for i in 0..r {
            x[basis[i]] = xb[i].clamp(0.0, ubx[basis[i]]);
        }
        let y: Vec<f64> = (0..r).map(|i| -d[n + i]).collect();
        x.truncate(n);
        Some((x, y))
    }

    #[derive(Clone, Copy)]
    struct DpLevel {
        soc: f64,
        u_min: f64,
        u_max: f64,
        lam_i0: usize,
        z: (usize, usize, f64),
        c: (usize, usize, f64),
        d: (usize, usize, f64),
    }

    #[inline]
    fn dp_interp_idx(
        bat: &Battery, soc: f64, u: f64, soc_levels: usize, soc_span: f64,
    ) -> (usize, usize, f64) {
        let dt = 0.25_f64;
        let next_soc = if u < 0.0 {
            soc + bat.efficiency_charge * (-u) * dt
        } else {
            soc - u / bat.efficiency_discharge.max(1e-9) * dt
        };
        let next_soc = next_soc.clamp(bat.soc_min_mwh, bat.soc_max_mwh);
        let idx_f = (next_soc - bat.soc_min_mwh) / soc_span * ((soc_levels - 1) as f64);
        let idx0 = (idx_f as isize).max(0) as usize;
        let i0 = idx0.min(soc_levels - 1);
        let i1 = (idx0 + 1).min(soc_levels - 1);
        let frac = (idx_f - idx0 as f64).clamp(0.0, 1.0);
        (i0, i1, frac)
    }

    fn dp_level(
        bat: &Battery, soc: f64, u_min: f64, u_max: f64, soc_levels: usize, soc_span: f64,
    ) -> DpLevel {
        let lam_i0 = if soc_levels > 1 {
            let idx_f = (soc - bat.soc_min_mwh) / soc_span * ((soc_levels - 1) as f64);
            (idx_f as usize).min(soc_levels - 2)
        } else { 0 };
        DpLevel {
            soc,
            u_min,
            u_max,
            lam_i0,
            z: dp_interp_idx(bat, soc, 0.0, soc_levels, soc_span),
            c: dp_interp_idx(bat, soc, u_min, soc_levels, soc_span),
            d: dp_interp_idx(bat, soc, u_max, soc_levels, soc_span),
        }
    }

    fn dp_analytic_max_pre(
        bat: &Battery,
        p: f64,
        lv: &DpLevel,
        v_next: &[f64],
        soc_levels: usize,
        soc_span: f64,
        deg_coeff: f64,
    ) -> f64 {
        let dt = 0.25_f64;
        let soc = lv.soc;
        let u_min = lv.u_min;
        let u_max = lv.u_max;

        let lambda = if soc_levels > 1 {
            let delta_soc = soc_span / ((soc_levels - 1) as f64);
            (v_next[lv.lam_i0 + 1] - v_next[lv.lam_i0]) / delta_soc
        } else { 0.0 };

        let profit_of = |u: f64| -> f64 {
            let abs_u = u.abs();
            u * p * dt - 0.25 * abs_u * dt - deg_coeff * u * u
        };
        let eval_pre = |u: f64, ix: (usize, usize, f64)| -> f64 {
            profit_of(u) + v_next[ix.0] * (1.0 - ix.2) + v_next[ix.1] * ix.2
        };
        let eval = |u: f64| -> f64 {
            let ix = dp_interp_idx(bat, soc, u, soc_levels, soc_span);
            profit_of(u) + v_next[ix.0] * (1.0 - ix.2) + v_next[ix.1] * ix.2
        };

        let mut best = eval_pre(0.0, lv.z);

        if u_min < 0.0 {
            let u_hi = 0.0_f64.min(u_max);
            if u_min < u_hi {
                let b_c = dt * (lambda * bat.efficiency_charge - p - 0.25);
                let x_star = if deg_coeff > 1e-30 { b_c / (2.0 * deg_coeff) } else { -u_min };
                let cand = (-x_star.clamp(0.0, -u_min)).clamp(u_min, u_hi);
                let v = eval(cand); if v > best { best = v; }
                let v = eval_pre(u_min, lv.c); if v > best { best = v; }
            }
        }

        if u_max > 0.0 {
            let u_lo = 0.0_f64.max(u_min);
            if u_lo < u_max {
                let eff_d = bat.efficiency_discharge.max(1e-9);
                let b_d = dt * (p - 0.25 - lambda / eff_d);
                let x_star = if deg_coeff > 1e-30 { b_d / (2.0 * deg_coeff) } else { u_max };
                let cand = x_star.clamp(u_lo, u_max);
                let v = eval(cand); if v > best { best = v; }
                let v = eval_pre(u_max, lv.d); if v > best { best = v; }
            }
        }

        if best == f64::NEG_INFINITY { 0.0 } else { best }
    }

    #[inline(always)]
    fn dp_analytic_max(
        bat: &Battery,
        p_buy: f64, p_sell: f64,
        soc: f64, u_min: f64, u_max: f64,
        v_next: &[f64],
        soc_levels: usize, soc_span: f64,
        deg_coeff: f64,
    ) -> f64 {
        if (soc_levels >= 2) & (v_next.len() >= soc_levels) & (bat.soc_min_mwh <= bat.soc_max_mwh) {
            dp_analytic_max_fast(bat, p_buy, p_sell, soc, u_min, u_max, &v_next[..soc_levels], soc_span, deg_coeff)
        } else {
            dp_analytic_max_ref(bat, p_buy, p_sell, soc, u_min, u_max, v_next, soc_levels, soc_span, deg_coeff)
        }
    }

    #[inline(always)]
    fn dp_analytic_max_fast(
        bat: &Battery,
        p_buy: f64, p_sell: f64,
        soc: f64, u_min: f64, u_max: f64,
        v_next: &[f64],
        soc_span: f64,
        deg_coeff: f64,
    ) -> f64 {
        let dt = 0.25_f64;
        let soc_levels = v_next.len();
        let last = soc_levels - 1;
        let lvl1 = last as f64;
        let (smin, smax) = (bat.soc_min_mwh, bat.soc_max_mwh);
        let eff_c = bat.efficiency_charge;
        let eff_dm = bat.efficiency_discharge.max(1e-9);

        let lambda = {
            let idx_f = (soc - smin) / soc_span * lvl1;
            let idx0 = (idx_f as usize).min(soc_levels - 2);
            let delta_soc = soc_span / lvl1;
            let (a, b) = unsafe { (*v_next.get_unchecked(idx0 + 1), *v_next.get_unchecked(idx0)) };
            (a - b) / delta_soc
        };

        let eval = |u: f64| -> f64 {
            let price = if u > 0.0 { p_sell } else { p_buy };
            let abs_u = u.abs();
            let profit = u * price * dt - 0.25 * abs_u * dt - deg_coeff * u * u;
            let soc_c = soc + eff_c * (-u) * dt;
            let soc_d = soc - u / eff_dm * dt;
            let next_soc = super::super::wide::sel(u < 0.0, soc_c, soc_d);
            let next_soc = if next_soc < smin { smin } else { next_soc };
            let next_soc = if next_soc > smax { smax } else { next_soc };
            let idx_f = (next_soc - smin) / soc_span * lvl1;
            let idx0 = (idx_f as isize).max(0) as usize;
            let i0 = idx0.min(last);
            let i1 = (idx0 + 1).min(last);
            let fr = idx_f - idx0 as f64;
            let fr = if fr < 0.0 { 0.0 } else { fr };
            let frac = if fr > 1.0 { 1.0 } else { fr };
            let (v0, v1) = unsafe { (*v_next.get_unchecked(i0), *v_next.get_unchecked(i1)) };
            profit + v0 * (1.0 - frac) + v1 * frac
        };

        let mut best = eval(0.0);

        let u_hi = 0.0_f64.min(u_max);
        let c_on = (u_min < 0.0) & (u_min < u_hi);
        {
            let b_c = dt * (lambda * eff_c - p_buy - 0.25);
            let xs = b_c / (2.0 * deg_coeff);
            let nu = -u_min;
            let x_star = super::super::wide::sel(deg_coeff > 1e-30, xs, nu);
            let x = if x_star < 0.0 { 0.0 } else { x_star };
            let x = if x > nu { nu } else { x };
            let x = -x;
            let x = if x < u_min { u_min } else { x };
            let cand = if x > u_hi { u_hi } else { x };
            let v = eval(cand);
            let take = c_on & (v > best);
            best = if take { v } else { best };
            let v = eval(u_min);
            let take = c_on & (v > best);
            best = if take { v } else { best };
        }

        let u_lo = 0.0_f64.max(u_min);
        let d_on = (u_max > 0.0) & (u_lo < u_max);
        {
            let b_d = dt * (p_sell - 0.25 - lambda / eff_dm);
            let xs = b_d / (2.0 * deg_coeff);
            let x_star = super::super::wide::sel(deg_coeff > 1e-30, xs, u_max);
            let x = if x_star < u_lo { u_lo } else { x_star };
            let cand = if x > u_max { u_max } else { x };
            let v = eval(cand);
            let take = d_on & (v > best);
            best = if take { v } else { best };
            let v = eval(u_max);
            let take = d_on & (v > best);
            best = if take { v } else { best };
        }

        if best == f64::NEG_INFINITY { 0.0 } else { best }
    }

    fn dp_atoms_partial(
        bat: &Battery, atoms: &[(f64, f64)], soc: f64, u_min: f64, u_max: f64,
        next: &[f64], span: f64, degradation: f64, levels: usize,
    ) -> f64 {
        const DT: f64 = 0.25;
        let value = |power: f64| {
            let (i, j, fraction) = dp_interp_idx(bat, soc, power, next.len(), span);
            let inventory = next[i] * (1.0 - fraction) + next[j] * fraction;
            let expense = 0.25 * power.abs() * DT + degradation * power * power;
            (power * DT, inventory - expense)
        };
        let mut entries = [(0.0, 0.0); 9];
        entries[0] = value(0.0);
        for part in 1..=levels {
            let fraction = part as f64 / levels as f64;
            entries[2 * part - 1] = value(u_min * fraction);
            entries[2 * part] = value(u_max * fraction);
        }
        atoms.iter().map(|&(price, weight)| {
            let best = entries[..=2 * levels].iter().map(|&(energy, intercept)| {
                energy * price + intercept
            }).fold(f64::NEG_INFINITY, f64::max);
            weight * best
        }).sum()
    }

    #[inline(always)]
    fn dp_atoms_three_actions(
        bat: &Battery,
        atoms: &[(f64, f64)],
        soc: f64, u_min: f64, u_max: f64,
        v_next: &[f64],
        soc_span: f64,
        deg_coeff: f64,
    ) -> f64 {
        let dt = 0.25_f64;
        let soc_levels = v_next.len();
        let interp = |u: f64| -> (f64, f64) {
            let (i0, i1, frac) = dp_interp_idx(bat, soc, u, soc_levels, soc_span);
            (v_next[i0] * (1.0 - frac), v_next[i1] * frac)
        };
        let profit = |u: f64, price: f64| -> f64 {
            let abs_u = u.abs();
            u * price * dt - 0.25 * abs_u * dt - deg_coeff * u * u
        };

        let (z0, z1) = interp(0.0);
        let (c0, c1) = interp(u_min);
        let (d0, d1) = interp(u_max);

        let mut val_sum = 0.0_f64;
        for &(p, w) in atoms {
            let mut best = profit(0.0, p) + z0 + z1;
            let v = profit(u_min, p) + c0 + c1;
            if v > best { best = v; }
            let v = profit(u_max, p) + d0 + d1;
            if v > best { best = v; }
            let r = if best == f64::NEG_INFINITY { 0.0 } else { best };
            val_sum += w * r;
        }
        val_sum
    }

    #[inline(always)]
    fn dp_atoms_fast(
        bat: &Battery,
        atoms: &[(f64, f64)],
        soc: f64, u_min: f64, u_max: f64,
        v_next: &[f64],
        soc_span: f64,
        deg_coeff: f64,
    ) -> f64 {
        use super::super::wide::sel;
        let dt = 0.25_f64;
        let soc_levels = v_next.len();
        let last = soc_levels - 1;
        let lvl1 = last as f64;
        let (smin, smax) = (bat.soc_min_mwh, bat.soc_max_mwh);
        let eff_c = bat.efficiency_charge;
        let eff_dm = bat.efficiency_discharge.max(1e-9);

        let lambda = {
            let idx_f = (soc - smin) / soc_span * lvl1;
            let idx0 = (idx_f as usize).min(soc_levels - 2);
            let delta_soc = soc_span / lvl1;
            let (a, b) = unsafe { (*v_next.get_unchecked(idx0 + 1), *v_next.get_unchecked(idx0)) };
            (a - b) / delta_soc
        };

        let interp = |u: f64| -> (f64, f64) {
            let soc_c = soc + eff_c * (-u) * dt;
            let soc_d = soc - u / eff_dm * dt;
            let next_soc = sel(u < 0.0, soc_c, soc_d);
            let next_soc = if next_soc < smin { smin } else { next_soc };
            let next_soc = if next_soc > smax { smax } else { next_soc };
            let idx_f = (next_soc - smin) / soc_span * lvl1;
            let idx0 = (idx_f as isize).max(0) as usize;
            let i0 = idx0.min(last);
            let i1 = (idx0 + 1).min(last);
            let fr = idx_f - idx0 as f64;
            let fr = if fr < 0.0 { 0.0 } else { fr };
            let frac = if fr > 1.0 { 1.0 } else { fr };
            let (v0, v1) = unsafe { (*v_next.get_unchecked(i0), *v_next.get_unchecked(i1)) };
            (v0 * (1.0 - frac), v1 * frac)
        };
        let profit = |u: f64, price: f64| -> f64 {
            let abs_u = u.abs();
            u * price * dt - 0.25 * abs_u * dt - deg_coeff * u * u
        };

        let (z0, z1) = interp(0.0);
        let (c0, c1) = interp(u_min);
        let (d0, d1) = interp(u_max);
        let u_hi = 0.0_f64.min(u_max);
        let c_on = (u_min < 0.0) & (u_min < u_hi);
        let u_lo = 0.0_f64.max(u_min);
        let d_on = (u_max > 0.0) & (u_lo < u_max);
        let nu = -u_min;
        let deg_on = deg_coeff > 1e-30;

        let mut val_sum = 0.0_f64;
        for &(p, w) in atoms {
            let mut best = profit(0.0, p) + z0 + z1;
            {
                let b_c = dt * (lambda * eff_c - p - 0.25);
                let xs = b_c / (2.0 * deg_coeff);
                let x_star = sel(deg_on, xs, nu);
                let x = if x_star < 0.0 { 0.0 } else { x_star };
                let x = if x > nu { nu } else { x };
                let x = -x;
                let x = if x < u_min { u_min } else { x };
                let cand = if x > u_hi { u_hi } else { x };
                let (a, b) = interp(cand);
                let v = profit(cand, p) + a + b;
                best = if c_on & (v > best) { v } else { best };
                let v = profit(u_min, p) + c0 + c1;
                best = if c_on & (v > best) { v } else { best };
            }
            {
                let b_d = dt * (p - 0.25 - lambda / eff_dm);
                let xs = b_d / (2.0 * deg_coeff);
                let x_star = sel(deg_on, xs, u_max);
                let x = if x_star < u_lo { u_lo } else { x_star };
                let cand = if x > u_max { u_max } else { x };
                let (a, b) = interp(cand);
                let v = profit(cand, p) + a + b;
                best = if d_on & (v > best) { v } else { best };
                let v = profit(u_max, p) + d0 + d1;
                best = if d_on & (v > best) { v } else { best };
            }
            let r = if best == f64::NEG_INFINITY { 0.0 } else { best };
            val_sum += w * r;
        }
        val_sum
    }

    fn dp_analytic_max_ref(
        bat: &Battery,
        p_buy: f64, p_sell: f64,
        soc: f64, u_min: f64, u_max: f64,
        v_next: &[f64],
        soc_levels: usize, soc_span: f64,
        deg_coeff: f64,
    ) -> f64 {
        let dt = 0.25_f64;

        let lambda = if soc_levels > 1 {
            let idx_f = (soc - bat.soc_min_mwh) / soc_span * ((soc_levels - 1) as f64);
            let idx0 = (idx_f as usize).min(soc_levels - 2);
            let delta_soc = soc_span / ((soc_levels - 1) as f64);
            (v_next[idx0 + 1] - v_next[idx0]) / delta_soc
        } else { 0.0 };

        let eval = |u: f64| -> f64 {
            let price = if u > 0.0 { p_sell } else { p_buy };
            let abs_u = u.abs();
            let profit = u * price * dt - 0.25 * abs_u * dt - deg_coeff * u * u;
            let next_soc = if u < 0.0 {
                soc + bat.efficiency_charge * (-u) * dt
            } else {
                soc - u / bat.efficiency_discharge.max(1e-9) * dt
            };
            let next_soc = next_soc.clamp(bat.soc_min_mwh, bat.soc_max_mwh);
            let idx_f = (next_soc - bat.soc_min_mwh) / soc_span * ((soc_levels - 1) as f64);
            let idx0 = (idx_f as isize).max(0) as usize;
            let i0 = idx0.min(soc_levels - 1);
            let i1 = (idx0 + 1).min(soc_levels - 1);
            let frac = (idx_f - idx0 as f64).clamp(0.0, 1.0);
            profit + v_next[i0] * (1.0 - frac) + v_next[i1] * frac
        };

        let mut best = eval(0.0);

        if u_min < 0.0 {
            let u_hi = 0.0_f64.min(u_max);
            if u_min < u_hi {
                let b_c = dt * (lambda * bat.efficiency_charge - p_buy - 0.25);
                let x_star = if deg_coeff > 1e-30 { b_c / (2.0 * deg_coeff) } else { -u_min };
                let cand = (-x_star.clamp(0.0, -u_min)).clamp(u_min, u_hi);
                let v = eval(cand); if v > best { best = v; }
                let v = eval(u_min); if v > best { best = v; }
            }
        }

        if u_max > 0.0 {
            let u_lo = 0.0_f64.max(u_min);
            if u_lo < u_max {
                let eff_d = bat.efficiency_discharge.max(1e-9);
                let b_d = dt * (p_sell - 0.25 - lambda / eff_d);
                let x_star = if deg_coeff > 1e-30 { b_d / (2.0 * deg_coeff) } else { u_max };
                let cand = x_star.clamp(u_lo, u_max);
                let v = eval(cand); if v > best { best = v; }
                let v = eval(u_max); if v > best { best = v; }
            }
        }

        if best == f64::NEG_INFINITY { 0.0 } else { best }
    }

    #[inline]
    fn asca_lambda(v_table: &[f64], soc: f64, soc_min: f64, soc_span: f64, soc_levels: usize) -> f64 {
        if soc_levels < 2 { return 0.0; }
        let idx_f = (soc - soc_min) / soc_span * ((soc_levels - 1) as f64);
        let idx0 = (idx_f as usize).min(soc_levels - 2);
        let delta_soc = soc_span / ((soc_levels - 1) as f64);
        (v_table[idx0 + 1] - v_table[idx0]) / delta_soc.max(1e-12)
    }

    #[inline]
    fn dp_analytic_argmax(
        bat: &Battery,
        p_da: f64,
        soc: f64, u_min: f64, u_max: f64,
        v_next: &[f64],
        soc_levels: usize, soc_span: f64,
        deg_coeff: f64,
    ) -> f64 {
        let dt = 0.25_f64;
        let lambda = if soc_levels > 1 {
            let idx_f = (soc - bat.soc_min_mwh) / soc_span * ((soc_levels - 1) as f64);
            let idx0 = (idx_f as usize).min(soc_levels - 2);
            let delta_soc = soc_span / ((soc_levels - 1) as f64);
            (v_next[idx0 + 1] - v_next[idx0]) / delta_soc.max(1e-12)
        } else { 0.0 };
        let eval_u = |u: f64| -> f64 {
            let abs_u = u.abs();
            let profit = u * p_da * dt - 0.25 * abs_u * dt - deg_coeff * u * u;
            let next_soc = if u < 0.0 {
                (soc + bat.efficiency_charge * (-u) * dt).clamp(bat.soc_min_mwh, bat.soc_max_mwh)
            } else {
                (soc - u / bat.efficiency_discharge.max(1e-9) * dt).clamp(bat.soc_min_mwh, bat.soc_max_mwh)
            };
            let idx_f = (next_soc - bat.soc_min_mwh) / soc_span * ((soc_levels - 1) as f64);
            let idx0 = (idx_f as isize).max(0) as usize;
            let i0 = idx0.min(soc_levels - 1);
            let i1 = (idx0 + 1).min(soc_levels - 1);
            let frac = (idx_f - idx0 as f64).clamp(0.0, 1.0);
            profit + v_next[i0] * (1.0 - frac) + v_next[i1] * frac
        };
        let mut best_u = 0.0_f64;
        let mut best_v = eval_u(0.0);
        if u_min < 0.0 && deg_coeff > 1e-30 {
            let u_hi = 0.0_f64.min(u_max);
            if u_min < u_hi {
                let b_c = dt * (lambda * bat.efficiency_charge - p_da - 0.25);
                let cand = (-(b_c / (2.0 * deg_coeff)).clamp(0.0, -u_min)).clamp(u_min, u_hi);
                let v = eval_u(cand); if v > best_v { best_v = v; best_u = cand; }
                let v = eval_u(u_min); if v > best_v { best_v = v; best_u = u_min; }
            }
        }
        if u_max > 0.0 && deg_coeff > 1e-30 {
            let u_lo = 0.0_f64.max(u_min);
            if u_lo < u_max {
                let eff_d = bat.efficiency_discharge.max(1e-9);
                let b_d = dt * (p_da - 0.25 - lambda / eff_d);
                let cand = (b_d / (2.0 * deg_coeff)).clamp(u_lo, u_max);
                let v = eval_u(cand); if v > best_v { best_v = v; best_u = cand; }
                let v = eval_u(u_max); if v > best_v { best_u = u_max; }
            }
        }
        best_u
    }

    #[inline]
    fn eval_profit(challenge: &Challenge, state: &State, ca: &VoltCache, b: usize, u: f64) -> f64 {
        let bat = &challenge.batteries[b];
        let node = ca.batt_nodes[b];
        let rt_price = if node < state.rt_prices.len() { state.rt_prices[node] } else { 0.0 };
        let dt = 0.25_f64;
        let abs_u = u.abs();
        let revenue = u * rt_price * dt;
        let tx = 0.25 * abs_u * dt;
        let deg_base = (abs_u * dt) / bat.capacity_mwh.max(1e-9);
        let deg = deg_base * deg_base;
        let profit = revenue - tx - deg;

        let soc = state.socs[b];
        let next_soc_raw = if u < 0.0 {
            soc + bat.efficiency_charge * (-u) * dt
        } else {
            soc - u / bat.efficiency_discharge.max(1e-9) * dt
        };
        let next_soc = next_soc_raw.clamp(bat.soc_min_mwh, bat.soc_max_mwh);

        let soc_span = (bat.soc_max_mwh - bat.soc_min_mwh).max(1e-9);
        let soc_levels = ca.dp[b][0].len();
        let idx_f = (next_soc - bat.soc_min_mwh) / soc_span * ((soc_levels - 1) as f64);
        let idx0 = (idx_f as isize).max(0) as usize;
        let idx0c = idx0.min(soc_levels - 1);
        let idx1c = (idx0 + 1).min(soc_levels - 1);
        let frac = (idx_f - idx0 as f64).clamp(0.0, 1.0);
        let t_next = ca.cluster_map.get(state.time_step + 1)
            .copied().unwrap_or(ca.dp[b].len() - 1).min(ca.dp[b].len() - 1);
        profit + ca.dp[b][t_next][idx0c] * (1.0 - frac) + ca.dp[b][t_next][idx1c] * frac
    }

    fn run_asca(
        challenge: &Challenge,
        state: &State,
        ca: &VoltCache,
        hp: &TrackHp,
        flows_base: &[f64],
        actions: &mut [f64],
    ) {
        let num_b = challenge.num_batteries;
        let num_l = challenge.network.flow_limits.len();
        let mut flows: Vec<f64> = flows_base.to_vec();
        for b in 0..num_b {
            if actions[b].abs() > 1e-12 {
                for &(l, p) in &ca.b_to_lines[b] {
                    if l < num_l { flows[l] += p * actions[b]; }
                }
            }
        }

        let mut active = vec![true; num_b];
        if hp.prune_ratio > 0.0 && num_b >= 2 {
            let cutoff = ((num_b as f64) * hp.prune_ratio) as usize;
            if cutoff > 0 {
                let mut caps: Vec<(usize, f64)> = challenge.batteries.iter().enumerate().map(|(i, b)| (i, b.capacity_mwh)).collect();
                caps.stable_order_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
                for i in 0..cutoff.min(num_b) { active[caps[i].0] = false; }
            }
        }

        let mut order: Vec<usize> = (0..num_b).filter(|&b| active[b]).collect();

        for _sweep in 0..hp.asca_iters {
            let mut footprint = vec![0.0_f64; num_b];
            for b in 0..num_b {
                if !active[b] { continue; }
                let mut fp = 1e-4;
                for &(l, p) in &ca.b_to_lines[b] {
                    let limit = challenge.network.flow_limits[l];
                    if limit > 1e-6 {
                        let utilization = flows[l].abs() / limit;
                        fp += p.abs() * utilization.powi(2) * 10.0;
                    }
                }
                footprint[b] = fp;
            }
            order.clear();
            order.extend((0..num_b).filter(|&b| active[b]));
            order.stable_order_by(|&a, &b| {
                let va = potential(challenge, state, ca, a);
                let vb = potential(challenge, state, ca, b);
                let sa = va / footprint[a];
                let sb = vb / footprint[b];
                sb.partial_cmp(&sa).unwrap_or(std::cmp::Ordering::Equal)
            });
            let mut max_change = 0.0_f64;

            for &b in &order {
                let (mut u_min, mut u_max) = state.action_bounds[b];

                for &(l, p) in &ca.b_to_lines[b] {
                    if p.abs() < 1e-9 { continue; }
                    let limit = (challenge.network.flow_limits[l] - hp.flow_margin).max(0.0);
                    let f_other = flows[l] - p * actions[b];
                    let b1 = (-limit - f_other) / p;
                    let b2 = (limit - f_other) / p;
                    let (lo, hi) = if b1 < b2 { (b1, b2) } else { (b2, b1) };
                    if lo > u_min { u_min = lo; }
                    if hi < u_max { u_max = hi; }
                }

                if u_min > u_max { u_min = actions[b]; u_max = actions[b]; }
                u_min = u_min.min(actions[b]); u_max = u_max.max(actions[b]);

                let mut best_u = actions[b];
                let mut best_v = eval_profit(challenge, state, ca, b, best_u);

                let v0 = eval_profit(challenge, state, ca, b, 0.0);
                if u_min <= 0.0 && 0.0 <= u_max && v0 > best_v { best_v = v0; best_u = 0.0; }

                let bat = &challenge.batteries[b];
                let node = ca.batt_nodes[b];
                let rt_price = if node < state.rt_prices.len() { state.rt_prices[node] } else { 0.0 };
                let deg_coeff = (0.25_f64 / bat.capacity_mwh.max(1e-9)).powi(2);
                let soc_levels = ca.dp[b][0].len();
                let soc_span = (bat.soc_max_mwh - bat.soc_min_mwh).max(1e-9);
                let t_next = ca.cluster_map.get(state.time_step + 1)
                    .copied().unwrap_or(ca.dp[b].len() - 1).min(ca.dp[b].len() - 1);
                let lambda = asca_lambda(&ca.dp[b][t_next], state.socs[b], bat.soc_min_mwh, soc_span, soc_levels);

                let dt = 0.25_f64;
                let soc_dev = if hp.lambda_track > 0.0 {
                    let soc_ref_t = ca.soc_ref[b][t_next.min(ca.soc_ref[b].len() - 1)];
                    state.socs[b] - soc_ref_t
                } else { 0.0 };

                if u_min < 0.0 {
                    let lo = u_min; let hi = 0.0_f64.min(u_max);
                    if lo < hi {
                        let eta_c = bat.efficiency_charge;
                        let b_coeff = dt * (-rt_price - 0.25 + lambda * eta_c)
                            - 2.0 * hp.lambda_track * soc_dev * eta_c * dt;
                        let deg_eff = deg_coeff + hp.lambda_track * eta_c * eta_c * dt * dt;
                        let cand = if deg_eff > 1e-30 {
                            let x = b_coeff / (2.0 * deg_eff);
                            (-x.clamp(0.0, -lo)).clamp(lo, hi)
                        } else { lo };
                        for &u in &[cand, lo] {
                            let v = eval_profit(challenge, state, ca, b, u);
                            if v > best_v { best_v = v; best_u = u; }
                        }
                    }
                }

                if u_max > 0.0 {
                    let lo = 0.0_f64.max(u_min); let hi = u_max;
                    if lo < hi {
                        let eff_d = bat.efficiency_discharge.max(1e-9);
                        let b_coeff = dt * (rt_price - 0.25 - lambda / eff_d)
                            + 2.0 * hp.lambda_track * soc_dev * dt / eff_d;
                        let deg_eff = deg_coeff + hp.lambda_track * dt * dt / (eff_d * eff_d);
                        let cand = if deg_eff > 1e-30 {
                            let x = b_coeff / (2.0 * deg_eff);
                            x.clamp(lo, hi)
                        } else { hi };
                        for &u in &[cand, hi] {
                            let v = eval_profit(challenge, state, ca, b, u);
                            if v > best_v { best_v = v; best_u = u; }
                        }
                    }
                }

                let delta = best_u - actions[b];
                if delta.abs() > 1e-6 {
                    actions[b] = best_u;
                    for &(l, p) in &ca.b_to_lines[b] { if l < num_l { flows[l] += p * delta; } }
                    if delta.abs() > max_change { max_change = delta.abs(); }
                }
            }
            if max_change < hp.convergence_tol { break; }
        }
    }

    #[inline]
    fn potential(challenge: &Challenge, state: &State, ca: &VoltCache, b: usize) -> f64 {
        let (u_lo, u_hi) = state.action_bounds[b];
        let v_lo = eval_profit(challenge, state, ca, b, u_lo);
        let v_hi = eval_profit(challenge, state, ca, b, u_hi);
        let v0 = eval_profit(challenge, state, ca, b, 0.0);
        (v_lo.max(v_hi) - v0).max(0.0)
    }

    fn run_deflator(
        challenge: &Challenge,
        state: &State,
        ca: &VoltCache,
        hp: &TrackHp,
        flows_base: &[f64],
        actions: &mut [f64],
    ) {
        let num_l = challenge.network.flow_limits.len();
        let num_b = challenge.num_batteries;

        let mut stack = [0.0_f64; 32];
        let mut heap;
        let flows = if num_l <= stack.len() {
            &mut stack[..num_l]
        } else {
            heap = vec![0.0_f64; num_l];
            heap.as_mut_slice()
        };
        for l in 0..num_l {
            let mut f = 0.0_f64;
            for &(b, imp) in &ca.ptdf_sparse[l] { f += imp * actions[b]; }
            flows[l] = flows_base[l] + f;
        }

        let mut is_safe = true;
        for _ in 0..hp.deflator_iters {
            is_safe = true;
            for l in 0..num_l {
                let limit = (challenge.network.flow_limits[l] - hp.flow_margin).max(0.0);
                if flows[l].abs() <= limit { continue; }
                is_safe = false;
                let overflow = flows[l].abs() - limit;
                let sign = flows[l].signum();

                let mut culprits: Vec<(usize, f64, f64)> = Vec::new();
                for &(b, impact) in &ca.ptdf_sparse[l] {
                    let contrib = impact * actions[b];
                    if contrib * sign > 1e-9 {
                        let val_curr = eval_profit(challenge, state, ca, b, actions[b]);
                        let val_zero = eval_profit(challenge, state, ca, b, 0.0);
                        let denom = actions[b].abs().max(1.0);
                        let roi = ((val_curr - val_zero).max(0.0)) / denom;
                        culprits.push((b, contrib, roi));
                    }
                }
                culprits.stable_order_by(|a, b| a.2.partial_cmp(&b.2).unwrap_or(std::cmp::Ordering::Equal));

                let mut remaining = overflow;
                for (b, contrib, _) in culprits {
                    if remaining <= 1e-9 { break; }
                    let contrib_abs = contrib.abs();
                    if contrib_abs < 1e-12 { continue; }
                    let reduction = contrib_abs.min(remaining);
                    let ratio = 1.0 - (reduction / contrib_abs);
                    let new_action = actions[b] * ratio;
                    let delta = new_action - actions[b];
                    actions[b] = new_action;
                    for &(ll, pp) in &ca.b_to_lines[b] { if ll < num_l { flows[ll] += pp * delta; } }
                    remaining -= reduction;
                }
            }
            if is_safe { break; }
        }

        if is_safe { return; }

        {
            let mut violated_lines = Vec::new();
            for l in 0..num_l {
                let limit = (challenge.network.flow_limits[l] - hp.flow_margin).max(0.0);
                if flows[l].abs() > limit + 1e-9 {
                    violated_lines.push(l);
                }
            }
            let mut num_incident = 0usize;
            let mut in_set = vec![false; num_b];
            for &l in &violated_lines {
                for &(b, _) in &ca.ptdf_sparse[l] {
                    if !in_set[b] { num_incident += 1; }
                    in_set[b] = true;
                }
            }
            if violated_lines.len() <= 10 && num_incident <= 50 {
                if let Some(lp_actions) = local_lp_deflator_fix(
                    challenge, state, ca, hp, flows_base, actions, &violated_lines,
                ) {
                    let profit_old: f64 = (0..num_b)
                        .map(|b| eval_profit(challenge, state, ca, b, actions[b]))
                        .sum();
                    let profit_new: f64 = (0..num_b)
                        .map(|b| eval_profit(challenge, state, ca, b, lp_actions[b]))
                        .sum();
                    if profit_new > profit_old {
                        actions.copy_from_slice(&lp_actions);
                        return;
                    }
                }
            }
        }

        let f_act: Vec<f64> = (0..num_l).map(|l| {
            let mut s = 0.0;
            for &(b, imp) in &ca.ptdf_sparse[l] { s += imp * actions[b]; }
            s
        }).collect();

        let mut beta = 1.0_f64;
        for l in 0..num_l {
            let limit = (challenge.network.flow_limits[l] - hp.flow_margin).max(0.0);
            let total = flows_base[l] + f_act[l];
            if total.abs() <= limit { continue; }
            if f_act[l].abs() < 1e-9 { continue; }
            let target = if total > 0.0 { limit } else { -limit };
            let candidate = (target - flows_base[l]) / f_act[l];
            if candidate < beta { beta = candidate; }
        }
        let beta = beta.clamp(0.0, 1.0);
        for b in 0..num_b { actions[b] *= beta; }

        for b in 0..num_b {
            let (lo, hi) = state.action_bounds[b];
            if actions[b] < lo { actions[b] = lo; }
            if actions[b] > hi { actions[b] = hi; }
        }
    }

    fn balanced_node_actions(
        challenge: &Challenge,
        state: &State,
        group: &[usize],
        actions: &[f64],
    ) -> Option<Vec<f64>> {
        if group.len() < 2 {
            return None;
        }
        let mut nonnegative = true;
        let mut nonpositive = true;
        let mut total = 0.0_f64;
        for &b in group {
            let u = *actions.get(b)?;
            let (lo, hi) = *state.action_bounds.get(b)?;
            if !u.is_finite() || !lo.is_finite() || !hi.is_finite()
                || lo > 0.0 || hi < 0.0 || u < lo || u > hi
            {
                return None;
            }
            nonnegative &= u >= 0.0;
            nonpositive &= u <= 0.0;
            total += u;
        }
        if (!nonnegative && !nonpositive) || !total.is_finite() || total == 0.0 {
            return None;
        }

        let discharge = nonnegative;
        let dt = 0.25_f64;
        let mut terms: Vec<(f64, f64, f64)> = Vec::with_capacity(group.len());
        for &b in group {
            let bat = challenge.batteries.get(b)?;
            let soc = *state.socs.get(b)?;
            if !soc.is_finite() || soc < bat.soc_min_mwh || soc > bat.soc_max_mwh {
                return None;
            }
            let (lo, hi) = state.action_bounds[b];
            let (start, rate, limit) = if discharge {
                (-soc / bat.capacity_mwh, bat.capacity_mwh * bat.efficiency_discharge / dt, hi)
            } else {
                (soc / bat.capacity_mwh, bat.capacity_mwh / (bat.efficiency_charge * dt), -lo)
            };
            terms.push((start, rate, limit));
        }
        let level = soc_water_level(&terms, total.abs())?;
        let mut balanced = Vec::with_capacity(group.len());
        for &(start, rate, limit) in &terms {
            let raw = rate * (level - start);
            if !raw.is_finite() {
                return None;
            }
            let magnitude = raw.clamp(0.0, limit);
            balanced.push(if discharge { magnitude } else { -magnitude });
        }

        for _ in 0..2 {
            let mut residual = total - balanced.iter().copied().sum::<f64>();
            if !residual.is_finite() {
                return None;
            }
            if residual == 0.0 {
                break;
            }
            for (i, &b) in group.iter().enumerate() {
                let (lo, hi) = if discharge {
                    (0.0, state.action_bounds[b].1)
                } else {
                    (state.action_bounds[b].0, 0.0)
                };
                let before = balanced[i];
                let after = (before + residual).clamp(lo, hi);
                residual -= after - before;
                balanced[i] = after;
                if residual == 0.0 {
                    break;
                }
            }
        }

        let new_total = balanced.iter().copied().sum::<f64>();
        let tolerance = 64.0 * f64::EPSILON * (1.0 + total.abs());
        if !new_total.is_finite() || (new_total - total).abs() > tolerance {
            return None;
        }
        for (&b, &u) in group.iter().zip(balanced.iter()) {
            let (lo, hi) = state.action_bounds[b];
            if !u.is_finite() || u < lo || u > hi
                || (discharge && u < 0.0) || (!discharge && u > 0.0)
            {
                return None;
            }
            let bat = &challenge.batteries[b];
            let next_soc = if u < 0.0 {
                state.socs[b] + bat.efficiency_charge * (-u) * dt
            } else {
                state.socs[b] - u * dt / bat.efficiency_discharge
            };
            if !next_soc.is_finite()
                || next_soc < bat.soc_min_mwh - constants::EPS_SOC
                || next_soc > bat.soc_max_mwh + constants::EPS_SOC
            {
                return None;
            }
        }
        Some(balanced)
    }

    fn post_deflator_refine(
        challenge: &Challenge,
        state: &State,
        ca: &VoltCache,
        hp: &TrackHp,
        flows_base: &[f64],
        actions: &mut [f64],
    ) {
        let num_b = challenge.num_batteries;
        let num_l = challenge.network.flow_limits.len();
        let margin = hp.flow_margin;

        let mut flows = vec![0.0f64; num_l];
        for l in 0..num_l {
            flows[l] = flows_base[l];
        }
        for b in 0..num_b {
            let u = actions[b];
            if u.abs() > 1e-12 {
                for &(l, p) in &ca.b_to_lines[b] {
                    if l < num_l { flows[l] += p * u; }
                }
            }
        }

        for b in 0..num_b {
            let (u_min, u_max) = state.action_bounds[b];
            let cur_u = actions[b];
            let cur_prof = eval_profit(challenge, state, ca, b, cur_u);
            let max_range = (u_max - u_min).max(1e-9);
            let deltas = [
                (0.1 * max_range).min(0.1 * (u_max - u_min).max(1.0)),
                (-0.1 * max_range).max(-0.1 * (u_max - u_min).max(1.0)),
                (0.05 * max_range).min(0.1 * (u_max - u_min).max(1.0)),
                (-0.05 * max_range).max(-0.1 * (u_max - u_min).max(1.0)),
            ];
            let mut best_u = cur_u;
            let mut best_prof = cur_prof;

            for &delta in deltas.iter() {
                let cand = (cur_u + delta).clamp(u_min, u_max);
                if (cand - cur_u).abs() < 1e-10 {
                    continue;
                }
                let mut feasible = true;
                for &(l, p) in &ca.b_to_lines[b] {
                    if l >= num_l { continue; }
                    let new_flow = flows[l] + p * (cand - cur_u);
                    let limit = (challenge.network.flow_limits[l] - margin).max(0.0);
                    if new_flow.abs() > limit {
                        feasible = false;
                        break;
                    }
                }
                if !feasible { continue; }
                let cand_prof = eval_profit(challenge, state, ca, b, cand);
                if cand_prof > best_prof {
                    best_prof = cand_prof;
                    best_u = cand;
                }
            }

            if (best_u - cur_u).abs() > 1e-10 {
                let delta = best_u - cur_u;
                actions[b] = best_u;
                for &(l, p) in &ca.b_to_lines[b] {
                    if l < num_l { flows[l] += p * delta; }
                }
            }
        }
    }

    fn joint_lp_dispatch(
        challenge: &Challenge,
        state: &State,
        ca: &VoltCache,
        flows_base: &[f64],
    ) -> Option<Vec<f64>> {
        let num_b = challenge.num_batteries;
        let num_l = challenge.network.flow_limits.len();
        let dt = 0.25_f64;
        let tx_cost = 0.25_f64;
        let n = 2 * num_b;
        let m = 4 * num_b + 2 * num_l;

        let mut c_obj = vec![0.0_f64; n];
        let mut a_mat = vec![vec![0.0_f64; n]; m];
        let mut b_vec = vec![0.0_f64; m];

        let t_next = ca.cluster_map.get(state.time_step + 1)
            .copied().unwrap_or(ca.dp[0].len() - 1).min(ca.dp[0].len() - 1);

        for b in 0..num_b {
            let bat = &challenge.batteries[b];
            let node = ca.batt_nodes[b];
            let rt = if node < state.rt_prices.len() { state.rt_prices[node] } else { 0.0 };
            let soc = state.socs[b];
            let eta_c = bat.efficiency_charge;
            let eta_d = bat.efficiency_discharge.max(1e-9);
            let soc_span = (bat.soc_max_mwh - bat.soc_min_mwh).max(1e-9);
            let soc_levels = ca.dp[b][0].len();
            let dv = asca_lambda(&ca.dp[b][t_next], soc, bat.soc_min_mwh, soc_span, soc_levels);

            c_obj[b]         = (rt - tx_cost) * dt - dv / eta_d * dt;
            c_obj[num_b + b] = -(rt + tx_cost) * dt + dv * eta_c * dt;

            let (u_min, u_max) = state.action_bounds[b];
            let r = 4 * b;
            a_mat[r][b] = 1.0;
            b_vec[r] = u_max.max(0.0);
            a_mat[r + 1][num_b + b] = 1.0;
            b_vec[r + 1] = (-u_min).max(0.0);
            a_mat[r + 2][b]         =  dt / eta_d;
            a_mat[r + 2][num_b + b] = -eta_c * dt;
            b_vec[r + 2] = (soc - bat.soc_min_mwh).max(0.0);
            a_mat[r + 3][b]         = -dt / eta_d;
            a_mat[r + 3][num_b + b] =  eta_c * dt;
            b_vec[r + 3] = (bat.soc_max_mwh - soc).max(0.0);
        }

        let row_f = 4 * num_b;
        for l in 0..num_l {
            let limit = challenge.network.flow_limits[l];
            if limit <= 1e-6 { continue; }
            let exo = flows_base[l];
            let rp = row_f + 2 * l;
            let rn = rp + 1;
            for &(b, impact) in &ca.ptdf_sparse[l] {
                a_mat[rp][b]         += impact;
                a_mat[rp][num_b + b] -= impact;
                a_mat[rn][b]         -= impact;
                a_mat[rn][num_b + b] += impact;
            }
            b_vec[rp] = (limit - exo).max(0.0);
            b_vec[rn] = (limit + exo).max(0.0);
        }

        let (opt_x, _) = super::lp::lp_solve_with_budget(n, m, &c_obj, &a_mat, &b_vec, 3000);
        let opt_x = opt_x?;

        let mut actions = vec![0.0_f64; num_b];
        for b in 0..num_b {
            let u = opt_x[b] - opt_x[num_b + b];
            let (lo, hi) = state.action_bounds[b];
            actions[b] = u.clamp(lo, hi);
        }
        Some(actions)
    }

    fn local_lp_deflator_fix(
        challenge: &Challenge,
        state: &State,
        ca: &VoltCache,
        hp: &TrackHp,
        flows_base: &[f64],
        actions: &[f64],
        violated_lines: &[usize],
    ) -> Option<Vec<f64>> {
        let num_b = challenge.num_batteries;
        let num_l = challenge.network.flow_limits.len();
        let dt = 0.25_f64;
        let tx_cost = 0.25_f64;

        let mut in_set = vec![false; num_b];
        for &l in violated_lines {
            for &(b, _) in &ca.ptdf_sparse[l] {
                in_set[b] = true;
            }
        }
        let inc_b: Vec<usize> = (0..num_b).filter(|&b| in_set[b]).collect();
        let n_inc = inc_b.len();
        if n_inc == 0 { return None; }

        let mut flows_fixed = vec![0.0f64; num_l];
        for l in 0..num_l {
            flows_fixed[l] = flows_base[l];
        }
        for b in 0..num_b {
            if in_set[b] { continue; }
            let u = actions[b];
            if u.abs() > 1e-12 {
                for &(l, p) in &ca.b_to_lines[b] {
                    if l < num_l { flows_fixed[l] += p * u; }
                }
            }
        }

        let n_vars = 2 * n_inc;
        let m_con = 4 * n_inc + 2 * num_l;

        let mut c_obj = vec![0.0; n_vars];
        let mut a_mat = vec![vec![0.0; n_vars]; m_con];
        let mut b_vec = vec![0.0; m_con];

        let t_next = ca.cluster_map.get(state.time_step + 1)
            .copied().unwrap_or(ca.dp[0].len() - 1).min(ca.dp[0].len() - 1);

        for (j, &b) in inc_b.iter().enumerate() {
            let bat = &challenge.batteries[b];
            let node = ca.batt_nodes[b];
            let rt = if node < state.rt_prices.len() { state.rt_prices[node] } else { 0.0 };
            let soc = state.socs[b];
            let eta_c = bat.efficiency_charge;
            let eta_d = bat.efficiency_discharge.max(1e-9);
            let soc_span = (bat.soc_max_mwh - bat.soc_min_mwh).max(1e-9);
            let soc_levels = ca.dp[b][0].len();
            let dv = asca_lambda(&ca.dp[b][t_next], soc, bat.soc_min_mwh, soc_span, soc_levels);

            c_obj[j]         = (rt - tx_cost) * dt - dv / eta_d * dt;
            c_obj[n_inc + j] = -(rt + tx_cost) * dt + dv * eta_c * dt;

            let (u_min, u_max) = state.action_bounds[b];
            let r = 4 * j;
            a_mat[r][j] = 1.0;
            b_vec[r] = u_max.max(0.0);
            a_mat[r + 1][n_inc + j] = 1.0;
            b_vec[r + 1] = (-u_min).max(0.0);
            a_mat[r + 2][j]           =  dt / eta_d;
            a_mat[r + 2][n_inc + j]   = -eta_c * dt;
            b_vec[r + 2] = (soc - bat.soc_min_mwh).max(0.0);
            a_mat[r + 3][j]           = -dt / eta_d;
            a_mat[r + 3][n_inc + j]   =  eta_c * dt;
            b_vec[r + 3] = (bat.soc_max_mwh - soc).max(0.0);
        }

        let row_f = 4 * n_inc;
        for l in 0..num_l {
            let limit = challenge.network.flow_limits[l];
            let rp = row_f + 2 * l;
            let rn = rp + 1;
            if limit <= 1e-6 {
                b_vec[rp] = 0.0;
                b_vec[rn] = 0.0;
                continue;
            }

            for (j, &b) in inc_b.iter().enumerate() {
                for &(line, impact) in &ca.b_to_lines[b] {
                    if line == l {
                        a_mat[rp][j]          += impact;
                        a_mat[rp][n_inc + j]  -= impact;
                        a_mat[rn][j]          -= impact;
                        a_mat[rn][n_inc + j]  += impact;
                    }
                }
            }
            b_vec[rp] = (limit - flows_fixed[l]).max(0.0);
            b_vec[rn] = (limit + flows_fixed[l]).max(0.0);
        }

        let (opt_x, _) = super::lp::lp_solve_with_budget(n_vars, m_con, &c_obj, &a_mat, &b_vec, 200);
        let opt_x = opt_x?;

        let mut new_actions = actions.to_vec();
        for (j, &b) in inc_b.iter().enumerate() {
            let u = opt_x[j] - opt_x[n_inc + j];
            let (lo, hi) = state.action_bounds[b];
            new_actions[b] = u.clamp(lo, hi);
        }

        Some(new_actions)
    }

    fn run_column_generation(
        challenge: &Challenge,
        state: &State,
        ca: &VoltCache,
        hp: &TrackHp,
        flows_base: &[f64],
    ) -> Vec<f64> {
        run_column_generation_with_line_values(challenge, state, ca, hp, flows_base, None)
    }

    fn run_column_generation_with_line_values(
        challenge: &Challenge,
        state: &State,
        ca: &VoltCache,
        hp: &TrackHp,
        flows_base: &[f64],
        line_values: Option<&mut [f64]>,
    ) -> Vec<f64> {
        let num_b = challenge.num_batteries;
        let num_l = challenge.network.flow_limits.len();

        let fixed_single_master = num_b == 10
            && challenge.num_steps == 96
            && hp.use_cg
            && hp.cg_iters == 1
            && !hp.use_lp_dual_warmstart
            && !hp.use_lp_basis_warmstart
            && !hp.use_soc_ref_track;

        let mut columns: Vec<Vec<f64>> = vec![Vec::new(); num_b];
        for b in 0..num_b {
            let (u_min, u_max) = state.action_bounds[b];
            columns[b].push(0.0);
            if u_min < 0.0 { columns[b].push(u_min); }
            if u_max > 0.0 { columns[b].push(u_max); }
            let bat = &challenge.batteries[b];
            let node = ca.batt_nodes[b];
            let rt_price = if node < state.rt_prices.len() { state.rt_prices[node] } else { 0.0 };
            let soc_span = (bat.soc_max_mwh - bat.soc_min_mwh).max(1e-9);
            let soc_levels = ca.dp[b][0].len();
            let t_next = ca.cluster_map.get(state.time_step + 1)
                .copied().unwrap_or(ca.dp[b].len() - 1).min(ca.dp[b].len() - 1);
            let lambda = asca_lambda(&ca.dp[b][t_next], state.socs[b], bat.soc_min_mwh, soc_span, soc_levels);
            let deg_coeff = (0.25_f64 / bat.capacity_mwh.max(1e-9)).powi(2);
            let u_opt = cg_analytic_seed(bat, rt_price, lambda, u_min, u_max, deg_coeff);
            if !columns[b].iter().any(|&u| (u - u_opt).abs() < 1e-8) {
                columns[b].push(u_opt);
            }
            if hp.live_soc_knots {
                let row = &ca.dp[b][t_next];
                let soc = state.socs[b];
                for (lo, hi, sign) in [(u_min, 0.0, -1.0), (0.0, u_max, 1.0)] {
                    if let Some((u, _)) = best_soc_interval(bat, rt_price, soc, lo, hi, row, sign) {
                        if !columns[b].iter().any(|&known| (known - u).abs() < 1e-8) {
                            columns[b].push(u);
                        }
                    }
                }
            }
        }

        if hp.use_lp_dual_warmstart {
            CG_PREV_DUALS.with(|pd| {
                if let Some(ref penalty_p) = *pd.borrow() {
                    for b in 0..num_b {
                        let (u_min, u_max) = state.action_bounds[b];
                        let pen = if b < penalty_p.len() { penalty_p[b] } else { 0.0 };
                        let (u_ws, _) = golden_section_subproblem(challenge, state, ca, b, pen, u_min, u_max);
                        if !columns[b].iter().any(|&u| (u - u_ws).abs() < 1e-8) {
                            columns[b].push(u_ws);
                        }
                    }
                }
            });
        }

        if hp.use_lp_basis_warmstart {
            let t = state.time_step;
            CG_PREV_COLS.with(|pc| {
                let guard = pc.borrow();
                if t < guard.len() && guard[t].len() == num_b {
                    for b in 0..num_b {
                        let (u_min, u_max) = state.action_bounds[b];
                        for &u in &guard[t][b] {
                            let u_c = u.clamp(u_min, u_max);
                            if !columns[b].iter().any(|&c| (c - u_c).abs() < 1e-8) {
                                columns[b].push(u_c);
                            }
                        }
                    }
                }
            });
        }

        let mut lp_obj_prev = f64::NEG_INFINITY;
        let mut no_improve = 0u32;

        let cg_iters = if fixed_single_master { 0 } else { hp.cg_iters };
        for _iter in 0..cg_iters {
            let master = build_master_lp(challenge, state, ca, &columns, flows_base, hp.flow_margin, hp);
            if master.nvars == 0 || master.ncons == 0 {
                break;
            }

            let (sol, duals, _pivots) = super::lp::lp_solve_with_duals(
                master.nvars, master.ncons, &master.c, &master.a, &master.b, 3000,
            );

            let (Some(x), Some(y)) = (sol, duals) else { break; };

            let mut sigma = vec![0.0f64; num_b];
            for b in 0..num_b {
                sigma[b] = if b < y.len() { y[b] } else { 0.0 };
            }

            let mut penalty = vec![0.0f64; num_b];
            for l in 0..num_l {
                let limit = challenge.network.flow_limits[l];
                if limit <= 1e-6 { continue; }
                let (rp, rn) = master.flow_row[l];
                let y_pos = if rp < y.len() { y[rp] } else { 0.0 };
                let y_neg = if rn < y.len() { y[rn] } else { 0.0 };
                let net_dual = y_pos - y_neg;
                for &(b_idx, impact) in &ca.ptdf_sparse[l] {
                    penalty[b_idx] += net_dual * impact;
                }
            }

            let mut added = false;
            for b in 0..num_b {
                let (u_min, u_max) = state.action_bounds[b];
                let (u_star, obj_star) = if hp.use_analytical_pricing {
                    let mu_b = if hp.use_soc_ref_track {
                        MU_TRACK.with(|mu_cell| {
                            let mu = mu_cell.borrow();
                            if b < mu.len() { mu[b] } else { 0.0 }
                        })
                    } else { 0.0 };
                    pricing_analytical(challenge, state, ca, b, penalty[b], u_min, u_max, mu_b)
                } else {
                    golden_section_subproblem(challenge, state, ca, b, penalty[b], u_min, u_max)
                };
                let reduced_cost = obj_star - sigma[b];
                if reduced_cost > 1e-6 {
                    if !columns[b].iter().any(|&u| (u - u_star).abs() < 1e-8) {
                        columns[b].push(u_star);
                        added = true;
                    }
                }
            }

            if !added {
                for b in 0..num_b {
                    let (u_min, u_max) = state.action_bounds[b];
                    let bat = &challenge.batteries[b];
                    let node = ca.batt_nodes[b];
                    let rt_price = if node < state.rt_prices.len() { state.rt_prices[node] } else { 0.0 };
                    let soc_span = (bat.soc_max_mwh - bat.soc_min_mwh).max(1e-9);
                    let soc_levels = ca.dp[b][0].len();
                    let t_next = ca.cluster_map.get(state.time_step + 1)
                        .copied().unwrap_or(ca.dp[b].len() - 1).min(ca.dp[b].len() - 1);
                    let lambda = asca_lambda(&ca.dp[b][t_next], state.socs[b], bat.soc_min_mwh, soc_span, soc_levels);
                    let deg_coeff = (0.25_f64 / bat.capacity_mwh.max(1e-9)).powi(2);
                    let u_seed = cg_analytic_seed(bat, rt_price, lambda, u_min, u_max, deg_coeff);
                    let delta = 0.1 * (u_max - u_min).max(1e-9);
                    let candidates = [
                        u_seed,
                        (u_seed + delta).clamp(u_min, u_max),
                        (u_seed - delta).clamp(u_min, u_max),
                    ];
                    for &u in &candidates {
                        if !columns[b].iter().any(|&c| (c - u).abs() < 1e-8) {
                            columns[b].push(u);
                            added = true;
                        }
                    }
                }
            }

            let mut lp_obj = 0.0;
            for b in 0..num_b {
                let start = master.col_start[b];
                for (c_local, &idx) in master.col_map[b].iter().enumerate() {
                    let u = columns[b][idx];
                    let prof = eval_profit(challenge, state, ca, b, u);
                    let var_idx = start + c_local;
                    if var_idx < x.len() {
                        lp_obj += prof * x[var_idx];
                    }
                }
            }
            if lp_obj.is_finite() && lp_obj_prev.is_finite() && lp_obj <= lp_obj_prev + 1e-6 {
                no_improve += 1;
                if no_improve >= 3 { break; }
            } else {
                no_improve = 0;
                if lp_obj.is_finite() { lp_obj_prev = lp_obj; }
            }

            if !added { break; }
        }

        let master = build_master_lp(challenge, state, ca, &columns, flows_base, hp.flow_margin, hp);
        if master.nvars == 0 {
            return vec![0.0; num_b];
        }
        let (sol, final_duals_opt, _) = super::lp::lp_solve_with_duals(
            master.nvars, master.ncons, &master.c, &master.a, &master.b, 3000,
        );

        if hp.use_lp_dual_warmstart || line_values.is_some() {
            if let Some(ref y_f) = final_duals_opt {
                let mut penalty_f = vec![0.0f64; num_b];
                for l in 0..num_l {
                    if challenge.network.flow_limits[l] <= 1e-6 { continue; }
                    let (rp, rn) = master.flow_row[l];
                    let yp = if rp < y_f.len() { y_f[rp] } else { 0.0 };
                    let yn = if rn < y_f.len() { y_f[rn] } else { 0.0 };
                    let nd = yp - yn;
                    for &(b_idx, impact) in &ca.ptdf_sparse[l] {
                        penalty_f[b_idx] += nd * impact;
                    }
                }
                if let Some(output) = line_values {
                    output.copy_from_slice(&penalty_f);
                }
                if hp.use_lp_dual_warmstart {
                    CG_PREV_DUALS.with(|pd| *pd.borrow_mut() = Some(penalty_f));
                }
            }
        }

        if hp.use_lp_basis_warmstart {
            let t = state.time_step;
            CG_PREV_COLS.with(|pc| {
                let mut guard = pc.borrow_mut();
                if guard.len() <= t { guard.resize(t + 1, Vec::new()); }
                guard[t] = columns.clone();
            });
        }

        let x = match sol {
            Some(x) => x,
            None => return vec![0.0; num_b],
        };

        let mut actions = vec![0.0f64; num_b];
        for b in 0..num_b {
            let mut u_sum = 0.0;
            for (c_local, &idx) in master.col_map[b].iter().enumerate() {
                let var_idx = master.col_start[b] + c_local;
                if var_idx < x.len() && idx < columns[b].len() {
                    u_sum += x[var_idx] * columns[b][idx];
                }
            }
            let (lo, hi) = state.action_bounds[b];
            actions[b] = if u_sum.is_finite() { u_sum.clamp(lo, hi) } else { 0.0 };
        }

        let total_profit: f64 = (0..num_b)
            .map(|b| eval_profit(challenge, state, ca, b, actions[b]))
            .sum();
        if total_profit.is_finite() && total_profit < -1e-3 {
            let mut actions_asca = vec![0.0; num_b];
            run_asca(challenge, state, ca, hp, flows_base, &mut actions_asca);
            return actions_asca;
        }

        actions
    }

    struct MasterLP {
        nvars: usize,
        ncons: usize,
        c: Vec<f64>,
        a: Vec<Vec<f64>>,
        b: Vec<f64>,
        col_start: Vec<usize>,
        col_map: Vec<Vec<usize>>,
        flow_row: Vec<(usize, usize)>,
    }

    fn build_master_lp(
        challenge: &Challenge,
        state: &State,
        ca: &VoltCache,
        columns: &[Vec<f64>],
        flows_base: &[f64],
        flow_margin: f64,
        hp: &TrackHp,
    ) -> MasterLP {
        let num_b = challenge.num_batteries;
        let num_l = challenge.network.flow_limits.len();

        let fixed_single_master = num_b == 10
            && challenge.num_steps == 96
            && hp.use_cg
            && hp.cg_iters == 1
            && !hp.use_lp_dual_warmstart
            && !hp.use_lp_basis_warmstart
            && !hp.use_soc_ref_track;
        let zero_values: Vec<f64> = if fixed_single_master {
            (0..num_b)
                .map(|b| eval_profit(challenge, state, ca, b, 0.0))
                .collect()
        } else {
            Vec::new()
        };
        let implicit_zero = fixed_single_master
            && zero_values.iter().all(|&v| v.is_finite() && v >= 0.0)
            && columns.iter().all(|col| col.first().copied() == Some(0.0));
        let first_col = if implicit_zero { 1 } else { 0 };

        let mut col_start = Vec::with_capacity(num_b);
        let mut col_map: Vec<Vec<usize>> = vec![Vec::new(); num_b];
        let mut nvars = 0usize;
        for b in 0..num_b {
            col_start.push(nvars);
            col_map[b] = (first_col..columns[b].len()).collect();
            nvars += col_map[b].len();
        }

        let vi_rows = if hp.use_morales_vi { 2 * num_b } else { 0 };

        let mut c_obj = vec![0.0_f64; nvars];
        let mut a_mat: Vec<Vec<f64>> = (0..num_b).map(|_| vec![0.0_f64; nvars]).collect();
        let mut b_vec = vec![0.0_f64; num_b];

        for b in 0..num_b {
            let start = col_start[b];
            let nc = col_map[b].len();
            for j in 0..nc {
                a_mat[b][start + j] = 1.0;
            }
            b_vec[b] = 1.0;

            for (j, &idx) in col_map[b].iter().enumerate() {
                let u = columns[b][idx];
                let value = eval_profit(challenge, state, ca, b, u);
                c_obj[start + j] = if implicit_zero {
                    value - zero_values[b]
                } else {
                    value
                };
            }
        }

        let mut row_pos: Vec<f64> = vec![0.0_f64; nvars];
        let mut touched: Vec<(usize, usize)> = Vec::new();
        let mut flow_row: Vec<(usize, usize)> = vec![(usize::MAX, usize::MAX); num_l];
        let l_to_b = &ca.ptdf_sparse;
        for l in 0..num_l {
            let limit = challenge.network.flow_limits[l] - flow_margin;
            if limit <= 1e-6 {
                continue;
            }
            let exo = if l < flows_base.len() { flows_base[l] } else { 0.0 };
            let bp = (limit - exo).max(0.0);
            let bn = (limit + exo).max(0.0);

            for &(st, len) in touched.iter() {
                row_pos[st..st + len].fill(0.0);
            }
            touched.clear();
            let mut sup_pos = 0.0_f64;
            let mut sup_neg = 0.0_f64;
            for &(b, impact) in l_to_b[l].iter() {
                let start = col_start[b];
                let col = &columns[b][first_col..];
                let mut mx = if implicit_zero { 0.0 } else { f64::NEG_INFINITY };
                let mut mn = if implicit_zero { 0.0 } else { f64::INFINITY };
                for (r, &cv) in row_pos[start..start + col.len()].iter_mut().zip(col.iter()) {
                    let v = impact * cv;
                    *r += v;
                    mx = if v > mx { v } else { mx };
                    mn = if v < mn { v } else { mn };
                }
                touched.push((start, col.len()));
                if mx.is_finite() { sup_pos += mx; }
                if mn.is_finite() { sup_neg += -mn; }
            }
            if sup_pos > bp {
                let r = a_mat.len();
                a_mat.push(row_pos.clone());
                b_vec.push(bp);
                flow_row[l].0 = r;
            }
            if sup_neg > bn {
                let r = a_mat.len();
                let mut neg = row_pos.clone();
                for v in neg.iter_mut() { *v = -*v; }
                a_mat.push(neg);
                b_vec.push(bn);
                flow_row[l].1 = r;
            }
        }

        if hp.use_morales_vi {
            let dt = 0.25_f64;
            let vi_base = a_mat.len();
            a_mat.resize_with(vi_base + vi_rows, || vec![0.0_f64; nvars]);
            b_vec.resize(vi_base + vi_rows, 0.0);
            for b in 0..num_b {
                let bat = &challenge.batteries[b];
                let soc = state.socs[b];
                let start = col_start[b];
                let r_d = vi_base + 2 * b;
                for (j, &idx) in col_map[b].iter().enumerate() {
                    let u = columns[b][idx];
                    if u > 0.0 { a_mat[r_d][start + j] = u; }
                }
                b_vec[r_d] = ((soc - bat.soc_min_mwh) * bat.efficiency_discharge / dt).max(0.0);
                let r_c = vi_base + 2 * b + 1;
                for (j, &idx) in col_map[b].iter().enumerate() {
                    let u = columns[b][idx];
                    if u < 0.0 { a_mat[r_c][start + j] = -u; }
                }
                b_vec[r_c] = ((bat.soc_max_mwh - soc) * bat.efficiency_charge / dt).max(0.0);
            }
        }

        let ncons = a_mat.len();
        MasterLP { nvars, ncons, c: c_obj, a: a_mat, b: b_vec, col_start, col_map, flow_row }
    }

    fn golden_section_subproblem(
        challenge: &Challenge,
        state: &State,
        ca: &VoltCache,
        b: usize,
        penalty: f64,
        lo: f64,
        hi: f64,
    ) -> (f64, f64) {
        if hi - lo < 1e-8 {
            let f = eval_profit(challenge, state, ca, b, lo) - penalty * lo;
            return (lo, if f.is_finite() { f } else { 0.0 });
        }
        let invphi = 0.6180339887498948;
        let mut a = lo;
        let mut c = hi;
        let mut b1 = a + invphi * (c - a);
        let mut f1 = eval_profit(challenge, state, ca, b, b1) - penalty * b1;
        if !f1.is_finite() { f1 = 0.0; }
        let mut b2 = c - invphi * (c - a);
        let mut f2 = eval_profit(challenge, state, ca, b, b2) - penalty * b2;
        if !f2.is_finite() { f2 = 0.0; }

        for _ in 0..30 {
            if f1 > f2 {
                c = b2;
                b2 = b1;
                f2 = f1;
                b1 = a + invphi * (c - a);
                f1 = eval_profit(challenge, state, ca, b, b1) - penalty * b1;
                if !f1.is_finite() { f1 = 0.0; }
            } else {
                a = b1;
                b1 = b2;
                f1 = f2;
                b2 = c - invphi * (c - a);
                f2 = eval_profit(challenge, state, ca, b, b2) - penalty * b2;
                if !f2.is_finite() { f2 = 0.0; }
            }
            if (c - a).abs() < 1e-6 { break; }
        }
        let u_best = if f1 > f2 { b1 } else { b2 };
        let f_best = f1.max(f2);
        (u_best, f_best)
    }

    fn cg_analytic_seed(
        bat: &Battery,
        rt_price: f64,
        lambda: f64,
        u_min: f64,
        u_max: f64,
        deg_coeff: f64,
    ) -> f64 {
        let dt = 0.25_f64;

        let mut best_u = 0.0;
        let two_deg = 2.0 * deg_coeff;

        if u_min < 0.0 {
            let hi = 0.0f64.min(u_max);
            if u_min < hi && deg_coeff > 1e-30 {
                let b_coeff = dt * (lambda * bat.efficiency_charge - rt_price - 0.25);
                let raw_cand = b_coeff / two_deg;
                let cand = (-raw_cand.clamp(0.0, -u_min)).clamp(u_min, hi);
                best_u = cand;
            }
        }

        if u_max > 0.0 && deg_coeff > 1e-30 {
            let eff_d = bat.efficiency_discharge.max(1e-9);
            let lo = 0.0f64.max(u_min);
            let b_coeff = dt * (rt_price - 0.25 - lambda / eff_d);
            let raw_cand = b_coeff / two_deg;
            let cand = raw_cand.clamp(lo, u_max);
            let sell_net = rt_price - 0.25 - lambda / eff_d;
            let buy_net = lambda * bat.efficiency_charge - rt_price - 0.25;
            if sell_net > 0.0 && sell_net.abs() >= buy_net.abs() {
                best_u = cand;
            }
        }

        best_u.clamp(u_min, u_max)
    }

    fn pricing_analytical(
        challenge: &Challenge,
        state: &State,
        ca: &VoltCache,
        b: usize,
        penalty: f64,
        lo: f64,
        hi: f64,
        mu_offset: f64,
    ) -> (f64, f64) {
        let bat = &challenge.batteries[b];
        let node = ca.batt_nodes[b];
        let rt_price = if node < state.rt_prices.len() { state.rt_prices[node] } else { 0.0 };
        let soc = state.socs[b];
        let soc_span = (bat.soc_max_mwh - bat.soc_min_mwh).max(1e-9);
        let soc_levels = ca.dp[b][0].len();
        let t_next = ca.cluster_map.get(state.time_step + 1)
            .copied().unwrap_or(ca.dp[b].len() - 1).min(ca.dp[b].len() - 1);
        let lambda_dp = asca_lambda(&ca.dp[b][t_next], soc, bat.soc_min_mwh, soc_span, soc_levels) + mu_offset;
        let deg_coeff = (0.25 / bat.capacity_mwh.max(1e-9)).powi(2);
        let dt = 0.25_f64;

        let eval_h = |u: f64| -> f64 {
            let f = eval_profit(challenge, state, ca, b, u) - penalty * u;
            if f.is_finite() { f } else { f64::NEG_INFINITY }
        };

        let mut best_u = 0.0_f64;
        let mut best_f = eval_h(0.0);
        macro_rules! try_u {
            ($u:expr) => { let f = eval_h($u); if f > best_f { best_f = f; best_u = $u; } };
        }
        try_u!(lo);
        try_u!(hi);

        if lo < 0.0 && deg_coeff > 1e-30 {
            let b_coeff = (rt_price + 0.25 - lambda_dp * bat.efficiency_charge) * dt - penalty;
            let u_star = (b_coeff / (2.0 * deg_coeff)).clamp(lo, 0.0_f64.min(hi));
            try_u!(u_star);
        }

        if hi > 0.0 && deg_coeff > 1e-30 {
            let eff_d = bat.efficiency_discharge.max(1e-9);
            let b_coeff = (rt_price - 0.25 - lambda_dp / eff_d) * dt - penalty;
            let u_star = (b_coeff / (2.0 * deg_coeff)).clamp(0.0_f64.max(lo), hi);
            try_u!(u_star);
        }

        (best_u, best_f)
    }

    fn ts_dispatch(
        challenge: &Challenge,
        state: &State,
        ca: &VoltCache,
        hp: &TrackHp,
    ) -> Vec<f64> {
        const ACT_FRACS: [f64; 7] = [-1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0];
        const N_ACT: usize = 7;
        const NO_CHILD: usize = usize::MAX;

        let num_b = challenge.num_batteries;
        if num_b == 0 { return Vec::new(); }
        let num_t = challenge.num_steps;
        let root_step = state.time_step;
        let depth = hp.ts_depth.max(1).min(num_t.saturating_sub(root_step).max(1));
        let n_iters = hp.ts_iters_per_step.max(N_ACT);
        let ucb_c = hp.ts_ucb_c;
        let dt = 0.25_f64;

        let cap = n_iters + N_ACT + 4;
        let mut soc_pool: Vec<f64> = Vec::with_capacity(cap * num_b);
        let mut cum_profit: Vec<f64> = Vec::with_capacity(cap);
        let mut node_step: Vec<usize> = Vec::with_capacity(cap);
        let mut par_node: Vec<usize> = Vec::with_capacity(cap);
        let mut visits: Vec<u32> = Vec::with_capacity(cap);
        let mut total_val: Vec<f64> = Vec::with_capacity(cap);
        let mut children: Vec<[usize; N_ACT]> = Vec::with_capacity(cap);

        soc_pool.extend_from_slice(&state.socs[..num_b.min(state.socs.len())]);
        while soc_pool.len() < num_b { soc_pool.push(0.0); }
        cum_profit.push(0.0);
        node_step.push(root_step);
        par_node.push(NO_CHILD);
        visits.push(0);
        total_val.push(0.0);
        children.push([NO_CHILD; N_ACT]);

        let mut tmp_socs = [0.0_f64; 15];

        for _iter in 0..n_iters {
            let mut idx = 0usize;
            let mut sel_depth = 0usize;
            loop {
                let step = node_step[idx];
                if step >= root_step + depth || step >= num_t {
                    break;
                }
                let ch = children[idx];
                let unexpanded = ch.iter().position(|&c| c == NO_CHILD);
                if let Some(act_idx) = unexpanded {
                    let par_step = node_step[idx];
                    let par_cum = cum_profit[idx];
                    let par_soc_base = idx * num_b;
                    tmp_socs[..num_b].copy_from_slice(&soc_pool[par_soc_base..par_soc_base + num_b]);

                    let u_frac = ACT_FRACS[act_idx];
                    let child_soc_base = soc_pool.len();
                    for _ in 0..num_b { soc_pool.push(0.0); }
                    let child_socs = &mut soc_pool[child_soc_base..child_soc_base + num_b];
                    let mut step_profit = 0.0_f64;

                    for b in 0..num_b {
                        let bat = &challenge.batteries[b];
                        let soc = tmp_socs[b];
                        let bnode = ca.batt_nodes[b];

                        let price = if par_step == root_step {
                            if bnode < state.rt_prices.len() { state.rt_prices[bnode] } else { 0.0 }
                        } else if par_step < challenge.market.day_ahead_prices.len()
                            && bnode < challenge.market.day_ahead_prices[par_step].len() {
                            challenge.market.day_ahead_prices[par_step][bnode]
                        } else { 0.0 };

                        let max_d = bat.power_discharge_mw * hp.network_derating;
                        let max_c = bat.power_charge_mw * hp.network_derating;
                        let dis_lim = (soc - bat.soc_min_mwh) * bat.efficiency_discharge.max(1e-9) / dt;
                        let chg_lim = (bat.soc_max_mwh - soc) / (bat.efficiency_charge.max(1e-9) * dt);

                        let u = if u_frac > 0.0 {
                            (u_frac * max_d).min(dis_lim.max(0.0)).max(0.0)
                        } else if u_frac < 0.0 {
                            (u_frac * max_c).max(-chg_lim.max(0.0)).min(0.0)
                        } else { 0.0 };

                        let new_soc = if u < 0.0 {
                            soc + bat.efficiency_charge * (-u) * dt
                        } else {
                            soc - u / bat.efficiency_discharge.max(1e-9) * dt
                        };
                        child_socs[b] = new_soc.clamp(bat.soc_min_mwh, bat.soc_max_mwh);

                        let abs_u = u.abs();
                        let deg_base = abs_u * dt / bat.capacity_mwh.max(1e-9);
                        step_profit += u * price * dt - 0.25 * abs_u * dt - deg_base * deg_base;
                    }

                    let child_node_idx = child_soc_base / num_b;
                    cum_profit.push(par_cum + step_profit);
                    node_step.push(par_step + 1);
                    par_node.push(idx);
                    visits.push(0);
                    total_val.push(0.0);
                    children.push([NO_CHILD; N_ACT]);
                    children[idx][act_idx] = child_node_idx;
                    idx = child_node_idx;
                    break;
                } else {
                    sel_depth += 1;
                    if sel_depth > depth + 2 { break; }
                    let v_n = visits[idx] as f64;
                    let log_n = if v_n > 1.0 { v_n.ln() } else { 0.0 };
                    let best_child = ch.iter().copied().fold(ch[0], |best, ci| {
                        let score_ci = if visits[ci] == 0 { f64::MAX } else {
                            total_val[ci] / visits[ci] as f64
                                + ucb_c * (log_n / visits[ci] as f64).sqrt()
                        };
                        let score_best = if visits[best] == 0 { f64::MAX } else {
                            total_val[best] / visits[best] as f64
                                + ucb_c * (log_n / visits[best] as f64).sqrt()
                        };
                        if score_ci > score_best { ci } else { best }
                    });
                    idx = best_child;
                }
            }

            let leaf_step = node_step[idx];
            let leaf_soc_base = idx * num_b;
            let leaf_v = {
                let t_idx = ca.cluster_map.get(leaf_step).copied()
                    .unwrap_or(ca.dp[0].len().saturating_sub(1))
                    .min(ca.dp[0].len().saturating_sub(1));
                let mut v = 0.0_f64;
                for b in 0..num_b {
                    let bat = &challenge.batteries[b];
                    let soc = soc_pool[leaf_soc_base + b];
                    let soc_span = (bat.soc_max_mwh - bat.soc_min_mwh).max(1e-9);
                    let dp_b = &ca.dp[b][t_idx];
                    let soc_levels = dp_b.len();
                    if soc_levels < 2 { continue; }
                    let idx_f = (soc - bat.soc_min_mwh) / soc_span * ((soc_levels - 1) as f64);
                    let i0 = (idx_f as usize).min(soc_levels - 2);
                    let frac = (idx_f - i0 as f64).clamp(0.0, 1.0);
                    v += dp_b[i0] * (1.0 - frac) + dp_b[i0 + 1] * frac;
                }
                v
            };
            let total = cum_profit[idx] + leaf_v;

            let mut bp = idx;
            loop {
                visits[bp] += 1;
                total_val[bp] += total;
                let p = par_node[bp];
                if p == NO_CHILD { break; }
                bp = p;
            }
        }

        let best_act = children[0].iter().copied().enumerate()
            .filter(|(_, c)| *c != NO_CHILD && visits[*c] > 0)
            .max_by(|(_, a), (_, b_ci)| {
                let va = total_val[*a] / visits[*a] as f64;
                let vb = total_val[*b_ci] / visits[*b_ci] as f64;
                va.partial_cmp(&vb).unwrap_or(std::cmp::Ordering::Equal)
            })
            .map(|(i, _)| i)
            .unwrap_or(3);

        let u_frac = ACT_FRACS[best_act];

        (0..num_b).map(|b| {
            let bat = &challenge.batteries[b];
            let soc = state.socs[b];
            let (u_min, u_max) = state.action_bounds[b];
            let max_d = bat.power_discharge_mw * hp.network_derating;
            let max_c = bat.power_charge_mw * hp.network_derating;
            let dis_lim = (soc - bat.soc_min_mwh) * bat.efficiency_discharge.max(1e-9) / dt;
            let chg_lim = (bat.soc_max_mwh - soc) / (bat.efficiency_charge.max(1e-9) * dt);

            if u_frac > 0.0 {
                (u_frac * max_d).min(dis_lim.max(0.0)).clamp(0.0, u_max)
            } else if u_frac < 0.0 {
                (u_frac * max_c).max(-chg_lim.max(0.0)).clamp(u_min, 0.0)
            } else {
                0.0
            }
        }).collect()
    }

    fn simulate_episode_dfl(
        challenge: &Challenge,
        initial_state: &State,
        cache: &VoltCache,
        hp: &TrackHp,
    ) -> f64 {
        let num_t = challenge.num_steps;
        let num_b = challenge.num_batteries;
        let dt = 0.25_f64;

        let mut socs: Vec<f64> = initial_state.socs.clone();
        let mut total_q = 0.0_f64;

        for t in 0..num_t {
            let rt_prices_sim = if t == 0 {
                initial_state.rt_prices.clone()
            } else if t < challenge.market.day_ahead_prices.len() {
                challenge.market.day_ahead_prices[t].clone()
            } else {
                challenge.market.day_ahead_prices.last().cloned().unwrap_or_default()
            };

            let exo_sim = if t < challenge.exogenous_injections.len() {
                challenge.exogenous_injections[t].clone()
            } else {
                vec![0.0; rt_prices_sim.len()]
            };

            let action_bounds_sim: Vec<(f64, f64)> = (0..num_b).map(|b| {
                let bat = &challenge.batteries[b];
                let soc = socs[b];
                let headroom = (bat.soc_max_mwh - soc).max(0.0);
                let available = (soc - bat.soc_min_mwh).max(0.0);
                let max_c = if bat.efficiency_charge > 0.0 {
                    (headroom / (bat.efficiency_charge * dt)).min(bat.power_charge_mw).max(0.0)
                } else { 0.0 };
                let max_d = if bat.efficiency_discharge > 0.0 {
                    (available * bat.efficiency_discharge / dt).min(bat.power_discharge_mw).max(0.0)
                } else { 0.0 };
                (-max_c, max_d)
            }).collect();

            let sim_state = State {
                time_step: t,
                socs: socs.clone(),
                rt_prices: rt_prices_sim,
                exogenous_injections: exo_sim,
                action_bounds: action_bounds_sim,
                total_profit: total_q,
            };

            let zero_action = vec![0.0_f64; num_b];
            let inj_base = challenge.compute_total_injections(&sim_state, &zero_action);
            let flows_base = challenge.network.compute_flows(&inj_base);

            let mut actions = if hp.use_cg {
                let cg_acts = run_column_generation(challenge, &sim_state, cache, hp, &flows_base);
                if hp.use_cg_lp_combine {
                    if let Some(lp_act) = joint_lp_dispatch(challenge, &sim_state, cache, &flows_base) {
                        let p_cg: f64 = (0..num_b)
                            .map(|b| eval_profit(challenge, &sim_state, cache, b, cg_acts[b]))
                            .sum();
                        let p_lp: f64 = (0..num_b)
                            .map(|b| eval_profit(challenge, &sim_state, cache, b, lp_act[b]))
                            .sum();
                        if p_lp > p_cg { lp_act } else { cg_acts }
                    } else { cg_acts }
                } else { cg_acts }
            } else {
                let mut a = vec![0.0_f64; num_b];
                run_asca(challenge, &sim_state, cache, hp, &flows_base, &mut a);
                run_deflator(challenge, &sim_state, cache, hp, &flows_base, &mut a);
                a
            };
            run_deflator(challenge, &sim_state, cache, hp, &flows_base, &mut actions);

            total_q += challenge.compute_profit(&sim_state, &actions);

            for b in 0..num_b {
                socs[b] = challenge.batteries[b].apply_action_to_soc(actions[b], socs[b]);
            }
        }

        total_q
    }

    fn dfl_select_hp(
        challenge: &Challenge,
        initial_state: &State,
        cache: &VoltCache,
        hp: &TrackHp,
    ) -> TrackHp {
        let c0 = hp.clone();
        let mut c1 = hp.clone();
        c1.lmp_premium_scale = 0.45;
        c1.lmp_threshold = 0.70;

        let mut c2 = hp.clone();
        c2.lmp_premium_scale = 0.35;
        c2.lmp_threshold = 0.60;

        let candidates = [c0, c1, c2];

        let mut best_q = f64::NEG_INFINITY;
        let mut best_idx = 0usize;

        for (k, cand_hp) in candidates.iter().enumerate() {
            let sim_q = simulate_episode_dfl(challenge, initial_state, cache, cand_hp);
            if sim_q > best_q {
                best_q = sim_q;
                best_idx = k;
            }
        }

        candidates.into_iter().nth(best_idx).unwrap()
    }

    fn rcb_dispatch(
        challenge: &Challenge,
        state: &State,
        ca: &VoltCache,
        hp: &TrackHp,
        flows_base: &[f64],
    ) -> Vec<f64> {
        let num_t = challenge.num_steps;
        let num_b = challenge.num_batteries;
        if state.time_step == 0 {
            let (plan, lp_obj) = rcb_full_horizon_solve(challenge, state, ca, hp);
            RCB_PLAN.with(|p| *p.borrow_mut() = plan);
            RCB_BOUND.with(|v| *v.borrow_mut() = lp_obj);
        }
        let t = state.time_step.min(num_t.saturating_sub(1));
        let (d_t, c_t) = RCB_PLAN.with(|p| {
            let plan = p.borrow();
            let d = plan.get(t).copied().unwrap_or(0.0);
            let c = plan.get(num_t + t).copied().unwrap_or(0.0);
            (d, c)
        });
        let composite_action = d_t - c_t;
        let mut rcb_acts = psc_disaggregate(challenge, state, composite_action);
        run_deflator(challenge, state, ca, hp, flows_base, &mut rcb_acts);

        let base_acts = cg_dispatch(challenge, state, ca, hp, flows_base);
        let p_rcb: f64 = (0..num_b).map(|b| eval_profit(challenge, state, ca, b, rcb_acts[b])).sum();
        let p_base: f64 = (0..num_b).map(|b| eval_profit(challenge, state, ca, b, base_acts[b])).sum();
        if p_rcb > p_base { rcb_acts } else { base_acts }
    }

    fn cg_dispatch(
        challenge: &Challenge,
        state: &State,
        ca: &VoltCache,
        hp: &TrackHp,
        flows_base: &[f64],
    ) -> Vec<f64> {
        let num_b = challenge.num_batteries;
        let cg_actions = run_column_generation(challenge, state, ca, hp, flows_base);
        let mut acts = if hp.use_cg_lp_combine {
            if let Some(lp_act) = joint_lp_dispatch(challenge, state, ca, flows_base) {
                let profit_cg: f64 = (0..num_b).map(|b| eval_profit(challenge, state, ca, b, cg_actions[b])).sum();
                let profit_lp: f64 = (0..num_b).map(|b| eval_profit(challenge, state, ca, b, lp_act[b])).sum();
                if profit_lp > profit_cg { lp_act } else { cg_actions }
            } else {
                cg_actions
            }
        } else {
            cg_actions
        };
        run_deflator(challenge, state, ca, hp, flows_base, &mut acts);
        acts
    }

    fn rcb_full_horizon_solve(
        challenge: &Challenge,
        state: &State,
        ca: &VoltCache,
        hp: &TrackHp,
    ) -> (Vec<f64>, f64) {
        let num_b = challenge.num_batteries;
        let num_t = challenge.num_steps;
        let dt = 0.25_f64;
        let tx = 0.25_f64;

        let soc0: f64 = (0..num_b).map(|b| state.socs.get(b).copied().unwrap_or(0.0)).sum();
        let soc_min: f64 = challenge.batteries.iter().map(|b| b.soc_min_mwh).sum();
        let soc_max: f64 = challenge.batteries.iter().map(|b| b.soc_max_mwh).sum();

        let total_cap: f64 = challenge.batteries.iter().map(|b| b.capacity_mwh).sum::<f64>().max(1e-9);
        let eta_d: f64 = challenge.batteries.iter()
            .map(|b| b.efficiency_discharge.max(1e-9) * b.capacity_mwh).sum::<f64>() / total_cap;
        let eta_c: f64 = challenge.batteries.iter()
            .map(|b| b.efficiency_charge * b.capacity_mwh).sum::<f64>() / total_cap;

        let p_d_t0: f64 = (0..num_b).map(|b| state.action_bounds.get(b).map(|&(_, hi)| hi.max(0.0)).unwrap_or(0.0)).sum();
        let p_c_t0: f64 = (0..num_b).map(|b| state.action_bounds.get(b).map(|&(lo, _)| (-lo).max(0.0)).unwrap_or(0.0)).sum();
        let p_d_cap: f64 = challenge.batteries.iter().map(|b| b.power_discharge_mw).sum();
        let p_c_cap: f64 = challenge.batteries.iter().map(|b| b.power_charge_mw).sum();

        let mean_da: Vec<f64> = (0..num_t).map(|t| {
            let sum: f64 = (0..num_b).map(|b| {
                let node = ca.batt_nodes.get(b).copied().unwrap_or(0);
                challenge.market.day_ahead_prices.get(t)
                    .and_then(|row| row.get(node).or_else(|| row.last()))
                    .copied().unwrap_or(0.0)
            }).sum();
            sum / num_b.max(1) as f64
        }).collect();

        let num_l = challenge.network.flow_limits.len();
        let mut premiums = vec![0.0_f64; num_t];
        if hp.anticipate_lmp && num_l > 0 {
            let base_prem = 20.0 * hp.lmp_premium_scale;
            for t in 0..num_t {
                if let Some(exo) = challenge.exogenous_injections.get(t) {
                    let f_exo = challenge.network.compute_flows(exo);
                    for l in 0..num_l {
                        let limit = challenge.network.flow_limits.get(l).copied().unwrap_or(0.0);
                        if limit <= 1e-6 { continue; }
                        let ratio = f_exo.get(l).copied().unwrap_or(0.0).abs() / limit;
                        if ratio > hp.lmp_threshold {
                            let proba = ((ratio - hp.lmp_threshold) / (1.0 - hp.lmp_threshold).max(1e-6)).clamp(0.0, 1.0);
                            let premium = base_prem * proba;
                            let sign_f = f_exo.get(l).copied().unwrap_or(0.0).signum();
                            for &(_, impact) in ca.ptdf_sparse.get(l).map(|v| v.as_slice()).unwrap_or(&[]) {
                                if impact.abs() > 1e-6 {
                                    premiums[t] += -impact * sign_f * premium / num_b.max(1) as f64;
                                }
                            }
                        }
                    }
                }
            }
        }

        let sdp_sigma_eff = if hp.use_sdp {
            let sigma = challenge.market.params.volatility;
            let rho_j = challenge.market.params.jump_probability;
            let alpha_j = challenge.market.params.tail_index;
            let jump_var = if alpha_j > 2.0 { rho_j * alpha_j / (alpha_j - 2.0) } else { rho_j * 4.0 };
            (sigma * sigma + jump_var).sqrt() * hp.sdp_sigma_scale
        } else { 0.0 };
        let global_mean_da: f64 = mean_da.iter().sum::<f64>() / num_t.max(1) as f64;

        const GH5_Z: [f64; 5] = [0.0, 0.9586, -0.9586, 2.0202, -2.0202];
        const GH5_W: [f64; 5] = [0.5333, 0.2221, 0.2221, 0.0113, 0.0113];

        let n = 2 * num_t;
        let m = 4 * num_t;
        let n_solves: usize = if hp.rcb_gh_mode == 0 { 1 } else { 5 };
        let mut plan_accum = vec![0.0_f64; n];

        for k in 0..n_solves {
            let (z_k, w_k) = if hp.rcb_gh_mode == 0 {
                (0.0_f64, 1.0_f64)
            } else {
                (GH5_Z[k], GH5_W[k])
            };

            let mut c_obj = vec![0.0_f64; n];
            let mut a_mat = vec![vec![0.0_f64; n]; m];
            let mut b_vec = vec![0.0_f64; m];

            for t in 0..num_t {
                let sigma_t = sdp_sigma_eff * (mean_da[t] / global_mean_da.max(1e-9)).powf(hp.sdp_sigma_het_alpha);
                let eff_price = (mean_da[t] + premiums[t]) * (1.0 + z_k * sigma_t);

                c_obj[t]         = (eff_price - tx) * dt;
                c_obj[num_t + t] = -(eff_price + tx) * dt;

                let p_d = if t == 0 { p_d_t0 } else { p_d_cap };
                let p_c = if t == 0 { p_c_t0 } else { p_c_cap };
                a_mat[t][t] = 1.0;           b_vec[t] = p_d;
                a_mat[num_t + t][num_t + t] = 1.0; b_vec[num_t + t] = p_c;

                let row_lo = 2 * num_t + t;
                for s in 0..=t {
                    a_mat[row_lo][s]         =  dt / eta_d;
                    a_mat[row_lo][num_t + s] = -eta_c * dt;
                }
                b_vec[row_lo] = (soc0 - soc_min).max(0.0);

                let row_hi = 3 * num_t + t;
                for s in 0..=t {
                    a_mat[row_hi][s]         = -dt / eta_d;
                    a_mat[row_hi][num_t + s] =  eta_c * dt;
                }
                b_vec[row_hi] = (soc_max - soc0).max(0.0);
            }

            if let (Some(sol), _) = super::lp::lp_solve_with_budget(n, m, &c_obj, &a_mat, &b_vec, 3000) {
                for i in 0..n { plan_accum[i] += w_k * sol[i]; }
            } else {
            }
        }

        let mut lp_obj = 0.0_f64;
        for t in 0..num_t {
            let eff_price = mean_da[t] + premiums[t];
            lp_obj += (eff_price - tx) * dt * plan_accum[t];
            lp_obj += -(eff_price + tx) * dt * plan_accum[num_t + t];
        }

        (plan_accum, lp_obj)
    }

    fn psc_disaggregate(
        challenge: &Challenge,
        state: &State,
        composite_action: f64,
    ) -> Vec<f64> {
        let num_b = challenge.num_batteries;
        let mut actions = vec![0.0_f64; num_b];
        if composite_action.abs() < 1e-9 || num_b == 0 { return actions; }

        let mut remaining = composite_action.abs();

        if composite_action > 0.0 {
            let mut order: Vec<usize> = (0..num_b).collect();
            order.stable_order_by(|&a, &b| {
                state.socs.get(b).copied().unwrap_or(0.0)
                    .partial_cmp(&state.socs.get(a).copied().unwrap_or(0.0))
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            for &b in &order {
                if remaining < 1e-9 { break; }
                let hi = state.action_bounds.get(b).map(|&(_, h)| h.max(0.0)).unwrap_or(0.0);
                let alloc = remaining.min(hi);
                actions[b] = alloc;
                remaining -= alloc;
            }
        } else {
            let mut order: Vec<usize> = (0..num_b).collect();
            order.stable_order_by(|&a, &b| {
                state.socs.get(a).copied().unwrap_or(0.0)
                    .partial_cmp(&state.socs.get(b).copied().unwrap_or(0.0))
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            for &b in &order {
                if remaining < 1e-9 { break; }
                let lo = state.action_bounds.get(b).map(|&(l, _)| (-l).max(0.0)).unwrap_or(0.0);
                let alloc = remaining.min(lo);
                actions[b] = -alloc;
                remaining -= alloc;
            }
        }
        actions
    }
}
mod lp {
    const LP_EPS: f64 = 1e-9;

    pub fn lp_solve_with_budget(
        n: usize, m: usize, c: &[f64], a: &[Vec<f64>], b: &[f64], max_pivots: usize,
    ) -> (Option<Vec<f64>>, usize) {
        let (sol, _, piv) = lp_solve_with_duals(n, m, c, a, b, max_pivots);
        (sol, piv)
    }

    #[inline(always)]
    fn first_below(v: &[f64], thr: f64) -> Option<usize> {
        let mut it = v.chunks_exact(8);
        let mut base = 0usize;
        for c in &mut it {
            let c: &[f64; 8] = c.try_into().unwrap();
            let mut any = false;
            for j in 0..8 {
                any |= c[j] < thr;
            }
            if any {
                return c.iter().position(|&x| x < thr).map(|j| base + j);
            }
            base += 8;
        }
        it.remainder().iter().position(|&x| x < thr).map(|j| base + j)
    }

    pub fn lp_solve_with_duals(
        n: usize, m: usize, c: &[f64], a: &[Vec<f64>], b: &[f64], max_pivots: usize,
    ) -> (Option<Vec<f64>>, Option<Vec<f64>>, usize) {
        if b.iter().any(|&x| x < -1e-6) {
            return (None, None, 0);
        }

        let n_vars = n + m;
        let rhs_col = n_vars;
        let n_cols = n_vars + 1;

        let mut tab = vec![0.0_f64; (m + 1) * n_cols];

        for i in 0..m {
            let off = i * n_cols;
            tab[off..off + n].copy_from_slice(&a[i][..n]);
            tab[off + n + i] = 1.0;
            tab[off + rhs_col] = b[i].max(0.0);
        }

        let off_obj = m * n_cols;
        for j in 0..n {
            tab[off_obj + j] = -c[j];
        }

        let mut basis: Vec<usize> = (n..n + m).collect();
        let mut is_basic = vec![false; n_vars];
        for i in 0..m {
            is_basic[n + i] = true;
        }
        let mut prow = vec![0.0_f64; n_cols];
        let mut pivots_used = 0usize;

        for pivot in 0..max_pivots {
            pivots_used = pivot + 1;
            let entering = match first_below(&tab[off_obj..off_obj + n_vars], -LP_EPS) {
                Some(j) => j,
                None => break,
            };

            let mut leaving_row = usize::MAX;
            let mut best_r = 0.0_f64;
            for i in 0..m {
                let row = &tab[i * n_cols..i * n_cols + n_cols];
                let (rhs, t) = (row[rhs_col], row[entering]);
                let r = rhs / t;
                let take = (t > LP_EPS) & ((leaving_row == usize::MAX) | (best_r > r));
                best_r = super::super::wide::sel(take, r, best_r);
                leaving_row = if take { i } else { leaving_row };
            }
            if leaving_row == usize::MAX {
                return (None, None, 0);
            }

            let lo = leaving_row * n_cols;
            let pivot_val = tab[lo + entering];
            if pivot_val.abs() < LP_EPS {
                return (None, None, 0);
            }
            for v in tab[lo..lo + n_cols].iter_mut() {
                *v /= pivot_val;
            }
            prow.copy_from_slice(&tab[lo..lo + n_cols]);

            for i in 0..=m {
                if i != leaving_row {
                    let row = &mut tab[i * n_cols..i * n_cols + n_cols];
                    let factor = row[entering];
                    if factor.abs() > 1e-15 {
                        super::super::wide::axpy::<true>(row, &prow, factor);
                    }
                }
            }

            is_basic[basis[leaving_row]] = false;
            is_basic[entering] = true;
            basis[leaving_row] = entering;
        }

        let mut x = vec![0.0_f64; n];
        for (i, &bv) in basis.iter().enumerate() {
            if bv < n {
                x[bv] = tab[i * n_cols + rhs_col].max(0.0);
            }
        }

        let mut y = vec![0.0f64; m];
        for i in 0..m {
            let slack_col = n + i;
            if !is_basic[slack_col] {
                y[i] = -tab[off_obj + slack_col];
                if y[i].abs() < LP_EPS { y[i] = 0.0; }
            } else {
                y[i] = 0.0;
            }
            if y[i] < 0.0 { y[i] = 0.0; }
        }

        (Some(x), Some(y), pivots_used)
    }
}
mod track_baseline {
    use super::helpers::{solve_with_hp, TrackHp};
    use anyhow::Result;
    use serde_json::{Map, Value};
    use tig_challenges::energy_arbitrage::{Challenge, Solution};

    fn defaults() -> TrackHp {
        TrackHp {
            soc_levels: 101,
            action_grid: 40,
            asca_iters: 25,
            ternary_iters: 25,
            convergence_tol: 1e-4,
            anticipate_lmp: true,
            lmp_threshold: 0.55,
            lmp_premium_scale: 0.25,
            jump_premium: 0.02,
            prune_ratio: 0.00,
            deflator_iters: 15,
            flow_margin: 1e-4,
            network_derating: 1.00,
            use_sdp: true,
            use_lp: true,
            lp_refine_sweeps: 0,
            use_cg: true,
            cg_iters: 5,
            sdp_sigma_het_alpha: 0.45,
            sdp_sigma_scale: 1.1,
            lambda_track: 0.0,
            use_analytical_pricing: true,
            use_morales_vi: false,
            use_lp_dual_warmstart: false,
            het_lmp_alpha: 0.0,
            use_lp_basis_warmstart: false,
            het_crate_alpha: 0.0,
            use_cg_lp_combine: false,
            k_clusters: 80,
            use_tree_search: false,
            ts_depth: 4,
            ts_iters_per_step: 1500,
            ts_ucb_c: 1.4,
            use_dfl_select: false,
            use_soc_ref_track: false,
            soc_ref_rho: 0.05,
            soc_ref_mu_cap: 0.5,
            soc_ref_gh_extreme: false,
            use_rcb_full_horizon: false,
            rcb_gh_mode: 0,
            use_pce_affine_recourse: false,
            cong_iters: 50,
            cong_alpha: 0.20,
            cong_decay: 0.15,
            cong_scale: 1.0,
            soc_levels_override: 71,
            cg_iters_override: 1,
            public_price_atoms: 0,
            recourse_paths: 0,
            recourse_weight: 0.5,
            recourse_choices: 2,
            recourse_midpoint: false,
            rough_window: 0,
            rough_stride: 2,
            rough_paths: 4,
            rough_segments: 2,
            rough_strength: 0.65,
            rough_line_segments: 1,
            pilot_feedback: 0,
            pilot_pairs: 2,
            pilot_power: 0.65,
            pilot_blend: 0.75,
            pilot_width: 1,
            pilot_joint: false,
            fleet_feedback: 0.0,
            partial_levels: 1,
            pilot_dual_price: 0.0,
            next_price_rule: 0,
            next_redispatch: 0,
            live_soc_knots: false,
            lmp_exact: 0,
            vdisc: 1.0,
            replan: 0,
            cong_avg: 0,
            cong_avg_frac: 0.5,
            net_dr: 1,
            net_dr_scale: 2.0,
            cong_fc: 1,
            plaw: 1,
            plaw_sigma: 1.0,
            plaw_cong: 1.0,
            plaw_jump: 0.7,
            plaw_jk: 4,
            plaw_ck: 3,
        }
    }

    pub fn solve(
        challenge: &Challenge,
        save_solution: &dyn Fn(&Solution) -> Result<()>,
        hyperparameters: &Option<Map<String, Value>>,
    ) -> Result<()> {
        let mut hp = defaults();
        hp.override_from_map(hyperparameters);
        if hp.soc_levels_override > 0 { hp.soc_levels = hp.soc_levels_override.max(3); }
        if hp.cg_iters_override > 0 { hp.cg_iters = hp.cg_iters.min(hp.cg_iters_override); }
        solve_with_hp(challenge, save_solution, hp)
    }
}

pub fn solve_challenge(
    challenge: &Challenge,
    save_solution: &dyn Fn(&Solution) -> Result<()>,
    hyperparameters: &Option<Map<String, Value>>,
) -> Result<()> {
    track_baseline::solve(challenge, save_solution, hyperparameters)
}

pub fn solve_search_challenge(
    challenge: &Challenge,
    save_solution: &dyn Fn(&Solution) -> Result<()>,
    hyperparameters: &Option<Map<String, Value>>,
    search: Option<&Map<String, Value>>,
) -> Result<()> {
    let Some(search) = search else {
        return solve_challenge(challenge, save_solution, hyperparameters);
    };
    let mut effective = hyperparameters.clone().unwrap_or_default();
    effective.extend(search.iter().map(|(key, value)| (key.clone(), value.clone())));
    solve_challenge(challenge, save_solution, &Some(effective))
}
