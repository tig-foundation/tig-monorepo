#[macro_use]
mod storage_planner;
pub mod track1;
pub mod track2;
pub mod track3;
pub mod track4;
pub mod track5;

mod compact_grid {
    pub(super) mod planner {
        const S: usize = 13;
        storage_planner_items!();
    }
}
mod medium_grid {
    pub(super) mod planner {
        const S:usize=21;
        storage_planner_items!();
    }
}
const ECONOMIC_BIDS:[f64;16]=[0.6039741883416491, 0.8760589694353925, 0.44328080966075634, -0.24885245629618663, -0.8440579340694272, 2.0258966976666, 0.07302127629731507, 0.8061793839904066, 0.1991270596574693, 0.6778055838153711, 0.37319951420186626, -0.2934443700753348, -0.2365648783637882, -0.7032114164655764, 0.401948544567616, 0.9727686270177479];
fn tile_mode()->u8{TILE.with(|v|v.get())}




thread_local! {
 static REPLAN_CADENCE: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
 static INVENTORY_VALUE83:std::cell::Cell<[f64;18]>=const{std::cell::Cell::new([0.;18])};
 static PILOT_PHASE:std::cell::Cell<usize>=const{std::cell::Cell::new(0)};
 static PRICE_SCENARIOS:std::cell::Cell<usize>=const{std::cell::Cell::new(0)};
 static NONLINEAR_STOCK:std::cell::Cell<usize>=const{std::cell::Cell::new(0)};
 static BID_CURVE87:std::cell::Cell<[f64;8]>=const{std::cell::Cell::new([0.;8])};
 static SHADOW_SCALE:std::cell::Cell<f64>=const{std::cell::Cell::new(1.)};
 static SHADOW_PROFILE:std::cell::Cell<[f64;7]>=const{std::cell::Cell::new([0.;7])};
 static PILOT_VALUE_POOL:std::cell::Cell<bool>=const{std::cell::Cell::new(false)};
 static CASH_POLICY: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
 static CASH_WINDOW: std::cell::RefCell<(usize, Vec<f64>)> = const { std::cell::RefCell::new((usize::MAX, Vec::new())) };
 static SECOND_PILOT_SPAN: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
 static TABLE_KERNEL:std::cell::Cell<usize>=const{std::cell::Cell::new(0)};
 static HORIZON:std::cell::Cell<usize>=const{std::cell::Cell::new(0)};
 static BID_SEARCH:std::cell::Cell<bool>=const{std::cell::Cell::new(false)};
 static TILE:std::cell::Cell<u8>=const{std::cell::Cell::new(0)};
 static AREA: std::cell::Cell<u8>=const{std::cell::Cell::new(0)};
    static NODE_FLEET: std::cell::Cell<u64> = const {std::cell::Cell::new(0)};
    static FORECAST_WINDOW: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static TEMPORAL_DUAL: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
    static ACTIVE_PILOT: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
    static STUDENT_MODE: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
    static DEMO_OFFER: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
    static STOCK_POLICY: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
    static PHYSICAL_MODEL: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
    static GROUP_POLICY: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
    static ROLLING_STUDENT: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
    static ROLLING_BELLMAN: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
    static FLOW_TABLEAU: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
    static EXACT_LP: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
    static SPARSE_PROJECTION: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static CONTINUOUS_MARKET: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
    static CONTINUOUS_MARKET_STAGE: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
    static SPOT_RESPONSE: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
    static PAIR_INVENTORY: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
}
fn rolling_forecast_window() -> usize { FORECAST_WINDOW.with(|value| value.get()) }
fn dual_policy_mode() -> u8 { TEMPORAL_DUAL.with(|value|value.get()) }
fn active_pilot_mode() -> u8 { ACTIVE_PILOT.with(|value| value.get()) }
fn student_mode() -> u8 { STUDENT_MODE.with(|value| value.get()) }
fn demo_offer_mode() -> u8 { DEMO_OFFER.with(|value| value.get()) }
fn stock_policy_mode() -> u8 { STOCK_POLICY.with(|value| value.get()) }
fn physics_mode() -> u8 { PHYSICAL_MODEL.with(|value| value.get()) }
fn group_model_mode() -> u8 { GROUP_POLICY.with(|value| value.get()) }
fn rolling_student_mode() -> u8 { ROLLING_STUDENT.with(|value| value.get()) }
fn rolling_bellman_mode() -> u8 { ROLLING_BELLMAN.with(|value| value.get()) }
fn flow_tableau_mode() -> u8 { FLOW_TABLEAU.with(|value| value.get()) }
fn exact_lp_mode() -> u8 { EXACT_LP.with(|value| value.get()) }
fn sparse_projection_on() -> bool { SPARSE_PROJECTION.with(|value| value.get()) }
fn continuous_market_mode() -> u8 { CONTINUOUS_MARKET.with(|value| value.get()) }
fn continuous_market_stage() -> u8 { CONTINUOUS_MARKET_STAGE.with(|value| value.get()) }
fn spot_response_mode() -> u8 { SPOT_RESPONSE.with(|value| value.get()) }
fn pair_inventory_mode() -> u8 { PAIR_INVENTORY.with(|value| value.get()) }
use anyhow::{anyhow, Result};
use serde_json::{Map, Value};
use tig_challenges::energy_arbitrage::*;



pub use self::track1 as track_t1;
pub use self::track3 as track_t3;
pub use self::track5 as track_t5;
pub use self::track2 as wasserwert_t2;
pub use self::track4 as wasserwert_t4;


fn merge_hp(
    user_hp: &Option<Map<String, Value>>,
    defaults: Vec<(&str, Value)>,
) -> Option<Map<String, Value>> {
    let mut m = user_hp.clone().unwrap_or_default();
    for (k, v) in defaults {
        m.entry(k.to_string()).or_insert(v);
    }
    Some(m)
}

pub fn solve_challenge(
    challenge: &Challenge,
    save_solution: &dyn Fn(&Solution) -> Result<()>,
    user_hp: &Option<Map<String, Value>>,
) -> Result<()> {
    TABLE_KERNEL.with(|v|v.set(0));
    SHADOW_SCALE.with(|v|v.set(1.));
    SHADOW_PROFILE.with(|v|v.set([0.;7]));
    PILOT_VALUE_POOL.with(|v|v.set(false));
    CASH_POLICY.with(|v| v.set(0));
    CASH_WINDOW.with(|v| v.borrow_mut().0=usize::MAX);
    SECOND_PILOT_SPAN.with(|v| v.set(0));
    REPLAN_CADENCE.with(|v| v.set(0));
    winner_value::set(0);
    offer_distribution::set(0);
    offer_power::set([0.;8]);
    self_availability::set(0);
    track_t5::configure_pricing(0);
    track_t5::configure_coupled(0);
    power_available::set(0);
    ordered_flows::set(0);
    TILE.with(|v|v.set(0)); grid_inputs::reset();
    AREA.with(|value|value.set(0));
    NODE_FLEET.with(|value|value.set(0));
    FORECAST_WINDOW.with(|value| value.set(0));
    TEMPORAL_DUAL.with(|value|value.set(0));
    ACTIVE_PILOT.with(|value| value.set(0));
    PAIR_INVENTORY.with(|value| value.set(0));
    SPOT_RESPONSE.with(|value| value.set(0));
    STUDENT_MODE.with(|value| value.set(0));
    DEMO_OFFER.with(|value| value.set(0));
    STOCK_POLICY.with(|value| value.set(0));
    PHYSICAL_MODEL.with(|value| value.set(0));
    GROUP_POLICY.with(|value| value.set(0));
    ROLLING_STUDENT.with(|value| value.set(0));
    ROLLING_BELLMAN.with(|value| value.set(0));
    FLOW_TABLEAU.with(|value| value.set(0));
    EXACT_LP.with(|value| value.set(0));
    SPARSE_PROJECTION.with(|value| value.set(false));
    CONTINUOUS_MARKET.with(|value| value.set(0));
    CONTINUOUS_MARKET_STAGE.with(|value| value.set(0));
    expert_value::set_model(0);
    marginal_value::set_plan(0);
    BID_SEARCH.with(|v|v.set(false));
    HORIZON.with(|v|v.set(0));
    let mut user_hp = user_hp.clone();
    let overlay = match user_hp.as_mut().and_then(|hp| hp.remove("a060_search")) {
        None => None,
        Some(Value::Object(tracks)) => Some(tracks),
        Some(_) => return Err(anyhow!("a060_search must be an object keyed by track")),
    };
    const RELEASE_PROFILES: &str = r#"{
    "t1": {
        "k_clusters": 96,
        "plaw_jump": 0.55,
        "rough_line_segments": 3,
        "rough_paths": 4,
        "rough_segments": 2,
        "rough_strength": 0.9,
        "rough_stride": 1,
        "rough_window": 2,
        "pilot_feedback": 2,
        "pilot_joint": true,
        "partial_levels": 2,
        "live_soc_knots": true,
        "next_price_rule": 3,
        "next_redispatch": 2
    },
    "t2": {
        "dp_exact": 1,
        "feedback_conditional": 1,
        "feedback_fit_pairs": 2,
        "feedback_gate_pairs": 3,
        "feedback_half_width": 4,
        "feedback_persistent": 0,
        "grid": 48,
        "live_exact_base": 0,
        "live_lp_knots": 1,
        "live_lp_seg": 4,
        "lp_exact": 2,
        "research_grid": 1,
        "rt_cache_recourse": 1,
        "rt_derivative_batteries": 12,
        "rt_pair_fraction": 0.45,
        "rt_pair_limit": 2,
        "rt_pair_mode": 2,
        "rt_recourse": 3,
        "rt_recourse_min_loss": 0.2,
        "rt_recourse_paths": 3,
        "rt_recourse_strength": 0.65,
        "scenario_feedback": 1,
        "dp_net_cap_mode": 2,
        "dp_net_cap_strength": 0.22,
        "dp_net_cap_risk": 0.2,
        "nu_scale": 3.2,
        "fleet_value_weight": 0.05,
        "fleet_shadow_weight": 1.0,
        "fleet_region_mode": 3,
        "network_planner": 408296
    },
    "t3": {
        "blk_trust": 1.0,
        "ct_fit_levels": 17,
        "ct_replan": 22,
        "ct_replan_rounds": 54,
        "ct_rounds": 96,
        "ct_scen": 1,
        "dp_soc_cap": 41,
        "search_block_commit": 1,
        "search_block_steps": 3,
        "search_compact_columns": true,
        "search_fast_policy_knots": true,
        "search_line_cache": true,
        "search_replan_anchor": 0.12,
        "search_replan_window": 96,
        "search_screen_lp": true,
        "search_term_error": 0.8,
        "search_terminal_segments": 3,
        "search_water_bellman": 4,
        "linepulse_delivery_above": 0.12,
        "linepulse_delivery_below": 0.055,
        "pulse_mode": 1,
        "network_planner": 1715238141311520,
        "water_table": 2,
        "expert_blend": 0.08,
        "r64_student": 1,
        "r65_roll": 2,
        "r67_flow": 3,
        "r69_node": 1,
        "r66_bellman": 3,
        "r72_sparse_projection": 1,
        "r71_lp": 3,
        "r72_horizon": 1,
        "r73_cadence": 27,
        "r74_pair_prefix": 48,
        "table_kernel": 0,
        "cash_policy": 1,
        "shadow_value_scale": 0.952552,
        "inventory_value83": [
            -1.6643188495827188,
            1.3802987415449361,
            -1.3334777199023609,
            0.5690327970695481,
            -3.245562853099651,
            -0.4250070163396118,
            0.2825911012550162,
            0.435949817493239,
            -3.1490968432926434,
            6.604195896015238,
            -1.3276541742227954,
            -1.4804456200155716,
            0.3161539044293779,
            2.211656936575426,
            3.3236206452710597,
            -2.335520086059591,
            0.12,
            12.0
        ],
        "price_scenarios95": 2,
        "nonlinear_stock": 6,
        "physical_saturation110": 3,
        "coupled_dispatch114": 1
    },
    "t4": {
        "dispatch_segments": 2,
        "exact_dispatch_cache": true,
        "feedback_damping": 0.95,
        "feedback_half_width": 0,
        "forecast_blend": 0.5,
        "forecast_pair_passes": 1,
        "forecast_shock": 0.27,
        "profit_gate": false,
        "prune_direction": false,
        "warm_start": true,
        "network_planner": 1715240288795232,
        "expert_blend": 0.12,
        "water_table": 3,
        "r64_student": 2,
        "r66_stock": 1,
        "r66_offer": 2,
        "r66_bellman": 3,
        "r68_shape": 1,
        "r69_node": 1,
        "r73_grid": 13
    },
    "t5": {
        "dp_soc_levels": 25,
        "pilot_der_shrink": 6.0,
        "pilot_der_win": 1,
        "pilot_gh": 5,
        "pilot_prem_scale": 0.860375,
        "pilot_prem_win": 1,
        "pilot_seg_k": 1,
        "pilot_soc_levels": 13,
        "search_cache_dp_transitions": true,
        "search_derate_block": 1,
        "search_dispatch_segments": 2,
        "search_pilot_fold": false,
        "search_pilot_rounds": 2,
        "search_pilot_stride": 1,
        "search_pilot_table": true,
        "search_premium_edges": 1.0,
        "search_screen_lines": true,
        "search_term_stack": true,
        "prem_split": 0.268125,
        "search_reuse_pilot": true,
        "pilot_cheap_mid": 1,
        "search_lead_start": 112,
        "search_lead_stride": 2,
        "search_lead_strength": 1.1595,
        "search_terminal_region": 1,
        "search_terminal_region_start": 112,
        "search_terminal_region_strength": 1.19625,
        "search_expert_weight": 0.095,
        "search_expert_cap": 0.45,
        "search_water_dp": 3,
        "search_sale_spread": 3,
        "search_teach66": 5,
        "search_pilot_hybrid": 2,
        "search_pilot_distill": 0.0,
        "search_ordered_dp": true,
        "search_lp_batch": 16,
        "search_pilot_fleet": 1,
        "search_pilot_fleet_batch": 16,
        "search_pilot_polish": 3,
        "search_lp_certify": true,
        "search_lp_row_packets": 0,
        "search_lp_topology": false,
        "pilot_avg_mode": 0,
        "pilot_damp": 0.34575,
        "search_lp_pivots": 1,
        "dp_power_scale": 0.473375,
        "pilot_gamma": 0.603785,
        "dp_value_curv_coef": 0.70525,
        "cash_policy5": 1,
        "reservation_curve87": [
            -0.0,
            -0.0336,
            -0.0,
            -0.02125,
            -0.0,
            -0.0,
            -0.0,
            -0.0
        ],
        "dp_power_scale_dis": 0.3972,
        "rolling_cap": 5,
        "observed_window": 4,
        "math_layout103": 1,
        "winner_teacher107": 2
    }
}"#;
    let mut search: Map<String, Value> =
        if overlay.is_some() || user_hp.as_ref().map_or(true, |hp| hp.is_empty()) {
            serde_json::from_str(RELEASE_PROFILES)?
        } else {
            Map::new()
        };
    if let Some(tracks) = overlay {
        for (track, edits) in tracks {
            let Value::Object(edits) = edits else {
                return Err(anyhow!("a060_search.{track} must be an object"));
            };
            let inherited = search.entry(track).or_insert_with(|| Value::Object(Map::new()));
            inherited.as_object_mut()
                .ok_or_else(|| anyhow!("invalid frozen track profile"))?
                .extend(edits);
        }
    }
    let track_search = |track: &str| -> Result<Option<&Map<String, Value>>> {
        match search.get(track) {
            None => Ok(None),
            Some(Value::Object(hp)) => Ok(Some(hp)),
            Some(_) => Err(anyhow!("a060_search.{track} must be an object")),
        }
    };
    let track = match challenge.num_batteries {
        1..=15 => Some("t1"),
        16..=30 => Some("t2"),
        31..=50 => Some("t3"),
        51..=80 => Some("t4"),
        81..=150 => Some("t5"),
        _ => None,
    };
    if let Some(track) = track {
        if let Some(config) = track_search(track)? {
            if track == "t3" {
                INVENTORY_VALUE83.with(|v|{let mut k=[0.;18]; if let Some(r)=config.get("inventory_value83").and_then(Value::as_array).filter(|x|x.len()==18){for (i,x)in r.iter().enumerate(){k[i]=x.as_f64().unwrap_or(0.);}}v.set(k);});
                PILOT_PHASE.with(|v|v.set(config.get("pilot_phases").and_then(Value::as_u64).unwrap_or(0) as usize));
                PRICE_SCENARIOS.with(|v|v.set(config.get("price_scenarios95").and_then(Value::as_u64).unwrap_or(0) as usize));
                NONLINEAR_STOCK.with(|m|m.set(config.get("nonlinear_stock").and_then(Value::as_u64).unwrap_or(0) as usize));
                BID_CURVE87.with(|v|{let mut k=[0.;8]; if let Some(r)=config.get("reservation_curve87").and_then(Value::as_array).filter(|x|x.len()==8){for(i,x)in r.iter().enumerate(){k[i]=x.as_f64().unwrap_or(0.);}}v.set(k);});
                let scale=config.get("shadow_value_scale").and_then(Value::as_f64).unwrap_or(1.);
                SHADOW_SCALE.with(|v|v.set(scale.clamp(0.55,1.35)));
                PILOT_VALUE_POOL.with(|v|v.set(config.get("pilot_value_pool").and_then(Value::as_bool).unwrap_or(false)));
                if let Some(raw)=config.get("shadow_profile").and_then(Value::as_array).filter(|a|a.len()==7){
                    let mut weights=[0.;7];for (w,x)in weights.iter_mut().zip(raw){*w=x.as_f64().unwrap_or(0.).clamp(-0.5,0.5);}
                    SHADOW_PROFILE.with(|v|v.set(weights));
                }
                let policy = config.get("cash_policy").and_then(Value::as_u64).unwrap_or(0);
                CASH_POLICY.with(|v| v.set(if (1..=2).contains(&policy) {policy as usize} else {0}));
                let span = config.get("r74_pair_prefix").and_then(Value::as_u64).unwrap_or(0);
                SECOND_PILOT_SPAN.with(|v| v.set(span.min(challenge.num_steps as u64) as usize));
                let cadence = config.get("r73_cadence").and_then(Value::as_u64).unwrap_or(0);
                REPLAN_CADENCE.with(|v| v.set(match cadence { 27 | 32 => cadence as u8, _ => 0 }));
            }
            TABLE_KERNEL.with(|v|v.set(config.get("table_kernel").and_then(Value::as_u64).unwrap_or(0) as usize));
            NODE_FLEET.with(|value|value.set(config.get("r69_node").and_then(Value::as_u64).unwrap_or(0).min(2)));
            EXACT_LP.with(|value| value.set(config.get("r71_lp").and_then(Value::as_u64).unwrap_or(0).min(3) as u8));
            SPARSE_PROJECTION.with(|value| value.set(config.get("r72_sparse_projection").and_then(Value::as_u64) == Some(1)));
            if track == "t4" && config.get("r68_shape").and_then(Value::as_u64) == Some(1) {
                FORECAST_WINDOW.with(|value| value.set(20));
            }
            winner_value::set(config.get("winner_teacher107").and_then(Value::as_u64).unwrap_or(0).min(3) as u8);
            offer_distribution::set(config.get("premium_risk109").and_then(Value::as_u64).unwrap_or(0).min(6) as usize);
            let mut reachable=[0.;8];
            if let Some(a)=config.get("reachable_coeff113").and_then(Value::as_array).filter(|a|a.len()==8){
                for (w,x)in reachable.iter_mut().zip(a){*w=x.as_f64().unwrap_or(0.).clamp(-0.5,0.5);}
            }
            offer_power::set(reachable);
            track_t5::configure_pricing(config.get("dispatch_pricing115").and_then(Value::as_u64).unwrap_or(0).min(15) as usize);
            track_t5::configure_coupled(config.get("coupled_dispatch114").and_then(Value::as_u64).unwrap_or(0).min(31) as usize);
            self_availability::set(config.get("own_available111").and_then(Value::as_u64).unwrap_or(0).min(8) as usize);
            power_available::set(config.get("physical_saturation110").and_then(Value::as_u64).unwrap_or(0).min(6) as usize);
            ordered_flows::set(config.get("math_layout103").and_then(Value::as_u64).unwrap_or(0) as u8);
            TILE.with(|v|v.set(config.get("r70_tile").and_then(Value::as_u64).unwrap_or(0).min(2) as u8));
            AREA.with(|v|v.set(config.get("r70_area").and_then(Value::as_u64).unwrap_or(0).min(5) as u8));
            BID_SEARCH.with(|v|v.set(track=="t3" && config.get("r70_offer").and_then(Value::as_u64)==Some(1)));
            HORIZON.with(|v|v.set(config.get("r72_horizon").and_then(Value::as_u64).unwrap_or(0) as usize));
            let expert_blend=config.get("expert_blend").and_then(Value::as_f64).unwrap_or(0.0).clamp(0.0,2.0);
            expert_value::set_blend(expert_blend);
            expert_value::set_model(config.get("r60_expert").and_then(Value::as_u64).unwrap_or(0).min(6) as u8);
            TEMPORAL_DUAL.with(|value|value.set(config.get("r60_dual").and_then(Value::as_u64).unwrap_or(0).min(3) as u8));
            DEMO_OFFER.with(|value| value.set(config.get("r66_offer").and_then(Value::as_u64).unwrap_or(0).min(2) as u8));
            STOCK_POLICY.with(|value| value.set(config.get("r66_stock").and_then(Value::as_u64).unwrap_or(0).min(4) as u8));
            PHYSICAL_MODEL.with(|value| value.set(config.get("r67_physics").and_then(Value::as_u64).unwrap_or(0).min(2) as u8));
            GROUP_POLICY.with(|value| value.set(config.get("r67_group").and_then(Value::as_u64).unwrap_or(0).min(1) as u8));
            ROLLING_STUDENT.with(|value| value.set(config.get("r65_roll").and_then(Value::as_u64).unwrap_or(0).min(7) as u8));
            ROLLING_BELLMAN.with(|value| value.set(config.get("r66_bellman").and_then(Value::as_u64).unwrap_or(0).min(3) as u8));
            FLOW_TABLEAU.with(|value| value.set(config.get("r67_flow").and_then(Value::as_u64).unwrap_or(0).min(31) as u8));
            CONTINUOUS_MARKET.with(|value| value.set(config.get("r68_law").and_then(Value::as_u64).unwrap_or(0).min(3) as u8));
            CONTINUOUS_MARKET_STAGE.with(|value| value.set(config.get("r68_law_stage").and_then(Value::as_u64).unwrap_or(0).min(2) as u8));
            STUDENT_MODE.with(|value| value.set(config.get("r64_student").and_then(Value::as_u64).unwrap_or(0).min(5) as u8));
            SPOT_RESPONSE.with(|value| value.set(config.get("r62_spread").and_then(Value::as_u64).unwrap_or(0).min(3) as u8));
            PAIR_INVENTORY.with(|value| value.set(config.get("r62_pair").and_then(Value::as_u64).unwrap_or(0).min(2) as u8));
            ACTIVE_PILOT.with(|value| value.set(config.get("r63_active").and_then(Value::as_u64).unwrap_or(0).min(5) as u8));
            marginal_value::set_plan(config.get("water_table").and_then(Value::as_u64).unwrap_or(0) as u8);
            if expert_blend>1.0 { return track_t3::solve_network(challenge,save_solution,32); }
            if let Some(options) = config.get("stochastic_fleet").and_then(Value::as_object) {
                let mut hp = merge_hp(&user_hp, hyperparameters::track_t5_defaults()).unwrap_or_default();
                if let Some(profile) = track_search("t5")? {
                    hp.extend(profile.clone());
                }
                hp.extend(options.clone());
                return track_t5::solve_search_challenge(challenge, save_solution, &Some(hp), None);
            }
            if let Some(options) = config.get("joint_dispatch").and_then(Value::as_object) {
                let mut hp=merge_hp(&user_hp, hyperparameters::track_t3_defaults()).unwrap_or_default();
                if let Some(frozen)=track_search("t3")? { hp.extend(frozen.clone()); }
                hp.extend(options.clone());
                return track_t3::solve_joint_dispatch(challenge, save_solution, &Some(hp), options);
            }
            if config.get("dual_policy").and_then(Value::as_bool) == Some(true) {
                let hp = merge_hp(&user_hp, hyperparameters::track_t3_defaults());
                let mut dual = track_search("t3")?.cloned().unwrap_or_default();
                if track != "t3" {
                    // Carry across only parameters used by the dual-price controller.
                    for (key, value) in config {
                        if key.starts_with("ct_") || key.starts_with("dp_") || key.starts_with("search_")
                            || key.starts_with("linepulse_") || key == "pulse_mode" {
                            dual.insert(key.clone(), value.clone());
                        }
                    }
                }
                return track_t3::solve_search_challenge(challenge, save_solution, &hp, Some(&dual));
            }
        }
        if let Some(mode) = track_search(track)?.and_then(|cfg| cfg.get("network_planner")).and_then(Value::as_u64) {
            if track == "t3" {
                match track_search(track)?.and_then(|cfg|cfg.get("r75_live_grid")).and_then(Value::as_u64) {
                    Some(13)=>return compact_grid::planner::solve_mode(challenge,save_solution,mode as usize),
                    Some(21)=>return medium_grid::planner::solve_mode(challenge,save_solution,mode as usize),
                    _=>{}
                }
            }
            if track == "t4" && track_search(track)?.and_then(|cfg| cfg.get("r73_grid")).and_then(Value::as_u64) == Some(13) {
                return compact_grid::planner::solve_mode(challenge, save_solution, mode as usize);
            }
            return track_t3::solve_network(challenge, save_solution, mode as usize);
        }
    }
    match challenge.num_batteries {
        n if n <= 15 => {
            let hp = merge_hp(&user_hp, hyperparameters::track_t1_defaults());
            track_t1::solve_search_challenge(challenge, save_solution, &hp, track_search("t1")?)
        }
        n if n <= 30 => {
            // Frozen T2 research configuration; explicit caller HP wins.
            let hp = merge_hp(&user_hp, vec![
                ("grid", hyperparameters::n(28)),
                ("sdp_q", hyperparameters::n(5)),
                ("sdp_qj", hyperparameters::n(2)),
                ("cong_prem", hyperparameters::n(1)),
                ("lp_seg", hyperparameters::n(1)),
                ("samples", hyperparameters::n(4)),
                ("gate_k", hyperparameters::n(8)),
            ]);
            wasserwert_t2::solve_search_challenge(challenge, save_solution, &hp, track_search("t2")?)
        }
        n if n <= 50 => {
            let hp = merge_hp(&user_hp, hyperparameters::track_t3_defaults());
            track_t3::solve_search_challenge(challenge, save_solution, &hp, track_search("t3")?)
        }
        n if n <= 80 => wasserwert_t4::solve_search_challenge(challenge, save_solution, &user_hp, track_search("t4")?),
        n if n <= 150 => {
            let hp = merge_hp(&user_hp, hyperparameters::track_t5_defaults());
            track_t5::solve_search_challenge(challenge, save_solution, &hp, track_search("t5")?)
        }
        n => Err(anyhow!("energy_talos_v2: unsupported num_batteries={}", n)),
    }
}

pub fn help() {
    println!("energy_talos_v2: use {{}} to load the frozen five-track profile.");
    println!("The frozen five-track defaults are selected automatically.");
}

fn economic_curve(c:&tig_challenges::energy_arbitrage::Challenge,t:usize,node:usize,mark:f64,neutral:f64,k:&[f64;8])->(f64,f64,f64){
    let h=c.num_steps;let price=|j:usize|c.market.day_ahead_prices[(t+j).min(h-1)][node];
    let short=(price(2)+price(4)+price(7))/3.;let later=(price(12)+price(18)+price(26))/3.;
    let tail=(1.-(h-t)as f64/40.).max(0.);
    let level=k[0]+k[1]*(mark-short).clamp(-90.,90.)+k[3]*(mark-neutral).clamp(-75.,75.)+k[4]*(short-later).clamp(-65.,65.)+k[5]*tail;
    (mark,level.clamp(-20.,20.),(k[6]+k[7]*(short-later).abs().min(50.)).clamp(-8.,8.))
}

// Shared support modules used by the track implementations.

mod cycle_price {
use tig_challenges::energy_arbitrage::Challenge;

/// Forecast features in price units of $50/MWh. The only future values here
/// are published day-ahead prices. Observed market prices enter separately.
pub fn forecast(ch: &Challenge, t: usize, node: usize) -> [f64; 7] {
    let da = &ch.market.day_ahead_prices;
    let now = da[t][node];
    let average = |len: usize| {
        let end = (t + 1 + len).min(ch.num_steps);
        if end <= t + 1 { return now; }
        da[t + 1..end].iter().map(|row| row[node]).sum::<f64>() / (end - t - 1) as f64
    };
    let end = (t + 17).min(ch.num_steps);
    let low = da[t..end].iter().map(|p| p[node]).fold(now, f64::min);
    let high = da[t..end].iter().map(|p| p[node]).fold(now, f64::max);
    [1.0, (now - 50.0)/50.0, (average(4)-now)/50.0, (average(16)-now)/50.0,
     (average(48)-now)/50.0, (high-low)/50.0, (ch.num_steps-t).min(24) as f64/24.0]
}

pub fn features(base: &[f64; 7], soc: f64, common: f64, spot: f64) -> [f64; 12] {
    let inventory = soc - 0.5;
    [base[0],base[1],base[2],base[3],base[4],base[5],base[6],
     inventory,inventory*(1.0-base[6]),inventory*base[5],common/50.0,spot/50.0]
}

pub fn threshold(base: &[f64;7], soc: f64, common: f64, da: f64, batteries: usize) -> f64 {
    let coefficients = if batteries <= 15 { &SMALL } else { &MID };
    let input = features(base,soc,common,0.0);
    let offset: f64 = input.iter().zip(coefficients).map(|(x,w)| x*w).sum();
    (da - 50.0 * offset / coefficients[11]).clamp(-100.0, 450.0)
}
const SMALL: [f64;12] = [0.34445945778, 0.58500186165, -0.33039179316, -0.63606528453, -1.71555964348, -0.24164250863, -0.25734957104, 0.71577709309, -0.11932537944, 0.32173509713, 1.03692047329, 3.18874018269];
const MID: [f64;12] = [0.39560253521, 0.42267130141, -0.2763317368, -0.52862191358, -1.21235251048, -0.27301068259, -0.36674943146, 0.56560112498, -0.18298513464, 0.2120181409, -0.12151078615, 3.50869829288];
}

mod grid_inputs {
use std::{cell::RefCell,rc::Rc};
use tig_challenges::energy_arbitrage::Challenge;
thread_local!{static GRID:RefCell<Option<Rc<Vec<Vec<f64>>>>>=const{RefCell::new(None)};}
pub fn reset(){ GRID.with(|c|c.borrow_mut().take()); }
fn tiled(c:&Challenge)->Vec<Vec<f64>>{
    const LANES:usize=8;
    let rows=&c.exogenous_injections;let h=rows.len();let n=c.network.num_nodes;let l=c.network.num_lines;
    let mut output=vec![vec![0.0;l];h];let mut tile=vec![[0.0;LANES];n];
    for t in (0..h).step_by(LANES){
        let count=(h-t).min(LANES);
        for z in 0..count {for (target,x) in tile.iter_mut().zip(&rows[t+z]){target[z]=*x;}}
        for (line,coeff) in c.network.ptdf.iter().enumerate(){
            let mut sum=[-0.0;LANES];
            for (&p,activity) in coeff.iter().zip(&tile){for z in 0..LANES{sum[z]+=p*activity[z];}}
            for z in 0..count{output[t+z][line]=sum[z];}
        }
    }
    output
}
pub fn all(c:&Challenge)->Rc<Vec<Vec<f64>>>{
    GRID.with(|r|r.borrow_mut().get_or_insert_with(||Rc::new(tiled(c))).clone())
}
pub fn row(c:&Challenge,t:usize)->Vec<f64>{
    if super::tile_mode()==0{return c.network.compute_flows(&c.exogenous_injections[t]);}
    all(c)[t].clone()
}
}

mod winner_value {
//! Infer the marginal price of stored energy from verified public schedules.
//! Network opportunities use only published injections and day-ahead prices.
use std::cell::{Cell, RefCell};
use tig_challenges::energy_arbitrage::{Challenge,State};
mod network { 
use tig_challenges::energy_arbitrage::Challenge;

pub const K:usize=8;
pub struct Windows{steps:usize,slots:Vec<usize>,values:Vec<[f64;K]>}
impl Windows{
    pub fn new(ch:&Challenge,flows:&[Vec<f64>])->Self{
        let h=ch.num_steps;
        let mut slots=vec![usize::MAX;ch.network.num_nodes];
        let mut nodes=Vec::new();
        for b in &ch.batteries {
            if slots[b.node]==usize::MAX{slots[b.node]=nodes.len();nodes.push(b.node);}
        }
        let mut values=vec![[0.;K];nodes.len()*h];
        for (i,&node) in nodes.iter().enumerate(){
            // Only lines that this node could load with a reference 25 MW transfer.
            // Slack balancing is the same as in the public challenge.
            let mut reach=vec![[1.0_f64;2];h];
            for (line,(row,&limit)) in ch.network.ptdf.iter().zip(&ch.network.flow_limits).enumerate(){
                let impact=25.*(row[node]-row[ch.network.slack_bus]);
                if impact.abs()<1e-9 || limit<=1e-9 {continue;}
                for (time,cap) in reach.iter_mut().enumerate(){
                    let base=flows[time][line];
                    let up=((limit-base)/impact.abs()).clamp(0.,1.);
                    let down=((limit+base)/impact.abs()).clamp(0.,1.);
                    let (buy,sell)=if impact>0.{(down,up)}else{(up,down)};
                    cap[0]=cap[0].min(buy);cap[1]=cap[1].min(sell);
                }
            }
            // Prefix sums include only public future injection capacities and DA prices.
            let mut sum=vec![[0.;4];h+1];
            for t in 0..h{
                let da=ch.market.day_ahead_prices[t][node]/50.;
                let features=[1.-reach[t][0],1.-reach[t][1],(1.-reach[t][0])*da,(1.-reach[t][1])*da];
                for q in 0..4{sum[t+1][q]=sum[t][q]+features[q];}
            }
            for t in 0..h{
                let start=(t+1).min(h-1);
                for (z,len) in [8,32].into_iter().enumerate(){
                    let end=(start+len).min(h);let n=(end-start)as f64;
                    for q in 0..4{values[i*h+t][z*4+q]=(sum[end][q]-sum[start][q])/n;}
                }
            }
        }
        Self{steps:h,slots,values}
    }
    pub fn at(&self,node:usize,t:usize)->[f64;K]{self.values[self.slots[node]*self.steps+t]}
}
 }

const PRICES:[[ [f64;39];3];2]=[[[0.969975003279019, 0.9365628387615447, 0.11935830018702227, 0.06447390199881821, -0.03980625164863365, 0.046755232525361706, -0.015870465119202665, 0.03474949287200411, 0.03255311368603293, -0.12568934266938073, 0.10372904099907408, -0.017251199350112944, 0.11983777027109674, -0.08186083533228238, -0.015153940016056102, 2.1218202225353863e-05, 2.02078125683128e-05, -0.003233550971655604, 0.8395163028067361, -0.10263147704937114, 0.06635900901514621, 0.03252882082213757, -0.05488440799083341, -0.04279932254715234, 0.03381053467856446, 0.021220679856475983, -0.041762299953696125, 0.010618279530422282, -0.041852607391682554, 0.029603983578134554, 0.021271759637707936, -0.04722756369832328, 0.0051787212789470285, 0.0021911057919468684, 0.009229388767142764, -0.034090566278297096, -0.0583369523365576, -0.022392465202544554, -0.013968465322440789], [0.9715146344096951, 0.9349746658328639, 0.12649036468721486, 0.06058562861161711, -0.05327373157039632, 0.04404750232692419, -0.009997653631575582, 0.04726601645216313, 0.03373427547887591, -0.13112546348661605, 0.11260689360789455, -0.02927312331141725, 0.12455824513840502, -0.08392673936130168, -0.024224854962084312, 2.125188165812547e-05, 2.0239888216868603e-05, -0.00050186135599134, 0.8344125074080021, -0.1270344380647012, 0.07664633951031734, 0.029609864269209963, -0.06590474921532265, -0.06232185854705424, 0.035890089091198514, 0.02948920955736207, -0.055084422268450395, 0.0013652734670034968, -0.028602262763620073, 0.049677986173174926, -0.005742061940401816, -0.05415310722703007, 0.0034557678671677254, 0.018565141534357323, -0.008160964480458641, -0.07571044972591774, -0.019610244164303268, -0.008814406385644088, -0.007655519929049473], [0.9810050810674257, 0.908731671730892, 0.1714960239875246, 0.10886921554081146, -0.038740399980206605, 0.01723004543813094, -0.047639334624810445, 0.07882229378954006, 0.04197240158711467, -0.11568741246331046, 0.02006202278561287, -0.0789512511359985, 0.06871329377265879, -0.09969217864113931, 0.004034263184763613, 2.1459485175402823e-05, 2.0437605855571377e-05, 0.001252594791224757, 0.7561249450414803, -0.11049604372993248, 0.03216020634535347, 0.038691572478102475, -0.06262680333627017, -0.05826845809215558, -0.018613999063853953, 0.028896268593799762, 0.006112478369643543, -0.003217294366740819, -0.0262454906917204, 0.03370960605273325, -0.006999733205994779, -0.025888585927252128, 0.00025350661782247506, 0.009120945069938297, 0.006931160789893695, -0.04369585140347789, -0.027874427144234395, 0.006919864538355688, -0.056470967482161925]], [[0.9094111025031058, 0.9161213722802493, 0.11646330778864818, 0.11572800594442376, -0.08541183688512763, -0.0177323976227364, -0.02481110242843801, 0.04190070064107733, 0.06651736709417692, -0.08032628508131705, -0.5113512891395466, -0.125092526105179, -0.055026801660012066, -0.12467520967877484, -0.2251288513891771, 1.989336695856902e-05, 1.8946064635481345e-05, -0.012074106639609982, 0.9343965238760358, -0.037618566224579424, 0.048933235272698335, 0.08208291646860445, -0.0007352770163321314, 0.009589086983685704, -0.037312465156634424, -0.04904596902745977, -0.006450298375370129, 0.025380576368174902, 0.024498876022560852, 0.023004300972459098, 0.00026180566550867995, -0.058656199055435045, 0.041483887506913814, -0.00015550446088628977, 0.01903190533382147, -0.09884425449846627, 0.009159140774147416, -0.06174781402712052, 0.009336806051315632], [0.9110255598795893, 0.9227420452227212, 0.1253424147241832, 0.11812340258610943, -0.10748093691352922, -0.005218522861945709, -0.022262409480318292, 0.054496568341065955, 0.0823020543912946, -0.05922643885618328, -0.5709104517668913, -0.11096749859439611, -0.07722085603784606, -0.12755426374744594, -0.23250466478264178, 1.9928683260594915e-05, 1.8979699164166042e-05, -0.012630024362108165, 0.9505013213817501, -0.017509398593364964, 0.045102511572512036, 0.07153662663371173, -0.0072189768133821, -0.013695894925273974, -0.04067062234912776, -0.032200635974615775, -0.007274945516368807, 0.03847209855793813, 0.009173835365285755, 0.013916909656351456, 0.024759295734326198, -0.06869414560984875, 0.04516409347846106, 0.0006565075609929545, 0.008871155268730772, -0.11466690852933772, 0.01704770622853838, -0.08663326986082576, 0.040687711150226305], [0.9020244618301002, 0.9130067037218313, 0.15365754852467997, 0.14489513739221802, -0.10152261106234721, -0.004973546203759114, -0.0387557944407703, 0.06552780319647053, 0.10923008063306835, -0.09516489857256485, -0.5823477203161157, -0.1309791504554752, -0.055906081865636885, -0.14199085168256353, -0.2143898745163108, 1.973178421643547e-05, 1.879217628812724e-05, -0.01259302108881023, 0.8946323395592076, -0.026704531546744726, 0.05648767011323003, 0.06288796384419794, -0.008762395194733336, -0.02524126206646178, -0.04620443829342359, -0.014603716994554853, 0.007184158872311101, 0.01694042236236017, 0.032133607242729574, 0.01934077151822387, -0.001326213731892644, -0.06964649157394533, 0.056919715857161476, 0.0031689332909617274, 0.03563359120617051, -0.10293401311490465, 0.0168564765267674, -0.009881646655911456, -0.023143878073504546]]];

thread_local! {
    static MODE:Cell<u8>=const {Cell::new(0)};
    static NETWORK:RefCell<Option<(([u8;32],usize,usize),network::Windows)>>=const {RefCell::new(None)};
}
pub fn set(mode:u8){
    MODE.with(|v|v.set(mode));
    NETWORK.with(|cache|cache.borrow_mut().take());
}
pub(super) fn fitted(x:&[f64;24],loc:[f64;8],track:usize,mode:usize)->f64 {
    let e=x[9];
    let terms=[(loc[0]-loc[1])*e, (loc[4]-loc[5])*e, loc[0]*x[2],loc[1]*x[2],
               loc[4]*x[4],loc[5]*x[4],loc[2]-loc[0]*(x[1]+1.),loc[7]-loc[5]*(x[1]+1.)];
    let w=&PRICES[track][mode];
    let score=x[..23].iter().chain(loc.iter()).chain(terms.iter()).zip(w).map(|(a,b)|a*b).sum::<f64>();
    (score*50.).clamp(0.,450.)
}
pub fn price(ch:&Challenge,st:&State,idx:usize,x:&[f64;24],category:usize)->Option<f64>{
    let mode=MODE.with(Cell::get);
    if mode==0 || category==1{return None;}
    let track=if category==0 {0} else {1};
    let key=(ch.seed,ch.network.num_nodes,ch.batteries.as_ptr() as usize);
    let local=NETWORK.with(|cache|{
        let mut store=cache.borrow_mut();
        if store.as_ref().map(|x|x.0)!=Some(key) {
            let flows=super::grid_inputs::all(ch);
            *store=Some((key,network::Windows::new(ch,&flows)));
        }
        store.as_ref().unwrap().1.at(ch.batteries[idx].node,st.time_step)
    });
    Some(fitted(x,local,track,mode as usize-1))
}
}

mod offer_distribution {
//! Marginal distribution of a normal clearing price plus a gated rectified normal.
use std::cell::Cell;
thread_local! {static KIND:Cell<usize>=const {Cell::new(0)};}
pub fn set(k:usize){KIND.with(|p|p.set(k));}
pub fn mode()->usize{KIND.with(Cell::get)}

const SHIFTS:[[f64;5];561]=[
[0.000000000000e+00,0.000000000000e+00,0.000000000000e+00,0.000000000000e+00,0.000000000000e+00],
[0.000000000000e+00,0.000000000000e+00,0.000000000000e+00,0.000000000000e+00,0.000000000000e+00],
[0.000000000000e+00,0.000000000000e+00,0.000000000000e+00,0.000000000000e+00,0.000000000000e+00],
[0.000000000000e+00,0.000000000000e+00,0.000000000000e+00,0.000000000000e+00,0.000000000000e+00],
[0.000000000000e+00,0.000000000000e+00,0.000000000000e+00,0.000000000000e+00,0.000000000000e+00],
[0.000000000000e+00,0.000000000000e+00,0.000000000000e+00,0.000000000000e+00,0.000000000000e+00],
[0.000000000000e+00,0.000000000000e+00,0.000000000000e+00,0.000000000000e+00,0.000000000000e+00],
[0.000000000000e+00,0.000000000000e+00,0.000000000000e+00,0.000000000000e+00,0.000000000000e+00],
[0.000000000000e+00,0.000000000000e+00,0.000000000000e+00,0.000000000000e+00,0.000000000000e+00],
[0.000000000000e+00,0.000000000000e+00,0.000000000000e+00,0.000000000000e+00,0.000000000000e+00],
[0.000000000000e+00,0.000000000000e+00,0.000000000000e+00,0.000000000000e+00,0.000000000000e+00],
[0.000000000000e+00,0.000000000000e+00,0.000000000000e+00,0.000000000000e+00,0.000000000000e+00],
[0.000000000000e+00,0.000000000000e+00,0.000000000000e+00,0.000000000000e+00,0.000000000000e+00],
[0.000000000000e+00,0.000000000000e+00,0.000000000000e+00,0.000000000000e+00,0.000000000000e+00],
[0.000000000000e+00,0.000000000000e+00,0.000000000000e+00,0.000000000000e+00,0.000000000000e+00],
[0.000000000000e+00,0.000000000000e+00,0.000000000000e+00,0.000000000000e+00,0.000000000000e+00],
[0.000000000000e+00,0.000000000000e+00,0.000000000000e+00,0.000000000000e+00,0.000000000000e+00],
[0.000000000000e+00,0.000000000000e+00,0.000000000000e+00,0.000000000000e+00,0.000000000000e+00],
[0.000000000000e+00,0.000000000000e+00,0.000000000000e+00,0.000000000000e+00,0.000000000000e+00],
[0.000000000000e+00,0.000000000000e+00,0.000000000000e+00,0.000000000000e+00,0.000000000000e+00],
[0.000000000000e+00,0.000000000000e+00,0.000000000000e+00,0.000000000000e+00,0.000000000000e+00],
[0.000000000000e+00,0.000000000000e+00,0.000000000000e+00,0.000000000000e+00,0.000000000000e+00],
[0.000000000000e+00,0.000000000000e+00,0.000000000000e+00,0.000000000000e+00,0.000000000000e+00],
[0.000000000000e+00,0.000000000000e+00,0.000000000000e+00,0.000000000000e+00,0.000000000000e+00],
[0.000000000000e+00,0.000000000000e+00,0.000000000000e+00,0.000000000000e+00,0.000000000000e+00],
[0.000000000000e+00,0.000000000000e+00,0.000000000000e+00,0.000000000000e+00,0.000000000000e+00],
[0.000000000000e+00,0.000000000000e+00,0.000000000000e+00,0.000000000000e+00,0.000000000000e+00],
[0.000000000000e+00,0.000000000000e+00,0.000000000000e+00,0.000000000000e+00,0.000000000000e+00],
[0.000000000000e+00,0.000000000000e+00,0.000000000000e+00,0.000000000000e+00,0.000000000000e+00],
[0.000000000000e+00,0.000000000000e+00,0.000000000000e+00,0.000000000000e+00,0.000000000000e+00],
[0.000000000000e+00,0.000000000000e+00,0.000000000000e+00,0.000000000000e+00,0.000000000000e+00],
[0.000000000000e+00,0.000000000000e+00,0.000000000000e+00,0.000000000000e+00,0.000000000000e+00],
[0.000000000000e+00,0.000000000000e+00,0.000000000000e+00,0.000000000000e+00,0.000000000000e+00],
[-1.867373939063e-02,-1.867372564905e-02,-1.867375207516e-02,1.640180376237e+00,-1.867376581674e-02],
[-1.845664896064e-02,-1.390134670023e-02,-9.478893578037e-03,1.333392002322e+00,2.286260106801e-03],
[-1.710297270259e-02,-4.775083511763e-03,-8.451368575776e-03,1.066863551345e+00,4.368332298687e-03],
[-1.473738917611e-02,4.943331962561e-03,-1.054888931244e-02,8.104957116730e-01,-1.683795932225e-03],
[-1.189630811671e-02,1.348967599658e-02,-1.337478421082e-02,5.715312235126e-01,-1.017571240005e-02],
[-9.340793965990e-03,1.867393995968e-02,-1.495358694205e-02,3.851832494233e-01,-1.603049544614e-02],
[-7.501450494134e-03,2.008126788500e-02,-1.484058120741e-02,2.697668802175e-01,-1.775121336361e-02],
[-6.171967958516e-03,1.971637148476e-02,-1.409882475293e-02,1.993204969291e-01,-1.772754328246e-02],
[-5.160820730568e-03,1.872441486094e-02,-1.324375622977e-02,1.535912382590e-01,-1.720381207780e-02],
[-4.367265694400e-03,1.755000860968e-02,-1.242196281498e-02,1.223093821490e-01,-1.656264530184e-02],
[-3.732986200315e-03,1.636882234920e-02,-1.166794821366e-02,1.000393686141e-01,-1.591629811149e-02],
[-3.219402264320e-03,1.525119735189e-02,-1.098518149042e-02,8.366662658211e-02,-1.529728045234e-02],
[-2.799084198050e-03,1.422255072798e-02,-1.036858518357e-02,7.129837959508e-02,-1.471396808609e-02],
[-2.452008256234e-03,1.328860313997e-02,-9.810927026184e-03,6.173161046686e-02,-1.416755977164e-02],
[-2.162673801360e-03,1.244532982595e-02,-9.305577217318e-03,5.417890127029e-02,-1.365641693290e-02],
[-1.919697812073e-03,1.168598371717e-02,-8.846104152906e-03,4.810444173628e-02,-1.317780949919e-02],
[-1.713939108762e-03,1.100172030532e-02,-8.427123600026e-03,4.314151074581e-02,-1.272984255989e-02],
[-1.538539807450e-03,1.038441843173e-02,-8.043806708707e-03,3.902737984994e-02,-1.230974974202e-02],
[-1.387849469558e-03,9.826025261603e-03,-7.692339113359e-03,3.557428598775e-02,-1.191385815705e-02],
[-1.257712863351e-03,9.319854172501e-03,-7.368909668115e-03,3.264135233931e-02,-1.154143026471e-02],
[-1.144635156134e-03,8.859522493232e-03,-7.070443225787e-03,3.012639686787e-02,-1.119061163831e-02],
[-1.045736203956e-03,8.439572603709e-03,-6.794400300201e-03,2.794925228221e-02,-1.086012175091e-02],
[-9.590206895855e-04,8.055568203649e-03,-6.538165786530e-03,2.604953098484e-02,-1.054817873695e-02],
[-8.822300905581e-04,7.703000714161e-03,-6.300302041311e-03,2.437881960790e-02,-1.025279043354e-02],
[-8.142283926415e-04,7.378759521036e-03,-6.078582895150e-03,2.289964454394e-02,-9.972857037290e-03],
[-7.535728373738e-04,7.079445006909e-03,-5.871626691278e-03,2.158288452329e-02,-9.707802191112e-03],
[-6.995468884585e-04,6.802955634683e-03,-5.677815617659e-03,2.040221057428e-02,-9.455702069200e-03],
[-6.509069667961e-04,6.546260522219e-03,-5.496240320521e-03,1.934064559601e-02,-9.216644617974e-03],
[-6.072341030361e-04,6.307790204999e-03,-5.325560215912e-03,1.838107764694e-02,-8.988852469887e-03],
[-5.677527395487e-04,6.085838124307e-03,-5.165120739445e-03,1.750666715080e-02,-8.771476790891e-03],
[-5.317976618748e-04,5.878165273221e-03,-5.014069642097e-03,1.671254754788e-02,-8.563809782650e-03],
[-4.989957795531e-04,5.683927989512e-03,-4.871663339803e-03,1.598326236746e-02,-8.366096892841e-03],
[-4.694112383564e-04,5.502186113755e-03,-4.736708497060e-03,1.531465506870e-02,-8.176137099335e-03],
[-2.613925838660e-02,-2.613923770974e-02,-2.613927389424e-02,2.295903156383e+00,-2.613929069419e-02],
[-2.947126260943e-02,2.381179209497e-02,-4.398994608765e-02,1.850129592207e+00,-5.577224767863e-02],
[-2.772016942775e-02,3.602875765928e-02,-4.026162350006e-02,1.443933026971e+00,-4.710447266134e-02],
[-2.471003959490e-02,3.840103477727e-02,-3.457079512657e-02,1.131803658565e+00,-3.665617285836e-02],
[-2.119805435880e-02,3.972359931440e-02,-3.145053699223e-02,8.740017354950e-01,-3.289190720312e-02],
[-1.763330097515e-02,4.093869183594e-02,-3.011163526954e-02,6.553306661394e-01,-3.349608366264e-02],
[-1.447031056431e-02,4.103736328057e-02,-2.906999440194e-02,4.841815792039e-01,-3.469870338407e-02],
[-1.193900848635e-02,3.963166372780e-02,-2.766673790364e-02,3.643280035277e-01,-3.472470373906e-02],
[-9.967161488973e-03,3.737901772497e-02,-2.607081299687e-02,2.830405786463e-01,-3.390357365388e-02],
[-8.417493537110e-03,3.487391082258e-02,-2.449138830004e-02,2.267283735165e-01,-3.274969279232e-02],
[-7.182291212836e-03,3.241385188226e-02,-2.301678912361e-02,1.864158848327e-01,-3.151752734618e-02],
[-6.185208247225e-03,3.012001367506e-02,-2.166988177062e-02,1.566463455098e-01,-3.030680768369e-02],
[-5.371546841440e-03,2.803111716246e-02,-2.044845543095e-02,1.340549719228e-01,-2.915171129402e-02],
[-4.700987884432e-03,2.614897103997e-02,-1.934203461920e-02,1.165012600238e-01,-2.806430890107e-02],
[-4.143096634270e-03,2.445984807120e-02,-1.833883694994e-02,1.025802929790e-01,-2.704325011854e-02],
[-3.675122649869e-03,2.294532384833e-02,-1.742690286453e-02,9.133899032301e-02,-2.608578522174e-02],
[-3.279467134890e-03,2.158555506139e-02,-1.659540473221e-02,8.211873763198e-02,-2.518923412756e-02],
[-2.942332114877e-03,2.036198417382e-02,-1.583533401887e-02,7.444814699893e-02,-2.434754701563e-02],
[-2.653223750604e-03,1.925791142159e-02,-1.513822153785e-02,6.798856017394e-02,-2.355687038442e-02],
[-2.403437548201e-03,1.825830657259e-02,-1.449738683019e-02,6.248771819573e-02,-2.281262312771e-02],
[-2.186712281000e-03,1.735077654371e-02,-1.390602968723e-02,5.775709263318e-02,-2.211258538760e-02],
[-1.997309260657e-03,1.652378855953e-02,-1.335931166535e-02,5.365271847689e-02,-2.145261461606e-02],
[-1.830834259276e-03,1.576782365120e-02,-1.285278628378e-02,5.006210805672e-02,-2.082834332406e-02],
[-1.684142208474e-03,1.507495303032e-02,-1.238181690963e-02,4.689942844831e-02,-2.023799828614e-02],
[-1.554055283815e-03,1.443780331387e-02,-1.194318192546e-02,4.409419759509e-02,-1.967975083043e-02],
[-1.438235798045e-03,1.385020084462e-02,-1.153376460176e-02,4.159247123553e-02,-1.915010490267e-02],
[-1.334802804918e-03,1.330707895911e-02,-1.115070498938e-02,3.934734299437e-02,-1.864773575867e-02],
[-1.242004144495e-03,1.280347180600e-02,-1.079164912334e-02,3.732508934996e-02,-1.817040672391e-02],
[-1.158121987456e-03,1.233520018271e-02,-1.045502506904e-02,3.549281198109e-02,-1.771517092284e-02],
[-1.082673772631e-03,1.189954983379e-02,-1.013803276473e-02,3.382533000014e-02,-1.728140297241e-02],
[-1.014106600911e-03,1.149246662051e-02,-9.839361784707e-03,3.230444439346e-02,-1.687034949545e-02],
[-9.520971315539e-04,1.111214510175e-02,-9.557189552535e-03,3.091002261493e-02,-1.647753519252e-02],
[-8.950732407989e-04,1.075510534674e-02,-9.291176042222e-03,2.962803049575e-02,-1.610146635744e-02],
[-5.538813506275e-02,5.175486017578e-02,-5.538815414779e-02,2.751238544517e+00,-5.538817323283e-02],
[-4.427145310495e-02,7.762401139448e-02,-7.712736784348e-02,2.193909317088e+00,-1.062186103637e-01],
[-3.989719288633e-02,8.719554038785e-02,-7.179225965301e-02,1.682078975931e+00,-9.570688734874e-02],
[-3.470147281311e-02,8.083234212530e-02,-6.057241479488e-02,1.319727989998e+00,-7.532921785573e-02],
[-2.963234345356e-02,7.398318297102e-02,-5.247496860688e-02,1.042063703469e+00,-6.245560024565e-02],
[-2.489858101618e-02,6.872701807045e-02,-4.741012829348e-02,8.155066573314e-01,-5.639985312175e-02],
[-2.069465321571e-02,6.451410480685e-02,-4.405595290835e-02,6.308189922860e-01,-5.394443045923e-02],
[-1.718562031024e-02,6.040396470218e-02,-4.129527379378e-02,4.896146242697e-01,-5.236875105780e-02],
[-1.437007107297e-02,5.616907167873e-02,-3.871932743095e-02,3.872422831957e-01,-5.066382428210e-02],
[-1.213117050500e-02,5.201410737279e-02,-3.630675752723e-02,3.136778841120e-01,-4.880019603894e-02],
[-1.034122742953e-02,4.812527550915e-02,-3.408862533949e-02,2.599447166217e-01,-4.691151722612e-02],
[-8.896707892625e-03,4.458420615212e-02,-3.207250386791e-02,2.197595104838e-01,-4.508072270481e-02],
[-7.719068107451e-03,4.140346739022e-02,-3.024831918067e-02,1.889876699990e-01,-4.334113387342e-02],
[-6.749783147249e-03,3.856309507028e-02,-2.859808981031e-02,1.649081886806e-01,-4.170541821266e-02],
[-5.944598421250e-03,3.603020159285e-02,-2.710303029750e-02,1.456996731298e-01,-4.017066742542e-02],
[-5.269944381973e-03,3.376928658441e-02,-2.574498266821e-02,1.301115361127e-01,-3.873462125300e-02],
[-4.700011273719e-03,3.174638528313e-02,-2.450811002079e-02,1.172688670770e-01,-3.738755807041e-02],
[-4.214988261234e-03,2.993095962493e-02,-2.337788535001e-02,1.065448606973e-01,-3.612540510055e-02],
[-3.799216843780e-03,2.829601810455e-02,-2.234220553069e-02,9.748312045377e-02,-3.493991748767e-02],
[-3.440741952977e-03,2.681874761918e-02,-2.138998691100e-02,8.974327097791e-02,-3.382572945023e-02],
[-3.129326237505e-03,2.547860400228e-02,-2.051259680717e-02,8.306931752892e-02,-3.277688292234e-02],
[-2.857561629780e-03,2.425897977169e-02,-1.970161642616e-02,7.726555165878e-02,-3.178710319363e-02],
[-2.619067587713e-03,2.314525689798e-02,-1.895000883089e-02,7.217748089147e-02,-3.085463608286e-02],
[-2.408497472916e-03,2.212461088990e-02,-1.825214474246e-02,6.768681265383e-02,-2.997255569695e-02],
[-2.222242978039e-03,2.118707839976e-02,-1.760204962698e-02,6.369736089633e-02,-2.913693942856e-02],
[-2.056242116367e-03,2.032264283158e-02,-1.699569888018e-02,6.013267713835e-02,-2.834557829351e-02],
[-1.907967491532e-03,1.952369682388e-02,-1.642855564764e-02,5.693086342702e-02,-2.759574267493e-02],
[-1.774930198160e-03,1.878333463143e-02,-1.589732882443e-02,5.404020943515e-02,-2.688233240042e-02],
[-1.655160349582e-03,1.809562294514e-02,-1.539878085818e-02,5.141816829197e-02,-2.620294830273e-02],
[-1.547195919001e-03,1.745527270475e-02,-1.492941281351e-02,4.903241032913e-02,-2.555921321967e-02],
[-1.449035576402e-03,1.685749362185e-02,-1.448792453344e-02,4.684942953027e-02,-2.494358728159e-02],
[-1.359934021075e-03,1.629834948013e-02,-1.407116232376e-02,4.484969823674e-02,-2.435641616132e-02],
[-1.278814258562e-03,1.577444618696e-02,-1.367720601129e-02,4.300964515026e-02,-2.379607708509e-02],
[-1.297188999028e-01,3.122752600967e-01,-1.297189174547e-01,2.674090232269e+00,-1.297189350066e-01],
[-7.517187606840e-02,1.845867810692e-01,-1.131146536038e-01,2.296354717647e+00,-1.448580488912e-01],
[-5.547415473769e-02,1.478555189430e-01,-1.001902840137e-01,1.821522392970e+00,-1.336044169051e-01],
[-4.566200090651e-02,1.272798515254e-01,-8.502985092913e-02,1.439178823230e+00,-1.093093378390e-01],
[-3.807997286420e-02,1.109108314760e-01,-7.317790449570e-02,1.150792978585e+00,-9.103205866880e-02],
[-3.174885824107e-02,9.861467317396e-02,-6.498129252350e-02,9.208142577410e-01,-8.013315523100e-02],
[-2.639961177130e-02,8.930056481737e-02,-5.928528392955e-02,7.327821929116e-01,-7.415994663102e-02],
[-2.196675943933e-02,8.167349139839e-02,-5.491804465063e-02,5.833791802348e-01,-7.046675950978e-02],
[-1.838133632117e-02,7.494634530767e-02,-5.119617247179e-02,4.698269457064e-01,-6.749685229981e-02],
[-1.551217974831e-02,6.888111268841e-02,-4.787524244689e-02,3.852734934092e-01,-6.473891741649e-02],
[-1.321289390782e-02,6.343960149487e-02,-4.488459011336e-02,3.220599134369e-01,-6.211058066792e-02],
[-1.135703488063e-02,5.859605949168e-02,-4.219066452602e-02,2.740504495161e-01,-5.962058440104e-02],
[-9.845344382104e-03,5.430381773355e-02,-3.976361137645e-02,2.368834778820e-01,-5.727823773085e-02],
[-8.602460298651e-03,5.050403288878e-02,-3.757345041272e-02,2.075594378189e-01,-5.508507302318e-02],
[-7.571179870009e-03,4.713592064269e-02,-3.559245484018e-02,1.840117520888e-01,-5.303250699220e-02],
[-6.708097173115e-03,4.414245899266e-02,-3.379522147633e-02,1.647994734834e-01,-5.111230363766e-02],
[-5.979746836268e-03,4.147266052762e-02,-3.215959190284e-02,1.488980583800e-01,-4.931670530978e-02],
[-5.360383280470e-03,3.908237420206e-02,-3.066644284294e-02,1.355690310743e-01,-4.763326456319e-02],
[-4.829940214414e-03,3.693390373172e-02,-2.929901499560e-02,1.242669489195e-01,-4.605419655110e-02],
[-4.372565623378e-03,3.499509470392e-02,-2.804303551277e-02,1.145846434248e-01,-4.457060374481e-02],
[-3.975730085755e-03,3.323862955696e-02,-2.688606103579e-02,1.062141570006e-01,-4.317471070779e-02],
[-3.629635368601e-03,3.164181328960e-02,-2.581713202207e-02,9.891576656799e-02,-4.185949910113e-02],
[-3.325903894975e-03,3.018443606443e-02,-2.482716268226e-02,9.250638655126e-02,-4.061934218779e-02],
[-3.058141452035e-03,2.885014929546e-02,-2.390799361201e-02,8.683766743922e-02,-3.944728017074e-02],
[-2.820891166120e-03,2.762460214804e-02,-2.305264809435e-02,8.179179530669e-02,-3.833855910940e-02],
[-2.609968005526e-03,2.649560784362e-02,-2.225466331998e-02,7.727746102019e-02,-3.728722647635e-02],
[-2.421259061023e-03,2.545209291084e-02,-2.150887294624e-02,7.321609984240e-02,-3.629304379416e-02],
[-2.252294704865e-03,2.448576852975e-02,-2.081021923200e-02,6.954490279593e-02,-3.534646573591e-02],
[-2.100205037016e-03,2.358822365777e-02,-2.015455441469e-02,6.621194746826e-02,-3.444743452692e-02],
[-1.962594781356e-03,2.275226357243e-02,-1.953840286151e-02,6.317386104121e-02,-3.359269098826e-02],
[-1.838139236813e-03,2.197239832543e-02,-1.895788828437e-02,6.039538524688e-02,-3.277790441641e-02],
[-1.724918796489e-03,2.124310657645e-02,-1.841059977142e-02,5.784333726546e-02,-3.199947697819e-02],
[-1.621864586093e-03,2.055990969794e-02,-1.789324232778e-02,5.549179228637e-02,-3.125877439534e-02],
[-1.724320242369e-01,4.698959803483e-01,-1.724320408010e-01,2.473585735767e+00,-1.724320586393e-01],
[-1.148356696172e-01,3.176522698743e-01,-1.435436059202e-01,2.168561267533e+00,-1.626719073384e-01],
[-7.539535873861e-02,2.188219708303e-01,-1.243033751787e-01,1.865050767879e+00,-1.576223931603e-01],
[-5.771738184825e-02,1.761060442007e-01,-1.070717517773e-01,1.509351210551e+00,-1.367186362369e-01],
[-4.666079943217e-02,1.486633824326e-01,-9.268165970450e-02,1.222974696327e+00,-1.166810935031e-01],
[-3.834757838057e-02,1.289755577538e-01,-8.204249309545e-02,9.938304810195e-01,-1.028895772820e-01],
[-3.170955462364e-02,1.143555551575e-01,-7.429197347363e-02,8.062054398276e-01,-9.424026881770e-02],
[-2.634089583508e-02,1.029301518273e-01,-6.834629007347e-02,6.542811833906e-01,-8.856888743508e-02],
[-2.202438207473e-02,9.346624957488e-02,-6.343326393553e-02,5.352323329633e-01,-8.424854987585e-02],
[-1.857119748167e-02,8.534291477537e-02,-5.916893339865e-02,4.440174822857e-01,-8.050860973733e-02],
[-1.580398636676e-02,7.827629496731e-02,-5.538939714929e-02,3.743395007942e-01,-7.708830233003e-02],
[-1.357182461655e-02,7.210258469453e-02,-5.201326896317e-02,3.205974343705e-01,-7.391118955755e-02],
[-1.175557621856e-02,6.669541765264e-02,-4.898520272174e-02,2.785216722142e-01,-7.095100148694e-02],
[-1.026402905857e-02,6.194569701035e-02,-4.626022127593e-02,2.450389110342e-01,-6.819093193704e-02],
[-9.027822395354e-03,5.775810512308e-02,-4.379983939633e-02,2.179692018144e-01,-6.561601872398e-02],
[-7.994302191171e-03,5.405070953956e-02,-4.157061989957e-02,1.957605246584e-01,-6.321217397594e-02],
[-7.122861633442e-03,5.075353682676e-02,-3.954422890328e-02,1.772954486477e-01,-6.096437490391e-02],
[-6.382564659908e-03,4.780818595142e-02,-3.769565827649e-02,1.617557079296e-01,-5.886127230524e-02],
[-5.748900384638e-03,4.516518461810e-02,-3.600418560909e-02,1.485340191210e-01,-5.688968466999e-02],
[-5.202895164302e-03,4.278326323611e-02,-3.445157058385e-02,1.371743567659e-01,-5.503820066567e-02],
[-4.729577022573e-03,4.062794630978e-02,-3.302204801970e-02,1.273267976116e-01,-5.329712420733e-02],
[-4.316711143983e-03,3.866970413788e-02,-3.170219154454e-02,1.187220469768e-01,-5.165913697641e-02],
[-3.954720964641e-03,3.688406960631e-02,-3.048038738985e-02,1.111488858194e-01,-5.011316899149e-02],
[-3.635534158974e-03,3.524982964931e-02,-2.934648461155e-02,1.044390651230e-01,-4.865518957866e-02],
[-3.353145018694e-03,3.374988775288e-02,-2.829142443996e-02,9.845672947448e-02,-4.727531403747e-02],
[-3.101945978719e-03,3.236834446355e-02,-2.730759152793e-02,9.309595066919e-02,-4.596986150343e-02],
[-2.877370523883e-03,3.109216550439e-02,-2.638867185307e-02,8.826529214930e-02,-4.473117137961e-02],
[-2.675994279555e-03,2.991002115649e-02,-2.552814932755e-02,8.389482952644e-02,-4.355659653237e-02],
[-2.495148153236e-03,2.881281791809e-02,-2.472050614634e-02,7.992196084283e-02,-4.243945031716e-02],
[-2.331500482344e-03,2.779097972491e-02,-2.396173880074e-02,7.629722195658e-02,-4.137818142415e-02],
[-2.183497878278e-03,2.683805348861e-02,-2.324730463718e-02,7.297672105641e-02,-4.036480562733e-02],
[-2.049037479684e-03,2.594693423096e-02,-2.257324135098e-02,6.992588532230e-02,-3.940238117935e-02],
[-1.926228671475e-03,2.511179251334e-02,-2.193713155449e-02,6.711294723858e-02,-3.848140162730e-02],
[-2.000025823755e-01,5.716052669902e-01,-2.000025983060e-01,2.344796343949e+00,-2.000026142366e-01],
[-1.415616295961e-01,4.078850092915e-01,-1.653868900448e-01,2.099392740078e+00,-1.764580090186e-01],
[-9.711098234076e-02,2.925644540436e-01,-1.439774970425e-01,1.840003319316e+00,-1.703849057281e-01],
[-7.049034581735e-02,2.256839096092e-01,-1.265758858353e-01,1.542290567930e+00,-1.577907795144e-01],
[-5.525513935087e-02,1.861721688769e-01,-1.107782240986e-01,1.269646266558e+00,-1.391316041400e-01],
[-4.468492435431e-02,1.589437194383e-01,-9.832281439428e-02,1.045292334376e+00,-1.241324647760e-01],
[-3.665510460352e-02,1.390290347047e-01,-8.884175235964e-02,8.602339074320e-01,-1.136774546074e-01],
[-3.033597605967e-02,1.237702072101e-01,-8.144054931889e-02,7.085510328631e-01,-1.063678567084e-01],
[-2.531593192649e-02,1.115016448227e-01,-7.536169910892e-02,5.872236856189e-01,-1.007701600072e-01],
[-2.131843374363e-02,1.012695457384e-01,-7.015284991556e-02,4.921985712242e-01,-9.604036901877e-02],
[-1.812181473363e-02,9.255619467644e-02,-6.558287281062e-02,4.182566962967e-01,-9.180787417214e-02],
[-1.554724765283e-02,8.505248930459e-02,-6.152659852967e-02,3.604101726585e-01,-8.792864892249e-02],
[-1.345537559505e-02,7.854355436754e-02,-5.790266104147e-02,3.146283471902e-01,-8.434063235016e-02],
[-1.173969059090e-02,7.286359720897e-02,-5.464968401714e-02,2.778902194474e-01,-8.100904187566e-02],
[-1.031936601536e-02,6.787910294530e-02,-5.171772544585e-02,2.479904025035e-01,-7.790917611107e-02],
[-9.133154809495e-03,6.348115295549e-02,-4.906481317172e-02,2.233261574893e-01,-7.501934571078e-02],
[-8.133916553651e-03,5.957975291154e-02,-4.665569033692e-02,2.027261373813e-01,-7.232176703518e-02],
[-7.285742250969e-03,5.610148745574e-02,-4.446004067942e-02,1.853218726172e-01,-6.979901238452e-02],
[-6.560127581969e-03,5.298471091589e-02,-4.245262910086e-02,1.704658973733e-01,-6.743578966076e-02],
[-5.935492246611e-03,5.017945681397e-02,-4.061093324155e-02,1.576641326157e-01,-6.521903663145e-02],
[-5.394006062845e-03,4.764297345023e-02,-3.891655264303e-02,1.465396676531e-01,-6.313620240148e-02],
[-4.922086294702e-03,4.534049287711e-02,-3.735286639605e-02,1.367964212050e-01,-6.117672577957e-02],
[-4.508395600868e-03,4.324217865074e-02,-3.590605485328e-02,1.282028315106e-01,-5.933020802730e-02],
[-4.143974004162e-03,4.132303347167e-02,-3.456386420574e-02,1.205758010193e-01,-5.758665527342e-02],
[-3.821285183842e-03,3.956165417201e-02,-3.331570689281e-02,1.137659526699e-01,-5.594037720761e-02],
[-3.534504774869e-03,3.794028200974e-02,-3.215220459169e-02,1.076529663298e-01,-5.438167252116e-02],
[-3.278335314232e-03,3.644301158010e-02,-3.106555505583e-02,1.021389590004e-01,-5.290378328209e-02],
[-3.048674521257e-03,3.505653005644e-02,-3.004827471973e-02,9.714189070134e-02,-5.150402836744e-02],
[-2.842169358060e-03,3.376952048623e-02,-2.909421575435e-02,9.259486001940e-02,-5.017239074657e-02],
[-2.655785082368e-03,3.257165397469e-02,-2.819752649837e-02,8.844191446030e-02,-4.890837160655e-02],
[-2.486725180181e-03,3.145386669672e-02,-2.735393774198e-02,8.463613995530e-02,-4.770296255744e-02],
[-2.333374843325e-03,3.040939495186e-02,-2.655831466552e-02,8.113213094681e-02,-4.655513000132e-02],
[-2.193601857308e-03,2.943063632072e-02,-2.580704570357e-02,7.790201699452e-02,-4.545929251473e-02],
[-2.130794117639e-01,6.079476589436e-01,-2.130794276985e-01,2.518447177442e+00,-2.130794424948e-01],
[-1.612644698019e-01,4.757298253559e-01,-1.838801134826e-01,2.073371707182e+00,-1.905568489692e-01],
[-1.160542552641e-01,3.577091794970e-01,-1.611797385184e-01,1.802108424908e+00,-1.807979524895e-01],
[-8.317219788334e-02,2.739156734969e-01,-1.439223305301e-01,1.550272312780e+00,-1.742328545757e-01],
[-6.362808995905e-02,2.225951162362e-01,-1.275356201688e-01,1.298056982431e+00,-1.588078526909e-01],
[-5.068389006442e-02,1.879604142064e-01,-1.137647753101e-01,1.081424702025e+00,-1.438462676125e-01],
[-4.122182353106e-02,1.629022851077e-01,-1.028374424285e-01,9.003579449013e-01,-1.323026187524e-01],
[-3.395811882536e-02,1.439047547703e-01,-9.411973010585e-02,7.504205576839e-01,-1.237059578702e-01],
[-2.826516519064e-02,1.288711063660e-01,-8.692960682102e-02,6.286926568421e-01,-1.169626316427e-01],
[-2.376197759733e-02,1.165497562477e-01,-8.079584151024e-02,5.317226838021e-01,-1.112767009745e-01],
[-2.017354820811e-02,1.062095558476e-01,-7.544477926385e-02,4.550940737690e-01,-1.062355446890e-01],
[-1.728991137832e-02,9.740053312715e-02,-7.071613790525e-02,3.943850899776e-01,-1.016502092960e-01],
[-1.495101718666e-02,8.981780790116e-02,-6.650448609779e-02,3.458567205149e-01,-9.742982201530e-02],
[-1.303541010778e-02,8.323669224105e-02,-6.273222886137e-02,3.066062500981e-01,-9.352415278047e-02],
[-1.145145979518e-02,7.748415701572e-02,-5.933785907574e-02,2.744567525660e-01,-8.989744319219e-02],
[-1.012992307322e-02,7.242315095482e-02,-5.627042443268e-02,2.477986449145e-01,-8.652216207901e-02],
[-9.017838026869e-03,6.794371859355e-02,-5.348766782215e-02,2.254342770779e-01,-8.337434305683e-02],
[-8.074341537787e-03,6.395639809921e-02,-5.095399531980e-02,2.064699845193e-01,-8.043363418334e-02],
[-7.267947784730e-03,6.038849040049e-02,-4.863898919517e-02,1.902296821119e-01,-7.768156394541e-02],
[-6.574012814467e-03,5.718025908861e-02,-4.651670042471e-02,1.761962949309e-01,-7.510208488069e-02],
[-5.973002537472e-03,5.428213846923e-02,-4.456499912615e-02,1.639709678044e-01,-7.268057733068e-02],
[-5.449132324328e-03,5.165265322160e-02,-4.276520040267e-02,1.532416024281e-01,-7.040318031613e-02],
[-4.990221328888e-03,4.925784120769e-02,-4.110053858982e-02,1.437591344485e-01,-6.825868354383e-02],
[-4.586257757271e-03,4.706864506829e-02,-3.955668972048e-02,1.353284299641e-01,-6.623563324764e-02],
[-4.228497952800e-03,4.506004351189e-02,-3.812198372589e-02,1.277886104800e-01,-6.432401657185e-02],
[-3.910544420313e-03,4.321146115530e-02,-3.678510804994e-02,1.210112970002e-01,-6.251581906720e-02],
[-3.626640827685e-03,4.150479557480e-02,-3.553666844002e-02,1.148897200363e-01,-6.080520098426e-02],
[-3.372339518932e-03,3.992502203829e-02,-3.436837589020e-02,1.093357105966e-01,-5.918183277215e-02],
[-3.143555326385e-03,3.845849169571e-02,-3.327307027850e-02,1.042775831266e-01,-5.763956711540e-02],
[-2.937028107952e-03,3.709379869267e-02,-3.224404879426e-02,9.965131137478e-02,-5.617605567089e-02],
[-2.750115416483e-03,3.582103833726e-02,-3.127569834952e-02,9.540669321831e-02,-5.478162594450e-02],
[-2.580371598408e-03,3.463122518525e-02,-3.036278817781e-02,9.149978169387e-02,-5.345412931488e-02],
[-2.425450292491e-03,3.351643370019e-02,-2.950130060667e-02,8.789084831403e-02,-5.218790934545e-02],
[-2.312686692472e-01,6.733428768259e-01,-2.312686849885e-01,2.467134822832e+00,-2.312686996055e-01],
[-1.769692665376e-01,5.321693210470e-01,-2.011231496776e-01,2.059559886507e+00,-2.059452220999e-01],
[-1.311340405711e-01,4.122346595708e-01,-1.774915255667e-01,1.775017338292e+00,-1.931309535676e-01],
[-9.486467241794e-02,3.188309890883e-01,-1.597881088089e-01,1.545326041057e+00,-1.884055778992e-01],
[-7.150564105409e-02,2.572273898952e-01,-1.431518731109e-01,1.313761896844e+00,-1.764354692966e-01],
[-5.624537886826e-02,2.156257690860e-01,-1.284058654658e-01,1.106368175124e+00,-1.622383597570e-01],
[-4.537763295281e-02,1.856903684278e-01,-1.162522600821e-01,9.301522330777e-01,-1.501174310300e-01],
[-3.720221446539e-02,1.631291316512e-01,-1.063426369603e-01,7.828128148387e-01,-1.405234790912e-01],
[-3.087616722466e-02,1.454371107399e-01,-9.810253725091e-02,6.618079440741e-01,-1.327676889193e-01],
[-2.590839771625e-02,1.310945537552e-01,-9.107281304040e-02,5.641204607778e-01,-1.261764803011e-01],
[-2.196623164275e-02,1.191788825622e-01,-8.495685041252e-02,4.859296591234e-01,-1.203416508564e-01],
[-1.880674987933e-02,1.091087923423e-01,-7.956786852691e-02,4.232992909949e-01,-1.150528544528e-01],
[-1.624892780375e-02,1.004923108304e-01,-7.477953375144e-02,3.727831951495e-01,-1.102000264742e-01],
[-1.415718760079e-02,9.304713301369e-02,-7.049863389603e-02,3.316249653262e-01,-1.057197645940e-01],
[-1.242976696653e-02,8.656057089267e-02,-6.665211501799e-02,2.977124094650e-01,-1.015664861519e-01],
[-1.099003110300e-02,8.086794857183e-02,-6.318023138807e-02,2.694511876735e-01,-9.770660412934e-02],
[-9.779319756249e-03,7.583856979906e-02,-6.003397352438e-02,2.456438718971e-01,-9.411038861877e-02],
[-8.753135167807e-03,7.136849192103e-02,-5.717147283058e-02,2.253835381965e-01,-9.075454051324e-02],
[-7.876618169659e-03,6.737308305176e-02,-5.455795899145e-02,2.079801477353e-01,-8.761691530561e-02],
[-7.122620502428e-03,6.378343776473e-02,-5.216377604459e-02,1.929021145627e-01,-8.467784839408e-02],
[-6.469968619337e-03,6.054326902520e-02,-4.996335445384e-02,1.797346970042e-01,-8.191976715556e-02],
[-5.901508937811e-03,5.760537275368e-02,-4.793499010398e-02,1.681538556264e-01,-7.932827429811e-02],
[-5.403516611808e-03,5.493051963938e-02,-4.606006138819e-02,1.579015873167e-01,-7.688907612066e-02],
[-4.965105842634e-03,5.248614488012e-02,-4.432222160908e-02,1.487695398548e-01,-7.458961891401e-02],
[-4.577299960799e-03,5.024453362932e-02,-4.270737081677e-02,1.405899427553e-01,-7.241883577893e-02],
[-4.232710220613e-03,4.818183757583e-02,-4.120311132032e-02,1.332291613728e-01,-7.036725960748e-02],
[-3.924990252261e-03,4.627796272940e-02,-3.979925423312e-02,1.265709811068e-01,-6.842394742196e-02],
[-3.649338262922e-03,4.451581052265e-02,-3.848592586829e-02,1.205233187387e-01,-6.658178375797e-02],
[-3.401384469582e-03,4.288017518882e-02,-3.725481448748e-02,1.150093202651e-01,-6.483494163811e-02],
[-3.177706920584e-03,4.135845957848e-02,-3.609856343146e-02,1.099619418398e-01,-6.317511867804e-02],
[-2.975228145297e-03,3.993930153975e-02,-3.501079030214e-02,1.053264517184e-01,-6.159514756885e-02],
[-2.791284310253e-03,3.861269593593e-02,-3.398572843658e-02,1.010557631508e-01,-6.009053256932e-02],
[-2.623668883082e-03,3.737000888696e-02,-3.301812246432e-02,9.710852796694e-02,-5.865781576787e-02],
[-2.467910132272e-01,7.291219158190e-01,-2.467910299196e-01,2.423896635619e+00,-2.467910443864e-01],
[-1.899128349018e-01,5.808927063399e-01,-2.174682346436e-01,2.050031164236e+00,-2.219305157293e-01],
[-1.430729232593e-01,4.583617140520e-01,-1.933830097239e-01,1.758504839103e+00,-2.074609874311e-01],
[-1.049856789173e-01,3.593249906300e-01,-1.748101823088e-01,1.536130333218e+00,-2.022033081429e-01],
[-7.864029631202e-02,2.895332092868e-01,-1.578667122851e-01,1.321105449815e+00,-1.927856341616e-01],
[-6.127319996729e-02,2.416488576752e-01,-1.423225727473e-01,1.123096158731e+00,-1.795911834707e-01],
[-4.908746324228e-02,2.071944314805e-01,-1.290935141373e-01,9.520982903802e-01,-1.671978094812e-01],
[-4.005974853248e-02,1.812987283594e-01,-1.180909947543e-01,8.078112963137e-01,-1.568150081373e-01],
[-3.315111311196e-02,1.610980806775e-01,-1.088578688097e-01,6.882037003391e-01,-1.481588110608e-01],
[-2.776362566274e-02,1.448354307260e-01,-1.009641533281e-01,5.906087272422e-01,-1.407108889053e-01],
[-2.350673647954e-02,1.314182933069e-01,-9.410330027685e-02,5.116578254524e-01,-1.341012922107e-01],
[-2.010474335127e-02,1.201463710237e-01,-8.806881966338e-02,4.478167674245e-01,-1.281162442063e-01],
[-1.735603519445e-02,1.105462498893e-01,-8.271669338398e-02,3.959099268826e-01,-1.226337673470e-01],
[-1.511160681661e-02,1.022805360083e-01,-7.793932689430e-02,3.533364538176e-01,-1.175791256556e-01],
[-1.326044281924e-02,9.509852369755e-02,-7.365214952303e-02,3.180631863311e-01,-1.129013529003e-01],
[-1.171893746544e-02,8.880820104979e-02,-6.978709038633e-02,2.885323166097e-01,-1.085586199269e-01],
[-1.042394016046e-02,8.325983748565e-02,-6.628766037608e-02,2.635568934224e-01,-1.045164675708e-01],
[-9.326943527742e-03,7.833426658406e-02,-6.310660819782e-02,2.422313650463e-01,-1.007487934288e-01],
[-8.390544991913e-03,7.393609034924e-02,-6.020445764639e-02,2.238589586735e-01,-9.722766542893e-02],
[-7.585615023404e-03,6.998778083864e-02,-5.754734350403e-02,2.079005270574e-01,-9.393266210607e-02],
[-6.889070580287e-03,6.642580168681e-02,-5.510677123892e-02,1.939335331288e-01,-9.084357363223e-02],
[-6.282497695977e-03,6.319755575979e-02,-5.285842515653e-02,1.816251591864e-01,-8.794206636953e-02],
[-5.751440435695e-03,6.025982590215e-02,-5.078105854238e-02,1.707078798889e-01,-8.521207801432e-02],
[-5.284060651934e-03,5.757605511804e-02,-4.885640204594e-02,1.609681157224e-01,-8.264012033855e-02],
[-4.870768109457e-03,5.511542761940e-02,-4.706852146824e-02,1.522331215665e-01,-8.021423219117e-02],
[-4.503286388656e-03,5.285145953625e-02,-4.540423139988e-02,1.443603409960e-01,-7.792162695961e-02],
[-4.175769560152e-03,5.076273744784e-02,-4.385062631552e-02,1.372315345511e-01,-7.575319085350e-02],
[-3.882058963238e-03,4.882934247532e-02,-4.239818367882e-02,1.307490153410e-01,-7.369792427333e-02],
[-3.617978965159e-03,4.703516792940e-02,-4.103705191193e-02,1.248315259852e-01,-7.174900286818e-02],
[-3.379929045071e-03,4.536622667717e-02,-3.975886712502e-02,1.194105192105e-01,-6.989753018234e-02],
[-3.164247089404e-03,4.380948743502e-02,-3.855681332411e-02,1.144287430500e-01,-6.813714341599e-02],
[-2.968588119424e-03,4.235485402497e-02,-3.742412809799e-02,1.098334381369e-01,-6.646041543659e-02],
[-2.790280836496e-03,4.099216254808e-02,-3.635517535527e-02,1.055842692868e-01,-6.486424782995e-02],
[-2.600263083070e-01,7.761430224394e-01,-2.600263249182e-01,2.397672193629e+00,-2.600263404221e-01],
[-2.006945192088e-01,6.234887794382e-01,-2.330305012518e-01,2.043603164703e+00,-2.380068755812e-01],
[-1.525714539350e-01,4.980447597367e-01,-2.089729997490e-01,1.748952808209e+00,-2.231918532054e-01],
[-1.133540231704e-01,3.951938525350e-01,-1.893916643485e-01,1.527044031143e+00,-2.165959103431e-01],
[-8.485462296668e-02,3.191767956929e-01,-1.719000005877e-01,1.323290333406e+00,-2.085058365678e-01],
[-6.568894895837e-02,2.658284924372e-01,-1.555991154159e-01,1.133805898841e+00,-1.961861881329e-01],
[-5.232110991550e-02,2.272770465736e-01,-1.413822314760e-01,9.679933242959e-01,-1.836460242201e-01],
[-4.252307231961e-02,1.983124293045e-01,-1.293585037294e-01,8.269451527393e-01,-1.726015662223e-01],
[-3.509225275132e-02,1.757808221964e-01,-1.191806918220e-01,7.091251389831e-01,-1.631247939891e-01],
[-2.933383014909e-02,1.577213033309e-01,-1.104539948786e-01,6.121557368125e-01,-1.548611784890e-01],
[-2.480272757572e-02,1.428931655989e-01,-1.028694512970e-01,5.330162428061e-01,-1.474955242453e-01],
[-2.119152488734e-02,1.304896602292e-01,-9.620654045797e-02,4.684999890753e-01,-1.408210838227e-01],
[-1.827966185925e-02,1.199635104431e-01,-9.030528946071e-02,4.156718914793e-01,-1.347117941629e-01],
[-1.590558371757e-02,1.109258483339e-01,-8.504475406377e-02,3.720824229433e-01,-1.290867056369e-01],
[-1.394975500425e-02,1.030901218082e-01,-8.032978844530e-02,3.357842882981e-01,-1.238858345559e-01],
[-1.232274684957e-02,9.623897847466e-02,-7.608346936839e-02,3.052639632714e-01,-1.190622483175e-01],
[-1.095702728352e-02,9.020376627527e-02,-7.224220561027e-02,2.793574764463e-01,-1.145788777112e-01],
[-9.800813866165e-03,8.485144968934e-02,-6.875349565171e-02,2.571665681577e-01,-1.104020464536e-01],
[-8.814495655272e-03,8.007613112453e-02,-6.557286075306e-02,2.379962758845e-01,-1.065018155221e-01],
[-7.967091412443e-03,7.579203238093e-02,-6.266257472237e-02,2.213042010577e-01,-1.028556512407e-01],
[-7.233947904346e-03,7.192897305155e-02,-5.999135540421e-02,2.066638682384e-01,-9.943771908521e-02],
[-6.595927209939e-03,6.842954351232e-02,-5.753142500471e-02,1.937367439666e-01,-9.623162884147e-02],
[-6.037400408330e-03,6.524581615242e-02,-5.525972467648e-02,1.822526819988e-01,-9.321709335474e-02],
[-5.546052692186e-03,6.233826993732e-02,-5.315593668829e-02,1.719907331528e-01,-9.037777393880e-02],
[-5.111601143314e-03,5.967296651160e-02,-5.120251399741e-02,1.627746079541e-01,-8.770119940600e-02],
[-4.725715271996e-03,5.722156973034e-02,-4.938431146453e-02,1.544566355813e-01,-8.517415032584e-02],
[-4.381225496901e-03,5.495944814193e-02,-4.768848557363e-02,1.469167055325e-01,-8.278364569233e-02],
[-4.072950461433e-03,5.286645130900e-02,-4.610271684137e-02,1.400539264119e-01,-8.051978829221e-02],
[-3.795655346764e-03,5.092424414951e-02,-4.461737583552e-02,1.337823738062e-01,-7.837292498695e-02],
[-3.545604037537e-03,4.911744756379e-02,-4.322294350002e-02,1.280331042037e-01,-7.633551570882e-02],
[-3.319155626824e-03,4.743256460918e-02,-4.191195543316e-02,1.227427909560e-01,-7.439772348252e-02],
[-3.113569880287e-03,4.585790064173e-02,-4.067700509541e-02,1.178604621925e-01,-7.255380805567e-02],
[-2.926423263013e-03,4.438307318329e-02,-3.951160459427e-02,1.133427003251e-01,-7.079834216944e-02],
[-2.712459922136e-01,8.149633783008e-01,-2.712460099957e-01,2.395956026579e+00,-2.712460255550e-01],
[-2.096587683950e-01,6.610064817066e-01,-2.479870025292e-01,2.039260988213e+00,-2.540405860970e-01],
[-1.600869940597e-01,5.325603424202e-01,-2.243222868187e-01,1.743596079574e+00,-2.398737408432e-01],
[-1.200295663349e-01,4.267179764044e-01,-2.037261965934e-01,1.519478287965e+00,-2.318700256580e-01],
[-9.005298599976e-02,3.460097460950e-01,-1.854193527675e-01,1.322469866019e+00,-2.240460414109e-01],
[-6.943889816568e-02,2.880405698268e-01,-1.683105935540e-01,1.140117216825e+00,-2.122588473984e-01],
[-5.505749913623e-02,2.458480842084e-01,-1.531414953397e-01,9.791716247861e-01,-1.995613594210e-01],
[-4.458816640369e-02,2.141021866756e-01,-1.401435421999e-01,8.413629813826e-01,-1.879117402004e-01],
[-3.670362424536e-02,1.894347497676e-01,-1.290596227350e-01,7.255342026973e-01,-1.776628942898e-01],
[-3.062632256024e-02,1.697158609818e-01,-1.195284733676e-01,6.295364485857e-01,-1.686130943864e-01],
[-2.586220042015e-02,1.535779340092e-01,-1.112423984079e-01,5.506140764401e-01,-1.605049414594e-01],
[-2.207537707702e-02,1.401213587099e-01,-1.039689760080e-01,4.858258720495e-01,-1.531483787823e-01],
[-1.902761663419e-02,1.287321380398e-01,-9.753454571261e-02,4.324457637494e-01,-1.464175725172e-01],
[-1.654639286149e-02,1.189750240637e-01,-9.180557448547e-02,3.881635678256e-01,-1.402240937684e-01],
[-1.450457850881e-02,1.105302281180e-01,-8.667648231644e-02,3.511179080795e-01,-1.345037198226e-01],
[-1.280760934212e-02,1.031565743118e-01,-8.206174216818e-02,3.198466299115e-01,-1.292039391287e-01],
[-1.138422046914e-02,9.666806123857e-02,-7.789099722189e-02,2.932120236528e-01,-1.242820079383e-01],
[-1.017999307094e-02,9.091868359900e-02,-7.410603129585e-02,2.703298909762e-01,-1.197000898187e-01],
[-9.153255907261e-03,8.579253230139e-02,-7.065768220157e-02,2.505108691252e-01,-1.154263473147e-01],
[-8.271427362885e-03,8.119601682388e-02,-6.750467834399e-02,2.332151069397e-01,-1.114324396687e-01],
[-7.508933330747e-03,7.705312071785e-02,-6.461195350237e-02,2.180144054013e-01,-1.076939568321e-01],
[-6.845571657880e-03,7.330149053881e-02,-6.194966175013e-02,2.045686573631e-01,-1.041866249444e-01],
[-6.265048765259e-03,6.988935590549e-02,-5.949213121487e-02,1.926029233323e-01,-1.008925935172e-01],
[-5.754474738271e-03,6.677378507078e-02,-5.721721952166e-02,1.818963096665e-01,-9.779153710731e-02],
[-5.303047711201e-03,6.391823193817e-02,-5.510579790298e-02,1.722675538729e-01,-9.487035709224e-02],
[-4.902120812046e-03,6.129214372769e-02,-5.314134487501e-02,1.635674771906e-01,-9.211273853525e-02],
[-4.544575695580e-03,5.886949019274e-02,-5.130930207395e-02,1.556722553727e-01,-8.950579425673e-02],
[-4.224449497761e-03,5.662793845859e-02,-4.959695179790e-02,1.484780606892e-01,-8.703851815298e-02],
[-3.936507202588e-03,5.454796505118e-02,-4.799355486394e-02,1.418982673987e-01,-8.469901367762e-02],
[-3.676963863290e-03,5.261330931778e-02,-4.648859320203e-02,1.358597914153e-01,-8.248023096584e-02],
[-3.441899422392e-03,5.080913600127e-02,-4.507403349421e-02,1.302999208339e-01,-8.037099480695e-02],
[-3.228585148896e-03,4.912305294718e-02,-4.374162726800e-02,1.251655896849e-01,-7.836577498421e-02],
[-3.034427577338e-03,4.754406276067e-02,-4.248463716696e-02,1.204098319507e-01,-7.645643717807e-02],
[-2.815381030095e-01,8.513036267358e-01,-2.815381218628e-01,2.379993927760e+00,-2.815381373890e-01],
[-2.170029929558e-01,6.941737499595e-01,-2.625455300057e-01,2.036141093252e+00,-2.700765407369e-01],
[-1.659052014483e-01,5.627353481799e-01,-2.394927456934e-01,1.740610475966e+00,-2.572406070629e-01],
[-1.251566761818e-01,4.543154830827e-01,-2.178887913712e-01,1.513469042414e+00,-2.479905321946e-01],
[-9.420904686221e-02,3.700243697487e-01,-1.985334602992e-01,1.319951208782e+00,-2.396653081632e-01],
[-7.249520798069e-02,3.082248560684e-01,-1.805141636799e-01,1.143202177577e+00,-2.279843544359e-01],
[-5.728619259864e-02,2.628548846267e-01,-1.643902489243e-01,9.866333750343e-01,-2.150259735093e-01],
[-4.625580214492e-02,2.286255284019e-01,-1.504449019967e-01,8.519417144424e-01,-2.027718702736e-01],
[-3.799158151663e-02,2.020268106062e-01,-1.384846085310e-01,7.381848438460e-01,-1.917722937028e-01],
[-3.164965002913e-02,1.807947412612e-01,-1.281750453492e-01,6.433745468289e-01,-1.819522132028e-01],
[-2.669453021847e-02,1.634556151893e-01,-1.192090918234e-01,5.649557462394e-01,-1.731121856104e-01],
[-2.276519583293e-02,1.490295325008e-01,-1.113442747990e-01,5.001992734877e-01,-1.650798900129e-01],
[-1.960837490879e-02,1.368443484889e-01,-1.043938218435e-01,4.465563846065e-01,-1.577307419021e-01],
[-1.704186731622e-02,1.264229894552e-01,-9.821217378122e-02,4.018431167875e-01,-1.509729808941e-01],
[-1.493198208379e-02,1.174154492207e-01,-9.268377085613e-02,3.642811130673e-01,-1.447371318826e-01],
[-1.318010054824e-02,1.095592097240e-01,-8.771438004483e-02,3.324594950078e-01,-1.389647655177e-01],
[-1.171153559524e-02,1.026518710394e-01,-8.322720868752e-02,3.052706294646e-01,-1.336088104047e-01],
[-1.046985325852e-02,9.653559688524e-02,-7.915814374870e-02,2.818483411346e-01,-1.286278591964e-01],
[-9.411743371042e-03,9.108528626147e-02,-7.545344630115e-02,2.615128996704e-01,-1.239863085466e-01],
[-8.503276715774e-03,8.620018098574e-02,-7.206831525095e-02,2.437281121871e-01,-1.196515495387e-01],
[-7.718115368956e-03,8.179878406213e-02,-6.896432944435e-02,2.280684012458e-01,-1.155960480102e-01],
[-7.035162003269e-03,7.781412406122e-02,-6.610907727858e-02,2.141917577472e-01,-1.117955520629e-01],
[-6.437839070474e-03,7.419103237883e-02,-6.347450890003e-02,2.018246261383e-01,-1.082269218748e-01],
[-5.912416166122e-03,7.088312956602e-02,-6.103688833775e-02,1.907437030939e-01,-1.048706655070e-01],
[-5.448123398926e-03,6.785202146526e-02,-5.877519374420e-02,1.807648382858e-01,-1.017101697474e-01],
[-5.035808330579e-03,6.506468805324e-02,-5.667168486354e-02,1.717387928990e-01,-9.872838266374e-02],
[-4.668129544736e-03,6.249356750108e-02,-5.471073525576e-02,1.635380598148e-01,-9.591015888468e-02],
[-4.338828941786e-03,6.011456938657e-02,-5.287851792984e-02,1.560585794794e-01,-9.324545940247e-02],
[-4.042828591968e-03,5.790733705459e-02,-5.116306824509e-02,1.492119008724e-01,-9.072085873850e-02],
[-3.776100631299e-03,5.585451514312e-02,-4.955343800943e-02,1.429230398149e-01,-8.832580498764e-02],
[-3.534535280098e-03,5.394010658917e-02,-4.804080927967e-02,1.371290239847e-01,-8.605041021231e-02],
[-3.315362551584e-03,5.215111796486e-02,-4.661637040934e-02,1.317740900672e-01,-8.388764984471e-02],
[-3.115584375571e-03,5.047532545206e-02,-4.527321739888e-02,1.268120143688e-01,-8.182839406509e-02],
[-2.909623955842e-01,8.853072337079e-01,-2.909624142990e-01,2.351025254746e+00,-2.909624308120e-01],
[-2.228234061472e-01,7.234975445966e-01,-2.769418902600e-01,2.033603017950e+00,-2.862651678805e-01],
[-1.702041049783e-01,5.891223333364e-01,-2.545555251300e-01,1.738796248242e+00,-2.751551874672e-01],
[-1.288862794160e-01,4.783846883727e-01,-2.319003663425e-01,1.508582377300e+00,-2.648181629808e-01],
[-9.734415098512e-02,3.912998200067e-01,-2.113004484162e-01,1.316442587999e+00,-2.554754002908e-01],
[-7.485342567453e-02,3.263709388223e-01,-1.922462527315e-01,1.143886390605e+00,-2.434752431447e-01],
[-5.900765252046e-02,2.782746064012e-01,-1.751397384432e-01,9.911312913547e-01,-2.300982092674e-01],
[-4.753217490531e-02,2.418602777609e-01,-1.602588824712e-01,8.593588636019e-01,-2.172014523552e-01],
[-3.896533992479e-02,2.135383445768e-01,-1.474452176848e-01,7.476723594548e-01,-2.054493523962e-01],
[-3.241420090902e-02,1.909436337875e-01,-1.363807894213e-01,6.541764739243e-01,-1.948653974452e-01],
[-2.730979195627e-02,1.725157126357e-01,-1.267570652364e-01,5.764605563307e-01,-1.852980891040e-01],
[-2.327069790051e-02,1.572072415057e-01,-1.183206255422e-01,5.119635643642e-01,-1.765947274914e-01],
[-2.003084704520e-02,1.442955990917e-01,-1.108724024079e-01,4.582845998058e-01,-1.686317686423e-01],
[-1.739994688433e-02,1.332667671622e-01,-1.042551856154e-01,4.133522353017e-01,-1.613144021247e-01],
[-1.523940172509e-02,1.237444108867e-01,-9.834308167371e-02,3.754653776173e-01,-1.545672472152e-01],
[-1.344662770560e-02,1.154459410748e-01,-9.303405614217e-02,3.432631852694e-01,-1.483277197083e-01],
[-1.194491383581e-02,1.081549387480e-01,-8.824399378748e-02,3.156700295400e-01,-1.425445327174e-01],
[-1.067593056680e-02,1.017025692039e-01,-8.390362325473e-02,2.918388003436e-01,-1.371699404012e-01],
[-9.594874068189e-03,9.595501023763e-02,-7.995483257007e-02,2.711022567962e-01,-1.321658158521e-01],
[-8.667296167469e-03,9.080555294905e-02,-7.634853080300e-02,2.529300401195e-01,-1.274972057250e-01],
[-7.865722658852e-03,8.616709761142e-02,-7.304384310202e-02,2.369003068564e-01,-1.231320209558e-01],
[-7.168749596474e-03,8.196871431375e-02,-7.000541601282e-02,2.226743560986e-01,-1.190437888907e-01],
[-6.559267322881e-03,7.815196071354e-02,-6.720316892956e-02,2.099765431294e-01,-1.152079693624e-01],
[-6.023275901938e-03,7.466775581809e-02,-6.461142790806e-02,1.985839974118e-01,-1.116032094878e-01],
[-5.549835361720e-03,7.147551150078e-02,-6.220757883163e-02,1.883131620781e-01,-1.082096773540e-01],
[-5.129308001557e-03,6.854016509508e-02,-5.997288243500e-02,1.790116131955e-01,-1.050095380091e-01],
[-4.754427887533e-03,6.583264131440e-02,-5.789006310126e-02,1.705531551402e-01,-1.019880588198e-01],
[-4.418798590287e-03,6.332770026206e-02,-5.594456258351e-02,1.628313655005e-01,-9.913114115553e-02],
[-4.117247360967e-03,6.100383051719e-02,-5.412348640946e-02,1.557571120102e-01,-9.642473316157e-02],
[-3.845224499417e-03,5.884213355039e-02,-5.241537680813e-02,1.492538003954e-01,-9.386100589833e-02],
[-3.599168384012e-03,5.682665436396e-02,-5.081029298352e-02,1.432570735733e-01,-9.142569737823e-02],
[-3.375731496927e-03,5.494298308806e-02,-4.929945641639e-02,1.377113103185e-01,-8.911069049864e-02],
[-3.172479860933e-03,5.317895675039e-02,-4.787454196056e-02,1.325692620426e-01,-8.690834147726e-02],
[-2.987322174570e-01,9.117495300873e-01,-2.987322384946e-01,2.358545853111e+00,-2.987322539960e-01],
[-2.271337266027e-01,7.493248240296e-01,-2.914552517436e-01,2.031200512833e+00,-3.028476057348e-01],
[-1.730934202784e-01,6.121010657833e-01,-2.695885677281e-01,1.737342993781e+00,-2.935633367448e-01],
[-1.313506553684e-01,4.992591488646e-01,-2.457582551085e-01,1.504300471243e+00,-2.822009244885e-01],
[-9.950784099287e-02,4.099589547802e-01,-2.237401035718e-01,1.312272477235e+00,-2.714909404776e-01],
[-7.652818359212e-02,3.425044852744e-01,-2.035231482723e-01,1.142735365872e+00,-2.587888131797e-01],
[-6.023224296996e-02,2.921076477035e-01,-1.853923730390e-01,9.932298833422e-01,-2.448118764577e-01],
[-4.842870284233e-02,2.538002841350e-01,-1.695782656280e-01,8.641417431178e-01,-2.312078894220e-01],
[-3.963715232075e-02,2.239622422432e-01,-1.559294597704e-01,7.544721702186e-01,-2.186852680010e-01],
[-3.293195247242e-02,2.001563363102e-01,-1.441325922164e-01,6.623553699981e-01,-2.073346704704e-01],
[-2.771957648137e-02,1.807539310961e-01,-1.338729233911e-01,5.854789836837e-01,-1.970435020775e-01],
[-2.360237684960e-02,1.646516729865e-01,-1.248859291064e-01,5.214112876034e-01,-1.876714710966e-01],
[-2.030449012024e-02,1.510842894945e-01,-1.169594340793e-01,4.678744992159e-01,-1.790992271083e-01],
[-1.762941934923e-02,1.395060572423e-01,-1.099246566572e-01,4.228951368070e-01,-1.712266644384e-01],
[-1.543450447352e-02,1.295172138490e-01,-1.036457870605e-01,3.848419020253e-01,-1.639742109108e-01],
[-1.361453390012e-02,1.208178966270e-01,-9.801253546454e-02,3.524023170110e-01,-1.572742346585e-01],
[-1.209087008961e-02,1.131786570385e-01,-9.293431112219e-02,3.245328301525e-01,-1.510695047737e-01],
[-1.080398106160e-02,1.064209203519e-01,-8.833617605053e-02,3.004070333031e-01,-1.453095867322e-01],
[-9.708189141156e-03,1.004034820434e-01,-8.415569911218e-02,2.793706220081e-01,-1.399502616120e-01],
[-8.768094688385e-03,9.501345178153e-02,-8.034042533754e-02,2.609010830507e-01,-1.349539191647e-01],
[-7.956060572276e-03,9.015938685924e-02,-7.684589943197e-02,2.445824980960e-01,-1.302870713132e-01],
[-7.250208465499e-03,8.576669860702e-02,-7.363454856760e-02,2.300776726786e-01,-1.259188311245e-01],
[-6.633121427828e-03,8.177379753440e-02,-7.067411520736e-02,2.171138813106e-01,-1.218229958163e-01],
[-6.090516031577e-03,7.812912303943e-02,-6.793722864718e-02,2.054683198034e-01,-1.179762661821e-01],
[-5.611257238821e-03,7.478999719746e-02,-6.539977933293e-02,1.949580573477e-01,-1.143569527488e-01],
[-5.185768293871e-03,7.172006451328e-02,-6.304153338045e-02,1.854283195417e-01,-1.109459635303e-01],
[-4.806478761264e-03,6.888836065480e-02,-6.084421025386e-02,1.767552163884e-01,-1.077278562799e-01],
[-4.466909091561e-03,6.626861247066e-02,-5.879249300270e-02,1.688304543973e-01,-1.046851830494e-01],
[-4.161749705124e-03,6.383811722151e-02,-5.687244184014e-02,1.615640410885e-01,-1.018066341871e-01],
[-3.886668183812e-03,6.157760181678e-02,-5.507201732653e-02,1.548786488185e-01,-9.907743879632e-02],
[-3.637821178391e-03,5.946985247943e-02,-5.338050383666e-02,1.487102863943e-01,-9.648750116344e-02],
[-3.411820089247e-03,5.749987741228e-02,-5.178864183571e-02,1.430019544230e-01,-9.402728161878e-02],
[-3.206158968874e-03,5.565496701413e-02,-5.028779535642e-02,1.377054181442e-01,-9.168690803600e-02],
[-3.065983644802e-01,9.414764799488e-01,-3.065983884467e-01,2.307827725444e+00,-3.065984036981e-01],
[-2.298667880938e-01,7.718756726446e-01,-3.064344568528e-01,2.028635528325e+00,-3.201678854155e-01],
[-1.746385936127e-01,6.319371139786e-01,-2.846716325046e-01,1.735683136327e+00,-3.124623862661e-01],
[-1.326609330994e-01,5.172070630698e-01,-2.594470098501e-01,1.500154592162e+00,-3.000007453215e-01],
[-1.007643708387e-01,4.261404867226e-01,-2.358445454902e-01,1.307550200683e+00,-2.876689936652e-01],
[-7.754867719173e-02,3.566755393815e-01,-2.143431999586e-01,1.140125652993e+00,-2.739382102445e-01],
[-6.097912182853e-02,3.043722265787e-01,-1.951413121157e-01,9.933524300428e-01,-2.591769461755e-01],
[-4.896173996438e-02,2.644521119354e-01,-1.783914497425e-01,8.667029244218e-01,-2.447873125099e-01],
[-4.002203646218e-02,2.333005405025e-01,-1.639233847229e-01,7.589662208377e-01,-2.314658632308e-01],
[-3.321688100546e-02,2.084335608193e-01,-1.514158498706e-01,6.682516852664e-01,-2.193404637475e-01],
[-2.793632920021e-02,1.881706143333e-01,-1.405432597508e-01,5.923052374127e-01,-2.083242597914e-01],
[-2.377152364995e-02,1.713635597403e-01,-1.310276353010e-01,5.287928213956e-01,-1.982876009094e-01],
[-2.043952045564e-02,1.572117419507e-01,-1.226436005093e-01,4.755375124796e-01,-1.891098510740e-01],
[-1.773930079248e-02,1.451424308136e-01,-1.152106164349e-01,4.306496149949e-01,-1.806880888690e-01],
[-1.552542843850e-02,1.347356906303e-01,-1.085828591400e-01,3.925620583960e-01,-1.729380804839e-01],
[-1.369088427798e-02,1.256767650469e-01,-1.026421236959e-01,3.600065816609e-01,-1.657843757471e-01],
[-1.215588394408e-02,1.177248742207e-01,-9.729104522783e-02,3.319712964105e-01,-1.591658381077e-01],
[-1.085982832256e-02,1.106925756511e-01,-9.244964058247e-02,3.076501830634e-01,-1.530275686498e-01],
[-9.756691739629e-03,1.044323365664e-01,-8.805083549771e-02,2.864021133845e-01,-1.473217683336e-01],
[-8.810634727935e-03,9.882591959060e-02,-8.403869458713e-02,2.677156891423e-01,-1.420059555113e-01],
[-7.993733335973e-03,9.377784869359e-02,-8.036569818984e-02,2.511794222470e-01,-1.370455459030e-01],
[-7.283759028637e-03,8.921005829964e-02,-7.699207968808e-02,2.364607253912e-01,-1.324055387625e-01],
[-6.663121844857e-03,8.505824062590e-02,-7.388349504772e-02,2.232894471952e-01,-1.280580388392e-01],
[-6.117604305030e-03,8.126895585730e-02,-7.101070744310e-02,2.114433900179e-01,-1.239769707246e-01],
[-5.635802723369e-03,7.779753419621e-02,-6.834828339237e-02,2.007395757328e-01,-1.201401485009e-01],
[-5.208001775676e-03,7.460577945284e-02,-6.587476039501e-02,1.910268479861e-01,-1.165265883485e-01],
[-4.826814716217e-03,7.166206401150e-02,-6.357072074312e-02,1.821778339290e-01,-1.131180111188e-01],
[-4.485528281992e-03,6.893862112091e-02,-6.141997415802e-02,1.740859041287e-01,-1.098974691737e-01],
[-4.179038544039e-03,6.641213991871e-02,-5.940757383250e-02,1.666608861271e-01,-1.068515989594e-01],
[-3.902641407556e-03,6.406209266586e-02,-5.752108559703e-02,1.598253050306e-01,-1.039661272747e-01],
[-3.652588682440e-03,6.187087409835e-02,-5.574919856101e-02,1.535134232515e-01,-1.012287236742e-01],
[-3.425507909354e-03,5.982285272320e-02,-5.408209928913e-02,1.476692507461e-01,-9.862840059115e-02],
[-3.218910778401e-03,5.790494282447e-02,-5.251054614066e-02,1.422421886851e-01,-9.615661488899e-02],
[-3.129388113194e-01,9.638592543441e-01,-3.129388983569e-01,2.298086473433e+00,-3.129389135885e-01],
[-2.308635213507e-01,7.912556676216e-01,-3.223331857801e-01,2.025715662236e+00,-3.387026609813e-01],
[-1.748777322774e-01,6.488180212200e-01,-2.998785391041e-01,1.733402491027e+00,-3.318762266293e-01],
[-1.329122624225e-01,5.324435610121e-01,-2.729398184339e-01,1.495757905277e+00,-3.180957823502e-01],
[-1.011851975097e-01,4.399841575934e-01,-2.475855386863e-01,1.302270162668e+00,-3.039323061327e-01],
[-7.795499974510e-02,3.689497346131e-01,-2.246892198128e-01,1.136301678727e+00,-2.889022122386e-01],
[-6.127466362439e-02,3.150997787863e-01,-2.043712139923e-01,9.918146024139e-01,-2.731823363037e-01],
[-4.915214750653e-02,2.738323932962e-01,-1.866822045587e-01,8.673669683575e-01,-2.579242241058e-01],
[-4.013785416973e-02,2.415628860297e-01,-1.714105060020e-01,7.614641351382e-01,-2.437700575976e-01],
[-3.328451557467e-02,2.157814968263e-01,-1.582150250340e-01,6.721469108486e-01,-2.308571573399e-01],
[-2.797376050014e-02,1.947703907955e-01,-1.467536861135e-01,5.971874938526e-01,-2.191141261829e-01],
[-2.379019837084e-02,1.773467797276e-01,-1.367329483893e-01,5.343230109398e-01,-2.084155169860e-01],
[-2.044646104006e-02,1.626813040708e-01,-1.279136166620e-01,4.814577411292e-01,-1.986378551127e-01],
[-1.773891951124e-02,1.501789813986e-01,-1.201030261371e-01,4.367740429691e-01,-1.896741656447e-01],
[-1.552047443433e-02,1.394029134352e-01,-1.131455953712e-01,3.987612147041e-01,-1.814332387698e-01],
[-1.368314875142e-02,1.300254845527e-01,-1.069148991157e-01,3.661930045812e-01,-1.738355024476e-01],
[-1.214644140269e-02,1.217962238388e-01,-1.013074191727e-01,3.380858162435e-01,-1.668122755487e-01],
[-1.084954001905e-02,1.145203080254e-01,-9.623760568272e-02,3.136555696497e-01,-1.603049148108e-01],
[-9.746024726625e-03,1.080442801012e-01,-9.163430533822e-02,2.922749402748e-01,-1.542616996194e-01],
[-8.799918539836e-03,1.022453441499e-01,-8.743797341848e-02,2.734424869970e-01,-1.486378950041e-01],
[-7.983117021188e-03,9.702452743614e-02,-8.359867148788e-02,2.567523332272e-01,-1.433918140220e-01],
[-7.273420145922e-03,9.230079568634e-02,-8.007385005199e-02,2.418776389298e-01,-1.384891865897e-01],
[-6.653011316479e-03,8.800735988125e-02,-7.682752806630e-02,2.285506308182e-01,-1.338985783785e-01],
[-6.107907771259e-03,8.408907117710e-02,-7.382837399171e-02,2.165518927486e-01,-1.295931837474e-01],
[-5.626431638905e-03,8.049942996164e-02,-7.105002094264e-02,2.056994914100e-01,-1.255471677031e-01],
[-5.199107416328e-03,7.719919898658e-02,-6.846947576117e-02,1.958429880418e-01,-1.217385605151e-01],
[-4.818277452527e-03,7.415535101796e-02,-6.606664885392e-02,1.868550263242e-01,-1.181475779092e-01],
[-4.477470014405e-03,7.133939002756e-02,-6.382406667785e-02,1.786296301653e-01,-1.147574113696e-01],
[-4.171223139342e-03,6.872685095024e-02,-6.172668947688e-02,1.710766330029e-01,-1.115507299012e-01],
[-3.895236870579e-03,6.629689286261e-02,-5.976062367152e-02,1.641183063940e-01,-1.085164720671e-01],
[-3.645538492534e-03,6.403106838313e-02,-5.791448480171e-02,1.576894980166e-01,-1.056383684607e-01],
[-3.418876204742e-03,6.191340750450e-02,-5.617773492171e-02,1.517330071435e-01,-1.029061191265e-01],
[-3.212680560268e-03,5.993019190742e-02,-5.454089409895e-02,1.461996575090e-01,-1.003086686901e-01],
];

pub fn adjust(mean:f64,da:f64,exposure:f64,sigma:f64,kind:usize)->[f64;5]{
    use tig_challenges::energy_arbitrage::constants::GAMMA_PRICE;
    if mean<=1e-8 || exposure<=0. || da<=0. {return [0.;5];}
    let p=(mean*(2.*std::f64::consts::PI).sqrt()/GAMMA_PRICE).clamp(0.,1.);
    let ratio=(da*exposure*sigma/GAMMA_PRICE).clamp(0.,4.);
    let ix=16.*p;let iy=8.*ratio;
    let j=(ix as usize).min(15);let k=(iy as usize).min(31);
    let x=ix-j as f64;let y=iy-k as f64;
    let gain=match kind{1|4=>0.4,2|5=>1.0,_=>1.6};
    let scale=(ratio*ratio+0.5*p-mean*mean/(GAMMA_PRICE*GAMMA_PRICE)).max(0.).sqrt()-ratio;
    let normal=[0.,1.355626,-1.355626,2.856970,-2.856970];
    std::array::from_fn(|i|{
        let delta=if kind>=4{scale*normal[i]}else{
            let lo=(1.-y)*SHIFTS[33*j+k][i]+y*SHIFTS[33*j+k+1][i];
            let hi=(1.-y)*SHIFTS[33*(j+1)+k][i]+y*SHIFTS[33*(j+1)+k+1][i];
            (1.-x)*lo+x*hi
        };
        gain*GAMMA_PRICE*delta
    })
}
}

mod offer_power {
//! Adjust the power reachable in the Bellman forecast without changing real physical limits.
use std::cell::Cell;
use tig_challenges::energy_arbitrage::Challenge;
thread_local!{static W:Cell<[f64;8]>=const{Cell::new([0.;8])};}
pub fn set(v:[f64;8]){W.with(|w|w.set(v));}
pub fn get()->[f64;8]{W.with(Cell::get)}
pub struct Context{nodes:usize,feature:Vec<[f64;2]>}
impl Context {
    pub fn new(ch:&Challenge)->Self{
        let n=ch.network.num_nodes;let h=ch.num_steps;let mut z=vec![[0.;2];n*h];
        for node in 0..n{
            let mut prefix=vec![0.;h+1];
            for t in 0..h{prefix[t+1]=prefix[t]+ch.market.day_ahead_prices[t][node];}
            for t in 0..h{
                let left=(t+1).min(h-1);let end=(left+12).min(h);
                let average=(prefix[end]-prefix[left])/(end-left)as f64;
                let recent=(average-ch.market.day_ahead_prices[t][node])/22.;
                let terminal=1.-((h-1-t)as f64/48.).min(1.);
                z[t*n+node]=[recent.clamp(-1.8,1.8),terminal];
            }
        }
        Self{nodes:n,feature:z}
    }
    pub fn value(&self,t:usize,node:usize,prior:f64,side:usize,weights:&[f64;8])->f64{
        let start=side*4;let x=self.feature[t*self.nodes+node];
        let correction=weights[start]+weights[start+1]*(prior-0.75)*3.+weights[start+2]*x[0]+weights[start+3]*x[1];
        (prior+correction).clamp(0.12,1.)
    }
}
}

mod self_availability {
//! Forecast accessible power conditional on a favorable buy or sell price.
use std::{cell::{Cell,RefCell},rc::Rc};
use tig_challenges::energy_arbitrage::Challenge;
mod transport { 
use tig_challenges::energy_arbitrage::Challenge;

pub const K:usize=8;
pub struct Windows{steps:usize,slots:Vec<usize>,values:Vec<[f64;K]>}
impl Windows{
    pub fn new(ch:&Challenge,flows:&[Vec<f64>])->Self{
        let h=ch.num_steps;
        let mut slots=vec![usize::MAX;ch.network.num_nodes];
        let mut nodes=Vec::new();
        for b in &ch.batteries {
            if slots[b.node]==usize::MAX{slots[b.node]=nodes.len();nodes.push(b.node);}
        }
        let mut values=vec![[0.;K];nodes.len()*h];
        for (i,&node) in nodes.iter().enumerate(){
            // Only lines that this node could load with a reference 25 MW transfer.
            // Slack balancing is the same as in the public challenge.
            let mut reach=vec![[1.0_f64;2];h];
            for (line,(row,&limit)) in ch.network.ptdf.iter().zip(&ch.network.flow_limits).enumerate(){
                let impact=25.*(row[node]-row[ch.network.slack_bus]);
                if impact.abs()<1e-9 || limit<=1e-9 {continue;}
                for (time,cap) in reach.iter_mut().enumerate(){
                    let base=flows[time][line];
                    let up=((limit-base)/impact.abs()).clamp(0.,1.);
                    let down=((limit+base)/impact.abs()).clamp(0.,1.);
                    let (buy,sell)=if impact>0.{(down,up)}else{(up,down)};
                    cap[0]=cap[0].min(buy);cap[1]=cap[1].min(sell);
                }
            }
            // Prefix sums include only public future injection capacities and DA prices.
            let mut sum=vec![[0.;4];h+1];
            for t in 0..h{
                let da=ch.market.day_ahead_prices[t][node]/50.;
                let features=[1.-reach[t][0],1.-reach[t][1],(1.-reach[t][0])*da,(1.-reach[t][1])*da];
                for q in 0..4{sum[t+1][q]=sum[t][q]+features[q];}
            }
            for t in 0..h{
                let start=(t+1).min(h-1);
                for (z,len) in [8,32].into_iter().enumerate(){
                    let end=(start+len).min(h);let n=(end-start)as f64;
                    for q in 0..4{values[i*h+t][z*4+q]=(sum[end][q]-sum[start][q])/n;}
                }
            }
        }
        Self{steps:h,slots,values}
    }
    pub fn at(&self,node:usize,t:usize)->[f64;K]{self.values[self.slots[node]*self.steps+t]}
}
 }

const MODELS:[[[[f64;32];2];2];2]=[[[[0.8810367598637926, 0.00988966375088232, 0.04797222173881555, 0.05612355070838746, 0.01913988304135466, 0.10567115095190888, 0.00633192827325646, -0.01969479708936036, -0.14996968363241545, 0.0011563606947024116, 0.001101295949835681, -0.2620792446807445, -0.02929999467537169, -0.0007207038410071817, 0.019327571545776138, 0.005709525161581624, 0.07923762662893936, 0.04400315211973382, -0.015081841766778832, 0.02643352432296903, 0.07290569835570251, -0.0011397218152522299, -0.004500365795004435, 0.0033125440124012777, 0.05045155992957539, -0.05521959102231488, 0.022079732713887815, 0.013620664679513426, -0.004974715994607529, 0.011993055434703886, 0.0053978824971268324, -0.006457005239815394], [0.989462953821767, -0.010460907093960078, -0.005125918457685573, 0.06171632150619991, -0.04923826989863871, -0.07618872754879326, -0.06250379971194511, -0.0977225390510737, 0.004624621724710015, 0.0012986700636052975, 0.001236828692273247, -0.23624937392802065, -0.027776922007547184, -0.030078630116606248, 0.0070337084112286246, 0.02144871437520009, -0.05882968282755589, 0.035817831863816284, -0.045858308618585884, -0.01735904472120795, 0.0036741168843822136, -0.000978279788664851, -0.02106914269906123, -0.018089598177520684, -0.04306538904795456, 0.03312333850077755, 0.019521779418798017, 0.008471062127534883, -0.06130615516419185, -0.0012814796144213754, 0.030487447980258656, -0.007930060603375432]], [[0.9671238984475691, 0.017362099479137333, 0.038401981958369934, 0.03776977471411281, 0.024334949153289008, 0.0421492650056283, 0.002154785624890896, -0.022616139600754107, -0.0985974434005874, 0.0012693500596898206, 0.001208904873060717, -0.22390101908697693, -0.013569246090354911, 0.000775616722863476, 0.014128882307917635, 1.8591273914415981e-06, 0.02670827477985644, 0.02060633732060069, -0.016112268142862776, 0.015440990225784322, 0.02455348915494849, -0.00041112368358536984, -0.00581777331560009, 0.0016853800884222621, 0.020550860325892994, -0.021598404679708322, 0.012798485897541106, 0.00883536156818348, -0.01685448896195401, 0.009600495489592489, 0.010636103028512265, -0.008109620071885884], [1.0358435736887173, -0.002624086049647331, -0.003278242122564331, 0.03410267975294342, -0.02804508292064681, -0.02553924676211809, -0.020393900472470066, -0.0415538630579688, 0.002430554168631471, 0.001359544630941482, 0.001294804467110982, -0.1859199640849243, -0.019879120715310467, -0.01600956951860764, 0.006029353228351059, 0.013421718055649607, -0.02026100388558428, 0.01695040844837664, -0.02089521607624745, -0.005278242876549208, 0.0001328965866351677, -0.0008468182091050709, -0.01064051227795415, -0.00937510554166064, -0.016375887352966325, 0.009163359409192398, 0.013213891390492739, 0.006494010577864932, -0.06771775941779982, -0.0008195605306410697, 0.009339339725948803, -0.002425914505930806]]], [[[0.9056254716008703, -0.004296651755568579, 0.002286408328513302, 0.0005328913730438022, -0.011313234414609585, 0.06369261361327688, 0.01201347203989356, 0.0006257980990886585, -0.18082054411860687, 0.0011886333797245915, 0.0011320318394862211, -0.2754449901345907, -0.02426696714518394, -0.04217119252901664, 0.031654420949119404, 0.03162983173004221, 0.07056482856621801, 0.01717577665708148, -0.07348535628431156, -0.006872214952989846, 0.058551356527442866, 0.0011793946479249796, 0.021059650378230283, 0.03683537070990346, 0.04666669468021031, -0.017025918933197638, 0.015725253424095694, 0.07217750571626222, -0.020058369885046393, 0.0005716020821261103, -0.009855180157378397, 0.0047454828595356185], [0.9338227474655036, 0.022722976547589625, 0.023416265518009825, 0.0038573495292973273, -0.003153199984741, -0.0736247008445866, -0.012077630255366992, 0.015449119408433975, 0.09908089143713338, 0.0012256423686400203, 0.0011672784343219902, -0.23705982086186622, -0.07738195756737286, -0.0074837968867677565, -0.0224741602904384, 0.04428187765120917, -0.04838513779707754, -0.006924614541296297, -0.0577513774902383, -0.02523956304760755, -0.0363075075415646, -0.0006226312341479102, -0.009248375262390364, 0.01647593935408746, -0.03977871124131507, 0.03384598960339478, -0.024229968778544837, 0.015075687823072316, -0.12641677407275062, 0.005854066379501174, 0.025972668970953135, 0.004123288258416103]], [[0.9948444729816976, 0.011743288143519787, 0.021628456752970607, -0.01154662998732146, 0.0024363087334756126, 0.017556630097559853, 0.00593240891937305, 0.00193231064248037, -0.11058528702117326, 0.001305733315190484, 0.0012435555912144018, -0.26592480721265715, -0.008377693398151056, -0.01659182502759314, 0.03302222866006027, 0.0030521587230725555, 0.028899204221420813, 0.018116669166866172, -0.04371494100424361, -0.011342574123768944, 0.02296679530024267, 0.0008279786462296414, 0.011853077506866042, 0.05015829692246304, 0.016337109690659726, -0.001219520406856295, 0.025487318724285994, 0.0590655619474579, -0.060307462016831945, 0.0054071141882426725, -0.004371803282159291, -0.005273534527228091], [1.013294249364152, 0.05131704200686688, 0.007911721131810883, 0.004586222035861788, -0.0073167272080545505, -0.03151037319790538, 0.0020841798240315967, 0.01122264719288696, 0.048996101461481804, 0.0013299486276683668, 0.0012666178117094556, -0.2048591123479605, -0.05589413737532136, -0.0037167860689112267, -0.0049064723430925095, 0.04174681736349634, -0.013196647792654807, -0.003555406697992557, -0.0362121744523998, -0.01831372540546921, -0.015280827617205893, -0.00031084214544871983, -0.005028410259087271, -0.0013165651274250677, -0.015729013388047802, 0.01578135980974292, 0.009608429080159325, 0.016827418067568017, -0.18116234794709263, 0.0019779302829520014, 0.008413890392129466, 0.00318782780067649]]]];
const AVERAGES:[[[f64;2];2];2]=[[[0.8201014226709801, 0.8821678845048082], [0.8472992924574163, 0.9151313213012168]], [[0.7895215947023447, 0.8539188724750003], [0.8196492716247618, 0.8868785681963562]]];

type Curve=Rc<Vec<[f64;2]>>;
type Key=([u8;32],usize,usize);
thread_local! {
    static KIND:Cell<usize>=const {Cell::new(0)};
    static DATA:RefCell<Option<(Key,Curve)>>=const {RefCell::new(None)};
}
pub fn set(k:usize){KIND.with(|v|v.set(k));DATA.with(|v|v.borrow_mut().take());}
pub fn policy()->usize{KIND.with(Cell::get)}
pub fn load(ch:&Challenge,flows:&[Vec<f64>],heavy:bool)->Curve {
    let key=(ch.seed,ch.network.num_nodes,ch.batteries.as_ptr() as usize);
    DATA.with(|c|{
        let mut v=c.borrow_mut();if let Some((k,r))=&*v{if *k==key{return r.clone();}}
        let tr=usize::from(heavy);let arm=usize::from(policy()>=5);let grid=transport::Windows::new(ch,flows);let h=ch.num_steps;let mut out=Vec::with_capacity(ch.batteries.len()*h);
        for b in &ch.batteries {
            let eta=(b.efficiency_charge*b.efficiency_discharge-0.85)*5.;
            let power=(b.power_charge_mw+b.power_discharge_mw)/(2.*b.capacity_mwh);
            let exposure=ch.network.ptdf.iter().zip(&ch.network.flow_limits).map(|(row,l)|row[b.node].abs()*b.power_discharge_mw/l.max(1e-6)).fold(0.0,f64::max).min(2.);
            for t in 0..h {
                let da=ch.market.day_ahead_prices[t][b.node];let level=(da-50.)/50.;
                let n=(h-t-1).min(48);let mut sum=0.;let mut mean4=da;let mut mean48=da;let mut mean16=da;let (mut low48,mut high48)=(da,da);
                let (mut lo,mut hi)=(da,da);
                for j in 1..=n{
                    let price=ch.market.day_ahead_prices[t+j][b.node];sum+=price;low48=low48.min(price);high48=high48.max(price);if j==16.min(n){mean16=sum/j as f64;}
                    if j<=16 {lo=lo.min(price);hi=hi.max(price);}
                    if j==4.min(n){mean4=sum/j as f64;}if j==n{mean48=sum/j as f64;}
                }
                let range=(hi-lo)/50.;let terminal=1.-((h-1-t)as f64/24.).min(1.);let loc=grid.at(b.node,t);
                let use_power=std::array::from_fn(|side|{
                    let near=loc[side];let far=loc[4+side];
                    let short=(mean4-da)/50.;let long=(mean48-da)/50.;let mid=(mean16-da)/50.;
                    let phase=t as f64*std::f64::consts::PI/48.;
                    let z=[1.,near,far,loc[1-side],level,short,long,range,terminal,eta,power,exposure,near*level,near*range,near*far,terminal*near,
                        mid,(low48-da)/50.,(high48-da)/50.,short-mid,mid-long,short*short,mid*mid,(level*mid).clamp(-3.,3.),
                        short.max(0.),(-short).max(0.),(near-0.2).max(0.),(far-0.35).max(0.),near*exposure,far*power,phase.sin(),phase.cos()];
                    z.into_iter().zip(MODELS[tr][arm][side]).map(|(x,y)|x*y).sum::<f64>().clamp(0.2,1.)
                });
                out.push(use_power);
            }
        }
        let r=Rc::new(out);*v=Some((key,r.clone()));r
    })
}
pub fn adjust(kind:usize,track:usize,side:usize,prior:f64,pred:f64)->f64{
    let arm=usize::from(kind>=5);let mean=AVERAGES[track][arm][side];
    let v=match (kind-1)%4{
        0=>0.5*(prior+pred),1=>pred,2=>prior*(pred/mean).clamp(0.50,1.60),
        _=>prior+1.4*(pred-mean)
    };
    v.clamp(0.14,1.)
}
}

mod power_available {
//! Forecast accessible power conditional on a favorable buy or sell price.
use std::{cell::{Cell,RefCell},rc::Rc};
use tig_challenges::energy_arbitrage::Challenge;
mod transport { 
use tig_challenges::energy_arbitrage::Challenge;

pub const K:usize=8;
pub struct Windows{steps:usize,slots:Vec<usize>,values:Vec<[f64;K]>}
impl Windows{
    pub fn new(ch:&Challenge,flows:&[Vec<f64>])->Self{
        let h=ch.num_steps;
        let mut slots=vec![usize::MAX;ch.network.num_nodes];
        let mut nodes=Vec::new();
        for b in &ch.batteries {
            if slots[b.node]==usize::MAX{slots[b.node]=nodes.len();nodes.push(b.node);}
        }
        let mut values=vec![[0.;K];nodes.len()*h];
        for (i,&node) in nodes.iter().enumerate(){
            // Only lines that this node could load with a reference 25 MW transfer.
            // Slack balancing is the same as in the public challenge.
            let mut reach=vec![[1.0_f64;2];h];
            for (line,(row,&limit)) in ch.network.ptdf.iter().zip(&ch.network.flow_limits).enumerate(){
                let impact=25.*(row[node]-row[ch.network.slack_bus]);
                if impact.abs()<1e-9 || limit<=1e-9 {continue;}
                for (time,cap) in reach.iter_mut().enumerate(){
                    let base=flows[time][line];
                    let up=((limit-base)/impact.abs()).clamp(0.,1.);
                    let down=((limit+base)/impact.abs()).clamp(0.,1.);
                    let (buy,sell)=if impact>0.{(down,up)}else{(up,down)};
                    cap[0]=cap[0].min(buy);cap[1]=cap[1].min(sell);
                }
            }
            // Prefix sums include only public future injection capacities and DA prices.
            let mut sum=vec![[0.;4];h+1];
            for t in 0..h{
                let da=ch.market.day_ahead_prices[t][node]/50.;
                let features=[1.-reach[t][0],1.-reach[t][1],(1.-reach[t][0])*da,(1.-reach[t][1])*da];
                for q in 0..4{sum[t+1][q]=sum[t][q]+features[q];}
            }
            for t in 0..h{
                let start=(t+1).min(h-1);
                for (z,len) in [8,32].into_iter().enumerate(){
                    let end=(start+len).min(h);let n=(end-start)as f64;
                    for q in 0..4{values[i*h+t][z*4+q]=(sum[end][q]-sum[start][q])/n;}
                }
            }
        }
        Self{steps:h,slots,values}
    }
    pub fn at(&self,node:usize,t:usize)->[f64;K]{self.values[self.slots[node]*self.steps+t]}
}
 }

const USE:[[f64;16];2]=[[0.9052988912830287, -0.011436444580809784, 0.08888541514957783, 0.06117765781127923, -0.016165265255306722, 0.23949710384082037, -0.03865144081076172, -0.05339829052028286, -0.10623974636259159, 0.002376409482494179, 0.002263247228204134, -0.2689310850557601, 0.02819281879239951, 0.0007351014727622661, 0.08126326513266047, -0.00248566864858922], [0.9834676320730437, -0.0017149733483096234, 0.044236779489452475, 0.08354212309561633, -0.04773344258264906, -0.04391313895876238, -0.04080613777032088, -0.054634190036458655, 0.0443512214366024, 0.002581602412337342, 0.0024586690801730675, -0.26435092180659064, -0.029561617070966915, -0.02959434879417339, 0.044632646935060395, 0.00015548280769938998]];

type Curve=Rc<Vec<[f64;2]>>;
type Key=([u8;32],usize,usize);
thread_local! {
    static KIND:Cell<usize>=const {Cell::new(0)};
    static DATA:RefCell<Option<(Key,Curve)>>=const {RefCell::new(None)};
}
pub fn set(k:usize){KIND.with(|v|v.set(k));DATA.with(|v|v.borrow_mut().take());}
pub fn policy()->usize{KIND.with(Cell::get)}
pub fn load(ch:&Challenge,flows:&[Vec<f64>])->Curve {
    let key=(ch.seed,ch.network.num_nodes,ch.batteries.as_ptr() as usize);
    DATA.with(|c|{
        let mut v=c.borrow_mut();if let Some((k,r))=&*v{if *k==key{return r.clone();}}
        let grid=transport::Windows::new(ch,flows);let h=ch.num_steps;let mut out=Vec::with_capacity(ch.batteries.len()*h);
        for b in &ch.batteries {
            let eta=(b.efficiency_charge*b.efficiency_discharge-0.85)*5.;
            let power=(b.power_charge_mw+b.power_discharge_mw)/(2.*b.capacity_mwh);
            let exposure=ch.network.ptdf.iter().zip(&ch.network.flow_limits).map(|(row,l)|row[b.node].abs()*b.power_discharge_mw/l.max(1e-6)).fold(0.0,f64::max).min(2.);
            for t in 0..h {
                let da=ch.market.day_ahead_prices[t][b.node];let level=(da-50.)/50.;
                let n=(h-t-1).min(48);let mut sum=0.;let mut mean4=da;let mut mean48=da;
                let (mut lo,mut hi)=(da,da);
                for j in 1..=n{
                    let price=ch.market.day_ahead_prices[t+j][b.node];sum+=price;
                    if j<=16 {lo=lo.min(price);hi=hi.max(price);}
                    if j==4.min(n){mean4=sum/j as f64;}if j==n{mean48=sum/j as f64;}
                }
                let range=(hi-lo)/50.;let terminal=1.-((h-1-t)as f64/24.).min(1.);let loc=grid.at(b.node,t);
                let use_power=std::array::from_fn(|side|{
                    let near=loc[side];let far=loc[4+side];
                    let z=[1.,near,far,loc[1-side],level,(mean4-da)/50.,(mean48-da)/50.,range,terminal,eta,power,exposure,near*level,near*range,near*far,terminal*near];
                    z.into_iter().zip(USE[side]).map(|(x,y)|x*y).sum::<f64>().clamp(0.25,1.)
                });
                out.push(use_power);
            }
        }
        let r=Rc::new(out);*v=Some((key,r.clone()));r
    })
}
pub fn factor(kind:usize,prior:f64,pred:f64,side:usize)->f64 {
    let average=[0.762019,0.839737][side];
    let value=match kind{
        1=>average,2=>pred,3=>0.5*(prior+pred),4=>1.35*pred-0.35*prior,
        5=>prior+1.50*(pred-average),6=>prior*(0.70+0.30*pred),_=>prior
    };
    value.clamp(0.22,1.)
}
}

mod ordered_flows {
use std::cell::{Cell,RefCell};
use tig_challenges::energy_arbitrage::{Challenge,State};
thread_local!{
    static MODE:Cell<u8>=const{Cell::new(0)};
    static GEOMETRY:RefCell<Vec<PackedGrid>>=const{RefCell::new(Vec::new())};
}
pub fn set(mode:u8){MODE.with(|v|v.set(mode));GEOMETRY.with(|g|g.borrow_mut().clear());}
pub fn mode()->u8{MODE.with(|v|v.get())}
struct PackedGrid{identity:(usize,usize,usize),rows:Vec<[f64;8]>}
impl PackedGrid{
    fn new(ch:&Challenge,key:(usize,usize,usize))->Self{
        let (_,n,l)=key;let p=&ch.network.ptdf;let mut rows=Vec::with_capacity(l.div_ceil(8)*n);
        for i in (0..l).step_by(8){
            for j in 0..n{rows.push(std::array::from_fn(|lane|p.get(i+lane).map_or(0.,|r|r[j])));}
        }
        Self{identity:key,rows}
    }
    fn feasible(&self,limits:&[f64],x:&[f64],epsilon:f64)->bool{
        for (ls,pack) in limits.chunks(8).zip(self.rows.chunks_exact(x.len())){
            // Execution order for each individual line matches the SDK node order.
            let mut f=[-0.;8];
            for (col,&inj) in pack.iter().zip(x){
                for (y,&v) in f.iter_mut().zip(col){*y+=v*inj;}
            }
            if ls.iter().zip(f).any(|(&lim,y)|y.abs()-lim>epsilon*lim){return false;}
        }
        true
    }
}
pub fn feasible(ch:&Challenge,s:&State,a:&[f64],epsilon:f64)->bool{
    let x=ch.compute_total_injections(s,a);let net=&ch.network;
    let key=(net.ptdf.as_ptr() as usize,net.num_nodes,net.num_lines);
    GEOMETRY.with(|g|{
        let mut live=g.borrow_mut();
        let i=match live.iter().position(|p|p.identity==key){Some(i)=>i,None=>{
            let i=live.len();live.push(PackedGrid::new(ch,key));i
        }};
        live[i].feasible(&net.flow_limits,&x,epsilon)
    })
}
}

mod node_fleet {
use anyhow::{ensure, Result};
use tig_challenges::energy_arbitrage::{Battery, Challenge, Solution, State};

/// Colocated storage shares one set of transmission factors and one nodal price.
pub(crate) struct NodeFleet {
    pub compact: Challenge,
    member: Vec<usize>,
    fraction: Vec<f64>,
}

impl NodeFleet {
    pub fn new(real: &Challenge, policy: u64) -> Option<Self> {
        if policy == 0 { return None; }
        let mut by_node = vec![Vec::<usize>::new(); real.network.num_nodes];
        let mut assets: Vec<Battery> = Vec::new();
        let mut first = Vec::<usize>::new();
        let mut member = Vec::with_capacity(real.batteries.len());
        for (i, b) in real.batteries.iter().enumerate() {
            let group = by_node[b.node].iter().copied().find(|&g| {
                let a=&real.batteries[first[g]];
                let close = |x: f64, y: f64| (x-y).abs() < 1e-10;
                close(a.efficiency_charge,b.efficiency_charge) && close(a.efficiency_discharge,b.efficiency_discharge)
                    && [(a.soc_min_mwh,b.soc_min_mwh),(a.soc_max_mwh,b.soc_max_mwh),
                        (a.soc_initial_mwh,b.soc_initial_mwh),(a.power_charge_mw,b.power_charge_mw),
                        (a.power_discharge_mw,b.power_discharge_mw)].iter().all(|(x,y)|close(x/a.capacity_mwh,y/b.capacity_mwh))
                    && (policy == 1 || (a.capacity_mwh/b.capacity_mwh).ln().abs()<0.6)
            });
            if let Some(g)=group {
                let a=&mut assets[g];a.capacity_mwh+=b.capacity_mwh;
                a.soc_initial_mwh+=b.soc_initial_mwh;a.soc_min_mwh+=b.soc_min_mwh;a.soc_max_mwh+=b.soc_max_mwh;
                a.power_charge_mw+=b.power_charge_mw;a.power_discharge_mw+=b.power_discharge_mw;
                member.push(g);
            } else {
                let g=assets.len();assets.push(b.clone());by_node[b.node].push(g);first.push(i);member.push(g);
            }
        }
        if assets.len()==member.len(){return None;}
        let fraction=real.batteries.iter().zip(&member).map(|(b,&g)| b.capacity_mwh/assets[g].capacity_mwh).collect();
        let mut compact=real.clone();compact.num_batteries=assets.len();compact.batteries=assets;
        Some(Self{compact,member,fraction})
    }

    pub fn run(&self, original:&Challenge, policy:&dyn Fn(&Challenge,&State)->Result<Vec<f64>>) -> Result<Solution> {
        original.grid_optimize(&|_, s| {
            let n=self.compact.batteries.len();
            let mut socs=vec![0.0;n];let mut bounds=vec![(0.0,0.0);n];
            for (i,&g) in self.member.iter().enumerate(){
                socs[g]+=s.socs[i];bounds[g].0+=s.action_bounds[i].0;bounds[g].1+=s.action_bounds[i].1;
            }
            let grouped=State{socs,action_bounds:bounds,rt_prices:s.rt_prices.clone(),
                exogenous_injections:s.exogenous_injections.clone(),time_step:s.time_step,total_profit:s.total_profit};
            let actions=policy(&self.compact,&grouped)?;
            ensure!(actions.len()==n,"unexpected virtual fleet action count");
            Ok(self.member.iter().zip(&self.fraction).zip(&s.action_bounds).map(|((&g,&share),&(lo,hi))|(actions[g]*share).clamp(lo,hi)).collect())
        })
    }
}

pub fn category(c:&Challenge)->usize {
    match (c.network.num_nodes,c.num_steps) {(80,192)=>40,(100,192)=>60,(150,192)=>100,_=>c.num_batteries}
}
}

mod expert_value {
use std::cell::RefCell;
use tig_challenges::energy_arbitrage::{Challenge, State};
const COUNT: usize = 24;

const EXPERT_WEIGHTS: [[f64; 24]; 3] = [
[1.419571669676e-01,7.745263656158e-02,-3.460360985346e-01,-3.286386344824e-01,-1.703625013530e-01,-1.570406610948e-01,-1.568565767668e-01,-7.875345708055e-02,-2.942978276589e-01,7.950737174724e-01,1.702093904315e-01,1.310728488324e-01,2.043014019273e-01,4.801941994706e-01,-1.029869583842e-01,-4.029839792414e-16,6.896799737109e-20,2.679748307466e-02,-1.652221320612e+00,1.932572622429e-01,-1.047641140372e-01,-3.923818338799e-02,1.739746125964e-02,3.238020522993e+00],
[2.501483410824e-01,1.669112225709e-01,-2.481856675100e-01,-2.923139658075e-01,-5.714036742185e-02,-1.631329603425e-01,-1.410495284105e-01,2.311940026341e-02,-2.286460177635e-01,9.122752280281e-01,2.220068069639e-01,1.320003745169e-01,2.165339139869e-01,4.740395672143e-01,-9.907656262000e-02,5.682240394560e-16,6.242877586754e-18,5.403646652401e-02,-2.354061123812e+00,3.724078227642e-01,-1.946227334805e-01,-2.695754247594e-02,-4.412830162721e-02,3.612277164965e+00],
[2.193797078360e-01,1.886551150120e-01,-1.938087051264e-01,-2.119505573397e-01,-2.754592766074e-02,-1.090463155828e-01,-1.104674577869e-01,1.297916315882e-02,-1.966291559162e-01,7.409530097554e-01,1.985456438562e-01,9.267379349466e-02,1.817032000932e-01,3.240864456359e-01,-2.744418892115e-02,-1.583209038296e-16,1.679283507180e-17,1.209943010483e-01,-2.356270442507e+00,3.591221578314e-01,-1.804953087862e-01,-3.637950324644e-02,-1.814185061491e-02,3.142958699268e+00]
];


const INVERSE: [[f64; 23]; 3] = [
    [9.690809188428e-01, 9.450475106923e-01, 1.987416727203e-01, 1.312083926748e-01, -1.349837506979e-02, 1.464220171504e-02, -6.216360685228e-02, 6.761504383142e-02, 3.866479303838e-02, -1.161549621978e-01, -4.977711679008e-02, -5.783545797151e-02, 3.263999498050e-02, -9.700836561218e-02, -2.783836581197e-04, 2.119864414873e-05, 2.018918580921e-05, 4.801215781172e-03, 7.626742514032e-01, 1.277394378931e-02, 6.371394447655e-02, 1.836817070022e-02, -6.753327255259e-02],
    [9.364467710352e-01, 8.999221160676e-01, 1.456075651655e-01, 1.599401735069e-01, -1.207033285692e-01, 9.221127994963e-03, -4.135794429229e-02, 7.156198286354e-02, 7.890215852971e-02, -1.161168468724e-01, -1.088306177288e-01, -1.059854973471e-01, 1.522352140994e-02, -6.885236900928e-02, 5.044868431466e-02, 2.048477220372e-05, 1.950930772991e-05, 3.671781625655e-03, 8.130684893320e-01, -9.745656294816e-03, 7.829430206517e-02, 6.944270233809e-04, 1.433261039243e-02],
    [9.024186315495e-01, 8.861753781173e-01, 1.500649148584e-01, 1.353504134098e-01, -1.048229034129e-01, -1.908781419764e-03, -1.027576930020e-02, 6.117307196831e-02, 9.817631167890e-02, -1.188090982340e-01, -6.738000337234e-01, -1.341633628436e-01, 3.054679828346e-02, -2.129701468941e-01, -2.625472729828e-01, 1.974040665035e-05, 1.880038815727e-05, -1.713558958698e-02, 8.753930423675e-01, -3.464212777999e-02, 1.188402151509e-01, 1.074629210842e-01, -1.471449047823e-02],
];
const SCREEN: [[f64; 23]; 3] = [
    [9.688171305384e-01, 9.540435646233e-01, 1.763424241036e-01, 1.158104436113e-01, -6.165069191413e-03, 2.770377396615e-02, -6.543929374423e-02, 2.479663343544e-02, 1.371609880457e-02, -9.123289204430e-02, -1.342366937598e-02, -7.755063235763e-02, -5.816052781204e-03, -8.253088913678e-02, -4.369097679039e-02, 2.119287376464e-05, 2.018369021955e-05, 2.350312720479e-03, 8.519954379837e-01, 3.190456655589e-02, 6.566461881155e-02, 2.165854314365e-03, -6.053200367132e-02],
    [9.382205911587e-01, 9.315896386441e-01, 1.078166998056e-01, 1.335085870186e-01, -1.044197740597e-01, 8.087458519396e-03, -4.576944762588e-02, 4.186514886475e-02, 6.462855172182e-02, -9.861989259766e-02, 1.546092734828e-02, -4.946603129980e-02, 1.398857357297e-02, -2.753403159124e-02, 5.569184404854e-02, 2.052357448953e-05, 1.954626231581e-05, -1.784570982207e-03, 8.802593800050e-01, -6.348764233063e-02, 9.792208673458e-02, -1.246957619258e-02, 2.569186525063e-02],
    [9.169227498709e-01, 9.154739427406e-01, 8.699080736716e-02, 7.818631969263e-02, -1.104909643839e-01, 3.171161715029e-02, 1.064726998134e-02, 5.900282876426e-02, 7.828348907505e-02, -7.136794690050e-02, -7.089581213212e-01, -8.159398831874e-02, 3.664850630195e-03, -1.812133805152e-01, -2.494524040391e-01, 2.005768425008e-05, 1.910255728898e-05, -1.842633058878e-02, 9.211936593927e-01, -4.932309998274e-02, 1.332887023073e-01, 6.205281364727e-02, -8.804473139687e-03],
];


const STOP_WEIGHTS: [[[f64;23];2];3] = [[[0.7896878354297703, 0.6010261137510404, -0.14329649272198067, 0.07816603719355185, 0.27139036831240027, -0.17174235915814615, -0.2024274749966657, 0.12930655316906148, 0.26909268093306543, 0.15003294520225, -0.06111509959730067, 0.607948164197721, -0.13407083178059742, -0.4847034049840974, 0.02849791706824185, -0.005520694069176532, -0.005257804114259109, -0.04227503016249556, 0.0, 0.0, 0.2658868936535378, 0.009466596307871427, -0.12853747308785934], [0.9533957177934007, 0.5965856611516781, -0.09634840753913246, 0.12605433252509687, 0.1390698621954324, -0.16574042070397044, -0.14528673710967246, 0.08599502040651556, 0.4238836737560005, -0.008383674342350447, -0.16057306966153842, 0.1896557820620995, 0.037176365970824354, -0.20088935168625033, -0.08740503782235937, -0.0012233623523224737, -0.0011651070551613584, -0.3081435239797297, 0.0, 0.0, 0.314279394082117, 0.046983251099355486, -0.12759726290014767]], [[0.7545002797168532, 0.3175880497903171, -0.14581709385480557, 0.12655087415141572, -0.13509580573343186, -0.005728021641919975, -0.21276116487488636, 0.3736558907994665, 0.2270645370397397, 0.19442523811377055, -0.1121669579672861, 0.19693628881243153, 0.2179709283300445, -0.5452434474867398, 0.0015639078879666499, -0.00644436736494555, -0.006137493007079886, -0.06007586327474199, 0.0, 0.0, -0.01909493099769049, 0.12005361751334526, -0.07763202745324914], [1.049587309816878, 0.0667305770021525, -0.024354822514853935, 0.2754900415805484, 0.005376417080327776, 0.20118931600196066, -0.22005390090719884, 0.1432260750124733, -0.15169459454428957, 0.08152622789143933, -0.2816250336032124, 0.2025856134947068, -0.02539329872458969, -0.6254024895841827, -0.022774318727389255, 0.0013016668235434929, 0.0012396827454272013, -0.2998228091564387, 0.0, 0.0, 0.24003936331971462, 0.04323048244188674, -0.050155124466458936]], [[0.0427922289999803, 0.03368216089125974, -0.08306087502907528, 0.19811027055294872, 0.02826894755117311, -0.10076661101524587, -0.07076554252618318, -0.04452183940903078, 0.06772880981005301, 0.023268158565558996, -0.045038026942981764, 0.08941970837719275, -0.009712745904098844, -0.05411837814430292, -0.08956873017269402, -0.025126702847580038, -0.023930194275000483, -0.035552256464381884, 0.0, 0.0, 0.09813457722628591, 0.012380707598259308, -0.06882885425343956], [0.3255881658132569, 0.08928908588684509, -0.05175380775443773, 0.2433881167296248, 0.024590667322460735, 0.036936085874338526, -0.23394655830185052, 0.14267177242509466, -0.046338850847945236, 0.09707880686554662, -0.17766761399468117, 0.0599315075378077, 0.013544271276879622, -0.21016254683819344, -0.10333375030511659, -0.017703309843450754, -0.016860295854670405, -0.10989200709025912, 0.0, 0.0, 0.6138463181369369, -0.040879431972914736, -0.05485807545009798]]];

thread_local! { static MODEL: std::cell::Cell<u8> = const {std::cell::Cell::new(0)}; }
pub fn set_model(kind:u8) { MODEL.with(|m|m.set(kind)); }
struct Forecast {
    key: [u8;32],
    shape: Vec<[f64;8]>,
    exposure: Vec<f64>,
}
thread_local! {
    static FORECAST: RefCell<Option<Forecast>> = const { RefCell::new(None) };
}
fn prepare(ch: &Challenge) -> Forecast {
    let nodes=ch.network.num_nodes;
    let h=ch.num_steps;
    let mut shape=vec![[0.0;8];h*nodes];
    let sparse=super::tile_mode()!=0;
    let mut used=vec![false;nodes];for b in &ch.batteries{used[b.node]=true;}
    for t in 0..h {
        for node in 0..nodes {
            if sparse && !used[node]{continue;}
            let da=ch.market.day_ahead_prices[t][node];
            let mut s=0.0;let mut floor=da;let mut ceiling=da;
            let mut mean=[da;3];let mut short_low=da;let mut short_high=da;
            let count=(h-t-1).min(48);
            for j in 1..=count {
                let v=ch.market.day_ahead_prices[t+j][node];s+=v;floor=floor.min(v);ceiling=ceiling.max(v);
                if j==4.min(count) {mean[0]=s/j as f64;}
                if j==16.min(count) {mean[1]=s/j as f64;short_low=floor;short_high=ceiling;}
                if j==count {mean[2]=s/j as f64;}
            }
            shape[t*nodes+node]=[(da-50.0)/50.0,(mean[0]-da)/50.0,(mean[1]-da)/50.0,(mean[2]-da)/50.0,
                                 (short_low-da)/50.0,(short_high-da)/50.0,(floor-da)/50.0,(ceiling-da)/50.0];
        }
    }
    let exposure=ch.batteries.iter().map(|b| ch.network.ptdf.iter().zip(&ch.network.flow_limits).map(|(row,l)|
      row[b.node].abs()*b.power_discharge_mw/l.max(1e-6)).fold(0.0,f64::max).min(2.0)).collect();
    Forecast{key:ch.seed,shape,exposure}
}
pub fn features(ch:&Challenge,st:&State,idx:usize,common:f64) -> [f64;COUNT] {
    FORECAST.with(|c| {
        let mut cache=c.borrow_mut();
        if cache.as_ref().map(|f|f.key)!=Some(ch.seed){*cache=Some(prepare(ch));}
        let f=cache.as_ref().unwrap();let t=st.time_step;let b=&ch.batteries[idx];let node=b.node;
        let a=&f.shape[t*ch.network.num_nodes+node];let da=ch.market.day_ahead_prices[t][node];
        let e=((st.socs[idx]-b.soc_min_mwh)/(b.soc_max_mwh-b.soc_min_mwh)).clamp(0.0,1.0)-0.5;
        let terminal=1.0-((ch.num_steps-1-t) as f64/24.0).min(1.0);
        let eta=(b.efficiency_charge*b.efficiency_discharge-0.85)*5.0;
        let power=(b.power_charge_mw+b.power_discharge_mw)/(2.0*b.capacity_mwh);
        let pubshock=(common/50.0).clamp(-3.0,3.0);
        [1.0,a[0],a[1],a[2],a[3],a[4],a[5],a[6],a[7],e,e*e*e,e*a[0],e*(a[5]-a[4]),terminal,
         e*terminal,eta,power,f.exposure[idx],pubshock,pubshock*e,e*a[3],terminal*a[3],
         (a[2]-a[1]).clamp(-2.0,2.0),(st.rt_prices[node]-da)/50.0]
    })
}
thread_local! { static BLEND: std::cell::Cell<f64> = const {std::cell::Cell::new(0.0)}; }
pub fn set_blend(x:f64){BLEND.with(|v|v.set(x));}
pub fn blend()->f64{BLEND.with(|v|v.get())}
pub fn reservation(ch:&Challenge,st:&State,idx:usize,common:f64)->f64 {
    reservation_at(ch,st,idx,common,st.socs[idx])
}
pub fn reservation_at(ch:&Challenge,st:&State,idx:usize,common:f64,soc:f64)->f64 {
    let mut x=features(ch,st,idx,common);
    let bat=&ch.batteries[idx];let e=((soc-bat.soc_min_mwh)/(bat.soc_max_mwh-bat.soc_min_mwh)).clamp(0.0,1.0)-0.5;
    x[9]=e;x[10]=e*e*e;x[11]=e*x[1];x[12]=e*(x[6]-x[5]);x[14]=e*x[13];x[19]=e*x[18];x[20]=e*x[4];let t=if super::node_fleet::category(ch)<=50{0}else if super::node_fleet::category(ch)<=80{1}else{2};
    if let Some(price)=super::winner_value::price(ch,st,idx,&x,t) {return price;}
    let model=MODEL.with(|m|m.get());
    if model>=4 {
        let law=stop_curve(&x,t,model);
        let fitted=law.price(e).clamp(0.0,350.0);
        if model==6 {
            let prior=50.0*x[..COUNT-1].iter().zip(&INVERSE[t]).map(|(a,b)|a*b).sum::<f64>();
            return 0.55*fitted+0.45*prior.clamp(0.0,350.0);
        }
        return fitted;
    }
    let inverse=if model>0 {
        let w=if model==2 {&SCREEN[t]} else {&INVERSE[t]};
        let estimated=(50.0*x[..COUNT-1].iter().zip(w).map(|(a,b)|a*b).sum::<f64>()).clamp(0.0,450.0);
        if model<=2 {return estimated;}
        estimated
    } else {0.0};
    let b=&ch.batteries[idx];let w=&EXPERT_WEIGHTS[t];let da=ch.market.day_ahead_prices[st.time_step][b.node];
    let offset:f64=x[..COUNT-1].iter().zip(w).map(|(v,a)|v*a).sum();
    let price=da-50.0*offset/w[COUNT-1].max(0.1);
    let previous=(2.0*price/(b.efficiency_charge+1.0/b.efficiency_discharge)).clamp(-100.0,450.0);
    if model==3 {0.5*(previous+inverse)} else {previous}
}

#[derive(Clone,Copy)]
pub(super) struct StopCurve {constant:f64, linear:f64, cubic:f64}
impl StopCurve {
    fn price(self,e:f64)->f64 {self.constant+e*(self.linear+self.cubic*e*e)}
    pub(super) fn integral(self,a:f64,b:f64)->f64 {
        let a2=a*a;let b2=b*b;
        (b-a)*self.constant+0.5*self.linear*(b2-a2)+0.25*self.cubic*(b2*b2-a2*a2)
    }
}
fn stop_curve(xs:&[f64;COUNT],track:usize,model:u8)->StopCurve {
    // Adding and removing stored energy are two distinct stopping decisions
    // along the public feasible fleet schedule. Mix their marginal cash flows.
    let extra=if model==5 {0.70} else {0.50};
    let [sell,buy]=&STOP_WEIGHTS[track];
    let w=|k:usize|50.0*(extra*sell[k]+(1.0-extra)*buy[k]);
    let mut intercept=0.0;
    for k in [0,1,2,3,4,5,6,7,8,13,15,16,17,21,22] {intercept+=xs[k]*w(k);}
    let linear=w(9)+w(11)*xs[1]+w(12)*(xs[6]-xs[5])+w(14)*xs[13]+w(20)*xs[4];
    StopCurve{constant:intercept,linear,cubic:w(10)}
}
pub(super) fn segment_stop_curve(ch:&Challenge,st:&State,idx:usize)->StopCurve {
    stop_curve(&features(ch,st,idx,0.0),2,4)
}
}

mod marginal_value {

// On descending continuation slopes, each one-sided gain is a weighted hinge
// against price thresholds. The active prefix only grows as its price changes.
fn scan_hinges<const S: usize>(
    slopes: &[f64], points: &mut [(f64, f64, f64)],
    buy: &mut [f64; S], sell: &mut [f64; S],
) {
    points.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    let mut buys = points.iter().peekable();
    let mut mass = 0.0;
    let mut moment = 0.0;
    for (k, &slope) in slopes.iter().enumerate().rev() {
        while let Some(&&(_, ask, _)) = buys.peek() {
            if ask >= slope { break; }
            let &(_, ask, w) = buys.next().unwrap();
            mass += w;
            moment += w * ask;
        }
        buy[k] = (slope * mass - moment).max(0.0);
    }
    let mut sells = points.iter().rev().peekable();
    mass = 0.0;
    moment = 0.0;
    for (k, &slope) in slopes.iter().enumerate() {
        while let Some(&&(bid, _, _)) = sells.peek() {
            if bid <= slope { break; }
            let &(bid, _, w) = sells.next().unwrap();
            mass += w;
            moment += w * bid;
        }
        sell[k] = (moment - slope * mass).max(0.0);
    }
}

// Most scenario thresholds lie wholly inside or outside the stock slopes.
// Check the endpoints before searching the interior of the lattice.
#[inline]
fn slope_boundary(slopes: &[f64], mut in_prefix: impl FnMut(f64) -> bool) -> usize {
    if !in_prefix(slopes[0]) { return 0; }
    let last = slopes.len() - 1;
    if in_prefix(slopes[last]) { return slopes.len(); }
    1 + slopes[1..last].partition_point(|&s| in_prefix(s))
}


use std::cell::Cell;

thread_local! {
    static PLAN: Cell<u8> = const { Cell::new(0) };
}

pub fn set_plan(plan: u8) {
    PLAN.with(|value| value.set(plan));
}

pub fn enabled(pilot: bool) -> bool {
    PLAN.with(|v| v.get() & if pilot { 1 } else { 2 } != 0)
}

// Mean of a piecewise-constant hinge over a shifted cell. Outside the
// inventory interval there is no extra feasible energy to buy or sell.
#[inline]
fn shifted(hinge: &[f64], idx: isize, fraction: f64) -> f64 {
    let sample = |j: isize| hinge.get(j as usize).copied().unwrap_or(0.0);
    (1.0 - fraction) * sample(idx) + fraction * sample(idx + 1)
}

pub fn stage<const S: usize>(
    next: &[f64; S], dst: &mut [f64], stride: usize, span: f64,
    charge_mwh: f64, discharge_mwh: f64, ec: f64, ed: f64,
    spot: &[f64; 8], law: &[(f64, f64)], dt: f64, fee: f64,
) {
    stage_impl::<S, 0>(
        next, dst, stride, span, charge_mwh, discharge_mwh, ec, ed, spot, law, dt, fee,
    );
}

pub fn stage_sweep<const S: usize>(
    next: &[f64; S], dst: &mut [f64], stride: usize, span: f64,
    charge_mwh: f64, discharge_mwh: f64, ec: f64, ed: f64,
    spot: &[f64; 8], law: &[(f64, f64)], dt: f64, fee: f64,
) {
    stage_impl::<S, 2>(
        next, dst, stride, span, charge_mwh, discharge_mwh, ec, ed, spot, law, dt, fee,
    );
}

pub fn stage_partition<const S: usize>(
    next: &[f64; S], dst: &mut [f64], stride: usize, span: f64,
    charge_mwh: f64, discharge_mwh: f64, ec: f64, ed: f64,
    spot: &[f64; 8], law: &[(f64, f64)], dt: f64, fee: f64,
) {
    stage_impl::<S, 3>(
        next, dst, stride, span, charge_mwh, discharge_mwh, ec, ed, spot, law, dt, fee,
    );
}

fn stage_impl<const S: usize, const POLICY: u8>(
    next: &[f64; S], dst: &mut [f64], stride: usize, span: f64,
    charge_mwh: f64, discharge_mwh: f64, ec: f64, ed: f64,
    spot: &[f64; 8], law: &[(f64, f64)], dt: f64, fee: f64,
) {
    let n = (S - 1) / stride;
    let dx = span / n as f64;
    let c = (charge_mwh / dx).min(n as f64);
    let d = -(discharge_mwh / dx).min(n as f64);
    let ci = c.floor() as isize;
    let di = d.floor() as isize;
    let slopes = concave_slopes(next, stride, dx);
    let mut buy_gain = [0.0; S];
    let mut sell_gain = [0.0; S];
    let mut crossed = false;
    let mut exact = [0.0; S];
    let mut points = [(0.0, 0.0, 0.0); 8];
    let mut point_count = 0;
    for j in 0..8 {
        let p = spot[j] / dt;
        let low = (p - fee) * ed;
        let high = (p + fee) / ec;
        let w = law[j].1;
        if low <= high {
            if POLICY == 2 {
                points[point_count] = (low, high, w);
                point_count += 1;
                continue;
            }
            if POLICY == 3 {
                // Concavity orders the slopes. Skip zero hinges while retaining
                // scenario order and the original arithmetic for each term.
                let buys = slope_boundary(&slopes[..n], |s| s > high);
                let sells = slope_boundary(&slopes[..n], |s| s >= low);
                for k in 0..buys { buy_gain[k] += w * (slopes[k] - high).max(0.0); }
                for k in sells..n { sell_gain[k] += w * (low - slopes[k]).max(0.0); }
                continue;
            }
            for k in 0..n {
                buy_gain[k] += w * (slopes[k] - high).max(0.0);
                sell_gain[k] += w * (low - slopes[k]).max(0.0);
            }
        } else {
            // At negative prices the buy and sell thresholds can cross. Each
            // direction is feasible separately. Select the larger gain at the
            // given SOC; simultaneously buying and selling is physically invalid.
            crossed = true;
            let mut charge_area = [0.0; S];
            let mut sell_area = [0.0; S];
            for k in 0..n {
                charge_area[k+1] = charge_area[k] + dx * (slopes[k] - high).max(0.0);
                sell_area[k+1] = sell_area[k] + dx * (low - slopes[k]).max(0.0);
            }
            let interp = |area: &[f64; S], at: f64| {
                let z = at.clamp(0.0, n as f64);
                let i = (z as usize).min(n - 1);
                area[i] + (area[i+1] - area[i]) * (z - i as f64)
            };
            for k in 0..=n {
                let buy = interp(&charge_area, k as f64 + c) - charge_area[k];
                let sell = sell_area[k] - interp(&sell_area, k as f64 + d);
                exact[k] += w * buy.max(sell);
            }
        }
    }
    if POLICY == 2 { scan_hinges(&slopes[..n], &mut points[..point_count], &mut buy_gain, &mut sell_gain); }
    let support=if super::ordered_flows::mode() & 2 != 0 { (c.ceil() as usize).min(n) } else {n};
    let gain_at_empty = (0..support).map(|k| dx * (c - k as f64).clamp(0.0, 1.0) * buy_gain[k]).sum::<f64>();
    dst[0] = next[0] + gain_at_empty + exact[0];
    for k in 0..n {
        let i = k as isize;
        let v = slopes[k] - buy_gain[k] + shifted(&buy_gain[..n], i + ci, c - ci as f64)
                 + sell_gain[k] - shifted(&sell_gain[..n], i + di, d - di as f64);
        let adjustment = if crossed { exact[k+1] - exact[k] } else { 0.0 };
        let start = k * stride;
        dst[start + stride] = dst[start] + v * dx + adjustment;
        if stride == 2 { dst[start + 1] = (dst[start] + dst[start + 2]) * 0.5; }
    }
}

pub fn concave_slopes<const S: usize>(next: &[f64; S], stride: usize, dx: f64) -> [f64; S] {
    let n = (S - 1) / stride;
    let mut slopes = [0.0; S];
    // A rolling update may inherit a nonconcave terminal row from a coarse
    // power mesh. Pool adjacent slopes to restore a valid concave continuation.
    if super::ordered_flows::mode() & 2 != 0 {
        let mut ordered=true;let mut last=f64::INFINITY;
        for (j,slot) in slopes[..n].iter_mut().enumerate(){
            let slope=(next[(j+1)*stride]-next[j*stride])/dx;
            *slot=slope;ordered &= last>=slope;last=slope;
        }
        if ordered{return slopes;}
    }
    let mut blocks = [0usize; S];
    let mut used = 0;
    for j in 0..n {
        slopes[used] = (next[(j + 1) * stride] - next[j * stride]) / dx;
        blocks[used] = 1;
        used += 1;
        while used >= 2 && slopes[used - 2] < slopes[used - 1] {
            let i = used - 2;
            let full = blocks[i] + blocks[i + 1];
            slopes[i] += (slopes[i + 1] - slopes[i]) * (blocks[i + 1] as f64 / full as f64);
            blocks[i] = full;
            used -= 1;
        }
    }
    if used==n{return slopes;}
    let mut end = n;
    for k in (0..used).rev() {
        let start = end - blocks[k];
        let v = slopes[k];
        slopes[start..end].fill(v);
        end = start;
    }
    slopes
}
}

mod pair_inventory {
use tig_challenges::energy_arbitrage::constants::{
    DELTA_T, KAPPA_TX, LAMBDA_MAX, LAMBDA_MIN, RHO_SPATIAL,
};
use tig_challenges::energy_arbitrage::{Battery, Challenge, MarketParams, State};

const TOTAL_LEVELS: usize = 7;
const CELLS: usize = 16;
const POINTS: usize = CELLS + 1;

#[derive(Clone, Copy)]
struct PairBattery {
    width: f64,
    charge: f64,
    discharge: f64,
    dc: f64,
    dd: f64,
}

impl From<&Battery> for PairBattery {
    fn from(b: &Battery) -> Self {
        Self {
            width: b.soc_max_mwh - b.soc_min_mwh,
            charge: b.power_charge_mw,
            discharge: b.power_discharge_mw,
            dc: b.efficiency_charge * DELTA_T,
            dd: DELTA_T / b.efficiency_discharge,
        }
    }
}

type RelativeRows = [[f64; CELLS]; TOTAL_LEVELS];

struct Pair {
    i: usize,
    j: usize,
    inventory_width: [f64; 2],
    values: Vec<RelativeRows>,
    horizon: usize,
}

pub(super) struct PairInventory {
    pairs: Vec<Pair>,
    weight: f64,
    shift_limit: f64,
    spot_gate: bool,
}

fn relative_bounds(total: f64, widths: [f64; 2]) -> (f64, f64) {
    let lo = (total - widths[1]).max(0.0) - 0.5 * total;
    let hi = total.min(widths[0]) - 0.5 * total;
    (lo, hi)
}

fn common_spread_sd(da_i: f64, da_j: f64, sigma: f64) -> f64 {
    let common = RHO_SPATIAL * (da_i - da_j).powi(2);
    let local = (1.0 - RHO_SPATIAL) * (da_i * da_i + da_j * da_j);
    sigma * (common + local).sqrt()
}

fn spread_law(da: [f64; 2], premium: [f64; 2], params: &MarketParams) -> Vec<(f64, f64)> {
    let p = params.jump_probability.clamp(0.0, 1.0);
    let alpha = params.tail_index.max(1.01);
    let pareto = alpha / (alpha - 1.0);
    let tail = pareto * 0.15_f64.powf(-1.0 / alpha);
    let middle = (pareto - 0.15 * tail) / 0.85;
    let jump_cases = [
        (0.0, 0.0, (1.0 - p) * (1.0 - p)),
        (middle, 0.0, p * (1.0 - p) * 0.85),
        (tail, 0.0, p * (1.0 - p) * 0.15),
        (0.0, middle, p * (1.0 - p) * 0.85),
        (0.0, tail, p * (1.0 - p) * 0.15),
        (pareto, pareto, p * p),
    ];
    let sd = common_spread_sd(da[0], da[1], params.volatility);
    let normal = 1.732_050_807_568_877_2 * sd;
    let mut law = Vec::with_capacity(18);
    for (ji, jj, prob) in jump_cases {
        if prob <= 0.0 { continue; }
        let pi = (da[0] * (1.0 + ji) + premium[0]).clamp(LAMBDA_MIN, LAMBDA_MAX);
        let pj = (da[1] * (1.0 + jj) + premium[1]).clamp(LAMBDA_MIN, LAMBDA_MAX);
        for (shock, weight) in [(-normal, 1.0 / 6.0), (0.0, 2.0 / 3.0), (normal, 1.0 / 6.0)] {
            law.push((pi - pj + shock, prob * weight));
        }
    }
    law
}

fn prefix_at(row: &[f64; POINTS], p: f64) -> f64 {
    let pos = p.clamp(0.0, CELLS as f64);
    let j = (pos as usize).min(CELLS - 1);
    row[j] + (pos - j as f64) * (row[j + 1] - row[j])
}

fn relative_stage(
    row: &mut [f64; POINTS],
    next: &[f64; POINTS],
    batteries: [PairBattery; 2],
    total: f64,
    caps: [f64; 2],
    law: &[(f64, f64)],
    common_water: f64,
) {
    let [a, b] = batteries;
    let (lo, hi) = relative_bounds(total, [a.width, b.width]);
    let step = (hi - lo) / CELLS as f64;
    if step <= 1e-9 { row.copy_from_slice(next); return; }

    // Up: charge i and sell j. Down: sell i and charge j.
    let up_move = 0.5 * (a.dc + b.dd);
    let dn_move = 0.5 * (a.dd + b.dc);
    let up_cost = 2.0 * KAPPA_TX * DELTA_T + common_water * (b.dd - a.dc);
    let dn_cost = 2.0 * KAPPA_TX * DELTA_T + common_water * (a.dd - b.dc);
    let mut buy = [0.0; POINTS];
    let mut sell = [0.0; POINTS];
    for j in 0..CELLS {
        let slope = (next[j + 1] - next[j]) / step;
        let mut grow = 0.0;
        let mut drop = 0.0;
        for &(price, probability) in law {
            let offer = (price * DELTA_T - dn_cost) / dn_move;
            // Crossing can arise for arbitrary heterogeneous efficiencies.
            // Use a conservative buy quote in that case.
            let ask = ((price * DELTA_T + up_cost) / up_move).max(offer);
            grow += probability * (slope - ask).max(0.0);
            drop += probability * (offer - slope).max(0.0);
        }
        buy[j + 1] = buy[j] + grow;
        sell[j + 1] = sell[j] + drop;
    }
    for (j, value) in row.iter_mut().enumerate() {
        let d = lo + j as f64 * step;
        let qi = 0.5 * total + d;
        let qj = total - qi;
        let up = caps[0].min((a.width - qi) / a.dc).min(qj / b.dd).max(0.0);
        let down = caps[1].min(qi / a.dd).min((b.width - qj) / b.dc).max(0.0);
        let x = j as f64;
        let purchase = prefix_at(&buy, x + up * up_move / step) - buy[j];
        let sale = sell[j] - prefix_at(&sell, x - down * dn_move / step);
        *value = next[j] + (purchase + sale) * step;
    }
}

fn pair_flow_caps(
    max_movement: [f64; 2],
    sensitivities: &[(usize, f64)],
    base: &[f64],
    limits: &[f64],
) -> [f64; 2] {
    let mut caps = max_movement;
    for &(line, diff) in sensitivities {
        let limit = limits[line];
        let positive = (limit - base[line]).max(0.0) / diff.abs();
        let negative = (limit + base[line]).max(0.0) / diff.abs();
        if diff > 0.0 {
            caps[0] = caps[0].min(negative);
            caps[1] = caps[1].min(positive);
        } else {
            caps[0] = caps[0].min(positive);
            caps[1] = caps[1].min(negative);
        }
    }
    caps
}

impl Pair {
    fn new(
        ch: &Challenge,
        sensitivities: &[Vec<f64>],
        base: &[Vec<f64>],
        premium: &[Vec<f64>],
        i: usize,
        j: usize,
        marginal: &impl Fn(usize, usize, f64) -> f64,
    ) -> Self {
        let horizon = ch.num_steps;
        let bi = &ch.batteries[i];
        let bj = &ch.batteries[j];
        let a = PairBattery::from(bi);
        let b = PairBattery::from(bj);
        let widths = [a.width, b.width];
        let limits = &ch.network.flow_limits;
        let delta: Vec<_> = sensitivities.iter().enumerate().filter_map(|(line, row)| {
            let diff = row[i] - row[j];
            (diff.abs() > 1e-9 && limits[line] > 1e-9).then_some((line, diff))
        }).collect();
        let max_movement = [a.charge.min(b.discharge), a.discharge.min(b.charge)];
        let mut values = vec![[[0.0; CELLS]; TOTAL_LEVELS]; horizon + 1];
        let mut next = [[0.0; POINTS]; TOTAL_LEVELS];
        let mut current = next;
        for t in (0..horizon).rev() {
            let quotes = &ch.market.day_ahead_prices[t];
            let wind = |node| premium.get(t).and_then(|x| x.get(node)).copied().unwrap_or(0.0);
            let law = spread_law(
                [quotes[bi.node], quotes[bj.node]], [wind(bi.node), wind(bj.node)], &ch.market.params,
            );
            let caps = pair_flow_caps(max_movement, &delta, &base[t], limits);
            for q in 1..TOTAL_LEVELS - 1 {
                let total = q as f64 / (TOTAL_LEVELS - 1) as f64 * (a.width + b.width);
                let (lo, hi) = relative_bounds(total, widths);
                let qi = 0.5 * (total + lo + hi);
                let qj = total - qi;
                let balance = 0.5 * (marginal(i, t + 1, bi.soc_min_mwh + qi)
                    + marginal(j, t + 1, bj.soc_min_mwh + qj));
                relative_stage(&mut current[q], &next[q], [a, b], total, caps, &law, balance.max(0.0));
                let step = (hi - lo) / CELLS as f64;
                for k in 0..CELLS {
                    values[t][q][k] = (current[q][k + 1] - current[q][k]) / step;
                }
            }
            (current, next) = (next, current);
        }
        Self { i, j, inventory_width: widths, values, horizon }
    }

    fn marginal(&self, t: usize, qi: f64, qj: f64) -> f64 {
        let total = qi + qj;
        let d = 0.5 * (qi - qj);
        let (lo, hi) = relative_bounds(total, self.inventory_width);
        if hi - lo <= 1e-6 { return 0.0; }
        let pos = ((d - lo) / (hi - lo) * CELLS as f64 - 0.5).clamp(0.0, (CELLS - 1) as f64);
        let p = (pos as usize).min(CELLS - 2);
        let w = pos - p as f64;
        let sum_width: f64 = self.inventory_width.iter().sum();
        let level = (total / sum_width * (TOTAL_LEVELS - 1) as f64).clamp(0.0, (TOTAL_LEVELS - 1) as f64);
        let q = (level as usize).min(TOTAL_LEVELS - 2);
        let f = level - q as f64;
        let table = &self.values[t.min(self.horizon)];
        let slope = |at: usize| table[at][p] * (1.0 - w) + table[at][p + 1] * w;
        slope(q) * (1.0 - f) + slope(q + 1) * f
    }
}

impl PairInventory {
    /// One disjoint set, so each battery gets a single relative opportunity cost.
    /// Sensitivities are already slack-balanced. Premium is indexed [time][node].
    pub(super) fn build(
        ch: &Challenge,
        sensitivities: &[Vec<f64>],
        base: &[Vec<f64>],
        premium: &[Vec<f64>],
        profile: u8,
        marginal: impl Fn(usize, usize, f64) -> f64,
    ) -> Option<Self> {
        let (maximum, congestion, weight, shift_limit, spot_gate) = match profile {
            1 => (12, 0.40, 0.48, 10.0, false),
            2 => (16, 0.50, 0.68, 12.0, true),
            _ => return None,
        };
        let mut candidates = Vec::new();
        let batteries = &ch.batteries;
        let limits = &ch.network.flow_limits;
        let sigma = ch.market.params.volatility;
        for (i, a) in batteries.iter().enumerate() {
            for (j, b) in batteries.iter().enumerate().skip(i + 1) {
                if a.node == b.node { continue; }
                let up = a.power_charge_mw.min(b.power_discharge_mw);
                let down = b.power_charge_mw.min(a.power_discharge_mw);
                if up.min(down) < 1e-6 { continue; }
                let pressure = sensitivities.iter().zip(limits).map(|(row, &limit)| {
                    (row[i] - row[j]).abs() * up.max(down) / limit.max(1e-6)
                }).fold(0.0f64, f64::max);
                if pressure > congestion { continue; }
                let spatial_reward = ch.market.day_ahead_prices.iter().step_by(8).map(|price| {
                    let pi = price[a.node];
                    let pj = price[b.node];
                    let spread = common_spread_sd(pi, pj, sigma);
                    // A strong constant DA spread alone is not a two-way opportunity.
                    spread + 0.2 * (pi - pj).abs().min(2.0 * spread)
                }).sum::<f64>();
                let size = (a.capacity_mwh.min(b.capacity_mwh) / a.capacity_mwh.max(b.capacity_mwh)).sqrt();
                let score = spatial_reward * up.min(down) * size / (1.0 + 3.0 * pressure);
                candidates.push((score, i, j));
            }
        }
        candidates.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
        let mut seen = vec![false; batteries.len()];
        let mut pairs = Vec::new();
        for (_, i, j) in candidates {
            if seen[i] || seen[j] { continue; }
            seen[i] = true;
            seen[j] = true;
            pairs.push(Pair::new(ch, sensitivities, base, premium, i, j, &marginal));
            if pairs.len() == maximum { break; }
        }
        (!pairs.is_empty()).then_some(Self { pairs, weight, shift_limit, spot_gate })
    }

    /// Affine corrections in $/MWh, each pair's corrections sum to zero.
    pub(super) fn shift(
        &self,
        ch: &Challenge,
        state: &State,
        marginal: impl Fn(usize) -> f64,
    ) -> Vec<f64> {
        let mut out = vec![0.0; ch.batteries.len()];
        for pair in &self.pairs {
            let Pair { i, j, inventory_width, .. } = *pair;
            let stock = |k: usize, width: f64| (state.socs[k] - ch.batteries[k].soc_min_mwh).clamp(0.0, width);
            let qi = stock(i, inventory_width[0]);
            let qj = stock(j, inventory_width[1]);
            let (lo, hi) = relative_bounds(qi + qj, inventory_width);
            let active_band = ((hi - lo) / (0.2 * inventory_width[0].min(inventory_width[1]))).clamp(0.0, 1.0);
            let left = marginal(i);
            let right = marginal(j);
            let old = left - right;
            let eligibility = if self.spot_gate {
                let a = &ch.batteries[i];
                let b = &ch.batteries[j];
                let pi = state.rt_prices[a.node];
                let pj = state.rt_prices[b.node];
                let day = &ch.market.day_ahead_prices[state.time_step];
                let surprise = ((pi - pj) - (day[a.node] - day[b.node])).abs();
                let center = 0.5 * (left + right);
                let (buyer, seller, buy, sell) = if pi > pj { (j, i, pj, pi) } else { (i, j, pi, pj) };
                let trade = (-state.action_bounds[buyer].0).min(state.action_bounds[seller].1);
                let gain_buy = center * ch.batteries[buyer].efficiency_charge - buy - KAPPA_TX;
                let gain_sell = sell - KAPPA_TX - center / ch.batteries[seller].efficiency_discharge;
                let opportunity = ((gain_buy.min(gain_sell) + 4.0) / 8.0).clamp(0.0, 1.0);
                opportunity * ((surprise - 2.0) / 8.0).clamp(0.0, 1.0) * (trade / 2.0).clamp(0.0, 1.0)
            } else { 1.0 };
            let planned = pair.marginal(state.time_step + 1, qi, qj);
            let adjustment = (0.5 * self.weight * active_band * eligibility * (planned - old))
                .clamp(-self.shift_limit, self.shift_limit);
            out[i] = adjustment;
            out[j] = -adjustment;
        }
        out
    }
}
}

pub mod hyperparameters {
use serde_json::{Number, Value};

pub fn n(v: u64) -> Value { Value::Number(Number::from(v)) }
pub fn f(v: f64) -> Value { Value::Number(Number::from_f64(v).unwrap()) }
pub fn b(v: bool) -> Value { Value::Bool(v) }

pub fn track_t1_defaults() -> Vec<(&'static str, Value)> {
    vec![
        ("soc_levels", n(101)),
        ("action_grid", n(40)),
        ("asca_iters", n(25)),
        ("ternary_iters", n(25)),
        ("convergence_tol", f(1e-4)),
        ("k_clusters", n(80)),
        ("deflator_iters", n(200)),
        ("lp_refine_sweeps", n(0)),
        ("cg_iters", n(5)),
        ("use_lp", b(true)),
        ("use_sdp", b(true)),
        ("use_cg", b(true)),
        ("network_derating", f(1.00)),
        ("use_analytical_pricing", b(true)),
        ("use_pce_affine_recourse", b(false)),
        ("flow_margin", f(0.001)),
        ("use_cg_lp_combine", b(false)),
    ]
}

pub fn track_t2_defaults() -> Vec<(&'static str, Value)> {
    vec![
        ("soc_levels", n(201)),
        ("action_grid", n(40)),
        ("asca_iters", n(4)),
        ("ternary_iters", n(20)),
        ("deflator_iters", n(50)),
        ("network_derating", f(0.35)),
        ("max_admm_iters", n(10)),
        ("lp_total_pivots", n(15000)),
        ("dw_total_pivot_budget", n(8000)),
        ("lns_lp_pivots_total", n(6000)),
        ("use_lp", b(true)),
        ("use_dw", b(true)),
        ("use_lns", b(true)),
        ("use_kkt", b(true)),
        ("ct_step_eta", f(0.3)),
        ("dp_rho_jump", f(0.015)),
        ("ct_gdd_alpha", f(1.0)),
        ("lmp_threshold", f(0.65)),
        ("anticipate_lmp", b(false)),
        ("lmp_premium_scale", f(1.2)),
        ("use_primal_refine", b(true)),
        ("dw_mu_damping_alpha", f(0.9)),
        ("use_lmp_premiums_kkt", b(true)),
        ("use_ct_adaptive_per_line", b(true)),
        ("use_ptdf_constraint_tracking", b(true)),
        ("use_block_lp", b(false)),
        ("sdp_mode", n(1)),
        ("ct_mc", n(16)),
    ]
}

pub fn track_t3_defaults() -> Vec<(&'static str, Value)> {
    vec![
        ("plan_sweeps", n(4)),
        ("plan_act_levels", n(17)),
        ("plan_soc_levels", n(97)),
        ("lahc_init_alpha_span", f(0.0)),
        ("seed_sel_mode", n(2)),
        ("use_lp_only", b(true)),
        ("dp_soc_levels", n(81)),
        ("dp_action_levels", n(9)),
        ("policy_action_levels", n(65)),
        ("proj_max_iters", n(80)),
        ("grad_outer_iters", n(80)),
        ("grad_ls_iters", n(6)),
        ("bisect_iters", n(30)),
        ("coord_polish_passes", n(0)),
        ("lookahead_horizon", n(24)),
        ("rh_stride", n(3)),
        ("pga_beta_end", f(0.6)),
        ("use_momentum", b(true)),
        ("use_bb_clamps", b(true)),
        ("soc_ref_lambda", f(0.05)),
        ("use_admm_solver", b(false)),
        ("use_cosine_beta", b(true)),
        ("soc_ref_dyn_stride", n(6)),
        ("joint_triplet_top_k", n(15)),
        ("use_rolling_horizon", b(true)),
        ("joint_triplet_budget", n(300)),
        ("use_joint_pair_polish", b(true)),
        ("use_joint_triplet_polish", b(false)),
        ("use_arb_seed", b(true)),
        ("arb_pct", n(75)),
        ("arb_inverse", b(true)),
        ("use_std_arb_third", b(true)),
        ("arb_pct_third", n(0)),
        ("use_da_arb_third", b(true)),
        ("use_rollout_additive", b(true)),
        ("rollout_window", n(12)),
        ("use_rollout_additive_2", b(true)),
        ("rollout_window_2", n(4)),
        ("use_rollout_additive_3", b(true)),
        ("rollout_window_3", n(2)),
        ("use_rollout_additive_4", b(true)),
        ("rollout_window_4", n(1)),
        ("use_basin_hop", b(false)),
        ("basin_hop_scale", f(0.05)),
        ("basin_hop_k", n(4)),
        ("pair_lahc_lh", n(5)),
        ("dp_soc_cap", n(21)),
        ("ct_rounds", n(60)),
        ("ct_replan", n(20)),
        ("ct_replan_rounds", n(40)),
        ("ct_rebuild", n(10)),
        ("blk_w", n(3)),
        ("blk_exp", n(2)),
        ("ct_fit_levels", n(11)),
    ]
}

pub fn track_t4_defaults() -> Vec<(&'static str, Value)> {
    vec![
        ("arb_diversity_inverse", b(true)),
        ("use_arb_diversity_pair", b(true)),
        ("use_arb_diversity_seed", b(true)),
        ("dp_soc_levels", n(81)),
        ("dp_action_levels", n(25)),
        ("policy_action_levels", n(113)),
        ("proj_max_iters", n(80)),
        ("grad_outer_iters", n(120)),
        ("grad_ls_iters", n(6)),
        ("bisect_iters", n(20)),
        ("coord_polish_passes", n(0)),
        ("lookahead_horizon", n(54)),
        ("cwv_lambda", f(0.1)),
        ("ct_step_eta", f(1.75)),
        ("use_dp_seed", b(false)),
        ("use_ptdf_ct", b(true)),
        ("ct_ref_kappa", f(0.0)),
        ("cwv_clusters", n(4)),
        ("use_momentum", b(true)),
        ("lmp_threshold", f(0.75)),
        ("lr_growth_cap", f(1.04)),
        ("use_bb_clamps", b(true)),
        ("use_zero_seed", b(false)),
        ("anticipate_lmp", b(true)),
        ("cwv_agg_levels", n(65)),
        ("use_cosine_beta", b(true)),
        ("use_composite_wv", b(true)),
        ("use_pwl_value_dp", b(false)),
        ("joint_pair_budget", n(1920)),
        ("lmp_premium_scale", f(1.0)),
        ("pwl_max_breakpoints", n(64)),
        ("congestion_grid_alpha", f(0.0)),
        ("use_joint_pair_polish", b(true)),
        ("use_gram_incremental_proj", b(true)),
        ("resync_period", n(16)),
        ("use_bb_step", b(false)),
        ("disagg_order_mode", n(0)),
        ("premium_shape_gamma", f(3.5)),
        ("ct_vq_v", f(100.0)),
        ("bb_decay_factor", f(0.85)),
        ("joint_triplet_top_k", n(30)),
        ("joint_triplet_budget", n(1200)),
    ]
}

pub fn track_t5_defaults() -> Vec<(&'static str, Value)> {
    vec![
        ("use_gram_incremental_proj", b(true)),
        ("dp_soc_levels", n(65)),
        ("dp_action_levels", n(9)),
        ("policy_action_levels", n(65)),
        ("proj_max_iters", n(80)),
        ("premium_shape_gamma", f(5.0)),
        ("grad_outer_iters", n(45)),
        ("grad_ls_iters", n(3)),
        ("bisect_iters", n(30)),
        ("coord_polish_passes", n(0)),
        ("lookahead_horizon", n(24)),
        ("num_seeds", n(3)),
        ("seed_order_mode", n(1)),
        ("extra_seed_mode", n(27)),
        ("pga_pool_claim_pct", n(0)),
        ("pga_dom_prune_pct", n(100)),
        ("cwv_lambda", f(0.7)),
        ("ct_step_eta", f(1.5)),
        ("use_ptdf_ct", b(true)),
        ("ct_gdd_alpha", f(0.0)),
        ("ct_ref_kappa", f(0.0)),
        ("use_momentum", b(true)),
        ("anticipate_lmp", b(false)),
        ("use_cosine_beta", b(false)),
        ("use_composite_wv", b(false)),
        ("joint_pair_budget", n(5500)),
        ("use_joint_pair_polish", b(false)),
        ("proj_relax", f(1.0)),
        ("use_basin_hop", b(false)),
        ("basin_hop_scale", f(0.05)),
        ("basin_hop_k", n(4)),
        ("pair_alpha_interval", b(true)),
        ("pair_alpha_max_passes", n(2)),
        ("joint_pair_early_exit_k", n(2000)),
        ("ct_vq_v", f(100.0)),
        ("use_dp_value_shift", b(true)),
        ("dp_value_curv_coef", f(0.65)),
        ("oco_full_rebuild", b(true)),
        ("blk_head_pct", n(100)),
        ("ct_premium", n(1)),
        ("dp_gh_points", n(7)),
        ("dp_power_scale", f(0.45)),
        ("step_seg_k", n(4)),
        ("step_dual", n(1)),
        ("pre_dp_cheap", b(true)),
        ("pilot_paths", n(2)),
        ("pilot_gamma", f(0.5)),
        ("pilot_soc_levels", n(33)),
        ("pilot_gh", n(5)),
        ("pilot_prem_mode", n(2)),
        ("pilot_prem_win", n(3)),
        ("pilot_avg_mode", n(1)),
        ("pilot_iters", n(2)),
        ("prem_split", f(0.4)),
        ("pilot_prem_scale", f(0.7)),
        ("pilot_seg_k", n(1)),
    ]
}
}

pub mod kernels {
#[inline(always)]
pub fn dot_seq(a: &[f64], b: &[f64]) -> f64 {
    dot_acc(0.0, a, b)
}
#[inline(always)]
pub fn dot_acc(mut acc: f64, a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    let (a, b) = (&a[..n], &b[..n]);
    let m = n - n % 8;
    for (ac, bc) in a[..m].chunks_exact(8).zip(b[..m].chunks_exact(8)) {
        let ac: &[f64; 8] = ac.try_into().unwrap();
        let bc: &[f64; 8] = bc.try_into().unwrap();
        for j in 0..8 { acc += ac[j] * bc[j]; }
    }
    for k in m..n { acc += a[k] * b[k]; }
    acc
}
#[inline(always)]
pub fn axpy_sub(x: &mut [f64], y: &[f64], f: f64) {
    let n = x.len().min(y.len());
    let (x, y) = (&mut x[..n], &y[..n]);
    let m = n - n % 8;
    let (x8, xr) = x.split_at_mut(m);
    for (xc, yc) in x8.chunks_exact_mut(8).zip(y[..m].chunks_exact(8)) {
        let xc: &mut [f64; 8] = xc.try_into().unwrap();
        let yc: &[f64; 8] = yc.try_into().unwrap();
        for j in 0..8 { xc[j] -= f * yc[j]; }
    }
    for (xv, &yv) in xr.iter_mut().zip(&y[m..]) { *xv -= f * yv; }
}
#[inline(always)]
pub fn axpy_add(x: &mut [f64], y: &[f64], w: f64) {
    let n = x.len().min(y.len());
    let (x, y) = (&mut x[..n], &y[..n]);
    let m = n - n % 8;
    let (x8, xr) = x.split_at_mut(m);
    for (xc, yc) in x8.chunks_exact_mut(8).zip(y[..m].chunks_exact(8)) {
        let xc: &mut [f64; 8] = xc.try_into().unwrap();
        let yc: &[f64; 8] = yc.try_into().unwrap();
        for j in 0..8 { xc[j] += w * yc[j]; }
    }
    for (xv, &yv) in xr.iter_mut().zip(&y[m..]) { *xv += w * yv; }
}

#[inline(always)]
pub fn argmin_below(row: &[f64], start: f64) -> Option<usize> {
    let n = row.len();
    let m = n - n % 8;
    let mut best = start;
    let mut ent = usize::MAX;
    let mut j0 = 0;
    while j0 < m {
        let c: &[f64; 8] = row[j0..j0 + 8].try_into().unwrap();
        for q in 0..8 {
            let take = c[q] < best;
            ent = if take { j0 + q } else { ent };
            best = if take { c[q] } else { best };
        }
        j0 += 8;
    }
    for j in m..n {
        let take = row[j] < best;
        ent = if take { j } else { ent };
        best = if take { row[j] } else { best };
    }
    if ent == usize::MAX { None } else { Some(ent) }
}

#[inline(always)]
pub fn dot_skip_small(a: &[f64], b: &[f64], tol: f64) -> f64 {
    let n = a.len().min(b.len());
    let (a, b) = (&a[..n], &b[..n]);
    let m = n - n % 8;
    let mut acc = 0.0f64;
    for (ac, bc) in a[..m].chunks_exact(8).zip(b[..m].chunks_exact(8)) {
        let ac: &[f64; 8] = ac.try_into().unwrap();
        let bc: &[f64; 8] = bc.try_into().unwrap();
        for j in 0..8 {
            let t = ac[j] * bc[j];
            acc = if ac[j].abs() > tol { acc + t } else { acc };
        }
    }
    for k in m..n {
        let t = a[k] * b[k];
        acc = if a[k].abs() > tol { acc + t } else { acc };
    }
    acc
}

#[inline(always)]
pub fn nonzero_blocks(src: &[f64], flags: &mut Vec<bool>) {
    flags.clear();
    let mut it = src.chunks_exact(8);
    for c in &mut it {
        let c: &[f64; 8] = c.try_into().unwrap();
        let mut nz = false;
        for j in 0..8 { nz |= c[j] != 0.0; }
        flags.push(nz);
    }
    let r = it.remainder();
    if !r.is_empty() {
        let mut nz = false;
        for v in r { nz |= *v != 0.0; }
        flags.push(nz);
    }
}

#[inline(always)]
pub fn argmin_below16(row: &[f64], start: f64) -> Option<usize> {
    let n = row.len();
    let mut best = start;
    let mut ent = usize::MAX;
    let mut j0 = 0;
    while j0 + 16 <= n {
        let c: &[f64; 16] = row[j0..j0 + 16].try_into().unwrap();
        for q in 0..16 {
            let take = c[q] < best;
            ent = if take { j0 + q } else { ent };
            best = if take { c[q] } else { best };
        }
        j0 += 16;
    }
    if j0 + 8 <= n {
        let c: &[f64; 8] = row[j0..j0 + 8].try_into().unwrap();
        for q in 0..8 {
            let take = c[q] < best;
            ent = if take { j0 + q } else { ent };
            best = if take { c[q] } else { best };
        }
        j0 += 8;
    }
    for j in j0..n {
        let take = row[j] < best;
        ent = if take { j } else { ent };
        best = if take { row[j] } else { best };
    }
    if ent == usize::MAX { None } else { Some(ent) }
}

#[inline(always)]
pub fn dot_skip_small16(a: &[f64], b: &[f64], tol: f64) -> f64 {
    let n = a.len().min(b.len());
    let (a, b) = (&a[..n], &b[..n]);
    let mut acc = 0.0f64;
    let mut k = 0;
    while k + 16 <= n {
        let ac: &[f64; 16] = a[k..k + 16].try_into().unwrap();
        let bc: &[f64; 16] = b[k..k + 16].try_into().unwrap();
        for j in 0..16 {
            let t = ac[j] * bc[j];
            acc = if ac[j].abs() > tol { acc + t } else { acc };
        }
        k += 16;
    }
    if k + 8 <= n {
        let ac: &[f64; 8] = a[k..k + 8].try_into().unwrap();
        let bc: &[f64; 8] = b[k..k + 8].try_into().unwrap();
        for j in 0..8 {
            let t = ac[j] * bc[j];
            acc = if ac[j].abs() > tol { acc + t } else { acc };
        }
        k += 8;
    }
    let r = n - k;
    if r > 0 {
        let last = n - 1;
        for q in 0..7usize {
            let i = if k + q < last { k + q } else { last };
            let on = q < r;
            let (av, bv) = unsafe { (*a.get_unchecked(i), *b.get_unchecked(i)) };
            let t = av * bv;
            acc = if on & (av.abs() > tol) { acc + t } else { acc };
        }
    }
    acc
}
}

pub mod wide {
macro_rules! masked_tail {
    ($r:expr, |$q:ident, $i:ident, $on:ident| $body:expr) => {{
        let r: usize = $r;
        if r > 0 {
            let last = r - 1;
            for $q in 0..7usize {
                let $i = if $q < last { $q } else { last };
                let $on = $q < r;
                $body
            }
        }
    }};
}

#[inline(always)]
pub fn dot_acc(mut acc: f64, a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    let (a, b) = (&a[..n], &b[..n]);
    let mut ai = a.chunks_exact(16);
    let mut bi = b.chunks_exact(16);
    for (x, y) in (&mut ai).zip(&mut bi) {
        let x: &[f64; 16] = x.try_into().unwrap();
        let y: &[f64; 16] = y.try_into().unwrap();
        for j in 0..16 {
            acc += x[j] * y[j];
        }
    }
    let (mut x, mut y) = (ai.remainder(), bi.remainder());
    if x.len() >= 8 {
        let x8: &[f64; 8] = x[..8].try_into().unwrap();
        let y8: &[f64; 8] = y[..8].try_into().unwrap();
        for j in 0..8 {
            acc += x8[j] * y8[j];
        }
        x = &x[8..];
        y = &y[8..];
    }
    let y = &y[..x.len()];
    masked_tail!(x.len(), |q, i, on| {
        let t = unsafe { *x.get_unchecked(i) * *y.get_unchecked(i) };
        let s = acc + t;
        acc = if on { s } else { acc };
    });
    acc
}

#[inline(always)]
pub fn dot_seq(a: &[f64], b: &[f64]) -> f64 {
    dot_acc(0.0, a, b)
}

#[inline(always)]
pub fn dot_sub(mut acc: f64, a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    let (a, b) = (&a[..n], &b[..n]);
    let mut ai = a.chunks_exact(16);
    let mut bi = b.chunks_exact(16);
    for (x, y) in (&mut ai).zip(&mut bi) {
        let x: &[f64; 16] = x.try_into().unwrap();
        let y: &[f64; 16] = y.try_into().unwrap();
        for j in 0..16 {
            acc -= x[j] * y[j];
        }
    }
    let (mut x, mut y) = (ai.remainder(), bi.remainder());
    if x.len() >= 8 {
        let x8: &[f64; 8] = x[..8].try_into().unwrap();
        let y8: &[f64; 8] = y[..8].try_into().unwrap();
        for j in 0..8 {
            acc -= x8[j] * y8[j];
        }
        x = &x[8..];
        y = &y[8..];
    }
    let y = &y[..x.len()];
    masked_tail!(x.len(), |q, i, on| {
        let t = unsafe { *x.get_unchecked(i) * *y.get_unchecked(i) };
        let s = acc - t;
        acc = if on { s } else { acc };
    });
    acc
}

#[inline(always)]
pub fn axpy<const SUB: bool>(x: &mut [f64], y: &[f64], f: f64) {
    let n = x.len().min(y.len());
    let (x, y) = (&mut x[..n], &y[..n]);
    let mut xi = x.chunks_exact_mut(16);
    let mut yi = y.chunks_exact(16);
    for (xc, yc) in (&mut xi).zip(&mut yi) {
        let xc: &mut [f64; 16] = xc.try_into().unwrap();
        let yc: &[f64; 16] = yc.try_into().unwrap();
        for j in 0..16 {
            xc[j] = if SUB { xc[j] - f * yc[j] } else { xc[j] + f * yc[j] };
        }
    }
    let mut xr = xi.into_remainder();
    let mut yr = yi.remainder();
    if xr.len() >= 8 {
        let (x8, xrest) = xr.split_at_mut(8);
        let x8: &mut [f64; 8] = x8.try_into().unwrap();
        let y8: &[f64; 8] = yr[..8].try_into().unwrap();
        for j in 0..8 {
            x8[j] = if SUB { x8[j] - f * y8[j] } else { x8[j] + f * y8[j] };
        }
        xr = xrest;
        yr = &yr[8..];
    }
    let yr = &yr[..xr.len()];
    masked_tail!(xr.len(), |q, i, on| unsafe {
        let v = *xr.get_unchecked(i);
        let yv = *yr.get_unchecked(i);
        let nv = if SUB { v - f * yv } else { v + f * yv };
        *xr.get_unchecked_mut(i) = if on { nv } else { v };
    });
}

#[inline(always)]
pub fn scale(x: &mut [f64], s: f64) {
    let mut xi = x.chunks_exact_mut(16);
    for xc in &mut xi {
        let xc: &mut [f64; 16] = xc.try_into().unwrap();
        for j in 0..16 {
            xc[j] *= s;
        }
    }
    let mut xr = xi.into_remainder();
    if xr.len() >= 8 {
        let (x8, xrest) = xr.split_at_mut(8);
        let x8: &mut [f64; 8] = x8.try_into().unwrap();
        for j in 0..8 {
            x8[j] *= s;
        }
        xr = xrest;
    }
    masked_tail!(xr.len(), |q, i, on| unsafe {
        let v = *xr.get_unchecked(i);
        let nv = v * s;
        *xr.get_unchecked_mut(i) = if on { nv } else { v };
    });
}

#[inline(always)]
pub unsafe fn dot4(r: [*const f64; 4], b: &[f64]) -> [f64; 4] {
    let n = b.len();
    let mut acc = [0.0f64; 4];
    let m8 = n - n % 8;
    let mut k = 0;
    while k < m8 {
        let bc: &[f64; 8] = b.get_unchecked(k..k + 8).try_into().unwrap();
        for t in 0..4 {
            let row = r[t].add(k);
            let mut a = acc[t];
            for j in 0..8 {
                a += *row.add(j) * bc[j];
            }
            acc[t] = a;
        }
        k += 8;
    }
    let rem = n - m8;
    if rem > 0 {
        let last = rem - 1;
        for q in 0..7usize {
            let i = m8 + if q < last { q } else { last };
            let on = q < rem;
            let bv = *b.get_unchecked(i);
            for t in 0..4 {
                let v = *r[t].add(i) * bv;
                let s = acc[t] + v;
                acc[t] = if on { s } else { acc[t] };
            }
        }
    }
    acc
}

#[inline(always)]
pub unsafe fn axpy4_sub(r: [*mut f64; 4], y: &[f64], f: [f64; 4]) {
    let n = y.len();
    let m8 = n - n % 8;
    let mut k = 0;
    while k < m8 {
        let yc: &[f64; 8] = y.get_unchecked(k..k + 8).try_into().unwrap();
        for t in 0..4 {
            let row = r[t].add(k);
            for j in 0..8 {
                *row.add(j) -= f[t] * yc[j];
            }
        }
        k += 8;
    }
    let rem = n - m8;
    if rem > 0 {
        let last = rem - 1;
        for q in 0..7usize {
            let i = m8 + if q < last { q } else { last };
            let on = q < rem;
            let yv = *y.get_unchecked(i);
            for t in 0..4 {
                let p = r[t].add(i);
                let v = *p;
                let nv = v - f[t] * yv;
                *p = if on { nv } else { v };
            }
        }
    }
}

#[inline(always)]
pub unsafe fn acc4(out: &mut [f64], r: [*const f64; 4], w: [f64; 4]) {
    let n = out.len();
    let m8 = n - n % 8;
    let mut k = 0;
    while k < m8 {
        let oc: &mut [f64; 8] = out.get_unchecked_mut(k..k + 8).try_into().unwrap();
        for j in 0..8 {
            let mut v = oc[j];
            for t in 0..4 {
                v += w[t] * *r[t].add(k + j);
            }
            oc[j] = v;
        }
        k += 8;
    }
    let rem = n - m8;
    if rem > 0 {
        let last = rem - 1;
        for q in 0..7usize {
            let i = m8 + if q < last { q } else { last };
            let on = q < rem;
            let v0 = *out.get_unchecked(i);
            let mut v = v0;
            for t in 0..4 {
                v += w[t] * *r[t].add(i);
            }
            *out.get_unchecked_mut(i) = if on { v } else { v0 };
        }
    }
}

#[inline(always)]
pub fn acc_rows(out: &mut [f64], mat: &[f64], stride: usize, rows: &[usize], w: &[f64]) {
    let n = out.len();
    let mut p = 0;
    while p + 4 <= rows.len() {
        let ix = [rows[p], rows[p + 1], rows[p + 2], rows[p + 3]];
        let mx = ix[0].max(ix[1]).max(ix[2].max(ix[3]));
        assert!(mx * stride + n <= mat.len());
        let ptr = mat.as_ptr();
        unsafe {
            acc4(
                out,
                [ptr.add(ix[0] * stride), ptr.add(ix[1] * stride), ptr.add(ix[2] * stride), ptr.add(ix[3] * stride)],
                [w[p], w[p + 1], w[p + 2], w[p + 3]],
            );
        }
        p += 4;
    }
    while p < rows.len() {
        let i = rows[p];
        axpy::<false>(out, &mat[i * stride..i * stride + n], w[p]);
        p += 1;
    }
}

#[inline(always)]
pub fn mat_dots(mat: &[f64], stride: usize, b: &[f64], out: &mut [f64]) {
    let rows = out.len();
    let len = b.len();
    if rows == 0 {
        return;
    }
    assert!((rows - 1) * stride + len <= mat.len());
    let ptr = mat.as_ptr();
    let mut i = 0;
    while i + 4 <= rows {
        let a = unsafe {
            dot4([ptr.add(i * stride), ptr.add((i + 1) * stride), ptr.add((i + 2) * stride), ptr.add((i + 3) * stride)], b)
        };
        out[i..i + 4].copy_from_slice(&a);
        i += 4;
    }
    while i < rows {
        out[i] = dot_seq(&mat[i * stride..i * stride + len], b);
        i += 1;
    }
}

#[inline(always)]
pub fn nonzeros(v: &[f64], idx: &mut Vec<usize>, val: &mut Vec<f64>) -> usize {
    let n = v.len();
    idx.clear();
    val.clear();
    idx.resize(n + 8, 0);
    val.resize(n + 8, 0.0);
    let (ip, vp) = (idx.as_mut_ptr(), val.as_mut_ptr());
    let mut kc = 0usize;
    let m8 = n - n % 8;
    let mut i = 0;
    unsafe {
        while i < m8 {
            for q in 0..8 {
                let w = *v.get_unchecked(i + q);
                *ip.add(kc) = i + q;
                *vp.add(kc) = w;
                kc += (w != 0.0) as usize;
            }
            i += 8;
        }
        let rem = n - m8;
        if rem > 0 {
            let last = rem - 1;
            for q in 0..7usize {
                let ii = m8 + if q < last { q } else { last };
                let w = *v.get_unchecked(ii);
                *ip.add(kc) = ii;
                *vp.add(kc) = w;
                kc += ((q < rem) & (w != 0.0)) as usize;
            }
        }
    }
    idx.truncate(kc);
    val.truncate(kc);
    kc
}

#[inline(always)]
pub fn scale_into(out: &mut [f64], src: &[f64], s: f64) {
    let n = out.len().min(src.len());
    let (out, src) = (&mut out[..n], &src[..n]);
    let mut oi = out.chunks_exact_mut(16);
    let mut si = src.chunks_exact(16);
    for (oc, sc) in (&mut oi).zip(&mut si) {
        let oc: &mut [f64; 16] = oc.try_into().unwrap();
        let sc: &[f64; 16] = sc.try_into().unwrap();
        for j in 0..16 {
            oc[j] = s * sc[j];
        }
    }
    for (o, &v) in oi.into_remainder().iter_mut().zip(si.remainder()) {
        *o = s * v;
    }
}

#[inline(always)]
pub fn scatter_add(u: &mut [f64], idx: &[usize], w: &[f64], x: &[f64]) {
    let n = idx.len().min(w.len()).min(x.len());
    if u.is_empty() || n == 0 {
        return;
    }
    let last = u.len() - 1;
    let (idx, w, x) = (&idx[..n], &w[..n], &x[..n]);
    let m8 = n - n % 8;
    let mut j = 0;
    unsafe {
        while j < m8 {
            for q in 0..8 {
                let k = (*idx.get_unchecked(j + q)).min(last);
                *u.get_unchecked_mut(k) += *w.get_unchecked(j + q) * *x.get_unchecked(j + q);
            }
            j += 8;
        }
        while j < n {
            let k = (*idx.get_unchecked(j)).min(last);
            *u.get_unchecked_mut(k) += *w.get_unchecked(j) * *x.get_unchecked(j);
            j += 1;
        }
    }
}

#[inline(always)]
pub fn sum_acc(mut acc: f64, a: &[f64]) -> f64 {
    let mut ai = a.chunks_exact(16);
    for x in &mut ai {
        let x: &[f64; 16] = x.try_into().unwrap();
        for j in 0..16 {
            acc += x[j];
        }
    }
    let mut x = ai.remainder();
    if x.len() >= 8 {
        let x8: &[f64; 8] = x[..8].try_into().unwrap();
        for j in 0..8 {
            acc += x8[j];
        }
        x = &x[8..];
    }
    masked_tail!(x.len(), |q, i, on| {
        let s = acc + unsafe { *x.get_unchecked(i) };
        acc = if on { s } else { acc };
    });
    acc
}

#[inline(always)]
pub fn relax_multi(best: &mut [f64], prices: &[f64], acts: &[(f64, f64, f64)]) {
    let n = best.len().min(prices.len());
    let (best, prices) = (&mut best[..n], &prices[..n]);
    let m8 = n - n % 8;
    let rem = n - m8;
    let last = if rem > 0 { rem - 1 } else { 0 };
    for g in acts.chunks_exact(4) {
        let g: &[(f64, f64, f64); 4] = g.try_into().unwrap();
        let mut k = 0;
        while k < m8 {
            let bc: &mut [f64; 8] = unsafe { best.get_unchecked_mut(k..k + 8) }.try_into().unwrap();
            let pc: &[f64; 8] = unsafe { prices.get_unchecked(k..k + 8) }.try_into().unwrap();
            for a in 0..4 {
                let (rev, cost, cont) = g[a];
                for j in 0..8 {
                    let val = rev * pc[j] - cost + cont;
                    let b = bc[j];
                    bc[j] = if val > b { val } else { b };
                }
            }
            k += 8;
        }
        if rem > 0 && n >= 8 {
            let bc: &mut [f64; 8] = unsafe { best.get_unchecked_mut(n - 8..n) }.try_into().unwrap();
            let pc: &[f64; 8] = unsafe { prices.get_unchecked(n - 8..n) }.try_into().unwrap();
            for a in 0..4 {
                let (rev, cost, cont) = g[a];
                for j in 0..8 {
                    let val = rev * pc[j] - cost + cont;
                    let b = bc[j];
                    bc[j] = if val > b { val } else { b };
                }
            }
        } else if rem > 0 {
            unsafe {
                for q in 0..7usize {
                    let i = m8 + if q < last { q } else { last };
                    let on = q < rem;
                    let p = *prices.get_unchecked(i);
                    let b0 = *best.get_unchecked(i);
                    let mut b = b0;
                    for a in 0..4 {
                        let (rev, cost, cont) = g[a];
                        let val = rev * p - cost + cont;
                        b = if val > b { val } else { b };
                    }
                    *best.get_unchecked_mut(i) = if on { b } else { b0 };
                }
            }
        }
    }
}

#[inline(always)]
pub fn rows_sub(t: &mut [f64], stride: usize, rows: &[usize], fs: &[f64], prow: &[f64]) {
    let len = prow.len();
    let mut p = 0;
    let base = t.as_mut_ptr();
    let tl = t.len();
    while p + 4 <= rows.len() {
        let ix = [rows[p], rows[p + 1], rows[p + 2], rows[p + 3]];
        let mx = ix[0].max(ix[1]).max(ix[2].max(ix[3]));
        assert!(mx * stride + len <= tl);
        unsafe {
            axpy4_sub(
                [base.add(ix[0] * stride), base.add(ix[1] * stride), base.add(ix[2] * stride), base.add(ix[3] * stride)],
                prow,
                [fs[p], fs[p + 1], fs[p + 2], fs[p + 3]],
            );
        }
        p += 4;
    }
    while p < rows.len() {
        let i = rows[p];
        axpy::<true>(&mut t[i * stride..i * stride + len], prow, fs[p]);
        p += 1;
    }
}

#[inline(always)]
pub fn gather<const W: bool>(out: &mut [f64], src: &[f64], idx: &[usize], w: &[f64]) {
    let n = out.len();
    if n == 0 {
        return;
    }
    assert!(!src.is_empty() && idx.len() >= n && (!W || w.len() >= n));
    let last = src.len() - 1;
    let m8 = n - n % 8;
    let mut j = 0;
    unsafe {
        while j < m8 {
            for q in 0..8 {
                let v = *src.get_unchecked((*idx.get_unchecked(j + q)).min(last));
                *out.get_unchecked_mut(j + q) = if W { *w.get_unchecked(j + q) * v } else { v };
            }
            j += 8;
        }
        while j < n {
            let v = *src.get_unchecked((*idx.get_unchecked(j)).min(last));
            *out.get_unchecked_mut(j) = if W { *w.get_unchecked(j) * v } else { v };
            j += 1;
        }
    }
}

#[inline(always)]
pub fn sel(c: bool, a: f64, b: f64) -> f64 {
    let m = (c as u64).wrapping_neg();
    f64::from_bits((a.to_bits() & m) | (b.to_bits() & !m))
}
}
