mod planner1;
mod planner2;
// The planner module is defined below together with its dispatch code.
pub mod track1;
pub mod track2;
pub mod track3;
pub mod track4;
pub mod track5;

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

    // Keep the v2.1 routes available for legacy profiles.
    if challenge.num_batteries <= 30 && !user_hp.as_ref().is_some_and(|hp| hp.contains_key("a060_search")) {
        let mut profile = user_hp.clone().unwrap_or_default();
        let (variant, planner): (u64, fn(&Challenge, &dyn Fn(&Solution) -> Result<()>, &Option<Map<String,Value>>) -> Result<()>) =
            if challenge.num_batteries <= 15 {
                (1, planner1::solve_challenge)
            } else {
                (2, planner2::solve_challenge)
            };
        profile.entry("variant").or_insert(Value::from(variant));
        return planner(challenge, save_solution, &Some(profile));
    }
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
        "r64_student": 2,
        "r65_roll": 2,
        "r67_flow": 3,
        "r69_node": 1,
        "r66_bellman": 3,
        "r72_sparse_projection": 1,
        "r71_lp": 3,
        "r72_horizon": 1,
        "r73_cadence": 27,
        "r74_pair_prefix": 32,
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
        "coupled_dispatch114": 1,
        "r75_live_grid": 13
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
        "dp_soc_levels": 21,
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
        "search_pilot_polish": 1,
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
                    Some(13)=>return storage_planner::solve_mode(challenge, save_solution, mode as usize, 13),
                    Some(21)=>return storage_planner::solve_mode(challenge, save_solution, mode as usize, 21),
                    _=>{}
                }
            }
            if track == "t4" && track_search(track)?.and_then(|cfg| cfg.get("r73_grid")).and_then(Value::as_u64) == Some(13) {
                return storage_planner::solve_mode(challenge, save_solution, mode as usize, 13);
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
        n => Err(anyhow!("energy_talos_v2_2: unsupported num_batteries={}", n)),
    }
}

pub fn help() {
    println!("energy_talos_v2_2: use {{}} to load the frozen five-track profile.");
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

pub(super) fn t3_grid(ch:&Challenge)->bool {
    ch.num_steps==192 && ch.network.num_nodes==80
        && ch.network.flow_limits.len()==120 && ch.batteries.len()<=40
}

mod transport {
use tig_challenges::energy_arbitrage::Challenge;

pub const K:usize=8;
pub struct Windows{steps:usize,slots:Vec<usize>,values:Vec<[f64;K]>}

// Scan each flow column once. Only a prefix of the descending impacts
// can bind at a given directional slack.
fn t3_reach(ch:&Challenge,flows:&[Vec<f64>],nodes:&[usize])->Vec<[f64;2]> {
    let h=ch.num_steps;
    let net=&ch.network;
    let mut reach=vec![[1.0_f64;2];nodes.len()*h];
    let mut impacts=Vec::with_capacity(nodes.len());
    let mut events=Vec::with_capacity(2*h);
    for (line,(row,&limit)) in net.ptdf.iter().zip(&net.flow_limits).enumerate(){
        if limit<=1e-9 {continue;}
        impacts.clear();
        let slack_bus=row[net.slack_bus];
        let mut peak=0.0_f64;
        for (i,&node) in nodes.iter().enumerate(){
            let impact=25.*(row[node]-slack_bus);
            let a=impact.abs();
            if a<1e-9 {continue;}
            peak=peak.max(a);
            impacts.push((a,i*h,usize::from(impact>0.)));
        }
        if impacts.is_empty(){continue;}
        events.clear();
        for (t,flow) in flows[..h].iter().enumerate(){
            let base=flow[line];
            let up=limit-base;
            let down=limit+base;
            if up<peak {events.push((up,t,0usize));}
            if down<peak {events.push((down,t,1usize));}
        }
        if events.is_empty(){continue;}
        impacts.sort_unstable_by(|a,b|b.0.total_cmp(&a.0));
        for &(slack,t,dir) in &events {
            for &(a,offset,up_side) in &impacts {
                if a<=slack {break;}
                let cap=&mut reach[offset+t][up_side^dir];
                if slack<=0. {
                    *cap=0.;
                } else if slack<=*cap*a {
                    // Equality to the rounded product still needs division.
                    *cap=(*cap).min(slack/a);
                }
            }
        }
    }
    reach
}

impl Windows{
    pub fn new(ch:&Challenge,flows:&[Vec<f64>])->Self{
        let h=ch.num_steps;
        let mut slots=vec![usize::MAX;ch.network.num_nodes];
        let mut nodes=Vec::new();
        for b in &ch.batteries {
            if slots[b.node]==usize::MAX{slots[b.node]=nodes.len();nodes.push(b.node);}
        }
        let mut values=vec![[0.;K];nodes.len()*h];
        let fast=super::t3_grid(ch).then(||t3_reach(ch,flows,&nodes));
        for (i,&node) in nodes.iter().enumerate(){
            let mut local;
            let reach=if let Some(all)=&fast {
                &all[i*h..(i+1)*h]
            } else {
                local=vec![[1.0_f64;2];h];
                for (line,(row,&limit)) in ch.network.ptdf.iter().zip(&ch.network.flow_limits).enumerate(){
                    let impact=25.*(row[node]-row[ch.network.slack_bus]);
                    if impact.abs()<1e-9 || limit<=1e-9 {continue;}
                    for (time,cap) in local.iter_mut().enumerate(){
                        let base=flows[time][line];
                        let up=((limit-base)/impact.abs()).clamp(0.,1.);
                        let down=((limit+base)/impact.abs()).clamp(0.,1.);
                        let (buy,sell)=if impact>0.{(down,up)}else{(up,down)};
                        cap[0]=cap[0].min(buy);cap[1]=cap[1].min(sell);
                    }
                }
                local.as_slice()
            };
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
        let mut prices=if t3_grid(ch){vec![0.;h]}else{Vec::new()};
        for b in &ch.batteries {
            let eta=(b.efficiency_charge*b.efficiency_discharge-0.85)*5.;
            let power=(b.power_charge_mw+b.power_discharge_mw)/(2.*b.capacity_mwh);
            let exposure=ch.network.ptdf.iter().zip(&ch.network.flow_limits).map(|(row,l)|row[b.node].abs()*b.power_discharge_mw/l.max(1e-6)).fold(0.0,f64::max).min(2.);
            for (p,row) in prices.iter_mut().zip(ch.market.day_ahead_prices.iter()){
                *p=row[b.node];
            }
            for t in 0..h {
                let da=ch.market.day_ahead_prices[t][b.node];let level=(da-50.)/50.;
                let n=(h-t-1).min(48);let mut sum=0.;let mut mean4=da;let mut mean48=da;
                let (mut lo,mut hi)=(da,da);
                if !prices.is_empty() && n>=4 {
                    let window=&prices[t+1..t+1+n];
                    // Keep each forward sum in its original addition order.
                    for &p in &window[..4]{sum+=p;}
                    mean4=sum/4.;
                    for &p in &window[4..]{sum+=p;}
                    mean48=sum/n as f64;
                    for &p in &window[..n.min(16)]{lo=lo.min(p);hi=hi.max(p);}
                } else {
                    for j in 1..=n{
                        let price=ch.market.day_ahead_prices[t+j][b.node];sum+=price;
                        if j<=16 {lo=lo.min(price);hi=hi.max(price);}
                        if j==4.min(n){mean4=sum/j as f64;}if j==n{mean48=sum/j as f64;}
                    }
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
use super::SliceOrder;

// On descending continuation slopes, each one-sided gain is a weighted hinge
// against price thresholds. The active prefix only grows as its price changes.
fn scan_hinges<const S: usize>(
    slopes: &[f64], points: &mut [(f64, f64, f64)],
    buy: &mut [f64; S], sell: &mut [f64; S],
) {
    points.unstable_order_by(|a, b| a.0.total_cmp(&b.0));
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
use super::SliceOrder;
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
        candidates.unstable_order_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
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

mod storage_planner {
use super::{descending_order, ratio_order, SliceOrder};
// Storage planning on a caller-selected state-of-charge grid (13, 21 or 25 points).
const MAX_GRID_POINTS: usize = 25;

use super::node_fleet::category as track_size;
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
// Pareto jump discretised by conditional means over these U-quantile bins.
const JUMP_BINS: [f64; 4] = [0.0, 0.9, 0.99, 1.0];


thread_local! { static MODE: std::cell::Cell<usize> = const { std::cell::Cell::new(0) }; }

pub fn solve_mode(challenge: &Challenge, save_solution: &dyn Fn(&Solution) -> Result<()>, mode: usize, grid_points: usize) -> Result<()> {
    MODE.with(|m| m.set(mode));
    // Per-instance caches start empty, so results do not depend on run order.
    reset_caches();
    if super::expert_value::blend() > 1.0 {
        let network = Net::new(challenge, grid_points);
        let values = vec![0.0; (challenge.num_steps + 1) * challenge.num_batteries * grid_points];
        let solution = challenge.grid_optimize(&|ch, st| decide(ch, st, &values, &network, None))?;
        return save_solution(&solution);
    }
    let area=super::AREA.with(|v|v.get());
    if area!=0{return save_solution(&area_control(challenge, area, grid_points)?);}
    let group = super::NODE_FLEET.with(|v| v.get());
    if let Some(fleet) = super::node_fleet::NodeFleet::new(challenge,group) {
        let planner = Planner::new(&fleet.compact, grid_points);
        let solution = fleet.run(challenge, &|c,s| planner.act(c,s))?;
        return save_solution(&solution);
    }
    let planner = Planner::new(challenge, grid_points);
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
    shadow: std::cell::RefCell<Vec<f64>>,
    rolling_soc: std::cell::RefCell<Option<RollingSoc>>,
    observed_shadow_bias: std::cell::RefCell<Vec<f64>>,
    live_plan: Option<LiveTablePlan>,
}

struct RollingSoc {
    start: usize,
    forecast: Vec<f64>,
}

impl RollingSoc {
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
        Self::new(ch, MAX_GRID_POINTS)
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
    fn new(ch: &Challenge, grid_points: usize) -> Self {
        K_COARSE.with(|c| c.set(Some(INTERMEDIATE_K)));
        let net = Net::new(ch, grid_points);
        let values = compile_tables_shift(ch, &[], &net);
        K_COARSE.with(|c| c.set(None));
        Planner {
            live_plan: (grid_points == 13).then(|| LiveTablePlan::new(ch, &net)),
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
        let active_profile = if track_size(ch) == 40 { super::active_pilot_mode() } else { 0 };
        let physics=super::physics_mode();
        let student=if physics == 0 {super::student_mode()} else {0};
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
                let phases=super::PILOT_PHASE.with(|v|v.get());
                if phases>0 {
                    staggered_prices94(ch,state,&tk,&self.net,&mut hints,&pi,active_profile,phases)
                }else{
                let second_prefix = super::SECOND_PILOT_SPAN.with(|v| v.get());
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
        if DECISION_HINTS_ON { DECISION_HINTS.with(|d| *d.borrow_mut() = hints); }
        if FLEET_CORRECTION > 0.0 { AGG.with(|a| *a.borrow_mut() = Some(aggregate_table(self.net.grid_points, ch, &pi, &self.net.base_flow))); }
        let refined = compile_planned_window(
            ch, &pi, &self.net, 0, ch.num_steps, vec![0.0; self.values.len()],
            None, self.live_plan.as_ref(),
        );
        let pair_profile = super::pair_inventory_mode();
        if pair_profile > 0 && (31..=80).contains(&track_size(ch)) {
            let sensitivities = self.net.pm.chunks_exact(m).map(|row| row.to_vec()).collect::<Vec<_>>();
            let marginal = |i: usize, t: usize, soc: f64| {
                let b = &ch.batteries[i];
                let width = 0.02 * b.capacity_mwh;
                let lo = (soc - width).max(b.soc_min_mwh);
                let hi = (soc + width).min(b.soc_max_mwh);
                let value = |s| interpolate(self.net.grid_points, &refined, i, t, s, b.capacity_mwh, ch.num_steps);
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
        let cadence = super::REPLAN_CADENCE.with(|v| v.get());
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
            let mut hints = DECISION_HINTS.with(|c| c.take());
            let mut forecast = Vec::new();
            let mut line_response = Vec::new();
            let conditional_lines = rolling && mode & CONDITIONAL_LINE_SHADOW != 0;
            let full_end = if short_replan { (t + 14).min(h) } else { forecast_end(mode,t,h) };
            let truncated = if !short_replan && rolling && (31..=80).contains(&track_size(ch)) {
                roll_cap(super::rolling_student_mode(), track_size(ch))
                    .filter(|&(k, _)| t + k < full_end && (!adaptive || k >= interval))
            } else { None };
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
                if short_replan { Some(full_end) } else { truncated.map(|(k, _)| t + k) },
            );
            let cleared = truncated.map_or(full_end, |(k, _)| t + k);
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
            if rolling && super::rolling_bellman_mode() == 1 {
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
                if !sparse && !approximate_tail && bias == 0.0 {
                    for (old, &forecast) in old[t..shadow_end].iter_mut().zip(&new[t..shadow_end]) {
                        *old += weight * (forecast - *old);
                    }
                    changed_ends.push(shadow_end);
                    continue;
                }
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
                for (battery, new) in line_response.chunks_exact(h).enumerate() {
                    let row = &mut response[battery * h..(battery + 1) * h];
                    if !approximate_tail && response_end >= t + 2 {
                        let last = response_end - 1;
                        let first_value = 0.50 * new[t] + 0.25 * (new[t] + new[t + 1]);
                        row[t] += weight * (first_value - row[t]);
                        for (dst, window) in row[t + 1..last].iter_mut().zip(new[t..response_end].windows(3)) {
                            let local = 0.50 * window[1] + 0.25 * (window[0] + window[2]);
                            *dst += weight * (local - *dst);
                        }
                        let right = response_end.min(response_end.max(cleared) - 1);
                        let last_value = 0.50 * new[last] + 0.25 * (new[last - 1] + new[right]);
                        row[last] += weight * (last_value - row[last]);
                        changed_ends[battery] = changed_ends[battery].max(response_end);
                        continue;
                    }
                    for i in t..response_end {
                        let left = i.saturating_sub(1).max(t);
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
                    compile_planned_window(ch, &prior, &self.net, t, exact_end, previous, None, self.live_plan.as_ref())
                } else {
                    compile_planned_window(ch, &prior, &self.net, t, end, previous, sparse.then_some(&changed_ends), self.live_plan.as_ref())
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

fn value_idx(grid_points: usize, bi: usize, t: usize, si: usize, horizon: usize) -> usize {
    (bi * (horizon + 1) + t) * grid_points + si
}

#[inline]
fn interpolate(grid_points: usize, values: &[f64], bi: usize, t: usize, soc: f64, capacity: f64, horizon: usize) -> f64 {
    let low = capacity * 0.10;
    let high = capacity * 0.90;
    let w = ((soc.clamp(low, high) - low) / (high - low) * (grid_points - 1) as f64)
        .clamp(0.0, (grid_points - 1) as f64);
    let j = (w as usize).min(grid_points - 2);
    let z = w - j as f64;
    let at = value_idx(grid_points, bi, t, j, horizon);
    let left = values[at];
    let right = values[at + 1];
    left * (1.0 - z) + right * z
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
fn aggregate_table(grid_points: usize, ch: &Challenge, pi: &[f64], base_flows: &[Vec<f64>]) -> (Vec<f64>, f64, f64) {
    let h = ch.num_steps;
    let m = ch.batteries.len();
    let bats = &ch.batteries;
    let cap: f64 = bats.iter().map(|b| b.capacity_mwh).sum();
    let lo: f64 = bats.iter().map(|b| b.soc_min_mwh).sum();
    let hi: f64 = bats.iter().map(|b| b.soc_max_mwh).sum();
    let ec = bats.iter().map(|b| b.efficiency_charge * b.capacity_mwh).sum::<f64>() / cap;
    let ed = bats.iter().map(|b| b.efficiency_discharge * b.capacity_mwh).sum::<f64>() / cap;
    let scen = price_scenarios(ch);
    let mut v = vec![0.0; (h + 1) * grid_points];
    let grid = |si: usize| lo + (hi - lo) * si as f64 / (grid_points - 1) as f64;
    if SALVAGE > 0.0 && track_size(ch) >= SALVAGE_MIN_FLEET {
        let w0 = h.saturating_sub(SALVAGE_STEPS);
        let tail = (w0..h).map(|t| bats.iter().map(|b| ch.market.day_ahead_prices[t][b.node] * b.capacity_mwh).sum::<f64>() / cap).sum::<f64>() / (h - w0).max(1) as f64;
        for si in 0..grid_points { v[h * grid_points + si] = SALVAGE * tail * (grid(si) - lo); }
    }
    let cell = |x: f64| {
        let w = ((x.clamp(lo, hi) - lo) / (hi - lo) * (grid_points - 1) as f64).clamp(0.0, (grid_points - 1) as f64);
        let j = (w as usize).min(grid_points - 2);
        (j, w - j as f64)
    };
    // Largest fleet net discharge / charge the lines carry, every MOVE_EVERY steps
    // (exogenous flows change slowly), held in between.
    let mut moves = vec![(0.0, 0.0); h];
    let boxes = (grid_points == 13).then(|| {
        (fleet_move_bounds(ch, 1.0), fleet_move_bounds(ch, -1.0))
    });
    for t in (0..h).step_by(MOVE_EVERY) {
        let base = &base_flows[t];
        let movement = if let Some((dis, chg)) = &boxes {
            (fleet_move_screened(ch, base, 1.0, dis), fleet_move_screened(ch, base, -1.0, chg))
        } else {
            (fleet_max_move(ch, base, 1.0), fleet_max_move(ch, base, -1.0))
        };
        moves[t..(t + MOVE_EVERY).min(h)].fill(movement);
    }
    // The physical transitions are constant throughout each movement block.
    let kk = k_eff(track_size(ch));
    let mut transitions = vec![[(0.0, 0.0, 0usize, 0.0); K]; grid_points];
    let mut counts = vec![0usize; grid_points];
    let weights: [f64; 8] = std::array::from_fn(|k| scen.get(k).map_or(0.0, |s| s.1));
    for t in (0..h).rev() {
        if t + 1 == h || (t + 1) % MOVE_EVERY == 0 {
            let (pd, pc) = moves[t];
            counts.fill(0);
            for k in 0..kk {
                let a = action_at(k, pc, pd, kk);
                let cost = pnl(a, 0.0, cap);
                for si in 0..grid_points {
                    let s2 = next_soc(grid(si), a, ec, ed);
                    if s2 < lo - 1e-9 || s2 > hi + 1e-9 { continue; }
                    let (j, z) = cell(s2);
                    transitions[si][counts[si]] = (a, cost, j, z);
                    counts[si] += 1;
                }
            }
        }
        let mut da = 0.0;
        for (i, b) in bats.iter().enumerate() {
            let shift = if pi.is_empty() { 0.0 } else { pi[i * h + t] / DT };
            da += (ch.market.day_ahead_prices[t][b.node] - shift) * b.capacity_mwh;
        }
        da /= cap;
        let _ = m;
        let mut prices = [0.0; 8];
        for (dst, &(mult, _)) in prices.iter_mut().zip(&scen) { *dst = da * mult; }
        let (past, future) = v.split_at_mut((t + 1) * grid_points);
        let dst = &mut past[t * grid_points..];
        let src = &future[..grid_points];
        for si in 0..grid_points {
            dst[si] = bellman_eight::<true>(src, &transitions[si][..counts[si]], &prices, &weights);
        }
    }
    (v, lo, hi)
}

/// Max of sum_i u_i (dir = +1, discharge) or of -sum_i u_i (dir = -1, charge) over
/// power bounds and line limits, by constraint generation on the bounded tableau.
fn fleet_max_move(ch: &Challenge, base: &[f64], dir: f64) -> f64 {
    fleet_move_screened(ch, base, dir, &[])
}

// Exact directional extrema over the power box, accumulated in battery order.
// The third component is the flow at the all-upper-bound point.
fn fleet_move_bounds(ch: &Challenge, dir: f64) -> Vec<[f64; 3]> {
    ch.network.ptdf.iter().take(ch.network.flow_limits.len()).map(|row| {
        let mut bounds = [0.0; 3];
        for b in &ch.batteries {
            let power = if dir > 0.0 { b.power_discharge_mw } else { b.power_charge_mw };
            let term = (dir * row[b.node]) * power;
            bounds[0] += term.min(0.0);
            bounds[1] += term.max(0.0);
            bounds[2] += term;
        }
        bounds
    }).collect()
}

fn fleet_move_screened(ch: &Challenge, base: &[f64], dir: f64, bounds: &[[f64; 3]]) -> f64 {
    let m = ch.batteries.len();
    let limits = &ch.network.flow_limits;
    if base.iter().zip(limits).any(|(f, l)| f.abs() > l - 1e-7) { return 0.0; }
    let ub: Vec<f64> = ch.batteries.iter().map(|b| if dir > 0.0 { b.power_discharge_mw } else { b.power_charge_mw }).collect();
    let mut lp = Tableau::<false, false>::new(&vec![1.0; m], &ub, 2 * limits.len(), &[], m, 0);
    let coef = |l: usize, i: usize| dir * ch.network.ptdf[l][ch.batteries[i].node];
    let mut added = vec![[false; 2]; limits.len()];
    for _ in 0..200 {
        let x = lp.x();
        let mut grew = false;
        let full = !bounds.is_empty() && x.iter().eq(ub.iter());
        let boxed = full || (!bounds.is_empty() && x.iter().zip(&ub).all(|(&a, &b)| a >= 0.0 && a <= b));
        for l in 0..limits.len() {
            if added[l][0] && added[l][1] { continue; }
            if boxed && !full {
                let threshold = limits[l] - 1e-7 + 1e-9;
                if base[l] + bounds[l][1] <= threshold && -(base[l] + bounds[l][0]) <= threshold {
                    continue;
                }
            }
            let f = base[l] + if full {
                bounds[l][2]
            } else {
                (0..m).map(|i| coef(l, i) * x[i]).sum::<f64>()
            };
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
    // Invert the fixed support relation once. A line with full room in both
    // directions cannot change any battery's minimum.
    let tiled = super::tile_mode() != 0;
    let mut supported = vec![Vec::<usize>::new(); lcount];
    for (bi, b) in ch.batteries.iter().enumerate() {
        let cutoff = 0.1 * reaches[bi];
        for l in 0..lcount {
            let magnitude = ptdf[l][b.node].abs();
            let included = if tiled { magnitude >= cutoff } else { !(magnitude < cutoff) };
            if included { supported[l].push(bi); }
        }
    }
    let mut factors = vec![(1.0_f64, 1.0_f64); m];
    for t in 0..h {
        let base = &base_flows[t];
        factors.fill((1.0, 1.0));
        for l in 0..lcount {
            let tc = room(base[l], d_chg[l], limits[l]);
            let td = room(base[l], d_dis[l], limits[l]);
            if tc == 1.0 && td == 1.0 { continue; }
            for &bi in &supported[l] {
                let factor = &mut factors[bi];
                factor.0 = factor.0.min(tc);
                factor.1 = factor.1.min(td);
            }
        }
        for (bi, &factor) in factors.iter().enumerate() {
            out[bi * h + t] = factor;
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
        let window = match super::rolling_forecast_window() {
            0 if mode & SHORT_WINDOW != 0 => 24,
            0 => 48,
            value => value,
        };
        (start + window).min(h)
    }
}

fn pilot_price94(ch:&Challenge,net:&Net,time:usize,seed:u64,tail:usize)->Vec<f64>{
        let h=ch.num_steps;
        let mut next = ch.market.day_ahead_prices[time].clone();
        let mode=MODE.with(|m|m.get());
        let design=super::PRICE_SCENARIOS.with(|m|m.get());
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
    if let Some(forecast) = forecast_soc.as_deref_mut() {
        forecast.reserve(end.saturating_sub(st0.time_step) * m);
    }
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
        if seed == 0 {
            st.rt_prices.clone_from(&ch.market.day_ahead_prices[t + 1]);
            for (price, &premium) in st.rt_prices.iter_mut().zip(&net.premium[t + 1]) {
                *price += premium;
            }
        } else {
            st.rt_prices = pilot_price94(ch, net, t + 1, seed, tail);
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
    if mode & (ROLLING | 1) == ROLLING && st0.time_step < end && holes.is_empty() {
        // Reuse the output allocation and preserve the original summation order.
        let start = st0.time_step;
        let mut raw = vec![0.0; end - start];
        for series in pi.chunks_exact_mut(h) {
            let row = &mut series[start..end];
            raw.copy_from_slice(row);
            for (j, dst) in row.iter_mut().enumerate() {
                let a = j.saturating_sub(CONGESTION_SMOOTH);
                let b = (j + CONGESTION_SMOOTH + 1).min(raw.len());
                *dst = raw[a..b].iter().copied().sum::<f64>() / (b - a) as f64;
            }
        }
        return pi;
    }
    // Single-step duals jump between LP vertices; smooth each battery's series.
    let w = CONGESTION_SMOOTH as isize;
    let mut out = vec![0.0; m * h];
    for i in 0..m {
        for t in st0.time_step as isize..end as isize {
            let first = if MODE.with(|v| v.get()) & ROLLING != 0 { st0.time_step as isize } else { 0 };
            let (a, b) = ((t - w).max(first), (t + w).min(end as isize - 1));
            let at = |k: isize| pi[i * h + k as usize];
            let center = at(t);
            let avg = (a..=b).map(at).sum::<f64>() / (b - a + 1) as f64;
            out[i * h + t as usize] = if (MODE.with(|m| m.get()) & 1) != 0 {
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
    let grid_points = net.grid_points;
    let h = ch.num_steps;
    let mut values = original.to_vec();
    for (i, battery) in ch.batteries.iter().enumerate() {
        let shadows = &pi[i * h..(i + 1) * h];
        if shadows.iter().all(|&x| x == 0.0) { continue; }
        let capacity = battery.soc_max_mwh - battery.soc_min_mwh;
        let step = capacity / (grid_points - 1) as f64;
        let efficiency = battery.efficiency_discharge;
        let node = battery.node;
        let mut sale_shadow = 0.0;
        for t in (0..h).rev() {
            let next = value_idx(grid_points, i, t + 1, grid_points / 2, h);
            let marginal = (original[next + 2] - original[next - 2]) / (4.0 * step);
            let hazard = marginal_sale_hazard(ch, net, t, node, marginal, efficiency);
            sale_shadow += hazard * (shadows[t] - sale_shadow);
            let shift_per_grid_step = -sale_shadow * efficiency * step / DT;
            let row = value_idx(grid_points, i, t, 0, h);
            for (soc, value) in values[row..row + grid_points].iter_mut().enumerate() {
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
    let grid_points = net.grid_points;
    let horizon = ch.num_steps;
    for (i, (battery, shifts)) in ch.batteries.iter().zip(change.chunks_exact(end - start)).enumerate() {
        if shifts.iter().all(|&x| x == 0.0) { continue; }
        let step = (battery.soc_max_mwh - battery.soc_min_mwh) / (grid_points - 1) as f64;
        let efficiency = battery.efficiency_discharge;
        let mut marginal_shift = 0.0;
        for t in (start..end).rev() {
            let after = value_idx(grid_points, i, t + 1, grid_points / 2, horizon);
            let marginal = (values[after + 2] - values[after - 2]) / (4.0 * step);
            let hazard = marginal_sale_hazard(ch, net, t, battery.node, marginal, efficiency);
            marginal_shift += hazard * (shifts[t - start] - marginal_shift);
            let slope = -marginal_shift * efficiency * step / DT;
            let row = value_idx(grid_points, i, t, 0, horizon);
            for (soc, value) in values[row..row + grid_points].iter_mut().enumerate() { *value += slope * soc as f64; }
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
    let grid_points = net.grid_points;
    let h=ch.num_steps;
    let values=vec![0.0; ch.batteries.len()*(h+1)*grid_points];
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
fn table_power_floor(mode: usize, size: usize, t: usize, h: usize) -> f64 {
    if mode & 256 != 0 && size < END_DRAIN_MIN_FLEET {
        if size >= 60 { 0.84 } else { 0.93 }
    } else if size >= END_DRAIN_MIN_FLEET && t + END_DRAIN_STEPS >= h {
        END_DRAIN_FLOOR
    } else if size >= END_DRAIN_MIN_FLEET {
        DELIVER_FLOOR_CAP
    } else if size <= 40 {
        if mode & 2 != 0 { 0.50 } else { DELIVER_FLOOR_MID }
    } else {
        DELIVER_FLOOR
    }
}

fn table_representatives(ch: &Challenge) -> Vec<usize> {
    let m = ch.batteries.len();
    if !TABLE_REUSE { return (0..m).collect(); }
    let q = |x: f64| (x * 1e6).round() as i64;
    let class = |b: &Battery| (
        q(b.power_charge_mw / b.capacity_mwh), q(b.power_discharge_mw / b.capacity_mwh),
        q(b.efficiency_charge), q(b.efficiency_discharge),
        q(b.soc_min_mwh / b.capacity_mwh), q(b.soc_max_mwh / b.capacity_mwh),
    );
    let mut first = vec![usize::MAX; ch.network.num_nodes];
    let mut reps = Vec::with_capacity(m);
    for (i, b) in ch.batteries.iter().enumerate() {
        let begin = first[b.node];
        if begin == usize::MAX {
            first[b.node] = i;
            reps.push(i);
        } else {
            let key = class(b);
            reps.push((begin..i).find(|&j| {
                let other = &ch.batteries[j];
                other.node == b.node && class(other) == key
            }).unwrap_or(i));
        }
    }
    reps
}

// These inputs depend only on the physical challenge and the live policy.
// Keep them with this planner so overlapping refits share the same projection.
struct LiveTablePlan {
    reps: Vec<usize>,
    power: Vec<[f64; 2]>,
    t3_delivery: Vec<(f64, f64)>,
}

impl LiveTablePlan {
    fn new(ch: &Challenge, net: &Net) -> Self {
        let policy = super::power_available::policy();
        let mut power = Vec::new();
        let mut t3_delivery = Vec::new();
        if policy > 1 {
            let mode = MODE.with(|v| v.get());
            let size = track_size(ch);
            let h = ch.num_steps;
            let deliver = deliverability(ch, &net.base_flow);
            if super::power_available::t3_grid(ch) {
                t3_delivery = deliver.to_vec();
            }
            let availability = super::power_available::load(ch, &net.base_flow);
            power.reserve_exact(deliver.len());
            for (i, &(tc, td)) in deliver.iter().enumerate() {
                let floor = table_power_floor(mode, size, i % h, h);
                let mut factors = [floor + (1.0 - floor) * tc, floor + (1.0 - floor) * td];
                let available = availability[i];
                for side in 0..2 {
                    factors[side] = super::power_available::factor(policy, factors[side], available[side], side);
                }
                power.push(factors);
            }
        }
        Self { reps: table_representatives(ch), power, t3_delivery }
    }
}

// N is 12 on fine rows and 6 on coarse rows. Both water policies have
// identical noncrossing hinges, accumulated in scenario order.
fn t3_water_row<const N: usize>(
    next: &[f64; 13], dst: &mut [f64], span: f64,
    charge: f64, discharge: f64, ec: f64, ed: f64,
    spot: &[f64; 8], weights: &[f64; 8],
) -> bool {
    let stride = 12 / N;
    let dx = span / N as f64;
    let mut low = [0.0; 8];
    let mut high = [0.0; 8];
    for j in 0..8 {
        let p = spot[j] / DT;
        low[j] = (p - TX) * ed;
        high[j] = (p + TX) / ec;
    }
    let mut separate = true;
    for j in 0..8 { separate &= low[j] <= high[j]; }
    // Leave dst untouched for the original mutually exclusive envelope.
    if !separate || !(dx > 0.0 && charge >= 0.0 && discharge >= 0.0) {
        return false;
    }

    let c = (charge / dx).min(N as f64);
    let d = -(discharge / dx).min(N as f64);
    let mut slopes = [0.0; 13];
    for k in 0..N {
        slopes[k] = (next[(k + 1) * stride] - next[k * stride]) / dx;
    }
    let mut ordered = true;
    for k in 1..N { ordered &= slopes[k - 1] >= slopes[k]; }
    if !ordered {
        slopes = super::marginal_value::concave_slopes(next, stride, dx);
    }

    // Zero padding makes both shifted hinge reads contiguous, including
    // shifts that reach either endpoint of the inventory interval.
    let mut buy = [0.0; 25];
    let mut sell = [0.0; 25];
    let top = slopes[0];
    let bottom = slopes[N - 1];
    for j in 0..8 {
        let lo = low[j];
        let hi = high[j];
        let w = weights[j];
        if lo > top {
            for k in 0..N {
                sell[N + k] += w * (lo - slopes[k]);
            }
        } else if hi < bottom {
            for k in 0..N {
                buy[k] += w * (slopes[k] - hi);
            }
        } else {
            if hi < top {
                for k in 0..N {
                    buy[k] += w * (slopes[k] - hi).max(0.0);
                }
            }
            if lo > bottom {
                for k in 0..N {
                    sell[N + k] += w * (lo - slopes[k]).max(0.0);
                }
            }
        }
    }

    let ci = c as usize;
    let di = d.floor() as isize;
    let cf = c - ci as f64;
    let df = d - di as f64;
    let si = (N as isize + di) as usize;
    let forward = &buy[ci..ci + N + 1];
    let backward = &sell[si..si + N + 1];

    // Only one cell can have a fractional contribution at empty SOC.
    let mut empty = 0.0;
    for &b in &buy[..ci] { empty += dx * b; }
    empty += dx * cf * buy[ci];

    // Compute independent increments before the ordered prefix recurrence.
    let mut increments = [0.0; N];
    for k in 0..N {
        let b = (1.0 - cf) * forward[k] + cf * forward[k + 1];
        let s = (1.0 - df) * backward[k] + df * backward[k + 1];
        increments[k] = (slopes[k] - buy[k] + b + sell[N + k] - s) * dx;
    }
    let dst = &mut dst[..13];
    let mut prev = next[0] + empty + 0.0;
    dst[0] = prev;
    for k in 0..N {
        let value = prev + increments[k] + 0.0;
        dst[(k + 1) * stride] = value;
        if stride == 2 { dst[2 * k + 1] = (prev + value) * 0.5; }
        prev = value;
    }
    true
}

// Evaluate the eight independent maxima together. The fleet kernel retains
// its original multiplication order, including the position of DT.
#[inline(always)]
fn bellman_eight<const FLEET: bool>(
    next: &[f64], transitions: &[(f64, f64, usize, f64)],
    prices: &[f64; 8], weights: &[f64; 8],
) -> f64 {
    let mut best = [f64::NEG_INFINITY; 8];
    for &(a, cost, j, z) in transitions {
        let carry = cost + (next[j] * (1.0 - z) + next[j + 1] * z);
        for k in 0..8 {
            let revenue = if FLEET { a * prices[k] * DT } else { a * prices[k] };
            let value = revenue + carry;
            best[k] = if value > best[k] { value } else { best[k] };
        }
    }
    let mut expected = 0.0;
    for k in 0..8 {
        if best[k].is_finite() { expected += weights[k] * best[k]; }
    }
    expected
}

fn compile_window(ch: &Challenge, pi: &[f64], net: &Net, start: usize, end: usize, values: Vec<f64>, changed_ends: Option<&[usize]>) -> Vec<f64> {
    compile_planned_window(ch, pi, net, start, end, values, changed_ends, None)
}

fn compile_planned_window(ch: &Challenge, pi: &[f64], net: &Net, start: usize, end: usize, mut values: Vec<f64>, changed_ends: Option<&[usize]>, plan: Option<&LiveTablePlan>) -> Vec<f64> {
    let grid_points = net.grid_points;
    let h = ch.num_steps;
    let m = ch.batteries.len();
    let mode = MODE.with(|m| m.get());
    let compressed_law = mode & COMPRESSED_PILOT_LAW != 0 && K_COARSE.with(|k| k.get().is_some());
    let scen = if compressed_law { compressed_pilot_scenarios(ch) } else { price_scenarios(ch) };
    let t3_water = grid_points == 13 && super::power_available::t3_grid(ch);
    // The live plan already projected the same physical base flows.
    let saved_delivery = plan
        .filter(|p| t3_water && !p.t3_delivery.is_empty() && K_COARSE.with(|k| k.get().is_none()))
        .map_or(&[][..], |p| p.t3_delivery.as_slice());
    let fresh_delivery = saved_delivery.is_empty().then(|| deliverability(ch, &net.base_flow));
    let deliver = fresh_delivery.as_ref().map_or(saved_delivery, |v| &v[..]);

    let response = net.shadow_response.borrow();
    let conditional_lines = net.conditional_line_shadow.borrow();
    let center: f64 = scen.iter().map(|(mult, weight)| mult * weight).sum();
    let width = grid_points + 4;
    let water_step = match grid_points {
        13 => update_water_values::<13>,
        21 => update_water_values::<21>,
        _ => update_water_values::<25>,
    };
    let coarse_pilot = mode & COARSE_PILOT_ACTIONS != 0 && K_COARSE.with(|k| k.get().is_some());
    let coarse_pilot_soc = mode & COARSE_PILOT_SOC != 0 && K_COARSE.with(|k| k.get().is_some());
    let coarse_far_soc = mode & COARSE_FAR_ROLLING_SOC != 0 && mode & ROLLING != 0 && start > 0;
    let snap = mode & 8 != 0 || coarse_pilot;
    let shadow_model = mode & (CONDITIONAL_LINE_SHADOW | JUMP_LINE_SHADOW | CAPPED_RELIEF_CREDIT);
    let bellman = if mode & ROLLING != 0 && start > 0 && (31..=80).contains(&track_size(ch)) {
        super::rolling_bellman_mode()
    } else { 0 };
    let rolling_sweep = bellman == 2;
    let law_scope = super::continuous_market_stage();
    let market_table = net.pareto_gaussian.as_ref().filter(|_| {
        !K_COARSE.with(|k| k.get().is_some()) && mode & CAPPED_RELIEF_CREDIT == 0
            && match law_scope { 1 => start > 0, 2 => start == 0, _ => true }
    });
    let premium_mode=super::offer_distribution::mode();
    let cached_power = plan.map_or(&[][..], |p| p.power.as_slice());
    let capacity_policy=if cached_power.is_empty() && K_COARSE.with(|v|v.get().is_none()) {super::power_available::policy()}else{0};
    let own_policy=if K_COARSE.with(|v|v.get().is_none()){super::self_availability::policy()}else{0};
    let weights113=super::offer_power::get();
    let cont113=(K_COARSE.with(|v|v.get().is_none()) && weights113.iter().any(|x|*x!=0.)).then(||super::offer_power::Context::new(ch));
    let own_offer=(own_policy>0).then(||super::self_availability::load(ch,&net.base_flow,false));
    let capacity_offer=(capacity_policy>1).then(||super::power_available::load(ch,&net.base_flow));
    let ordered_prices = mode & ORDERED_PRICE_MAXIMA != 0 && scen.len() == 8;
    let batched = (mode & 512 != 0 || shadow_model != 0 || ordered_prices) && scen.len() == 8;
    let water_policy = super::marginal_value::enabled(K_COARSE.with(|k| k.get().is_some()))
        && batched && mode & CAPPED_RELIEF_CREDIT == 0;
    let mut price_order: [usize; 8] = [0, 1, 2, 3, 4, 5, 6, 7];
    if ordered_prices {
        price_order.sort_unstable_by(|&a, &b| scen[a].0.total_cmp(&scen[b].0));
    }
    let integrate_normal = mode & NORMAL_BELLMAN != 0 && mode & CONDITIONAL_LINE_SHADOW == 0 && scen.len() == 8;
    let normal_mass = 1.0 - ch.market.params.jump_probability;
    let table_size = track_size(ch);
    let kk = K_COARSE.with(|c| c.get()).map(|k| if mode & 1024 != 0 { 3 } else { k }).unwrap_or_else(|| k_eff(table_size));
    let multipliers: [f64; 8] = std::array::from_fn(|k| scen.get(k).map_or(0.0, |s| s.0));
    let weights8: [f64; 8] = std::array::from_fn(|k| scen.get(k).map_or(0.0, |s| s.1));
    let direct_knots = grid_points == 13 && mode & KNOT_ACTIONS != 0 && !coarse_pilot
        && batched && !integrate_normal && !ordered_prices && !rolling_sweep
        && market_table.is_none() && mode & CAPPED_RELIEF_CREDIT == 0;
    let mut envelope = [(0.0, 0.0, 0.0); MAX_GRID_POINTS + 4];
    let mut price8 = [0.0; 8];
    let mut price4 = [0.0; 4];
    let mut acts = [0.0_f64; MAX_GRID_POINTS + 4];
    let mut cont = [0.0_f64; MAX_GRID_POINTS + 4];
    // Per (SOC, candidate) transition: action, friction, V-grid cell and weight.
    // They depend on t only through (pc, pd), so they are rebuilt only when those change.
    let mut tr = vec![(0.0_f64, 0.0_f64, 0usize, 0.0_f64); grid_points * width];
    let mut tr_n = [0usize; MAX_GRID_POINTS];
    // Batteries at one node with the same power/capacity ratios and efficiencies see the
    // same prices, deliverability and congestion shift: reuse the first one's table scaled
    // by capacity (exact except the small quadratic friction term).
    let local_reps = if plan.is_none() { table_representatives(ch) } else { Vec::new() };
    let reps = plan.map_or(local_reps.as_slice(), |p| p.reps.as_slice());
    let equivalents=if let Some(raw)=fresh_delivery.as_ref().filter(|_|net.pool_pilot_values && K_COARSE.with(|v|v.get().is_some())){
        match_value_curves(ch,net,raw,pi,&conditional_lines,start,end,changed_ends)
    }else{Vec::new()};
    for (bi, battery) in ch.batteries.iter().enumerate() {
        // The continuation beyond the last changed shadow price is already in values.
        let end = changed_ends.map_or(end, |ends| ends[bi]);
        if end == start { continue; }
        if let Some(&(j,shift,offset))=equivalents.get(bi){
            if j!=bi{
                let b=&ch.batteries[bi];let ref_b=&ch.batteries[j];let ratio=b.capacity_mwh/ref_b.capacity_mwh;
                let anchor=value_idx(grid_points, bi,end,0,h);let other=value_idx(grid_points, j,end,0,h);let mut tail=[0.; MAX_GRID_POINTS];
                for k in 0..grid_points{tail[k]=values[anchor+k]-ratio*values[other+k];}
                let grid=(0.8*b.capacity_mwh)/(grid_points-1) as f64;
                for t in start..end {
                    let phase=(t-start) as f64/(end-start).max(1)as f64;
                    let local=b.efficiency_discharge*(shift+(offset-shift)*phase);
                    let fade=((end-t)as f64/10.).min(1.);
                    let to=value_idx(grid_points, bi,t,0,h);let from=value_idx(grid_points, j,t,0,h);
                    for k in 0..grid_points {values[to+k]=ratio*values[from+k]+fade*(k as f64)*grid*local+(1.-fade)*tail[k];}
                }
                continue;
            }
        }


        if response.is_empty() && reps[bi] != bi && (pi.is_empty() || (0..h).all(|t| pi[bi * h + t] == pi[reps[bi] * h + t]))
            && (conditional_lines.is_empty() || conditional_lines[bi * h..(bi + 1) * h] == conditional_lines[reps[bi] * h..(reps[bi] + 1) * h])
        {
            let r = reps[bi];
            let ratio = battery.capacity_mwh / ch.batteries[r].capacity_mwh;
            for t in 0..=h { for si in 0..grid_points { values[value_idx(grid_points, bi, t, si, h)] = ratio * values[value_idx(grid_points, r, t, si, h)]; } }
            continue;
        }
        let cap = battery.capacity_mwh;
        let lo = battery.soc_min_mwh;
        let hi = battery.soc_max_mwh;
        let (glo, ghi) = (cap * 0.10, cap * 0.90);
        let water_active = water_policy && (lo - glo).abs() < 1e-8 && (hi - ghi).abs() < 1e-8;
        let mut key = (f64::NAN, f64::NAN, 0i8, 0usize);
        if SALVAGE > 0.0 && track_size(ch) >= SALVAGE_MIN_FLEET {
            let w0 = h.saturating_sub(SALVAGE_STEPS);
            let tail = (w0..h).map(|t| ch.market.day_ahead_prices[t][battery.node]).sum::<f64>() / (h - w0).max(1) as f64;
            for si in 0..grid_points {
                let soc = glo + (ghi - glo) * si as f64 / (grid_points - 1) as f64;
                values[value_idx(grid_points, bi, h, si, h)] = SALVAGE * tail * (soc - lo).max(0.0);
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
            let mut power = if cached_power.is_empty() {
                let floor = table_power_floor(mode, table_size, t, h);
                [floor + (1.0 - floor) * tc, floor + (1.0 - floor) * td]
            } else {
                cached_power[bi * h + t]
            };
            if capacity_policy!=0 {
                let available=capacity_offer.as_ref().map(|r|r[bi*h+t]).unwrap_or([1.;2]);
                for side in 0..2{power[side]=super::power_available::factor(capacity_policy,power[side],available[side],side);}
            }
            if let Some(c)=&own_offer{
                for side in 0..2{power[side]=super::self_availability::adjust(own_policy,0,side,power[side],c[bi*h+t][side]);}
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
            if !water_active && (pc, pd, relief_direction, state_stride) != key {
                key = (pc, pd, relief_direction, state_stride);
                for si in (0..grid_points).step_by(state_stride) {
                    let soc = lo + (hi - lo) * si as f64 / (grid_points - 1) as f64;
                    let mut n = 0;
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
                        let spacing = (ghi - glo) / (grid_points - 1) as f64;
                        let low_soc = next_soc(soc, upper, battery.efficiency_charge, battery.efficiency_discharge);
                        let high_soc = next_soc(soc, lower, battery.efficiency_charge, battery.efficiency_discharge);
                        let first = ((low_soc - glo) / spacing).ceil().max(0.0) as usize;
                        let last = (((high_soc - glo) / spacing).floor() as usize).min(grid_points-1);
                        let first = first.div_ceil(state_stride) * state_stride;
                        let interior = (first..=last).step_by(state_stride).map(|j| {
                            let ds = soc - (glo + spacing * j as f64);
                            if ds >= 0.0 { ds * battery.efficiency_discharge / DT }
                            else { ds / (battery.efficiency_charge * DT) }
                        });
                        for (rank, action) in [lower, upper, 0.0].into_iter().chain(interior).chain(relief_knot).enumerate() {
                            let a = action.clamp(lower, upper);
                            if direct_knots && ((rank > 0 && a == lower)
                                || (rank > 1 && a == upper) || (rank > 2 && a == 0.0)) {
                                continue;
                            }
                            let ns = next_soc(soc, a, battery.efficiency_charge, battery.efficiency_discharge);
                            let at = ((ns - glo) / spacing).clamp(0.0, (grid_points-1) as f64);
                            let j=(at as usize).min(grid_points-2);
                            tr[si * width + n]=(a,pnl(a, 0.0, cap),j,at-j as f64);
                            n+=1;
                        }
                        tr_n[si]=n;
                        if integrate_normal || ordered_prices || rolling_sweep || market_table.is_some() {
                            super::sort_transitions(&mut tr[si * width..si * width + n]);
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
                        let w = ((s2.clamp(glo, ghi) - glo) / (ghi - glo) * (grid_points - 1) as f64).clamp(0.0, (grid_points - 1) as f64);
                        let j = (w.floor() as usize).min(grid_points - 2);
                        let c = si * width + n;
                        tr[c] = (a, pnl(a, 0.0, cap), j, w - j as f64);
                        n += 1;
                    }
                    tr_n[si] = n;
                    if integrate_normal || ordered_prices || rolling_sweep || market_table.is_some() {
                        super::sort_transitions(&mut tr[si * width..si * width + n]);
                    }
                }
            }
            let next = value_idx(grid_points, bi, t + 1, 0, h);
            if market_table.is_none() && (batched || integrate_normal) {
                let premium = net.premium[t][battery.node];
                if exposure == 1.0 {
                    for j in 0..8 {
                        price8[j] = (da * multipliers[j] - shift + premium) * DT;
                    }
                } else {
                    for j in 0..8 {
                        price8[j] = marginal_price(multipliers[j]) * DT;
                    }
                }
                if premium_mode != 0 {
                    let adjust = super::offer_distribution::adjust(
                        premium, da, exposure, ch.market.params.volatility, premium_mode,
                    );
                    for j in 0..5 { price8[j] += adjust[j] * DT; }
                }
                let common_response = conditional_lines.get(bi * h + t).copied().unwrap_or(0.0);
                if common_response != 0.0 {
                    for j in 0..5 {
                        price8[j] -= common_response * (0.38 * GH_Z[j]).clamp(-0.65, 0.65);
                    }
                }
                if mode & JUMP_LINE_SHADOW != 0 {
                    let release = 0.65 * shift * DT;
                    for price in &mut price8[5..] { *price += release; }
                }
                // The usual positive affine price transform preserves scenario order.
                // The optional regime and jump modifiers can reorder individual prices.
                if (rolling_sweep && !water_active)
                    || (ordered_prices && (premium_mode!=0 || shadow_model & (CONDITIONAL_LINE_SHADOW | JUMP_LINE_SHADOW) != 0))
                {
                    price_order.sort_unstable_by(|&a, &b| price8[a].total_cmp(&price8[b]));
                }
            }
            // Borrow adjacent rows directly for the active 13-point kernels.
            if grid_points == 13 && market_table.is_none() && water_active && matches!(bellman, 0 | 3) {
                let (past, future) = values.split_at_mut(next);
                let src: &[f64; 13] = (&future[..13]).try_into().unwrap();
                let dst = &mut past[next - 13..];
                let ec = battery.efficiency_charge;
                let ed = battery.efficiency_discharge;
                if t3_water {
                    let charge = pc * DT * ec;
                    let discharge = pd * DT / ed;
                    let done = if state_stride == 1 {
                        t3_water_row::<12>(src, dst, hi - lo, charge, discharge, ec, ed, &price8, &weights8)
                    } else {
                        t3_water_row::<6>(src, dst, hi - lo, charge, discharge, ec, ed, &price8, &weights8)
                    };
                    if done { continue; }
                }
                if bellman == 3 {
                    super::marginal_value::stage_partition::<13>(
                        src, dst, state_stride, hi - lo, pc * DT * ec, pd * DT / ed,
                        ec, ed, &price8, &scen, DT, TX,
                    );
                } else {
                    super::marginal_value::stage::<13>(
                        src, dst, state_stride, hi - lo, pc * DT * ec, pd * DT / ed,
                        ec, ed, &price8, &scen, DT, TX,
                    );
                }
                continue;
            }
            if direct_knots && !water_active {
                let (past, future) = values.split_at_mut(next);
                let src = &future[..13];
                let dst = &mut past[next - 13..];
                for si in (0..13).step_by(state_stride) {
                    let offset = si * 17;
                    dst[si] = bellman_eight::<false>(
                        src, &tr[offset..offset + tr_n[si]], &price8, &weights8,
                    );
                }
                if state_stride == 2 {
                    for si in (1..12).step_by(2) {
                        dst[si] = 0.5 * (dst[si - 1] + dst[si + 1]);
                    }
                }
                continue;
            }
            let mut vn = [0.0; MAX_GRID_POINTS];
            vn[..grid_points].copy_from_slice(&values[next..next + grid_points]);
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
                let row = value_idx(grid_points, bi, t, 0, h);
                let ec = battery.efficiency_charge;
                let ed = battery.efficiency_discharge;
                water_step(&vn, &mut values[row..row + grid_points], state_stride, hi - lo,
                    pc * DT * ec, pd * DT / ed, ec, ed, law.as_ref(), bellman, &price8, &scen);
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
            for si in (0..grid_points).step_by(state_stride) {
                if let Some(law) = &law {
                    let mut count = 0;
                    for &(a, friction, j, z) in &tr[si*width..si*width+tr_n[si]] {
                        let carry = friction + (vn[j] * (1.0-z) + vn[j+1] * z);
                        push_price_line(&mut envelope, &mut count, a*DT, carry);
                    }
                    values[value_idx(grid_points, bi,t,si,h)] = law.expected_envelope(&envelope[..count]);
                    continue;
                }
                if compressed_law {
                    let mut best = [f64::NEG_INFINITY; 4];
                    for &(action, cost, j, z) in &tr[si * width..si * width + tr_n[si]] {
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
                    values[value_idx(grid_points, bi, t, si, h)] = expected;
                    continue;
                }
                if integrate_normal {
                    let mut count = 0;
                    let mut jump_best = [f64::NEG_INFINITY; 3];
                    for &(a, cost, j, z) in &tr[si * width..si * width + tr_n[si]] {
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
                    values[value_idx(grid_points, bi, t, si, h)] = expected;
                    continue;
                }
                // Run the same Bellman maximization for the eight price outcomes
                // together. Each feasible move and continuation is loaded once.
                if batched {
                    let n = tr_n[si];
                    let transitions = &tr[si * width..si * width + n];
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
                    values[value_idx(grid_points, bi, t, si, h)] = expected;
                    continue;
                }
                // Price-independent part of each candidate: friction + continuation.
                let n = tr_n[si];
                for ((ak, ck), &(a, p, j, z)) in acts.iter_mut().zip(cont.iter_mut()).zip(&tr[si * width..si * width + n]) {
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
                values[value_idx(grid_points, bi, t, si, h)] = expected;
            }
            if state_stride == 2 {
                let base = value_idx(grid_points, bi, t, 0, h);
                for si in (1..grid_points - 1).step_by(2) {
                    values[base + si] = 0.5 * (values[base + si - 1] + values[base + si + 1]);
                }
            }
        }
    }
    values
}

fn choose_requests(grid_points: usize, ch: &Challenge, state: &State, values: &[f64]) -> (Vec<f64>, Vec<f64>) {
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
        let baseline = interpolate(grid_points, values, bi, t + 1, soc, cap, h);
        let mut best = f64::NEG_INFINITY;
        let mut best_action = 0.0;
        let kk = k_eff(track_size(ch));
        for k in 0..kk {
            let a = action_at(k, battery.power_charge_mw, battery.power_discharge_mw, kk);
            if a < alo - 1e-9 || a > ahi + 1e-9 { continue; }
            let s2 = next_soc(soc, a, battery.efficiency_charge, battery.efficiency_discharge);
            let q = pnl(a, price, cap) + interpolate(grid_points, values, bi, t + 1, s2, cap, h);
            if q > best { best = q; best_action = a; }
        }
        if best.is_finite() {
            target[bi] = best_action.clamp(alo, ahi);
            benefit[bi] = (best - baseline).max(0.0);
        }
    }
    (target, benefit)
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
        let flow = net.base_flow[t][line] + super::kernels::dot_seq(row, action);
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
        bids.unstable_order_by(|a,b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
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
        sides.stable_order_by(|a, b| b.0.total_cmp(&a.0));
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
            members.stable_order_by(|a, b| b.loading.total_cmp(&a.loading));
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

    fn decision<'a>(&'a self, grid_points: usize, ch: &Challenge, state: &State, projection: &[f64], values: &[f64], mode: usize) -> CutDecision<'a> {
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
                    separable_value += interpolate(grid_points, values, i, t + 1, hi, battery.capacity_mwh, h)
                        - interpolate(grid_points, values, i, t + 1, lo, battery.capacity_mwh, h);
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

fn recourse_marginal(grid_points: usize, ch: &Challenge, values: &[f64], battery: usize, t: usize, soc: f64) -> f64 {
    let b = &ch.batteries[battery];
    let step = 0.025 * b.capacity_mwh;
    let lo = (soc - step).max(b.soc_min_mwh);
    let hi = (soc + step).min(b.soc_max_mwh);
    let lower = interpolate(grid_points, values, battery, t, lo, b.capacity_mwh, ch.num_steps);
    let upper = interpolate(grid_points, values, battery, t, hi, b.capacity_mwh, ch.num_steps);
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
                profit += interpolate(self.net.grid_points, self.tables, i, sim.time_step, sim.socs[i], b.capacity_mwh, h);
                let mut slope = recourse_marginal(self.net.grid_points, self.ch, self.tables, i, sim.time_step, sim.socs[i]);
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
            let local = recourse_marginal(net.grid_points, ch, values, i, t + 1, anchor);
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
            candidates.unstable_order_by(|a, b| a.0.total_cmp(&b.0).then(b.1.total_cmp(&a.1)).then(a.2.cmp(&b.2)));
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
            violations.unstable_order_by(|a, b| b.0.total_cmp(&a.0));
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
    order.unstable_order_by(|&a, &b| score[b].total_cmp(&score[a]).then(a.cmp(&b)));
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
            let base = net.base_flow[t][l] + super::kernels::dot_seq(ptdf, &outside);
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
        let v = |e| interpolate(net.grid_points, values, i, pilot.time_step, e, b.capacity_mwh, h);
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
            pnl(action, price, b.capacity_mwh) + interpolate(net.grid_points, values, i, t + 1, after, b.capacity_mwh, h)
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
        let move_flow = super::kernels::dot_seq(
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

use super::pair_inventory::PairInventory;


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
        Self{common:*center,stock:energy/cap.max(1e-8),weights:if super::demo_offer_mode()==2 {&CREDIT_WEIGHTS}else{&DEMO_WEIGHTS}}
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
        let mut idx:Vec<usize>=(0..m).collect();idx.stable_order_by(|&a,&b|stress[a].total_cmp(&stress[b]).then(a.cmp(&b)));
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
    let mut hull = [(0.0_f64, 0.0_f64); MAX_GRID_POINTS + 4];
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

struct MarketLaw<'a> {
    table: &'a ParetoGaussian,
    da: f64,
    sigma: f64,
    p_jump: f64,
    p_premium: f64,
    premium_mean: f64,
    distributed_premium: bool,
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
            else if mode == 3 {
                ((RHO_SPATIAL.sqrt() * base_sigma - sensitivity).powi(2)
                    + (1.0 - RHO_SPATIAL) * base_sigma.powi(2)).sqrt()
            } else { (base_sigma - sensitivity).abs() };
        let p_premium = (premium / (GAMMA_PRICE * PHI_ZERO)).clamp(0.0, 1.0);
        let mut law = Self {
            table, da, sigma, p_jump, p_premium, premium_mean: premium,
            distributed_premium: mode != 1,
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

// Keep only the small fixed-array water-value kernels specialized by grid size.
fn update_water_values<const POINTS: usize>(
    next: &[f64; MAX_GRID_POINTS], dst: &mut [f64], stride: usize, span: f64,
    charge: f64, discharge: f64, ec: f64, ed: f64, law: Option<&MarketLaw<'_>>,
    bellman: u8, spot: &[f64; 8], scenarios: &[(f64, f64)],
) {
    let next: &[f64; POINTS] = next[..POINTS].try_into().unwrap();
    if let Some(law) = law {
        water_distribution(next, dst, stride, span, charge, discharge, ec, ed, law);
    } else {
        let stage = match bellman {
            2 => super::marginal_value::stage_sweep::<POINTS>,
            3 => super::marginal_value::stage_partition::<POINTS>,
            _ => super::marginal_value::stage::<POINTS>,
        };
        stage(next, dst, stride, span, charge, discharge, ec, ed, spot, scenarios, DT, TX);
    }
}

fn water_distribution<const S: usize>(next: &[f64; S], out: &mut [f64], stride: usize, span: f64,
                      charge: f64, discharge: f64, ec: f64, ed: f64, law: &MarketLaw<'_>) {
    let n = (S - 1) / stride;
    let dx = span / n as f64;
    let charge = (charge / dx).min(n as f64);
    let discharge = (discharge / dx).min(n as f64);
    let slopes = super::marginal_value::concave_slopes(next, stride, dx);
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
            let mut hull = [(0.0, 0.0, 0.0); MAX_GRID_POINTS + 2];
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
    let mut ids:Vec<usize>=(0..n).collect();ids.stable_order_by(|&i,&j|risk[i].total_cmp(&risk[j]).then(i.cmp(&j)));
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
        let v=|q:f64|interpolate(net.grid_points, values,i,t+1,q,b.capacity_mwh,h);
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
    let f=|x:f64|interpolate(net.grid_points, v,i,t+1,x,b.capacity_mwh,h);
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

struct Net {
    grid_points: usize,
    modeled_nodes: Vec<usize>,
    shadow_scale:f64,
    shrink:[f64;7],
    pool_pilot_values:bool,
    soc_grid:Vec<Vec<f64>>,
    law_mode: u8,
    pareto_gaussian: Option<ParetoGaussian>,
    groups: Vec<usize>,
    flow_profile: u8,
    exact_lp: u8,
    t3_roll_knots: Vec<[f64; K]>,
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
    premium: Vec<Vec<f64>>,

}

impl Net {
    fn new(ch: &Challenge, grid_points: usize) -> Self {
        let m = ch.batteries.len();
        let lcount = ch.network.flow_limits.len();
        let mut pm = vec![0.0; lcount * m];
        for l in 0..lcount {
            for (i, b) in ch.batteries.iter().enumerate() { pm[l * m + i] = ch.network.ptdf[l][b.node]; }
        }
        // Each exogenous injection is public and independent of the forecast policy.
        let base_flow: Vec<_> = if super::tile_mode()==0{
            ch.exogenous_injections.iter().map(|x|ch.network.compute_flows(x)).collect()
        }else{(*super::grid_inputs::all(ch)).clone()};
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
            (0..ch.num_steps).flat_map(|t| ch.batteries.iter().map(move |b| super::cycle_price::forecast(ch, t, b.node))).collect()
        } else { Vec::new() };
        let soc_grid=if super::tile_mode()>=2{
            ch.batteries.iter().map(|b| {
                let lo = b.capacity_mwh * 0.1;
                let hi = b.capacity_mwh * 0.9;
                (0..grid_points).map(|k| lo + (hi - lo) * k as f64 / (grid_points - 1) as f64).collect()
            }).collect()
        }else{Vec::new()};
        let flow_profile = if (31..=80).contains(&track_size(ch)) { super::flow_tableau_mode() } else { 0 };
        let t3_roll_knots = if nodes == 80 && ch.num_steps == 192 && m <= K_FULL_MAX_M
            && grid_points == K && flow_profile == 3 && super::exact_lp_mode() == 3
            && super::tile_mode() == 0 {
            ch.batteries.iter().map(|b| {
                let lo = b.capacity_mwh * 0.10;
                let hi = b.capacity_mwh * 0.90;
                std::array::from_fn(|j| lo + (hi - lo) * j as f64 / (K - 1) as f64)
            }).collect()
        } else { Vec::new() };
        let flow_tracker = (flow_profile & 16 != 0).then(|| std::cell::RefCell::new(FlowTracker::new(&pm, m, &ch.network.flow_limits, total_power)));
        let law_mode = if (31..=80).contains(&track_size(ch)) { super::continuous_market_mode() } else { 0 };
        let p = &ch.market.params;
        let pareto_gaussian = (law_mode != 0 && p.tail_index > 1.0)
            .then(|| ParetoGaussian::new(p.volatility, p.tail_index));
        let (projection_envelope, projection_max_power) = if flow_tracker.is_none()
            && (31..=80).contains(&track_size(ch)) && super::sparse_projection_on() {
            let bound = ch.batteries.iter().map(|battery| {
                battery.power_charge_mw.max(battery.power_discharge_mw)
            }).fold(0.0f64, f64::max) + 1e-6;
            let envelope = pm.chunks_exact(m).map(|row| row.iter().map(|v| v.abs() * bound).sum()).collect();
            (envelope, bound)
        } else { (Vec::new(), 0.0) };
        Net {
            shadow_scale:super::SHADOW_SCALE.with(|v|v.get()),
            shrink:super::SHADOW_PROFILE.with(|v|v.get()),
            pool_pilot_values:super::PILOT_VALUE_POOL.with(|v|v.get()),
            law_mode,
            pareto_gaussian,
            grid_points,
            soc_grid,
            groups: if track_size(ch) == 60 && super::group_model_mode() != 0 { grid_groups(ch,&pm) } else {Vec::new()},
            flow_profile,
            t3_roll_knots,
            exact_lp: if (31..=80).contains(&track_size(ch)) { super::exact_lp_mode() } else { 0 },
            flow_tracker,
            projection_envelope, projection_max_power,
            stock_plan: (track_size(ch) == 60 && super::stock_policy_mode() > 0).then(|| StockPlan::make(ch)),
            reservation_inputs, pm, base_flow, possible_lines, can_screen_exact_check, premium,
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
    let stride = live_grid_stride(ch, MODE.with(|m| m.get()));
    let (action, pi, _) = DECISION_HINTS.with(|d| {
        let hints = d.borrow();
        let hint = hints.get(st.time_step).map_or(&[][..], |v| v.as_slice());
        lp_step_duals(ch, st, values, net, stride, hint, true, None)
    })?;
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
    let grid_points = net.grid_points;
    let m = ch.batteries.len();
    let t = st.time_step;
    let h = ch.num_steps;
    let lcount = ch.network.flow_limits.len();
    let base = &net.base_flow[t];
    let columns = m * (2 + ((grid_points - 1) / stride.max(1)).min(4));
    let (mut c, mut ub, mut owner) = (
        Vec::with_capacity(columns), Vec::with_capacity(columns), Vec::with_capacity(columns),
    );
    // F1: common correction delta = aggregate marginal value at the fleet SOC minus
    // the capacity-weighted mean of the batteries' own marginal values.
    let delta = AGG.with(|a| a.borrow().as_ref().map(|(av, alo, ahi)| {
        let tot: f64 = st.socs.iter().sum();
        let span = (ahi - alo) / (grid_points - 1) as f64;
        let ai = |x: f64| -> f64 {
            let w = ((x.clamp(*alo, *ahi) - alo) / (ahi - alo) * (grid_points - 1) as f64).clamp(0.0, (grid_points - 1) as f64);
            let j = (w.floor() as usize).min(grid_points - 2);
            let z = w - j as f64;
            av[(t + 1) * grid_points + j] * (1.0 - z) + av[(t + 1) * grid_points + j + 1] * z
        };
        let lam = (ai(tot + span) - ai(tot - span)) / (2.0 * span);
        let (mut num, mut capsum) = (0.0, 0.0);
        for (i, b) in ch.batteries.iter().enumerate() {
            let e = 0.02 * b.capacity_mwh;
            let sl = (interpolate(net.grid_points, values, i, t + 1, st.socs[i] + e, b.capacity_mwh, h) - interpolate(net.grid_points, values, i, t + 1, st.socs[i] - e, b.capacity_mwh, h)) / (2.0 * e);
            num += sl * b.capacity_mwh; capsum += b.capacity_mwh;
        }
        FLEET_CORRECTION * (lam - num / capsum)
    })).unwrap_or(0.0);
    let dispatch_mode=MODE.with(|m| m.get());
    let report_duals = !live || dispatch_mode & OBSERVED_SHADOW_BIAS != 0;
    if !live && value_shift.is_none() && grid_points == K && !net.t3_roll_knots.is_empty() {
        // Forecast columns have only the aggregate correction. Stream adjacent
        // endpoints in the original order and share V(s0) across directions.
        let bias = 0.0 + delta + 0.0;
        for (i, b) in ch.batteries.iter().enumerate() {
            let (lo, hi) = st.action_bounds[i];
            let s0 = st.socs[i];
            let p = st.rt_prices[b.node];
            let v = |x| interpolate(grid_points, values, i, t + 1, x, b.capacity_mwh, h);
            let center = v(s0);
            let knots = &net.t3_roll_knots[i];
            for (dir, amax) in [(1.0_f64, hi.max(0.0)), (-1.0_f64, (-lo).max(0.0))] {
                if amax <= 1e-9 { continue; }
                let send = next_soc(s0, dir * amax, b.efficiency_charge, b.efficiency_discharge);
                let cash = dir * p * DT - TX * DT;
                let mut prev = s0;
                let mut before = center;
                let mut append = |end: f64| {
                    let after = v(end);
                    let dx = end - prev;
                    let ds = dx.abs();
                    if ds >= 1e-12 {
                        let mw = if dir > 0.0 { ds * b.efficiency_discharge / DT }
                            else { ds / (DT * b.efficiency_charge) };
                        let carry = after - before + bias * dx;
                        c.push(cash + carry / mw);
                        ub.push(mw);
                        owner.push((i, dir));
                    }
                    prev = end;
                    before = after;
                };
                let keep = |g: f64| (g - s0) * (send - s0) > 0.0 && (g - send) * (s0 - send) > 0.0;
                let grid = knots.iter().step_by(stride);
                if dir > 0.0 {
                    for &g in grid.rev() { if keep(g) { append(g); } }
                } else {
                    for &g in grid { if keep(g) { append(g); } }
                }
                append(send);
            }
        }
    } else {
    // Reused buffers: grid points ascending, then s0 -> grid points -> send with V cached.
    let cuts = net.cut_inventory.borrow();
    let cut_decision = if live && dispatch_mode & CUT_MEASURE_ONLY == 0 {
        cuts.as_ref().map(|model| model.decision(net.grid_points, ch, st, &net.cut_projection.borrow(), values, dispatch_mode))
    } else { None };
    // A common price move shifts all batteries together. An optional nodal
    // response emphasizes relative opportunities when transfer is scarce.
    let learned = live && !net.reservation_inputs.is_empty();
    let expert_mix = if live { super::expert_value::blend() } else {0.0};
    let market_move = if learned || expert_mix>0.0 {
        ch.batteries.iter().map(|b| st.rt_prices[b.node]-ch.market.day_ahead_prices[t][b.node]).sum::<f64>()/m as f64
    } else { 0.0 };
    let common=if live && dispatch_mode & NODE_RELATIVE != 0 {
        ch.batteries.iter().map(|b| st.rt_prices[b.node]-ch.market.day_ahead_prices[t][b.node]-net.premium[t][b.node]).sum::<f64>()/m as f64
    } else {0.0};
    let spread_mode = if live && (31..=80).contains(&track_size(ch)) {
        super::spot_response_mode()
    } else {
        0
    };
    let spread_center = if spread_mode != 0 { battery_residual_center(ch, st) } else { 0.0 };
    let offer = (live && track_size(ch) == 60 && super::demo_offer_mode() > 0).then(|| OfferState::new(ch, st));
    let estate=(live && super::BID_SEARCH.with(|v|v.get())).then(||Estate::new(ch,st,&super::ECONOMIC_BIDS));
    let inventory = if live { net.stock_plan.as_ref().map(|plan| (plan, plan.pressure(ch, st, super::stock_policy_mode()))) } else { None };
    let reservation_curve=if live && t+1<h {super::BID_CURVE87.with(|v|v.get())}else{[0.;8]};
    let calibrate_curve=reservation_curve.iter().any(|&b|b!=0.);
    let fitted=if live && t+2<h {super::INVENTORY_VALUE83.with(|v| v.get())}else{[0.;18]};
    let nonlinear=if live && t+2<h{super::NONLINEAR_STOCK.with(|v|v.get())}else{0};
    let fitted_fleet=if fitted[16]!=0.||nonlinear!=0{fleet_stock(ch,st)}else{0.};
    let cash_mode = if live && t+6<h { super::CASH_POLICY.with(|v| v.get()) } else { 0 };
    if cash_mode != 0 { update_cash_window(ch, st, net, values, cash_mode); }
    let group_shift = if live && !net.groups.is_empty() { Some(GroupData::new(ch,st,net,values).predict()) } else {None};
    let individual_bias = |i: usize| {
        let b = &ch.batteries[i];
        let cap = b.capacity_mwh;
        let s0 = st.socs[i];
        let v = |x: f64| interpolate(net.grid_points, values, i, t + 1, x, cap, h);
        let delta = if learned {
            let soc = ((s0-b.soc_min_mwh)/(b.soc_max_mwh-b.soc_min_mwh)).clamp(0.0,1.0);
            let threshold=super::cycle_price::threshold(&net.reservation_inputs[t*m+i],soc,market_move,ch.market.day_ahead_prices[t][b.node],m);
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
            let predicted=super::expert_value::reservation(ch,st,i,market_move);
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
                let v = |x| interpolate(net.grid_points, values, i, t + 1, x, b.capacity_mwh, h);
                let cut = cut_decision.as_ref().map_or(0.0, |cut| {
                    cut.extra_value(i, s0, low, high)
                });
                (v(high) - v(low) + cut) / (high - low).max(1e-8)
                    + individual_bias(i) + value_shift.map_or(0.0, |shift| shift[i])
            })
        })
    } else { None };
    let mut grid: Vec<f64> = Vec::with_capacity(grid_points);
    let mut pts: Vec<f64> = Vec::with_capacity(grid_points + 2);
    let mut vs: Vec<f64> = Vec::with_capacity(grid_points + 2);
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
            if let Some(knots) = net.t3_roll_knots.get(i).filter(|_| grid_points == K) {
                grid.extend(knots.iter().step_by(stride).copied());
            } else {
                grid.extend((0..grid_points).step_by(stride).map(|k| gl + (gh-gl)*k as f64/(grid_points-1) as f64));
            }
        }
        let v = |x: f64| interpolate(net.grid_points, values, i, t + 1, x, cap, h);
        let correction=if fitted[16]!=0.||nonlinear!=0{
            let (feat,_)=inventory_features(ch,net,values,i,t+1,s0,fitted_fleet);
            let raw=fitted[..16].iter().zip(feat).map(|(b,x)|b*x).sum::<f64>();
            if nonlinear!=0{nonlinear_stock96(&feat,nonlinear)}else{fitted[16]*raw.clamp(-fitted[17],fitted[17])}
        }else{0.};
        let delta = correction + individual_bias(i) + group_shift.as_ref().map_or(0.0,|x|x[net.groups[i]]);
        let incentives = offer.as_ref().map(|p| p.rewards(ch, st, i));
        let (anchor,level,spread)=if calibrate_curve{
            let current=recourse_marginal(net.grid_points, ch,values,i,t+1,s0);
            let neutral=recourse_marginal(net.grid_points, ch,values,i,t+1,0.5*(b.soc_min_mwh+b.soc_max_mwh));
            super::economic_curve(ch,t,b.node,current,neutral,&reservation_curve)
        }else{(0.,0.,0.)};
        let cash_shift = if cash_mode == 0 { 0.0 } else { super::CASH_WINDOW.with(|v| v.borrow().1[i]) };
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
            pts.clear();
            pts.push(s0);
            let keep = |g: f64| (g - s0) * (send - s0) > 0.0 && (g - send) * (s0 - send) > 0.0;
            // Charging moves SOC up (ascending grid order); discharging moves it down.
            if let Some(knots)=net.soc_grid.get(i){
                let (lo,hi)=(s0.min(send),s0.max(send));
                let first=knots.partition_point(|g|*g<=lo).div_ceil(stride)*stride;
                let last=knots.partition_point(|g|*g<hi);
                if first<last{
                    let steps=(first..last).step_by(stride);
                    if dir<0.0{pts.extend(steps.map(|j|knots[j]));}
                    else{pts.extend(steps.rev().map(|j|knots[j]));}
                }
            }else{if dir < 0.0 { for &g in grid.iter() { if keep(g) { pts.push(g); } } }
            else { for &g in grid.iter().rev() { if keep(g) { pts.push(g); } } }}
            pts.push(send);
            vs.clear();
            vs.extend(pts.iter().map(|&x| v(x)));
            for q in 0..pts.len() - 1 {
                let w = [pts[q], pts[q + 1]];
                let ds = (w[1] - w[0]).abs();
                if ds < 1e-12 { continue; }
                let mw = if dir > 0.0 { ds * b.efficiency_discharge / DT } else { ds / (DT * b.efficiency_charge) };
                let mut carry = vs[q + 1] - vs[q] + delta * (w[1] - w[0]);
                if expert_mix>1.0 {
                    let projected=0.5*(w[0]+w[1]);
                    let marginal=super::expert_value::reservation_at(ch,st,i,market_move,projected);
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
        if let Some(solution) = clear_one_corridor(ch, st, net, &c, &ub, &owner, report_duals, if box_mode { 0 } else { certificate }) {
            return Some(solution);
        }
    }
    let coupled = super::track_t5::coupled_mode();
    if line_response.is_none() && coupled != 0 && (live || coupled & 16 == 0) {
        if let Some(result) = super::track_t5::dispatch_coupled(
            coupled, t, live, report_duals, &ch.network.flow_limits, base, &net.pm,
            &net.possible_lines[t], &st.action_bounds, &c, &ub, &owner, hint,
        ) { return Some(result); }
    }
    match net.flow_profile & 3 {
        1 => solve_step_tableau::<true, false>(ch, st, net, hint, report_duals, line_response, &c, &ub, &owner),
        2 => solve_step_tableau::<false, true>(ch, st, net, hint, report_duals, line_response, &c, &ub, &owner),
        3 => solve_step_tableau::<true, true>(ch, st, net, hint, report_duals, line_response, &c, &ub, &owner),
        _ => solve_step_tableau::<false, false>(ch, st, net, hint, report_duals, line_response, &c, &ub, &owner),
    }
}

 // A bid capable of absorbing the entire deficit bounds the entering ratio.
 // Earlier flips only reduce that deficit. Preserve the full ratio tie order.
fn t3_entering<const FIRST: bool>(
    columns: FlowColumns<'_>, row: &[f64], gains: &[f64], bounds: &[f64],
    pos: &[usize], at_up: &[bool], to_up: bool, worst: f64,
    bids: &mut Vec<RatioBid>, flips: &mut Vec<usize>,
) -> Option<usize> {
    bids.clear();
    flips.clear();
    let mut stop: Option<RatioBid> = None;
    let mut ceiling = f64::INFINITY;
    let mut visit = |j: usize, coefficient: f64| {
        if !FIRST && pos[j] != usize::MAX { return; }
        let gain = gains[j];
        let up = if FIRST { gain > 0.0 } else { at_up[j] };
        let a = if up == to_up { -coefficient } else { coefficient };
        if !(a > 1e-9) { return; }
        let loss = if up { gain } else { -gain };
        // Inflate the division-free screen so a rounded tie always survives.
        if loss > ceiling * a { return; }
        let bid = (loss.max(0.0) / a, a, j);
        let bound = bounds[j];
        if bound.is_finite() && worst - a * bound > 1e-9 {
            bids.push(bid);
        } else if stop.as_ref().map_or(true, |old| ratio_order(&bid, old).is_lt()) {
            ceiling = bid.0 * (1.0 + 1e-12) + 1e-25;
            stop = Some(bid);
        }
    };
    for (j, &(i, direction)) in columns.segments.iter().enumerate() {
        visit(j, direction * row[i]);
    }
    if !FIRST {
        for (k, &a) in row[columns.width..].iter().enumerate() {
            visit(columns.count + k, a);
        }
    }
    if let Some(last) = stop {
        bids.retain(|bid| ratio_order(bid, &last).is_lt());
        if bids.is_empty() { return Some(last.2); }
        bids.push(last);
    }
    if bids.is_empty() { return None; }
    Some(if bids.len() > 16 {
        heap_entering(bids, bounds, worst, flips)
    } else {
        first_entering::<true>(bids, bounds, worst, flips)
    })
}

// Certify a box optimum or the exact first dual pivot before materializing
// the tableau. A rejected witness leaves the prepared simplex basis usable.
fn t3_certify_opening(
    ch: &Challenge, st: &State, net: &Net, c: &[f64], ub: &[f64],
    owner: &[(usize, f64)], x: &mut [f64], u: &mut [f64],
    binding: Option<(usize, usize, f64, f64)>, flips: &[usize],
) -> Option<f64> {
    let m = u.len();
    let t = st.time_step;
    let mut price = 0.0;
    let mut marginal = usize::MAX;
    let mut charge = [0.0; K_FULL_MAX_M];
    if let Some((e, line, sg, theta)) = binding {
        let network = &net.pm[line * m..(line + 1) * m];
        let (i, direction) = owner[e];
        let pivot = direction * (sg * network[i]);
        if !(pivot.abs() > 1e-7 && theta.is_finite()) { return None; }
        // Match the slack reduced cost in Tableau::pivot, including division order.
        price = c[e] * (1.0 / pivot);
        if !(price > 1e-8 && price.is_finite()
            && (c[e] - price * pivot).abs() <= 1e-10 * (1.0 + c[e].abs())) {
            return None;
        }
        let dir = if c[e] > 0.0 { -1.0 } else { 1.0 };
        let amount = x[e] + dir * theta;
        if !(amount > 1e-7 && ub[e] - amount > 1e-7) { return None; }
        for &j in flips { x[j] = if c[j] > 0.0 { 0.0 } else { ub[j] }; }
        x[e] = amount;
        marginal = e;
        for (dst, &a) in charge[..m].iter_mut().zip(network) {
            *dst = price * (sg * a);
        }
    }
    u.fill(0.0);
    for (j, &(i, direction)) in owner.iter().enumerate() {
        let q = x[j];
        let bound = ub[j];
        if !(bound.is_finite() && bound > 0.0 && q >= 0.0 && q <= bound) { return None; }
        if j != marginal {
            let cost = direction * charge[i];
            let gap = c[j] - cost;
            let margin = 1e-8 + 1e-12 * (c[j].abs() + cost.abs());
            if q == 0.0 {
                if !(-gap > margin) { return None; }
            } else if !(q == bound && gap > margin) { return None; }
        }
        u[i] += direction * q;
    }
    let mut clipped = false;
    let mut screened = net.can_screen_exact_check;
    for (i, &q) in u.iter().enumerate() {
        let (lo, hi) = st.action_bounds[i];
        if !(lo <= hi && q >= lo - 1e-10 && q <= hi + 1e-10) { return None; }
        clipped |= q < lo || q > hi;
        let b = &ch.batteries[i];
        let rated = b.power_charge_mw.max(b.power_discharge_mw);
        screened &= q.abs() <= rated && q.clamp(lo, hi).abs() <= rated;
    }
    let feasible = |action: &[f64]| {
        let flow = |l: usize| net.base_flow[t][l]
            + super::kernels::dot_seq(&net.pm[l * m..(l + 1) * m], action);
        if let Some((_, l, sg, _)) = binding {
            let limit = ch.network.flow_limits[l] - 1e-7;
            let signed = sg * flow(l);
            if !((signed - limit).abs() <= 5e-10 && -signed < limit - 1e-7) {
                return false;
            }
        }
        let clear = |l: usize| {
            binding.is_some_and(|(_, active, _, _)| active == l)
                || flow(l).abs() < (ch.network.flow_limits[l] - 1e-7) - 1e-7
        };
        if screened {
            net.possible_lines[t].iter().copied().all(clear)
        } else {
            (0..ch.network.flow_limits.len()).all(clear)
        }
    };
    if !feasible(u) { return None; }
    if clipped {
        for (q, &(lo, hi)) in u.iter_mut().zip(&st.action_bounds) { *q = q.clamp(lo, hi); }
        if !feasible(u) { return None; }
    }
    Some(price)
}

fn solve_step_tableau<const PACKED: bool, const PREFIX: bool>(
    ch: &Challenge, st: &State, net: &Net, hint: &[(usize, usize)], report_duals: bool,
    mut line_response: Option<&mut [f64]>, c: &[f64], ub: &[f64], owner: &[(usize, f64)],
) -> Option<(Vec<f64>, Vec<f64>, Vec<(usize, usize)>)> {
    let m = ch.batteries.len();
    let base = &net.base_flow[st.time_step];
    let t = st.time_step;
    let n = c.len();
    let lcount = ch.network.flow_limits.len();
    // Rows are appended to the optimal tableau and repaired by dual simplex, so
    // no round re-solves from scratch.
    let kernel=super::TABLE_KERNEL.with(|v|v.get());
    let rollout = PACKED && PREFIX && kernel == 0 && report_duals && line_response.is_some()
        && !net.t3_roll_knots.is_empty() && net.t3_roll_knots.len() == m;
    let mut tableau = (!rollout).then(|| {
        Tableau::<PACKED, PREFIX>::new(c, ub, 2 * lcount, owner, m, net.exact_lp)
    });
    let mut added = vec![[false; 2]; lcount];
    let mut meta: Vec<(usize, f64)> = Vec::new();
    let mut opening_price = None;
    let mut x = if let Some(lp) = &tableau {
        lp.x()
    } else {
        c.iter().zip(ub).map(|(&gain, &bound)| if gain > 0.0 { bound } else { 0.0 }).collect()
    };
    if let Some(lp) = tableau.as_mut() {
    for &(l, side) in hint {
        if l >= lcount || added[l][side] { continue; }
        let sg = if side == 0 { 1.0 } else { -1.0 };
        let row = &net.pm[l * m..(l + 1) * m];
        added[l][side] = true;
        if report_duals { meta.push((l, sg)); }
        lp.add_network_row(row, sg, owner, ch.network.flow_limits[l] - 1e-7 - sg * base[l], &x);
    }
    if !hint.is_empty() {
        if !lp.dual() || !lp.primal() { return None; }
        lp.write_x(&mut x);
    }
    }
    let mut converged = false;
    let mut over: Vec<(f64, usize, usize)> = Vec::new();
    let mut u = vec![0.0; m];
    let mut tracker = net.flow_tracker.as_ref().map(|tracker| tracker.borrow_mut());
    if let Some(tracker) = &mut tracker { tracker.start(); }
    let mut sparse = (!net.projection_envelope.is_empty()).then(|| {
        SparseProjection::new(&net.projection_envelope, m, net.projection_max_power)
    });
    let seed_roll = rollout && !hint.is_empty();
    for _round in 0..(200 + usize::from(seed_roll)) {
        over.clear();
        if seed_roll && _round == 0 {
            // Reuse the same-time support in its original insertion order.
            for &(l, side) in hint {
                if l >= lcount || side > 1 || added[l][side] { continue; }
                added[l][side] = true;
                over.push((0.0, l, side));
            }
        } else {
        // Collapse segments to per-battery actions once; each line is then an m-term dot.
        u.fill(0.0);
        for k in 0..n { u[owner[k].0] += owner[k].1 * x[k]; }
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
            let f = base[l] + super::kernels::dot_seq(row, &u);
            if let Some(sparse) = &mut sparse { sparse.record(l, f); }
            if let Some(tracker) = &mut tracker { tracker.record(l, f, lim); }
            for (side, sg) in [(0usize, 1.0_f64), (1, -1.0)] {
                if sg * f > lim + 1e-9 && !added[l][side] { over.push(((sg * f - lim) / lim, l, side)); }
            }
        }
        if over.is_empty() { converged = true; break; }
        if (rollout || kernel&4!=0) && over.len()>LP_ROWS_PER_ROUND*2 {
            let order=|a:&(f64,usize,usize),b:&(f64,usize,usize)|b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2));
            over.select_nth_unstable_by(LP_ROWS_PER_ROUND,order);
            over[..LP_ROWS_PER_ROUND].sort_unstable_by(order);
        } else {super::sort_overloads(&mut over);}
        over.truncate(LP_ROWS_PER_ROUND);
        }
        if let Some(lp) = tableau.as_mut() {
            for &(_, l, side) in &over {
                let sg = if side == 0 { 1.0 } else { -1.0 };
                let row = &net.pm[l * m..(l + 1) * m];
                added[l][side] = true;
                if report_duals { meta.push((l, sg)); }
                lp.add_network_row(row, sg, owner, ch.network.flow_limits[l] - 1e-7 - sg * base[l], &x);
            }
        } else {
            // All initial basic variables are slacks. Price the first leaving
            // row directly, without allocating or eliminating any tableau rows.
            let mut beta = Vec::with_capacity(over.len());
            let mut worst = 1e-9;
            let mut leave = usize::MAX;
            for (r, &(_, l, side)) in over.iter().enumerate() {
                let sg = if side == 0 { 1.0 } else { -1.0 };
                let row = &net.pm[l * m..(l + 1) * m];
                let rhs = ch.network.flow_limits[l] - 1e-7 - sg * base[l];
                let slack = rhs - owner.iter().zip(&x)
                    .map(|(&(i, d), &q)| d * (sg * row[i]) * q).sum::<f64>();
                if -slack > worst { worst = -slack; leave = r; }
                beta.push(slack);
            }
            let mut bids = Vec::with_capacity(n);
            let mut flips = Vec::new();
            let mut opening = None;
            let mut binding = None;
            let mut eligible = leave == usize::MAX && beta.iter().all(|&b| b > 1e-8);
            if leave != usize::MAX {
                let (_, line, side) = over[leave];
                let sg = if side == 0 { 1.0 } else { -1.0 };
                let mut signed = [0.0; K_FULL_MAX_M];
                for (v, &a) in signed[..m].iter_mut().zip(&net.pm[line * m..(line + 1) * m]) {
                    *v = sg * a;
                }
                let columns = FlowColumns { segments: owner, count: n, width: m };
                if let Some(e) = t3_entering::<true>(
                    columns, &signed[..m], c, ub, &[], &[], false, worst, &mut bids, &mut flips,
                ) {
                    // Replay the exact bound-flip arithmetic once. These RHS
                    // values are also the fallback basis immediately before pivot.
                    for (b, &(_, l, side)) in beta.iter_mut().zip(&over) {
                        let sign = if side == 0 { 1.0 } else { -1.0 };
                        let row = &net.pm[l * m..(l + 1) * m];
                        for &j in &flips {
                            let (i, d) = owner[j];
                            let dj = if c[j] > 0.0 { -1.0 } else { 1.0 };
                            *b -= d * (sign * row[i]) * dj * ub[j];
                        }
                    }
                    let (i, d) = owner[e];
                    let dir = if c[e] > 0.0 { -1.0 } else { 1.0 };
                    let theta = beta[leave] / (d * signed[i] * dir);
                    opening = Some((e, dir, theta));
                    binding = Some((e, line, sg, theta));
                    eligible = beta.iter().zip(&over).enumerate().all(|(r, (&b, &(_, l, side)))| {
                        let sign = if side == 0 { 1.0 } else { -1.0 };
                        r == leave || b - d * (sign * net.pm[l * m + i]) * dir * theta > 1e-8
                    });
                }
            }
            if eligible {
                if let Some(y) = t3_certify_opening(
                    ch, st, net, c, ub, owner, &mut x, &mut u, binding, &flips,
                ) {
                    if let Some((_, line, sg, _)) = binding {
                        meta.push((line, sg));
                        opening_price = Some(y);
                    }
                    converged = true;
                    break;
                }
            }

            // Continue the original simplex path from the priced opening.
            // Slack columns initially form an identity, so build them in bulk.
            let rows = over.len();
            let capacity = (rows + LP_ROWS_PER_ROUND).min(2 * lcount);
            let mut lp = Tableau::<PACKED, PREFIX>::new(c, ub, capacity, owner, m, net.exact_lp);
            lp.tab.reserve(capacity);
            lp.basis.reserve(capacity);
            meta.reserve(capacity);
            for (r, &(_, l, side)) in over.iter().enumerate() {
                let sg = if side == 0 { 1.0 } else { -1.0 };
                added[l][side] = true;
                meta.push((l, sg));
                let mut row = Vec::with_capacity(m + capacity);
                row.extend(net.pm[l * m..(l + 1) * m].iter().map(|&a| sg * a));
                row.resize(m + rows, 0.0);
                row[m + r] = 1.0;
                lp.tab.push(row);
                lp.basis.push(n + r);
                lp.pos.push(r);
                lp.d.push(0.0);
                lp.ubt.push(f64::INFINITY);
                lp.at_up.push(false);
            }
            lp.nt += rows;
            lp.beta = beta;
            if let Some((e, dir, theta)) = opening {
                for &j in &flips { lp.at_up[j] = !lp.at_up[j]; }
                lp.pivot(e, leave, dir, theta, false);
            }
            lp.work.get_mut().dual_buffers = Some((bids, flips));
            tableau = Some(lp);
        }
        let lp = tableau.as_mut()?;
        let repaired = if rollout { lp.dual_impl::<true>() } else { lp.dual() };
        if !repaired || !lp.primal() { return None; }
        lp.write_x(&mut x);
    }
    if !converged { return None; }
    for i in 0..m { u[i] = u[i].clamp(st.action_bounds[i].0, st.action_bounds[i].1); }
    if !report_duals { return Some((u, Vec::new(), Vec::new())); }
    let mut pi = vec![0.0; m];
    let mut tight = Vec::new();
    for (r, &(l, sg)) in meta.iter().enumerate() {
        let y = match opening_price {
            Some(y) => y,
            None => tableau.as_ref()?.row_dual(r),
        };
        if y <= 0.0 { continue; }
        tight.push((l, if sg > 0.0 { 0 } else { 1 }));
        let row = &net.pm[l * m..(l + 1) * m];
        for i in 0..m { pi[i] += y * sg * row[i]; }
        if let Some(response) = line_response.as_deref_mut() {
            // Project the common price direction through the actually feasible movement
            // of the whole fleet. Each line can tighten or release under the same shock.
            let mut signed = 0.0;
            let mut gross = 0.0;
            for (&ptdf, &(lo, hi)) in row.iter().zip(&st.action_bounds) {
                let move_flow = ptdf * (hi - lo);
                signed += move_flow;
                gross += move_flow.abs();
            }
            if gross > 1e-9 {
                let elasticity = (sg * signed / gross).clamp(-1.0, 1.0);
                for (value, &ptdf) in response.iter_mut().zip(row) {
                    *value += y * sg * ptdf * elasticity;
                }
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

    fn new(c: &[f64], ub: &[f64], max_rows: usize, owner: &'a [(usize, f64)], batteries: usize, exact_lp: u8) -> Self {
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
        let gain_ends = if PACKED && exact_lp & 1 != 0 { gain_group_ends(owner) } else { Vec::new() };
        let heap_ratio = exact_lp & 2 != 0;
        let kernel=super::TABLE_KERNEL.with(|v|v.get());
        let work = if kernel & 1 != 0 { WORK_ROWS.with(|pool| pool.take()) } else { WorkRows::default() };
        Tableau { kernel, work: std::cell::RefCell::new(work), columns, gain_ends, heap_ratio, n, nt: n, tab: Vec::new(), d, ubt,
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

    /// Bounded dual simplex from a dual-feasible basis: drive every basic variable
    /// back inside its bounds.
    fn dual(&mut self) -> bool {
        self.dual_impl::<false>()
    }

    fn dual_impl<const ROLL: bool>(&mut self) -> bool {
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
            let e = if ROLL {
                match t3_entering::<false>(
                    self.columns, lrow, &self.d, &self.ubt, &self.pos, &self.at_up,
                    to_up, worst, &mut cands, &mut flips,
                ) {
                    Some(e) => e,
                    None => return false,
                }
            } else {
            cands.clear();
            let start = if self.gain_ends.is_empty() {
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
            if self.heap_ratio && cands.len() > 16 {
                heap_entering(&mut cands, &self.ubt, worst, &mut flips)
            } else {
                first_entering::<PREFIX>(&mut cands, &self.ubt, worst, &mut flips)
            }
            };
            if (ROLL || self.kernel&2!=0) && flips.len()>=2 && !self.tab.is_empty(){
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
        RevLP { n, sparse:super::HORIZON.with(|v|v.get())!=0, nt: n, d, ubt, basis: Vec::new(), pos: vec![usize::MAX; cap], at_up, beta: Vec::new(),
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

    fn dual(&mut self) -> bool {
        let eps = Self::EPS;
        let mut cands: Vec<(f64, f64, usize)> = Vec::new();
        let mut flips = Vec::new();
        for _ in 0..20000 {
            let (mut leave, mut worst, mut to_up) = (usize::MAX, 1e-9, false);
            for i in 0..self.beta.len() {
                let (b, u) = (self.beta[i], self.ubt[self.basis[i]]);
                if -b > worst { worst = -b; leave = i; to_up = false; }
                if b - u > worst { worst = b - u; leave = i; to_up = true; }
            }
            if leave == usize::MAX { return true; }
            let lrow = self.row_alpha(leave);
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
            let e=if self.sparse && EG_BFRT && cands.len()>16{heap_entering(&mut cands,&self.ubt,worst,&mut flips)}else{
            cands.sort_unstable_by(ratio_order);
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

fn endgame_lp(ch: &Challenge, st: &State, net: &Net) -> Option<Vec<f64>> {
    let m = ch.batteries.len();
    let t0 = st.time_step;
    let h = ch.num_steps;
    let physical=h-t0;let hp=super::HORIZON.with(|v|v.get());
    let stochastic=physical>=2 && ((hp==3 && physical<=3)||(hp==4 && physical<=4));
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
            let alter=if stochastic && dt==1{
                let sign=if branch(k)==0{1.}else{-1.};
                sign*da*ch.market.params.volatility*(0.8+0.30*hash_normal(0xb324, t0+dt,b.node).clamp(-2.,2.))
            }else{0.};
            let p=if k==0{st.rt_prices[b.node]}else{da*mean_mult+if (2..=4).contains(&hp){net.premium[t0+dt][b.node]+alter}else{0.}};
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
        super::sort_endgame_overloads(&mut over);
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
    let hp=super::HORIZON.with(|v|v.get());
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
    let temporal_profile = super::dual_policy_mode();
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
        if within(u) { return Ok(lp.unwrap()); }
        let mut action = u.clone();
        for _ in 1..4 {
            for v in &mut action { *v *= 0.999; }
            if within(&action) { return Ok(action); }
        }
    }
    FALLBACK_STEPS.with(|c| c.set(c.get() + 1));
    // Merit allocator: each battery requests its one-step Bellman action; requests are
    // granted in order of value per MW until a line binds.
    let (target, benefit) = choose_requests(net.grid_points, ch, state, values);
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
            total += pnl(act[i], price, cap) + interpolate(net.grid_points, values, i, state.time_step + 1, s2, cap, ch.num_steps);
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
    fn forecast(&self,grid_points: usize,c:&Challenge,t:usize,src:&[f64],dest:&mut[f64],correct:bool) {
        let h=c.num_steps;
        for (i,&g) in self.members.iter().enumerate(){
            let b=&c.batteries[i];let node=self.model.batteries[g].node;
            let begin=value_idx(grid_points, i,t,0,h);let peer=value_idx(grid_points, g,t,0,h);let len=(h+1-t)*grid_points;
            let from=&src[peer..peer+len];let out=&mut dest[begin..begin+len];
            for (j,(from,to))in from.chunks_exact(grid_points).zip(out.chunks_exact_mut(grid_points)).enumerate(){
                let tau=t+j;let bias=if correct && tau<h{
                    let end=(tau+8).min(h);let sum=(tau..end).map(|s|c.market.day_ahead_prices[s][b.node]-self.model.market.day_ahead_prices[s][node]).sum::<f64>();
                    b.efficiency_discharge*sum/(end-tau) as f64
                }else{0.0};
                for k in 0..grid_points {to[k]=from[k]*self.share[i]+bias*(b.soc_max_mwh-b.soc_min_mwh)*k as f64/(grid_points-1) as f64;}
            }
        }
    }
}
fn area_control(c:&Challenge,mode:u8, grid_points: usize)->Result<Solution>{
    let areas=AreaForecast::make(c,mode);let controller=Planner::new(&areas.model, grid_points);
    let net=Net::new(c, grid_points);let h=c.num_steps;let mut tables=vec![0.0;c.num_batteries*(h+1)*grid_points];
    let tables=std::cell::RefCell::new(&mut tables);
    let observe=MODE.with(|v|v.get() & OBSERVED_SHADOW_BIAS!=0);
    c.grid_optimize(&|real,s|{
        let compact=areas.reduce(real,s);let changed=controller.refresh(&areas.model,&compact);
        let mut v=tables.borrow_mut();
        if changed{
            let refined=controller.refined.borrow();let src=refined.as_deref().unwrap_or(&controller.values);
            areas.forecast(grid_points, real,s.time_step,src,&mut v,mode>=4);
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
        let m=recourse_marginal(net.grid_points, ch,values,i,t+1,st.socs[i]);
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
    super::CASH_WINDOW.with(|window|{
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
    let slope=recourse_marginal(net.grid_points, c,values,i,t,soc);let span=0.14*b.capacity_mwh;
    let left=recourse_marginal(net.grid_points, c,values,i,t,(soc-span).max(b.soc_min_mwh));let right=recourse_marginal(net.grid_points, c,values,i,t,(soc+span).min(b.soc_max_mwh));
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
            local.stable_order_by(|x,y|y.2.total_cmp(&x.2).then(x.0.cmp(&y.0)));
            selected.extend(local.into_iter().take(if mode==2{2}else{1}));
        }
    }else if mode==3 || mode==4 {
        windows.stable_order_by(|x,y|y.2.total_cmp(&x.2).then(x.0.cmp(&y.0)));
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
}

mod battery_plan {
    // Shared Wasserwert recursion (Kernelsmith, via harimox). Keep the track-specific
    // configuration outside the recursion and borrow the original scenario weights.
    use tig_challenges::energy_arbitrage::constants as C;
    const EPS: f64 = 1e-12;

    pub(super) struct PlanOptions<'a> {
        pub(super) dp_cache: bool,
        pub(super) dp_exact: bool,
        pub(super) qn: usize,
        pub(super) qw: &'a [f64; 32],
    }

    #[derive(Clone)]
    pub(super) struct Plan {
        pub(super) node: usize,
        pub(super) soc_min: f64,
        pub(super) soc_max: f64,
        pub(super) g: usize,
        pub(super) dsoc: f64,
        pub(super) v: Vec<f64>,
        pub(super) h: usize,
    }

    #[inline]
    pub(super) fn soc_to_action(delta_soc: f64, eta_c: f64, eta_d: f64) -> f64 {
        let dt = C::DELTA_T;
        if delta_soc > 0.0 {
            -(delta_soc / (eta_c * dt))
        } else if delta_soc < 0.0 {
            (-delta_soc) * eta_d / dt
        } else {
            0.0
        }
    }

    #[inline]
    pub(super) fn interp_row(v: &[f64], base: usize, g: usize, soc_min: f64, dsoc: f64, soc: f64) -> f64 {
        let x = ((soc - soc_min) / dsoc).clamp(0.0, (g - 1) as f64);
        let g0 = x.floor() as usize;
        let g1 = (g0 + 1).min(g - 1);
        let frac = x - g0 as f64;
        v[base + g0] * (1.0 - frac) + v[base + g1] * frac
    }

    #[inline]
    pub(super) fn weighted_mean(best: &[f64], qn: usize, qw: &[f64; 32]) -> f64 {
        if qn > 0 && qn == best.len() {
            super::wide::dot_acc(-0.0, best, &qw[..qn])
        } else {
            super::wide::sum_acc(-0.0, best) / best.len().max(1) as f64
        }
    }

    #[derive(Clone, Copy)]
    pub(super) struct BatParams {
        pub(super) soc_min: f64,
        pub(super) soc_max: f64,
        pub(super) cap: f64,
        pub(super) deg_cap: f64,
        pub(super) eta_c: f64,
        pub(super) eta_d: f64,
        pub(super) p_chg: f64,
        pub(super) p_dis: f64,
    }

    pub(super) fn build_plan_core(node: usize, p: &BatParams, h: usize, g: usize, prices: &[Vec<f64>], caps_t: Option<&[(f64, f64)]>, opts: &PlanOptions<'_>) -> Plan {
        if opts.dp_cache && h > 1 && caps_t.is_none() {
            build_plan_core_stationary(node, p, h, g, prices, opts)
        } else if opts.dp_cache && h > 1 {
            build_plan_core_cached(node, p, h, g, prices, caps_t, opts)
        } else {
            build_plan_core_uncached(node, p, h, g, prices, caps_t, opts)
        }
    }

    fn build_plan_core_uncached(node: usize, p: &BatParams, h: usize, g: usize, prices: &[Vec<f64>], caps_t: Option<&[(f64, f64)]>, opts: &PlanOptions<'_>) -> Plan {
        let soc_min = p.soc_min;
        let soc_max = p.soc_max;
        let cap = p.deg_cap;
        let eta_c = p.eta_c;
        let eta_d = p.eta_d;
        let range = (soc_max - soc_min).max(EPS);
        let dsoc = range / (g as f64 - 1.0);
        let k = prices.len().max(1);
        let dt = C::DELTA_T;

        let mut v = vec![0.0f64; (h + 1) * g];
        let mut best = vec![0.0f64; k];
        let mut step_prices = vec![0.0f64; k];
        let mut cands: Vec<(f64, f64)> = Vec::with_capacity(64);
        for t in (0..h).rev() {
            for kk in 0..k { step_prices[kk] = prices[kk][t]; }
            let (p_chg, p_dis) = match caps_t {
                Some(c) => (p.p_chg.min(c[t].0).max(0.0), p.p_dis.min(c[t].1).max(0.0)),
                None => (p.p_chg, p.p_dis),
            };
            let max_charge_dsoc = eta_c * p_chg * dt;
            let max_dis_dsoc = p_dis * dt / eta_d;
            let up = ((max_charge_dsoc / dsoc).floor() as usize).max(1);
            let down = ((max_dis_dsoc / dsoc).floor() as usize).max(1);
            let next = (t + 1) * g;
            let cur = t * g;
            for gi in 0..g {
                let soc = soc_min + gi as f64 * dsoc;
                cands.clear();
                let hi = (gi + up).min(g - 1);
                for gt in (gi + 1)..=hi {
                    let target = soc_min + gt as f64 * dsoc;
                    let u = soc_to_action(target - soc, eta_c, eta_d);
                    if -u > p_chg + EPS {
                        continue;
                    }
                    cands.push((u, v[next + gt]));
                }
                let lo = gi.saturating_sub(down);
                for gt in lo..gi {
                    let target = soc_min + gt as f64 * dsoc;
                    let u = soc_to_action(target - soc, eta_c, eta_d);
                    if u > p_dis + EPS {
                        continue;
                    }
                    cands.push((u, v[next + gt]));
                }
                if opts.dp_exact {
                    let tc = (soc + max_charge_dsoc).min(soc_max);
                    if tc - soc > EPS {
                        cands.push((soc_to_action(tc - soc, eta_c, eta_d), interp_row(&v, next, g, soc_min, dsoc, tc)));
                    }
                    let td = (soc - max_dis_dsoc).max(soc_min);
                    if soc - td > EPS {
                        cands.push((soc_to_action(td - soc, eta_c, eta_d), interp_row(&v, next, g, soc_min, dsoc, td)));
                    }
                }
                for bk in best.iter_mut() {
                    *bk = v[next + gi];
                }
                for &(u, cont) in &cands {
                    let abs_u = u.abs();
                    let cost = C::KAPPA_TX * abs_u * dt + C::KAPPA_DEG * ((abs_u * dt) / cap).powf(C::BETA_DEG);
                    let rev = u * dt;
                    relax(&mut best, &step_prices, rev, cost, cont);
                }
                v[cur + gi] = weighted_mean(&best, opts.qn, opts.qw);
            }
        }
        Plan { node, soc_min, soc_max, g, dsoc, v, h }
    }

    #[inline(always)]
    fn relax(best: &mut [f64], prices: &[f64], rev: f64, cost: f64, cont: f64) {
        let n = best.len().min(prices.len());
        let m = n - n % 8;
        let (b8, br) = best[..n].split_at_mut(m);
        let (p8, pr) = prices[..n].split_at(m);
        for (bc, pc) in b8.chunks_exact_mut(8).zip(p8.chunks_exact(8)) {
            let bc: &mut [f64; 8] = bc.try_into().unwrap();
            let pc: &[f64; 8] = pc.try_into().unwrap();
            for j in 0..8 {
                let val = rev * pc[j] - cost + cont;
                bc[j] = if val > bc[j] { val } else { bc[j] };
            }
        }
        let m4 = br.len() - br.len() % 4;
        let (b4, br) = br.split_at_mut(m4);
        let (p4, pr) = pr.split_at(m4);
        for (bc, pc) in b4.chunks_exact_mut(4).zip(p4.chunks_exact(4)) {
            let bc: &mut [f64; 4] = bc.try_into().unwrap();
            let pc: &[f64; 4] = pc.try_into().unwrap();
            for j in 0..4 {
                let val = rev * pc[j] - cost + cont;
                bc[j] = if val > bc[j] { val } else { bc[j] };
            }
        }
        for (b, &pv) in br.iter_mut().zip(pr) {
            let val = rev * pv - cost + cont;
            *b = if val > *b { val } else { *b };
        }
    }

    fn build_plan_core_stationary(node: usize, p: &BatParams, h: usize, g: usize, prices: &[Vec<f64>], opts: &PlanOptions<'_>) -> Plan {
        let soc_min = p.soc_min;
        let soc_max = p.soc_max;
        let dsoc = (soc_max - soc_min).max(EPS) / (g as f64 - 1.0);
        let k = prices.len().max(1);
        let dt = C::DELTA_T;
        let max_charge_dsoc = p.eta_c * p.p_chg * dt;
        let max_dis_dsoc = p.p_dis * dt / p.eta_d;
        let up = ((max_charge_dsoc / dsoc).floor() as usize).max(1);
        let down = ((max_dis_dsoc / dsoc).floor() as usize).max(1);
        let mut actions: Vec<(f64, f64, usize, Option<f64>)> = Vec::new();
        let mut starts = Vec::with_capacity(g + 1);
        let cost = |u: f64| {
            let abs_u = u.abs();
            C::KAPPA_TX * abs_u * dt + C::KAPPA_DEG * ((abs_u * dt) / p.deg_cap).powf(C::BETA_DEG)
        };
        for gi in 0..g {
            starts.push(actions.len());
            let soc = soc_min + gi as f64 * dsoc;
            for gt in (gi + 1)..=(gi + up).min(g - 1) {
                let target = soc_min + gt as f64 * dsoc;
                let u = soc_to_action(target - soc, p.eta_c, p.eta_d);
                if -u <= p.p_chg + EPS { actions.push((u * dt, cost(u), gt, None)); }
            }
            for gt in gi.saturating_sub(down)..gi {
                let target = soc_min + gt as f64 * dsoc;
                let u = soc_to_action(target - soc, p.eta_c, p.eta_d);
                if u <= p.p_dis + EPS { actions.push((u * dt, cost(u), gt, None)); }
            }
            if opts.dp_exact {
                for target in [(soc + max_charge_dsoc).min(soc_max), (soc - max_dis_dsoc).max(soc_min)] {
                    if (target - soc).abs() > EPS {
                        let u = soc_to_action(target - soc, p.eta_c, p.eta_d);
                        let x = ((target - soc_min) / dsoc).clamp(0.0, (g - 1) as f64);
                        let g0 = x.floor() as usize;
                        actions.push((u * dt, cost(u), g0, Some(x - g0 as f64)));
                    }
                }
            }
        }
        starts.push(actions.len());
        let mut v = vec![0.0; (h + 1) * g];
        let mut best = vec![0.0; k];
        let mut step_prices = vec![0.0; if k > 1 { k } else { 0 }];
        let mut acts: Vec<(f64, f64, f64)> = Vec::new();
        let mut cidx: Vec<(usize, usize, f64, bool)> = Vec::new();
        let mut sp: Vec<usize> = Vec::with_capacity(g + 1);
        if k > 1 {
            for gi in 0..g {
                sp.push(acts.len());
                for &(rev, cost, gt, frac) in &actions[starts[gi]..starts[gi + 1]] {
                    acts.push((rev, cost, 0.0));
                    cidx.push(match frac {
                        None => (gt, gt, 0.0, false),
                        Some(f) => (gt, (gt + 1).min(g - 1), f, true),
                    });
                }
                while (acts.len() - sp[gi]) % 4 != 0 {
                    acts.push((0.0, f64::INFINITY, 0.0));
                    cidx.push((gi, gi, 0.0, false));
                }
            }
            sp.push(acts.len());
        }
        for t in (0..h).rev() {
            if k > 1 { for kk in 0..k { step_prices[kk] = prices[kk][t]; } }
            let next = (t + 1) * g;
            if k > 1 {
                let (vcur, vnext) = v.split_at_mut(next);
                let vn = &vnext[..g];
                let vrow = &mut vcur[t * g..t * g + g];
                let gl = g - 1;
                for gi in 0..g {
                    best.fill(vn[gi]);
                    let (s0, e0) = (sp[gi], sp[gi + 1]);
                    for (a, ci) in acts[s0..e0].chunks_exact_mut(4).zip(cidx[s0..e0].chunks_exact(4)) {
                        for q in 0..4 {
                            let (gt, gt2, f, has) = ci[q];
                            let (x0, x1) = unsafe { (*vn.get_unchecked(gt.min(gl)), *vn.get_unchecked(gt2.min(gl))) };
                            let c1 = x0 * (1.0 - f) + x1 * f;
                            a[q].2 = if has { c1 } else { x0 };
                        }
                    }
                    super::wide::relax_multi(&mut best, &step_prices, &acts[s0..e0]);
                    vrow[gi] = weighted_mean(&best, opts.qn, opts.qw);
                }
                continue;
            }
            for gi in 0..g {
                best.fill(v[next + gi]);
                for &(rev, cost, gt, frac) in &actions[starts[gi]..starts[gi + 1]] {
                    let cont = match frac {
                        None => v[next + gt],
                        Some(f) => v[next + gt] * (1.0 - f) + v[next + (gt + 1).min(g - 1)] * f,
                    };
                    if k == 1 {
                        let val = rev * prices[0][t] - cost + cont;
                        if val > best[0] { best[0] = val; }
                    } else {
                        relax(&mut best, &step_prices, rev, cost, cont);
                    }
                }
                v[t * g + gi] = weighted_mean(&best, opts.qn, opts.qw);
            }
        }
        Plan { node, soc_min, soc_max, g, dsoc, v, h }
    }

    fn build_plan_core_cached(node: usize, p: &BatParams, h: usize, g: usize, prices: &[Vec<f64>], caps_t: Option<&[(f64, f64)]>, opts: &PlanOptions<'_>) -> Plan {
        let soc_min = p.soc_min;
        let soc_max = p.soc_max;
        let cap = p.deg_cap;
        let eta_c = p.eta_c;
        let eta_d = p.eta_d;
        let range = (soc_max - soc_min).max(EPS);
        let dsoc = range / (g as f64 - 1.0);
        let k = prices.len().max(1);
        let dt = C::DELTA_T;

        let mut v = vec![0.0f64; (h + 1) * g];
        let mut best = vec![0.0f64; k];
        let mut step_prices = vec![0.0f64; k];
        let transition = |u: f64| {
            let abs_u = u.abs();
            C::KAPPA_TX * abs_u * dt + C::KAPPA_DEG * ((abs_u * dt) / cap).powf(C::BETA_DEG)
        };
        let (cache_charge, cache_discharge) = match caps_t {
            Some(c) => c.iter().take(h).fold((0.0f64, 0.0f64), |(a,b), &(x,y)|
                (a.max(p.p_chg.min(x).max(0.0)), b.max(p.p_dis.min(y).max(0.0)))),
            None => (p.p_chg, p.p_dis),
        };
        let cache_up = ((eta_c * cache_charge * dt / dsoc).floor() as usize).max(1);
        let cache_down = ((cache_discharge * dt / eta_d / dsoc).floor() as usize).max(1);
        let mut row_start = Vec::with_capacity(g + 1);
        let mut row_lo = Vec::with_capacity(g);
        let mut transitions: Vec<(f64, f64)> = Vec::new();
        for gi in 0..g {
            let lo = gi.saturating_sub(cache_down);
            let hi = (gi + cache_up).min(g - 1);
            row_start.push(transitions.len());
            row_lo.push(lo);
            let soc = soc_min + gi as f64 * dsoc;
            for gt in lo..=hi {
                let target = soc_min + gt as f64 * dsoc;
                let u = soc_to_action(target - soc, eta_c, eta_d);
                transitions.push((u, transition(u)));
            }
        }
        row_start.push(transitions.len());
        let mut cands: Vec<(f64, f64, f64)> = Vec::with_capacity(64);
        for t in (0..h).rev() {
            for kk in 0..k { step_prices[kk] = prices[kk][t]; }
            let (p_chg, p_dis) = match caps_t {
                Some(c) => (p.p_chg.min(c[t].0).max(0.0), p.p_dis.min(c[t].1).max(0.0)),
                None => (p.p_chg, p.p_dis),
            };
            let max_charge_dsoc = eta_c * p_chg * dt;
            let max_dis_dsoc = p_dis * dt / eta_d;
            let up = ((max_charge_dsoc / dsoc).floor() as usize).max(1);
            let down = ((max_dis_dsoc / dsoc).floor() as usize).max(1);
            let next = (t + 1) * g;
            let cur = t * g;
            for gi in 0..g {
                let soc = soc_min + gi as f64 * dsoc;
                cands.clear();
                let hi = (gi + up).min(g - 1);
                for gt in (gi + 1)..=hi {
                    let (u, cost) = transitions[row_start[gi] + gt - row_lo[gi]];
                    if -u > p_chg + EPS {
                        continue;
                    }
                    cands.push((u, v[next + gt], cost));
                }
                let lo = gi.saturating_sub(down);
                for gt in lo..gi {
                    let (u, cost) = transitions[row_start[gi] + gt - row_lo[gi]];
                    if u > p_dis + EPS {
                        continue;
                    }
                    cands.push((u, v[next + gt], cost));
                }
                if opts.dp_exact {
                    let tc = (soc + max_charge_dsoc).min(soc_max);
                    if tc - soc > EPS {
                        let u = soc_to_action(tc - soc, eta_c, eta_d);
                        cands.push((u, interp_row(&v, next, g, soc_min, dsoc, tc), transition(u)));
                    }
                    let td = (soc - max_dis_dsoc).max(soc_min);
                    if soc - td > EPS {
                        let u = soc_to_action(td - soc, eta_c, eta_d);
                        cands.push((u, interp_row(&v, next, g, soc_min, dsoc, td), transition(u)));
                    }
                }
                for bk in best.iter_mut() {
                    *bk = v[next + gi];
                }
                for &(u, cont, cost) in &cands {
                    let rev = u * dt;
                    relax(&mut best, &step_prices, rev, cost, cont);
                }
                v[cur + gi] = weighted_mean(&best, opts.qn, opts.qw);
            }
        }
        Plan { node, soc_min, soc_max, g, dsoc, v, h }
    }
}

mod dispatch_lp {
use super::ratio_order;
    // Bounded simplex from dispatch_moment (James Martin) and lineplus
    // (Iain Jackson). Both planners can borrow the pivot row in place.
    // Preserve the dense or sparse slack summation used by each caller.
    const EG_BFRT: bool = true;

    /// Maximise c.x subject to appended rows a.x <= b (b >= 0, so x = 0 is feasible)
    /// and 0 <= x <= ub: dense bounded-variable tableau with one slack per row.
    /// Starts optimal with no rows; after add_row, dual() restores primal feasibility
    /// and primal() cleans up.
    pub(super) struct Tableau {
        pub(super) n: usize,
        nt: usize,
        tab: Vec<Vec<f64>>,
        d: Vec<f64>,
        ubt: Vec<f64>,
        basis: Vec<usize>,
        pub(super) pos: Vec<usize>,
        at_up: Vec<bool>,
        pub(super) beta: Vec<f64>,
    }

    impl Tableau {
        const EPS: f64 = 1e-9;

        pub(super) fn new(c: &[f64], ub: &[f64], max_rows: usize) -> Self {
            let n = c.len();
            let cap = n + max_rows;
            let mut d = c.to_vec(); d.resize(cap, 0.0);
            let mut ubt = ub.to_vec(); ubt.resize(cap, f64::INFINITY);
            let at_up = (0..cap).map(|j| j < n && d[j] > 0.0).collect();
            Tableau { n, nt: n, tab: Vec::new(), d, ubt, basis: Vec::new(), pos: vec![usize::MAX; cap], at_up, beta: Vec::new() }
        }

        fn value(&self, j: usize) -> f64 {
            if self.pos[j] != usize::MAX { self.beta[self.pos[j]] } else if self.at_up[j] { self.ubt[j] } else { 0.0 }
        }

        pub(super) fn x(&self) -> Vec<f64> {
            // Nonbasic at their bound in one pass; basic values written through the basis.
            let mut x: Vec<f64> = self.at_up[..self.n].iter().zip(&self.ubt[..self.n]).map(|(&up, &u)| if up { u } else { 0.0 }).collect();
            for (&bv, &b) in self.basis.iter().zip(&self.beta) { if bv < self.n { x[bv] = b; } }
            x
        }

        /// Row duals: minus each slack's reduced cost.
        pub(super) fn duals(&self) -> Vec<f64> { (0..self.nt - self.n).map(|i| (-self.d[self.n + i]).max(0.0)).collect() }

        pub(super) fn add_row(&mut self, a: &[f64], b: f64) {
            let slack = b - a[..self.n].iter().enumerate().map(|(j, &aj)| aj*self.value(j)).sum::<f64>();
            self.insert_row(a, slack);
        }

        pub(super) fn add_dense_row(&mut self, a: &[f64], b: f64) {
            let xv = self.x();
            let slack = b - a[..self.n].iter().zip(&xv).map(|(aj, xj)| aj * xj).sum::<f64>();
            self.insert_row(a, slack);
        }

        fn insert_row(&mut self, a: &[f64], slack: f64) {
            let s = self.nt;
            let cap = self.d.len();
            let mut row = vec![0.0; cap];
            row[..self.n].copy_from_slice(a);
            row[s] = 1.0;

            for (i, &bv) in self.basis.iter().enumerate() {
                let f = row[bv];
                if f.abs() < 1e-15 { continue; }
                for (rj, sj) in row[..s].iter_mut().zip(&self.tab[i][..s]) { *rj -= f * sj; }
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
            let (before, rest) = self.tab.split_at_mut(leave);
            let (pivot, after) = rest.split_first_mut().unwrap();
            let prow = &pivot[..nt];
            for r in before.iter_mut().chain(after.iter_mut()) {
                let f = r[e];
                if f.abs() < 1e-15 { continue; }
                for (rj, pj) in r[..nt].iter_mut().zip(prow) { *rj -= f * pj; }
            }
            let f = self.d[e];
            for (dj, pj) in self.d[..nt].iter_mut().zip(prow) { *dj -= f * pj; }
        }

        /// Bounded primal simplex (Dantzig) from a primal-feasible basis.
        pub(super) fn primal(&mut self) -> bool {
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
        pub(super) fn dual(&mut self) -> bool {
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
                let mut cands: Vec<(f64, f64, usize)> = Vec::new();
                for j in 0..self.nt {
                    if self.pos[j] != usize::MAX { continue; }
                    let dir = if self.at_up[j] { -1.0 } else { 1.0 };
                    let a = lrow[j] * dir;
                    // x_B moves by -a * theta: it must rise to 0 or fall to its upper bound.
                    if (!to_up && a < -eps) || (to_up && a > eps) {
                        let g = (-dir * self.d[j]).max(0.0);
                        cands.push((g / a.abs(), a.abs(), j));
                    }
                }
                if cands.is_empty() { return false; }
                cands.sort_by(ratio_order);
                let mut slope = worst;
                let mut e = usize::MAX;
                let mut flips: Vec<usize> = Vec::new();
                for &(_, aa, j) in &cands {
                    let u = self.ubt[j];
                    if u.is_finite() && slope - aa * u > 1e-9 { slope -= aa * u; flips.push(j); } else { e = j; break; }
                }
                if e == usize::MAX { e = flips.pop().unwrap(); }
                for &j in &flips {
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
    pub(super) struct RevLP {
        pub(super) n: usize,
        nt: usize,
        d: Vec<f64>,
        ubt: Vec<f64>,
        basis: Vec<usize>,
        pub(super) pos: Vec<usize>,
        at_up: Vec<bool>,
        pub(super) beta: Vec<f64>,
        rows: Vec<Vec<(usize, f64)>>,
        cols: Vec<Vec<(usize, f64)>>,
        bc: Vec<Vec<f64>>,
    }

    impl RevLP {
        const EPS: f64 = 1e-9;

        pub(super) fn new(c: &[f64], ub: &[f64], max_rows: usize) -> Self {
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

        pub(super) fn x(&self) -> Vec<f64> {
            let mut x: Vec<f64> = self.at_up[..self.n].iter().zip(&self.ubt[..self.n]).map(|(&up, &u)| if up { u } else { 0.0 }).collect();
            for (&bv, &b) in self.basis.iter().zip(&self.beta) { if bv < self.n { x[bv] = b; } }
            x
        }

        pub(super) fn add_row(&mut self, a: &[f64], b: f64) {
            self.insert_row(a, b, None);
        }

        pub(super) fn add_dense_row(&mut self, a: &[f64], b: f64) {
            let xv = self.x();
            let slack = b - a[..self.n].iter().zip(&xv).map(|(aj, xj)| aj * xj).sum::<f64>();
            self.insert_row(a, b, Some(slack));
        }

        fn insert_row(&mut self, a: &[f64], b: f64, dense_slack: Option<f64>) {
            let r = self.beta.len();
            let s = self.nt;
            let mut sp = Vec::new();
            for j in 0..self.n { if a[j] != 0.0 { sp.push((j, a[j])); self.cols[j].push((r, a[j])); } }
            let slack = dense_slack.unwrap_or_else(|| b - sp.iter().map(|&(j, aj)| aj*self.value(j)).sum::<f64>());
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
            for col in self.bc.iter_mut() {
                let xl = col[leave] / piv;
                if xl != 0.0 { for (ci, wi) in col.iter_mut().zip(w) { *ci -= wi * xl; } }
                col[leave] = xl;
            }
            let f = self.d[e] / al[e];
            for (dj, aj) in self.d[..nt].iter_mut().zip(al) { *dj -= f * aj; }
        }

        pub(super) fn primal(&mut self) -> bool {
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

        pub(super) fn dual(&mut self) -> bool {
            let eps = Self::EPS;
            for _ in 0..20000 {
                let (mut leave, mut worst, mut to_up) = (usize::MAX, 1e-9, false);
                for i in 0..self.beta.len() {
                    let (b, u) = (self.beta[i], self.ubt[self.basis[i]]);
                    if -b > worst { worst = -b; leave = i; to_up = false; }
                    if b - u > worst { worst = b - u; leave = i; to_up = true; }
                }
                if leave == usize::MAX { return true; }
                let lrow = self.row_alpha(leave);
                // Bound-flipping (long-step) ratio test: walk the breakpoints in ratio order,
                // flipping boxed candidates while the leaving row stays infeasible.
                let mut cands: Vec<(f64, f64, usize)> = Vec::new();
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
                cands.sort_by(ratio_order);
                let mut slope = worst;
                let mut e = usize::MAX;
                let mut flips: Vec<usize> = Vec::new();
                for &(_, aa, j) in &cands {
                    let u = self.ubt[j];
                    if EG_BFRT && u.is_finite() && slope - aa * u > 1e-9 { slope -= aa * u; flips.push(j); } else { e = j; break; }
                }
                if e == usize::MAX { e = flips.pop().unwrap(); }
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
}


// Keep direct comparisons in the storage and dispatch loops. These
// orders are shared by the planners that use the same tuple layout.
fn descending_order(scores: &[f64]) -> Vec<usize> {
    let mut ids: Vec<usize> = (0..scores.len()).collect();
    ids.sort_by(|&i, &j| scores[j].total_cmp(&scores[i]).then(i.cmp(&j)));
    ids
}

#[inline]
fn ratio_order(x: &(f64, f64, usize), y: &(f64, f64, usize)) -> std::cmp::Ordering {
    x.0.total_cmp(&y.0).then(y.1.total_cmp(&x.1)).then(x.2.cmp(&y.2))
}

fn sort_overloads(rows: &mut [(f64, usize, usize)]) {
    rows.sort_by(|a, b| b.0.total_cmp(&a.0));
}

fn sort_endgame_overloads(rows: &mut [(f64, u8, usize, usize, usize)]) {
    rows.sort_by(|a, b| b.0.total_cmp(&a.0));
}

fn sort_transitions(rows: &mut [(f64, f64, usize, f64)]) {
    rows.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
}

// Separate comparison from the sort implementation: multiple closures on
// slices of the same type share code. Stable and unstable orders stay distinct.
trait SliceOrder<T> {
    fn stable_order_by(&mut self, compare: impl FnMut(&T, &T) -> std::cmp::Ordering);
    fn unstable_order_by(&mut self, compare: impl FnMut(&T, &T) -> std::cmp::Ordering);
}

impl<T> SliceOrder<T> for [T] {
    #[inline]
    fn stable_order_by(&mut self, mut compare: impl FnMut(&T, &T) -> std::cmp::Ordering) {
        sort_stable(self, &mut compare)
    }

    #[inline]
    fn unstable_order_by(&mut self, mut compare: impl FnMut(&T, &T) -> std::cmp::Ordering) {
        sort_unstable(self, &mut compare)
    }
}

#[inline(never)]
fn sort_stable<T>(items: &mut [T], compare: &mut dyn FnMut(&T, &T) -> std::cmp::Ordering) {
    items.sort_by(compare)
}

#[inline(never)]
fn sort_unstable<T>(items: &mut [T], compare: &mut dyn FnMut(&T, &T) -> std::cmp::Ordering) {
    items.sort_unstable_by(compare)
}
