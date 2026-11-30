// Research derivative of NVX's titan_v11 default small-grid engine.
// Other tracks retain harimox's published default implementation and attribution.
use anyhow::Result;
use serde_json::{Map, Value};
use tig_challenges::energy_arbitrage::*;
mod engine;
mod value_tables;
mod harimox;
pub fn help(){println!("Default: envelope-priced dispatch on four tracks. Set compact=true on baseline or congested to use the smaller planner.");}
pub fn solve_challenge(c:&Challenge,save:&dyn Fn(&Solution)->Result<()>,hp:&Option<Map<String,Value>>)->Result<()>{
    let compact=hp.as_ref().and_then(|m|m.get("compact")).and_then(|v|v.as_bool()).unwrap_or(false);
    if matches!(c.num_batteries,40|60) || (matches!(c.num_batteries,10|20) && !compact){return value_tables::solve_challenge(c,save,hp);}
    if !matches!(c.num_batteries,10|20){return harimox::solve_challenge(c,save,hp);}
    let mut settings=serde_json::json!({"asca_iters":15,"soc_levels":30,"action_grid":40,"prune_ratio":0.4,"jump_premium":12,"lmp_threshold":0.0,"deflator_iters":4,"convergence_tol":0.001,"network_derating":1.0,"lmp_premium_scale":0.8});
    if c.num_batteries==20 {
        settings["prune_ratio"]=0.5.into();
        settings["deflator_iters"]=6.into();
        settings["jump_premium"]=10.into();
        settings["lmp_threshold"]=0.3.into();
    }
    if let Some(overrides)=hp{for (key,value) in overrides{settings[key]=value.clone();}}
    engine::solve_challenge(c,save,&settings.as_object().cloned())
}
